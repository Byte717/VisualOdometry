"""H17: end-to-end RGB training with ray-equivalent camera interventions."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research_pmcn import data
from ..geometry import positive
from ..resources import guard_thermal
from ..run import RUNS, append_event, quality, save
from .virtual_camera import discovery_rows, samples

H,W=64,96
ARMS=('ordinary','canonical','paired')
CELLS=('ordinary','wide','deep','pitch','dark','occluded')
HELD=('ordinary','wide','deep','pitch','unseen_wide','unseen_depth','unseen_round')


def render(seed,cell):
    rng=np.random.default_rng(seed)
    flo,fhi,near,far=.60,1.29,4.8,13.
    if cell=='wide':
        flo,fhi=.46,.65
    if cell=='unseen_wide':
        flo,fhi=.31,.43
    if cell=='deep':
        near,far=12.,24.
    if cell=='unseen_depth':
        near,far=24.,44.
    f=rng.uniform(flo,fhi)*W
    cx=(.5+rng.uniform(-.075,.075))*W
    cy=(.5+rng.uniform(-.075,.075))*H
    tilt=rng.uniform(-.18,.18) if cell!='pitch' else rng.uniform(-.29,.29)
    c,s=np.cos(tilt),np.sin(tilt)
    yy,xx=np.mgrid[:H,:W].astype(np.float32)+.5
    rx,ry=(xx-cx)/f,(yy-cy)/f
    rays=np.stack((rx,c*ry-s,s*ry+c),-1)
    rays=np.where(np.abs(rays)<1e-6,1e-6,rays)
    distance=rng.uniform(near,far)
    ceiling=rng.uniform(-2.6,-.85)
    floor=rng.uniform(.84,2.05)
    width=rng.uniform(2.3,6.1)
    z=np.full((H,W),np.inf,dtype=np.float32)
    rgb=np.zeros((H,W,3),dtype=np.float32)
    colour=rng.uniform(.36,.94,3)

    def paint(depth,mask,albedo,shade):
        z[mask]=depth[mask]
        rgb[mask]=np.asarray(albedo)*shade[:,None]

    def box(low,high,c,checker=False):
        u=np.asarray(low,dtype=np.float32)/rays
        v=np.asarray(high,dtype=np.float32)/rays
        enter=np.minimum(u,v)
        d=enter.max(-1)
        match=(d>0)&(d<z)&(d<np.maximum(u,v).min(-1))
        if not match.any():
            return
        side=enter[match].argmax(-1)
        shade=np.array([.76,.98,.86])[side]
        if checker:
            point=rays[match]*d[match,None]
            shade*=.77+.23*((np.floor(.8*point[:,0])+np.floor(.8*point[:,2]))%2)
        paint(d,match,c,shade)

    def sphere(center,r,c):
        center=np.asarray(center,dtype=np.float32)
        l=np.sum(rays*rays,axis=-1)
        ac=np.sum(rays*center,axis=-1)
        disc=ac**2-l*(center@center-r**2)
        d=(ac-np.sqrt(np.maximum(disc,0)))/l
        valid=(d>0)&(d<z)&(disc>0)
        direction=(rays[valid]*d[valid,None]-center)/r
        lit=np.clip(np.einsum('ni,i->n',direction,[-.30,-.62,-.71]),0,1)
        paint(d,valid,c,.38+.62*lit)

    # Close the scene with actual surfaces, without silently giving sky a depth.
    box([-width-.6,floor,.03],[width+.6,floor+.25,distance+.6],rng.uniform(.40,.72,3),True)
    box([-width-.6,ceiling-.25,.03],[width+.6,ceiling,distance+.6],colour)
    box([-width-.25,ceiling,.03],[-width,floor,distance+.6],colour*.83)
    box([width,ceiling,.03],[width+.25,floor,distance+.6],colour*.96)
    box([-width-.35,ceiling-.15,distance],[width+.35,floor+.15,distance+.55],colour)
    for i in range(12):
        obj=rng.uniform(1.,distance-.35)
        if cell=='occluded' and i<2:
            obj=rng.uniform(.55,1.3)
        x=rng.uniform(-.9,.9)*width
        height=rng.choice([.49,.85,1.70])*rng.uniform(.78,1.17)
        wide=height*rng.uniform(.27,.48)
        paint_rgb=rng.uniform(.18,.90,size=3)
        if cell=='unseen_round':
            sphere([x,floor-wide,obj],wide,paint_rgb)
        else:
            box([x-wide,floor-height,obj],[x+wide,floor,obj+.8*wide],paint_rgb)
    if not np.isfinite(z).all():
        raise ArithmeticError('A closed synthetic scene has undefined depth')
    light=rng.uniform(.86,1.13)*(.55 if cell=='dark' else 1.)
    rgb=(255*np.clip(rgb*light+rng.normal(0,.007,rgb.shape),0,1)).round().astype(np.uint8)
    return rgb.transpose(2,0,1), np.log(z).astype(np.float32),np.array([np.log(f/W),cx/W-.5,cy/H-.5],dtype=np.float32)


class Block(nn.Module):
    def __init__(self,c,out,stride=1):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(c,out,3,stride,1,bias=False),nn.GroupNorm(8,out),nn.SiLU(),
                                  nn.Conv2d(out,out,3,padding=1,bias=False),nn.GroupNorm(8,out))
        self.skip=nn.Conv2d(c,out,1,stride,bias=False) if c!=out or stride!=1 else nn.Identity()

    def forward(self,x):
        return F.silu(self.branch(x)+self.skip(x))


class CameraDepth(nn.Module):
    def __init__(self,factored,channels=40):
        super().__init__()
        a,b,c,d=channels,channels*2,channels*3,channels*4
        self.factored=factored
        self.stem=nn.Sequential(nn.Conv2d(3,a,5,2,2,bias=False),nn.GroupNorm(8,a),nn.SiLU(),Block(a,a))
        self.enc1=nn.Sequential(Block(a,b,2),Block(b,b))
        self.enc2=nn.Sequential(Block(b,c,2),Block(c,c))
        self.enc3=nn.Sequential(Block(c,d,2),Block(d,d))
        self.up2=Block(d+c,c)
        self.up1=Block(c+b,b)
        self.up0=Block(b+a,a)
        self.readout=nn.Conv2d(a,1,3,padding=1)
        self.scale=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(d,d//2),nn.SiLU(),nn.Linear(d//2,1))
        self.camera=nn.Sequential(nn.AdaptiveAvgPool2d((2,3)),nn.Flatten(),nn.Linear(d*6,d),nn.SiLU(),nn.Linear(d,3))

    def forward(self,rgb):
        a=self.stem(rgb*2.-1.)
        b=self.enc1(a)
        c=self.enc2(b)
        d=self.enc3(c)
        def size(x,y):
            return F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)
        u=self.up2(torch.cat((size(d,c),c),1))
        u=self.up1(torch.cat((size(u,b),b),1))
        u=self.up0(torch.cat((size(u,a),a),1))
        local=size(self.readout(u),rgb)[:,0]
        relative=local-local.mean((-2,-1),keepdim=True)
        camera=self.camera(d)
        canon=relative+self.scale(d)[:,:,None]+1.7
        depth=canon+camera[:,0,None,None] if self.factored else canon
        return depth,camera,canon


def paired(rgb,z,K,generator):
    n=len(rgb)
    span=.64+.31*torch.rand(n,generator=generator)
    offset=(torch.rand(n,2,generator=generator)-.5)*(1-span[:,None])*.85
    matrix=torch.zeros((n,2,3))
    matrix[:,0,0]=span
    matrix[:,1,1]=span
    matrix[:,:,2]=2*offset
    grid=F.affine_grid(matrix,rgb.shape,align_corners=False)
    crop=F.grid_sample(rgb,grid,mode='bilinear',padding_mode='border',align_corners=False)
    zcrop=F.grid_sample(z[:,None],grid,mode='nearest',padding_mode='border',align_corners=False)[:,0]
    Kcrop=torch.cat((K[:,:1]-span.log()[:,None],(K[:,1:]-offset)/span[:,None]),1)
    return crop,zcrop,Kcrop,grid


def loss(model,arm,image,depth,camera,grid):
    pred,K,canonical=model(image)
    raw=F.smooth_l1_loss(pred,depth,beta=.075)
    optics=F.smooth_l1_loss(K[:,0],camera[:,0],beta=.05)+.5*F.smooth_l1_loss(K[:,1:],camera[:,1:],beta=.03)
    if arm=='ordinary':
        return raw+.25*optics,raw,optics,raw.new_zeros(())
    canon=F.smooth_l1_loss(canonical,depth-camera[:,0,None,None],beta=.075)
    total=.42*raw+.58*canon+.25*optics
    if arm=='canonical':
        return total,raw,optics,raw.new_zeros(())
    n=len(pred)//2
    warped=F.grid_sample(pred[:n,None],grid,mode='bilinear',padding_mode='border',align_corners=False)[:,0]
    zoom=(K[n:,0]-K[:n,0])-(camera[n:,0]-camera[:n,0])
    equiv=F.smooth_l1_loss(pred[n:],warped,beta=.06)+.4*F.smooth_l1_loss(zoom,torch.zeros_like(zoom),beta=.05)
    return total+.20*equiv,raw,optics,equiv


def bank(directory,name,n,anchor,cells):
    path=directory/f'{name}.npz'
    if not path.exists():
        im=np.empty((n,3,H,W),dtype=np.uint8)
        dep=np.empty((n,H,W),dtype=np.float16)
        cameras=np.empty((n,3),dtype=np.float32)
        for i in range(n):
            im[i],dep[i],cameras[i]=render(anchor+i,cells[i%len(cells)])
            if (i+1)%384==0:
                guard_thermal()
                print(f'H17 {name} renders {i+1}/{n}',flush=True)
        with path.with_suffix('.part').open('wb') as stream:
            np.savez_compressed(stream,rgb=im,depth=dep,K=cameras)
        path.with_suffix('.part').replace(path)
    with np.load(path,allow_pickle=False) as f:
        return (torch.from_numpy(f['rgb']),torch.from_numpy(f['depth']),torch.from_numpy(f['K']))


def check(deadline,rss=2_950_000_000):
    if time.monotonic()>deadline:
        raise TimeoutError('Local training elapsed its scheduled allowance')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>rss:
        raise MemoryError('Local training RSS cap hit')
    text=subprocess.run(['memory_pressure','-Q'],check=True,text=True,capture_output=True).stdout
    free=int(text.strip().split()[-1].strip('%'))
    if free<28:
        raise MemoryError(f'Host memory pressure is too high ({free}% free)')
    guard_thermal()


def eval_batch(model,tuple_,ids):
    a,gt,K=(t[ids] for t in tuple_)
    pred,cam,_=model(a.float()/255.)
    err=pred-gt.float()
    mae=err.abs().mean((1,2))
    absrel=err.clamp(-7,7).expm1().abs().mean((1,2))
    f_mae=(cam[:,0]-K[:,0]).abs()
    return torch.stack((absrel,mae,f_mae),1).numpy()


def run_policy(arm,seed,args,train,inner,directory,trace,deadline):
    torch.manual_seed(seed)
    optimiser_rng=np.random.default_rng(seed)
    crop_rng=torch.Generator().manual_seed(seed+569)
    model=CameraDepth(arm!='ordinary',args.width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=.00010)
    cp=directory/f'{arm}-{seed}.pt'
    first=1
    if cp.exists():
        old=torch.load(cp,weights_only=True,map_location='cpu')
        model.load_state_dict(old['model'])
        optimizer.load_state_dict(old['optimizer'])
        schedule.load_state_dict(old['schedule'])
        optimiser_rng.bit_generator.state=old['sample_rng']
        crop_rng.set_state(old['crop_rng'])
        first=old['step']+1
    for step in range(first,args.steps+1):
        if step%35==1:
            check(deadline)
        idx=optimiser_rng.integers(0,len(train[0]),size=args.batch)
        rgb,gt,cam=(x[idx] for x in train)
        rgb=rgb.float()/255.
        gt=gt.float()
        t_rgb,t_z,t_K,grid=paired(rgb,gt,cam,crop_rng)
        img=torch.cat((rgb,t_rgb),0)
        z=torch.cat((gt,t_z),0)
        K=torch.cat((cam,t_K),0)
        optimizer.zero_grad(set_to_none=True)
        objective,r,m,e=loss(model,arm,img,z,K,grid)
        objective.backward()
        if not torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(),4.)):
            raise ArithmeticError('Non-finite camera model gradient')
        optimizer.step()
        schedule.step()
        if step%100==0 or step==args.steps:
            with torch.inference_mode():
                stats=np.concatenate([eval_batch(model,inner,np.arange(i,min(i+12,len(inner[0]))))
                                      for i in range(0,len(inner[0]),12)]).mean(0)
            trace.writerow(dict(arm=arm,seed=seed,step=step,fit_log_depth_loss=float(r),
                                fit_camera_loss=float(m),fit_equivariance=float(e),
                                development_absrel=stats[0],development_logmae=stats[1],development_focal=stats[2]))
            print(f'H17 {seed} {arm} {step}/{args.steps} dev_absrel={stats[0]:.4f}',flush=True)
        if step%100==0 or step==args.steps:
            temporary=cp.with_suffix('.part')
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),
                            sample_rng=optimiser_rng.bit_generator.state,crop_rng=crop_rng.get_state(),step=step),temporary)
            temporary.replace(cp)
    return model


def real_outputs(model,writer,arm,seed,cohort,items):
    for row in items:
        data_item=cohort.load(row.domain,row.index)
        rgb=data_item.rgb
        h,w=data_item.hw
        im=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
        input=torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1)))[None].float()/255.
        with torch.inference_mode():
            pred,cam,_=model(input)
        zz=pred[0].exp().numpy()
        y,x=np.nonzero(positive(data_item.depth))
        pick=np.linspace(0,len(y)-1,min(8192,len(y))).round().astype(int)
        y,x=y[pick],x[pick]
        z=samples(zz,x,y,(h,w))
        gt=data_item.depth[y,x]
        r,a,d,b=quality(gt,z,0.)
        f=abs(float(cam[0,0])-np.log(data_item.K[0,0]/w))
        writer.writerow(dict(split='real_development',arm=arm,id=row.sample_id,group=row.group,
                             family=row.family,domain=row.domain,n=len(z),raw_absrel=r,
                             aligned_absrel=a,delta1=d,log_bias=b,log_focal_error=f,seed=seed))


def main(argc: int,*argv: str)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps',type=int,default=2400)
    ap.add_argument('--batch',type=int,default=8)
    ap.add_argument('--width',type=int,default=40)
    ap.add_argument('--seeds',type=int,nargs='+',default=[182,729])
    ap.add_argument('--seconds',type=int,default=10000)
    args=ap.parse_args(argv[1:])
    if args.width%8!=0:
        raise ValueError('Width must be divisible by 8')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+args.seconds
    digest=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H17-{digest}-{args.steps}-{args.width}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').is_file():
        return 0
    append_event(dict(stage='H17',status='started',source=digest,epoch_s=time.time()))
    save(out/'plan.json',dict(train_seed=10000000,internal_seed=20000000,outer_seed=30000000,
                              without_rgb_metadata=True,outer_cells=HELD,training_cells=CELLS,
                              steps=args.steps,seeds=args.seeds,batch_pairs=args.batch))
    train=bank(out,'bank_fit',4608,10000000,CELLS)
    inner=bank(out,'bank_dev',144,20000000,CELLS)
    outer=bank(out,'bank_held',420,30000000,HELD)
    real=discovery_rows()
    cohort=data.V5Cohort()
    with (out/'curves.csv').open('a',newline='') as curves,(out/'per_render.csv').open('w',newline='') as frames,(out/'per_frame.csv').open('w',newline='') as reals:
        trace=csv.DictWriter(curves,fieldnames=['arm','seed','step','fit_log_depth_loss','fit_camera_loss','fit_equivariance',
                                               'development_absrel','development_logmae','development_focal'])
        if curves.tell()==0:
            trace.writeheader()
        writer=csv.DictWriter(frames,fieldnames=['arm','seed','scene','cell','raw','aligned','delta1','log_focal_error'])
        writer.writeheader()
        real_writer=csv.DictWriter(reals,fieldnames=['split','arm','id','group','family','domain','n',
                                                     'raw_absrel','aligned_absrel','delta1','log_bias','log_focal_error','seed'])
        real_writer.writeheader()
        for seed in args.seeds:
            for arm in ARMS:
                model=run_policy(arm,seed,args,train,inner,out,trace,deadline)
                model.eval()
                with torch.inference_mode():
                    for i in range(0,len(outer[0]),12):
                        a,gt,K=(t[i:i+12] for t in outer)
                        depth,focal,_=model(a.float()/255.)
                        delta=depth-gt.float()
                        dr=delta-delta.flatten(1).median(1)[0][:,None,None]
                        for n in range(len(a)):
                            writer.writerow(dict(arm=arm,seed=seed,scene=i+n,cell=HELD[(i+n)%len(HELD)],
                                                 raw=float(delta[n].clamp(-7,7).expm1().abs().mean()),
                                                 aligned=float(dr[n].clamp(-7,7).expm1().abs().mean()),
                                                 delta1=float((delta[n].abs()<np.log(1.25)).float().mean()),
                                                 log_focal_error=float((focal[n,0]-K[n,0]).abs())))
                real_outputs(model,real_writer,arm,seed,cohort,real)
                frames.flush()
                reals.flush()
                curves.flush()
    event=dict(stage='H17',status='completed',source=digest,epoch_s=time.time(),wall_s=time.monotonic()-start,
               trainable_parameters=sum(p.numel() for p in model.parameters()),seeds=args.seeds,steps=args.steps,
               exposure_pairs_per_arm=args.steps*args.batch,train_scenes=len(train[0]),held_scenes=len(outer[0]),
               cpu=True,max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,bytes_downloaded=0,
               command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
