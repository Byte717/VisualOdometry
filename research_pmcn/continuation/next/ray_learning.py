"""Learn camera optics from frozen image features under matched supervision."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import atomic_weights, corpus, guard, load_real, synthetic, warp_depth
from .paired_train import CELLS, HELD
from .projective import metric_only_response
from .rotation_adapt import swap_mib
from .virtual_camera import fov, model_cpu, norm_focal, recover

ARMS = ('scalar', 'ray', 'ray_equivariance')
SEEDS = (271, 883)
TOKENS = 288
TRAIN_START = 1240000
TRAIN_COUNT = 4096
HELD_START = 1260000
CHANNELS = 192


def uv_plane(h, w, device=None):
    y,x=torch.meshgrid((torch.arange(h,device=device)+.5)/h-.5,
                       (torch.arange(w,device=device)+.5)/w-.5,indexing='ij')
    return torch.stack((x,y),0)


def ray_fit(field):
    xy=uv_plane(*field.shape[-2:],field.device)[None]
    slope=(field*xy).mean((-2,-1))/xy.square().mean((-2,-1))
    intercept=field.mean((-2,-1))
    return torch.cat((slope,intercept),-1)


def ray_parameters(K):
    slope=torch.stack((K[:,0,0],K[:,1,1]),1).reciprocal()
    intercept=(.5-K[:,:2,2])*slope
    return torch.cat((slope,intercept),1)


def camera(coeff):
    m=coeff[:,:2]
    f=m.clamp(.18,7.).reciprocal()
    c=.5-coeff[:,2:]*f
    return torch.cat((f,c),1)


class Rays(nn.Module):
    def __init__(self, patch, cls):
        super().__init__()
        self.spatial = nn.Conv2d(patch+4,CHANNELS,1)
        self.global_context = nn.Linear(cls,CHANNELS)
        self.blocks = nn.Sequential(
            nn.GroupNorm(16,CHANNELS), nn.SiLU(),
            nn.Conv2d(CHANNELS,CHANNELS,3,padding=1),
            nn.GroupNorm(16,CHANNELS), nn.SiLU(),
            nn.Conv2d(CHANNELS,CHANNELS,3,padding=1),
            nn.GroupNorm(16,CHANNELS), nn.SiLU())
        self.readout = nn.Conv2d(CHANNELS,2,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, enc):
        feat=enc['features']
        xy=uv_plane(*feat.shape[-2:],feat.device)[None]
        coord=torch.cat((xy,torch.cos(2*torch.pi*xy)),1).expand(len(feat),-1,-1,-1)
        main=self.spatial(torch.cat((feat,coord),1)) + self.global_context(enc['cls'])[:,:,None,None]
        h,w=enc['image_hw']
        reference=feat.new_tensor([1.2,1.2*h/w])[None,:,None,None]
        return reference*xy + self.readout(self.blocks(main))


def pair_views(rgb,K,rng):
    span=float(rng.uniform(.58,.94))
    center=rng.uniform(-.45,.45,size=2)*(1-span)
    affine=torch.tensor([[[span,0.,2*center[0]],[0.,span,2*center[1]]]],dtype=torch.float32)
    grid=F.affine_grid(affine,rgb.shape,align_corners=False)
    crop=F.grid_sample(rgb,grid,mode='bilinear',align_corners=False)
    adjusted=K.clone()
    adjusted[:,:2,:2]/=span
    adjusted[:,:2,2]=.5+(K[:,:2,2]-.5-torch.from_numpy(center).to(K))/span
    return torch.cat((rgb,crop)),torch.cat((K,adjusted)),affine


def losses(field,K,affine,arm):
    fit=ray_fit(field)
    target=ray_parameters(K)
    # Normalize per-axis angular units by the true image extent to keep focal
    # scales comparable across camera systems and aspect ratios.
    extent=target[:,:2]
    metric=F.smooth_l1_loss((fit[:,:2]-extent)/extent,torch.zeros_like(extent),beta=.08)
    shift=(fit[:,2:]-target[:,2:])/extent
    optical=metric+1.5*F.smooth_l1_loss(shift,torch.zeros_like(shift),beta=.045)
    target_ray=uv_plane(*field.shape[-2:],field.device)[None]*extent[:,:,None,None]+target[:,2:,None,None]
    dense=F.smooth_l1_loss((field-target_ray)/extent[:,:,None,None],torch.zeros_like(field),beta=.045)
    equiv=field.new_zeros(())
    if arm=='ray_equivariance':
        grid=F.affine_grid(affine,field[:1].shape,align_corners=False)
        warped=torch.stack([warp_depth(field[0,j],grid) for j in range(2)])
        difference=(field[1]-warped)/extent[1,:,None,None]
        h,w=field.shape[-2:]
        inside=(grid[0].abs()<=grid.new_tensor([1.-1./w,1.-1./h])).all(-1)
        errors=F.smooth_l1_loss(difference,torch.zeros_like(difference),beta=.055,reduction='none')
        equiv=(errors*inside[None]).sum()/(2*inside.sum()).clamp_min(1)
    total=optical
    if arm!='scalar':
        total=total+.5*dense+.3*equiv
    return total, (optical,dense,equiv)


def host_guard(device,deadline,baseline_swap):
    # A waiting/working Session 12 numerical runner takes priority. The
    # scheduler releases the shared lock when this status is reported.
    if device.type=='mps':
        lines=subprocess.check_output(['/bin/ps','-Ao','comm,args'],text=True).splitlines()
        for line in lines:
            if ('python' in line.split(maxsplit=1)[0].lower() and
                any(f'research_reset.architecture_v1.s12.{module}' in line for module in ('train','evaluate'))):
                raise InterruptedError('Session 12 numerical work has priority')
        if swap_mib()-baseline_swap>512:
            raise MemoryError('Camera training exceeded 512 MiB swap growth')
    return guard(device,deadline)


def make_corpus():
    fit,held=corpus()
    train=[[load_real(r) for r in fit if r['dataset']==domain] for domain in sorted({r['dataset'] for r in fit})]
    dev=[(r['id'],r['dataset'],load_real(r)) for r in held]
    dev += [(f'sim_{HELD_START+i}','render',synthetic(HELD_START+i,cell)) for i,cell in enumerate(HELD)]
    return train,dev,fit,held


@torch.inference_mode()
def evaluate(model,head,dev,device):
    records=[]
    for key,domain,(rgb,gt,K) in dev:
        rng=np.random.default_rng(480+i_hash(key))
        images, intrinsics, matrix=pair_views(rgb,K,rng)
        h,w=gt.shape[-2:]
        grid=F.affine_grid(matrix,gt[:,None].shape,align_corners=False)
        warped=F.grid_sample(gt[:,None],grid,mode='nearest',align_corners=False)[:,0]
        ref=torch.cat((gt,warped)).numpy()
        encoded=ma.encode(model,images.to(device),TOKENS)
        decoded=ma.decode(model,encoded)
        if head is not None:
            predicted=camera(ray_fit(head(encoded))).cpu().numpy()
        raw={k:v.cpu() for k,v in decoded.items()}
        for view in range(len(ref)):
            one={k:v[view:view+1] for k,v in raw.items()}
            depth,mask,native=recover(one)
            native=norm_focal(native,h,w)
            target=intrinsics[view].numpy()
            estimate=float(predicted[view,0]) if head is not None else native
            centre=predicted[view,2:] if head is not None else [.5,.5]
            if head is None:
                prompted,pmask=depth,mask
            else:
                prompted,pmask,_=recover(one,fov(estimate))
            m=mask&pmask
            response=metric_only_response(depth,prompted,m) if np.any(m) else 0.
            z=ref[view]
            valid=z>0
            if not valid.any():
                raise ValueError(f'No labels on held camera view {key}')
            for method,d in (('native_geometry',prompted),('metric_only',depth*np.exp(response))):
                name=f'{key}_{view}'
                if not np.isfinite(d).all():
                    raise FloatingPointError(f'Invalid conditioned map {name}')
                metrics=quality(z[valid],np.maximum(.01,d[valid]),0.)
                records.append(dict(id=name,group=key,view='crop' if view else 'native',family=domain,method=method,
                                    focal_error=abs(float(np.log(estimate/target[0,0]))),
                                    center_error=float(np.linalg.norm(np.asarray(centre)-target[:2,2])),
                                    n=int(valid.sum()), raw_absrel=metrics[0],aligned_absrel=metrics[1],
                                    delta1=metrics[2],log_bias=metrics[3]))
    return records


def i_hash(text):
    return int(sha256(text.encode()).hexdigest()[:8],16)


def train_arm(args,arm,seed,model,head_info,train,dev,out,device,deadline,swap,stopping):
    tag=f'{seed}-{arm}'
    done=out/f'{tag}.json'
    if done.exists():
        return True
    host_guard(device,deadline,swap)
    torch.manual_seed(seed)
    head=Rays(*head_info).to(device)
    optim=torch.optim.AdamW(head.parameters(),lr=4e-4,weight_decay=.01,foreach=False)
    state=out/f'{tag}.pt'
    start=0
    curve=[]
    if state.exists():
        checkpoint=torch.load(state,map_location='cpu',weights_only=True)
        start=checkpoint['step']
        curve=checkpoint['curve']
        head.load_state_dict(checkpoint['weights'])
        if 'optimizer' in checkpoint:
            optim.load_state_dict(checkpoint['optimizer'])
        del checkpoint
    for step in range(start,args.steps):
        if stopping[0]:
            return False
        rng=np.random.default_rng(np.random.SeedSequence([seed,step]))
        if step%4<2:
            options=train[step%4]
            rgb,_,K=options[int(rng.integers(len(options)))]
        else:
            index=int(rng.integers(TRAIN_COUNT))
            rgb,_,K=synthetic(TRAIN_START+index,CELLS[index%len(CELLS)])
        x,k,matrix=(v.to(device) for v in pair_views(rgb,K,rng))
        optim.zero_grad(set_to_none=True)
        with torch.no_grad():
            enc=ma.encode(model,x,TOKENS)
        loss,parts=losses(head(enc),k,matrix,arm)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        terms=[float(v.detach().cpu()) for v in (*parts,loss,norm)]
        if not np.isfinite(terms).all():
            raise FloatingPointError(f'Non-finite optics update {tag}:{step}: {terms}')
        optim.step()
        curve.append(dict(step=step+1,optics=terms[0],rays=terms[1],equivariance=terms[2],total=terms[3],grad=terms[4]))
        flush=(step+1)%40==0 or step+1==args.steps or stopping[0]
        if flush:
            if args.stage=='H35':
                record=dict(step=step+1,curve=curve,weights={k:v.cpu() for k,v in head.state_dict().items()})
                if step+1!=args.steps:
                    record['optimizer']=optim.state_dict()
                atomic_weights(state,record)
            print(f'{args.stage} {tag} step {step+1}/{args.steps} focal/cx/cy loss {terms[0]:.5f}',flush=True)
        if flush or step%10==0:
            host_guard(device,deadline,swap)
    head.eval()
    save(done,dict(arm=arm,seed=seed,results=evaluate(model,head,dev,device),
                   curve=curve,parameters=sum(p.numel() for p in head.parameters()),
                   checkpoint_sha=ma.sha256_file(state) if state.is_file() else None,
                   resources=host_guard(device,deadline,swap)))
    return True


def main(argc: int, *argv: str) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('H34','H35'),default='H35')
    p.add_argument('--steps',type=int,default=1250)
    p.add_argument('--device',choices=('cpu','mps'),default='mps')
    args=p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+10800
    device=torch.device(args.device)
    if device.type=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS disabled or unavailable')
    swap=swap_mib() if device.type=='mps' else 0.
    digest=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'{args.stage}-{digest}-{args.device}-{args.steps}'
    out.mkdir(exist_ok=True)
    pilot=RUNS/f'H34-{digest}-{args.device}-5'/'done.json'
    if args.stage=='H35' and not pilot.is_file():
        raise ValueError('Run the same-source, same-backend H34 pilot first')
    stop=[False]

    def terminate(*_):
        stop[0]=True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,terminate)
    try:
        host_guard(device,deadline,swap)
        train,dev,fit,held=make_corpus()
        model,base_sha=model_cpu('b')
        model.to(device).requires_grad_(False)
        with torch.no_grad():
            shape=ma.encode(model,dev[0][2][0].to(device),TOKENS)
        features=(shape['features'].shape[1],shape['cls'].shape[1])
        del shape
        save(out/'protocol.json',dict(source=digest,baseline_sha=base_sha,v5_code=code_identity(),
                                      seeds=SEEDS,arms=ARMS,steps=args.steps,tokens=TOKENS,
                                      real_train=fit,real_dev=held,synthetic_train=[TRAIN_START,TRAIN_START+TRAIN_COUNT-1],
                                      synthetic_dev=[HELD_START,HELD_START+len(HELD)-1],
                                      rule='Same head, pairs and budget. Compare coefficient supervision with spatial ray supervision and crop equivariance.'))
        if not (out/'baseline.json').exists():
            save(out/'baseline.json',evaluate(model,None,dev,device))
        append_event(dict(stage=args.stage,status='started',source=digest,epoch_s=time.time()))
        seeds=SEEDS[:1] if args.stage=='H34' else SEEDS
        for seed in seeds:
            for arm in ARMS:
                if not train_arm(args,arm,seed,model,features,train,dev,out,device,deadline,swap,stop):
                    return 130
    except InterruptedError as exc:
        print(str(exc),flush=True)
        return 76
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,(tag,rows) in enumerate([('baseline',json.loads((out/'baseline.json').read_text()))]+[
                (arm,json.loads((out/f'{seed}-{arm}.json').read_text())['results']) for seed in seeds for arm in ARMS]):
            data=[dict(split=f'{"synthetic" if r["family"]=="render" else "real"}_{r["view"]}',
                       arm=f'{tag}_{r["method"]}',**r) for r in rows]
            writer=csv.DictWriter(stream,fieldnames=data[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(data)
    result=dict(stage=args.stage,status='completed',source=digest,epoch_s=time.time(),wall_s=time.monotonic()-start,
                device=args.device,steps=args.steps,command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
