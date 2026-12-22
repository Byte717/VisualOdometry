"""H10: hard camera-reprojection rewards with fixed label-side support."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .adversarial import CELLS, HOLDOUT, MetricCNN, WIDTH, render
from .resources import guard_thermal
from .rewards import ACTIONS, HORIZON, TRAJECTORIES, Policy, rollout
from .run import RUNS, append_event, check, save

BASELINE = RUNS/'H05-eee1851a91cc1bdc-300-32'/'44-uniform.pt'
SHIFTS = (-.32,-.12,.12,.32)
ARMS = ('diff_metric','diff_reproject','rl_hard','rl_reproject_smooth')


def focal(seed,cell):
    lo,hi=.73,1.05
    if cell in ('wide','wide_deep'):
        lo,hi=.46,.68
    if cell=='narrow':
        lo,hi=1.13,1.50
    if cell=='extreme_fov':
        lo,hi=.34,.44
    return WIDTH*np.random.default_rng(seed).uniform(lo,hi)


def projection_support(log_depth, fx):
    """Visible source samples based only on exact ground truth geometry."""
    yy, xx = np.mgrid[:log_depth.shape[0], :log_depth.shape[1]]
    z=np.exp(log_depth)
    offsets=np.asarray(SHIFTS,dtype=np.float32)*fx
    q = xx[None]-offsets[:,None,None]/z[None]
    ok=np.zeros(q.shape,dtype=bool)
    for k,destination in enumerate(q):
        index=np.rint(destination).astype(int)
        in_image=(destination>=-.5)&(destination<log_depth.shape[1]-.5)
        in_image &= (index>=0)&(index<log_depth.shape[1])
        iy,ix=yy[in_image],index[in_image]
        target=np.full(z.shape,np.inf,dtype=np.float32)
        np.minimum.at(target,(iy,ix),z[in_image])
        ok[k]=in_image & (z<=target[yy,index.clip(0,log_depth.shape[1]-1)]*1.025)
    return q.astype(np.float32),ok,offsets


def make_bank(model,case,per_cell,anchor,deadline):
    out=[]
    for i,name in enumerate(case):
        check(deadline)
        guard_thermal()
        seeds=list(range(anchor+i*1_000,anchor+i*1_000+per_cell))
        all_views=[render(seed,name) for seed in seeds]
        image = torch.from_numpy(np.stack([x[0] for x in all_views]))
        with torch.inference_mode():
            predicted=torch.cat([model(x) for x in image.split(16)]).numpy()
        for j, seed in enumerate(seeds):
            rgb,gt = all_views[j]
            base = predicted[j]
            q,visible,offset=projection_support(gt,focal(seed,name))
            h,w=gt.shape
            y,x=np.mgrid[:h,:w]
            p=np.quantile(base,[.1,.25,.5,.75,.9])
            shape=np.clip(base-p[2],-2.5,2.5)
            v=np.stack([np.ones_like(base),shape,(y+.5)/h*2-1],axis=-1)
            context=np.r_[p,base.std(),rgb.mean((1,2)),rgb.std((1,2)),
                          np.abs(cv2.Laplacian(base,cv2.CV_32F)).mean(),
                          np.abs(cv2.Laplacian(rgb.mean(0),cv2.CV_32F)).mean()].astype(np.float32)
            out.append(dict(context=context,basis=v.reshape(-1,3).astype(np.float32),truth=gt.ravel(),
                            initial=base.ravel(),q=q.reshape(len(SHIFTS),-1),valid=visible.reshape(len(SHIFTS),-1),
                            offset=offset,x=x.ravel().astype(np.float32),seed=seed,cell=name))
    return out


def verifier(state, data, kind):
    _,basis,gt,base,uv,valid,offset,pixel=data
    absolute=base[:,None]+torch.einsum('bgk,bpk->bgp',state,basis)
    error=absolute-gt[:,None]
    metric=(error.clamp(-7,7).expm1().square()+1e-6).sqrt().mean(-1)-.001
    pred_uv=pixel[:,None,None]-offset[:,None,:,None]*torch.exp(-absolute[:,:,None])
    warp_error=(pred_uv-uv[:,None]).abs()
    if kind=='rl_hard':
        agreement=((warp_error<1.) & (pred_uv>=-.5) & (pred_uv<WIDTH-.5)).float()
    else:
        agreement=((1.-warp_error)/.28).sigmoid() * ((pred_uv+.5)/.2).sigmoid() * ((WIDTH-.5-pred_uv)/.2).sigmoid()
    warp=(agreement*valid[:,None]).sum(dim=(-2,-1))/valid.sum(dim=(-2,-1))[:,None].clamp_min(1)
    return -metric + (.17 * warp if kind!='diff_metric' else 0.),metric,warp


def gather(bank,inds,points,rng):
    combined=[]
    for i in inds:
        r=bank[i]
        p=rng.choice(len(r['initial']),size=points,replace=False)
        combined.append((r['context'],r['basis'][p],r['truth'][p],r['initial'][p],r['q'][:,p],
                         r['valid'][:,p],r['offset'],r['x'][p]))
    return tuple(torch.from_numpy(np.stack(xs)) for xs in zip(*combined))


def optimize(arm,seed,steps,frames,out,deadline,trace):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    policy=Policy()
    optimizer=torch.optim.AdamW(policy.parameters(),lr=.0025)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0002)
    savefile=out/f'{seed}-{arm}.pt'
    step_start=1
    if savefile.exists():
        prior=torch.load(savefile,map_location='cpu',weights_only=True)
        policy.load_state_dict(prior['policy'])
        optimizer.load_state_dict(prior['optimizer'])
        scheduler.load_state_dict(prior['schedule'])
        rng.bit_generator.state=prior['np_rng']
        torch.set_rng_state(prior['torch_rng'])
        step_start=prior['step']+1
    for step in range(step_start,steps+1):
        if step%25==1:
            check(deadline)
            guard_thermal()
        data=gather(frames,rng.choice(len(frames),size=12,replace=False),384,rng)
        optimizer.zero_grad(set_to_none=True)
        state,logp,entropy=rollout(policy,data[0],'diff_smooth' if arm.startswith('diff') else 'rl_verified')
        reward,raw,warp=verifier(state,data,arm)
        if arm.startswith('diff'):
            loss=-reward.mean()
        else:
            centred=(reward-reward.mean(1,keepdim=True)).detach()*TRAJECTORIES/(TRAJECTORIES-1)
            loss=-(centred*logp).mean()
        (loss-.003*entropy.mean()).backward()
        nn_clip=torch.nn.utils.clip_grad_norm_(policy.parameters(),2.)
        if not torch.isfinite(nn_clip):
            raise ArithmeticError(f'Nonfinite gradient {arm} {step}')
        optimizer.step()
        scheduler.step()
        if step%20==0:
            trace.writerow(dict(arm=arm,seed=seed,step=step,fit_raw=float(raw.mean().detach()),
                                fit_warp=float(warp.mean().detach())))
        if step%100==0 or step==steps:
            tmp=savefile.with_suffix('.part')
            torch.save(dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),schedule=scheduler.state_dict(),
                            np_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),step=step),tmp)
            tmp.replace(savefile)
    return policy


def score(frame,coeff):
    y=frame['initial']+np.einsum('ni,i->n',frame['basis'],coeff)
    e=y-frame['truth']
    candidate=frame['x'][None]-frame['offset'][:,None]*np.exp(-y[None])
    works=(np.abs(candidate-frame['q'])<1)&(candidate>=-.5)&(candidate<WIDTH-.5)&frame['valid']
    return (float(np.abs(np.expm1(e)).mean()),
            float(np.abs(np.expm1(e-np.median(e))).mean()),
            float((np.abs(e)<np.log(1.25)).mean()),float(works.sum()/frame['valid'].sum()))


def ceiling(bank):
    reachable=torch.unique(ACTIONS[torch.tensor(list(product(range(len(ACTIONS)),repeat=HORIZON)))].sum(1).round(decimals=5),dim=0).numpy()
    results={}
    for frame in bank:
        table=np.array([score(frame,s) for s in reachable])
        results[frame['seed']]=(float(table[:,0].min()),float(table[:,-1].max()),len(reachable))
    return results


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=420)
    parser.add_argument('--seeds',type=int,nargs='+',default=[411, 889, 2423])
    parser.add_argument('--seconds',type=int,default=1800)
    cfg=parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start=time.monotonic()
    deadline=start+cfg.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H10-{source}-{cfg.steps}'
    out.mkdir(exist_ok=True)
    append_event(dict(stage='H10',status='started',source=source,epoch_s=time.time()))
    mdl=MetricCNN(32)
    old=torch.load(BASELINE,weights_only=True,map_location='cpu')
    mdl.load_state_dict(old['model'])
    mdl.eval()
    train=make_bank(mdl,CELLS,36,910_000_000,deadline)
    test=make_bank(mdl,HOLDOUT,42,936_000_000,deadline)
    bounds=ceiling(test)
    with (out/'per_render.csv').open('w',newline='') as stream,(out/'curves.csv').open('w',newline='') as c:
        writer=csv.DictWriter(stream,fieldnames=('arm','seed','scene','cell','raw','aligned','delta1','warp_rate',
                                                'oracle_best_possible_absrel','oracle_best_possible_warp',
                                                'reachable_actions','scale','shape','tilt'))
        writer.writeheader()
        trace=csv.DictWriter(c,fieldnames=('arm','seed','step','fit_raw','fit_warp'))
        trace.writeheader()
        for seed in cfg.seeds:
            for action in ('baseline',)+ARMS:
                print(f'H10 {seed} {action}',flush=True)
                if action=='baseline':
                    state=np.zeros((len(test),3),dtype=np.float32)
                else:
                    model=optimize(action,seed,cfg.steps,train,out,deadline,trace)
                    with torch.inference_mode():
                        state=rollout(model,torch.from_numpy(np.stack([r['context'] for r in test])),'greedy')[0][:,0].numpy()
                for r,s in zip(test,state):
                    raw,aligned,delta,warp=score(r,s)
                    a,b,count=bounds[r['seed']]
                    writer.writerow(dict(arm=action,seed=seed,scene=r['seed'],cell=r['cell'],raw=raw,aligned=aligned,
                        delta1=delta,warp_rate=warp,oracle_best_possible_absrel=a,oracle_best_possible_warp=b,
                        reachable_actions=count,scale=float(s[0]),shape=float(s[1]),tilt=float(s[2])))
                stream.flush()
                c.flush()
    event=dict(stage='H10',status='completed',source=source,wall_s=time.monotonic()-start,epoch_s=time.time(),
               baseline_sha=sha256(BASELINE.read_bytes()).hexdigest(),seed=cfg.seeds,
               steps=cfg.steps,training_views=len(train),held_views=len(test),
               trajectories=TRAJECTORIES,horizon=HORIZON,bytes_downloaded=0,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
