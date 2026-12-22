"""Matched monocular scale adaptation with spatial votes and material counterfactuals."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import atomic_weights, corpus, load_real, prepare, synthetic
from .nearfield import CELLS, HELD, render_pair
from .ray_learning import host_guard
from .rotation_adapt import swap_mib
from .virtual_camera import model_cpu

ARMS=('global','votes','counterfactual')
SEEDS=(499,1721)
TOKENS=432
FIT_START=1320000
FIT_COUNT=4096
HELD_START=1370000
WIDTH=192


class Gauge(nn.Module):
    def __init__(self, channels, cls):
        super().__init__()
        self.map=nn.Conv2d(channels+2,WIDTH,1)
        self.cls=nn.Linear(cls,WIDTH)
        self.trunk=nn.Sequential(
            nn.GroupNorm(16,WIDTH),nn.SiLU(),nn.Conv2d(WIDTH,WIDTH,3,padding=1),
            nn.GroupNorm(16,WIDTH),nn.SiLU(),nn.Conv2d(WIDTH,WIDTH,3,padding=1),
            nn.GroupNorm(16,WIDTH),nn.SiLU(),nn.Conv2d(WIDTH,2,1))
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)

    def forward(self,enc,log_depth,arm):
        x=enc['features']
        # The decoder's focal/shift solve already returns a CPU depth tensor.
        # Pool there as well so arbitrary image and token grids use the exact
        # adaptive average, including non-divisible grids on Apple MPS.
        geom=F.adaptive_avg_pool2d(log_depth[:,None],x.shape[-2:]).to(x.device)
        gauge=image_gauge(log_depth).to(x.device)
        local=geom-gauge[:,None,None,None]
        absolute=gauge[:,None,None,None].expand_as(local)
        tokens=self.map(torch.cat((x,local,absolute),1))+self.cls(enc['cls'])[:,:,None,None]
        local,spread=self.trunk(tokens).unbind(1)
        local=1.35*torch.tanh(local)
        spread=spread.clamp(-1.8,1.5)
        if arm=='global':
            estimate=local.mean((1,2))
        else:
            weight=torch.exp(-spread)
            estimate=(local*weight).sum((1,2))/weight.sum((1,2))
            for _ in range(2):
                robust=weight/(1.+((local-estimate[:,None,None])/.24).square()).sqrt()
                estimate=(local*robust).sum((1,2))/robust.sum((1,2))
        return estimate,local,spread


def image_gauge(log_depth):
    h,w=log_depth.shape[-2:]
    return log_depth[:,h//8:h-h//8,w//8:w-w//8].mean((1,2))


def render_input(seed,cell):
    rgb,z,K=render_pair(seed,cell)
    first,depth,_=prepare(rgb[0],z,K)
    second,_,_=prepare(rgb[1],z,K)
    return torch.cat((first,second)),depth.expand(2,-1,-1)


def photo_twin(sample,rng):
    rgb,z,_=sample
    gain=torch.from_numpy(rng.uniform(.65,1.33,(1,3,1,1)).astype(np.float32))
    gamma=float(rng.uniform(.85,1.14))
    return torch.cat((rgb,(rgb.pow(gamma)*gain).clamp(0.,1.))),z.expand(2,-1,-1)


def bank():
    fit,dev=corpus()
    train=[[load_real(r) for r in fit if r['dataset']==name] for name in sorted({r['dataset'] for r in fit})]
    hold=[(r['id'],r['dataset'],photo_twin(load_real(r),np.random.default_rng(555+i))) for i,r in enumerate(dev)]
    hold += [(f'near_{HELD_START+i}','near_render',render_input(HELD_START+i,cell)) for i,cell in enumerate(HELD)]
    return train,hold,fit,dev


def predict(model,x,device):
    with torch.no_grad():
        enc=ma.encode(model,x.to(device),TOKENS)
        dec=ma.decode(model,enc)
        recover=ma.recover_depth(dec['points'].cpu(),dec['mask'].cpu(),dec['log_scale'].cpu())
        depth=recover['depth'].clamp_min(.01)
    return enc,depth.log()


def objective(estimate,local,spread,base,truth,arm):
    valid=truth>0
    residual=(truth.clamp_min(.25).log()-base).clamp(-1.35,1.35)
    target=(residual*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    error=F.smooth_l1_loss(estimate,target.to(estimate.device),beta=.10,reduction='none')
    sigma=spread.mean((1,2))
    global_loss=(error*(-sigma).exp()+.4*sigma).mean()
    vote_loss=error.new_zeros(())
    pair_loss=error.new_zeros(())
    if arm!='global':
        grid=local.shape[-2:]
        support=F.adaptive_avg_pool2d(valid[:,None].float(),grid)[:,0]
        mean=F.adaptive_avg_pool2d((residual*valid)[:,None],grid)[:,0]/support.clamp_min(.001)
        v=F.smooth_l1_loss(local,mean.to(local.device),beta=.12,reduction='none')
        support=support.to(local.device)
        vote_loss=((v*(-spread).exp()+.4*spread)*support).sum()/support.sum().clamp_min(1)
    if arm=='counterfactual':
        aligned=image_gauge(base).to(estimate.device)+estimate
        pair_loss=F.smooth_l1_loss(aligned[:1],aligned[1:],beta=.095)
    return global_loss+.32*vote_loss+.45*pair_loss,(global_loss,vote_loss,pair_loss)


def score(model,head,arm,held,device):
    output=[]
    with torch.inference_mode():
        for key,domain,(images,z) in held:
            enc,base=predict(model,images,device)
            correction=base.new_zeros(len(base)) if head is None else head(enc,base,arm)[0].cpu()
            pred=(base+correction[:,None,None]).cpu().numpy()
            stock=base.cpu().numpy()
            truth=z.numpy()
            drift=float(np.mean(np.abs(pred[0]-pred[1])))
            before=float(np.mean(np.abs(stock[0]-stock[1])))
            for i in range(2):
                m=truth[i]>0
                raw,aligned,delta1,bias=quality(truth[i][m],np.exp(pred[i][m]),0.)
                output.append(dict(split='near_render' if domain=='near_render' else 'real_development',
                                   arm=arm,id=f'{key}_{i}',group=key,family=domain,n=int(m.sum()),raw_absrel=raw,
                                   aligned_absrel=aligned,delta1=delta1,log_bias=bias,
                                   pair_log_change=drift,baseline_pair_log_change=before,
                                   log_adjustment=float(correction[i].cpu())))
    return output


def run_arm(cfg,arm,seed,model,head_dims,train,held,out,device,deadline,swap,stop):
    name=f'{seed}-{arm}'
    detail=out/f'{name}.json'
    if detail.exists():
        return True
    torch.manual_seed(seed)
    head=Gauge(*head_dims).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=.01,foreach=False)
    curve=[]
    start=0
    cp=out/f'{name}.pt'
    if cp.exists():
        state=torch.load(cp,map_location='cpu',weights_only=True)
        start=state['step']
        curve=state['curve']
        head.load_state_dict(state['weights'])
        if 'optimizer' in state:
            opt.load_state_dict(state['optimizer'])
    for step in range(start,cfg.steps):
        if stop[0]:
            return False
        rng=np.random.default_rng(np.random.SeedSequence([seed,step]))
        mode=step%5
        if mode in (0,1):
            family=train[mode]
            x,z=photo_twin(family[int(rng.integers(len(family)))],rng)
        else:
            i=int(rng.integers(FIT_COUNT))
            if mode==2:
                x,z=photo_twin(synthetic(FIT_START+i,'ordinary'),rng)
            else:
                x,z=render_input(FIT_START+i,CELLS[i%len(CELLS)])
        enc,base=predict(model,x,device)
        opt.zero_grad(set_to_none=True)
        adjustment,local,sigma=head(enc,base,arm)
        loss,m=objective(adjustment,local,sigma,base,z,arm)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        values=[float(x.detach().cpu()) for x in (*m,loss,norm)]
        if not np.isfinite(values).all():
            raise FloatingPointError(f'Nonfinite scale head update {name}/{step}')
        opt.step()
        curve.append(dict(step=step+1,global_loss=values[0],vote_loss=values[1],pair_loss=values[2],
                          total=values[3],grad=values[4]))
        checkpoint=(step+1)%40==0 or step+1==cfg.steps or stop[0]
        if checkpoint:
            if cfg.stage=='H43':
                record=dict(step=step+1,curve=curve,weights={k:v.cpu() for k,v in head.state_dict().items()})
                if step+1!=cfg.steps:
                    record['optimizer']=opt.state_dict()
                atomic_weights(cp,record)
            print(f'{cfg.stage} {name} step {step+1}/{cfg.steps} global={values[0]:.4f}',flush=True)
        if checkpoint or step%10==0:
            host_guard(device,deadline,swap)
    save(detail,dict(arm=arm,seed=seed,rows=score(model,head.eval(),arm,held,device),
                     curve=curve,parameters=sum(p.numel() for p in head.parameters()),
                     checkpoint_sha=ma.sha256_file(cp) if cp.is_file() else None,
                     resources=host_guard(device,deadline,swap)))
    return True


def main(argc: int,*argv: str)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('H42','H43'),default='H43')
    p.add_argument('--steps',type=int,default=1000)
    args=p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    begin=time.monotonic()
    deadline=begin+14400
    device=torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS unavailable')
    swap=swap_mib()
    identity={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ('scale_votes.py','nearfield.py','ray_learning.py')}
    source=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    out=RUNS/f'{args.stage}-{source}-{args.steps}'
    out.mkdir(exist_ok=True)
    if args.stage=='H43' and not (RUNS/f'H42-{source}-5'/'done.json').exists():
        raise ValueError('H43 must follow a passing five-update pilot at the same source')
    stop=[False]

    def terminate(*_):
        stop[0]=True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,terminate)
    try:
        host_guard(device,deadline,swap)
        train,held,fit_rows,dev_rows=bank()
        model,base_sha=model_cpu('b')
        model.to(device).requires_grad_(False)
        enc,_=predict(model,held[0][2][0],device)
        dims=(enc['features'].shape[1],enc['cls'].shape[1])
        del enc
        seeds=SEEDS[:1] if args.stage=='H42' else SEEDS
        save(out/'protocol.json',dict(source=identity,base=base_sha,v5_code=code_identity(),steps=args.steps,
                                      tokens=TOKENS,arms=ARMS,seeds=seeds,fit=fit_rows,development=dev_rows,
                                      synthetic_fit=[FIT_START,FIT_START+FIT_COUNT-1],
                                      synthetic_development=[HELD_START,HELD_START+len(HELD)-1],
                                      procedure='Matched real and physically rendered pairs. Labels supply the loss only. Frozen relative shape and focal solve.'))
        if not (out/'baseline.json').exists():
            save(out/'baseline.json',score(model,None,'frozen',held,device))
        append_event(dict(stage=args.stage,status='started',source=source,epoch_s=time.time()))
        for seed in seeds:
            for arm in ARMS:
                if not run_arm(args,arm,seed,model,dims,train,held,out,device,deadline,swap,stop):
                    return 130
    except InterruptedError as error:
        print(str(error),flush=True)
        return 76
    data=[dict(seed='',**r) for r in json.loads((out/'baseline.json').read_text())]
    curves=[]
    for seed in seeds:
        for arm in ARMS:
            result=json.loads((out/f'{seed}-{arm}.json').read_text())
            data.extend(dict(seed=seed,**r) for r in result['rows'])
            curves.extend(dict(seed=seed,arm=arm,**r) for r in result['curve'])
    for file,rows in (('per_frame.csv',data),('curves.csv',curves)):
        with (out/file).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    result=dict(stage=args.stage,status='completed',source=source,wall_s=time.monotonic()-begin,
                epoch_s=time.time(),steps=args.steps,device='mps',command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
