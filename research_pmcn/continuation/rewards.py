"""H07: matched policy-gradient and differentiable iterative reconstruction."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from research_pmcn import data
from .geometry import positive
from .run import RUNS, append_event, check, input_records, quality, save

HORIZON = 3
TRAJECTORIES = 8
ACTIONS = torch.tensor([[0,0,0],[.14,0,0],[-.14,0,0],[0,.105,0],[0,-.105,0],[0,0,.12],[0,0,-.12]],
                       dtype=torch.float32)
SEEDS = (907, 2027, 4421)
ARMS = ('diff_smooth', 'rl_smooth', 'rl_verified')


def extract(rows, directory, deadline):
    cohort = data.V5Cohort()
    cache = directory / 'cache'
    cache.mkdir(exist_ok=True)
    records = []
    for i,row in enumerate(rows):
        if i % 8 == 0:
            check(deadline)
        path = cache / f'{row.sample_id}.npz'
        if not path.is_file():
            rgb,K,a,b,gt,pick,x,y,p,q,n = input_records(row,cohort)
            val = np.log(a[positive(a)])
            profile = np.quantile(val,[.1,.25,.5,.75,.9])
            lz = np.log(p)
            shape = np.clip(lz-profile[2],-2.5,2.5)
            tilt = ((y+.5)/rgb.shape[0]*2.-1).astype(np.float32)
            basis = np.c_[np.ones(len(p)),shape,tilt].astype(np.float32)
            image = cv2.resize(rgb,(12,8),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
            # Inputs derive only from RGB and dense frozen model maps.
            colour = np.r_[image.mean((0,1)),image.std((0,1))]
            coarse = np.mean(np.abs(cv2.Laplacian(np.log(a.clip(.01)),cv2.CV_32F)))
            contrast = np.mean(np.abs(cv2.Laplacian(image.mean(-1),cv2.CV_32F)))
            context = np.r_[profile,np.std(val),colour,coarse,contrast].astype(np.float32)
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, context=context,basis=basis,p=p,gt=gt,n=n)
            path.with_suffix('.part').replace(path)
        with np.load(path,allow_pickle=False) as obj:
            records.append({k:obj[k] for k in obj.files})
        if (i+1)%32 == 0:
            print(f'H07 feature records {i+1}/{len(rows)}',flush=True)
    return records


class Policy(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(18,width),nn.SiLU(),nn.Linear(width,width),
                                    nn.SiLU(),nn.Linear(width,len(ACTIONS)))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        with torch.no_grad():
            self.layers[-1].bias[0] = .35

    def forward(self,context,state,t):
        clock = torch.full((*state.shape[:-1],1),t/(HORIZON-1),device=state.device)
        return self.layers(torch.cat((context,state,clock),dim=-1))


def rollout(model, x, mode):
    B = len(x)
    G = 1 if mode=='greedy' else TRAJECTORIES
    state = torch.zeros((B,G,3))
    context = x[:,None].expand(B,G,-1)
    logprob = torch.zeros((B,G))
    entropy = torch.zeros((B,G))
    for t in range(HORIZON):
        logits = model(context,state,t)
        logp = logits.log_softmax(dim=-1)
        if mode=='greedy':
            choice = F.one_hot(logits.argmax(-1),len(ACTIONS)).float()
        elif mode=='diff_smooth':
            choice = F.gumbel_softmax(logits,tau=.85,hard=True,dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            choice = F.one_hot(action,len(ACTIONS)).float()
            logprob = logprob + dist.log_prob(action)
        entropy = entropy - (logp.exp()*logp).sum(dim=-1)
        state = state + choice @ ACTIONS
    return state,logprob,entropy/HORIZON


def verifier(states, points, truth, baseline, hard):
    change = torch.einsum('bgk,bpk->bgp',states,points)
    e = baseline[:,None] + change - truth[:,None]
    ratio = e.clamp(-8,8).expm1()
    raw = ratio.abs() if hard else (ratio.square()+1e-6).sqrt()-.001
    margin = np.log(1.25)-e.abs()
    within = (margin>=0).float() if hard else (margin/.04).sigmoid()
    P = truth.shape[-1]//2
    true_gap = truth[:,:P] - truth[:,P:2*P]
    pred = baseline[:,None]+change
    signed = (pred[:,:,:P]-pred[:,:,P:2*P])*true_gap[:,None].sign()
    gap = true_gap.abs() >= .16
    order = (signed>0).float() if hard else (signed/.05).sigmoid()
    order = (order*gap[:,None]).sum(-1)/gap.sum(1)[:,None].clamp_min(1)
    reward = -raw.mean(-1) + .16*within.mean(-1) + .045*order
    return reward,raw.mean(-1),within.mean(-1),order


def batch(records,indices,rng):
    all_x,all_points,all_truth,all_base = [],[],[],[]
    for i in indices:
        item = records[i]
        ids = rng.choice(len(item['p']),size=384,replace=len(item['p'])<384)
        all_x.append(item['context'])
        all_points.append(item['basis'][ids])
        all_truth.append(np.log(item['gt'][ids]))
        all_base.append(np.log(item['p'][ids]))
    return tuple(torch.from_numpy(np.stack(a)) for a in (all_x,all_points,all_truth,all_base))


def schedule(rows,indices):
    groups = defaultdict(lambda:defaultdict(list))
    for i in indices:
        groups[rows[i].family][rows[i].group].append(i)
    return {f:list(g.values()) for f,g in groups.items()}


def draw(groups,rng):
    fams = sorted(groups)
    chosen = []
    for f in rng.permutation(fams*(1+(12//len(fams))))[:12]:
        group = groups[f][rng.integers(len(groups[f]))]
        chosen.append(rng.choice(group))
    return chosen


def train(mode,seed,steps,rows,records,indices,trace,deadline,checkpoint):
    torch.manual_seed(seed)
    model = Policy()
    opt = torch.optim.AdamW(model.parameters(),lr=.0025)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00025)
    rng = np.random.default_rng(seed)
    groups = schedule(rows,indices)
    first = 1
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        decay.load_state_dict(state['scheduler'])
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        first = state['update']+1
    for step in range(first,steps+1):
        if step%35==1:
            check(deadline)
        x,b,g,p = batch(records,draw(groups,rng),rng)
        opt.zero_grad(set_to_none=True)
        states,logprob,entropy = rollout(model,x,mode)
        reward,raw,accuracy,order = verifier(states,b,g,p,mode=='rl_verified')
        if mode=='diff_smooth':
            loss = -reward.mean()-.004*entropy.mean()
        else:
            # A leave-one-out baseline across same-image trajectories.
            count=reward.shape[1]
            advantage=(reward-reward.mean(dim=1,keepdim=True)).detach()*count/(count-1)
            loss=-(advantage*logprob).mean()-.004*entropy.mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        decay.step()
        if step%12==0 or step==1:
            trace.writerow(dict(update=step,mode=mode,seed=seed,fit_raw=float(raw.mean().detach()),
                                fit_inlier=float(accuracy.mean().detach()),fit_order=float(order.mean().detach())))
        if step%60==0 or step==steps:
            tmp = checkpoint.with_suffix('.part')
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=decay.state_dict(),
                            torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,update=step),tmp)
            tmp.replace(checkpoint)
    return model


def main(argc: int, *argv: str) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=180)
    parser.add_argument('--seconds',type=int,default=1300)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    cfg=parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+cfg.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H07-{source}-{cfg.steps}'
    out.mkdir(exist_ok=True)
    append_event(dict(stage='H07',status='started',source=source,epoch_s=time.time()))
    rows=data.index()
    records=extract(rows,out,deadline)
    fields=('split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel','delta1',
            'log_bias','seed','scale_action','shape_action','tilt_action')
    with (out/'per_frame.csv').open('w',newline='') as stream,(out/'traces.csv').open('w',newline='') as traces:
        output=csv.DictWriter(stream,fieldnames=fields)
        output.writeheader()
        trace=csv.DictWriter(traces,fieldnames=('split','update','mode','seed','fit_raw','fit_inlier','fit_order'))
        trace.writeheader()
        for split,a,b in data.real_folds(rows):
            print(f'H07 {split} train={len(a)} held={len(b)}',flush=True)
            for seed in cfg.seeds:
                for mode in ('baseline',)+ARMS:
                    if mode=='baseline':
                        positions=np.zeros((len(b),3),dtype=np.float32)
                    else:
                        model=train(mode,seed,cfg.steps,rows,records,a,
                                    Prefix(trace,split),deadline,out/f'{split}-{seed}-{mode}.pt')
                        features=torch.from_numpy(np.stack([records[i]['context'] for i in b]))
                        with torch.inference_mode():
                            positions=rollout(model,features,'greedy')[0][:,0].numpy()
                    for j,i in enumerate(b):
                        item, row=records[i],rows[i]
                        correction=np.einsum('pi,i->p',item['basis'],positions[j])
                        raw,aligned,delta,bias=quality(item['gt'],item['p'],correction)
                        output.writerow(dict(split=split,arm=mode,id=row.sample_id,family=row.family,domain=row.domain,
                                             group=row.group,n=len(item['p']),input_count=int(item['n']),
                                             raw_absrel=raw,aligned_absrel=aligned,delta1=delta,log_bias=bias,seed=seed,
                                             scale_action=float(positions[j,0]),shape_action=float(positions[j,1]),
                                             tilt_action=float(positions[j,2])))
                    stream.flush()
                    traces.flush()
    event=dict(stage='H07',status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-start,
               trajectory_count=TRAJECTORIES,horizon=HORIZON,batch=12,steps=cfg.steps,
               model_parameters=sum(p.numel() for p in model.parameters()),mode='cached metric U, raw and aligned',
               seeds=cfg.seeds,bytes_downloaded=0,command=list(argv),checkpoint_sha=data.BASE_SHA)
    save(out/'done.json',event)
    append_event(event)
    return 0


class Prefix:
    def __init__(self,output,split):
        self.output,self.split=output,split

    def writerow(self,value):
        self.output.writerow(dict(split=self.split,**value))


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
