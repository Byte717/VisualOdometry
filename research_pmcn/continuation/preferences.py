"""H12: verifier-guided final-reconstruction selection after sequential no-op collapse."""

import argparse
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .adversarial import CELLS, HOLDOUT, MetricCNN
from .reprojection import BASELINE, gather, make_bank, score, verifier
from .resources import guard_thermal
from .rewards import ACTIONS, HORIZON
from .run import RUNS, append_event, check, save

ARMS = ('expected_metric', 'verified_supervision', 'verified_preference')
PROPOSALS = 12
BETA = .7


class CandidateScores(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(18,48), nn.SiLU(), nn.Linear(48,32), nn.SiLU(), nn.Linear(32,1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def reference(states):
        return -.38*states.square().sum(dim=-1)/(.14**2)

    def forward(self,x,states):
        ctx=x[:,None].expand(-1,states.shape[1],-1)
        features=torch.cat((ctx,states,states.abs().sum(-1,keepdim=True)),dim=-1)
        return self.network(features)[:,:,0]+self.reference(states)


def terminal_states():
    ids=torch.tensor(list(product(range(len(ACTIONS)),repeat=HORIZON)))
    value=ACTIONS[ids].sum(1).round(decimals=5)
    distinct=torch.unique(value,dim=0)
    return torch.cat((torch.zeros((1,3)),distinct[distinct.abs().sum(-1)>1e-7]))


def train(arm,seed,steps,reconstructions,frames,out,deadline,trace,sampling=None):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=CandidateScores()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    path=out/f'{seed}-{arm}.pt'
    first=1
    if path.exists():
        resume=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(resume['weights'])
        opt.load_state_dict(resume['optimizer'])
        schedule.load_state_dict(resume['schedule'])
        rng.bit_generator.state=resume['rng']
        first=resume['step']+1
    for step in range(first,steps+1):
        if step%30==1:
            check(deadline)
            guard_thermal()
        data=gather(frames,rng.choice(len(frames),size=12,replace=False,p=sampling),384,rng)
        candidates=np.stack([np.r_[0,rng.choice(len(reconstructions)-1,PROPOSALS-1,replace=False)+1]
                             for _ in range(len(data[0]))])
        states=reconstructions[candidates]
        with torch.no_grad():
            hard, raw, warp=verifier(states,data,'rl_hard')
            smooth,_,_=verifier(states,data,'rl_reproject_smooth')
            winner=hard.argmax(1)
            loser=hard.argmin(1)
        logits=model(data[0],states)
        if arm=='expected_metric':
            loss=-(logits.softmax(1)*smooth).sum(1).mean()
        elif arm in ('verified_supervision','metric_supervision'):
            if arm=='metric_supervision':
                winner=raw.argmin(1)
            loss=F.cross_entropy(logits,winner)
        else:
            ratio=logits-model.reference(states)
            gain=torch.gather(ratio,1,winner[:,None])-torch.gather(ratio,1,loser[:,None])
            loss=-F.logsigmoid(BETA*gain).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        if not torch.isfinite(norm):
            raise ArithmeticError(f'Nonfinite gradients {arm} {step}')
        opt.step()
        schedule.step()
        if step%25==0:
            with torch.no_grad():
                p=logits.softmax(1)
                trace.writerow(dict(seed=seed,arm=arm,step=step,loss=float(loss),
                                    expected_raw=float((p*raw).sum(1).mean()),
                                    expected_warp=float((p*warp).sum(1).mean())))
        if step%100==0 or step==steps:
            temp=path.with_suffix('.part')
            torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),schedule=schedule.state_dict(),
                            rng=rng.bit_generator.state,step=step),temp)
            temp.replace(path)
    return model


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=650)
    parser.add_argument('--seconds',type=int,default=1800)
    parser.add_argument('--seeds',type=int,nargs='+',default=[718,2621,4293])
    args=parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start=time.monotonic()
    deadline=start+args.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H12-{source}-{args.steps}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        return 0
    append_event(dict(stage='H12',status='started',source=source,epoch_s=time.time()))
    checkpoint=torch.load(BASELINE,weights_only=True,map_location='cpu')
    frozen=MetricCNN(32)
    frozen.load_state_dict(checkpoint['model'])
    frozen.eval()
    train_views=make_bank(frozen,CELLS,42,944_000_000,deadline)
    held=make_bank(frozen,HOLDOUT,48,970_000_000,deadline)
    states=terminal_states()
    fields=('arm','readout','seed','cell','scene','raw','aligned','delta1','warp_rate','scale','shape','tilt')
    with (out/'per_render.csv').open('w',newline='') as stream,(out/'curves.csv').open('a',newline='') as c:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        trace=csv.DictWriter(c,fieldnames=('seed','arm','step','loss','expected_raw','expected_warp'))
        if c.tell()==0:
            trace.writeheader()
        for seed in args.seeds:
            for arm in ('baseline',)+ARMS:
                print(f'H12 seed={seed} {arm}',flush=True)
                if arm=='baseline':
                    positions=np.zeros((len(held),3),dtype=np.float32)
                    assignments={'map':positions,'mean':positions}
                else:
                    model=train(arm,seed,args.steps,states,train_views,out,deadline,trace)
                    with torch.inference_mode():
                        x=torch.from_numpy(np.stack([r['context'] for r in held]))
                        values=model(x,states[None].expand(len(x),-1,-1))
                        p=values.softmax(1)
                        assignments={'map':states[values.argmax(1)].numpy(),'mean':(p@states).numpy()}
                for readout,positions in assignments.items():
                    for r,s in zip(held,positions):
                        raw,aligned,d1,warp=score(r,s)
                        arm_name=arm if readout=='map' else f'{arm}_mean'
                        writer.writerow(dict(arm=arm_name,readout=readout,seed=seed,cell=r['cell'],scene=r['seed'],
                                             raw=raw,aligned=aligned,delta1=d1,warp_rate=warp,scale=float(s[0]),
                                             shape=float(s[1]),tilt=float(s[2])))
                stream.flush()
                c.flush()
    record=dict(stage='H12',status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-start,
                steps=args.steps,seeds=args.seeds,baseline_sha=sha256(BASELINE.read_bytes()).hexdigest(),
                controlled_proposals=PROPOSALS,terminal_states=len(states),held_views=len(held),
                fitting_views=len(train_views),command=list(argv),bytes_downloaded=0)
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
