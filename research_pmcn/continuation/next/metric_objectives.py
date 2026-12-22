"""Compare log-depth and raw-AbsRel scale supervision on more real scenes."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import rows as reserved_camera_rows
from ..run import RUNS, append_event, save
from .decoder_adapt import STAGED, atomic_weights, corpus, prepare
from .nearfield import CELLS
from .ray_learning import host_guard
from .rotation_adapt import swap_mib
from .scale_votes import Gauge, TOKENS, image_gauge, photo_twin, predict, render_input, score
from .virtual_camera import model_cpu

ARMS=('log_fit','raw_fit','raw_conservative','raw_paired')
SEEDS=(701,1931)
SCRATCH=data.RESEARCH/'.scratch'/'research_reset_s12'
FIT_RENDER=1650000
DEV_RENDER=1680000


def datasets():
    fit11,dev11=corpus()
    recorded=[dict(r,directory=str(STAGED),source=r['dataset']) for r in fit11+dev11]
    for part in ('replay','taskonomy'):
        doc=json.loads((SCRATCH/part/'manifest.json').read_text())
        if not doc['complete']:
            raise ValueError(f'Incomplete verified Session 12 {part} manifest')
        directory=SCRATCH/part/'prepared'
        for r in doc['samples']:
            if r['role']!='train':
                raise ValueError('An archived source included a non-training sample')
            recorded.append(dict(r,directory=str(directory),source=r['dataset']))
    preserve=reserved_camera_rows()
    for field in ('id','scene','rgb_sha256'):
        if {r[field] for r in preserve}&{r[field] for r in recorded}:
            raise ValueError(f'Scale training source overlaps a frozen H14 {field}')
    for field in ('id','rgb_sha256'):
        if len({r[field] for r in recorded})!=len(recorded):
            raise ValueError(f'Duplicate archive {field}')
    s11_dev={r['scene'] for r in dev11}
    pooled=defaultdict(lambda:defaultdict(list))
    for r in recorded:
        pooled[r['source']][r['scene']].append(r)
    fit={}
    development=[]
    for family,groups in sorted(pooled.items()):
        old={scene for scene in groups if scene in s11_dev}
        choices=sorted(set(groups)-old,key=lambda s:sha256(f'H51-dev:{family}:{s}'.encode()).digest())[:4]
        disjoint=old|set(choices)
        for scene in sorted(disjoint):
            r=min(groups[scene],key=lambda row:row['id'])
            development.append(r)
        fit[family]={scene:rows for scene,rows in groups.items() if scene not in disjoint}
    if set(fit)!= {'ARKitScenes','Argoverse2','Taskonomy'}:
        raise ValueError('Unexpected added training source coverage')
    if len({r['scene'] for r in development})!=len(development):
        raise ValueError('Overlap among development groups')
    return fit,development


@lru_cache(maxsize=48)
def load(directory,sid,digest):
    path=Path(directory)/f'{sid}.npz'
    if ma.sha256_file(path)!=digest:
        raise ValueError(f'Changed verified depth asset {sid}')
    with np.load(path,allow_pickle=False) as source:
        rgb,z,K=(source[key] for key in ('rgb','z','intrinsics'))
    return prepare(rgb,z,K)


def source_sample(row):
    return load(row['directory'],row['id'],row['staged_sha256'])


def mean_for_views(pixel,valid):
    return (pixel*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)


def objective(edit,sigma,base,labels,arm):
    d=base.to(edit.device)
    gt=labels.to(edit.device)
    valid=gt>0
    truth=gt.clamp_min(.25).log()
    adjusted=d+edit[:,None,None]
    stock_relative=(d-truth).exp()-1.
    relative=(adjusted-truth).exp()-1.
    baseline=mean_for_views((stock_relative.square()+1e-6).sqrt()-.001,valid)
    offset=mean_for_views((relative.square()+1e-6).sqrt()-.001,valid)
    gauge_target=mean_for_views(truth-d,valid).clamp(-1.35,1.35)
    gauge_error=F.smooth_l1_loss(edit,gauge_target,beta=.085,reduction='none')
    aux=(gauge_error.detach()*(-sigma).exp()+.35*sigma).mean()
    primary=gauge_error.mean() if arm=='log_fit' else offset.mean()
    extra=primary.new_zeros(())
    if arm=='raw_conservative':
        extra=.7*F.relu(offset-baseline-.002).mean()
    elif arm=='raw_paired':
        centres=image_gauge(base).to(edit.device)+edit
        extra=.35*F.smooth_l1_loss(centres[:1],centres[1:],beta=.095)
    return primary+.08*aux+extra,(primary,offset.mean(),aux,extra)


def schedule(arms,step,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,step]))
    which=step%4
    if which==3:
        index=int(rng.integers(4096))
        return render_input(FIT_RENDER+index,CELLS[index%len(CELLS)])
    families=sorted(arms)
    groups=arms[families[which]]
    keys=sorted(groups)
    epoch,index=divmod(step//4,len(keys))
    serial=np.random.default_rng(np.random.SeedSequence([seed,epoch,which])).permutation(len(keys))
    examples=groups[keys[int(serial[index])]]
    entry=examples[int(rng.integers(len(examples)))]
    return photo_twin(source_sample(entry),rng)


def arm_training(args,model,dimensions,arm,seed,training,held,out,device,deadline,swap,stop):
    tag=f'{seed}-{arm}'
    detail=out/f'{tag}.json'
    if detail.is_file():
        return True
    path=out/f'{tag}.pt'
    torch.manual_seed(seed)
    head=Gauge(*dimensions).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=2.9e-4,weight_decay=.012,foreach=False)
    curve=[]
    first=0
    if path.is_file():
        q=torch.load(path,weights_only=True,map_location='cpu')
        first=q['step']
        curve=q['curve']
        head.load_state_dict(q['weights'])
        if 'optimizer' in q:
            optimizer.load_state_dict(q['optimizer'])
    for step in range(first,args.steps):
        if stop[0]:
            return False
        views,z=schedule(training,step,seed)
        enc,base=predict(model,views,device)
        optimizer.zero_grad(set_to_none=True)
        edit,_,spread=head(enc,base,'global')
        loss,components=objective(edit,spread.mean((1,2)),base,z,arm)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),max_norm=1.)
        record=dict(step=step+1,loss=float(loss.detach().cpu()),grad=float(norm.detach().cpu()),
                    **dict(zip(('primary','raw','uncertainty','constraint'),[float(c.detach().cpu()) for c in components])))
        if not all(np.isfinite(v) for v in record.values()):
            raise FloatingPointError(f'Nonfinite metric objective {tag} at {step+1}')
        optimizer.step()
        curve.append(record)
        stored=(step+1)%50==0 or step+1==args.steps or stop[0]
        if stored:
            if args.stage=='H51':
                checkpoint=dict(step=step+1,weights={k:v.cpu() for k,v in head.state_dict().items()},curve=curve)
                if step+1!=args.steps:
                    checkpoint['optimizer']=optimizer.state_dict()
                atomic_weights(path,checkpoint)
            print(f'{args.stage} {tag} {step+1}/{args.steps} train raw={record["raw"]:.5f}',flush=True)
        if stored or step%10==0:
            host_guard(device,deadline,swap)
    out_rows=[dict(r,arm=arm) for r in score(model,head.eval(),'global',held,device)]
    save(detail,dict(seed=seed,arm=arm,curve=curve,rows=out_rows,
                     checkpoint_sha=ma.sha256_file(path) if path.is_file() else None,
                     resources=host_guard(device,deadline,swap)))
    return True


def main(argc:int,*argv:str)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('H50','H51'),default='H51')
    p.add_argument('--steps',type=int,default=1400)
    args=p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+14400
    device=torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS required')
    swap=swap_mib()
    files=('metric_objectives.py','scale_votes.py','nearfield.py','decoder_adapt.py')
    identity={name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    out=RUNS/f'{args.stage}-{source}-{args.steps}'
    out.mkdir(exist_ok=True)
    if args.stage=='H51' and not (RUNS/f'H50-{source}-4'/'done.json').is_file():
        raise ValueError('Complete the matching four-step H50 pilot')
    stop=[False]

    def terminate(*_):
        stop[0]=True

    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,terminate)
    try:
        host_guard(device,deadline,swap)
        train,dev=datasets()
        examples=[(r['id'],r['source'],photo_twin(source_sample(r),np.random.default_rng(2122+i)))
                  for i,r in enumerate(dev)]
        examples.extend((f'render_{DEV_RENDER+i}','near_render',render_input(DEV_RENDER+i,cell))
                        for i,cell in enumerate(('ordinary','close','round','busy_background','shiny','dark')))
        base,sha=model_cpu('b')
        base.to(device).requires_grad_(False)
        e,_=predict(base,examples[0][2][0],device)
        dimensions=(e['features'].shape[1],e['cls'].shape[1])
        del e
        seeds=SEEDS if args.stage=='H51' else SEEDS[:1]
        protocol=dict(source=source,source_files=identity,v5_code=code_identity(),frozen=sha,tokens=TOKENS,
                      arms=ARMS,seeds=seeds,steps=args.steps,training=train,development=dev,
                      synthetic_fit=[FIT_RENDER,FIT_RENDER+4095],synthetic_dev=[DEV_RENDER,DEV_RENDER+5],
                      rule='Matched global scale readout on frozen geometry. Real training groups from verified archives. No reserved fit.')
        path=out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=json.loads(json.dumps(protocol)):
            raise ValueError('H51 resume would change the frozen experiment protocol')
        if not path.is_file():
            save(path,protocol)
        if not (out/'baseline.json').exists():
            save(out/'baseline.json',score(base,None,'frozen',examples,device))
        append_event(dict(stage=args.stage,status='started',source=source,epoch_s=time.time()))
        for seed in seeds:
            for arm in ARMS:
                if not arm_training(args,base,dimensions,arm,seed,train,examples,out,device,deadline,swap,stop):
                    return 130
    except InterruptedError as error:
        print(str(error),flush=True)
        return 76
    rows=[dict(seed='',**v) for v in json.loads((out/'baseline.json').read_text())]
    curves=[]
    for seed in seeds:
        for arm in ARMS:
            card=json.loads((out/f'{seed}-{arm}.json').read_text())
            rows.extend(dict(seed=seed,**v) for v in card['rows'])
            curves.extend(dict(seed=seed,arm=arm,**v) for v in card['curve'])
    for file,records in (('per_frame.csv',rows),('curves.csv',curves)):
        with (out/file).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    result=dict(stage=args.stage,status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-start,device='mps',steps=args.steps,command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
