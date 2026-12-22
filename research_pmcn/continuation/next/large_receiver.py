"""H44 transfer the frozen small ray head's focal estimates to MoGe ViT-L."""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .replay_decoder import METRICS
from .replay_rays import frames
from .rotation_replay import split_depth
from .sunrgbd import read_sun
from .virtual_camera import decode, fov, model_cpu, norm_focal, recover, resize, samples

TOKENS=1800
LARGER=2250
FIXED_TAGS=('271-ray','883-ray')


def frozen_forecasts():
    optical=defaultdict(dict)
    provenance={}
    for stage in ('H36','H41'):
        matches=list(RUNS.glob(f'{stage}-*/done.json'))
        if len(matches)!=1:
            raise ValueError(f'Expected one verified completed {stage} run')
        file=matches[0].with_name('per_frame.csv')
        provenance[stage]=dict(path=str(file.relative_to(RUNS)),sha256=sha256(file.read_bytes()).hexdigest())
        with file.open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['arm']!='ray_metric':
                    continue
                tag=row['tag']
                if tag not in FIXED_TAGS or tag in optical[row['id']]:
                    raise ValueError('Unexpected ray-head forecast record')
                optical[row['id']][tag]=float(row['focal'])
    return optical,provenance


@torch.inference_mode()
def assess(model,row,rgb,z,K,forecast):
    image=resize(rgb)
    tick=time.monotonic()
    raw=decode(model,image,TOKENS)
    native,_,native_f=recover(raw)
    t0=time.monotonic()-tick
    h,w=native.shape
    native_f=norm_focal(native_f,h,w)
    _,shape=split_depth(native)
    truth_f=float(K[0,0]/rgb.shape[1])
    known,_,_=recover(raw,fov(truth_f))
    tick=time.monotonic()
    high,_,high_f=recover(decode(model,image,LARGER))
    t1=time.monotonic()-tick
    methods=[
        ('baseline','L1800',native,native_f,t0),
        ('higher_token_reference','L2250',high,norm_focal(high_f,h,w),t1),
        ('known_focal','L1800-known',known,truth_f,t0),
    ]
    for seed in FIXED_TAGS:
        estimate=forecast[seed]
        tick=time.monotonic()
        prompted,_,_=recover(raw,fov(estimate))
        recalc=t0+time.monotonic()-tick
        metric=np.exp(split_depth(prompted)[0]+shape)
        methods.extend([('ray_focal',seed,prompted,estimate,recalc),
                        ('ray_metric',seed,metric,estimate,recalc)])
    y,x=np.where(np.isfinite(z)&(z>=.15)&(z<=120.))
    if len(y)>24000:
        rng=np.random.default_rng(int(sha256(row.sample_id.encode()).hexdigest()[:8],16))
        ids=rng.choice(len(y),24000,False)
        y,x=y[ids],x[ids]
    result=[]
    for arm,tag,depth,lens,elapsed in methods:
        pp=samples(depth.astype(np.float32),x,y,z.shape)
        if not len(pp) or not np.isfinite(pp).all():
            raise FloatingPointError(f'{row.sample_id} {arm} lacks valid predictions')
        scores=quality(z[y,x],np.maximum(.01,pp),0.)
        result.append(dict(arm=arm,tag=tag,n=len(y),focal=lens,focal_gt=truth_f,
                           focal_error=abs(float(np.log(lens/truth_f))),
                           receiver_seconds=elapsed,nonpositive=float((pp<=0).mean()),
                           **dict(zip(METRICS,scores))))
    return result


def main(argc: int,*argv: str)->int:
    start=time.monotonic()
    deadline=start+2700
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H44-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    scenes,load=frames()
    more,load['SUN']=read_sun()
    scenes.extend(('SUN',r) for r in more)
    optics,provenance=frozen_forecasts()
    for _,r in scenes:
        if set(optics[r.sample_id])!=set(FIXED_TAGS):
            raise ValueError(f'Frozen forecast incomplete for {r.sample_id}')
    save(out/'protocol.json',dict(source=source,v5_code=code_identity(),receiver=data.BASE_SHA,
                                  tokens=TOKENS,higher_reference=LARGER,optical_pass_tokens=288,
                                  optics=provenance,cases=[dict(cohort=name,**vars(r)) for name,r in scenes],
                                  rule='Both fixed ray-head seeds. No fitting. Receiver latency excludes the small optical pass.'))
    todo=[(part,r) for part,r in scenes if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        device=torch.device('cpu')
        guard(device,deadline,preflight=True)
        model,_=model_cpu('l')
        for part,r in todo[:4]:
            rgb,z,K=load[part](r)
            values=assess(model,r,rgb,z,K,optics[r.sample_id])
            family=r.domain if part=='SUN' else r.family
            save(cache/f'{r.sample_id}.json',[dict(split=part,id=r.sample_id,group=r.group,family=family,**v)
                                               for v in values])
            print(f'H44 {part} {r.sample_id} raw AbsRel {values[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>4:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,p in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(p.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    record=dict(stage='H44',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(scenes),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
