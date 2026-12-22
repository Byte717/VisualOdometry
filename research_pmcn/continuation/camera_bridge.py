"""H13: causal camera-shift intervention with separate metric and shape gates."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research_pmcn import data
from .geometry import positive
from .run import RUNS, append_event, check, from_map, quality, save

FIXED={
    'baseline':(0.,0.), 'known_K':(1.,1.), 'half_blend':(.5,.5),
    'only_metric_response':(1.,0.), 'only_shape_response':(0.,1.),
}
LEARNED=('single_gate','factorized_gate')


def load(row,cache):
    if row.origin=='v5':
        path=data.CACHE/'samples'/f'{row.sample_id}.npz'
        with np.load(path,allow_pickle=False) as f:
            raw,known,gt=(f[k] for k in ('A.vitl|unknown|final','A.vitl|known|final','gt'))
        with np.load(data.CACHE/'maps'/f'{row.sample_id}.npz',allow_pickle=False) as f:
            dense=f['A.vitl'].astype(np.float32)
        meta=cache[row.sample_id]['models']['A.vitl']
        offset=meta['metric_scale']*(meta['known']['shift']-meta['unknown']['shift'])
        counter=dense+offset
    else:
        path=data.S9/'fresh'/f'{row.sample_id}.npz'
        with np.load(path,allow_pickle=False) as f:
            ground=f['gt']
        with np.load(data.S9/'external_outputs'/f'{row.sample_id}_vitl.npz',allow_pickle=False) as f:
            if str(f['digest'])!=data.BASE_SHA or str(f['image_sha'])!=row.rgb_sha:
                raise ValueError(f'External baseline identity mismatch {row.sample_id}')
            dense,counter=f['U1800'],f['K1800']
        px=np.flatnonzero(positive(ground))
        px=px[np.linspace(0,len(px)-1,min(8192,len(px))).round().astype(int)]
        v,u=np.unravel_index(px,ground.shape)
        raw=from_map(dense,u,v,ground.shape)
        known=from_map(counter,u,v,ground.shape)
        gt=ground.ravel()[px]
        offset=None
    total=len(gt)
    valid=positive(raw)&positive(known)&positive(gt)
    room=positive(dense)&positive(counter)
    raw,known,gt=raw[valid],known[valid],gt[valid]
    if offset is not None:
        if not np.allclose(known-raw,offset,atol=1e-3,rtol=.002):
            raise ArithmeticError(f'Non-additive camera intervention at {row.sample_id}')
    log_shape_shift=np.log(counter[room])-np.log(dense[room])
    magnitude=float(log_shape_shift.mean())
    out_shift=np.log(known)-np.log(raw)
    lg=np.log(dense[room])
    feature=np.array([1.,magnitude,abs(magnitude),np.std(log_shape_shift),
                      np.mean(lg),np.std(lg)],dtype=np.float32)
    return dict(raw=raw,gt=gt,target=np.log(gt)-np.log(raw),magnitude=magnitude,
                shape=out_shift-magnitude,x=feature,total=total,delta=offset)


def fit(rows, records, train, model):
    groups=Counter(rows[i].group for i in train)
    families=Counter({rows[i].group:rows[i].family for i in train}.values())
    frame_weights=np.array([1/groups[rows[i].group]/families[rows[i].family] for i in train])
    frame_weights/=frame_weights.sum()
    context=np.stack([records[i]['x'] for i in train]).astype(np.float64)
    z=[]
    for i in train:
        row=records[i]
        ix=np.linspace(0,len(row['raw'])-1,640).round().astype(int)
        z.append((row['target'][ix],row['shape'][ix],row['magnitude']))
    target,shape,mag=(np.stack(v) for v in zip(*z))
    def value(weight):
        if model=='single_gate':
            design=np.einsum('ni,i->n',context,weight)
            beta=alpha=expit(design)
        else:
            design=np.einsum('ni,ki->nk',context,weight.reshape(2,-1))
            alpha,beta=expit(design).T
        error=alpha[:,None]*mag[:,None]+beta[:,None]*shape-target
        absolute=np.expm1(error.clip(-5,5))
        loss=np.sqrt(absolute**2+1e-5).mean(1)
        return np.dot(loss,frame_weights)+.0008*np.sum(weight[1:]**2)
    width=context.shape[1]
    params=np.zeros(width*(1 if model=='single_gate' else 2))
    params[::width]=1.0
    result=minimize(value,params,method='L-BFGS-B',bounds=[(-4.,4.)]*len(params),
                    options={'maxiter':60,'ftol':1e-9})
    if not np.isfinite(result.x).all():
        raise ArithmeticError('Nonfinite camera gate')
    return result.x, bool(result.success)


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=int,default=420)
    cfg=parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    start=time.monotonic()
    deadline=start+cfg.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H13-{source}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        return 0
    append_event(dict(stage='H13',status='started',source=source,epoch_s=time.time()))
    rows=data.index()
    meta={}
    for line in (data.CACHE/'records.jsonl').read_text().splitlines():
        m=json.loads(line)
        meta[f'{m["domain"]}_{m["index"]:03d}']=m
    records=[]
    for i,row in enumerate(rows):
        if i%16==0:
            check(deadline)
        records.append(load(row,meta))
    fields=['split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel','delta1',
            'log_bias','scale_gate','shape_gate','label_free_global_log_shift']
    params={}
    with (out/'per_frame.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        for split,train,test in data.real_folds(rows):
            check(deadline)
            learned={arm:fit(rows,records,train,arm) for arm in LEARNED}
            params[split]={a:dict(weights=p.tolist(),optimizer_converged=c) for a,(p,c) in learned.items()}
            for i in test:
                row,rec=rows[i],records[i]
                for arm in tuple(FIXED)+LEARNED:
                    if arm in FIXED:
                        a,b=FIXED[arm]
                    elif arm=='single_gate':
                        a=b=float(expit(np.dot(learned[arm][0],rec['x'])))
                    else:
                        a,b=expit(np.einsum('ki,i->k',learned[arm][0].reshape(2,-1),rec['x']))
                    dx=a*rec['magnitude']+b*rec['shape']
                    raw,aligned,delta,bias=quality(rec['gt'],rec['raw'],dx)
                    w.writerow(dict(split=split,arm=arm,id=row.sample_id,family=row.family,domain=row.domain,
                                    group=row.group,n=len(rec['raw']),input_count=rec['total'],raw_absrel=raw,
                                    aligned_absrel=aligned,delta1=delta,log_bias=bias,scale_gate=a,shape_gate=b,
                                    label_free_global_log_shift=rec['magnitude']))
            stream.flush()
    save(out/'fit.json',params)
    event=dict(stage='H13',status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-start,
               mode='single RGB with known intrinsics as an intervention; U comparator',samples=len(rows),
               command=list(argv),bytes_downloaded=0,baseline_sha=data.BASE_SHA)
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
