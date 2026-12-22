"""H15: transfer complete-reconstruction selection to archived metric RGB-D."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from .invariance import group_weights
from .preferences import terminal_states, train
from .reprojection import SHIFTS, WIDTH
from .resources import guard_thermal
from .run import RUNS, append_event, check, input_records, quality, save

ARMS=('expected_metric','metric_supervision','verified_supervision')


def prepare(out,rows,deadline):
    cache=out/'cache'
    cache.mkdir(exist_ok=True)
    cohort=data.V5Cohort()
    result=[]
    for i,row in enumerate(rows):
        if i%12==0:
            check(deadline)
            guard_thermal()
        path=cache/f'{row.sample_id}.npz'
        if not path.exists():
            rgb,K,a,b,gt,pick,u,v,p,q,n=input_records(row,cohort)
            h,w=rgb.shape[:2]
            log=np.log(a[a>.001])
            profile=np.quantile(log,[.1,.25,.5,.75,.9])
            scene=(np.log(p)-profile[2]).clip(-2.5,2.5)
            tilt=((v+.5)/h*2.-1).astype(np.float32)
            basis=np.c_[np.ones(len(p)),scene,tilt].astype(np.float32)
            rgb_small=cv2.resize(rgb,(12,8),interpolation=cv2.INTER_AREA).astype(np.float32)/255
            d=np.abs(cv2.Laplacian(np.log(a.clip(.01)),cv2.CV_32F)).mean()
            d_rgb=np.abs(cv2.Laplacian(rgb_small.mean(-1),cv2.CV_32F)).mean()
            features=np.r_[profile,np.std(log),rgb_small.mean((0,1)),rgb_small.std((0,1)),d,d_rgb].astype(np.float32)
            fx=K[0,0]*WIDTH/w
            offset=np.asarray(SHIFTS,dtype=np.float32)*fx
            x=((u+.5)*WIDTH/w-.5).astype(np.float32)
            target=x[None]-offset[:,None]/gt[None]
            supported=(target>=-.5)&(target<WIDTH-.5)
            # These are labeled 3D points, not a dense true second view.
            # Bounds and verification support derive from labels during training.
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as stream:
                np.savez_compressed(stream,context=features,basis=basis,truth=np.log(gt),initial=np.log(p),
                                    q=target,valid=supported,offset=offset,x=x,gt=gt,p=p,n=n)
            tmp.replace(path)
        with np.load(path,allow_pickle=False) as f:
            result.append({k:f[k] for k in f.files})
    return result


def benchmark(out,rows,records,times,seeds,deadline):
    columns=('split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel',
             'delta1','log_bias','seed','scale_action','shape_action','tilt_action')
    states=terminal_states()
    with (out/'per_frame.csv').open('w',newline='') as file,(out/'curves.csv').open('a',newline='') as curves:
        writer=csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        traced=csv.DictWriter(curves,fieldnames=['split','seed','arm','step','loss','expected_raw','expected_warp'])
        if curves.tell()==0:
            traced.writeheader()
        for split,fit,hold in data.real_folds(rows):
            check(deadline)
            guard_thermal()
            output=out/split
            output.mkdir(exist_ok=True)
            print(f'H15 {split} fit={len(fit)} test={len(hold)}',flush=True)
            factors=group_weights(fit,rows)
            train_records=[records[i] for i in fit]
            x=torch.from_numpy(np.stack([records[i]['context'] for i in hold]))
            for seed in seeds:
                for method in ('baseline',)+ARMS:
                    if method=='baseline':
                        positions=np.zeros((len(hold),3),dtype=np.float32)
                        assignments={'baseline':positions,'baseline_mean':positions}
                    else:
                        model=train(method,seed,times,states,train_records,output,deadline,Tracer(traced,split),factors)
                        with torch.inference_mode():
                            scores=model(x,states[None].expand(len(x),-1,-1))
                            assignments={method:states[scores.argmax(1)].numpy(),
                                         f'{method}_mean':(scores.softmax(1)@states).numpy()}
                    for arm,positions in assignments.items():
                        for i,pos in zip(hold,positions):
                            row,rec=rows[i],records[i]
                            correction=np.einsum('ni,i->n',rec['basis'],pos)
                            raw,aligned,d1,bias=quality(rec['gt'],rec['p'],correction)
                            writer.writerow(dict(split=split,arm=arm,id=row.sample_id,family=row.family,domain=row.domain,
                                                 group=row.group,n=len(rec['p']),input_count=int(rec['n']),
                                                 raw_absrel=raw,aligned_absrel=aligned,delta1=d1,log_bias=bias,seed=seed,
                                                 scale_action=float(pos[0]),shape_action=float(pos[1]),tilt_action=float(pos[2])))
                    file.flush()
                    curves.flush()


class Tracer:
    def __init__(self, writer,fold):
        self.writer=writer
        self.fold=fold

    def writerow(self,row):
        self.writer.writerow(dict(split=self.fold,**row))


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=320)
    parser.add_argument('--seeds',type=int,nargs='+',default=[662,1303,2329])
    parser.add_argument('--seconds',type=int,default=1800)
    args=parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+args.seconds
    train_source=Path(__file__).with_name('preferences.py').read_bytes()
    digest=sha256(Path(__file__).read_bytes()+train_source).hexdigest()[:16]
    out=RUNS/f'H15-{digest}-{args.steps}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        return 0
    append_event(dict(stage='H15',status='started',source=digest,epoch_s=time.time()))
    rows=data.index()
    records=prepare(out,rows,deadline)
    benchmark(out,rows,records,args.steps,args.seeds,deadline)
    event=dict(stage='H15',status='completed',source=digest,epoch_s=time.time(),wall_s=time.monotonic()-start,
               samples=len(rows),steps=args.steps,seeds=args.seeds,k_at_test=False,bytes_downloaded=0,
               verifier='point-level projected displacement tolerance with known intrinsics at training only',
               baseline_sha=data.BASE_SHA,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
