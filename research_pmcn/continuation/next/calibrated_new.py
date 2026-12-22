"""H18: fixed bridge replay on independently staged camera systems."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import frozen_fit, load_model, resources
from ..geometry import positive
from ..run import RUNS, append_event, quality, save
from .fresh import STAGE, read_frames
from .virtual_camera import samples


def predict(model,rgb,gt,K,coefficients):
    h,w=rgb.shape[:2]
    factor=384/min(h,w)
    image=cv2.resize(rgb,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
    image=torch.from_numpy(image).permute(2,0,1)[None].float()/255.
    decoded=ma.decode(model,ma.encode(model,image,1800))
    fov=float(np.rad2deg(2*np.arctan(w/float(2*K[0,0]))))
    recovered={}
    for role,arg in (('unknown',None),('known',torch.tensor([fov],dtype=torch.float32))):
        out=ma.recover_depth(decoded['points'],decoded['mask'],decoded['log_scale'],fov_x=arg)
        recovered[role]=out['depth'][0].numpy(),out['valid'][0].numpy(),float(out['focal'][0])
    u,uvalid,unknown_f=recovered['unknown']
    k,kvalid,_=recovered['known']
    common=positive(u)&positive(k)&uvalid&kvalid
    d=np.log(k[common])-np.log(u[common])
    baseline=np.log(u[common])
    mag=float(d.mean())
    feats=np.array([1.,mag,abs(mag),d.std(),baseline.mean(),baseline.std()])
    gate=1/(1+np.exp(-np.einsum('ni,i->n',coefficients,feats)))
    yy,xx=np.nonzero(positive(gt))
    n=len(yy)
    ix=np.linspace(0,n-1,min(24000,n)).round().astype(int)
    y,x=yy[ix],xx[ix]
    m=samples(common.astype(np.float32),x,y,gt.shape)>.999
    y,x=y[m],x[m]
    up=samples(u,x,y,gt.shape)
    kp=samples(k,x,y,gt.shape)
    actual=gt[y,x]
    shape=np.log(kp)-np.log(up)-mag
    measures={}
    for arm,(a,b) in {'baseline':(0.,0.),'known_K':(1.,1.),'half_blend':(.5,.5),
                      'only_metric_response':(1.,0.),'factorized_gate':gate}.items():
        raw,aligned,d1,bias=quality(actual,up,a*mag+b*shape)
        measures[arm]=dict(raw_absrel=raw,aligned_absrel=aligned,delta1=d1,log_bias=bias,alpha=float(a),beta=float(b))
    return dict(values=measures,n=len(actual),input_count=len(ix),full_labels=n,
                unknown_focal=unknown_f*np.hypot(*u.shape)/(2*u.shape[1]),true_focal=float(K[0,0]/w),
                principal_xy=[float(K[0,2]/w-.5),float(K[1,2]/h-.5)])


def main(argc: int,*argv: str)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds',type=int,default=1300)
    ap.add_argument('--frame-limit',type=int,default=3)
    ap.add_argument('--cohort',choices=('dsec','tum'),default='dsec')
    options=ap.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+options.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    stage='H18' if options.cohort=='dsec' else 'H22'
    out=RUNS/f'{stage}-{source}-l'
    out.mkdir(exist_ok=True)
    if (out/'done.json').is_file():
        return 0
    if options.cohort=='tum':
        from .tum import STAGE as tum_stage,read_tum
        frames,load=read_tum()
        cohort_root=tum_stage
    else:
        frames,load=read_frames()
        cohort_root=STAGE
    coeff,fit_sha=frozen_fit()
    save(out/'protocol.json',dict(cohort_manifest=sha256((cohort_root/'manifest.json').read_bytes()).hexdigest(),
                                 fit_sha=fit_sha,items=[r.sample_id for r in frames],tokens=1800,
                                 note='Supplied K sets focal/FOV only; the checkpoint assumes a centred principal point'))
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    remaining=[r for r in frames if not (cache/f'{r.sample_id}.json').exists()]
    if remaining:
        resources(deadline,preflight=True)
        model=load_model()
        if len(remaining)==len(frames):
            append_event(dict(stage=stage,status='started',source=source,epoch_s=time.time()))
        for item in remaining[:options.frame_limit]:
            mem,thermal=resources(deadline)
            rgb,z,K=load(item)
            with torch.inference_mode():
                result=predict(model,rgb,z,K,coeff)
            save(cache/f'{item.sample_id}.json',result)
            print(f'{stage} {item.sample_id} {result["n"]} matched free={mem}% thermal={thermal}',flush=True)
            try:
                resources(deadline)
            except MemoryError as error:
                print(f'Checkpoint committed before resource guard: {error}',flush=True)
                return 75
        if len(remaining)>options.frame_limit:
            return 75
    columns=('split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel',
             'delta1','log_bias','alpha','beta')
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for row in frames:
            result=json.loads((cache/f'{row.sample_id}.json').read_text())
            for method,met in result['values'].items():
                writer.writerow(dict(split='independent',arm=method,id=row.sample_id,family=row.family,domain=row.domain,
                                     group=row.group,n=result['n'],input_count=result['input_count'],**met))
    event=dict(stage=stage,status='completed',source=source,wall_s=time.monotonic()-start,
               epoch_s=time.time(),frames=len(frames),baseline=data.BASE_SHA,frozen_fit=fit_sha,
               bytes_downloaded_for_inference=0,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
