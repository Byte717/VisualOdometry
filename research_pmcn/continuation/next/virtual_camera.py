"""H16/H18: link virtual image crops through one calibrated pixel system."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..activations import B_SHA
from ..confirm_camera import resources
from ..geometry import positive
from ..run import RUNS, append_event, quality, save
from .projective import PointView, centered_crop, metric_only_response, solve_linked

FRACTIONS=(1.,.79,.61)
TOKENS=576
SHORT=256


def model_cpu(arch):
    key=f'moge2_vit{arch}'
    expected=data.BASE_SHA if arch=='l' else B_SHA
    path=ma.CHECKPOINTS[key]
    if ma.sha256_file(path)!=expected:
        raise ValueError('Unexpected pretrained checkpoint')
    ma.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    blob=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    model=MoGeModel(**blob['model_config'])
    model.load_state_dict(blob['model'],assign=True,strict=True)
    del blob
    if hasattr(model,'normal_head'):
        del model.normal_head
    return model.eval(),expected


def resize(rgb):
    h,w=rgb.shape[:2]
    scale=SHORT/min(h,w)
    ww,hh=round(w*scale),round(h*scale)
    return cv2.resize(rgb,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)


def decode(model,rgb,tokens):
    base=torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)[None].float()/255.
    return ma.decode(model,ma.encode(model,base,tokens))


def recover(raw,fov=None):
    known=None if fov is None else torch.tensor([fov],dtype=torch.float32)
    rec=ma.recover_depth(raw['points'],raw['mask'],raw['log_scale'],fov_x=known)
    return rec['depth'][0].numpy(),rec['valid'][0].numpy(),float(rec['focal'][0])


def norm_focal(native,h,w):
    return native*np.hypot(h,w)/(2*w)


def fov(normalized_f):
    return float(np.rad2deg(2*np.arctan(.5/normalized_f)))


def samples(depth,x,y,native_shape):
    height,width=native_shape
    h,w=depth.shape
    xx=((x+.5)*w/width-.5).astype(np.float32).reshape(-1,1)
    yy=((y+.5)*h/height-.5).astype(np.float32).reshape(-1,1)
    return cv2.remap(depth,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]


def dense_to_query(depth,mask,ratio,anchor_shape):
    h,w=anchor_shape
    oy,ox=np.mgrid[:h,:w]
    xx=((ox+.5-w/2)/w/ratio[0]*depth.shape[1]+(depth.shape[1]-1)/2).astype(np.float32)
    yy=((oy+.5-h/2)/h/ratio[1]*depth.shape[0]+(depth.shape[0]-1)/2).astype(np.float32)
    a=cv2.remap(depth,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    m=cv2.remap(mask.astype(np.uint8),xx,yy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
    return a,m


def calibrate_raw(raw, proposal, estimate, phase, ratio=1.):
    candidate,valid,_=recover(raw,fov(estimate/ratio))
    base,known=proposal
    g=metric_only_response(base,candidate,known&valid)
    return (base*np.exp(g),known) if phase=='metric' else (candidate,valid)


def evaluate(model,rgb,gt,K):
    aspect=rgb.shape[1]/rgb.shape[0]
    preparations=[centered_crop(rgb,k) for k in FRACTIONS]
    rgb_views=[resize(im) for im,_ in preparations]
    t=time.monotonic()
    raw=[decode(model,image,TOKENS) for image in rgb_views]
    u=[recover(r) for r in raw]
    small_s=time.monotonic()-t
    roots=[PointView(r['points'][0].numpy(),r['mask'][0].numpy()>.5,
                     ratio,aspect) for r,(_,ratio) in zip(raw,preparations)]
    individual=np.array([norm_focal(u_i[2],*im.shape[:2])*size[0]
                         for u_i,im,(_,size) in zip(u,rgb_views,preparations)])
    med=float(np.median(individual))
    failed=False
    try:
        linked,shift,loss=solve_linked(roots)
        regularized,_,_=solve_linked(roots,focal_prior=med)
    except ValueError:
        linked=regularized=med
        loss=np.nan
        failed=True
    fix=u[0][:2]
    estimates={'baseline':fix}
    t=time.monotonic()
    high=decode(model,rgb_views[0],TOKENS*len(FRACTIONS))
    high_u=recover(high)
    high_s=time.monotonic()-t
    estimates['high_single']=high_u[:2]
    estimates['known_camera']=recover(raw[0],fov(float(K[0,0]/rgb.shape[1])))[:2]
    estimates['known_metric']=calibrate_raw(raw[0],fix,float(K[0,0]/rgb.shape[1]),'metric')
    for label,guess in (('crop_median',med),('linked',linked),('linked_prior',regularized)):
        for phase in ('metric','full'):
            estimates['%s_%s'%(label,phase)]=calibrate_raw(raw[0],fix,guess,phase)
    accum=np.zeros_like(fix[0])
    count=np.zeros_like(fix[0])
    for (d,m,_),(_,ratio) in zip(u,preparations):
        aligned,valid=dense_to_query(d,m,ratio,fix[0].shape)
        valid &= positive(aligned)
        accum[valid]+=np.log(aligned[valid])
        count+=valid
    estimates['naive_ensemble']=(np.exp(accum/np.maximum(count,1)),count>0)
    v,y=np.nonzero(positive(gt))
    pick=np.linspace(0,len(v)-1,min(12000,len(v))).round().astype(int)
    y,x=v[pick],y[pick]
    truth=gt[y,x]
    values={}
    all_support=np.ones(len(y),dtype=bool)
    available={}
    for tag,(d,m) in estimates.items():
        z=samples(d,x,y,gt.shape)
        valid=(samples(m.astype(np.float32),x,y,gt.shape)>.99)&positive(z)
        all_support &= valid
        available[tag]=(z,valid)
    if not all_support.any():
        raise ValueError('No matched evaluation support')
    for tag,(prediction,valid) in available.items():
        raw_error,aligned,d1,bias=quality(truth[all_support],prediction[all_support],0.)
        values[tag]=dict(raw_absrel=raw_error,aligned_absrel=aligned,delta1=d1,log_bias=bias,
                         coverage=float(valid.mean()))
    return dict(values=values,valid=int(all_support.sum()),labelled=len(y),truth_focal=float(K[0,0]/rgb.shape[1]),
                focal_single=float(individual[0]),focal_high=norm_focal(high_u[2],*high_u[0].shape),
                focal_crop=med,focal_linked=linked,focal_prior=regularized,
                focal_residual=None if failed else loss,link_failed=failed,
                three_pass_s=small_s,high_single_s=high_s)


def discovery_rows():
    by=defaultdict(dict)
    for row in data.index():
        if row.origin!='v5':
            continue
        by[row.family].setdefault(row.group,[]).append(row)
    chosen=[]
    for family in sorted(by):
        groups=sorted(by[family],key=lambda g:sha256(('H16-v1:'+g).encode()).digest())[:10]
        chosen.extend(sorted(by[family][g],key=lambda r:r.rgb_sha)[0] for g in groups)
    return chosen


def main(argc: int,*argv: str)->int:
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('H16','H20','H24'),default='H16')
    parser.add_argument('--arch',choices=('b','l'),default='b')
    parser.add_argument('--seconds',type=int,default=1800)
    parser.add_argument('--frame-limit',type=int,default=4)
    options=parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+options.seconds
    digest=sha256(Path(__file__).read_bytes()+Path(__file__).with_name('projective.py').read_bytes()).hexdigest()[:16]
    out=RUNS/f'{options.stage}-{digest}-{options.arch}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').is_file():
        return 0
    if options.stage=='H20':
        from .fresh import read_frames
        names,load=read_frames()
        parts='independent_public'
    elif options.stage=='H24':
        from .tum import read_tum
        names,load=read_tum()
        parts='independent_public'
    else:
        cohort=data.V5Cohort()
        names=discovery_rows()
        def load(item):
            sample=cohort.load(item.domain,item.index)
            if sha256(sample.rgb.tobytes()).hexdigest()!=item.rgb_sha:
                raise ValueError(f'RGB identity changed for {item.sample_id}')
            return sample.rgb,sample.depth,sample.K
        parts='development'
    from dataclasses import asdict
    save(out/'plan.json',dict(items=[asdict(x) for x in names],fractions=FRACTIONS,small_tokens=TOKENS,
                             high_tokens=TOKENS*len(FRACTIONS),short=SHORT))
    partial=out/'frames'
    partial.mkdir(exist_ok=True)
    todo=[item for item in names if not (partial/f'{item.sample_id}.json').exists()]
    dsha=data.BASE_SHA if options.arch=='l' else B_SHA
    if todo:
        resources(deadline,preflight=True)
        model,dsha=model_cpu(options.arch)
        if len(todo)==len(names):
            append_event(dict(stage=options.stage,status='started',source=digest,epoch_s=time.time()))
    completed=0
    for i,item in enumerate(names):
        dst=partial/f'{item.sample_id}.json'
        if not dst.exists():
            pct,thermal=resources(deadline)
            rgb,gt,K=load(item)
            with torch.inference_mode():
                result=evaluate(model,rgb,gt,K)
            save(dst,result)
            print(f'{options.stage} {i+1}/{len(names)} {item.sample_id} available={pct}% thermal={thermal}',flush=True)
            try:
                resources(deadline)
            except MemoryError as error:
                print(f'{options.stage} saved frame before RSS stop: {error}',flush=True)
                return 75
            completed+=1
            if completed >= options.frame_limit and i+1<len(names):
                print(f'{options.stage} checkpoint batch complete',flush=True)
                return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        fields=('split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel',
                'delta1','log_bias','coverage')
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for item in names:
            result=json.loads((partial/f'{item.sample_id}.json').read_text())
            for tag,value in result['values'].items():
                writer.writerow(dict(split=parts,arm=tag,id=item.sample_id,family=item.family,group=item.group,
                                     domain=item.domain,n=result['valid'],input_count=result['labelled'],**value))
    event=dict(stage=options.stage,status='completed',source=digest,wall_s=time.monotonic()-start,
               epoch_s=time.time(),scenes=len(names),bytes_downloaded=0,arch=options.arch,
               baseline_sha=dsha,max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
