"""H39 verify independent camera focal evidence from orthogonal line directions."""

import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from ..activations import B_SHA
from ..confirm_camera import resources
from ..run import RUNS, append_event, quality, save
from .replay_decoder import METRICS
from .replay_rays import frames as reserved_frames
from .rotation_replay import split_depth
from .virtual_camera import decode, discovery_rows, fov, model_cpu, norm_focal, recover, resize, samples

ANGLE = np.sin(np.deg2rad(3.))
MAX_SEGMENTS = 128
BUDGET = 576


def line_data(segments):
    a,b=segments[:,0],segments[:,1]
    vec=b-a
    length=np.linalg.norm(vec,axis=1)
    good=length>1e-7
    a,b,vec,length=a[good],b[good],vec[good],length[good]
    tangent=vec/length[:,None]
    mid=(a+b)*.5
    left=np.c_[a,np.ones(len(a))]
    right=np.c_[b,np.ones(len(b))]
    l=np.cross(left,right)/length[:,None]
    return l,tangent,mid,np.sqrt(length)


def angular(v,direction,mid):
    delta=v[:,None,:2]-v[:,None,2:]*mid[None]
    numerator=np.abs(delta[...,0]*direction[None,:,1]-delta[...,1]*direction[None,:,0])
    denominator=np.linalg.norm(delta,axis=-1)
    return numerator/np.maximum(1e-9,denominator)


def choose(segments,key):
    line,direction,mid,weights=line_data(segments)
    if len(weights)<16:
        return None
    rng=np.random.default_rng(key)
    indices=rng.choice(len(weights),size=(1100,2),replace=True,p=weights/weights.sum())
    poles=np.cross(line[indices[:,0]],line[indices[:,1]])
    length=np.linalg.norm(poles,axis=1)
    keep=length>1e-8
    poles=poles[keep]/length[keep,None]
    errors=angular(poles,direction,mid)
    vote=(np.maximum(0.,1.-(errors/ANGLE)**2)*weights[None,:]).sum(1)
    proposals=[]
    for i in np.argsort(vote)[::-1][:280]:
        agree=errors[i]<ANGLE
        if agree.sum()<4:
            continue
        # Refine each intersecting line cluster before testing orthogonality.
        _,_,vectors=np.linalg.svd(line[agree]*weights[agree,None],full_matrices=False)
        normal=vectors[-1]
        if all(abs(normal@p)<.9975 for p in proposals):
            proposals.append(normal)
        if len(proposals)>=18:
            break
    best=None
    for a,b in combinations(proposals,2):
        if abs(a[2]*b[2])<1e-6:
            continue
        focal_squared=-(a[:2]@b[:2])/(a[2]*b[2])
        if not .24**2<=focal_squared<=3.2**2:
            continue
        focal=np.sqrt(focal_squared)
        scale=np.array([focal,focal,1.])
        c=np.cross(a/scale,b/scale)*scale
        c=c/max(np.linalg.norm(c),1e-8)
        err=angular(np.array([a,b,c]),direction,mid)
        closest=err.argmin(0)
        nearest=err.min(0)
        inlier=nearest<ANGLE
        axis=np.array([weights[inlier&(closest==j)].sum()/weights.sum() for j in range(3)])
        if min(axis)<.055 or axis.sum()<.46:
            continue
        score=float((np.maximum(0.,1.-(nearest/ANGLE)**2)*weights).sum()/weights.sum())
        if best is None or score>best[0]:
            best=(score,float(focal),axis.tolist())
    return best


def segments_from_rgb(rgb):
    h,w=rgb.shape[:2]
    shrink=min(1.,720/w)
    im=cv2.resize(rgb,(round(w*shrink),round(h*shrink)),interpolation=cv2.INTER_AREA)
    grey=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    recognized=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    if recognized is None:
        return np.empty((0,2,2))
    found=recognized.reshape(-1,2,2).astype(np.float64)
    found-=np.array([im.shape[1],im.shape[0]])/2.-.5
    found/=im.shape[1]
    size=np.linalg.norm(found[:,1]-found[:,0],axis=1)
    sorted_ids=np.argsort(size)[::-1]
    return found[sorted_ids[size[sorted_ids]>.035][:MAX_SEGMENTS]]


def line_gate(lines,key):
    if len(lines)<32:
        return None,0.,'few_segments'
    rng=np.random.default_rng(key)
    ids=rng.permutation(len(lines))
    a=choose(lines[ids[::2]],key+1)
    b=choose(lines[ids[1::2]],key+2)
    if a is None or b is None:
        return None,0.,'no_two_split_solution'
    spread=abs(np.log(a[1]/b[1]))
    if spread>.17:
        return None,float(spread),'inconsistent_splits'
    return float(np.sqrt(a[1]*b[1])),float(spread),'accepted'


@torch.inference_mode()
def score(model,row,rgb,z,K):
    seed=int(sha256(row.sample_id.encode()).hexdigest()[:8],16)
    segments=segments_from_rgb(rgb)
    f,spread,status=line_gate(segments,seed)
    raw=decode(model,resize(rgb),BUDGET)
    native,_,focal=recover(raw)
    h,w=native.shape
    focal=norm_focal(focal,h,w)
    true_f=float(K[0,0]/rgb.shape[1])
    d,m= (recover(raw,fov(f))[0],float(f)) if f is not None else (native,focal)
    metric=np.exp(split_depth(d)[0]+split_depth(native)[1])
    known=recover(raw,fov(true_f))[0]
    y,x=np.where(np.isfinite(z)&(z>=.15)&(z<=120.))
    if len(y)>24000:
        ids=np.random.default_rng(seed).choice(len(y),24000,False)
        y,x=y[ids],x[ids]
    records=[]
    for arm,depth,fo in (('baseline',native,focal),('line_focal',d,m),('line_metric',metric,m),
                         ('known_focal',known,true_f)):
        pp=samples(depth.astype(np.float32),x,y,z.shape)
        if not len(pp) or not np.isfinite(pp).all():
            raise FloatingPointError(f'No usable depth for {row.sample_id}/{arm}')
        if status!='accepted' and arm=='line_metric':
            pp=samples(native.astype(np.float32),x,y,z.shape)
        records.append(dict(arm=arm,n=len(pp),segments=len(segments),decision=status,split_log_focal_drift=spread,
                            focal_estimate=fo,focal_gt=true_f,focal_error=abs(float(np.log(fo/true_f))),
                            **dict(zip(METRICS,quality(z[y,x],np.maximum(.01,pp),0.)))))
    return records


def main(argc: int,*argv: str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1800
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H39-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    external,loaders=reserved_frames()
    items=[('development',r) for r in discovery_rows()]+external
    save(out/'protocol.json',dict(source=source,checkpoint=B_SHA,budget=BUDGET,
                                  cases=[dict(split=key,id=r.sample_id,scene=r.group) for key,r in items],
                                  rule='Orthogonal vanishing point focus under square pixels and centered camera. Require agreement between independent segment sets.'))
    todo=[(split,r) for split,r in items if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model,_=model_cpu('b')
        cohort=data.V5Cohort()
        for split,row in todo[:8]:
            if split=='development':
                item=cohort.load(row.domain,row.index)
                if sha256(item.rgb.tobytes()).hexdigest()!=row.rgb_sha:
                    raise ValueError(f'Changed development image {row.sample_id}')
                arrays=item.rgb,item.depth,item.K
            else:
                arrays=loaders[split](row)
            result=score(model,row,*arrays)
            save(cache/f'{row.sample_id}.json',[dict(split=split,id=row.sample_id,family=row.family,group=row.group,**q)
                                                 for q in result])
            print(f'H39 {split} {row.sample_id} {result[0]["decision"]}',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>8:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(path.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    record=dict(stage='H39',status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-start,frames=len(items),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
