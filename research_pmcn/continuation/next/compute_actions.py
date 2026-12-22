"""H37 measure value of allocating a fixed monocular inference token budget."""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..activations import B_SHA
from ..confirm_camera import resources
from ..run import RUNS, append_event, quality, save
from .projective import PointView, centered_crop, solve_linked
from .replay_rays import frames as reserved_frames
from .rotation_replay import split_depth
from .virtual_camera import (decode, dense_to_query, fov, model_cpu, norm_focal, recover, resize,
                             samples)

START = 576
FIXED = 1728
ACTIONS = ('high_pass', 'crop_ensemble', 'crop_metric', 'linked_metric')
COLUMNS = ('raw_absrel','aligned_absrel','delta1','log_bias')


def development():
    groups=defaultdict(dict)
    for row in data.index():
        if row.origin=='v5':
            groups[row.family].setdefault(row.group,[]).append(row)
    return [
        sorted(groups[domain][group],key=lambda r:r.rgb_sha)[0]
        for domain in sorted(groups)
        for group in sorted(groups[domain],key=lambda g:sha256(('H37:'+g).encode()).digest())[:28]
    ]


def rgb_context(image, depth, mask, focal):
    lum=cv2.cvtColor(cv2.resize(image,(64,48),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY).astype(np.float64)/255.
    g,d=split_depth(depth)
    sobel_x=np.mean(np.abs(np.diff(lum,axis=1)))
    sobel_y=np.mean(np.abs(np.diff(lum,axis=0)))
    # Camera metadata, sample IDs and label support are excluded.
    features=[np.log(max(.1,focal)),g,lum.mean(),lum.std(),sobel_x,sobel_y,float(mask.mean()),
              *np.quantile(d,[.1,.3,.5,.7,.9]),float(d.std()),
              float(np.mean(np.abs(np.diff(d,axis=0)))),float(np.mean(np.abs(np.diff(d,axis=1))))]
    return [float(x) for x in features]


def token_count(n,shape):
    h,w=ma.token_grid(n,*shape)
    return h*w


def get_predictions(model,image):
    resize0=resize(image)
    actual0=token_count(START,resize0.shape[:2])
    tick=time.monotonic()
    raw=decode(model,resize0,START)
    d,m,f=recover(raw)
    f0=norm_focal(f,*d.shape)
    anchor_s=time.monotonic()-tick
    x=rgb_context(resize0,d,m,f0)
    bit=[]
    geometry=[]
    tick=time.monotonic()
    aspect=image.shape[1]/image.shape[0]
    geometry.append(PointView(raw['points'][0].numpy(),raw['mask'][0].numpy()>.5,(1.,1.),aspect))
    actualc=actual0
    acc=np.log(np.maximum(.01,d)).astype(np.float64)
    count=np.ones_like(acc,dtype=np.int32)
    disagreements=[]
    for span in (.79,.61):
        cropped,ratio=centered_crop(image,span)
        render=resize(cropped)
        decoded=decode(model,render,START)
        cropped_d,cropped_m,local_f=recover(decoded)
        bit.append(norm_focal(local_f,*cropped_d.shape)*ratio[0])
        geometry.append(PointView(decoded['points'][0].numpy(),decoded['mask'][0].numpy()>.5,ratio,aspect))
        actualc+=token_count(START,render.shape[:2])
        warped,valid=dense_to_query(cropped_d,cropped_m,ratio,d.shape)
        valid &= np.isfinite(warped)&(warped>0)
        disagreement=np.abs(np.log(warped[valid])-np.log(np.maximum(.01,d[valid])))
        disagreements += [float(valid.mean()),float(np.median(disagreement)) if len(disagreement) else 0.]
        acc[valid]+=np.log(warped[valid])
        count[valid]+=1
    ensemble=np.exp(acc/count).astype(np.float32)
    gauge,residual=split_depth(d)
    crop_shift=split_depth(ensemble)[0]-gauge
    metric=np.exp(gauge+crop_shift+residual).astype(np.float32)
    try:
        linked,_,_=solve_linked(geometry)
    except ValueError:
        linked=float(np.median([f0,*bit]))
    try:
        prompted,_,_=recover(raw,fov(linked))
        linked_depth=np.exp(split_depth(prompted)[0]+residual).astype(np.float32)
        link_failure=False
    except ValueError:
        linked_depth=d
        link_failure=True
    crop_time=time.monotonic()-tick+anchor_s
    tick=time.monotonic()
    higher,_,_=recover(decode(model,resize0,FIXED-START))
    high_time=time.monotonic()-tick+anchor_s
    tick=time.monotonic()
    fixed,_,_=recover(decode(model,resize0,FIXED))
    fixed_time=time.monotonic()-tick
    branch_context=[*disagreements,crop_shift,float(np.log(linked/f0)),float(link_failure)]
    return x, branch_context, [
        ('starter',d,actual0,anchor_s),
        ('equal_reference',fixed,token_count(FIXED,resize0.shape[:2]),fixed_time),
        ('high_pass',higher,actual0+token_count(FIXED-START,resize0.shape[:2]),high_time),
        ('crop_ensemble',ensemble,actualc,crop_time),
        ('crop_metric',metric,actualc,crop_time),
        ('linked_metric',linked_depth,actualc,crop_time),
    ],link_failure


def inspect(model,split,row,rgb,gt):
    x, branch_context, predictions, failed=get_predictions(model,rgb)
    mask=np.isfinite(gt)&(gt>=.15)&(gt<=120.)
    y,r=np.where(mask)
    if not len(y):
        raise ValueError(f'No valid labelled ground-truth pixels for {row.sample_id}')
    if len(y)>16000:
        j=np.random.default_rng(int(sha256(row.sample_id.encode()).hexdigest()[:8],16)).choice(len(y),16000,False)
        y,r=y[j],r[j]
    result=[]
    available={}
    for action,depth,tokens,elapsed in predictions:
        z=samples(depth,r,y,gt.shape)
        if not np.isfinite(z).all():
            raise FloatingPointError(f'Nonfinite action prediction on {row.sample_id}')
        metric=quality(gt[y,r],np.maximum(.01,z),0.)
        value=dict(split=split,id=row.sample_id,family=row.family,group=row.group,n=len(y),arm=action,
                   token_count=tokens,forward_seconds=elapsed,nonpositive=float((z<=0).mean()),
                   **dict(zip(COLUMNS,metric)))
        result.append(value)
        available[action]=value
    chosen=min(ACTIONS,key=lambda action:available[action]['raw_absrel'])
    result.append(dict(available[chosen],arm='diagnostic_oracle'))
    return dict(context=x,crop_context=branch_context,actions=result,token_oracle=chosen,link_failure=failed)


def main(argc: int,*argv: str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    deadline=started+2700
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H37-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    external,loaders=reserved_frames()
    parts=[('development',r) for r in development()]+external
    spec=dict(source=source,baseline_sha=B_SHA,start_budget=START,nominal_budget=FIXED,
              actions=ACTIONS, frame_ids=[dict(split=split,id=r.sample_id,group=r.group,family=r.family)
                                          for split,r in parts],
              rule='All paths start from an RGB-only 576-token prediction. Each action adds 1,152 nominal tokens. Oracle is diagnosis only.')
    save(out/'protocol.json',spec)
    todo=[(split,r) for split,r in parts if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model,_=model_cpu('b')
        cohort=data.V5Cohort()
        for split,r in todo[:8]:
            if split=='development':
                im=cohort.load(r.domain,r.index)
                if sha256(im.rgb.tobytes()).hexdigest()!=r.rgb_sha:
                    raise ValueError(f'Development data digest changed for {r.sample_id}')
                rgb,z=im.rgb,im.depth
            else:
                rgb,z,_=loaders[split](r)
            with torch.inference_mode():
                record=inspect(model,split,r,rgb,z)
            save(cache/f'{r.sample_id}.json',record)
            print(f'H37 {split} {r.sample_id} oracle {record["token_oracle"]}',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>8:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(path.read_text())['actions']
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    result=dict(stage='H37',status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-started,frames=len(parts),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
