"""H36 fixed external replay of all learned camera-ray endpoints."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .offaxis import grids, normalized_camera, shift_for_camera
from .ray_learning import ARMS, SEEDS, TOKENS, Rays, camera, ray_fit
from .replay_decoder import METRICS, image_tensor, protocol
from .rotation_replay import split_depth
from .tless import read_tless
from .virtual_camera import fov, model_cpu, norm_focal, recover, samples


def load_heads(dimensions):
    manifests=list(RUNS.glob('H35-*/done.json'))
    if len(manifests)!=1:
        raise ValueError('H36 requires one completed H35 run')
    source=manifests[0].parent
    protocol=json.loads((source/'protocol.json').read_text())
    if protocol['steps']!=1250 or tuple(protocol['arms'])!=ARMS or tuple(protocol['seeds'])!=SEEDS:
        raise ValueError('Unexpected optics endpoints')
    heads=[]
    for arm in ARMS:
        for seed in SEEDS:
            tag=f'{seed}-{arm}'
            record=json.loads((source/f'{tag}.json').read_text())
            file=source/f'{tag}.pt'
            if ma.sha256_file(file)!=record['checkpoint_sha']:
                raise ValueError(f'H35 checkpoint digest mismatch: {tag}')
            state=torch.load(file,weights_only=True,map_location='cpu',mmap=True)
            head=Rays(*dimensions)
            head.load_state_dict(state['weights'])
            heads.append((arm,tag,head.eval(),record['checkpoint_sha']))
    return heads


def frames():
    items,loaders=protocol()
    tless,load=read_tless()
    loaders['TLESS']=load
    items += [('TLESS',r) for r in tless]
    return items,loaders


@torch.inference_mode()
def score(model,heads,row,rgb,gt,K):
    image=image_tensor(rgb)
    enc=ma.encode(model,image,TOKENS)
    raw=ma.decode(model,enc)
    base,mask,native=recover(raw)
    higher,_,higher_f=recover(ma.decode(model,ma.encode(model,image,576)))
    h,w=base.shape
    f0=norm_focal(native,h,w)
    f1=norm_focal(higher_f,h,w)
    actual=normalized_camera(K,gt.shape)
    known,_,_=recover(raw,fov(actual[0]))
    g0,r0=split_depth(base)
    candidates=[('baseline','frozen',base,np.array([f0, f0*w/h,.5,.5])),
                ('frozen_576','frozen_576',higher,np.array([f1,f1*w/h,.5,.5])),
                ('known_focal','known_focal',known,actual)]
    points=raw['points'][0].numpy()
    spatial=grids(points,mask)
    ell=None
    if spatial is not None:
        p,uv,_=spatial
        ell=max(.0001,.04*float(np.median(np.linalg.norm(p,axis=1))))
    for arm,tag,head,_ in heads:
        est=camera(ray_fit(head(enc)))[0].numpy()
        prompted,_,_=recover(raw,fov(float(est[0])))
        metric=np.exp(split_depth(prompted)[0]+r0)
        full=prompted
        if ell is not None and np.all((est[2:]>=0.)&(est[2:]<=1.)):
            t=shift_for_camera(p,uv,est,ell)
            full=(points[...,2]+t)*float(raw['log_scale'][0].exp())
        candidates.extend([(arm+'_focal',tag,prompted,est),(arm+'_metric',tag,metric,est),
                           (arm+'_full_intrinsics',tag,full,est)])
    labels=np.isfinite(gt)&(gt>=.15)&(gt<=120.)
    y,x=np.where(labels)
    if len(x)>24000:
        seed=int(sha256(row.sample_id.encode()).hexdigest()[:8],16)
        j=np.random.default_rng(seed).choice(len(x),24000,False)
        y,x=y[j],x[j]
    rows=[]
    for arm,tag,depth,estimated in candidates:
        d=samples(depth.astype(np.float32),x,y,gt.shape)
        if not len(d) or not np.isfinite(d).all():
            raise FloatingPointError(f'Failed external prediction for {row.sample_id}/{tag}/{arm}')
        a=quality(gt[y,x],np.maximum(.01,d),0.)
        rows.append(dict(arm=arm,tag=tag,n=len(x),nonpositive=float((d<=0).mean()),
                         gt_focal=float(actual[0]),focal=float(estimated[0]),
                         focal_error=abs(float(np.log(estimated[0]/actual[0]))),
                         centre_error=float(np.linalg.norm(estimated[2:]-actual[2:])),
                         **dict(zip(METRICS,a))))
    return rows


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1800
    if not list(RUNS.glob('H35-*/done.json')):
        raise FileNotFoundError('H36 requires completed H35 training')
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H36-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    items,loaders=frames()
    todo=[(name,row) for name,row in items if not (cache/f'{row.sample_id}.json').exists()]
    if todo:
        device=torch.device('cpu')
        guard(device,deadline,preflight=True)
        model,base_sha=model_cpu('b')
        name,row=todo[0]
        image=image_tensor(loaders[name](row)[0])
        with torch.inference_mode():
            enc=ma.encode(model,image,TOKENS)
        heads=load_heads((enc['features'].shape[1],enc['cls'].shape[1]))
        save(out/'protocol.json',dict(source=source,base=base_sha,tokens=TOKENS,
                                      heads={tag:digest for _,tag,_,digest in heads},
                                      cases=[dict(split=name,**vars(row)) for name,row in items],
                                      primary='ray_metric versus scalar_metric and baseline. Compare all fixed endpoints.'))
        for name,row in todo[:6]:
            rgb,z,K=loaders[name](row)
            result=score(model,heads,row,rgb,z,K)
            save(cache/f'{row.sample_id}.json',[dict(split=name,id=row.sample_id,family=row.family,group=row.group,**r)
                                                 for r in result])
            print(f'H36 {name} {row.sample_id} frozen AbsRel {result[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>6:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(path.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    result=dict(stage='H36',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
