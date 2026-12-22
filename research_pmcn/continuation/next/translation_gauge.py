"""H40 test whether lateral point-map offsets interfere with camera corrections."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from research_pmcn import data
from ..activations import B_SHA
from ..confirm_camera import resources
from ..run import RUNS, append_event, quality, save
from .offaxis import crop, grids, normalized_camera, ray_uv, shift_for_camera
from .replay_decoder import METRICS
from .replay_rays import frames as reserved_frames
from .rotation_replay import split_depth
from .virtual_camera import decode, discovery_rows, fov, model_cpu, norm_focal, recover, resize, samples

TOKENS=576


def translation(pts,uv,camera,ell):
    """Recover t for P + t on calibrated rays, eliminating lateral shifts."""
    ray=ray_uv(uv,camera)
    intercept=pts[:,:2]-ray*pts[:,2:]
    weight=np.ones(len(pts))
    for _ in range(6):
        prob=weight/max(weight.sum(),1e-12)
        mr=(prob[:,None]*ray).sum(0)
        me=(prob[:,None]*intercept).sum(0)
        centered=ray-mr
        variance=float((prob[:,None]*centered**2).sum())
        if variance<1e-9:
            raise ValueError('Insufficient lateral ray extent for translation')
        tz=float((prob[:,None]*centered*(intercept-me)).sum()/variance)
        txy=mr*tz-me
        residual=intercept+txy-ray*tz
        weight=1./np.sqrt(1.+(np.linalg.norm(residual,axis=1)/ell)**2)
    return np.array([*txy,tz]),float(np.median(np.linalg.norm(residual,axis=1)))


@torch.inference_mode()
def evaluate(model,row,rgb,labels,K):
    raw=decode(model,resize(rgb),TOKENS)
    baseline,mask,native=recover(raw)
    focal=norm_focal(native,*baseline.shape)
    scale=float(raw['log_scale'][0].exp())
    gt_camera=normalized_camera(K,labels.shape)
    known=recover(raw,fov(gt_camera[0]))[0]
    points=raw['points'][0].numpy()
    diagnostic=grids(points,mask)
    known_full=full_xyz=full_xyz_metric=known
    unknown_xyz=baseline
    signed_lateral=0.
    delta=None
    failure=diagnostic is None
    if diagnostic is not None:
        p,uv,_=diagnostic
        ell=max(.0001,.04*float(np.median(np.linalg.norm(p,axis=1))))
        try:
            known_t=shift_for_camera(p,uv,gt_camera,ell)
            full_t,_=translation(p,uv,gt_camera,ell)
            h,w=baseline.shape
            native_camera=np.array([focal,focal*w/h,.5,.5])
            unknown_t,_=translation(p,uv,native_camera,ell)
            known_full=scale*(points[...,2]+known_t)
            full_xyz=scale*(points[...,2]+full_t[2])
            unknown_xyz=scale*(points[...,2]+unknown_t[2])
            full_xyz_metric=np.exp(split_depth(full_xyz)[0]+split_depth(baseline)[1])
            signed_lateral=float(np.linalg.norm(full_t[:2])*scale)
            delta=float((full_t[2]-known_t)*scale)
        except ValueError:
            failure=True
    y,x=np.where(np.isfinite(labels)&(labels>=.15)&(labels<=120.))
    if len(x)>24000:
        idx=np.random.default_rng(int(sha256(row.sample_id.encode()).hexdigest()[:8],16)).choice(len(x),24000,False)
        x,y=x[idx],y[idx]
    branches=dict(baseline=baseline,unknown_xyz=unknown_xyz, known_focal=known,known_full_z=known_full,
                  known_full_xyz=full_xyz,known_full_xyz_metric=full_xyz_metric)
    results=[]
    for arm,depth in branches.items():
        pred=samples(depth.astype(np.float32),x,y,labels.shape)
        if not len(pred) or not np.isfinite(pred).all():
            raise FloatingPointError(f'Invalid gauge result for {row.sample_id}')
        result=quality(labels[y,x],np.maximum(.01,pred),0.)
        results.append(dict(arm=arm,n=len(x),fallback=failure,lateral_metres=signed_lateral,axial_change_metres=delta,
                            nonpositive=float((pred<=0).mean()),**dict(zip(METRICS,result))))
    return results


def main(argc: int,*argv: str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1800
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H40-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    external,load=reserved_frames()
    items=[('development_crop',r) for r in discovery_rows()]+external
    save(out/'protocol.json',dict(source=source,weights=B_SHA,tokens=TOKENS,
                                  inputs=[dict(split=split,id=r.sample_id,scene=r.group) for split,r in items],
                                  rule='Known-full-K translation gauge and native-focal RGB-only analogue. Apply separate x/y shift only as a diagnostic.'))
    todo=[(split,r) for split,r in items if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model,_=model_cpu('b')
        cohort=data.V5Cohort()
        for split,row in todo[:8]:
            if split=='development_crop':
                scene=cohort.load(row.domain,row.index)
                if sha256(scene.rgb.tobytes()).hexdigest()!=row.rgb_sha:
                    raise ValueError(f'Changed source for {row.sample_id}')
                args=crop(scene.rgb,scene.depth,scene.K,row.sample_id)
            else:
                args=load[split](row)
            values=evaluate(model,row,*args)
            save(cache/f'{row.sample_id}.json',[
                dict(split=split,id=row.sample_id,family=row.family,group=row.group,**v) for v in values])
            print(f'H40 {split} {row.sample_id} lateral {values[0]["lateral_metres"]:.4f} m',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>8:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,f in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(f.read_text())
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(rows)
    result=dict(stage='H40',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
