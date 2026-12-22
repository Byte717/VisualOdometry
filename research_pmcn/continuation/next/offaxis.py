"""Framewise principal-point recovery from native monocular point maps."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from ..activations import B_SHA
from ..confirm_camera import resources
from ..run import RUNS, append_event, quality, save
from .rotation_replay import split_depth
from .tless import read_tless
from .virtual_camera import decode, discovery_rows, fov, model_cpu, norm_focal, recover, resize, samples

TOKENS = 576
FIELDS = ('raw_absrel','aligned_absrel','delta1','log_bias')
MARGIN = .10


def normalized_camera(K, shape):
    h,w = shape
    return np.array([K[0,0]/w, K[1,1]/h, (K[0,2]+.5)/w, (K[1,2]+.5)/h])


def ray_uv(uv,camera):
    return (uv - camera[2:]) / camera[:2]


def shift_for_camera(pts,uv,camera,ell):
    rays=ray_uv(uv,camera)
    z=pts[:,2:3]
    terms=pts[:,:2]-rays*z
    a=np.ones(len(pts))
    for _ in range(5):
        t=float(np.sum(a[:,None]*rays*terms)/max(1e-10,np.sum(a[:,None]*rays*rays)))
        r=terms-t*rays
        a=1/np.sqrt(1+(np.linalg.norm(r,axis=1)/ell)**2)
    return t


def joint(pts,uv,aspect,focal,centred,ell):
    """Fit isotropic pixel focal, shared axial shift and optionally image centre."""
    initial=np.clip(focal,.225,3.45)
    f0=np.array([initial,initial*aspect,.5,.5])
    z0=shift_for_camera(pts,uv,f0,ell)

    def unpack(x):
        f=np.exp(x[0])
        cx,cy=(.5,.5) if centred else x[2:]
        return np.array([f,f*aspect,cx,cy]),x[1]

    def residual(x):
        cam,t=unpack(x)
        ray=ray_uv(uv,cam)
        d=pts[:,2]+t
        return (pts[:,:2]-ray*d[:,None]).ravel()

    def jacobian(x):
        cam,t=unpack(x)
        ray=ray_uv(uv,cam)
        d=pts[:,2]+t
        J=np.zeros((len(uv),2,len(x)))
        J[:,:,0]=ray*d[:,None]
        J[:,:,1]=-ray
        if not centred:
            J[:,0,2]=d/cam[0]
            J[:,1,3]=d/cam[1]
        return J.reshape(-1,len(x))

    guess=[np.log(initial),z0]
    lower=[np.log(.22),-np.inf]
    upper=[np.log(3.5),np.inf]
    if not centred:
        guess += [.5,.5]
        lower += [.05,.05]
        upper += [.95,.95]
    solution=least_squares(residual,guess,jac=jacobian,bounds=(lower,upper),
                           loss='soft_l1',f_scale=ell,max_nfev=32,ftol=2e-7)
    cam,t=unpack(solution.x)
    singular=np.linalg.svd(jacobian(solution.x),compute_uv=False)
    condition=float(singular[-1]/max(1e-12,singular[0]))
    return cam,t,condition


def grids(points, mask):
    h,w=mask.shape
    step=max(2,round(np.sqrt(h*w/1900)))
    y,x=np.mgrid[step//2:h:step,step//2:w:step]
    a=np.asarray(points[y,x],dtype=np.float64)
    good=mask[y,x]&np.isfinite(a).all(-1)
    if good.sum()<72:
        return None
    uv=np.stack(((x+.5)/w,(y+.5)/h),-1)
    grouping=(np.arange(x.shape[1])[None,:]+np.arange(x.shape[0])[:,None])%3
    return a[good],uv[good],grouping[good]


def held_error(p, uv, adjust):
    camera,shift,_=adjust
    rays=ray_uv(uv,camera)
    r=p[:,:2]-rays*(p[:,2]+shift)[:,None]
    return float(np.median(np.linalg.norm(r,axis=1)))


def estimate(points,mask,native_f):
    datum=grids(points,mask)
    if datum is None:
        return None
    p,uv,grouping=datum
    ell=max(.0001,.04*float(np.median(np.linalg.norm(p,axis=1))))
    aspect=mask.shape[1]/mask.shape[0]
    train=grouping!=0
    held=~train
    cent=joint(p[train],uv[train],aspect,native_f,True,ell)
    free=joint(p[train],uv[train],aspect,native_f,False,ell)
    alternate=joint(p[held],uv[held],aspect,native_f,False,ell)
    a=held_error(p[held],uv[held],cent)
    b=held_error(p[held],uv[held],free)
    drift=float(np.linalg.norm(free[0][2:]-alternate[0][2:]))
    gain=(a-b)/max(a,1e-12)
    use=bool(gain>=MARGIN and drift<=.06 and free[2]>=.014)
    return ell,p,uv,cent,free,use,gain,drift


def crop(rgb,z,K,identity):
    h,w=z.shape
    new_h,new_w=round(.73*h),round(.73*w)
    variant=int(sha256(identity.encode()).hexdigest()[:2],16)
    left=round((.12 if variant%2 else .88)*(w-new_w))
    top=round((.85 if (variant//2)%2 else .15)*(h-new_h))
    camera=K.copy()
    camera[:2,2]-=(left,top)
    return rgb[top:top+new_h,left:left+new_w],z[top:top+new_h,left:left+new_w],camera


def compare(model,rgb,gt,K,key):
    image=resize(rgb)
    camera=normalized_camera(K,gt.shape)
    with torch.inference_mode():
        raw=decode(model,image,TOKENS)
        original,mask,fn=recover(raw)
        known,_,_=recover(raw,fov(camera[0]))
    focal=norm_focal(fn,*original.shape)
    points=raw['points'][0].numpy()
    metric_scale=float(raw['log_scale'][0].exp())
    result=estimate(points,mask,focal)
    if result is None:
        # Explicit abstention on insufficient model support. Score the frame
        # with the same labelled pixel set and track the fallback in the table.
        centered=free=selected=original
        known_full=known_fx_ours=bad_full=known
        full_metric=known
        fc=focal;cx=cy=.5;gain=drift=condition=0.;gate=False
    else:
        ell,p,uv,cent,u,gate,gain,drift=result
        centered=metric_scale*(points[...,2]+cent[1])
        free=metric_scale*(points[...,2]+u[1])
        selected=free if gate else original
        full_shift=shift_for_camera(p,uv,camera,ell)
        centered_K=camera.copy()
        centered_K[2:]=.5
        central_shift=shift_for_camera(p,uv,centered_K,ell)
        perturbed=camera+np.array([0.,0.,.075,-.075])
        perturb_shift=shift_for_camera(p,uv,perturbed,ell)
        known_full=metric_scale*(points[...,2]+full_shift)
        known_fx_ours=metric_scale*(points[...,2]+central_shift)
        bad_full=metric_scale*(points[...,2]+perturb_shift)
        full_metric=np.exp(split_depth(known_full)[0]+split_depth(original)[1])
        fc,cx,cy,condition=u[0][0],u[0][2],u[0][3],u[2]
    branches=dict(baseline=original,center_fixed=centered,free_point=free,conditional_point=selected,
                  known_focal=known,known_center_matched=known_fx_ours,known_full=known_full,
                  known_full_metric=full_metric,known_offset_error=bad_full)
    measured=np.isfinite(gt)&(gt>=.15)&(gt<=120.)
    y,x=np.where(measured)
    if not len(x):
        raise ValueError(f'No valid measured depth in {key}')
    if len(x)>24000:
        j=np.random.default_rng(int(sha256(key.encode()).hexdigest()[:8],16)).choice(len(x),24000,False)
        x,y=x[j],y[j]
    metrics=[]
    for name,depth in branches.items():
        q=samples(depth.astype(np.float32),x,y,gt.shape)
        if not np.isfinite(q).all():
            raise FloatingPointError(f'{key} has a nonfinite prediction from {name}')
        metrics.append(dict(arm=name,n=len(x),fallback=result is None,gate=gate,
                            nonpositive=float((q<=0).mean()), f_native=focal,f_est=fc,f_gt=camera[0],
                            cx=cx,cy=cy,cx_gt=camera[2],cy_gt=camera[3],
                            held_reprojection_gain=gain,centre_drift=drift,conditioning=condition,
                            **dict(zip(FIELDS,quality(gt[y,x],np.maximum(.01,q),0.)))))
    return metrics


def setup(stage):
    if stage=='H33':
        cases,load=read_tless()
        return cases,load,('reserved',)
    cases=discovery_rows()
    scene=data.V5Cohort()

    def load(row):
        item=scene.load(row.domain,row.index)
        if sha256(item.rgb.tobytes()).hexdigest()!=row.rgb_sha:
            raise ValueError(f'Modified development image {row.sample_id}')
        return item.rgb,item.depth,item.K
    return cases,load,('development_native','development_crop')


def main(argc: int, *argv: str) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('H32','H33'),default='H32')
    p.add_argument('--frame-limit',type=int,default=6)
    args=p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1800
    digest=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'{args.stage}-{digest}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    cases,load,splits=setup(args.stage)
    save(out/'protocol.json',dict(source=digest, v5_code=code_identity(),cases=[vars(r) for r in cases],
                                  splits=splits, tokens=TOKENS,weights=B_SHA,
                                  decision='Conditional free principal point requires ≥10% held ray residual drop, ≤.06 split drift and adequate Jacobian condition.'))
    items=[(s,r) for s in splits for r in cases]
    todo=[(s,r) for s,r in items if not (cache/f'{s}-{r.sample_id}.json').exists()]
    if todo:
        resources(deadline,preflight=True)
        model,_=model_cpu('b')
        for split,row in todo[:args.frame_limit]:
            rgb,z,K=load(row)
            if split=='development_crop':
                rgb,z,K=crop(rgb,z,K,row.sample_id)
            metrics=compare(model,rgb,z,K,split+row.sample_id)
            save(cache/f'{split}-{row.sample_id}.json',[
                dict(split=split,id=row.sample_id,family=row.family,group=getattr(row,'group',row.sample_id),**r)
                for r in metrics])
            print(f'{args.stage} {split} {row.sample_id} baseline={metrics[0]["raw_absrel"]:.5f}',flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo)>args.frame_limit:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            rows=json.loads(path.read_text())
            w=csv.DictWriter(stream,fieldnames=rows[0].keys())
            if not i:
                w.writeheader()
            w.writerows(rows)
    result=dict(stage=args.stage,status='completed',source=digest,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),command=list(argv))
    save(out/'done.json',result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
