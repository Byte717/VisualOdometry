"""H49 test scale-only exposure averaging at equal nominal token budgets."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .hope import read_hope
from .ray_learning import TOKENS, camera, ray_fit
from .replay_decoder import METRICS, image_tensor
from .replay_rays import frames, load_heads
from .rotation_replay import split_depth
from .sunrgbd import read_sun
from .virtual_camera import model_cpu, fov, recover, samples

GAINS=np.array(((1.,1.,1.), (2.**.42,)*3, (2.**-.42,)*3, (1.13,1.,.87)))


def photo_views(rgb):
    srgb=rgb.astype(np.float32)/255.
    linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    views=[rgb]
    for gains in GAINS[1:]:
        exposed=np.clip(linear*gains,0.,1.)
        enc=np.where(exposed<=.0031308,12.92*exposed,1.055*exposed**(1/2.4)-.055)
        views.append((255*enc).round().astype(np.uint8))
    return views


@torch.inference_mode()
def predictions(model,heads,rgb):
    depth=[]
    counterparts={tag:[] for tag,_ in heads}
    for view in photo_views(rgb):
        x=image_tensor(view)
        encoded=ma.encode(model,x,TOKENS)
        raw=ma.decode(model,encoded)
        anchor=recover(raw)[0]
        centre,resid=split_depth(anchor)
        depth.append((anchor,centre,resid))
        for tag,head in heads:
            focal=float(camera(ray_fit(head(encoded)))[0,0])
            fov_depth=recover(raw,fov(focal))[0]
            counterparts[tag].append(split_depth(fov_depth)[0])
    same=image_tensor(rgb)
    high=recover(ma.decode(model,ma.encode(model,same,4*TOKENS)))[0]
    middle=recover(ma.decode(model,ma.encode(model,same,576)))[0]
    original,_,shape=depth[0]
    centres=np.array([d[1] for d in depth])
    adjusted=np.exp(centres.mean()+shape)
    ensemble=np.exp(np.mean([d[1]+d[2] for d in depth],axis=0))
    stock_variance=float(centres.std())
    comparisons=[('baseline','frozen',original,stock_variance),('frozen_576','reference',middle,stock_variance),
                 ('frozen_1152','reference',high,stock_variance),('photo_metric','frozen',adjusted,stock_variance),
                 ('photo_ensemble','frozen',ensemble,stock_variance)]
    for tag,values in counterparts.items():
        shift=float(np.std(values))
        comparisons.extend([('ray_metric',tag,np.exp(values[0]+shape),shift),
                            ('ray_photo_metric',tag,np.exp(np.mean(values)+shape),shift)])
    return comparisons


def score(row,model,heads,rgb,z):
    yy,xx=np.where(np.isfinite(z)&(z>=.15)&(z<=120.))
    if len(yy)>24000:
        rng=np.random.default_rng(int(sha256(row.sample_id.encode()).hexdigest()[:8],16))
        ids=rng.choice(len(yy),24000,False)
        yy,xx=yy[ids],xx[ids]
    labels=z[yy,xx]
    if not len(labels):
        raise ValueError(f'Missing matched labels for {row.sample_id}')
    result=[]
    for arm,tag,depth,spread in predictions(model,heads,rgb):
        pred=samples(depth.astype(np.float32),xx,yy,z.shape)
        if not np.isfinite(pred).all():
            raise FloatingPointError(f'Nonfinite exposure replay for {row.sample_id}')
        result.append(dict(arm=arm,tag=tag,n=len(pred),photo_log_gauge_sd=spread,
                           **dict(zip(METRICS,quality(labels,np.maximum(.01,pred),0.)))))
    return result


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+2700
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H49-{source}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    candidates,load=frames()
    for part,reader in (('SUN',read_sun),('HOPE',read_hope)):
        views,load[part]=reader()
        candidates.extend((part,r) for r in views)
    todo=[(part,r) for part,r in candidates if not (cache/f'{r.sample_id}.json').exists()]
    if todo:
        device=torch.device('cpu')
        guard(device,deadline,preflight=True)
        model,base_sha=model_cpu('b')
        part,r=todo[0]
        with torch.inference_mode():
            enc=ma.encode(model,image_tensor(load[part](r)[0]),TOKENS)
        choices=load_heads((enc['features'].shape[1],enc['cls'].shape[1]))
        selected=[(name,head) for arm,name,head,_ in choices if arm=='ray']
        save(out/'protocol.json',dict(source=source,v5_code=code_identity(),baseline=base_sha,
                                      gains_linear_srgb=GAINS.tolist(),native_tokens=TOKENS,
                                      token_reference=4*TOKENS,weights={tag:d for arm,tag,_,d in choices if arm=='ray'},
                                      cases=[dict(split=p,**vars(r)) for p,r in candidates],
                                      comparison='Full log ensemble and frozen-shape metric average. Same nominal token budget. Both fixed ray seeds.'))
        for part,r in todo[:5]:
            rgb,z,_=load[part](r)
            data=score(r,model,selected,rgb,z)
            family=r.domain if part=='SUN' else r.family
            save(cache/f'{r.sample_id}.json',[dict(split=part,family=family,group=r.group,id=r.sample_id,**x)
                                               for x in data])
            print(f'H49 {part} {r.sample_id} exposure variance={data[0]["photo_log_gauge_sd"]:.4f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>5:
            return 75
    with (out/'per_frame.csv').open('w',newline='') as stream:
        for i,path in enumerate(sorted(cache.glob('*.json'))):
            data=json.loads(path.read_text())
            writer=csv.DictWriter(stream,fieldnames=data[0].keys())
            if not i:
                writer.writeheader()
            writer.writerows(data)
    record=dict(stage='H49',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(candidates),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
