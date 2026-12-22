"""H48 measure RGB ray-readout latency and CPU/MPS numerical parity."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, save
from .ray_learning import host_guard, TOKENS, camera, ray_fit
from .replay_decoder import image_tensor
from .replay_rays import load_heads
from .rotation_adapt import swap_mib
from .rotation_replay import split_depth
from .sunrgbd import read_sun
from .virtual_camera import fov, model_cpu, recover

ARMS=('frozen_288','ray_288','frozen_576')
REPEATS=3


@torch.inference_mode()
def infer(model,head,rgb,device,arm):
    budget=576 if arm=='frozen_576' else TOKENS
    encoded=ma.encode(model,image_tensor(rgb).to(device),budget)
    raw={k:v.cpu() for k,v in ma.decode(model,encoded).items()}
    depth,_,_=recover(raw)
    if arm=='ray_288':
        predicted=float(camera(ray_fit(head(encoded)))[0,0].cpu())
        prompted=recover(raw,fov(predicted))[0]
        _,space=split_depth(depth)
        return np.exp(split_depth(prompted)[0]+space).astype(np.float32)
    return depth


def timer(device,model,head,rgb,arm):
    if device.type=='mps':
        torch.mps.synchronize()
    tick=time.perf_counter()
    depth=infer(model,head,rgb,device,arm)
    if device.type=='mps':
        torch.mps.synchronize()
    seconds=time.perf_counter()-tick
    if not np.isfinite(depth).all():
        raise FloatingPointError(f'{arm} returned nonfinite depth')
    return depth,seconds


def chosen():
    rows,load=read_sun()
    result=[]
    for sensor in sorted({r.domain for r in rows}):
        subset=sorted((r for r in rows if r.domain==sensor),
                      key=lambda r:sha256(('H48:'+r.sample_id).encode()).digest())
        result.extend((r,load(r)[0]) for r in subset[:2])
    return result


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1500
    if not torch.backends.mps.is_available():
        raise RuntimeError('H48 requires the Apple MPS backend for parity')
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H48-{source}'
    out.mkdir(exist_ok=True)
    cases=chosen()
    model,base_sha=model_cpu('b')
    with torch.inference_mode():
        sample=ma.encode(model,image_tensor(cases[0][1]),TOKENS)
    h=next(x for x in load_heads((sample['features'].shape[1],sample['cls'].shape[1])) if x[1]=='271-ray')
    tag,head,head_sha=h[1:]
    init_swap=swap_mib()
    save(out/'protocol.json',dict(source=source,baseline=base_sha,optics=tag,head_sha=head_sha,
                                  cases=[vars(r) for r,_ in cases],repeats=REPEATS,
                                  timing='Single image from in-memory RGB, including preprocessing, inference and CPU focal/shift solve. Backend warm-up excluded.'))
    rows=[]
    predictions={}
    try:
        for name in ('cpu','mps'):
            device=torch.device(name)
            host_guard(device,deadline,init_swap)
            model=model.to(device)
            head=head.to(device)
            for arm in ARMS:
                timer(device,model,head,cases[0][1],arm)
            for repeat in range(REPEATS):
                for ix,(row,rgb) in enumerate(cases):
                    # Rotate timing order deterministically to reduce drift.
                    order=(repeat+ix)%len(ARMS)
                    for arm in ARMS[order:]+ARMS[:order]:
                        depth,dt=timer(device,model,head,rgb,arm)
                        state=host_guard(device,deadline,init_swap)
                        rows.append(dict(device=name,id=row.sample_id,sensor=row.domain,arm=arm,repeat=repeat,
                                         seconds=dt,**state))
                        predictions[name,row.sample_id,arm]=depth
                    print(f'H48 {name} {repeat+1}/{REPEATS} {row.sample_id}',flush=True)
    except InterruptedError as error:
        print(str(error),flush=True)
        return 76
    stats=[]
    for device in ('cpu','mps'):
        for arm in ARMS:
            times=np.array([x['seconds'] for x in rows if x['device']==device and x['arm']==arm])
            stats.append(dict(device=device,arm=arm,n=len(times),p50_s=float(np.median(times)),
                              p90_s=float(np.quantile(times,.9))))
    parity=[]
    for row,_ in cases:
        for arm in ARMS:
            a=predictions['cpu',row.sample_id,arm]
            b=predictions['mps',row.sample_id,arm]
            delta=np.abs(a-b)
            parity.append(dict(id=row.sample_id,arm=arm,max_abs_m=float(np.max(delta)),
                               mean_abs_m=float(np.mean(delta)),
                               p99_relative=float(np.quantile(delta/np.maximum(.01,np.abs(a)),.99))))
    save(out/'measurements.json',dict(timing=stats,parity=parity))
    with (out/'timings.csv').open('w',newline='') as stream:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    event=dict(stage='H48',status='completed',source=source,wall_s=time.monotonic()-start,
               epoch_s=time.time(),views=len(cases),command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
