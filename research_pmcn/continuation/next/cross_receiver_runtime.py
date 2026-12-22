"""H66: in-memory MPS replay and timing of the confirmed RGB-only camera transfer."""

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
from .cross_receiver import BUDGET_B,BUDGET_L,BUDGET_REF,labelled_pixels
from .drivingstereo import read_drivingstereo
from .drivingstereo_extra import read_extra
from .ray_learning import host_guard
from .registered_mediation import tensor
from .replay_decoder import METRICS,image_tensor
from .rotation_adapt import swap_mib
from .rotation_replay import split_depth
from .virtual_camera import fov,model_cpu,norm_focal,recover,resize,samples

ARMS = ('baseline','B576','L2376','B576_metric','B576_full')
REPEATS = 3


def decode_for(model, image, tokens, device):
    encoded = ma.encode(model,image.to(device),tokens)
    return {key:value.cpu() for key,value in ma.decode(model,encoded).items()}


@torch.inference_mode()
def predict_rgb(small,large,rgb,device,arm):
    """Return depth and normalized focal from one RGB image without calibration."""
    if arm not in ARMS:
        raise ValueError(f'Unsupported cross-receiver mode {arm}')
    if arm.startswith('B576'):
        raw_b = decode_for(small,image_tensor(rgb),BUDGET_B,device)
        depth,_,f = recover(raw_b)
        donor = norm_focal(f,*depth.shape)
        if arm=='B576':
            return depth,donor
    target = tensor(resize(rgb))
    tokens = BUDGET_REF if arm=='L2376' else BUDGET_L
    raw_l = decode_for(large,target,tokens,device)
    depth,_,f = recover(raw_l)
    if arm in ('baseline','L2376'):
        return depth,norm_focal(f,*depth.shape)
    guided,_,_ = recover(raw_l,fov(donor))
    if arm=='B576_metric':
        _,spatial = split_depth(depth)
        guided = np.exp(split_depth(guided)[0]+spatial).astype(np.float32)
    return guided,donor


def timed(B,L,rgb,device,arm):
    torch.mps.synchronize()
    tick = time.perf_counter()
    result = predict_rgb(B,L,rgb,device,arm)
    torch.mps.synchronize()
    return result,time.perf_counter()-tick


def reference():
    completed = list(RUNS.glob('H62-*/done.json'))
    if len(completed)!=1:
        raise ValueError('Need one completed H62 CPU replay')
    path = completed[0].parent/'per_frame.csv'
    with path.open(newline='') as stream:
        native = {(r['id'],r['arm']):r for r in csv.DictReader(stream)
                  if r['split'] in ('DrivingStereo','DrivingStereoNew') and r['arm'] in ARMS}
    return native,ma.sha256_file(path)


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start+2300
    device = torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is required for H66')
    stage = 'H66'
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS/f'{stage}-{source}'
    cache = out/'frames'
    cache.mkdir(parents=True,exist_ok=True)
    native,ref_sha = reference()
    rows = []
    for split,reader in (('DrivingStereo',read_drivingstereo),('DrivingStereoNew',read_extra)):
        group,load = reader()
        rows.extend((dict(split=split,id=r.sample_id,group=r.group,family=r.family),r,load) for r in group)
    if set(native)!={(i['id'],a) for i,_,_ in rows for a in ARMS}:
        raise ValueError('H62 CPU records do not match the fixed MPS benchmark')
    todo = [(i,r,l) for i,r,l in rows if not (cache/f'{i["id"]}.json').is_file()]
    if todo:
        swap = swap_mib()
        try:
            host_guard(device,deadline,swap)
            B,b_sha = model_cpu('b')
            B.to(device).requires_grad_(False)
            host_guard(device,deadline,swap)
            L,l_sha = model_cpu('l')
            L.to(device).requires_grad_(False)
            host_guard(device,deadline,swap)
            spec = dict(source=source,v5_code=code_identity(),cpu_baseline_sha=ref_sha,weights=[b_sha,l_sha],
                        frames=[i for i,_,_ in rows],arms=list(ARMS),repeats=REPEATS,
                        timing='Warm single-image in-memory RGB, CPU preprocessing and focal solve included. Label scoring excluded.')
            path = out/'protocol.json'
            if path.is_file() and json.loads(path.read_text())!=spec:
                raise ValueError('H66 protocol differs between batches')
            if not path.is_file():
                save(path,spec)
            _,r,l = todo[0]
            warm_rgb = l(r)[0]
            for arm in ARMS:
                timed(B,L,warm_rgb,device,arm)
                host_guard(device,deadline,swap)
            for i,(identity,row,loader) in enumerate(todo):
                rgb,z,K = loader(row)
                yy,xx,truth,_ = labelled_pixels((rgb,z,K,None),identity)
                latency,estimates = [],{}
                for repeat in range(REPEATS):
                    turn = (i+repeat)%len(ARMS)
                    for arm in ARMS[turn:]+ARMS[:turn]:
                        (depth,lens),seconds = timed(B,L,rgb,device,arm)
                        if not np.isfinite(depth).all():
                            raise FloatingPointError(f'Invalid MPS depth in {arm}/{identity["id"]}')
                        state = host_guard(device,deadline,swap)
                        latency.append(dict(identity,arm=arm,repeat=repeat,seconds=seconds,**state))
                        estimates[arm] = depth,lens
                parity = []
                for arm,(depth,lens) in estimates.items():
                    pred = samples(depth,xx,yy,z.shape)
                    metrics = dict(zip(METRICS,quality(truth,np.maximum(.01,pred),0.)))
                    cpu = native[identity['id'],arm]
                    parity.append(dict(identity,arm=arm,n=len(truth),focal=lens,
                                       focal_cpu_delta=abs(lens-float(cpu['focal'])),
                                       absrel_cpu_delta=abs(metrics['raw_absrel']-float(cpu['raw_absrel'])),
                                       **metrics))
                save(cache/f'{identity["id"]}.json',dict(timing=latency,parity=parity))
                print(f'{stage} {identity["id"]} timed across all arms',flush=True)
        except InterruptedError as err:
            print(str(err),flush=True)
            return 76
    per_view = [json.loads((cache/f'{i["id"]}.json').read_text()) for i,_,_ in rows]
    for key,name in (('timing','timing.csv'),('parity','per_frame.csv')):
        values = [r for record in per_view for r in record[key]]
        with (out/name).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    timing = []
    for split in ('DrivingStereo','DrivingStereoNew'):
        for arm in ARMS:
            values = [r['seconds'] for v in per_view for r in v['timing'] if r['split']==split and r['arm']==arm]
            timing.append(dict(split=split,arm=arm,n=len(values),p50_s=float(np.median(values)),
                               p90_s=float(np.quantile(values,.9))))
    save(out/'measurements.json',dict(timing=timing,mps_metrics=[r for v in per_view for r in v['parity']]))
    done = dict(stage=stage,status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-start,
                frames=len(rows),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
