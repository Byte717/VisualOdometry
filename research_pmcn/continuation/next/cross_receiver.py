"""H62: replay frozen ViT-B camera estimates on the ViT-L receiver."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .affine_replay import cases, load
from .decoder_adapt import guard
from .drivingstereo_extra import read_extra
from .replay_decoder import METRICS, image_tensor
from .rotation_replay import split_depth
from .virtual_camera import decode, fov, model_cpu, norm_focal, recover, resize, samples

BUDGET_B = 576
BUDGET_L = 1800
BUDGET_REF = BUDGET_B+BUDGET_L


def panel():
    views, readers = cases()
    rows, readers['DrivingStereoNew'] = read_extra()
    views.extend((dict(split='DrivingStereoNew',id=r.sample_id,group=r.group,family=r.family),r)
                 for r in rows)
    if len({i['id'] for i,_ in views})!=len(views):
        raise ValueError('Frozen cross-receiver panel contains duplicate frames')
    return views, readers


def labelled_pixels(clip, identity):
    rgb,z,K,material = clip
    lo,hi = (.3,1.5) if material is not None else (.15,120.)
    yy,xx = np.where(np.isfinite(z)&(z>=lo)&(z<=hi))
    if not len(yy):
        raise ValueError(f'No labelled pixels in {identity["id"]}')
    if len(yy)>24000:
        rng = np.random.default_rng(int(sha256(identity['id'].encode()).hexdigest()[:8],16))
        kept = rng.choice(len(yy),24000,replace=False)
        yy,xx = yy[kept],xx[kept]
    return yy,xx,z[yy,xx],float(K[0,0]/rgb.shape[1])


def assess(identity, clip, arm, depth, focal, seconds, n, support):
    yy,xx,z,real_f = support
    values = samples(depth.astype(np.float32),xx,yy,clip[1].shape)
    if not np.isfinite(values).all() or not np.isfinite(focal) or focal<=0:
        raise FloatingPointError(f'Invalid focal replay for {identity["id"]}/{arm}')
    return dict(identity,arm=arm,n=len(z),tokens=n,seconds=seconds,focal=focal,
                focal_error=abs(float(np.log(focal/real_f))),nonpositive=float((values<=0).mean()),
                **dict(zip(METRICS,quality(z,np.maximum(.01,values),0.))))


@torch.inference_mode()
def small(model, identity, clip):
    image = image_tensor(clip[0])
    support = labelled_pixels(clip,identity)
    start = time.monotonic()
    enc = ma.encode(model,image,BUDGET_B)
    d,_,native = recover(ma.decode(model,enc))
    lens = norm_focal(native,*d.shape)
    elapsed = time.monotonic()-start
    return assess(identity,clip,'B576',d,lens,elapsed,enc['base_h']*enc['base_w'],support)


@torch.inference_mode()
def large(model, identity, clip, donor):
    rgb = resize(clip[0])
    support = labelled_pixels(clip,identity)
    tick = time.monotonic()
    raw = decode(model,rgb,BUDGET_L)
    d,_,native = recover(raw)
    model_time = time.monotonic()-tick
    lens = norm_focal(native,*d.shape)
    h,w = ma.token_grid(BUDGET_L,*d.shape)
    core_tokens = h*w
    tick = time.monotonic()
    high,_,high_f = recover(decode(model,rgb,BUDGET_REF))
    high_time = time.monotonic()-tick
    h,w = ma.token_grid(BUDGET_REF,*high.shape)
    candidates = [
        ('baseline',d,lens,model_time,core_tokens),
        ('L2376',high,norm_focal(high_f,*high.shape),high_time,h*w),
    ]
    _, spatial = split_depth(d)
    for kind,option in (('B576',donor['focal']),('mean',float(np.sqrt(lens*donor['focal'])))):
        tick = time.monotonic()
        guided,_,_ = recover(raw,fov(option))
        elapsed = model_time+donor['seconds']+time.monotonic()-tick
        global_depth = np.exp(split_depth(guided)[0]+spatial).astype(np.float32)
        metric_time = model_time+donor['seconds']+time.monotonic()-tick
        tokens = core_tokens+donor['tokens']
        candidates.extend([(kind+'_full',guided,option,elapsed,tokens),
                           (kind+'_metric',global_depth,option,metric_time,tokens)])
    known = support[-1]
    tick = time.monotonic()
    calibrated,_,_ = recover(raw,fov(known))
    candidates.append(('known_focal',calibrated,known,model_time+time.monotonic()-tick,core_tokens))
    return [assess(identity,clip,*value,support) for value in candidates]


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start+4800
    files = ('cross_receiver.py','affine_replay.py','drivingstereo_extra.py','replay_decoder.py','virtual_camera.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    stage = 'H62'
    out = RUNS/f'{stage}-{source}'
    out.mkdir(exist_ok=True)
    b_cache,l_cache = out/'b_frame',out/'l_frame'
    b_cache.mkdir(exist_ok=True)
    l_cache.mkdir(exist_ok=True)
    rows,readers = panel()
    todo_b = [(r,item) for r,item in rows if not (b_cache/f'{r["id"]}.json').is_file()]
    todo_l = [(r,item) for r,item in rows if not (l_cache/f'{r["id"]}.json').is_file()]
    device = torch.device('cpu')
    protocol = dict(source=source,files=digests,v5_code=code_identity(),large_model=data.BASE_SHA,
                    budgets=[BUDGET_B,BUDGET_L,BUDGET_REF],frames=[r for r,_ in rows],
                    primary='Fixed native ViT-B focal and geometric-mean focal, both RGB-only. New routes are separate; all older panels are fixed replays.')
    target = out/'protocol.json'
    if target.is_file() and json.loads(target.read_text())!=protocol:
        raise ValueError('Frozen H62 protocol changed between frame batches')
    if not target.is_file():
        save(target,protocol)
    if todo_b:
        guard(device,deadline,preflight=True)
        model,weight = model_cpu('b')
        for row,item in todo_b[:8]:
            result = small(model,row,load(row,item,readers))
            save(b_cache/f'{row["id"]}.json',dict(result,sha=weight))
            print(f'{stage} B {row["id"]} normalized focal={result["focal"]:.4f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        return 75
    if todo_l:
        guard(device,deadline,preflight=True)
        model,_ = model_cpu('l')
        for row,item in todo_l[:4]:
            donor = json.loads((b_cache/f'{row["id"]}.json').read_text())
            scores = large(model,row,load(row,item,readers),donor)
            save(l_cache/f'{row["id"]}.json',scores)
            print(f'{stage} L {row["id"]} native raw={scores[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo_l)>4:
            return 75
    results = []
    for identity,_ in rows:
        baseline = json.loads((b_cache/f'{identity["id"]}.json').read_text())
        baseline.pop('sha')
        results.extend((baseline,*json.loads((l_cache/f'{identity["id"]}.json').read_text())))
    with (out/'per_frame.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    done = dict(stage=stage,status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-start,frames=len(rows),command=list(argv))
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
