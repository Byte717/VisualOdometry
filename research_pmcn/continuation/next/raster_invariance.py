"""H57: audit dependence on aspect ratio under ray-preserving raster resampling."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .metric_replay import fixed_heads
from .replay_decoder import METRICS, image_tensor
from .resolution_mediation import cases, load
from .scale_votes import TOKENS, predict
from .virtual_camera import model_cpu, samples

RATIOS = (1., 1.22, 1./1.22)


def resample(image, shape):
    return F.interpolate(image, size=shape, mode='bilinear', align_corners=False, antialias=True)


@torch.inference_mode()
def outputs(model, rgb, heads):
    normal = image_tensor(rgb)
    h, w = normal.shape[-2:]
    # Use one common band-limited image to hold visual content constant.
    # Both dimensions of the donor are smaller than any output raster.
    common = resample(normal, (round(.78*h), round(.78*w)))
    device = torch.device('cpu')
    stock = None
    native_cls = None
    for index, ratio in enumerate(RATIOS):
        render = resample(common, (round(h*ratio), round(w/ratio)))
        encoded, base = predict(model, render, device)
        if index == 0:
            stock = base
            native_cls = encoded['cls']
        fixed_geom = resample(stock[:, None], base.shape[-2:])[:, 0]
        fixed_cls = dict(encoded, cls=native_cls)
        depths = [('frozen', 'stock', base[0].exp().numpy(), 0., 0., 0.)]
        for tag, arm, head, _ in heads:
            residual = float(head(encoded, base, 'global')[0][0])
            held_geometry = float(head(encoded, fixed_geom, 'global')[0][0])
            held_geometry_cls = float(head(fixed_cls, fixed_geom, 'global')[0][0])
            depths.append((arm, tag, (base[0]+residual).exp().numpy(), residual,
                           held_geometry, held_geometry_cls))
        yield index, ratio, encoded['base_h'] * encoded['base_w'], depths


def score(model, row, heads):
    rgb, depth = load(row, None)
    predictions = list(outputs(model, rgb, heads))
    yy, xx = np.nonzero(np.isfinite(depth) & (depth >= .15) & (depth <= 120.))
    if not len(yy):
        raise ValueError(f'No labelled pixels in {row["id"]}')
    if len(yy)>12000:
        rng = np.random.default_rng(int(sha256(row['id'].encode()).hexdigest()[:8], 16))
        kept = rng.choice(len(yy), 12000, replace=False)
        yy, xx = yy[kept], xx[kept]
    truth = depth[yy, xx]
    metrics, causal = [], []
    reference = {}
    for index, ratio, tokens, depths in predictions:
        identity = dict(id=row['id'], group=row['group'], family=row['family'],
                        split='reference' if index == 0 else f'aspect_{index}')
        for arm, tag, d, adjustment, fixed, held in depths:
            actual = samples(d, xx, yy, depth.shape)
            if not np.isfinite(actual).all():
                raise FloatingPointError(f'Nonfinite raster prediction {row["id"]}/{tag}')
            actual = np.maximum(.01, actual)
            if index == 0:
                reference[tag] = actual, adjustment
            baseline, initial = reference[tag]
            log_difference = np.log(actual)-np.log(baseline)
            metrics.append(dict(identity, arm=arm, seed=tag, n=len(actual), tokens=tokens, raster_ratio=ratio,
                                **dict(zip(METRICS,quality(truth,actual,0.)))))
            causal.append(dict(identity, arm=arm, seed=tag, raster_ratio=ratio,
                               mean_log_depth_drift=float(log_difference.mean()),
                               mean_absolute_log_drift=float(np.abs(log_difference).mean()),
                               aligned_log_drift=float(np.abs(log_difference-log_difference.mean()).mean()),
                               adjustment_drift=adjustment-initial,
                               held_geometry_drift=fixed-initial, held_geometry_cls_drift=held-initial))
    return dict(metrics=metrics, causal=causal)


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + 2200
    files = ('raster_invariance.py', 'resolution_mediation.py', 'metric_replay.py', 'scale_votes.py')
    digests = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:16]
    stage = 'H57'
    out = RUNS / f'{stage}-{source}'
    cache = out / 'frames'
    cache.mkdir(parents=True, exist_ok=True)
    rows = [r for r in cases() if r['split']=='archive_development']
    todo = [r for r in rows if not (cache/f'{r["id"]}.json').is_file()]
    if todo:
        device = torch.device('cpu')
        guard(device, deadline, preflight=True)
        model, weight = model_cpu('b')
        with torch.inference_mode():
            features, _ = predict(model, torch.zeros(1, 3, 108, 192), device)
        heads = fixed_heads((features['features'].shape[1], features['cls'].shape[1]))
        protocol = dict(source=source, v5_code=code_identity(), files=digests, weight=weight, rows=rows,
                        ratios=list(RATIOS), checkpoints={tag:sha for tag,_,_,sha in heads},
                        notes='Same rays and labelled points at matched normalized coordinates. Predictors use RGB and frozen model outputs. Labels enter scoring only.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text()) != protocol:
            raise ValueError('Frozen H57 protocol changed between frame batches')
        if not path.is_file():
            save(path, protocol)
        for row in todo[:6]:
            save(cache/f'{row["id"]}.json', score(model, row, heads))
            print(f'{stage} {row["id"]} references and two equal-area raster changes saved', flush=True)
            try:
                guard(device, deadline)
            except MemoryError:
                return 75
        if len(todo)>6:
            return 75
    results = [json.loads((cache/f'{r["id"]}.json').read_text()) for r in rows]
    for key, name in (('metrics','per_frame.csv'), ('causal','causal.csv')):
        values = [record for item in results for record in item[key]]
        with (out/name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    complete = dict(stage=stage,status='completed',source=source,frames=len(rows),
                    wall_s=time.monotonic()-start,epoch_s=time.time(),command=list(argv))
    save(out/'done.json',complete)
    append_event(complete)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
