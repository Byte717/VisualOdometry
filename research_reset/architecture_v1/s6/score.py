"""Paired scene-level evaluation. Loads predictions only, no training or checkpoint selection."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
import time

import numpy as np
import torch

from depthModelMax.v2.metrics import boundary_metrics
from .assets import HERE
from .cache import CACHE, PRED, init, read, rows
from .learn import PRIMARY, REPEAT, TRANSFER, order

FIELDS = ('raw', 'aligned', 'scale', 'edge_f1', 'coverage', 'native_raw')
REFS = ['B432', 'L432', 'B1728', 'L1728', 'B2592']


def metrics(depth, gt, common, native, dense):
    """Global scale: absolute median log ratio. Aligned: historical oracle ratio of medians."""
    n = int(common.sum())
    if n < 50 or not torch.isfinite(depth[common]).all():
        raise ValueError('Insufficient common support')
    p, z = depth[common].numpy().astype('float64'), gt[common].numpy().astype('float64')
    ratio = p/z
    edge = None
    if dense:
        b = boundary_metrics(torch.where(common, depth, 1.)[None], gt[None], common[None])
        if b:
            edge = b[0]['edge_f1']
    gt_n, native_n = int(gt.isfinite().sum()), int(native.sum())
    return dict(raw=float(np.mean(abs(ratio-1))), aligned=float(np.mean(abs(ratio*np.median(z)/np.median(p)-1))),
                scale=float(abs(np.median(np.log(ratio)))), edge_f1=edge,
                gt=gt_n, valid=n, native_valid=native_n, coverage=native_n/gt_n,
                native_raw=float((depth[native]/gt[native]-1).abs().double().mean()))


def ensemble(a, b):
    return (a[0]*b[0]).clamp_min(0).sqrt(), a[1] & b[1]


def evaluate(items, panel, dev, runs):
    for i in dev:
        row = items[i]
        gt = read(CACHE/'label'/str(i))[0]
        base = {key: read(PRED/key/str(i)) for key in REFS}
        base['geo432'] = ensemble(base['B432'], base['L432'])
        base['geo1728'] = ensemble(base['B1728'], base['L1728'])
        full = {(key, 0, 0): pred for key, pred in base.items()}
        for seed, arms in runs.items():
            for arm in arms:
                for mark in (('40', '80', 'end') if i in panel else ('end',)):
                    full[arm, seed, 160 if mark == 'end' else int(mark)] = read(PRED/f'{arm}_{seed}_{mark}'/str(i))
        common = gt.isfinite()
        for d, valid in full.values():
            common = common & valid & torch.isfinite(d) & (d > 0)
        for (arm, seed, step), (d, m) in full.items():
            valid = gt.isfinite() & m & torch.isfinite(d) & (d > 0)
            if common.sum() < 50:
                raise ValueError(f'{i} {arm} empty common mask; native support {int(valid.sum())}')
            yield dict(index=i, dataset=row['dataset'], scene=row['scene'], panel=int(i in panel),
                       arm=arm, seed=seed, step=step, **metrics(d, gt, common, valid, row['dataset']=='ARKitScenes'))


def aggregate(records, panel):
    """Keep one row per scene before averaging; equal domain weighting on log scale for AbsRel."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in records:
        if panel and not r['panel']:
            continue
        if not panel and r['step'] not in (0, 160):
            continue
        key = f"{r['arm']}:{r['seed']}:{r['step']}"
        groups[key][r['dataset']][r['scene']].append(r)
    summary, vectors = {}, {}
    for key, families in groups.items():
        summary[key], vectors[key] = {}, {}
        for name, scenes in sorted(families.items()):
            out = {}
            for field in FIELDS:
                per_scene = []
                for sc in sorted(scenes):
                    values = [r[field] for r in scenes[sc] if r[field] is not None]
                    if values:
                        per_scene.append(np.mean(values))
                if field == 'raw':
                    vectors[key][name] = np.array(per_scene)
                out[field] = float(np.mean(per_scene)) if per_scene else None
            summary[key][name] = out
        for field in ('raw', 'aligned', 'native_raw'):
            summary[key][field] = math.sqrt(summary[key]['ARKitScenes'][field]*summary[key]['Argoverse2'][field])
        summary[key]['scale'] = np.mean([summary[key][n]['scale'] for n in families]).item()
        summary[key]['edge_f1'] = summary[key]['ARKitScenes']['edge_f1']
    return summary, vectors


def intervals(vectors):
    rng = np.random.default_rng(611)
    reference = next(iter(vectors.values()))
    draws = {ds: rng.integers(len(v), size=(4000, len(v))) for ds, v in reference.items()}
    sampled = {k: np.sqrt(np.prod([v[ds][idx].mean(1) for ds, idx in draws.items()], axis=0))
               for k, v in vectors.items()}
    return {k: {b: np.quantile(100*(1-v/ref), [.025, .975]).tolist()
                for b, ref in sampled.items() if b != k} for k, v in sampled.items()}


def main(argc: int, *argv: str) -> int:
    init(argv)
    t = time.monotonic()
    items = rows()
    _, panel, dev = order(items, 61)
    runs = {61: PRIMARY}
    if argv[2:] == ('repeat',):
        runs[73] = REPEAT
    elif argv[2:] == ('transfer',):
        runs = {73: TRANSFER}
    elif argc > 2:
        runs[73] = argv[2:]
    records = list(evaluate(items, panel, dev, runs))
    output = HERE/argv[1]
    output.mkdir(exist_ok=False)
    with (output/'per_image.csv').open('w') as f:
        w = csv.DictWriter(f, list(records[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    final, vectors = aggregate(records, False)
    for name, data in [('endpoints', final), ('panel', aggregate(records, True)[0]), ('paired_ci', intervals(vectors))]:
        (output/f'{name}.json').write_text(json.dumps(data, indent=1, allow_nan=False))
    print('arm raw indoor outdoor aligned abs_log_scale indoor_edge_f1 native_raw')
    for key, x in final.items():
        print(key, *[round(v, 5) for v in (x['raw'], x['ARKitScenes']['raw'], x['Argoverse2']['raw'],
                                         x['aligned'], x['scale'], x['edge_f1'], x['native_raw'])])
    print('seconds', time.monotonic()-t)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
