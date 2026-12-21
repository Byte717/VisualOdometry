"""Paired evaluation on a common mask with seed-inclusive hierarchical bootstrap intervals.

  python -m research_reset.architecture_v1.s7.score            -> s7/results/{per_image.csv, endpoints.json, comparisons.json}
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math

import numpy as np
import torch

from . import dmc
from .assets import CACHE, HERE
from .cache import frames, load, log, sample
from depthModelMax.v2.metrics import boundary_metrics

RESULTS = HERE/'results'
PRED = CACHE/'pred'
SEEDS = (0, 1, 2)
DENSE = ('ARKitScenes', 'SUNRGBD')
COHORTS = ('dev', 'sun', 's6_dev')

# arm -> (model group for the seed draw, loader kind, source)
ARMS = {
    'L1200': ('L', 'untouched', 1200), 'L1728': ('L', 'untouched', 1728), 'L3600': ('L', 'untouched', 3600),
    'cal': ('cal', 'scale', ('cal', 'log_scale', 3600)),
    'cal_family': ('cal_family', 'scale', ('cal_family', 'log_scale', 3600)),
    'cal_s6@1728': ('cal_s6', 'scale', ('cal_s6', 'log_scale', 1728)),
    'CLS': ('CLS', 'scale', ('CLS', 'log_scale', 3600)),
    'DMC_ce.direct': ('DMC_ce', 'direct', 'DMC_ce'),
    'DMC_ce.uniform': ('DMC_ce', 'scale', ('DMC_ce', 'log_scale_U', 3600)),
    'DMC_ce.weighted': ('DMC_ce', 'scale', ('DMC_ce', 'log_scale_W', 3600)),
    'DMC_U': ('DMC_U', 'scale', ('DMC_U', 'log_scale_U', 3600)),
    'DMC_W': ('DMC_W', 'scale', ('DMC_W', 'log_scale_W', 3600)),
}
for _ft in ('FT_s6', 'FT_lo', 'FT_hi'):
    for _n in (3600, 1728):
        ARMS[f'{_ft}@{_n}'] = (_ft, 'map', f'{_ft}@{_n}')
DETERMINISTIC = {'L', 'cal', 'cal_family', 'cal_s6'}

COMPARISONS = [  # (candidate, reference): Δ = 100·(1 − candidate/reference) on raw AbsRel; positive = candidate better
    ('L3600', 'L1728'), ('L1728', 'L1200'),
    ('cal', 'L3600'), ('cal_family', 'L3600'), ('CLS', 'L3600'), ('CLS', 'cal'),
    ('FT_lo@3600', 'cal'), ('FT_hi@3600', 'cal'), ('FT_lo@1728', 'cal'), ('FT_hi@1728', 'cal'),
    ('FT_hi@3600', 'L3600'), ('FT_lo@3600', 'L3600'), ('FT_s6@1728', 'L1728'), ('FT_s6@1728', 'cal_s6@1728'),
    ('cal_s6@1728', 'L1728'),
    ('DMC_W', 'CLS'), ('DMC_W', 'cal'), ('DMC_W', 'L3600'), ('DMC_W', 'DMC_U'), ('DMC_W', 'FT_hi@3600'),
    ('DMC_W', 'FT_lo@3600'), ('DMC_U', 'CLS'),
    ('DMC_ce.weighted', 'DMC_ce.uniform'), ('DMC_ce.uniform', 'DMC_ce.direct'), ('DMC_ce.weighted', 'CLS'),
]


def available():
    out = {}
    for arm, (group, kind, src) in ARMS.items():
        if kind == 'untouched':
            out[arm] = [0]
            continue
        folder = src[0] if kind == 'scale' else src
        seeds = [s for s in SEEDS if (PRED/folder/str(s)).is_dir()]
        if seeds:
            out[arm] = seeds
    return out


def prediction(arm, seed, fid, shape):
    group, kind, src = ARMS[arm]
    if kind == 'untouched':
        o = load(CACHE/f'o{src}'/f'{fid}.pt')
        return o['z_rel']*o['log_scale'].exp(), o['valid']
    if kind == 'map':
        d = load(PRED/src/str(seed)/f'{fid}.pt')['depth'].float()
        return d, torch.isfinite(d) & (d > 0)
    if kind == 'direct':
        p = load(PRED/src/str(seed)/f'{fid}.pt')
        o = load(CACHE/'o3600'/f'{fid}.pt')
        return dmc.direct_depth(p['mu'][None], shape)[0], o['valid']
    folder, key, tokens = src
    p = load(PRED/folder/str(seed)/f'{fid}.pt')
    o = load(CACHE/f'o{tokens}'/f'{fid}.pt')
    return o['z_rel']*math.exp(p[key]), o['valid']


def metrics(d, gt, common, native, dense):
    p, z = d[common].double(), gt[common].double()
    ratio = p/z
    lr = ratio.log()
    med = lr.median().item()
    f1 = None
    if dense:
        b = boundary_metrics(torch.where(common, d, 1.)[None], gt[None], common[None])
        if b:
            f1 = b[0]['edge_f1']
    return dict(raw=(ratio-1).abs().mean().item(), signed_log=med, abs_log=abs(med),
                aligned=(ratio*math.exp(-med)-1).abs().mean().item(), edge_f1=f1,
                coverage=int(native.sum())/max(1, int(torch.isfinite(gt).sum())), n=int(common.sum()))


def per_image():
    arms = available()
    rows = []
    for cohort in COHORTS:
        items = [r for r in frames() if r['role'] == cohort]
        names = [a for a in arms if not (cohort != 's6_dev' and a.startswith(('cal_s6', 'FT_s6')))]
        for r in items:
            gt = sample(r['id'])[1]
            preds = {(a, s): prediction(a, s, r['id'], tuple(gt.shape)) for a in names for s in arms[a]}
            common = torch.isfinite(gt) & (gt > 0)
            for d, v in preds.values():
                common &= v & torch.isfinite(d) & (d > 0)
            if common.sum() < 50:
                raise ValueError(f"Empty common mask {r['id']}")
            for (a, s), (d, v) in preds.items():
                native = v & torch.isfinite(d) & (d > 0) & torch.isfinite(gt)
                rows.append(dict(cohort=cohort, arm=a, seed=s, id=r['id'], dataset=r['dataset'], scene=r['scene'],
                                 **metrics(d, gt, common, native, r['dataset'] in DENSE)))
        log('scored', cohort=cohort, frames=len(items), arms=len(names))
    return rows


FIELDS = ('raw', 'signed_log', 'abs_log', 'aligned', 'edge_f1', 'coverage')


def tables(rows):
    """cohort -> arm -> seed -> field -> family -> per-scene array (scene order shared)."""
    scenes = defaultdict(lambda: defaultdict(set))
    for r in rows:
        scenes[r['cohort']][r['dataset']].add(r['scene'])
    order = {c: {d: sorted(s) for d, s in fam.items()} for c, fam in scenes.items()}
    acc = defaultdict(list)
    for r in rows:
        acc[r['cohort'], r['arm'], r['seed'], r['dataset'], r['scene']].append(r)
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    keys = {(c, a, s) for c, a, s, _, _ in acc}
    for c, a, s in keys:
        for field in FIELDS:
            out[c][a][s][field] = {}
            for d, sc in order[c].items():
                vals = []
                for x in sc:
                    v = [q[field] for q in acc[c, a, s, d, x] if q[field] is not None]
                    vals.append(np.mean(v) if v else np.nan)
                out[c][a][s][field][d] = np.array(vals)
    return out, order


def composite(fam, field, idx=None):
    means = []
    for d, v in fam.items():
        x = v if idx is None else v[idx[d]]
        if np.isfinite(x).any():
            means.append(np.nanmean(x))
    if not means:
        return None
    if field in ('raw', 'aligned', 'abs_log'):
        return float(np.exp(np.mean(np.log(means))))
    return float(np.mean(means))


def summarize(tab, order, draws=4000, seed=711):
    rng = np.random.default_rng(seed)
    end, comp = {}, {}
    for c, arms in tab.items():
        end[c] = {}
        for a, seeds in arms.items():
            per_seed = {s: {f: composite(seeds[s][f], f) for f in FIELDS} for s in seeds}
            fam = {d: float(np.mean([np.nanmean(seeds[s]['raw'][d]) for s in seeds])) for d in order[c]}
            end[c][a] = dict(seeds=sorted(seeds), **{f: (None if any(v[f] is None for v in per_seed.values())
                                                         else float(np.mean([v[f] for v in per_seed.values()]))) for f in FIELDS},
                             raw_seed_sd=float(np.std([v['raw'] for v in per_seed.values()], ddof=1)) if len(seeds) > 1 else 0.,
                             raw_by_family=fam)
        groups = sorted({ARMS[a][0] for a in arms})
        samples = defaultdict(list)
        for _ in range(draws):
            idx = {d: rng.integers(len(s), size=len(s)) for d, s in order[c].items()}
            pick = {g: None for g in groups}
            for a, seeds in arms.items():
                g = ARMS[a][0]
                if pick[g] is None:
                    pick[g] = int(rng.choice(sorted(seeds)))
                s = pick[g] if pick[g] in seeds else sorted(seeds)[0]
                samples[a].append(composite(seeds[s]['raw'], 'raw', idx))
        comp[c] = {}
        for cand, ref in COMPARISONS:
            if cand in samples and ref in samples:
                x = 100*(1-np.array(samples[cand])/np.array(samples[ref]))
                point = 100*(1-end[c][cand]['raw']/end[c][ref]['raw'])
                comp[c][f'{cand} vs {ref}'] = dict(delta=point, ci=np.quantile(x, [.025, .975]).tolist(),
                                                   p_le_0=float((x <= 0).mean()))
    return end, comp


def main(argc: int, *argv: str) -> int:
    RESULTS.mkdir(exist_ok=True)
    rows = per_image()
    with (RESULTS/'per_image.csv').open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tab, order = tables(rows)
    end, comp = summarize(tab, order)
    (RESULTS/'endpoints.json').write_text(json.dumps(end, indent=1, allow_nan=False))
    (RESULTS/'comparisons.json').write_text(json.dumps(comp, indent=1, allow_nan=False))
    log('done', rows=len(rows))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
