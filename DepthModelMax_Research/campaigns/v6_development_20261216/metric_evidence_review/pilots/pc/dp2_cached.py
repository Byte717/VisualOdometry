"""Pilot PC-0: cached Depth Pro 2 complementary-evidence analysis against the ViT-L + FoundationGeo ensemble. CPU only, reads session-1 cache arrays, NO new inference.

What this adds beyond the earlier review script a03 (which used the in-domain ViT-L V6 head as baseline) and the primary session's V615/V616 (y* correlations, learned complement):
  * baseline = the UNLEARNED ViT-L + FoundationGeo log-mean ensemble (the strongest transfer result so far), not a trained head;
  * error structure is MEASURED, never assumed: corr(y*_DP2, y*_ens), sd ratio, Spearman/winsorised variants (HC1);
  * leave-one-domain-out transfer of the single cue coefficient (centring mean and beta from other domains only);
  * negative controls: cue shuffled within domain; cue from a different frame of the same scene group;
  * support sensitivity: the cached pixel locations are GT-valid locations, so the cue is NOT DEPLOYABLE as computed here. It is reported with the raw location set and with
    location weights that equalise the image-location density within a dataset; neither makes it deployable (a deployable cue needs dense depth from both models at
    GT-independent locations, which needs DP2 to be re-run; its weights were deleted at session-1 closeout).
Only `dev` views exist for DP2 (581 AV2 + SUN RGB-D views); few units reach 20 groups, so most units are 'unresolved' and the session-2 gate can be at best INCOMPLETE.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from ..common import aggregate as AG, stats, units

NON_DEPLOYABLE = 'NON_DEPLOYABLE: cue computed at GT-valid pixel locations of the evaluation cache'


def load_views(campaign, scratch, foundations=('A.vitl', 'foundationgeo', 'depthpro2-l'), bucket='dev'):
    units.check_buckets([bucket])
    mdir = Path(campaign) / 'manifests'
    man = {f: {m['view_id']: m for m in map(json.loads, (mdir / f'cache_{f}.jsonl').read_text().splitlines()) if not m.get('failed') and m['view'] == 'orig' and m['bucket'] == bucket}
           for f in foundations}
    ids = sorted(set.intersection(*[set(v) for v in man.values()]))
    views = []
    for vid in ids:
        zs = {f: np.load(Path(scratch) / 'cache' / f / f'{vid}.npz') for f in foundations}
        yx = zs[foundations[0]]['yx']
        if any(not np.array_equal(np.nan_to_num(yx), np.nan_to_num(zs[f]['yx'])) for f in foundations):
            continue                                   # different pixel sets: skip (counted by the caller via n_loaded vs n_ids)
        m = man[foundations[0]][vid]
        views.append({'view_id': vid, 'dataset': m['dataset'], 'family': units.family_of(m['dataset'], m['camera_id']), 'gkey': f"{m['dataset']}:{m['group']}",
                      'gt': zs[foundations[0]]['gt'].astype(float), 'yx': yx, **{f: zs[f]['logD_u'].astype(float) for f in foundations}})
    return views, len(ids)


def location_weights(views, bins=8):
    """Per-view pixel weights ~ 1 / (density of cached pixel locations of that DATASET), normalised per view: equalises image-location coverage inside a dataset."""
    dens = {}
    for d in {v['dataset'] for v in views}:
        yx = np.concatenate([v['yx'] for v in views if v['dataset'] == d])
        H, _, _ = np.histogram2d(yx[:, 0], yx[:, 1], bins=bins, range=[[0, 1], [0, 1]])
        dens[d] = H / H.sum()
    out = []
    for v in views:
        i = np.clip((v['yx'][:, 0] * bins).astype(int), 0, bins - 1)
        j = np.clip((v['yx'][:, 1] * bins).astype(int), 0, bins - 1)
        w = 1.0 / np.maximum(dens[v['dataset']][i, j], 1e-6)
        out.append(w / w.sum())
    return out


def _wmedian(x, w):
    ok = np.isfinite(x) & np.isfinite(w)
    return stats.weighted_median(x[ok], w[ok])


def build(views, cue_from='depthpro2-l', members=('A.vitl', 'foundationgeo')):
    """Per-view arrays: ensemble y*, cue variants (raw / location-weighted / half-split), per-model y*, AbsRel inputs."""
    W = location_weights(views)
    rows = []
    for v, w in zip(views, W):
        ens = np.mean([v[m] for m in members], axis=0)
        ok = np.isfinite(ens) & np.isfinite(v[cue_from]) & np.isfinite(v['gt'])
        if ok.sum() < 100:
            continue
        diff = v[cue_from] - ens
        rng = np.random.default_rng(zlib.crc32(v['view_id'].encode()))
        half = rng.random(len(diff)) < 0.5
        rows.append({'view': v, 'ens': ens, 'ok': ok, 'cue_raw': float(np.median(diff[ok])), 'cue_locw': float(_wmedian(np.where(ok, diff, np.nan), w)),
                     'cue_halfA': float(np.median(diff[ok & half])) if (ok & half).sum() > 20 else float('nan'),
                     'cue_halfB': float(np.median(diff[ok & ~half])) if (ok & ~half).sum() > 20 else float('nan'),
                     'ystar_ens': stats.oracle_log_scale(ens[ok], v['gt'][ok]), 'ystar_cue_model': stats.oracle_log_scale(v[cue_from][ok], v['gt'][ok]),
                     'ystar_members': {m: stats.oracle_log_scale(v[m][ok], v['gt'][ok]) for m in members}})
    return rows


def error_structure(rows, robust=True):
    """HC1 quantities, MEASURED: corr and sd ratio of oracle scales, within-domain (family-demeaned) as well as pooled; Spearman and winsorised."""
    from scipy.stats import spearmanr
    fam = np.array([r['view']['family'] for r in rows])
    a = np.array([r['ystar_ens'] for r in rows])
    b = np.array([r['ystar_cue_model'] for r in rows])
    wins = lambda x: np.clip(x, *np.percentile(x, [5, 95]))
    out = {'n': len(rows), 'pooled_corr': float(np.corrcoef(a, b)[0, 1]), 'within_family_corr': float(np.corrcoef(stats.within_group_demean(a, fam), stats.within_group_demean(b, fam))[0, 1]),
           'sd_ratio_cue_model_over_ens': float(np.std(b) / np.std(a)), 'sd_ratio_robust': float(stats.weighted_median(np.abs(b - np.median(b)), np.ones_like(b)) / stats.weighted_median(np.abs(a - np.median(a)), np.ones_like(a)))}
    if robust:
        out['spearman'] = float(spearmanr(a, b)[0])
        out['winsorised_corr'] = float(np.corrcoef(wins(a), wins(b))[0, 1])
    return out


def partial_within_family(rows, key='cue_raw', n_boot=1000, seed=0):
    fam = np.array([r['view']['family'] for r in rows])
    g = np.array([r['view']['gkey'] for r in rows])
    c = np.array([r[key] for r in rows])
    y = np.array([r['ystar_ens'] for r in rows])
    out = {}
    for f in np.unique(fam):
        m = (fam == f) & np.isfinite(c)
        if m.sum() < 15:
            out[f] = {'n': int(m.sum()), 'unresolved': True}
            continue
        fn = lambda ii, c=c[m], y=y[m]: float(np.corrcoef(c[ii], y[ii])[0, 1]) if c[ii].std() > 0 and y[ii].std() > 0 else float('nan')
        p, lo, hi, _ = stats.cluster_bootstrap(fn, g[m], n_boot, seed)
        n_groups = len(np.unique(g[m]))
        out[f] = {'n': int(m.sum()), 'n_groups': n_groups, 'corr': p, 'ci_lo': lo, 'ci_hi': hi, 'adequate': n_groups >= units.MIN_GROUPS_ADEQUATE}
    return out


def lodo_fusion(rows, key='cue_raw', n_boot=1000, seed=0):
    """Leave-one-FAMILY-out: beta and centring mean from the other families (one parameter); y = beta (c - mean_c_train) applied to the ensemble; AbsRel change vs ensemble."""
    fam = np.array([r['view']['family'] for r in rows])
    c = np.array([r[key] for r in rows])
    y = np.array([r['ystar_ens'] for r in rows])
    g = np.array([r['view']['gkey'] for r in rows])
    base = np.array([stats.absrel(r['ens'][r['ok']], r['view']['gt'][r['ok']]) for r in rows])
    new = np.full(len(rows), np.nan)
    betas = {}
    for f in np.unique(fam):
        tr, te = (fam != f) & np.isfinite(c), fam == f
        cm = c[tr].mean()
        beta = float(((y[tr] - np.median(y[tr])) * (c[tr] - cm)).sum() / ((c[tr] - cm) ** 2).sum())
        betas[f] = beta
        for i in np.flatnonzero(te):
            r = rows[i]
            new[i] = stats.absrel(r['ens'][r['ok']], r['view']['gt'][r['ok']], beta * (c[i] - cm)) if np.isfinite(c[i]) else base[i]
    fr = AG.family_table(base, new, fam, g, n_boot, seed)
    agg = AG.aggregate(base, new, fam, g, n_boot, seed)
    return {'betas': betas, 'families': [vars(f) | {'adequate': f.adequate} for f in fr], 'aggregate_adequate': agg,
            'all_family_geomean': stats.geomean_change([f.rel_change for f in fr]), 'note': 'families with < 20 groups are unresolved; the aggregate over adequate families may be empty'}


def controls(rows, key='cue_raw', seed=0):
    """Same LODO fusion with (a) the cue shuffled within family and (b) the cue of another frame of the same scene group."""
    out = {}
    fam = np.array([r['view']['family'] for r in rows])
    g = np.array([r['view']['gkey'] for r in rows])
    c = np.array([r[key] for r in rows])
    rng = np.random.default_rng(seed)
    sh = c.copy()
    for f in np.unique(fam):
        idx = np.flatnonzero(fam == f)
        sh[idx] = c[rng.permutation(idx)]
    other = np.full(len(c), np.nan)
    for gg in np.unique(g):
        idx = np.flatnonzero(g == gg)
        if len(idx) > 1:
            for i in idx:
                other[i] = c[rng.choice(idx[idx != i])]
    for name, arr in (('shuffled_within_family', sh), ('other_frame_same_scene_group', other)):
        rr = [dict(r, **{'ctl': arr[i]}) for i, r in enumerate(rows)]
        out[name] = lodo_fusion(rr, 'ctl')['all_family_geomean']
    return out


def run(campaign, scratch, n_boot=1000):
    views, n_ids = load_views(campaign, scratch)
    rows = build(views)
    res = {'deployability': NON_DEPLOYABLE, 'n_dev_views_in_manifests': n_ids, 'n_loaded': len(views), 'n_used': len(rows), 'error_structure': error_structure(rows)}
    for key in ('cue_raw', 'cue_locw'):
        res[key] = {'partial_within_family': partial_within_family(rows, key, n_boot), 'lodo': lodo_fusion(rows, key, n_boot), 'controls': controls(rows, key)}
    # split-half reliability of the cue itself (how much of the cue is stable pixel-set noise)
    a, b = np.array([r['cue_halfA'] for r in rows]), np.array([r['cue_halfB'] for r in rows])
    ok = np.isfinite(a) & np.isfinite(b)
    res['cue_split_half_corr'] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return res
