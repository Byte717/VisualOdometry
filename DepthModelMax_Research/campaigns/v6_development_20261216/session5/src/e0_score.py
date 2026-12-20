"""E0 scoring (ground truth used ONLY here, for evaluation). Reads the GT-free pairwise fits (e0/pairs_<dataset>.jsonl), builds the label arms and scores them at the cached GT pixels of the
V6 cache (2,048 pixels per view; committee logD = mean of ViT-L and FoundationGeo logD, as in the review's ensemble).
Arms: S single-view (c=0) | L_all all-view consensus | L_loo leave-one-out | M metric-pose | X_all / X_loo shuffled-scene controls | O_all / O_loo ORACLE ceilings (GT, not achievable).
Usage: e0_score.py dataset=arkitscenes"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S
from depthModelMax.v6 import campaign as C, cachedata as cd
from depthModelMax.v6.mv import consensus as CS

RNG = np.random.default_rng(0)
FOUND = {'committee': None, 'A.vitl': 'A.vitl', 'foundationgeo': 'foundationgeo'}


def cache_logD(f, vid, regime):
    z = np.load(C.SCRATCH / 'cache' / f / f'{vid}.npz')
    return z['logD_u' if regime == 'U' else 'logD_k'].astype(np.float64), z['gt'].astype(np.float64)


def view_logD(source, vid, regime):
    if source == 'committee':
        a, gt = cache_logD('A.vitl', vid, regime)
        b, gt2 = cache_logD('foundationgeo', vid, regime)
        assert np.array_equal(np.isfinite(gt), np.isfinite(gt2))
        return 0.5 * (a + b), gt
    return cache_logD(source, vid, regime)


def absrel(logD, gt, c):
    p = np.exp(logD + c)
    with np.errstate(invalid='ignore'):
        return float(np.nanmean(np.abs(p - gt) / gt))


def labels_for(rowfits, n, allowed=None):
    fits = {}
    for f in rowfits:
        if f['ok'] and (allowed is None or (f['i'] in allowed and f['j'] in allowed)):
            fits[(f['i'], f['j'])] = f
    return CS.consensus(n, {k: v for k, v in fits.items()})


def main(argc, *argv):
    o = dict(a.split('=', 1) for a in argv[1:argc])
    ds = o.get('dataset', 'arkitscenes')
    rows = [json.loads(l) for l in (S.S5 / 'e0' / f'pairs_{ds}.jsonl').read_text().splitlines()]
    scene_n = {}
    out_views, fail_counts, LD = [], {}, {}
    for r in rows:
        key = (r['source'], r['regime'])
        for f in r['fits']:
            fail_counts.setdefault(key, {}).setdefault('ok' if f['ok'] else f['reason'], 0)
            fail_counts[key]['ok' if f['ok'] else f['reason']] += 1
    recs = S.ark_records() if ds == 'arkitscenes' else S.eth3d_records()
    for r in rows:
        ids = r['ids']
        n = len(ids)
        coh = [k for k, v in enumerate(ids) if (recs[v]['cohort'] if ds == 'arkitscenes' else True)]
        variants = {'n_all': None, 'n_cohort': set(coh), 'n_cohort+2': set(coh) | set([k for k in range(n) if k not in coh][:2])}
        labs = {name: labels_for(r['fits'], n, al) for name, al in variants.items()}
        for k in coh:
            vid = ids[k]
            try:
                logD, gt = view_logD(r['source'], vid, r['regime'])
            except FileNotFoundError:
                continue
            if not np.isfinite(gt).any():
                continue
            LD[(r['source'], r['regime'], vid)] = (logD, gt)
            ystar = float(cd.oracle_log_scale(logD[None].astype(np.float32), gt[None].astype(np.float32))[0])
            ldl, _ = cache_logD('A.vitl', vid, r['regime']); ldf, _ = cache_logD('foundationgeo', vid, r['regime'])
            out_views.append({'scene': r['scene'], 'regime': r['regime'], 'source': r['source'], 'id': vid, 'k': k, 'n': n, 'n_cohort': len(coh), 'ystar': ystar,
                              'disagree': float(np.nanmedian(ldl - ldf)), 'base': absrel(logD, gt, 0.0), 'oracle_scalar': absrel(logD, gt, ystar),
                              **{f'lab_{name}': labs[name][k] for name in labs}})
    # fill GT-oracle ceilings (GT of the scene's scored views) and shuffled controls
    import itertools
    by = {}
    for v in out_views:
        by.setdefault((v['source'], v['regime']), {}).setdefault(v['scene'], []).append(v)
    for key, sc in by.items():
        for scene, vs in sc.items():
            ys = np.array([v['ystar'] for v in vs])
            for i, v in enumerate(vs):
                v['c_O_all'] = float(v['ystar'] - ys.mean())
                v['c_O_loo'] = float(v['ystar'] - np.delete(ys, i).mean()) if len(vs) > 1 else float('nan')
        scenes = sorted(sc)
        perm = {}
        order = list(RNG.permutation(len(scenes)))
        for a_, b_ in zip(order, order[1:] + order[:1]):
            perm[scenes[a_]] = scenes[b_]                                      # cyclic derangement over scenes (never itself)
        for scene, vs in sc.items():
            donors = sc[perm[scene]]
            for i, v in enumerate(vs):
                d = donors[i % len(donors)]
                v['donor'] = d['id']
                for name in ('n_all', 'n_cohort', 'n_cohort+2'):
                    v[f'shuf_{name}'] = d[f'lab_{name}']
    arms_def = {}
    for v in out_views:
        logD, gt = LD[(v['source'], v['regime'], v['id'])]
        c = {'S': 0.0}
        for name in ('n_all', 'n_cohort', 'n_cohort+2'):
            lab = v[f'lab_{name}']
            ok = lab['q'] > 0
            c[f'L_all[{name}]'] = lab['c_all'] if ok else 0.0
            c[f'L_loo[{name}]'] = lab['c_loo'] if ok else 0.0
            c[f'M[{name}]'] = lab['c_metric'] if (ok and np.isfinite(lab['c_metric'])) else 0.0
            sh = v[f'shuf_{name}']
            c[f'X_all[{name}]'] = sh['c_all'] if sh['q'] > 0 else 0.0
            c[f'X_loo[{name}]'] = sh['c_loo'] if sh['q'] > 0 else 0.0
            v[f'labelled_{name}'] = bool(ok)
        c['O_all'] = v['c_O_all']; c['O_loo'] = v['c_O_loo'] if np.isfinite(v['c_O_loo']) else 0.0
        v['absrel'] = {k: absrel(logD, gt, x) for k, x in c.items()}
        v['c'] = c
        # relative-geometry preservation of a per-view global scale: pairwise log-depth differences are unchanged (checked numerically on 2000 random pixel pairs)
        i, j = RNG.integers(0, 2048, 2000), RNG.integers(0, 2048, 2000)
        ok = np.isfinite(logD[i]) & np.isfinite(logD[j])
        v['pair_ratio_max_err'] = float(np.max(np.abs(((logD[i] + c['L_loo[n_all]']) - (logD[j] + c['L_loo[n_all]']))[ok] - (logD[i] - logD[j])[ok]))) if ok.any() else 0.0
    (S.S5 / 'e0' / f'views_scored_{ds}.json').write_text(json.dumps(out_views))
    (S.S5 / 'e0' / f'failure_counts_{ds}.json').write_text(json.dumps({f'{k[0]}|{k[1]}': v for k, v in fail_counts.items()}, indent=1))
    print(len(out_views), 'scored (view, source, regime) rows')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
