"""R1.0: cross-model structure of metric-scale error from DIMED's public per-image results (no inference).

usage: python r10_dimed.py <dir containing results/main> <out.json>
"""
import collections
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
GROUPED = ['KITTI', 'ETH3D', 'DIODE', 'HAMMER']
ARCH = ['moge2', 'moge3', 'foundationgeo', 'metricanything_pointmap', 'depth_pro', 'depthpro2', 'unidepth_v2', 'unik3d']
DISTINCT = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']


def locked(scene):
    return int(hashlib.sha256(f'v6split1:eth3d:{scene}'.encode()).hexdigest(), 16) % 100 >= 80


def group(ds, f):
    p = f.split('/')
    if ds in ('KITTI', 'ETH3D'):
        return p[0]
    if ds == 'DIODE':
        return '/'.join(p[1:4])
    if ds == 'HAMMER':
        return re.match(r'scene\d+', p[0]).group(0)
    return f


def load(root, run):
    out = {}
    for ds in SETS:
        for line in open(Path(root)/'results/main'/run/f'{ds}.jsonl'):
            r = json.loads(line)
            if ds == 'ETH3D' and locked(r['filename'].split('/')[0]):
                continue
            s = r['metric_scale']
            if s and s > 0 and np.isfinite(s):
                out[(ds, r['filename'])] = (-np.log(s), r['depth_metric']['rel'], r['depth_scale_invariant']['rel'])
    return out


def split(e, g):
    """One-way random effects: (scene variance, view variance)."""
    d = collections.defaultdict(list)
    for x, k in zip(e, g):
        d[k].append(x)
    v = [np.array(x) for x in d.values() if len(x) > 1]
    n, k = sum(map(len, v)), len(v)
    msw = sum(((x-x.mean())**2).sum() for x in v)/(n-k)
    m = np.concatenate(v).mean()
    msb = sum(len(x)*(x.mean()-m)**2 for x in v)/(k-1)
    n0 = (n-sum(len(x)**2 for x in v)/n)/(k-1)
    return max(0., (msb-msw)/n0), msw, k, n


def center(E, keys):
    out = E.copy()
    for k in set(keys):
        i = np.array([q == k for q in keys])
        out[i] -= out[i].mean(0)
    return out


def shared(E):
    """mean pairwise correlation, mean pairwise covariance / mean variance."""
    C = np.cov(E.T)
    o = ~np.eye(len(C), dtype=bool)
    return float(np.corrcoef(E.T)[o].mean()), float(C[o].mean()/np.diag(C).mean())


def main(argc, *argv):
    root, out = argv[1], argv[2]
    U = {a: load(root, a) for a in ARCH}
    K = {a: load(root, a+'_withK') for a in ARCH}
    keys = sorted(set.intersection(*[set(U[a]) for a in ARCH]))
    ds = np.array([k[0] for k in keys]); gr = [f'{k[0]}|{group(*k)}' for k in keys]
    E = np.array([[U[a][k][0] for a in ARCH] for k in keys])
    R = np.array([[U[a][k][1] for a in ARCH] for k in keys])
    S = np.array([[U[a][k][2] for a in ARCH] for k in keys])
    res = {'n': len(keys), 'n_per_set': dict(collections.Counter(ds.tolist())), 'arch': ARCH}
    res['mean_abs_e'] = {a: {s: float(np.abs(E[ds == s, i]).mean()) for s in SETS} for i, a in enumerate(ARCH)}
    res['bias'] = {a: {s: float(E[ds == s, i].mean()) for s in SETS} for i, a in enumerate(ARCH)}
    res['raw_rel'] = {a: float(np.mean([R[ds == s, i].mean() for s in SETS])) for i, a in enumerate(ARCH)}
    res['aligned_rel'] = {a: float(np.mean([S[ds == s, i].mean() for s in SETS])) for i, a in enumerate(ARCH)}
    res['variance_split'] = {}
    for s in GROUPED:
        m = ds == s
        for i, a in enumerate(ARCH):
            b, w, k, n = split(E[m, i], [g for g, q in zip(gr, m) if q])
            res['variance_split'][f'{s}/{a}'] = dict(scene=b, view=w, view_share=w/(b+w), scenes=k, n=n)
    res['shared'] = {}
    for name, sub in (('all8', ARCH), ('distinct5', DISTINCT)):
        idx = [ARCH.index(a) for a in sub]
        res['shared'][name] = {'total': shared(E[:, idx]), 'within_set': shared(center(E[:, idx], ds.tolist()))}
        for s in SETS:
            res['shared'][name]['within_'+s] = shared(E[ds == s][:, idx])
        for s in GROUPED:
            m = ds == s
            res['shared'][name]['within_scene_'+s] = shared(center(E[m][:, idx], [g for g, q in zip(gr, m) if q]))
    # leave-one-dataset-out combination
    def fit(tr, idx):
        w = np.concatenate([np.full((ds[tr] == s).sum(), 1/np.sqrt((ds[tr] == s).sum())) for s in SETS if (ds[tr] == s).any()])
        order = np.concatenate([np.where(tr & (ds == s))[0] for s in SETS if (ds[tr] == s).any()])
        X = E[order][:, idx]; off = np.average(X, axis=0, weights=w**2)
        # convex weights on centred errors (log truth cancels because weights sum to one), penalised sum constraint
        A = np.vstack([(X-off)*w[:, None], 1e3*np.ones(len(idx))]); b = np.zeros(len(A)); b[-1] = 1e3
        c = nnls(A, b)[0]; c /= c.sum()
        return c, off
    P = {n: np.zeros(len(keys)) for n in ('best_single', 'equal8', 'equal5', 'lodo8', 'lodo8_nooffset', 'moge2')}
    P['equal8'] = E.mean(1); P['equal5'] = E[:, [ARCH.index(a) for a in DISTINCT]].mean(1); P['moge2'] = E[:, 0]
    res['lodo'] = {}
    for s in SETS:
        tr, te = ds != s, ds == s
        sc = [np.mean([np.abs(E[tr & (ds == q), i]).mean() for q in SETS if q != s]) for i in range(len(ARCH))]
        b = int(np.argmin(sc)); c, off = fit(tr, list(range(len(ARCH))))
        P['best_single'][te] = E[te, b]; P['lodo8'][te] = (E[te]-off)@c; P['lodo8_nooffset'][te] = E[te]@c
        res['lodo'][s] = dict(best=ARCH[b], weights=dict(zip(ARCH, c.round(3).tolist())), offset=float(off@c))
    macro = lambda x: float(np.mean([np.abs(x[ds == s]).mean() for s in SETS]))
    res['combine'] = {n: dict(macro=macro(x), **{s: float(np.abs(x[ds == s]).mean()) for s in SETS}) for n, x in P.items()}
    rng = np.random.default_rng(0); gi = collections.defaultdict(list)
    for i, g in enumerate(gr):
        gi[g].append(i)
    by = {s: [np.array(v) for g, v in gi.items() if g.startswith(s+'|')] for s in SETS}
    boot = collections.defaultdict(list)
    for _ in range(1000):
        pick = {s: np.concatenate([by[s][j] for j in rng.integers(0, len(by[s]), len(by[s]))]) for s in SETS}
        m = {n: np.mean([np.abs(x[pick[s]]).mean() for s in SETS]) for n, x in P.items()}
        for n in m:
            boot[n].append(100*(1-m[n]/m['best_single']))
    res['gain_vs_best_single_pct'] = {n: dict(point=100*(1-macro(P[n])/macro(P['best_single'])), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for n, v in boot.items()}
    # consensus over views
    res['consensus'] = {}
    for s in GROUPED:
        v = [E[i, 0] for i in by[s] if len(i) >= 8]
        res['consensus'][s] = dict(scenes=len(v), **{str(n): float(np.mean([np.mean([abs(np.median(rng.choice(x, n, replace=False))) for _ in range(200)]) for x in v])) for n in (1, 2, 4, 8)})
    # K effect
    res['k_effect'] = {}
    for a in ARCH:
        for s in SETS:
            q = [k for k in keys if k[0] == s and k in K[a]]
            u = np.array([U[a][k][0] for k in q]); kk = np.array([K[a][k][0] for k in q]); d = kk-u
            res['k_effect'][f'{a}/{s}'] = dict(abs_u=float(np.abs(u).mean()), abs_k=float(np.abs(kk).mean()), sd_u=float(u.std()), sd_k=float(kk.std()), bias_u=float(u.mean()), bias_k=float(kk.mean()), corr_delta_u=float(np.corrcoef(d, u)[0, 1]) if d.std() > 1e-9 else None)
    json.dump(res, open(out, 'w'), indent=1)
    print('images', res['n'], res['n_per_set'])
    print('raw rel', {k: round(v, 3) for k, v in res['raw_rel'].items()}); print('aligned', {k: round(v, 3) for k, v in res['aligned_rel'].items()})
    print('view share moge2', {s: round(res['variance_split'][s+'/moge2']['view_share'], 2) for s in GROUPED})
    for n, v in res['shared'].items():
        print(n, {k: tuple(round(x, 2) for x in t) for k, t in v.items()})
    for n, v in res['combine'].items():
        g = res['gain_vs_best_single_pct'][n]
        print(f'{n:15s}', {k: round(x, 3) for k, x in v.items()}, 'gain %.1f [%.1f, %.1f]' % (g['point'], g['lo'], g['hi']))
    print('lodo', res['lodo']); print('consensus', res['consensus'])
    for s in SETS:
        print('K moge2', s, {k: (None if v is None else round(v, 3)) for k, v in res['k_effect']['moge2/'+s].items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
