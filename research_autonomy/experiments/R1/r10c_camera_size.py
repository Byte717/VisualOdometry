"""R1.0c (post hoc): split no-K scale error into a camera part (e_U - e_K) and a size part (e_K); how shared is each across lineages?
usage: python r10c_camera_size.py <dimed dir> <out.json>"""
import collections
import json
import sys

import numpy as np

import r10_dimed as d


def main(argc, *argv):
    root = argv[1]; A = d.DISTINCT
    U = {a: d.load(root, a) for a in A}; K = {a: d.load(root, a+'_withK') for a in A}
    keys = sorted(set.intersection(*[set(x) for x in list(U.values())+list(K.values())])); ds = np.array([k[0] for k in keys])
    u = np.array([[U[a][k][0] for a in A] for k in keys]); s = np.array([[K[a][k][0] for a in A] for k in keys]); c = u-s
    gr = [f'{k[0]}|{d.group(*k)}' for k in keys]
    mae = lambda x: float(np.mean([np.abs(x[ds == q]).mean() for q in d.SETS]))
    mse = lambda x: float(np.mean([(x[ds == q]**2).mean() for q in d.SETS]))
    r = {'n': len(keys), 'mean_abs': {}, 'corr_covshare': {}}
    for n, X in (('U', u), ('size (K)', s), ('camera (U-K)', c)):
        r['mean_abs'][n] = dict({a: mae(X[:, i]) for i, a in enumerate(A)}, average=mae(X.mean(1)))
        r['corr_covshare'][n] = dict(within_set=d.shared(d.center(X, ds.tolist())), **{q: d.shared(X[ds == q]) for q in d.SETS})
    # mix: which part does averaging fix for MoGe-2?
    r['swap'] = {'moge2 U': mae(u[:, 0]), 'moge2 size + own camera avg5': mae(s[:, 0]+c.mean(1)), 'size avg5 + moge2 camera': mae(s.mean(1)+c[:, 0]), 'both avg5': mae(u.mean(1)), 'moge2 K': mae(s[:, 0]), 'avg5 K': mae(s.mean(1))}
    rng = np.random.default_rng(0); gi = collections.defaultdict(list)
    for i, g in enumerate(gr):
        gi[g].append(i)
    by = {q: [np.array(v) for g, v in gi.items() if g.startswith(q+'|')] for q in d.SETS}; b = []
    for _ in range(1000):
        p = {q: np.concatenate([by[q][j] for j in rng.integers(0, len(by[q]), len(by[q]))]) for q in d.SETS}
        f = lambda x: np.mean([np.abs(x[p[q]]).mean() for q in d.SETS])
        b.append((100*(1-f(u.mean(1))/f(u[:, 0])), 100*(1-f(s.mean(1))/f(s[:, 0])), 100*(1-f(s.mean(1))/min(f(s[:, i]) for i in range(5)))))
    b = np.array(b); r['gain_avg5_pct'] = {n: [float(x) for x in np.percentile(b[:, i], [50, 2.5, 97.5])] for i, n in enumerate(('U vs moge2', 'K vs moge2', 'K vs best of five in hindsight'))}
    json.dump(r, open(argv[2], 'w'), indent=1)
    for k, v in r.items():
        print(k, json.dumps(v, default=float)[:1500])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
