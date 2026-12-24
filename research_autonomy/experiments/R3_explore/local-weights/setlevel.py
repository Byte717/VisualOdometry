"""error-model-4, step 1: truth-free set-level weights. v_i from pairwise differences on dev-half scenes; no truth enters the weights.
usage: setlevel.py dev|judge"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib


def variances(D, a):
    """D: images x members log depth (or e; truth cancels). a: image weights. Solve v_i+v_j = Var(z_i-z_j), v >= 0."""
    a = a/a.sum(); A = []; b = []
    for i, j in itertools.combinations(range(D.shape[1]), 2):
        d = D[:, i]-D[:, j]; A.append(np.eye(D.shape[1])[i]+np.eye(D.shape[1])[j]); b.append(a@(d-a@d)**2)
    return nnls(np.array(A), np.array(b))[0]


def scene_weights(keys):
    cnt = collections.Counter(k[1] for k in keys)
    return np.array([1/cnt[k[1]] for k in keys])


def main(argc: int, *argv: str) -> int:
    half = argv[1]; H = lib.half_map()
    U = {m: lib.published(m) for m in lib.ENS}
    keys = sorted(set.intersection(*map(set, U.values())))
    E = {k: np.array([U[m][k] for m in lib.ENS]) for k in keys}
    fams = sorted({k[0] for k in keys})
    V = {}
    for f in fams:  # estimated on dev-half scenes only, from member differences
        q = [k for k in keys if k[0] == f and H[k[:2]] == 'dev']
        Z = np.array([E[k]-E[k].mean() for k in q])  # row-centred: only differences are visible
        V[f] = variances(Z, scene_weights(q))
    t = float(np.median(np.concatenate(list(V.values()))))
    W = {f: (1/(v+t))/(1/(v+t)).sum() for f, v in V.items()}
    te = [k for k in keys if H[k[:2]] == half]
    base = {k: float(E[k].mean()) for k in te}
    new = {k: float(E[k]@W[k[0]]) for k in te}
    med = {k: float(np.median(E[k])) for k in te}
    if half == 'judge':
        res = lib.judge('error-model-4', base, new, 'truth-free set-level weights (frozen; v from dev-half differences)')
        mres = lib.judge('error-model-4', base, med, 'control: member median')
    else:
        res, mres = lib.compare(base, new), lib.compare(base, med)
    out = dict(half=half, t=t, v={f: v.round(5).tolist() for f, v in V.items()}, weights={f: dict(zip(lib.ENS, w.round(3).tolist())) for f, w in W.items()}, weighted=res, median=mres,
               sets_worse=[f for f, r in res['families'].items() if r['gain_pct'] < 0])
    json.dump(out, open(HERE/f'setlevel_{half}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
