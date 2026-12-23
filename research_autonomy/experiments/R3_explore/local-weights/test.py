"""error-model-4, step 0: hindsight set-level convex-weight ceiling on published results. usage: test.py dev|judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib


def fit(E, a):
    """Exact convex weights minimising sum_n a_n |E_n w| (linear program)."""
    n, m = E.shape; I = np.eye(n)
    r = linprog(np.r_[np.zeros(m), a], A_ub=np.block([[E, -I], [-E, -I]]), b_ub=np.zeros(2*n),
                A_eq=np.r_[np.ones(m), np.zeros(n)][None], b_eq=[1], bounds=[(0, None)]*(m+n), method='highs')
    assert r.status == 0, r.message
    return r.x[:m]


def main(argc: int, *argv: str) -> int:
    half = argv[1]; H = lib.half_map()
    U = {m: lib.published(m) for m in lib.ENS}
    union = set().union(*U.values()); keys = sorted(set.intersection(*map(set, U.values())))
    keys = [k for k in keys if H[k[:2]] == half]
    E = np.array([[U[m][k] for m in lib.ENS] for k in keys])
    base = dict(zip(keys, E.mean(1))); new = {}; single = {}; W = {}
    for f in sorted({k[0] for k in keys}):
        i = [j for j, k in enumerate(keys) if k[0] == f]
        cnt = collections.Counter(keys[j][1] for j in i)
        a = np.array([1/(len(cnt)*cnt[keys[j][1]]) for j in i])
        w = fit(E[i], a); W[f] = dict(zip(lib.ENS, w.round(3).tolist()))
        b = int(np.argmin(a@np.abs(E[i])))
        new.update({keys[j]: float(E[j]@w) for j in i})
        single.update({keys[j]: float(E[j, b]) for j in i})
    if half == 'judge':
        res = lib.judge('error-model-4', base, new, 'hindsight set-level convex-weight ceiling (fitted with truth on judge half; upper bound, not a method)')
    else:
        res = lib.compare(base, new)
    out = dict(half=half, ceiling=res, weights=W, images_missing_a_member=sum(H[k[:2]] == half for k in union)-len(keys))
    if half == 'dev':
        out['best_single_per_set_hindsight'] = lib.compare(base, single)
    json.dump(out, open(HERE/f'ceiling_{half}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
