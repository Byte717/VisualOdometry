"""Independent check of camera-2 and driver-11. usage: check.py dev | judge | intervals
dev        own code for O, the ensemble weighting (held-out and in-sample best fit), and the regularised solve that the test called blocked
judge      the same with parameters frozen on dev; two logged looks, note "check"
intervals  the tester's original check.py, kept unchanged in function tester_intervals (it wrote spearman_ci_dev.json)
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

MA, SOLVER = 'metricanything_pointmap', ['metricanything_pointmap', 'foundationgeo']
LAM = np.r_[0, np.logspace(-4, 1, 16), np.inf]
RS = [(r, s) for r in np.r_[0, np.logspace(-4, 3, 57)] for s in np.logspace(-2, 2, 33)]
lnf = lambda deg: -np.log(np.tan(np.radians(deg)/2))


def resolve(z, w, d0, lam, it=8):
    """Shift s (metres) minimising sum w (e^t z/(z+s)-1)^2 + lam (t-d0)^2 over t = ln(f/f_hat) and s, by Gauss-Newton.
    z = depth from the free solve, so the data term is 0 at t = s = 0 (the solver's own residual is ignored). lam = inf fixes f."""
    if lam == 0:
        return 0.
    t, s, low = d0 if np.isinf(lam) else 0., 0., -.9*z.min()
    for _ in range(it):
        a = np.exp(t)*z/(z+s); r, j = a-1, -a/(z+s)
        if np.isinf(lam):
            ds = -(w*r*j).sum()/(w*j*j).sum()
        else:
            H = np.array([[(w*a*a).sum()+lam, (w*a*j).sum()], [(w*a*j).sum(), (w*j*j).sum()]])
            dt, ds = -np.linalg.solve(H, [(w*r*a).sum()+lam*(t-d0), (w*r*j).sum()]); t += dt
        s = max(s+ds, low)
    return s


def build(half):
    X = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for row in lib.pack(d, half):
            z, i = row.load(), (row['id'], 'U'); uvz = z['truth_uvz']; K, hw = z['K'], z['hw']; ft = np.log(2*K[0, 0]/hw[1])
            x = dict(key=(row['family'], row['scene'], row['id']), g=d, ft=ft, ens=lib.err(lib.ensemble(z), uvz), f={m: lnf(rec[m][i]['fov']) for m in lib.ENS}, O={})
            for m in SOLVER:
                U = z[m+'_U'].astype(float); assert np.isfinite(U).all() and (U > 0).all(); h, w = U.shape
                v, u = np.mgrid[0:h, 0:w]; W = (u-(w-1)/2)**2+(v-(h-1)/2)**2; W = W/W.sum(); x['O'][m] = 1-(W/U).sum()**2/(W/U**2).sum()
                if m == MA:
                    D, q, p = np.log(U), U[::2, ::2].ravel(), W[::2, ::2].ravel(); p = p/p.sum(); cons = np.mean(list(x['f'].values()))
                    e = lambda s: lib.err(np.log(np.maximum(U+s, 1e-3)), uvz)
                    x['eU'], x['eK'] = lib.err(D, uvz), lib.err(np.log(z[m+'_K'].astype(float)), uvz)
                    x['eKsolve'] = e(resolve(q, p, ft-x['f'][m], np.inf)); x['reg'] = [e(resolve(q, p, cons-x['f'][m], l)) for l in LAM]
            X.append(x)
    return X


def weighted(X, r, s):
    """New ensemble error: e + (weighted mean ln f_hat - equal mean ln f_hat)."""
    F = np.array([[x['f'][m] for m in lib.ENS] for x in X]); W = np.array([[1/(1+r/x['O'][m]) if m in SOLVER else 1/s for m in lib.ENS] for x in X])
    return np.array([x['ens'] for x in X])+(W*F).sum(1)/W.sum(1)-F.mean(1)


def macro(X, e):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for x, v in zip(X, e):
        by[x['key'][0]][x['key'][1]].append(abs(v))
    return np.mean([np.mean([np.mean(v) for v in S.values()]) for S in by.values()])


def held_out(X, E):
    """E[k] = errors under setting k. For each dataset pick k on the other two. Returns errors and picks."""
    g = np.array([x['g'] for x in X]); new = np.zeros(len(X)); pick = {}
    for d in lib.VIDEO:
        tr = np.where(g != d)[0]; k = pick[d] = int(np.argmin([macro([X[i] for i in tr], e[tr]) for e in E])); new[g == d] = E[k][g == d]
    return new, pick


def D(X, e):
    return {x['key']: float(v) for x, v in zip(X, e)}


def show(name, r):
    f = lambda v: f"{v['base']:.4f}->{v['new']:.4f} {v['gain_pct']:+.1f}% [{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}]"
    print(name, 'MACRO', f(r['macro']), '|', '; '.join(f'{k} {f(v)}' for k, v in r['families'].items()), flush=True)


def spearman(X):
    for d in lib.VIDEO:
        S = [x for x in X if x['g'] == d]; o = []
        for m in SOLVER:
            b = np.array([x['f'][m]-x['ft'] for x in S]); q = [1/x['O'][m] for x in S]
            o.append(f"{m} |err| {spearmanr(abs(b), q).statistic:+.3f}, |err - median err| {spearmanr(abs(b-np.median(b)), q).statistic:+.3f}")
        print('spearman with 1/O', d, len(S), '; '.join(o))


def run(half):
    X = build(half); print(half, 'images', len(X)); spearman(X); ens, eU = D(X, [x['ens'] for x in X]), D(X, [x['eU'] for x in X]); reg = np.array([x['reg'] for x in X]).T
    a, b = (np.array([x[k]-x['eU'] for x in X]) for k in ('eK', 'eKsolve'))
    print(f'offline solve against the stored true-focal maps: corr of change {np.corrcoef(a, b)[0, 1]:.4f}, median abs gap {np.median(abs(a-b)):.5f}, median abs change {np.median(abs(a)):.4f}')
    frozen = json.load(open(HERE/'result_dev.json'))['camera2_params_r_s']; G = dict(eth3d='ETH3D', arkv='ARKit', av2='AV2')
    cam = np.concatenate([weighted([x for x in X if x['g'] == d], *frozen[G[d]]) for d in lib.VIDEO])
    if half == 'judge':
        pick = json.loads(sys.argv[2])  # driver-11 lambda index per held-out dataset, printed by the dev run
        new = [x['reg'][pick[x['g']]] for x in X]
        show('camera-2 frozen', lib.judge('camera-2', ens, D(X, cam), 'check: O weighting, tester parameters frozen on dev'))
        show('driver-11 frozen', lib.judge('driver-11', eU, D(X, new), 'check: real regularised solve offline, MetricAnything, four-model consensus focal, lambda frozen on dev'))
        return
    show('camera-2, tester parameters', lib.compare(ens, D(X, cam)))
    E = np.array([weighted(X, r, s) for r, s in RS]); new, pick = held_out(X, E); print({d: RS[k] for d, k in pick.items()}); show('camera-2, own held-out fit', lib.compare(ens, D(X, new)))
    L = np.array([macro(X, e) for e in E]); k = int(np.argmin(L)); show(f'camera-2, best in-sample fit r,s={RS[k]}', lib.compare(ens, D(X, E[k])))
    k0 = min((i for i, (r, _) in enumerate(RS) if r == 0), key=lambda i: L[i]); show(f'  same without O, r=0 s={RS[k0][1]:.3g}', lib.compare(ens, D(X, E[k0])))
    new, pick = held_out(X, reg); print('driver-11 lambda index', json.dumps(pick), {d: float(LAM[k]) for d, k in pick.items()}); show('driver-11 real solve, held-out lambda', lib.compare(eU, D(X, new)))
    k = int(np.argmin([macro(X, e) for e in reg])); show(f'driver-11 best in-sample lambda={LAM[k]:.3g}', lib.compare(eU, D(X, reg[k])))
    k = 1+int(np.argmin([macro(X, e) for e in reg[1:]])); show(f'driver-11 best in-sample nonzero lambda={LAM[k]:.3g}', lib.compare(eU, D(X, reg[k])))
    show('driver-11 lambda=inf (consensus focal as given)', lib.compare(eU, D(X, reg[-1])))


def tester_intervals():
    """The tester's original check.py, body unchanged."""
    import test as T
    for d in T.lib.VIDEO:
        rec = T.lib.records(d); gap = []
        for row in T.lib.pack(d, 'dev'):
            z = row.load(); K, hw = z['K'], z['hw']
            gap.append(np.degrees(2*np.arctan(hw[1]/2/K[0, 0]))-rec['moge2'][row['id'], 'U']['fov_gt'])
        print(d, 'fov(K)-fov_gt deg: median', np.median(gap), 'max abs', np.max(np.abs(gap)), 'hw', hw, 'K', K[0, 0], K[0, 2], K[1, 2])

    X = T.build('dev'); out = {}; rng = np.random.default_rng(0)
    for m in T.MODELS:
        for g in T.GROUP.values():
            by = collections.defaultdict(list)
            for x in X:
                if x['g'] == g:
                    by[x['key'][:2]].append((abs(x['lnf', m]-x['lnfgt', m]), 1/x['O', m]))
            S = [np.array(v) for v in by.values()]; rho = lambda a: spearmanr(a[:, 0], a[:, 1]).statistic
            boot = [rho(np.concatenate([S[i] for i in rng.integers(0, len(S), len(S))])) for _ in range(1000)]
            out[f'{m}|{g}'] = dict(rho=float(rho(np.concatenate(S))), ci=[float(c) for c in np.nanpercentile(boot, [2.5, 97.5])], scenes=len(S))
            print(m, g, out[f'{m}|{g}'])
    json.dump(out, open(T.HERE/'spearman_ci_dev.json', 'w'), indent=1)


if __name__ == '__main__':
    tester_intervals() if sys.argv[1] == 'intervals' else run(sys.argv[1])
