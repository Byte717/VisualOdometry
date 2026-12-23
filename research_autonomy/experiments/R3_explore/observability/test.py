"""camera-2 (focal observability weighting) and driver-11 (offline proxy only). usage: test.py dev|judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

HERE = Path(__file__).resolve().parent
MODELS = lib.ENS+['moge2']
SOLVER = ['metricanything_pointmap', 'foundationgeo']
MA = 'metricanything_pointmap'
GROUP = {'eth3d': 'ETH3D', 'arkv': 'ARKit', 'av2': 'AV2'}
GRID_R = np.r_[0, np.logspace(-4, 3, 57)]
GRID_C = np.logspace(-2, 2, 33)
FIELDS = ['O', 'fovx']


def lnf(deg):
    return -np.log(np.tan(np.radians(deg)/2))


def obs(depth):
    """O = 1 - (sum w/z)^2 / (sum w * sum w/z^2), w = |u|^2 from the image centre."""
    z = depth.astype(np.float64); h, w = z.shape
    v, u = np.mgrid[0:h, 0:w]; u = u+.5-w/2; v = v+.5-h/2
    ok = np.isfinite(z) & (z > 0); r = (u*u+v*v)[ok]; q = 1/z[ok]
    return float(max(1-(r*q).sum()**2/(r.sum()*(r*q*q).sum()), 1e-8))


def build(half):
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for row in lib.pack(d, half):
            z = row.load(); t = z['truth_uvz']; x = dict(key=(row['family'], row['scene'], row['id']), g=GROUP[d])
            with np.errstate(divide='ignore', invalid='ignore'):
                x['ens'] = lib.err(lib.ensemble(z), t)
                x['eU'] = lib.err(np.log(z[f'{MA}_U'].astype(np.float32)), t)
                x['eK'] = lib.err(np.log(z[f'{MA}_K'].astype(np.float32)), t)
                dK = np.log(z[f'{MA}_K'].astype(np.float32))-np.log(z[f'{MA}_U'].astype(np.float32))
            x['dK'] = float(np.median(dK[np.isfinite(dK)]))
            for m in MODELS:
                r = rec[m].get((row['id'], 'U')); ok = r is not None and r.get('fov') and 0 < r['fov'] < 179
                x['lnf', m] = lnf(r['fov']) if ok else np.nan
                x['lnfgt', m] = lnf(r['fov_gt']) if ok else np.nan
                x['O', m] = obs(z[f'{m}_U'])
                x['fovx', m] = float(np.tan(np.radians(r['fov'])/2)**2) if ok else np.nan
            out.append(x)
    return out


def delta(X, field, r, s):
    """Change in ensemble ln depth: weighted-mean ln f minus equal-mean ln f. 0 where a member focal is missing."""
    L = np.array([[x['lnf', m] for m in lib.ENS] for x in X])
    W = np.array([[1/(1+r/x[field, m]) if m in SOLVER else 1/s for m in lib.ENS] for x in X])
    d = (W*L).sum(1)/W.sum(1)-L.mean(1)
    return np.where(np.isfinite(d), d, 0)


def loss(X, e):
    """mean |e| per scene, then per dataset, then over datasets."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for x, v in zip(X, e):
        by[x['g']][x['key'][:2]].append(abs(v))
    return float(np.mean([np.mean([np.mean(v) for v in S.values()]) for S in by.values()]))


def fit_cam(X, field):
    e = np.array([x['ens'] for x in X])
    return min(((loss(X, e+delta(X, field, r, s)), float(r), float(s)) for r in GRID_R for s in GRID_C))[1:]


def beta_of(X):
    a = np.array([x['lnfgt', MA]-x['lnf', MA] for x in X]); b = np.array([x['dK'] for x in X]); ok = np.isfinite(a)
    return float((a[ok]*b[ok]).sum()/(a[ok]**2).sum())


def solve(X, beta, r, field='O'):
    cons = np.array([(x['lnf', 'unidepth_v2']+x['lnf', 'unik3d'])/2-x['lnf', MA] for x in X])
    lam = np.array([r/(r+x[field, MA]) if field else r/(1+r) for x in X])
    d = beta*lam*cons
    return np.array([x['eU'] for x in X])+np.where(np.isfinite(d), d, 0)


def fit_solve(X, field='O'):
    b = beta_of(X); return b, min((loss(X, solve(X, b, r, field)), float(r)) for r in GRID_R)[1]


def lofo(train, test, fit, apply):
    """For each dataset: fit on `train` scenes of the other two, apply to `test` scenes of this one."""
    new = np.full(len(test), np.nan); par = {}
    for g in GROUP.values():
        p = fit([x for x in train if x['g'] != g]); i = [j for j, x in enumerate(test) if x['g'] == g]
        new[i] = apply([test[j] for j in i], p); par[g] = p
    return new, par


def camera(train, test, field):
    return lofo(train, test, lambda X: fit_cam(X, field), lambda X, p: np.array([x['ens'] for x in X])+delta(X, field, *p))


def proxy(train, test, field='O'):
    return lofo(train, test, lambda X: fit_solve(X, field), lambda X, p: solve(X, p[0], p[1], field))


def dic(X, v):
    return {x['key']: float(a) for x, a in zip(X, v)}


def correlations(X):
    """Spearman of |ln(f_hat/f)| with 1/O (and with 1/tan^2(fov_hat/2)), per dataset and per lib family."""
    out = {}
    fams = {**{g: (lambda x, g=g: x['g'] == g) for g in GROUP.values()}, **{f: (lambda x, f=f: x['key'][0] == f) for f in ('ETH3D-indoor', 'ETH3D-outdoor')}}
    for m in MODELS:
        for f, sel in fams.items():
            S = [x for x in X if sel(x) and np.isfinite(x['lnf', m])]
            err = [abs(x['lnf', m]-x['lnfgt', m]) for x in S]
            O = [x['O', m] for x in S]
            out[f'{m}|{f}'] = dict(n=len(S), rho_invO=float(spearmanr(err, [1/o for o in O]).statistic), rho_invfov=float(spearmanr(err, [1/x['fovx', m] for x in S]).statistic),
                                   median_abs_lnf_err=float(np.median(err)), O_quartiles=[float(q) for q in np.percentile(O, [25, 50, 75])])
    return out


def show(name, r):
    m = r['macro']; print(f"{name}: macro {m['base']:.4f}->{m['new']:.4f} gain {m['gain_pct']:+.2f}% [{m['ci'][0]:+.2f},{m['ci'][1]:+.2f}] n={m['scenes']}; " +
          '; '.join(f"{f} {v['base']:.4f}->{v['new']:.4f} {v['gain_pct']:+.2f}% [{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] ({v['scenes']})" for f, v in r['families'].items()))


def main(argc, *argv):
    half = argv[1]; dev = build('dev'); test = dev if half == 'dev' else build('judge'); res = {}
    res['missing_fov'] = {m: int(sum(not np.isfinite(x['lnf', m]) for x in test)) for m in MODELS}
    res['images'] = len(test); res['correlations'] = correlations(test)
    base = dic(test, [x['ens'] for x in test]); bma = dic(test, [x['eU'] for x in test])
    runs = {}
    for name, field in zip(['camera2', 'camera2_fovcontrol'], FIELDS):
        new, par = camera(dev, test, field); runs[name] = (base, dic(test, new)); res[name+'_params_r_s'] = par
    new, par = proxy(dev, test); runs['driver11_proxy'] = (bma, dic(test, new)); res['driver11_params_beta_r'] = par
    if half == 'dev':
        # diagnostics, dev only
        runs['diag_driver11_constant_weight'] = (bma, dic(test, proxy(dev, test, None)[0]))
        runs['diag_ma_trueK_ceiling'] = (bma, dic(test, [x['eK'] for x in test]))
        true = np.array([x['ens']+(x['lnfgt', MA]-np.mean([x['lnf', m] for m in lib.ENS])) for x in test])
        runs['diag_ensemble_truef_ceiling'] = (base, dic(test, np.where(np.isfinite(true), true, [x['ens'] for x in test])))
    for name, (b, n) in runs.items():
        if half == 'dev':
            res[name] = lib.compare(b, n)
        else:
            idea = {'camera2': 'camera-2', 'camera2_fovcontrol': 'camera-2', 'driver11_proxy': 'driver-11'}[name]
            res[name] = lib.judge(idea, b, n, {'camera2': 'frozen O weighting, leave-one-dataset-out', 'camera2_fovcontrol': 'control: fov alone instead of O',
                                               'driver11_proxy': 'offline proxy, MetricAnything only'}[name])
        show(name, res[name])
    for k, v in res['correlations'].items():
        print(f"{k:45s} n={v['n']:4d} rho_O={v['rho_invO']:+.3f} rho_fov={v['rho_invfov']:+.3f} med|lnf err|={v['median_abs_lnf_err']:.4f} O={np.round(v['O_quartiles'], 4)}")
    print(res['missing_fov'], {k: res[k] for k in res if 'params' in k})
    json.dump(res, open(HERE/f'result_{half}.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
