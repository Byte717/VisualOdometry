"""test-time-1, step 0 (oracle shape): the truth depth samples stand in for the second model B. Dev half only.

A + c = s * truth, fitted on patch medians; c -> focal by the closed-form pinhole fit to A's own lateral coordinates.
"""
import sys, json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import lib, numpy as np

A_MODELS = ['moge2', 'metricanything_pointmap']
NOISE = 0.05                       # per-patch relative depth noise per map, used only for the simulated (truth-free) gate
T = np.concatenate([np.linspace(-.7, .6, 521), np.linspace(.61, 3, 120)])     # c as a fraction of median A depth


def grid_of(hw):
    return (8, 6) if hw[0] > hw[1] else (6, 8)          # rows, cols: 48 patches


def patches(uvz, a, hw):
    """Patch medians of (A depth, truth depth) at the truth samples."""
    h, w = a.shape; x = a[np.clip((uvz[:, 1]*h).astype(int), 0, h-1), np.clip((uvz[:, 0]*w).astype(int), 0, w-1)]
    z = uvz[:, 2]; ok = np.isfinite(x) & (x > 0) & np.isfinite(z) & (z > 0); R, C = grid_of(hw)
    pid = np.clip((uvz[:, 1]*R).astype(int), 0, R-1)*C + np.clip((uvz[:, 0]*C).astype(int), 0, C-1)
    P = [(np.median(x[ok & (pid == p)]), np.median(z[ok & (pid == p)])) for p in range(R*C) if (ok & (pid == p)).sum() >= 10]
    return np.array(P).T


def solve(x, y, kind, huber):
    """Return t = c/median(x) minimising the fit of x + c = s*y over the grid T, or nan if it ends on the boundary."""
    m = np.median(x); c = T[:, None]*m; X = x[None]+c; valid = (X > 0).all(1); X = np.where(X > 0, X, 1e-9)
    rob = np.ones_like(X)
    for _ in range(8):
        if kind == 'log':                                   # spread of ln((x+c)/y)
            r = np.log(X)-np.log(y); r = r-(rob*r).sum(1, keepdims=True)/rob.sum(1, keepdims=True); std = r/NOISE
        else:                                               # York: noise sigma*x on A, lam*sigma*y on B
            lam = dict(york1=1.0, york0=0.0)[kind]
            if _ == 0: s = np.median(X/y, 1)[:, None]
            w = rob/(x**2+(lam*s*y)**2); s = (w*X*y).sum(1, keepdims=True)/(w*y*y).sum(1, keepdims=True)
            std = (X-s*y)/(NOISE*np.sqrt(x**2+(lam*s*y)**2))
        if huber: rob = np.minimum(1.0, 1.345/np.maximum(np.abs(std), 1e-9))
    a = np.abs(std); loss = np.where(a <= 1.345, .5*a*a, 1.345*(a-.5*1.345)) if huber else .5*a*a
    L = np.where(valid, loss.sum(1), np.inf); i = int(np.argmin(L))
    if i == 0 or i == len(T)-1 or not np.isfinite(L[i-1]): return np.nan
    return float(T[i])


def lnratio(dmap, hw, c):
    """ln f(c)/f_A."""
    h, w = dmap.shape; u = (np.arange(w)+.5)/w-.5; v = ((np.arange(h)+.5)/h-.5)*hw[0]/hw[1]
    r2 = u[None]**2+v[:, None]**2; k = np.isfinite(dmap) & (dmap > 0) & (dmap+c > 0); r = dmap[k]/(dmap[k]+c); q = r2[k]
    return float(np.log((q*r).sum()/(q*r*r).sum()))


def predicted_sd(dmap, hw):
    """Truth-free gate statistic: sd of ln f that 48 patches of A's own shape support when both maps carry NOISE (linearised)."""
    R, C = grid_of(hw); h, w = dmap.shape
    x = []
    for i in range(R):
        for j in range(C):
            p = dmap[i*h//R:(i+1)*h//R, j*w//C:(j+1)*w//C]; p = p[np.isfinite(p) & (p > 0)]
            if p.size >= 10: x.append(np.median(p))
    if len(x) < 8: return np.inf, 0.0
    x = np.array(x); sig = math.sqrt(2)*NOISE
    J = np.stack([1/x, -np.ones_like(x)], 1)/sig          # d ln-residual / d(c, ln s)
    cov = np.linalg.pinv(J.T@J); m = np.median(x); d = 1e-3*m
    dl = (lnratio(dmap, hw, d)-lnratio(dmap, hw, -d))/(2*d)
    return abs(dl)*math.sqrt(cov[0, 0]), float(np.std(1/x)*m)


def rows_for(half):
    out = []
    for d in lib.VIDEO:
        rec = lib.records(d)
        for r in lib.pack(d, half):
            z = r.load(); hw = z['hw']
            for m in A_MODELS:
                a = z[f'{m}_U'].astype(np.float64); ru = rec[m][r['id'], 'U']
                lf = lambda deg: math.log(.5/math.tan(math.radians(deg)/2))
                e_dir = lf(ru['fov'])-lf(ru['fov_gt'])
                x, y = patches(z['truth_uvz'].astype(np.float64), a, hw)
                k = np.isfinite(a) & (a > 0); med = np.median(a[k])
                psd, spread = predicted_sd(a, hw)
                aK = z[f'{m}_K'].astype(np.float64); kk = k & np.isfinite(aK) & (aK > 0)
                cK = float(np.median(aK[kk]-a[kk]))
                o = dict(d=d, family=r['family'], scene=r['scene'], id=r['id'], A=m, e_direct=e_dir, psd=psd, spread=spread,
                         n_patch=len(x), t_trueK=cK/med, e_trueK_c=e_dir+lnratio(a, hw, cK))
                for kind in ['york0', 'york1', 'log']:
                    for hub in [0, 1]:
                        t = solve(x, y, kind, hub) if len(x) >= 8 else np.nan
                        o[f't_{kind}_{hub}'] = t
                        o[f'e_{kind}_{hub}'] = e_dir+lnratio(a, hw, t*med) if np.isfinite(t) else np.nan
                out.append(o)
    return out


def rms(v): return float(np.sqrt(np.mean(np.square(v)))) if len(v) else float('nan')


def main(argc, *argv):
    R = rows_for('dev'); res = {}
    scenes = {(r['family'], r['scene']) for r in R}
    res['dev_scenes'] = len(scenes); res['dev_images'] = len(R)//2
    res['dev_scenes_by_family'] = {f: sum(s[0] == f for s in scenes) for f in sorted({s[0] for s in scenes})}
    for m in A_MODELS:
        S = [r for r in R if r['A'] == m]; n = len(S)
        out = res[m] = dict(rms_direct_all=rms([r['e_direct'] for r in S]), rms_formula_with_trueK_shift=rms([r['e_trueK_c'] for r in S]), variants={})
        for v in ['york0_0', 'york0_1', 'york1_0', 'york1_1', 'log_0', 'log_1']:
            e = np.array([r[f'e_{v}'] for r in S]); fin = np.isfinite(e)
            o = out['variants'][v] = dict(boundary_failures=int((~fin).sum()), rms_all_finite=rms(e[fin]), median_abs=float(np.median(np.abs(e[fin]))), gates={})
            # every gate threshold, so that the verdict cannot hinge on the threshold chosen
            for name, key, sign in [('predicted_sd', 'psd', 1), ('inv_depth_spread', 'spread', -1)]:
                order = [i for i in np.argsort([sign*r[key] for r in S]) if fin[i]]
                cum = np.sqrt(np.cumsum(e[order]**2)/np.arange(1, len(order)+1))
                at = {f'{int(100*q)}%': float(cum[math.ceil(q*n)-1]) for q in [.1, .2, .4, .6, .8] if math.ceil(q*n) <= len(order)}
                best = float(cum[math.ceil(.4*n)-1:].min()) if math.ceil(.4*n) <= len(order) else float('nan')
                i40 = order[:math.ceil(.4*n)]
                o['gates'][name] = dict(rms_at_share=at, best_rms_with_share_ge_40=best,
                                        direct_rms_same_40=rms([S[i]['e_direct'] for i in i40]),
                                        family_rms_at_40={f: [rms([e[i] for i in i40 if S[i]['family'] == f]), sum(S[i]['family'] == f for i in i40)] for f in sorted({r['family'] for r in S})})
    json.dump(res, open(HERE+'/step0_dev.json', 'w'), indent=1)
    json.dump(R, open(HERE+'/step0_dev_rows.json', 'w'))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
