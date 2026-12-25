"""Phase 2 of the DIODE photo check (X15 RULES Part A), from the matched inlier points fetched from iLab.
Usage: python fit_local.py  -> writes diode_fit_out.json and diode_pairs_fitted.json"""
import json, glob, os, sys, itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

CX, CY = 512.0, 384.0
MODELS = {'L887': (886.81, 927.06), 'L1321': (1321.38, 1321.74)}
KDEG = 17.067
LEVELS = [0, 10, 20, 30, 40, 50]

def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rel_rot(pr, st, se, lev):
    d = np.deg2rad
    R1 = Ry(d(st * pr['turn1'])) @ Rx(d(se * (pr['tilt1'] - lev)))
    R2 = Ry(d(st * pr['turn2'])) @ Rx(d(se * (pr['tilt2'] - lev)))
    return R2.T @ R1   # maps camera-1 rays to camera-2 rays

def miss_lens(P, R, fx, fy, svec):
    # P: (n,4) x1,y1,x2,y2 ; svec: (m,) -> (m,) median miss
    x = (P[:, 0] - CX)[None, :] / (svec[:, None] * fx)
    y = (P[:, 1] - CY)[None, :] / (svec[:, None] * fy)
    z = np.ones_like(x)
    X2 = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z
    Y2 = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z
    Z2 = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
    with np.errstate(divide='ignore', invalid='ignore'):
        u = CX + svec[:, None] * fx * X2 / Z2
        v = CY + svec[:, None] * fy * Y2 / Z2
    dd = np.hypot(u - P[:, 2][None, :], v - P[:, 3][None, :])
    dd = np.where(Z2 > 0, dd, 1e6)
    return np.median(dd, axis=1)

def miss_even(P, pr, st, se, svec):
    dx = -st * (pr['turn2'] - pr['turn1'] if pr['kind'] == 'side' else 0)
    if pr['kind'] == 'side':
        dx = -st * 20.0; dy = 0.0
    else:
        dx = 0.0; dy = se * 20.0
    u = P[:, 0][None, :] + svec[:, None] * KDEG * dx
    v = P[:, 1][None, :] + svec[:, None] * KDEG * dy
    return np.median(np.hypot(u - P[:, 2][None, :], v - P[:, 3][None, :]), axis=1)

LNS0 = np.arange(np.log(0.4), np.log(2.5) + 1e-9, 0.01)
def best_s(fun):
    m0 = fun(np.exp(LNS0)); i = int(np.argmin(m0))
    lo = LNS0[max(i - 1, 0)]; hi = LNS0[min(i + 1, len(LNS0) - 1)]
    g = np.linspace(lo, hi, 201)
    m1 = fun(np.exp(g)); j = int(np.argmin(m1))
    return float(np.exp(g[j])), float(m1[j])

def miss_fun(model, P, pr, choice):
    st, se, lev = choice
    if model == 'EVEN':
        return lambda sv: miss_even(P, pr, st, se, sv)
    fx, fy = MODELS[model]; R = rel_rot(pr, st, se, lev)
    return lambda sv: miss_lens(P, R, fx, fy, sv)

def free_fit(P, H):
    best = None
    for f0 in (700, 900, 1100, 1300, 1600):
        K = np.array([[f0, 0, CX], [0, f0, CY], [0, 0, 1.0]])
        M = np.linalg.inv(K) @ np.array(H).reshape(3, 3) @ K
        M = M / np.cbrt(np.linalg.det(M))
        U, S, Vt = np.linalg.svd(M); R0 = U @ Vt
        if np.linalg.det(R0) < 0: R0 = U @ np.diag([1, 1, -1]) @ Vt
        w0 = Rot.from_matrix(R0).as_rotvec()
        def res(p):
            f = p[0]; R = Rot.from_rotvec(p[1:]).as_matrix()
            x = (P[:, 0] - CX) / f; y = (P[:, 1] - CY) / f
            X2 = R[0, 0] * x + R[0, 1] * y + R[0, 2]; Y2 = R[1, 0] * x + R[1, 1] * y + R[1, 2]; Z2 = R[2, 0] * x + R[2, 1] * y + R[2, 2]
            return np.concatenate([CX + f * X2 / Z2 - P[:, 2], CY + f * Y2 / Z2 - P[:, 3]])
        try:
            r = least_squares(res, np.r_[f0, w0], loss='soft_l1', f_scale=1.0, method='trf', max_nfev=2000)
        except Exception as e:
            continue
        if best is None or r.cost < best[0]:
            best = (r.cost, float(r.x[0]), float(np.rad2deg(np.linalg.norm(r.x[1:]))), f0)
    return best

def main(argc, *argv):
    recs = []; pts = {}
    for fj in sorted(glob.glob('match/*.json')):
        scan = os.path.basename(fj)[:-5]
        rr = json.load(open(fj)); z = np.load(fj[:-5] + '.npz')
        # rebuild index used remotely: i over the scan's pair list
        for i, r in enumerate(rr):
            r['_key'] = '%s_%d' % (scan, i)
            if 'p%d' % i in z.files: pts[r['_key']] = z['p%d' % i].astype(np.float64)
            recs.append(r)
    for r in recs:
        ni = r.get('inliers', 0); nm = r.get('matches', 0); c = r.get('cells', 0)
        share = ni / nm if nm else 0.0
        r['share'] = share
        r['usable'] = (ni >= 50) and (share >= 0.4) and (c >= 6)
        reasons = []
        if ni < 50: reasons.append('under 50 points')
        if share < 0.4: reasons.append('under 40% of matches')
        if c < 6: reasons.append('under 6 cells')
        r['reasons'] = reasons
        # alternative matching reading: ratio test both ways
        ib = r.get('inliers_b', 0); mb = r.get('matches_ratio_both', 0); cb = r.get('cells_b', 0)
        r['usable_alt_ratio_both'] = (ib >= 50) and (mb > 0 and ib / mb >= 0.4) and (cb >= 6)
    U = [r for r in recs if r['usable']]
    # sign/level choice per model (RULES A4)
    choices = list(itertools.product([1, -1], [1, -1], LEVELS))
    chosen = {}
    for model in ['L887', 'L1321', 'EVEN']:
        tot = {}
        cache_tilt = {}
        for ch in choices:
            ms = []; mt = []
            for r in U:
                P = pts[r['_key']]
                if r['kind'] == 'tilt':
                    key = (ch[1],)
                    if (r['_key'], key) not in cache_tilt:
                        cache_tilt[(r['_key'], key)] = best_s(miss_fun(model, P, r, (1, ch[1], 0)))[1]
                    mt.append(cache_tilt[(r['_key'], key)])
                else:
                    if model == 'EVEN' and ch[2] != 0:
                        continue
                    ms.append(best_s(miss_fun(model, P, r, ch))[1])
            if model == 'EVEN' and ch[2] != 0:
                continue
            tot[ch] = float(np.median(ms) + np.median(mt))
        ch = min(tot, key=tot.get)
        chosen[model] = dict(choice=list(ch), score=tot[ch])
        print(model, 'chosen', ch, tot[ch], file=sys.stderr)
    for r in U:
        P = pts[r['_key']]
        r['cand'] = {}
        for model in ['L887', 'L1321', 'EVEN']:
            fun = miss_fun(model, P, r, tuple(chosen[model]['choice']))
            s, mb = best_s(fun)
            r['cand'][model] = dict(s=s, miss_best=mb, miss_stated=float(fun(np.array([1.0]))[0]))
        ff = free_fit(P, r['H'])
        r['free_f'], r['free_turn'], r['free_start'] = (ff[1], ff[2], ff[3]) if ff else (None, None, None)
    out = dict(chosen=chosen)
    json.dump([{k: v for k, v in r.items() if k != 'H'} for r in recs], open('diode_pairs_fitted.json', 'w'))
    json.dump(out, open('diode_choice.json', 'w'), indent=1)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
