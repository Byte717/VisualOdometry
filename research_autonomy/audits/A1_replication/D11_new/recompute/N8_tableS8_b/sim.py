"""S9 'What this can say' (line 756): coverage of 90% intervals on made-up two-level data, effective places.
Method from the paper (line 756) and PU1's pre-run RULES.md (positive control, effective units)."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import common as C

MOGE = ['moge2', 'metricanything_pointmap']; UNI = ['unidepth_v2', 'unik3d']


def eta2(vals, groups):
    """eta^2 of values (n,) or (n,k) grouped; each value equal weight."""
    g, G = C.dense(groups)
    v = vals if vals.ndim == 2 else vals[:, None]
    gm = C.place_means(v, g, G)
    cnt = np.bincount(g, minlength=G)[:, None]
    grand = v.mean(0)
    ssb = (cnt * (gm - grand) ** 2).sum(0)
    sst = ((v - grand) ** 2).sum(0)
    r = ssb / sst
    return r if vals.ndim == 2 else r[0]


def setup(s):
    f, e = C.npz_set(s, MOGE + UNI)
    la = e[:, :2].mean(1); lb = e[:, 2:].mean(1)
    if s == 'NYUv2':
        idx = np.array([int(x) for x in f])
        blk = idx // 8
        g1 = lambda b: b // 2      # 8-block pairs = index // 16
        g2 = lambda b: b // 8      # index // 64 groups
        coarse = idx // 256
        real = C.unit_labels(s, f, 'rooms')
    else:
        eff = np.array([C.ddad_step(C.DUP[1] if x == C.DUP[0] else x) for x in f])
        blk = np.array([C.ddad_step(x) for x in f]) // 80   # paper blocks keep the stored frame
        g1 = lambda b: b // 2      # 80-block pairs = frame // 160
        g2 = lambda b: b // 5      # frame // 400 groups
        coarse = eff // 800
        real = C.unit_labels(s, f, 'scenes')
    binv, nb = C.dense(blk)
    ub = np.unique(blk)
    gr1 = g1(ub); gr2 = g2(ub)
    bm = C.place_means(np.column_stack([la, lb]), binv, nb)
    meas1 = eta2(bm, gr1).mean(); meas2 = eta2(bm, gr2).mean()
    print(s, "measured eta2 per line", eta2(bm, gr1), eta2(bm, gr2))
    return dict(f=f, binv=binv, nb=nb, gr1=gr1, gr2=gr2, coarse=C.dense(coarse)[0], ncoarse=C.dense(coarse)[1],
                real=C.dense(real)[0], nreal=C.dense(real)[1], meas=(meas1, meas2), n=len(f))


def components(st, rng, P):
    U = rng.standard_normal((P, st['nreal']))[:, st['real']]
    V = rng.standard_normal((P, st['ncoarse']))[:, st['coarse']]
    N = rng.standard_normal((P, st['n']))
    return U, V, N


def gram_eta(st, U, V, N, grp):
    """per plant 3x3 Gram matrices of between-group and total SS for block means of the 3 components."""
    comps = []
    for X in (U, V, N):
        bm = C.place_means(X.T, st['binv'], st['nb'])  # (nb, P)
        comps.append(bm)
    g, G = C.dense(grp)
    cnt = np.bincount(g, minlength=G)[:, None]
    proj_b = []; proj_t = []
    for bm in comps:
        c = bm - bm.mean(0)
        gm = C.place_means(c, g, G)          # (G, P)
        proj_b.append(np.repeat(gm, 1, 0)[g])  # group mean per block
        proj_t.append(c)
    P = U.shape[0]
    GB = np.zeros((P, 3, 3)); GT = np.zeros((P, 3, 3))
    for i in range(3):
        for j in range(3):
            GB[:, i, j] = (proj_b[i] * proj_b[j]).sum(0)
            GT[:, i, j] = (proj_t[i] * proj_t[j]).sum(0)
    return GB, GT


def calibrate(st, seed=12345, P=2000, step=0.01):
    rng = np.random.default_rng(seed)
    U, V, N = components(st, rng, P)
    GB1, GT1 = gram_eta(st, U, V, N, st['gr1'])
    GB2, GT2 = gram_eta(st, U, V, N, st['gr2'])
    m1, m2 = st['meas']
    best = None; grid = []
    for sr in np.arange(0, 1 + 1e-9, step):
        for sc in np.arange(0, 1 - sr + 1e-9, step):
            sn = max(0.0, 1 - sr - sc)
            c = np.sqrt([sr, sc, sn])
            e1 = (np.einsum('i,pij,j->p', c, GB1, c) / np.einsum('i,pij,j->p', c, GT1, c)).mean()
            e2 = (np.einsum('i,pij,j->p', c, GB2, c) / np.einsum('i,pij,j->p', c, GT2, c)).mean()
            d = (e1 - m1) ** 2 + (e2 - m2) ** 2
            ok = abs(e1 - m1) <= .03 and abs(e2 - m2) <= .03
            key = (0 if ok else 1, d)   # PU1 rule: both within .03 if possible, else the closest pair
            if best is None or key < best[6]:
                best = (d, sr, sc, e1, e2, ok, key)
    return dict(sr=float(best[1]), sc=float(best[2]), eta1=float(best[3]), eta2=float(best[4]), within=bool(best[5]),
                meas1=float(m1), meas2=float(m2))


def coverage(st, cal, units, plant_seed, P=200, B=10000, draw_seed=None):
    rng = np.random.default_rng(plant_seed)
    U, V, N = components(st, rng, P)
    sr, sc = cal['sr'], cal['sc']; sn = max(0, 1 - sr - sc)
    X = np.sqrt(sr) * U + np.sqrt(sc) * V + np.sqrt(sn) * N   # (P, n)
    out = {}
    drng = np.random.default_rng(draw_seed if draw_seed is not None else plant_seed + 1000)
    for name, lab in units.items():
        inv, S = C.dense(lab)
        pm = C.place_means(X.T, inv, S)   # (S, P)
        W = C.draws(drng, S, B)
        M = W @ pm / S                   # (B, P)
        lo, hi = np.percentile(M, [5, 95], axis=0)
        cov = float(np.mean((lo <= 0) & (hi >= 0)))
        est = pm.mean(0)
        out[name] = dict(S=S, coverage=cov)
        if name == 'paper':
            vind = (pm.var(axis=0, ddof=1) / S).mean()
            vtrue = est.var(ddof=1)
            out[name]['neff'] = float(S * vind / vtrue)
            out[name]['neff_ddof0'] = float(S * (pm.var(axis=0, ddof=0) / S).mean() / est.var(ddof=0))
    return out


def main(argc, *argv):
    res = {}
    for s in ['NYUv2', 'DDAD']:
        st = setup(s)
        cal = calibrate(st)
        f = st['f']
        if s == 'NYUv2':
            units = {k: C.unit_labels(s, f, u) for k, u in [('paper', 'paper'), ('rooms', 'rooms'), ('x2', 'x2'), ('x4', 'x4'), ('largest', 'largest')]}
        else:
            units = {k: C.unit_labels(s, f, u) for k, u in [('paper', 'paper'), ('scenes', 'scenes'), ('drives', 'drives'), ('x2', 'x2'), ('x4', 'x4')]}
        runs = [coverage(st, cal, units, ps) for ps in [7] + list(range(1001, 1010))]
        agg = {}
        for k in units:
            cv = np.array([r[k]['coverage'] for r in runs]) * 100
            agg[k] = dict(S=runs[0][k]['S'], cov_mean=float(cv.mean()), cov_sd=float(cv.std(ddof=1)), cov_seed7=float(cv[0]), cov_all=cv.tolist())
        ne = np.array([r['paper']['neff'] for r in runs]); ne0 = np.array([r['paper']['neff_ddof0'] for r in runs])
        agg['neff'] = dict(mean=float(ne.mean()), sd=float(ne.std(ddof=1)), all=ne.tolist(), ddof0_mean=float(ne0.mean()))
        res[s] = dict(calibration=cal, units=agg)
        print(s, json.dumps(cal))
        for k, v in agg.items():
            print('  ', k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ('cov_all', 'all')})
    json.dump(res, open(__file__.rsplit('/', 1)[0] + '/sim_out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
