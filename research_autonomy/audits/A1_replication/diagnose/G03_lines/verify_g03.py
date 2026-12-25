"""A1 diagnosis, group G03_lines: re-run the project's own methods on the stored raw file and
step from the source's method to the replicator's, one difference at a time.

Source methods re-implemented (read, not imported, so no archived code is executed):
  L225.1  experiments/X6_claim1/lines/D/extras.py, 'pairs', condition U_corr (rng 33, 2,000 draws)
  L455.1/2 experiments/R2/a_dimed.py, block A3 (rng 0 after the A1 bootstrap, 2,000 draws each)
  L455.3  experiments/X6_claim1/lines/C/nums2.py, last loop, 'table of LINES_SPEC' (rng 1, 1,500 draws)

usage: python verify_g03.py <errors_44runs.npz> <out.json>
"""
import itertools
import json

import numpy as np

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def load(path):
    z = np.load(path, allow_pickle=False)
    runs = [str(r) for r in z['runs']]
    ds = np.array([str(x) for x in z['ds']])
    pl = np.array([str(x) for x in z['pl']])
    fn = np.array([str(x) for x in z['fn']])
    return z['E'].astype(float), runs, ds, pl, fn


# ------------------------------------------------------------------ L225.1 (extras.py 'pairs')
class Places:
    def __init__(self, ds, pl):
        self.i = {s: np.flatnonzero(ds == s) for s in SETS}
        self.p = {s: np.unique(pl[self.i[s]], return_inverse=True)[1] for s in SETS}
        self.n = {s: np.bincount(self.p[s]) for s in SETS}

    def mean(self, s, X):
        X = X.reshape(len(X), -1)
        return np.stack([np.bincount(self.p[s], X[:, j]) / self.n[s] for j in range(X.shape[1])], 1)

    def draws(self, s, B, rng):
        G = len(self.n[s])
        return rng.multinomial(G, np.full(G, 1 / G), B) / G


def pct3(x0, x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(x0), float(lo), float(hi)]


def l225(E, runs, ds, pl):
    col = lambda rs: E[:, [runs.index(q) for q in rs]].mean(1)
    T = {'MoGe': ['moge2', 'moge3', 'metricanything_pointmap'], 'Uni': ['unidepth_v2', 'unik3d'],
         'Depth Pro': ['depth_pro', 'depthpro2'], 'FoundationGeo': ['foundationgeo']}   # final.py T['U_corr']
    lab = {r: n for n, v in T.items() for r in v}
    R = list(lab)
    L = np.stack([col([r]) for r in R], 1)
    pr = list(itertools.combinations(range(len(R)), 2))
    same = np.array([lab[R[a]] == lab[R[b]] for a, b in pr])
    P = Places(ds, pl)
    pm = {s: P.mean(s, np.abs(np.column_stack([L[P.i[s]], *[(L[P.i[s]][:, a] + L[P.i[s]][:, b]) / 2 for a, b in pr]]))) for s in SETS}
    rng = np.random.default_rng(33)
    perpair = lambda X: np.stack([100 * (1 - X[:, len(R) + j] / ((X[:, a] + X[:, b]) / 2)) for j, (a, b) in enumerate(pr)], 1)
    X0 = np.mean([pm[s].mean(0) for s in SETS], 0)[None]
    Xb = np.mean([P.draws(s, 2000, rng) @ pm[s] for s in SETS], 0)
    g0, gb = perpair(X0), perpair(Xb)
    ia = np.array([a for a, _ in pr]); ib = np.array([b for _, b in pr]); n = len(R)

    def pooled(X, m):
        return 100 * (1 - X[:, n:][:, m].mean(1) / ((X[:, ia] + X[:, ib]) / 2)[:, m].mean(1))
    return {
        'n_same': int(same.sum()), 'n_other': int((~same).sum()),
        'same_pairs': [(R[a], R[b]) for (a, b), s in zip(pr, same) if s],
        'source_method_mean_of_per_pair_gains': {'same': pct3(g0[:, same].mean(1)[0], gb[:, same].mean(1)),
                                                 'other': pct3(g0[:, ~same].mean(1)[0], gb[:, ~same].mean(1)),
                                                 'difference': pct3((g0[:, ~same].mean(1) - g0[:, same].mean(1))[0], gb[:, ~same].mean(1) - gb[:, same].mean(1))},
        'replicator_primary_pooled_ratio_same_draws': {'same': pct3(pooled(X0, same)[0], pooled(Xb, same)),
                                                       'other': pct3(pooled(X0, ~same)[0], pooled(Xb, ~same))},
        'per_pair_same_line_gains': {f'{R[a]}+{R[b]}': float(g) for (a, b), s, g in zip(pr, same, g0[0]) if s},
    }


# ------------------------------------------------------------------ L455 (R2 a_dimed.py A3 and C nums2.py)
FAM = {'moge': ['moge2', 'moge2_vitb', 'moge2_vits', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'metricanything_pointmap'], 'foundationgeo': ['foundationgeo'],
       'unidepth': ['unidepth_v2', 'unidepth_v2_vitb', 'unidepth_v2_vits'], 'unik3d': ['unik3d', 'unik3d_vitb', 'unik3d_vits'],
       'depthpro': ['depth_pro'], 'depthpro2': ['depthpro2', 'depthpro2_b', 'depthpro2_h', 'depthpro2_s']}
NAMES = [a for v in FAM.values() for a in v]
BASE = {a: f for f, v in FAM.items() for a in v}
SCEN = {  # label scenarios
    'S1_source (FG, UniDepthV2, UniK3D own; Depth Pro and Depth Pro 2 apart)': {},
    'S2_source (FG in MoGe; Depth Pro and Depth Pro 2 apart)': {'foundationgeo': 'moge'},
    'S3_source (LINES_SPEC: FG in MoGe, Uni = UniDepthV2+UniK3D, Depth Pro 1+2)': {'foundationgeo': 'moge', 'unidepth': 'uni', 'unik3d': 'uni', 'depthpro2': 'depthpro'},
    'S1_replicator (as S1 but Depth Pro 1+2 one family)': {'depthpro2': 'depthpro'},
    'S2_replicator (as S2 but Depth Pro 1+2 one family)': {'foundationgeo': 'moge', 'depthpro2': 'depthpro'},
}


def pair_tables(E, runs, ds, weights):
    """weights: {set: per-photo weights summing to 1 within the set} (photos equal = 1/n)."""
    X = {a: E[:, runs.index(a)] for a in NAMES}
    mae = {a: np.array([(weights[s] * np.abs(X[a][ds == s])).sum() for s in SETS]) for a in NAMES}
    cor = {s: np.corrcoef([X[a][ds == s] for a in NAMES]) for s in SETS}
    pairs = list(itertools.combinations(range(len(NAMES)), 2))
    gain, Xsrc, Xrep, rho = [], [], [], []
    for i, j in pairs:
        a, c = NAMES[i], NAMES[j]
        pm = np.array([(weights[s] * np.abs((X[a] + X[c])[ds == s] / 2)).sum() for s in SETS])
        lo, hi = np.minimum(mae[a], mae[c]), np.maximum(mae[a], mae[c])
        gain.append(100 * np.mean(1 - pm / lo))
        Xsrc.append([np.mean(hi / lo), mae[a].mean() + mae[c].mean(), abs(mae[a].mean() - mae[c].mean())])
        oa, oc = mae[a].mean(), mae[c].mean()
        Xrep.append([max(oa, oc) / min(oa, oc), min(oa, oc), max(oa, oc)])            # replicator: ratio of overall means
        rho.append(np.mean([cor[s][i, j] for s in SETS]))
    return pairs, np.array(gain), np.array(Xsrc), np.array(Xrep), np.array(rho)


def ols_std(X, y):
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    return np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0][1:]


def coef(idx, gain, A, same, rho):
    y = gain[idx]; a = A[idx]; s = same[idx][:, None]; r = rho[idx][:, None]
    return np.r_[ols_std(np.c_[a, s], y)[-1], ols_std(np.c_[a, s, r], y)[-2:]]


def label_vec(mp, pairs):
    f = [mp.get(BASE[m], BASE[m]) for m in NAMES]
    return np.array([float(f[i] == f[j]) for i, j in pairs])


def boot(rng, nb, pairs, gain, A, same, rho):
    ix = {p: k for k, p in enumerate(pairs)}; bs = []
    for _ in range(nb):
        c = rng.integers(0, len(NAMES), len(NAMES))
        k = [ix[tuple(sorted(p))] for p in itertools.combinations(c, 2) if p[0] != p[1]]
        if 0 < same[k].mean() < 1:
            bs.append(coef(np.array(k), gain, A, same, rho))
    return np.percentile(bs, [2.5, 97.5], axis=0)


def l455(E, runs, ds, pl, fn):
    eq = {s: np.full((ds == s).sum(), 1 / (ds == s).sum()) for s in SETS}
    # block places of section 3.1 for the gain weighting (replicator primary)
    blk = {}
    for s in SETS:
        r = np.where(ds == s)[0]
        if s == 'NYUv2':
            lab = np.array([int(x) // 8 for x in fn[r]])
        elif s == 'DDAD':
            lab = np.array([int(x.split('/')[1]) // 80 for x in fn[r]])
        else:
            lab = pl[r]
        u, inv = np.unique(lab, return_inverse=True); n = np.bincount(inv)
        blk[s] = 1 / len(u) / n[inv]
    out = {}
    tabs = {w: pair_tables(E, runs, ds, W) for w, W in (('photos_equal', eq), ('block_places', blk))}
    # exact rng path of a_dimed.py: rng(0) used first by the A1 bootstrap (1,000 x 7 set draws of places)
    nplace = {s: len(np.unique(pl[ds == s])) for s in SETS}
    rng = np.random.default_rng(0)
    for _ in range(1000):
        for s in SETS:
            rng.integers(0, nplace[s], nplace[s])
    pairs, gain, Xs, Xr, rho = tabs['photos_equal']
    for key, mp in list(SCEN.items())[:2]:
        same = label_vec(mp, pairs)
        pt = coef(np.arange(len(pairs)), gain, Xs, same, rho); q = boot(rng, 2000, pairs, gain, Xs, same, rho)
        out['a_dimed_exact_path | ' + key] = {'same_pairs': int(same.sum()), 'label_no_rho': [pt[0], q[0, 0], q[1, 0]],
                                              'label_with_rho': [pt[1], q[0, 1], q[1, 1]], 'rho': [pt[2], q[0, 2], q[1, 2]]}
    # point values of every step from source to replicator (no rng)
    steps = {}
    for key, mp in SCEN.items():
        for w in ('photos_equal', 'block_places'):
            pairs, gain, Xs, Xr, rho = tabs[w]
            same = label_vec(mp, pairs)
            for cov, A in (('ratio=mean over sets of per-set worse/better (source)', Xs), ('ratio=overall worse/better (replicator)', Xr)):
                steps[f'{key} | {w} | {cov}'] = float(coef(np.arange(len(pairs)), gain, A, same, rho)[1])
    out['point_steps_label_with_rho'] = steps
    # intervals for the S3 source and for the decisive single changes (rng 1, 1,500 draws, as nums2.py; not its exact rng path)
    ints = {}
    for key, w, xs in (('S3_source (LINES_SPEC: FG in MoGe, Uni = UniDepthV2+UniK3D, Depth Pro 1+2)', 'photos_equal', True),
                       ('S1_replicator (as S1 but Depth Pro 1+2 one family)', 'photos_equal', True),
                       ('S2_replicator (as S2 but Depth Pro 1+2 one family)', 'photos_equal', True),
                       ('S3_source (LINES_SPEC: FG in MoGe, Uni = UniDepthV2+UniK3D, Depth Pro 1+2)', 'photos_equal', False),
                       ('S1_source (FG, UniDepthV2, UniK3D own; Depth Pro and Depth Pro 2 apart)', 'photos_equal', False),
                       ('S2_source (FG in MoGe; Depth Pro and Depth Pro 2 apart)', 'photos_equal', False)):
        pairs, gain, Xs, Xr, rho = tabs[w]; A = Xs if xs else Xr
        same = label_vec(SCEN[key], pairs)
        pt = coef(np.arange(len(pairs)), gain, A, same, rho); q = boot(np.random.default_rng(1), 1500, pairs, gain, A, same, rho)
        ints[f'{key} | {w} | ratio {"source" if xs else "replicator"}'] = {'same_pairs': int(same.sum()), 'label_no_rho': [pt[0], q[0, 0], q[1, 0]], 'label_with_rho': [pt[1], q[0, 1], q[1, 1]]}
    out['intervals_rng1_1500'] = ints
    return out


def main(argc, *argv):
    E, runs, ds, pl, fn = load(argv[1])
    res = {'L225.1': l225(E, runs, ds, pl), 'L455': l455(E, runs, ds, pl, fn)}
    rnd = lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else ([rnd(v) for v in o] if isinstance(o, (list, tuple)) else (round(float(o), 4) if isinstance(o, (float, np.floating)) else o))
    res = rnd(res)
    json.dump(res, open(argv[2], 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
