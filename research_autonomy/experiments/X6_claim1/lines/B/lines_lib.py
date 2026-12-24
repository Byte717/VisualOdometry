"""Averaging counted in model lines. Written from LINES_SPEC.md alone (agent B)."""
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']


def eth_locked(scene):
    h = hashlib.sha256(('v6split1:eth3d:' + scene).encode()).hexdigest()
    return int(h, 16) % 100 >= 80


def place(ds, name):
    """Place id, same rule as r10_dimed.group. NYUv2, iBims-1, DDAD: every photo is its own place."""
    parts = name.split('/')
    if ds in ('KITTI', 'ETH3D'):
        return parts[0]
    if ds == 'DIODE':
        return '/'.join(parts[1:4])
    if ds == 'HAMMER':
        return re.match(r'scene\d+', parts[0]).group(0)
    return name


def read_run(root, run):
    """{(set, photo): e}, e = -ln(metric_scale); plus the count of unusable rows."""
    out, bad = {}, 0
    for ds in SETS:
        with open(Path(root) / run / (ds + '.jsonl')) as f:
            for row in f:
                name = re.match(r'\{"filename": ?"([^"]+)"', row).group(1)
                if ds == 'ETH3D' and eth_locked(name.split('/')[0]):
                    continue
                s = json.loads(row)['metric_scale']
                if s is None or not np.isfinite(s) or s <= 0:
                    bad += 1
                    continue
                out[(ds, name)] = -float(np.log(s))
    return out, bad


class Design:
    """Photos sorted by set and place, with weights and one fixed table of place draws."""

    def __init__(self, set_names, photo_set, photo_place, draws=2000, seed=0):
        self.sets = list(set_names)
        self.B = draws
        rng = np.random.default_rng(seed)
        photo_set, photo_place = np.asarray(photo_set), np.asarray(photo_place)
        self.blocks = []
        for s in self.sets:
            idx = np.where(photo_set == s)[0]
            names, code = np.unique(photo_place[idx], return_inverse=True)
            order = np.argsort(code, kind='stable')
            idx, code = idx[order], code[order]
            n = np.bincount(code)
            G = len(names)
            pick = rng.integers(0, G, (draws, G))
            w = np.zeros((draws, G))
            for b in range(draws):
                w[b] = np.bincount(pick[b], minlength=G) / G
            self.blocks.append(dict(name=s, idx=idx, code=code, n=n, G=G, w=w, start=np.r_[0, np.cumsum(n)[:-1]]))

    def place_means(self, blk, X):
        """X in block order (photos x q) -> places x q."""
        return np.add.reduceat(X, blk['start'], axis=0) / blk['n'][:, None]

    def summarise(self, fn):
        """fn(block) -> photos x q (block order). Returns per-set points (S x q) and draws (S x B x q)."""
        P, D = [], []
        for blk in self.blocks:
            pm = self.place_means(blk, fn(blk))
            P.append(pm.mean(0))
            D.append(blk['w'] @ pm)
        return np.array(P), np.array(D)


def subsets(L):
    """Weight matrix (subsets x L) and the size of each subset."""
    W, k = [], []
    for size in range(1, L + 1):
        for c in itertools.combinations(range(L), size):
            r = np.zeros(L)
            r[list(c)] = 1 / size
            W.append(r)
            k.append(size)
    return np.array(W), np.array(k)


def cumulative(L):
    W = np.array([[1 / k if i < k else 0. for i in range(L)] for k in range(1, L + 1)])
    return W, np.arange(1, L + 1)


def size_mean(k):
    """subsets x K matrix that averages over subsets of the same size."""
    K = np.unique(k)
    return np.array([[1 / (k == q).sum() if j == q else 0. for q in K] for j in k])


def ci(d):
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def pack_curve(P, D, sets):
    """P: S x K, D: S x B x K of mean |e|. Sets equal."""
    p, d = P.mean(0), D.mean(0)
    K = P.shape[1]
    out = dict(k=list(range(1, K + 1)), point=p.tolist(), ci=[ci(d[:, j]) for j in range(K)], per_set={})
    for i, s in enumerate(sets):
        out['per_set'][s] = dict(point=P[i].tolist(), ci=[ci(D[i][:, j]) for j in range(K)])
    out['gain_pct'] = []
    for j in range(1, K):
        g = 100 * (1 - p[j] / p[j - 1])
        c = ci(100 * (1 - d[:, j] / d[:, j - 1]))
        out['gain_pct'].append(dict(k=j + 1, point=float(g), ci=c, flat=bool(c[1] < 3)))
    fl = [g['k'] for g in out['gain_pct'] if g['flat']]
    out['first_flat_k'] = fl[0] if fl else None
    out['flat_for_all_k_from'] = next((g['k'] for i, g in enumerate(out['gain_pct']) if all(h['flat'] for h in out['gain_pct'][i:])), None)
    out['total_gain_1_to_K_pct'] = dict(point=float(100 * (1 - p[-1] / p[0])), ci=ci(100 * (1 - d[:, -1] / d[:, 0])))
    return out


def curve_abs(des, E, W, k):
    """Quantity 1 (or 6): mean |e| of the average."""
    S = size_mean(k)
    P, D = des.summarise(lambda b: np.abs(E[b['idx']] @ W.T) @ S)
    return pack_curve(P, D, des.sets)


def curve_abs_common_offset(des, E, W, k, target='line_mean', refit=True):
    """Quantity 2: each column's set average (places equal) is replaced by the mean over all columns.
    refit: the set averages are measured again inside every draw. target 'zero' removes them altogether (extra)."""
    S = size_mean(k)
    L = E.shape[1]
    C = -np.eye(L) + (1. / L if target == 'line_mean' else 0.)      # shift per column = C @ m
    P, D = [], []
    for blk in des.blocks:
        X = E[blk['idx']]
        pm = des.place_means(blk, X)
        m0 = pm.mean(0)
        A = X @ W.T
        base = np.abs(A + W @ (C @ m0)) @ S
        P.append(des.place_means(blk, base).mean(0))
        if not refit:
            D.append(blk['w'] @ des.place_means(blk, base))
            continue
        shift = (blk['w'] @ pm) @ C.T @ W.T                         # B x subsets
        d = np.empty((des.B, S.shape[1]))
        ph = blk['w'][:, blk['code']] / blk['n'][blk['code']]       # B x photos
        for b in range(des.B):
            u = ph[b] > 0
            d[b] = (ph[b, u] @ np.abs(A[u] + shift[b])) @ S
        D.append(d)
    return pack_curve(np.array(P), np.array(D), des.sets)


def shared_share(des, E):
    """Quantities 3 and 4."""
    L = E.shape[1]
    off = [(i, j) for i in range(L) for j in range(L) if i < j]

    def f(b):
        X = E[b['idx']]
        return np.column_stack([np.mean([X[:, i] * X[:, j] for i, j in off], 0), (X ** 2).mean(1), X,
                                *[X[:, i] * X[:, j] for i, j in off], X ** 2])
    P, D = des.summarise(f)

    def parts(Q):
        c, v, m = Q[..., 0], Q[..., 1], Q[..., 2:2 + L]
        s = m.sum(-1)
        c0 = (s ** 2 - (m ** 2).sum(-1)) / (L * (L - 1))
        return c, v, c0, (m ** 2).mean(-1)
    c, v, c0, v0 = parts(P)
    cd, vd, c0d, v0d = parts(D)
    out = dict(per_set={}, set_average_per_line={s: P[i, 2:2 + L].tolist() for i, s in enumerate(des.sets)})
    for i, s in enumerate(des.sets):
        out['per_set'][s] = dict(c=float(c[i]), v=float(v[i]), share=float(c[i] / v[i]), ci=ci(cd[i] / vd[i]), c0=float(c0[i]),
                                 share_from_set_averages=float(c0[i] / v[i]), v0=float(v0[i]),
                                 share_within_set=float((c[i] - c0[i]) / (v[i] - v0[i])), share_within_set_ci=ci((cd[i] - c0d[i]) / (vd[i] - v0d[i])))
    C, V, C0, V0 = c.mean(), v.mean(), c0.mean(), v0.mean()
    Cd, Vd, C0d, V0d = cd.mean(0), vd.mean(0), c0d.mean(0), v0d.mean(0)
    out['all_sets'] = dict(c=float(C), v=float(V), share=float(C / V), ci=ci(Cd / Vd), c0=float(C0), v0=float(V0),
                           share_from_set_averages=float(C0 / V), share_from_set_averages_ci=ci(C0d / Vd),
                           share_within_set=float((C - C0) / (V - V0)), share_within_set_ci=ci((Cd - C0d) / (Vd - V0d)),
                           mean_of_set_ratios=float((c / v).mean()), mean_of_set_ratios_ci=ci((cd / vd).mean(0)))
    pc = P[:, 2 + L:2 + L + len(off)].mean(0)
    pv = P[:, 2 + L + len(off):].mean(0)
    out['pairs_all_sets'] = [dict(i=i, j=j, mean_product=float(pc[n]), share_of_geometric_mean_square=float(pc[n] / np.sqrt(pv[i] * pv[j]))) for n, (i, j) in enumerate(off)]
    out['mean_square_per_line'] = pv.tolist()
    ks = np.arange(1, L + 1)
    cur = {}
    for name, a, ad in (('set_averages_only', C0, C0d), ('measured_c', C, Cd)):
        y = np.sqrt(np.maximum(a + (V - a) / ks, 0))
        yd = np.sqrt(np.maximum(ad[:, None] + (Vd - ad)[:, None] / ks, 0))
        cur[name] = dict(k=ks.tolist(), rms=y.tolist(), rms_ci=[ci(yd[:, q]) for q in range(L)],
                         limit_many_lines=float(np.sqrt(max(a, 0))), relative_to_one_line=(y / y[0]).tolist(),
                         gain_pct=[float(100 * (1 - y[q] / y[q - 1])) for q in range(1, L)],
                         gain_ci=[ci(100 * (1 - yd[:, q] / yd[:, q - 1])) for q in range(1, L)])
    out['expected_curves'] = cur
    return out


def curve_rms(des, E, W, k):
    """Measured root of the mean square, to set beside the expected curves (which are in RMS units)."""
    S = size_mean(k)
    P, D = des.summarise(lambda b: (E[b['idx']] @ W.T) ** 2 @ S)
    y, yd = np.sqrt(P.mean(0)), np.sqrt(D.mean(0))
    return dict(k=list(range(1, len(y) + 1)), rms=y.tolist(), rms_ci=[ci(yd[:, j]) for j in range(len(y))])


def analyse(des, E, names, order='subsets'):
    W, k = subsets(E.shape[1]) if order == 'subsets' else cumulative(E.shape[1])
    out = dict(columns=list(names), averaging=order, n_subsets=len(W))
    out['q1_mean_abs'] = curve_abs(des, E, W, k)
    out['q2_common_set_average'] = curve_abs_common_offset(des, E, W, k)
    out['extra_q2_set_averages_not_refit'] = {x: y for x, y in curve_abs_common_offset(des, E, W, k, refit=False).items() if x != 'per_set'}
    out['extra_set_average_zero'] = {x: y for x, y in curve_abs_common_offset(des, E, W, k, target='zero', refit=False).items() if x != 'per_set'}
    out['measured_rms'] = curve_rms(des, E, W, k)
    out['q3_q4_shared'] = shared_share(des, E)
    if order == 'subsets':       # expected curves put on the mean |e| scale through the k = 1 point (extra)
        q, ex = out['q1_mean_abs']['point'][0], out['q3_q4_shared']['expected_curves']
        for n in ex:
            ex[n]['scaled_to_mean_abs_at_k1'] = [q * r for r in ex[n]['relative_to_one_line']]
    return out
