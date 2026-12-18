"""Scale-free cross-view consensus labels (strategic review C1/E0) -- a GT-FREE label factory.

Model of a directed pair v -> w (committee depth maps D_v, D_w; true corrections eps: z_true = e^{eps} D):
    D_w r_w = e^{a} R D_v r_v + b t_hat ,   a = eps_v - eps_w ,  b = e^{-eps_w} |t|      (R, t_hat: TRUE relative rotation and translation DIRECTION)
(a, b) are fitted by minimising the median |log z_exp - log D_w(u')| over the points of v that project inside w. The scale-free labels use only a (and the direction t_hat), so
they are invariant to any common rescaling of the translations; the metric-pose label additionally uses |t|.  Ground truth is never an input: `View` has no depth-label field.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from . import geometry as G

DT = torch.float64


@dataclasses.dataclass
class View:
    id: str
    D: torch.Tensor          # (H,W) committee depth on the fed grid (0 = invalid)
    K: tuple                 # pixel-centre intrinsics of that grid
    T_wc: np.ndarray         # (4,4) world <- camera (metric or arbitrary-scale translations)


A_COARSE = np.linspace(-0.8, 0.8, 17)
LB_COARSE = np.linspace(math.log(0.02), math.log(3.0), 15)
# pair-validity thresholds (fixed before any scoring; E0_PREREGISTRATION.md)
MIN_COVIS, MIN_BREL, MAX_COST = 0.25, 0.05, 0.10


def _points(D, step):
    h, w = D.shape
    ys, xs = torch.meshgrid(torch.arange(step // 2, h, step), torch.arange(step // 2, w, step), indexing='ij')
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    z = D[ys, xs]
    m = z > 0
    return xs[m].to(DT), ys[m].to(DT), z[m]


def _masked_median(vals, ok):
    """vals (C,N), ok (C,N) bool -> median over ok entries per row (inf where none)."""
    v = torch.where(ok, vals, torch.full_like(vals, float('inf')))
    s, _ = v.sort(dim=1)
    cnt = ok.sum(1)
    idx = ((cnt - 1).clamp_min(0) // 2).unsqueeze(1)
    med = s.gather(1, idx).squeeze(1)
    return torch.where(cnt > 0, med, torch.full_like(med, float('inf'))), cnt


def fit_pair(v: View, w: View, step=8, edge_tol=0.10):
    """Fit (a, b_rel) for the directed pair v -> w using the true rotation and translation direction only. Returns dict (ok flag + reason)."""
    Dv, Dw = v.D.to(DT), w.D.to(DT)
    T = G.rel_pose(torch.from_numpy(v.T_wc).to(DT), torch.from_numpy(w.T_wc).to(DT))
    R, t = T[:3, :3], T[:3, 3]
    tn = float(t.norm())
    if tn < 1e-12:
        return {'ok': False, 'reason': 'zero_translation', 'tnorm': tn}
    that = t / tn
    u, vv, z = _points(Dv, step)
    if len(z) < 100:
        return {'ok': False, 'reason': 'few_points', 'tnorm': tn}
    fx, fy, cx, cy = v.K
    P = torch.stack([(u - cx) / fx * z, (vv - cy) / fy * z, z], -1)
    PR = P @ R.T
    zmed = float(z.median())
    validw = Dw > 0

    def evaluate(a, lb):
        a = torch.as_tensor(np.asarray(a), dtype=DT)
        b = torch.exp(torch.as_tensor(np.asarray(lb), dtype=DT)) * zmed
        X = torch.exp(a)[:, None, None] * PR[None] + b[:, None, None] * that[None, None]
        ub, vb, zb = G.project(X, w.K)
        d, ok = G.bilinear_sample(Dw, ub, vb, validw, edge_tol)
        ok = ok & (zb > 1e-6)
        rho = (torch.log(zb.clamp_min(1e-9)) - torch.log(d.clamp_min(1e-9))).abs()
        cost, cnt = _masked_median(rho, ok)
        return cost, cnt.to(DT) / len(z)

    aa, bb = np.meshgrid(A_COARSE, LB_COARSE, indexing='ij')
    cost, cov = evaluate(aa.reshape(-1), bb.reshape(-1))
    cost = torch.where(cov >= 0.05, cost, torch.full_like(cost, float('inf')))
    j = int(torch.argmin(cost))
    if not torch.isfinite(cost[j]):
        return {'ok': False, 'reason': 'no_covisible_candidate', 'tnorm': tn, 'zmed': zmed}
    ia, ib = divmod(j, len(LB_COARSE))
    interior = 0 < ia < len(A_COARSE) - 1 and 0 < ib < len(LB_COARSE) - 1
    a0, b0 = A_COARSE[ia], LB_COARSE[ib]
    da, db = A_COARSE[1] - A_COARSE[0], LB_COARSE[1] - LB_COARSE[0]
    for _ in range(2):
        ga, gb = np.meshgrid(np.linspace(a0 - da, a0 + da, 9), np.linspace(b0 - db, b0 + db, 9), indexing='ij')
        c, cv = evaluate(ga.reshape(-1), gb.reshape(-1))
        c = torch.where(cv >= 0.05, c, torch.full_like(c, float('inf')))
        k = int(torch.argmin(c))
        a0, b0 = float(ga.reshape(-1)[k]), float(gb.reshape(-1)[k])
        da, db = da / 4, db / 4
        best_cost, best_cov = float(c[k]), float(cv[k])
    b_rel = math.exp(b0)
    reason = None
    if best_cov < MIN_COVIS:
        reason = 'low_covisibility'
    elif not interior:
        reason = 'boundary_minimum'
    elif b_rel < MIN_BREL:
        reason = 'small_baseline_over_depth'
    elif best_cost > MAX_COST:
        reason = 'high_residual'
    return {'ok': reason is None, 'reason': reason, 'a': a0, 'b_rel': b_rel, 'cost': best_cost, 'covis': best_cov, 'zmed': zmed, 'tnorm': tn, 'eps_w_metric': math.log(tn / (b_rel * zmed))}


def pair_graph(views, step=8, pairs=None):
    """All directed pairs of a scene (or a given subset). Returns dict (i, j) -> fit result."""
    out = {}
    n = len(views)
    for i in range(n):
        for j in range(n):
            if i != j and (pairs is None or (i, j) in pairs):
                out[(i, j)] = fit_pair(views[i], views[j], step)
    return out


def consensus(n, fits, min_partners=2):
    """Labels from pairwise fits. Returns per-view dict with c_all, c_loo (log-scale corrections to the committee depth), c_metric, q, partner count, MAD, coverage items."""
    res = []
    for v in range(n):
        good = [(w, f) for (i, w), f in fits.items() if i == v and f['ok']]
        a = np.array([f['a'] for _, f in good])
        m = len(a)
        mad = float(np.median(np.abs(a - np.median(a)))) if m else float('nan')
        brel = [f['b_rel'] for _, f in good]
        cov = [f['covis'] for _, f in good]
        ok_view = m >= min_partners and float(np.median(cov)) >= 0.05 and float(np.median(brel)) >= MIN_BREL
        q = float(ok_view) * math.exp(-mad / 0.05) if ok_view else 0.0
        into = [f['eps_w_metric'] for (i, w), f in fits.items() if w == v and f['ok']]
        res.append({'n_partners': m, 'c_all': float(a.sum() / (m + 1)) if m else 0.0, 'c_loo': float(a.mean()) if m else 0.0, 'c_metric': float(np.median(into)) if into else float('nan'),
                    'n_metric': len(into), 'mad': mad, 'q': q, 'valid_view': bool(ok_view), 'median_brel': float(np.median(brel)) if m else float('nan'), 'median_covis': float(np.median(cov)) if m else float('nan')})
    return res
