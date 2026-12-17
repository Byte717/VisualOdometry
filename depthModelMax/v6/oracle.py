"""Oracle ladder (DIAGNOSTIC UPPER BOUNDS; every function here reads ground truth and must never be used at deployment).

For a prediction p and ground truth g (positive 1-D arrays over valid pixels) the ladder is, in order of flexibility:
  L0  identity                          AbsRel(p)
  L1  global positive scale s           s* = weighted median of g/p, weights p/g          (1 parameter)
  L2  scale + depth shift  s (p + t)    s*(t) as above, 1-D search over t with p + t > 0   (2 parameters)
  L3  inverse-depth affine 1/D = a/p + b, a > 0, a/p + b > 0                              (2 parameters)
  L4  low-resolution spatial correction D = p exp(c(u)), c bilinear on a G x G control grid, ridge-regularised
      toward a constant (G*G parameters). Fitted on SUPPORT pixels and scored on disjoint EVALUATION pixels (checkerboard
      blocks), next to the global-scale control fitted and scored the same way, so extra flexibility is not mistaken for
      recoverable geometry.
AbsRel(D) = mean |D - g| / g.
"""
from __future__ import annotations

import warnings

import numpy as np

# Apple Accelerate + numpy 2.0.x raises spurious FP-flag RuntimeWarnings inside matmul on finite inputs; results are validated finite in tests.
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*encountered in matmul')


def absrel(d, g):
    return float(np.mean(np.abs(d - g) / g))


def weighted_median(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w)
    return float(v[min(np.searchsorted(c, 0.5 * c[-1]), len(v) - 1)])


def best_scale(p, g):
    """argmin_s mean |s p - g| / g  = weighted median of g/p with weights p/g."""
    return weighted_median(g / p, p / g)


def best_scale_shift(p, g, n_grid=48, refine=24):
    """min over (s>0, t > -min p) of mean |s (p+t) - g|/g. Returns (absrel, s, t). t is searched in units of median(p)."""
    med = float(np.median(p))
    lo = -0.98 * float(p.min()) / med
    grid = np.unique(np.concatenate([np.linspace(lo, 0.0, n_grid // 2, endpoint=False), np.linspace(0.0, 3.0, n_grid // 2 + 1)]))

    def f(tau):
        q = p + tau * med
        s = best_scale(q, g)
        return absrel(s * q, g), s

    vals = [f(t)[0] for t in grid]
    i = int(np.argmin(vals))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    for _ in range(refine):                 # golden-section refinement of the bracket
        c, d = b - 0.618 * (b - a), a + 0.618 * (b - a)
        if f(c)[0] < f(d)[0]:
            b = d
        else:
            a = c
    tau = 0.5 * (a + b)
    best = min([(f(tau)[0], tau), (vals[i], grid[i])])
    r, s = f(best[1])
    return r, s, best[1] * med


def best_inverse_affine(p, g):
    """min over (a>0, b) of AbsRel(1/(a/p + b)) with a/p + b > 0 on all pixels. Nelder-Mead from the identity. Returns (absrel, a, b)."""
    from scipy.optimize import minimize
    ip = 1.0 / p
    scale = float(np.median(ip))

    def obj(x):
        a, b = np.exp(x[0]), x[1] * scale
        inv = a * ip + b
        if inv.min() <= 1e-9:
            return 10.0
        return absrel(1.0 / inv, g)

    s0 = best_scale(p, g)
    x0 = np.array([np.log(1.0 / s0), 0.0])
    res = minimize(obj, x0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-7, 'maxiter': 400})
    x = res.x if res.fun < obj(x0) else x0
    return float(obj(x)), float(np.exp(x[0])), float(x[1] * scale)


def hat_basis(y, x, g):
    """Bilinear (tent) weights of normalised coordinates (y, x) in [0,1] on a g x g control lattice -> (n, g*g)."""
    gy, gx = y * (g - 1), x * (g - 1)
    y0, x0 = np.clip(np.floor(gy).astype(int), 0, g - 2), np.clip(np.floor(gx).astype(int), 0, g - 2)
    fy, fx = gy - y0, gx - x0
    B = np.zeros((len(y), g * g))
    idx = np.arange(len(y))
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            B[idx, (y0 + dy) * g + (x0 + dx)] += wy * wx
    return B


def smoothness_penalty(g):
    """First-difference operator over the lattice: penalises variation between neighbouring control points, not their mean."""
    rows = []
    for i in range(g):
        for j in range(g):
            if j + 1 < g:
                r = np.zeros(g * g); r[i * g + j], r[i * g + j + 1] = 1, -1; rows.append(r)
            if i + 1 < g:
                r = np.zeros(g * g); r[i * g + j], r[(i + 1) * g + j] = 1, -1; rows.append(r)
    return np.array(rows)


def fit_spatial(p, g, y, x, grid=4, lam=1.0):
    """Log-L2 fit of log(g/p) = B c with a first-difference ridge. lam is relative to the number of pixels. Returns c (grid*grid,)."""
    B = hat_basis(y, x, grid)
    r = np.log(g) - np.log(p)
    D = smoothness_penalty(grid)
    n = len(r)
    A = B.T @ B + lam * n * 1e-3 * (D.T @ D) + 1e-6 * n * np.eye(grid * grid) * 0
    # control points without support are pinned to the mean residual via a tiny ridge toward it
    mean_r = float(r.mean())
    A = A + 1e-4 * np.eye(grid * grid)
    rhs = B.T @ r + 1e-4 * mean_r
    return np.linalg.solve(A, rhs)


def checkerboard(h, w, ys, xs, blocks=6):
    """Boolean support mask for pixel coordinates (ys, xs): alternating blocks of size about h/blocks x w/blocks."""
    by, bx = np.minimum((ys * blocks) // h, blocks - 1), np.minimum((xs * blocks) // w, blocks - 1)
    return ((by + bx) % 2) == 0


def spatial_oracle(p, g, ys, xs, hw, grid=4, lam=1.0, blocks=6, min_pixels=200):
    """Both directions (support->eval and eval->support). Returns dict of AbsRel on the evaluation pixels (pixel-weighted
    over the two directions): raw, global-scale control fitted on support, spatial fit; or None if either side is too small."""
    h, w = hw
    sup = checkerboard(h, w, ys, xs, blocks)
    out = {'raw': 0.0, 'global_support': 0.0, 'spatial_support': 0.0}
    n_tot = 0
    for a, b in ((sup, ~sup), (~sup, sup)):
        if a.sum() < min_pixels or b.sum() < min_pixels:
            return None
        s = best_scale(p[a], g[a])
        c = fit_spatial(p[a], g[a], ys[a] / (h - 1), xs[a] / (w - 1), grid, lam)
        mult = np.exp(hat_basis(ys[b] / (h - 1), xs[b] / (w - 1), grid) @ c)
        n = int(b.sum())
        out['raw'] += n * absrel(p[b], g[b])
        out['global_support'] += n * absrel(s * p[b], g[b])
        out['spatial_support'] += n * absrel(p[b] * mult, g[b])
        n_tot += n
    return {k: v / n_tot for k, v in out.items()} | {'grid': grid, 'lam': lam, 'blocks': blocks, 'n_eval': n_tot}


def ladder(p, g, ys=None, xs=None, hw=None, max_pixels=30000, seed=0, grid=4, lam=1.0):
    """All oracle rungs for one image. p, g positive float64 1-D arrays (valid pixels). ys/xs/hw enable the spatial rung."""
    rng = np.random.default_rng(seed)
    n = len(p)
    sel = np.sort(rng.choice(n, max_pixels, replace=False)) if n > max_pixels else np.arange(n)
    ps, gs = p[sel], g[sel]
    r = {'n_pixels': int(n), 'n_used': int(len(sel)), 'absrel_raw': absrel(p, g)}
    s = best_scale(p, g)
    r['scale_s'] = s
    r['absrel_scale'] = absrel(s * p, g)
    r['absrel_median_aligned'] = absrel(float(np.median(g) / np.median(p)) * p, g)
    a, s2, t = best_scale_shift(ps, gs)
    r['absrel_scale_shift'], r['scale_shift_s'], r['scale_shift_t'] = a, s2, t
    r['absrel_scale_shift_full'] = absrel(s2 * (p + t), g) if (p + t).min() > 0 else float('nan')
    a, aa, bb = best_inverse_affine(ps, gs)
    r['absrel_inv_affine'], r['inv_a'], r['inv_b'] = a, aa, bb
    if ys is not None:
        sp = spatial_oracle(ps, gs, ys[sel], xs[sel], hw, grid=grid, lam=lam)
        if sp is not None:
            r['spatial'] = sp
    return r
