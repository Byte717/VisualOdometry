"""Robust joint fusion of object-size cues, independent focal evidence and a baseline prior into one log-scale correction (DEPLOYMENT; no GT, no true intrinsics).

Unknowns theta = (ell, delta): ell = log-scale correction that would be right at the TRUE focal; delta = log f_assumed - log f_true (0 in the known-camera regime).
Target for the unknown-camera depth: t = ell - eps * delta   (eps = d log median depth / d delta of the base depth, computed per view from re-solved depth).
Observation of object j:  m_j = ell + a_j * delta + g0 + u_cat(j) + v_j,  a_j = measured elasticity of the object's extent (finite difference of re-solved depth),
  v_j ~ Student-t(nu=3, s_j) (instance noise), g0 ~ N(0, tau_g^2) common to the view, u_c ~ N(0, tau_cat^2) common to a category.
Focal evidence k:  z_k = delta + e_k, e_k ~ N(0, r_k^2)   (z_k = log f_assumed - log f_k + bias_k, bias fitted on training families).
Baseline prior on t: N(y_base, sigma_base^2); solver prior delta ~ N(b_f, sigma_f^2), independent  =>  prior on theta (see `prior_theta`).
Evidence errors are NOT treated as independent: the covariance of the cues is diag(s^2) + tau_cat^2 B + tau_g^2 11^T and N_eff is reported.
Every weight is clamped to its valid range (common.weights). Refusals fall back to the baseline and are recorded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..common.weights import clamp01, shrinkage_weight


@dataclass
class Cue:
    m_modes: list                  # candidate m values (one per size mode); single-mode objects have one entry
    a: float                       # elasticity d m / d delta
    s: float                       # instance sd (prior spread + measurement)
    cat: str
    pi_atypical: float = 0.1
    ident: str = ''


@dataclass
class FocalCue:
    z: float
    r: float
    name: str = ''


@dataclass
class FuseParams:
    tau_g: float = 0.05
    tau_cat: float = 0.05
    nu: float = 3.0
    inlier_c: float = 2.5
    cat_neff_cap: float = 2.0
    single_category_cap: float = 0.10
    min_categories_for_large_move: int = 2
    large_move: float = 0.10
    cochran_p: float = 0.01
    disagree_z: float = 3.0
    min_inlier_fraction: float = 0.5
    tilt_kappa: float = 1.0
    tilt_pix_var: float = 0.0          # fitted on TRAINING families; 0 = no tilt until fitted
    full_trust_ratio: float = 0.5      # cue fully trusted (weight 1) once var_t <= ratio * sigma_base^2; weight ramps linearly to 0 at var_t = sigma_base^2


@dataclass
class FuseResult:
    t_hat: float
    sd_t: float
    ell_hat: float
    delta_hat: float
    n_eff: float
    n_objects: int
    n_inliers: int
    n_categories: int
    weight: float
    y_final: float
    a_star: float
    applied: bool
    flags: list = field(default_factory=list)


def prior_theta(y_base, sigma_base, eps, b_f, sigma_f, regime):
    """Gaussian prior on (ell, delta) implied by the baseline prior on t and the solver prior on delta. K regime: delta = 0, ell = t."""
    if regime == 'K':
        return np.array([y_base]), np.array([[sigma_base ** 2]])
    mean = np.array([y_base + eps * b_f, b_f])
    cov = np.array([[sigma_base ** 2 + eps ** 2 * sigma_f ** 2, eps * sigma_f ** 2], [eps * sigma_f ** 2, sigma_f ** 2]])
    return mean, cov


def _design(a, regime):
    a = np.asarray(a, float)
    return np.ones((len(a), 1)) if regime == 'K' else np.column_stack([np.ones(len(a)), a])


def _evidence_cov(s, cats, p: FuseParams):
    n = len(s)
    cats = np.asarray(cats)
    S = np.diag(np.asarray(s, float) ** 2) + p.tau_g ** 2 * np.ones((n, n))
    for c in np.unique(cats):
        idx = np.flatnonzero(cats == c)
        S[np.ix_(idx, idx)] += p.tau_cat ** 2
    return S


def _gls(A, m, S, mean0, cov0, F, z, r):
    """Posterior of theta given cues (A, m, S), prior (mean0, cov0) and focal evidence (F rows, z, r)."""
    Si = np.linalg.inv(S) if len(m) else np.zeros((0, 0))
    P = np.linalg.inv(cov0) + (A.T @ Si @ A if len(m) else 0)
    b = np.linalg.inv(cov0) @ mean0 + (A.T @ Si @ m if len(m) else 0)
    if len(z):
        P = P + (F.T / np.asarray(r) ** 2) @ F
        b = b + (F.T / np.asarray(r) ** 2) @ np.asarray(z)
    C = np.linalg.inv(P)
    return C @ b, C


def _cochran_p(m, s2, cats):
    """Heterogeneity of per-category medians (Cochran-type Q) -> p-value; needs >= 2 categories."""
    from scipy.stats import chi2
    cs = np.unique(cats)
    if len(cs) < 2:
        return 1.0
    mc = np.array([np.median(m[cats == c]) for c in cs])
    vc = np.array([np.mean(s2[cats == c]) / max(1, (cats == c).sum()) for c in cs])
    w = 1 / vc
    q = float((w * (mc - (w * mc).sum() / w.sum()) ** 2).sum())
    return float(1 - chi2.cdf(q, len(cs) - 1))


def fuse(cues, focal_cues, y_base, sigma_base, eps, regime='U', b_f=0.0, sigma_f=0.1, params: FuseParams = None, focal_spread=0.0):
    p = params or FuseParams()
    flags = []
    base = FuseResult(y_base, sigma_base, y_base, b_f if regime == 'U' else 0.0, 0.0, len(cues), 0, 0, 0.0, y_base, y_base, False, flags)
    if focal_spread > 0.25 and regime == 'U':
        sigma_f = max(sigma_f, focal_spread)
        flags.append('focal_conflict_widened')
    mean0, cov0 = prior_theta(y_base, sigma_base, eps, b_f, sigma_f, regime)
    F = np.array([[0.0, 1.0]] * len(focal_cues)) if (regime == 'U' and focal_cues) else np.zeros((0, 2))
    z = [c.z for c in focal_cues] if len(F) else []
    r = [c.r for c in focal_cues] if len(F) else []
    if not cues:
        flags.append('no_anchor')
        if len(F):   # focal evidence alone can still tighten t, but no scale cue exists: keep baseline decision (no metric-scale evidence)
            flags.append('focal_only_not_applied')
        return base
    # ---- initial centre: robust median of the cue values after removing the solver-bias contribution; multi-mode objects resolve to the nearest mode
    ell0 = float(mean0[0])
    m_pick, a_arr, s_arr, cats, ids = [], [], [], [], []
    d0 = float(mean0[1]) if regime == 'U' else 0.0
    singles = [c for c in cues if len(c.m_modes) == 1]
    ref = np.median([c.m_modes[0] - c.a * d0 for c in singles]) if singles else ell0
    for c in cues:
        k = int(np.argmin([abs(mv - c.a * d0 - ref) for mv in c.m_modes]))
        m_pick.append(c.m_modes[k]); a_arr.append(c.a); s_arr.append(c.s); cats.append(c.cat); ids.append(c.ident)
    m, a_arr, s_arr, cats = np.array(m_pick), np.array(a_arr), np.array(s_arr), np.array(cats)
    # ---- category cap on instance noise (n_eff,cat <= cap)
    s_eff = s_arr.copy()
    for c in np.unique(cats):
        idx = cats == c
        n = int(idx.sum())
        if n > p.cat_neff_cap:
            s_eff[idx] = s_arr[idx] * np.sqrt(n / p.cat_neff_cap)
    # ---- consensus screen around a robust centre
    centre = np.median(m - a_arr * d0)
    inl = np.abs(m - a_arr * d0 - centre) <= p.inlier_c * np.sqrt(s_eff ** 2 + p.tau_g ** 2)
    if not inl.any():
        flags.append('no_consistent_anchor')
        return base
    if inl.mean() < p.min_inlier_fraction:
        flags.append('low_inlier_fraction_refused')
        return base
    A_all = _design(a_arr, regime)
    # Student-t weights are computed against the CUES' OWN robust centre (solver bias fixed at its prior mean), not against the prior-influenced posterior: mutually consistent
    # cues that disagree with the baseline are not mistaken for outliers (that disagreement is handled by the explicit refusal rule below).
    y_c = m - a_arr * d0
    wts = np.ones(len(m))
    cen = float(np.median(y_c[inl]))
    for _ in range(15):
        wts[inl] = (p.nu + 1) / (p.nu + ((y_c[inl] - cen) / s_eff[inl]) ** 2)
        cen = float((wts[inl] * y_c[inl] / s_eff[inl] ** 2).sum() / (wts[inl] / s_eff[inl] ** 2).sum())
    s_it = s_eff[inl] / np.sqrt(np.clip(wts[inl], 1e-3, None))
    th, C = _gls(A_all[inl], m[inl], _evidence_cov(s_it, cats[inl], p), mean0, cov0, F, z, r)
    n_in = int(inl.sum())
    n_cat = int(len(np.unique(cats[inl])))
    ell_hat = float(th[0])
    delta_hat = float(th[1]) if regime == 'U' else 0.0
    c_vec = np.array([1.0, -eps]) if regime == 'U' else np.array([1.0])
    t_hat = float(c_vec @ th)
    var_t = float(c_vec @ C @ c_vec)
    sd_t = float(np.sqrt(max(var_t, 0.0)))
    # effective number of cue evidence relative to the mean instance variance
    Si = np.linalg.inv(_evidence_cov(s_eff[inl], cats[inl], p))
    n_eff = float(np.ones(n_in) @ Si @ np.ones(n_in) * np.mean(s_arr[inl] ** 2))        # relative to the ORIGINAL instance variance (the category cap inflates s_eff, so it lowers n_eff)
    # ---- refusal rules
    if n_cat >= 2 and _cochran_p(m[inl] - a_arr[inl] * d0, s_eff[inl] ** 2, cats[inl]) < p.cochran_p:
        flags.append('cross_category_inconsistent_refused')
        return _refuse(base, flags, t_hat, sd_t, ell_hat, delta_hat, n_eff, len(cues), n_in, n_cat)
    if abs(t_hat - y_base) > p.disagree_z * np.sqrt(var_t + sigma_base ** 2):
        flags.append('disagrees_with_baseline_refused')
        return _refuse(base, flags, t_hat, sd_t, ell_hat, delta_hat, n_eff, len(cues), n_in, n_cat)
    w = shrinkage_weight(var_t, sigma_base ** 2, p.full_trust_ratio * sigma_base ** 2)
    if w == 0.0:
        flags.append('no_precision_gain')
    a_star = t_hat - p.tilt_kappa * (var_t + p.tilt_pix_var)
    move = a_star - y_base
    cap = p.single_category_cap if n_cat < p.min_categories_for_large_move else None
    if cap is not None and abs(move) > cap:
        a_star = y_base + float(np.clip(move, -cap, cap))
        flags.append('single_category_capped')
    w = float(clamp01(w))
    y_final = float((1 - w) * y_base + w * a_star)
    return FuseResult(t_hat, sd_t, ell_hat, delta_hat, n_eff, len(cues), n_in, n_cat, w, y_final, float(a_star), w > 0, flags)


def _refuse(base, flags, t_hat, sd_t, ell_hat, delta_hat, n_eff, n_obj, n_in, n_cat):
    return FuseResult(t_hat, sd_t, ell_hat, delta_hat, n_eff, n_obj, n_in, n_cat, 0.0, base.y_final, base.y_final, False, flags)
