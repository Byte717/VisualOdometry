"""Training objectives (log = natural). All take sampled-pixel tensors; none reads ground truth at deployment.

e_i = log D_i - log g_i                                          log depth error at the sampled valid-GT pixels
L_metric = mean_i min(|e_i|, 2)                                  direct metric supervision (log-L1; the direction of AbsRel, robust to outliers)
L_rel    = sqrt(mean e^2 - (mean e)^2 + eps)                     relative structure: error that remains after removing the best global scale (scale-invariant log loss,
                                                                 Eigen et al. 2014; equals the spread of pixel pair log-ratios, since var(e) = mean_{ij}(e_i - e_j)^2 / 2)
L_distill = mean_l ||n_l - n_l^T||^2 / ||n_l^T||^2 + (1 - cos(cls, cls^T))   keeps the pretrained spatial/global representation (teacher = adapters off)
L_loc    = mean l(u)^2                                           the spatial field is a perturbation, not a new scale
L_pts    = mean_i ||s p_i + tau e_z - P_i|| / z_i                camera-aware: P_i = z_i (uv_i / f_true, 1) from the TRUE intrinsics; (s, tau) per-view scale and z-shift solved in
                                                                 closed form without gradient (MoGe's affine-invariant point-map loss)
L_cons   = mean_i |log D_crop(u_i) - log D_full(u_i)|             cross-view consistency of metric depth at identical physical pixels of an original and a centred/offset crop
"""
from __future__ import annotations

import torch


def metric_terms(logD, gt):
    e = logD - torch.log(gt)
    l_metric = e.abs().clamp(max=2.0).mean()
    l_rel = torch.sqrt((e * e).mean() - e.mean() ** 2 + 1e-6)
    return l_metric, l_rel, e


def distill(student_neck, teacher_neck, s_cls, t_cls):
    terms = []
    for a, b in zip(student_neck, teacher_neck):
        terms.append(((a - b) ** 2).mean() / (b ** 2).mean().clamp_min(1e-8))
    cos = 1 - torch.nn.functional.cosine_similarity(s_cls, t_cls, dim=-1).mean()
    return sum(terms) / len(terms) + cos


def points_loss(p, uv, gt, f_true):
    """p (N,3) predicted affine point map at GT pixels; uv (N,2); gt (N,); f_true float (MoGe focal convention)."""
    P = torch.cat([gt[:, None] * uv / f_true, gt[:, None]], 1)
    w = 1.0 / gt ** 2
    with torch.no_grad():
        pd, Pd = p.detach(), P
        a = (w * (pd ** 2).sum(1)).sum()
        b = (w * pd[:, 2]).sum()
        c = w.sum()
        r1 = (w * (pd * Pd).sum(1)).sum()
        r2 = (w * Pd[:, 2]).sum()
        det = (a * c - b * b).clamp_min(1e-12)
        s = (r1 * c - b * r2) / det
        tau = (a * r2 - b * r1) / det
    q = s * p
    q = torch.cat([q[:, :2], (q[:, 2] + tau)[:, None]], 1)
    return ((q - P).norm(dim=1) / gt).clamp(max=2.0).mean()


def consistency(logD_a, logD_b):
    return (logD_a - logD_b).abs().clamp(max=2.0).mean()
