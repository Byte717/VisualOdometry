"""Distributional residual log-scale heads and readouts.

y = log s* (oracle log scale, training target) is represented by
  * Gaussian N(mu, sigma^2)                                  (location + scale head),
  * a categorical distribution P_j over K bins with centres y_j (support chosen from TRAINING targets only),
  * regional mixtures: sum_c w_c softmax(l_c)  (reliability-weighted; cells are correlated, so no product of likelihoods),
  * attention-pooled distribution (learned aggregation of regional tokens into one categorical).
Readouts of a categorical P: mode, median, E[y], log E[e^y], tilted median (the AbsRel-optimal scale-only decision: argmin_s sum_j P_j |s e^{-y_j} - 1|
= weighted median of e^{y_j} with weights P_j e^{-y_j}) and a pixel-risk decision that convolves the scale uncertainty with an empirical
pixel-residual distribution estimated on training pixels.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import scale as S


def make_bins(y_train, K=41, lo_q=0.5, hi_q=99.5, pad=0.05):
    lo, hi = np.percentile(y_train, [lo_q, hi_q])
    lo, hi = lo - pad, hi + pad
    return np.linspace(lo, hi, K)


def bin_index(y, centres):
    return np.abs(y[:, None] - centres[None]).argmin(1)


def readouts(P, centres):
    """P (B,K) rows sum to 1. Returns dict of (B,) arrays."""
    P = np.asarray(P, np.float64)
    c = np.asarray(centres, np.float64)
    cdf = np.cumsum(P, 1)
    med = c[np.minimum((cdf < 0.5).sum(1), len(c) - 1)]
    w = P * np.exp(-c)[None]
    cw = np.cumsum(w, 1)
    tilted = np.log(np.exp(c)[np.minimum((cw < 0.5 * cw[:, -1:]).sum(1), len(c) - 1)])
    return {'mode': c[P.argmax(1)], 'median': med, 'mean_log': (P * c).sum(1), 'log_mean_exp': np.log((P * np.exp(c)).sum(1)), 'tilted_median': tilted}


def gaussian_to_bins(mu, sigma, centres):
    c = np.asarray(centres)
    d = c[1] - c[0]
    cdf = lambda x: 0.5 * (1 + torch.erf(torch.as_tensor(x) / math.sqrt(2)))
    edges = np.concatenate([[-np.inf], (c[:-1] + c[1:]) / 2, [np.inf]])
    z = (torch.as_tensor(edges)[None] - torch.as_tensor(mu)[:, None]) / torch.as_tensor(sigma)[:, None]
    F = cdf(z)
    return (F[:, 1:] - F[:, :-1]).clamp_min(1e-12).numpy()


def pixel_risk_decision(P, centres, eps, grid=None):
    """argmin_y sum_j P_j E_eps | exp(y - y_j - eps) - 1 | where eps are pooled training pixel log-residuals (log g - log(D0 e^{y*}) ), i.e. the
    scale decision when each pixel has independent residual geometry on top of the image-level scale uncertainty."""
    c = np.asarray(centres, np.float64)
    grid = np.linspace(c[0] - 0.1, c[-1] + 0.1, 241) if grid is None else grid
    eps = np.asarray(eps, np.float64)
    eps = eps[np.linspace(0, len(eps) - 1, 400).astype(int)] if len(eps) > 400 else eps
    # risk(y | y_j) tabulated on (grid x bins)
    tab = np.abs(np.exp(grid[:, None, None] - c[None, :, None] - eps[None, None, :]) - 1).mean(2)     # (G,K)
    risk = np.asarray(P, np.float64) @ tab.T                                                          # (B,G)
    return grid[risk.argmin(1)]


class CatHead(nn.Module):
    """Wraps a feature head producing K logits."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, geo, vis=None, tokens=None):
        return self.inner(geo, vis, tokens)


class MixtureHead(nn.Module):
    """Reliability-weighted regional mixture: cell logits l_c (B,R,K), reliability w_c; P = sum_c w_c softmax(l_c). Returns log P (B,K)."""

    def __init__(self, d_geo, d_tok, R, K, dim=64, drop=0.2):
        super().__init__()
        self.core = S.ReliabilityHead(d_geo, d_tok, R, dim=dim, drop=drop, n_out=K)

    def forward(self, geo, vis=None, tokens=None):
        v, w = self.core.cells(geo, tokens)
        P = (torch.softmax(v, -1) * w[..., None]).sum(1)
        self.last_w = w.detach()
        return torch.log(P.clamp_min(1e-9))


def fit_dist(make, kind, geo, vis, tokens, bin_target, y_star, tr_idx, va_idx, seed, epochs=120, lr=2e-3, wd=1e-2, bs=64, patience=20, label_smooth=0.0, centres=None):
    """Negative log-likelihood training. kind: 'cat' (head outputs logits (B,K)), 'mix' (head outputs log P), 'gauss' (head outputs (mu, log sigma))."""
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    best, state, bad, hist = float('inf'), None, 0, []
    c = torch.as_tensor(centres, dtype=torch.float32) if centres is not None else None

    def nll(idx):
        out = model(geo[idx], None if vis is None else vis[idx], None if tokens is None else tokens[idx])
        if kind == 'gauss':
            mu, ls = out[:, 0], out[:, 1].clamp(-5, 2)
            return (0.5 * ((y_star[idx] - mu) / ls.exp()) ** 2 + ls).mean()
        logp = torch.log_softmax(out, -1) if kind == 'cat' else out
        if label_smooth > 0:
            tgt = torch.softmax(-0.5 * ((c[None] - y_star[idx][:, None]) / label_smooth) ** 2, -1)
            return -(tgt * logp).sum(-1).mean()
        return -logp.gather(1, bin_target[idx][:, None]).mean()

    for ep in range(epochs):
        model.train()
        perm = torch.as_tensor(tr_idx)[torch.randperm(len(tr_idx), generator=g)]
        for i in range(0, len(perm), bs):
            l = nll(perm[i:i + bs])
            opt.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(nll(torch.as_tensor(va_idx)))
        hist.append({'epoch': ep, 'val_nll': vl})
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model, hist


def predict_P(model, kind, geo, vis, tokens, idx, centres):
    with torch.no_grad():
        idx = torch.as_tensor(idx)
        out = model(geo[idx], None if vis is None else vis[idx], None if tokens is None else tokens[idx])
        if kind == 'gauss':
            mu, ls = out[:, 0].numpy(), out[:, 1].clamp(-5, 2).exp().numpy()
            return gaussian_to_bins(mu, ls, centres), mu, ls
        P = torch.softmax(out, -1) if kind == 'cat' else out.exp()
        return P.numpy().astype(np.float64), None, None


def calibration(P, centres, y, levels=(0.5, 0.8, 0.9)):
    """Coverage of central credible intervals (from the binned CDF) and randomised PIT moments."""
    c = np.asarray(centres)
    cdf = np.cumsum(P, 1)
    out = {}
    for lv in levels:
        lo = c[np.minimum((cdf < (1 - lv) / 2).sum(1), len(c) - 1)]
        hi = c[np.minimum((cdf < 1 - (1 - lv) / 2).sum(1), len(c) - 1)]
        out[f'coverage_{int(lv * 100)}'] = float(np.mean((y >= lo - 1e-9) & (y <= hi + 1e-9)))
        out[f'width_{int(lv * 100)}'] = float(np.mean(hi - lo))
    return out
