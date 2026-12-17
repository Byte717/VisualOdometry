"""V6 metric-scale recovery heads on cached evidence (torch, CPU float32, seeded).

Notation. For view v, D0_v(u) is the base metric depth of the (possibly corrected-camera) foundation at pixel u, g_v(u) the ground truth,
y = log s the residual log scale, D = D0 exp(y). The pixel AbsRel of a view is A_v(y) = mean_u |D0_v(u) e^y - g_v(u)| / g_v(u), convex piecewise
linear in e^y, minimised at the weighted median y* (oracle.best_scale).  Heads map DEPLOYABLE evidence x_v (geometry statistics, camera
estimate, frozen visual features) to y_hat_v; training losses use the cached pixels (metric-consistent) with an auxiliary |y_hat - y*| term.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from . import cachedata as cd

GEO_KEYS = ['shift_u', 'valid_frac', 'mask_mean', 'z_nonpos_frac', 'logD_mean', 'logD_std']


def geometry_features(co, log_f=None, known=False):
    """Deployable geometry/camera statistics (no ground truth, no GT mask): (V,k) float64.
    log_f: the focal (log, MoGe convention) used to build the base depth; default the solver's own (unknown camera)."""
    log_f = co.log_f_u if log_f is None else np.asarray(log_f)
    cols = [log_f, log_f - co.log_f_u, np.log(co.scalar('metric_scale').clip(1e-3)), np.full(len(co), 1.0 if known else 0.0),
            np.log(co.hw_fed[:, 1] / co.hw_fed[:, 0])]
    cols += [co.scalar(k) for k in GEO_KEYS]
    q = np.array([s['logD_q'] for s in co.scal])
    cols += [q[:, i] for i in range(5)]
    return np.stack(cols, 1)


def pixel_loss(logD, gt, y):
    """Mean over views of per-view AbsRel at the stored pixels (torch). logD, gt: (B,N) with NaN pads, y: (B,)."""
    ok = torch.isfinite(logD) & torch.isfinite(gt)
    p = torch.exp(torch.where(ok, logD, torch.zeros_like(logD)) + y[:, None])
    g = torch.where(ok, gt, torch.ones_like(gt))
    r = ((p - g).abs() / g) * ok
    return (r.sum(1) / ok.sum(1).clamp_min(1)).mean()


class MLP(nn.Module):
    def __init__(self, d_in, hidden=128, d_out=1, drop=0.1, layers=2):
        super().__init__()
        mods, d = [], d_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop)]
            d = hidden
        mods += [nn.Linear(d, d_out)]
        self.net = nn.Sequential(*mods)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)      # identity start: y_hat = 0 (alpha = 0 reproduces the baseline)

    def forward(self, x):
        return self.net(x)


class GlobalHead(nn.Module):
    """geometry + pooled visual features -> y_hat (location) and optional log-sigma / bin logits."""

    def __init__(self, d_geo, d_vis, hidden=128, out=1, drop=0.2):
        super().__init__()
        self.vis = nn.Sequential(nn.LayerNorm(d_vis), nn.Dropout(drop), nn.Linear(d_vis, hidden), nn.GELU()) if d_vis else None
        self.geo = nn.Sequential(nn.LayerNorm(d_geo), nn.Linear(d_geo, hidden), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden * (2 if d_vis else 1), hidden), nn.GELU(), nn.Linear(hidden, out))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, geo, vis=None, tokens=None):
        h = [self.geo(geo)]
        if self.vis is not None:
            h.append(self.vis(vis))
        return self.out(torch.cat(h, -1))


class AttnPoolHead(nn.Module):
    """Learned attention pooling over R regional tokens (positional embedding per grid cell), query from the geometry vector."""

    def __init__(self, d_geo, d_tok, R, dim=64, hidden=128, out=1, drop=0.2, heads=4):
        super().__init__()
        self.tok = nn.Sequential(nn.LayerNorm(d_tok), nn.Dropout(drop), nn.Linear(d_tok, dim))
        self.pos = nn.Parameter(torch.zeros(1, R, dim))
        self.geo = nn.Sequential(nn.LayerNorm(d_geo), nn.Linear(d_geo, dim), nn.GELU())
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.0)
        self.out = nn.Sequential(nn.Linear(2 * dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, out))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, geo, vis=None, tokens=None):
        q = self.geo(geo)
        t = self.tok(tokens) + self.pos
        pooled, w = self.attn(q[:, None], t, t)
        self.last_attn = w.detach()
        return self.out(torch.cat([q, pooled[:, 0]], -1))


class ReliabilityHead(nn.Module):
    """Regional deterministic evidence with reliability weighting: every cell proposes a value v_c and a reliability logit r_c (both from the
    cell's token and the geometry vector); y_hat = sum_c softmax(r)_c v_c. Not a product of per-cell likelihoods (cells are correlated)."""

    def __init__(self, d_geo, d_tok, R, dim=64, drop=0.2, n_out=1):
        super().__init__()
        self.tok = nn.Sequential(nn.LayerNorm(d_tok), nn.Dropout(drop), nn.Linear(d_tok, dim), nn.GELU())
        self.geo = nn.Sequential(nn.LayerNorm(d_geo), nn.Linear(d_geo, dim), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, R, dim))
        self.val = nn.Linear(2 * dim, n_out)
        self.rel = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.val.weight); nn.init.zeros_(self.val.bias)
        self.n_out = n_out

    def cells(self, geo, tokens):
        h = torch.cat([self.tok(tokens) + self.pos, self.geo(geo)[:, None].expand(-1, tokens.shape[1], -1)], -1)
        return self.val(h), torch.softmax(self.rel(h)[..., 0], -1)           # (B,R,n_out), (B,R)

    def forward(self, geo, vis=None, tokens=None):
        v, w = self.cells(geo, tokens)
        self.last_w = w.detach()
        return (v * w[..., None]).sum(1)


def fit_head(make, geo, vis, tokens, logD, gt, y_star, tr_idx, va_idx, seed, epochs=120, lr=2e-3, wd=1e-2, aux=1.0, bs=64, patience=20, loss='pixel'):
    """Train a location head with the metric-consistent pixel AbsRel loss (+ aux * |y_hat - y*|). Early stopping on the held-out views.
    Returns (model, history). Inputs are float32 tensors; geo should be standardised by the caller."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist, bad = float('inf'), None, [], 0
    g = torch.Generator().manual_seed(seed)

    def call(m, idx):
        return m(geo[idx], None if vis is None else vis[idx], None if tokens is None else tokens[idx])[:, 0]

    for ep in range(epochs):
        model.train()
        perm = torch.as_tensor(tr_idx)[torch.randperm(len(tr_idx), generator=g)]
        tl = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            yh = call(model, idx)
            l = pixel_loss(logD[idx], gt[idx], yh) + aux * (yh - y_star[idx]).abs().mean() * 0.1
            opt.zero_grad(); l.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += float(l) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(pixel_loss(logD[va_idx], gt[va_idx], call(model, torch.as_tensor(va_idx))))
        hist.append({'epoch': ep, 'train': tl / len(tr_idx), 'val': vl, 'grad_norm': float(gn)})
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def predict(model, geo, vis, tokens, idx):
    with torch.no_grad():
        idx = torch.as_tensor(idx)
        return model(geo[idx], None if vis is None else vis[idx], None if tokens is None else tokens[idx])[:, 0].numpy()


def standardise(train_X, *others):
    mu, sd = train_X.mean(0), train_X.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return [(x - mu) / sd for x in (train_X,) + others]


# ----------------------------------------------------------------------------------------------------------------------
# optional spatial residual: D = D0 exp(delta + C(u)), C bilinear on the (R, Cc) regional grid, cell-mean centred
# ----------------------------------------------------------------------------------------------------------------------
def grid_interp_matrix(yx, rows, cols):
    """Bilinear interpolation weights (B,N,rows*cols) of cell-centre values at normalised pixel coordinates yx (B,N,2), borders clamped.
    Cell (r,c) centre = ((r+.5)/rows, (c+.5)/cols), matching adaptive_avg_pool2d cells."""
    gy = (yx[..., 0] * rows - 0.5).clamp(0, rows - 1)
    gx = (yx[..., 1] * cols - 0.5).clamp(0, cols - 1)
    y0, x0 = gy.floor().clamp(max=rows - 2), gx.floor().clamp(max=cols - 2)
    fy, fx = gy - y0, gx - x0
    B, N = gy.shape
    W = torch.zeros(B, N, rows * cols)
    y0, x0 = y0.long(), x0.long()
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            idx = (y0 + dy) * cols + (x0 + dx)
            W.scatter_add_(2, idx[..., None], (wy * wx)[..., None])
    return W


class SpatialHead(nn.Module):
    """global log-scale (pooled evidence) + per-cell offsets from each cell's token (shared weights, learned cell embedding), identity-initialised."""

    def __init__(self, d_geo, d_vis, d_tok, R, dim=64, hidden=128, drop=0.2, max_offset=0.25):
        super().__init__()
        self.glob = GlobalHead(d_geo, d_vis, hidden=hidden, out=1, drop=drop)
        self.tok = nn.Sequential(nn.LayerNorm(d_tok), nn.Dropout(drop), nn.Linear(d_tok, dim), nn.GELU())
        self.geo = nn.Sequential(nn.LayerNorm(d_geo), nn.Linear(d_geo, dim), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, R, dim))
        self.off = nn.Linear(2 * dim, 1)
        nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)
        self.max_offset = max_offset

    def forward(self, geo, vis, tokens):
        y = self.glob(geo, vis)[:, 0]
        h = torch.cat([self.tok(tokens) + self.pos, self.geo(geo)[:, None].expand(-1, tokens.shape[1], -1)], -1)
        c = self.max_offset * torch.tanh(self.off(h)[..., 0] / self.max_offset)
        c = c - c.mean(1, keepdim=True)                      # centring convention: zero mean over cells, so delta is the only global term
        return y, c
