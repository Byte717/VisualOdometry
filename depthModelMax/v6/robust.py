"""Session-2 domain-robust scale heads on cached features. Formulation unchanged: D6 = D0 exp(y_hat), pixel-AbsRel loss + 0.1*|y_hat - y*| auxiliary (as session 1).
Strategies: R0 ERM, R1 scene-balanced, R2 dataset-balanced, R3 family-balanced (loss weights w_i ~ 1/n_group(i)), R4 group-DRO-style
  L = mean_j l_j + lam * max_j l_j  over training families (optionally l_j normalised by the family's train-only foundation AbsRel), R5 episodic (first-order-free MLDG:
  meta-train on all-but-one family, meta-test the one-step-adapted weights on the held-out training family). Only training-partition statistics enter any weight.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import cachedata as cd

GEO = ['log_f', 'dlog_f', 'log_scale', 'known', 'log_aspect', 'shift', 'valid_frac', 'mask_mean', 'nonpos', 'logD_mean', 'logD_std', 'q05', 'q25', 'q50', 'q75', 'q95']
IX = {n: i for i, n in enumerate(GEO)}


def view_loss(logD, gt, y):
    """(B,) per-view pixel AbsRel of exp(logD + y)."""
    ok = torch.isfinite(logD) & torch.isfinite(gt)
    p = torch.exp(torch.where(ok, logD, torch.zeros_like(logD)) + y[:, None])
    g = torch.where(ok, gt, torch.ones_like(gt))
    return (((p - g).abs() / g) * ok).sum(1) / ok.sum(1).clamp_min(1)


def feature_sets(G, P, spec):
    """Raw (unstandardised) feature blocks for ablation `spec` (A..G variants). G (V,16) geometry, P (V,dp) pooled. Returns (Gx or None, Px or None)."""
    g = lambda *names: G[:, [IX[n] for n in names]]
    if spec in ('A', 'geo'):
        return G, None
    if spec in ('B', 'pooled'):
        return None, P
    if spec in ('C', 'geo+pooled'):
        return G, P
    if spec in ('D', 'camera'):
        return g('log_f', 'dlog_f', 'log_aspect', 'known'), None
    if spec in ('E', 'nofocal'):
        keep = [n for n in GEO if n not in ('log_f', 'dlog_f')]
        return g(*keep), P
    if spec in ('F', 'physnorm'):
        Gf = G.copy()
        for n in ('logD_mean', 'q05', 'q25', 'q50', 'q75', 'q95', 'log_scale'):
            Gf[:, IX[n]] = G[:, IX[n]] - G[:, IX['log_f']]               # depth (and the model's metric scale) in units of the focal length
        return Gf, P
    if spec == 'ITR_V1':                 # ITR-03 V1: remove camera identifier channels
        keep = [n for n in GEO if n not in ('log_f', 'dlog_f', 'known', 'log_aspect')]
        return g(*keep), P
    if spec == 'ITR_V2':                 # ITR-03 V2: V1 with centred depth statistics + one focal-normalised absolute channel q50 - log f
        cols = [g('shift', 'valid_frac', 'mask_mean', 'nonpos', 'logD_std')]
        q50 = G[:, IX['q50']]
        cols += [(G[:, IX[n]] - q50)[:, None] for n in ('q05', 'q25', 'q75', 'q95')]
        cols += [(q50 - G[:, IX['log_f']])[:, None]]
        return np.concatenate(cols, 1), P
    if spec == 'G1_l2pca':
        Pn = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-6)
        return G, Pn
    if spec == 'G2_robust':
        return G, P
    raise ValueError(spec)


def fit_scalers(X, fit, kind='z'):
    mu, sd = X[fit].mean(0), X[fit].std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    if kind == 'robust':
        mu = np.median(X[fit], 0)
        q = np.percentile(X[fit], [25, 75], 0)
        sd = np.where((q[1] - q[0]) < 1e-8, 1.0, (q[1] - q[0]) / 1.349)
    return mu, sd


def apply_scaler(X, mu, sd, clip=None):
    Z = (X - mu) / sd
    return np.clip(Z, -clip, clip) if clip else Z


class Head(nn.Module):
    """GlobalHead (session 1) with optional branches: geometry branch LayerNorm-Linear-GELU, visual branch LayerNorm-Dropout-Linear-GELU, shared output MLP."""

    def __init__(self, d_geo, d_vis, hidden=128, drop=0.2):
        super().__init__()
        self.geo = nn.Sequential(nn.LayerNorm(d_geo), nn.Linear(d_geo, hidden), nn.GELU()) if d_geo else None
        self.vis = nn.Sequential(nn.LayerNorm(d_vis), nn.Dropout(drop), nn.Linear(d_vis, hidden), nn.GELU()) if d_vis else None
        self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden * ((d_geo > 0) + (d_vis > 0)), hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, geo, vis):
        h = []
        if self.geo is not None:
            h.append(self.geo(geo))
        if self.vis is not None:
            h.append(self.vis(vis))
        return self.out(torch.cat(h, -1))[:, 0]


def fit(Zg, Zp, logD, gt, ystar, fit_idx, val_idx, seed, strategy='R0', fam=None, dset=None, scene=None, base_fam=None, lam=1.0, hidden=128, epochs=120, lr=2e-3,
        wd=1e-2, bs=64, patience=20, aux=0.1, meta_alpha=0.02, unit=None, lam_b=1e-2, paired=None):
    """Train a Head. Zg/Zp: float32 tensors (or None). fam/dset/scene: integer arrays over ALL views. base_fam: dict family -> train-only foundation AbsRel (R4n).
    Returns (model, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_geo = 0 if Zg is None else Zg.shape[1]
    d_vis = 0 if Zp is None else Zp.shape[1]
    model = Head(d_geo, d_vis, hidden)
    b_raw, nk = None, None
    if unit is not None:                        # ITR-02: nuisance offsets, identifiable by the weighted zero-mean constraint sum_k n_k b_k = 0; deployment head = h(x) only
        n_units = int(unit.max()) + 1
        b_raw = nn.Parameter(torch.zeros(n_units))
        nk = torch.as_tensor(np.bincount(unit[np.asarray(fit_idx)], minlength=n_units), dtype=torch.float32)
    opt = torch.optim.AdamW(list(model.parameters()) + ([b_raw] if b_raw is not None else []), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    fit_idx, val_idx = np.asarray(fit_idx), np.asarray(val_idx)
    ystar_t = ystar if torch.is_tensor(ystar) else torch.as_tensor(ystar)

    def fwd(idx, m=model):
        idx = torch.as_tensor(idx)
        return m(None if Zg is None else Zg[idx], None if Zp is None else Zp[idx])

    def per_view(idx, y):
        idx = torch.as_tensor(idx)
        return view_loss(logD[idx], gt[idx], y) + aux * (y - ystar_t[idx]).abs()

    def counts(arr, idxs):
        u, c = np.unique(arr[idxs], return_counts=True)
        return dict(zip(u, c))
    w_all = None
    if strategy in ('R1', 'R2', 'R3'):
        arr = {'R1': scene, 'R2': dset, 'R3': fam}[strategy]
        cnt = counts(arr, fit_idx)
        w_all = np.zeros(len(logD))
        for i in np.concatenate([fit_idx, val_idx]):
            w_all[i] = 1.0 / cnt.get(arr[i], 1e9) if arr[i] in cnt else 0.0
        w_all = w_all / w_all[fit_idx].mean()
    fams = np.unique(fam[fit_idx]) if fam is not None else None
    by_fam = {f: fit_idx[fam[fit_idx] == f] for f in fams} if fams is not None else None
    bnorm = None if base_fam is None else {f: float(base_fam[f]) for f in fams}

    def val_loss():
        model.eval()
        with torch.no_grad():
            l = per_view(val_idx, fwd(val_idx)).numpy()
        if strategy in ('R1', 'R2', 'R3'):
            w = w_all[val_idx]
            return float((w * l).sum() / max(w.sum(), 1e-9)) if w.sum() > 0 else float(l.mean())
        if strategy in ('R4', 'R4n', 'R5'):
            fv = fam[val_idx]
            per = [l[fv == f].mean() / (bnorm[f] if (strategy == 'R4n' and f in bnorm) else 1.0) for f in np.unique(fv)]
            return float(np.mean(per))
        return float(l.mean())

    best, best_state, hist, bad = float('inf'), None, [], 0
    n_steps = int(np.ceil(len(fit_idx) / bs))
    for ep in range(epochs):
        model.train()
        tl = 0.0
        perm = rng.permutation(fit_idx)
        for s in range(n_steps):
            if strategy in ('R0', 'R1', 'R2', 'R3'):
                idx = perm[s * bs:(s + 1) * bs]
                if len(idx) == 0:
                    continue
                if b_raw is not None:
                    b_c = b_raw - (nk * b_raw).sum() / nk.sum()
                    l = per_view(idx, fwd(idx) + b_c[torch.as_tensor(unit[idx])])
                else:
                    l = per_view(idx, fwd(idx))
                if strategy == 'R0':
                    loss = l.mean() + (lam_b * (b_c ** 2).mean() if b_raw is not None else 0.0)
                    if paired is not None:           # ITR-04b: paired crop-consistency term; crops never enter the pixel loss
                        Zgc, Zpc, dyv, pm, lamp = paired
                        sel = idx[pm[idx]]
                        if len(sel):
                            ts = torch.as_tensor(sel)
                            yo = fwd(sel)
                            yc = model(None if Zgc is None else Zgc[ts], None if Zpc is None else Zpc[ts])
                            loss = loss + lamp * (yc - yo - torch.as_tensor(dyv[sel], dtype=torch.float32)).abs().mean()
                else:
                    w = torch.as_tensor(w_all[idx], dtype=torch.float32)
                    loss = (w * l).sum() / w.sum()
            elif strategy in ('R4', 'R4n'):
                m = int(np.ceil(bs / len(fams)))
                idx_f = {f: rng.choice(by_fam[f], m) for f in fams}
                ls = []
                for f in fams:
                    lf = per_view(idx_f[f], fwd(idx_f[f])).mean()
                    ls.append(lf / bnorm[f] if strategy == 'R4n' else lf)
                ls = torch.stack(ls)
                loss = ls.mean() + lam * ls.max()
            elif strategy == 'R5':
                held = rng.choice(fams)
                tr_f = [f for f in fams if f != held]
                m = int(np.ceil(bs / len(tr_f)))
                i_tr = np.concatenate([rng.choice(by_fam[f], m) for f in tr_f])
                i_te = rng.choice(by_fam[held], bs // 2)
                l_tr = per_view(i_tr, fwd(i_tr)).mean()
                grads = torch.autograd.grad(l_tr, list(model.parameters()), create_graph=True)
                params = {k: p - meta_alpha * g for (k, p), g in zip(model.named_parameters(), grads)}
                idx_t = torch.as_tensor(i_te)
                y_te = torch.func.functional_call(model, params, (None if Zg is None else Zg[idx_t], None if Zp is None else Zp[idx_t]))
                loss = l_tr + (view_loss(logD[idx_t], gt[idx_t], y_te) + aux * (y_te - ystar_t[idx_t]).abs()).mean()
            else:
                raise ValueError(strategy)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tl += float(loss)
        sched.step()
        vl = val_loss()
        hist.append({'epoch': ep, 'train': tl / n_steps, 'val': vl})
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


def predict(model, Zg, Zp, idx=None):
    with torch.no_grad():
        n = (Zg if Zg is not None else Zp).shape[0]
        idx = torch.arange(n) if idx is None else torch.as_tensor(idx)
        return model(None if Zg is None else Zg[idx], None if Zp is None else Zp[idx]).numpy()


# ------------------------------------------------------------------------------------------------------------------ evaluation
def cluster_boot(ar_b, ar_m, fam, gkey, mask, n=1000, seed=0, adequate_min=20):
    """Per-family and aggregate paired scene-cluster bootstrap of the relative change AbsRel_model/AbsRel_base - 1 on `mask` views."""
    rng = np.random.default_rng(seed)
    fams = [f for f in np.unique(fam[mask])]
    cl = {}
    for f in fams:
        idx = np.nonzero(mask & (fam == f))[0]
        cl[f] = [idx[gkey[idx] == g] for g in np.unique(gkey[idx])]
    rows, samp = {}, {f: [] for f in fams}
    for _ in range(n):
        for f in fams:
            c = cl[f]
            ids = np.concatenate([c[k] for k in rng.integers(0, len(c), len(c))])
            samp[f].append(ar_m[ids].mean() / ar_b[ids].mean() - 1)
    for f in fams:
        idx = np.concatenate(cl[f])
        r = ar_m[idx].mean() / ar_b[idx].mean() - 1
        lo, hi = np.percentile(samp[f], [2.5, 97.5])
        rows[f] = {'family': f, 'n_views': int(len(idx)), 'n_groups': len(cl[f]), 'base': float(ar_b[idx].mean()), 'model': float(ar_m[idx].mean()), 'rel': float(r),
                   'ci_lo': float(lo), 'ci_hi': float(hi), 'frac_improved': float(np.mean(ar_m[idx] < ar_b[idx])), 'adequate': len(cl[f]) >= adequate_min, '_samp': np.array(samp[f])}
    ad = [f for f in fams if rows[f]['adequate']]
    agg = {}
    for tag, fs in (('adequate', ad), ('all', fams)):
        if not fs:
            continue
        pt = float(np.exp(np.mean([np.log1p(rows[f]['rel']) for f in fs])) - 1)
        bs = np.exp(np.mean([np.log1p(np.array(samp[f])) for f in fs], 0)) - 1
        agg[tag] = {'rel': pt, 'ci_lo': float(np.percentile(bs, 2.5)), 'ci_hi': float(np.percentile(bs, 97.5)), 'n_families': len(fs)}
    return rows, agg


# ------------------------------------------------------------------------------------------------------------------ shared helpers
def geom(co, regime):
    from . import scale as S
    known = regime == 'K'
    return S.geometry_features(co, log_f=(co.log_f_true if known else None), known=known)


def pooled_of(co):
    return np.concatenate([co.enc_cls, co.enc_mean], 1)


def logD_of(co, regime):
    return co.logD_u if regime == 'U' else co.logD_k


def apply_v6_checkpoint(co, blob, regime):
    """Unchanged session-1 head (3-seed log-scale mean, train-only standardisation and clip bounds stored in the checkpoint) on cached features of any cohort."""
    from . import scale as S
    h = blob[regime]
    G, P = geom(co, regime), pooled_of(co)
    zg = torch.from_numpy(((G - np.array(h['geo_mu'])) / np.array(h['geo_sd'])).astype(np.float32))
    zp = torch.from_numpy(((P - np.array(h['vis_mu'])) / np.array(h['vis_sd'])).astype(np.float32))
    ys = []
    for st in h['states']:
        m = S.GlobalHead(h['config']['d_geo'], h['config']['d_vis'], hidden=h['config']['hidden'])
        m.load_state_dict(st); m.eval()
        with torch.no_grad():
            ys.append(m(zg, zp)[:, 0].numpy())
    return np.clip(np.mean(ys, 0), h['y_lo'], h['y_hi'])


def best_constant(logD, gt, mask):
    cs = np.linspace(-0.4, 0.6, 201)
    return float(cs[int(np.argmin([np.nanmean(cd.absrel_rows(logD[mask], gt[mask], c)) for c in cs]))])


def aggregate_rows(rows, adequate_min=20):
    """Aggregate per-family rows (possibly from different folds, each with its bootstrap samples) -> geometric-mean relative change with bootstrap CI + gate quantities."""
    out = {}
    for tag, fs in (('adequate', [f for f, r in rows.items() if r['n_groups'] >= adequate_min]), ('all', list(rows))):
        if not fs:
            continue
        pt = float(np.exp(np.mean([np.log1p(rows[f]['rel']) for f in fs])) - 1)
        bs = np.exp(np.mean([np.log1p(rows[f]['_samp']) for f in fs], 0)) - 1
        rel = np.array([rows[f]['rel'] for f in fs])
        out[tag] = {'rel': pt, 'ci_lo': float(np.percentile(bs, 2.5)), 'ci_hi': float(np.percentile(bs, 97.5)), 'n_families': len(fs), 'frac_families_improved': float(np.mean(rel < 0)),
                    'worst_family': fs[int(np.argmax(rel))], 'worst_rel': float(rel.max()), 'n_regress_gt5pct': int((rel > 0.05).sum()),
                    'n_noninferior_ci_lt5pct': int(sum(rows[f]['ci_hi'] < 0.05 for f in fs))}
    return out
