"""E021 — does MoGe-2's projection-and-SUM of tapped ViT layers discard geometric information? (preregistered in
RESEARCH_JOURNAL.md, session 2).  Frozen MoGe-2 ViT-B; linear ridge probes on token cells; scene-held-out folds.

Targets per 14x14 token cell (fed image short side 384, cell = image region of one token):
  t_rel  : median log GT depth in the cell minus the image's mean over cells          (relative geometry, scale-free)
  t_norm : mean GT surface normal of the cell (from GT depth + K), camera-facing         (dense-GT domains only)
  t_edge : 1 if the cell's GT log-depth range > 0.1 (depth discontinuity), else 0
Feature sets: 'sum' (MoGe-2's actual neck input), 'cat_tapped' {5, 11}, 'cat4' {2, 5, 8, 11}, 'rp768' = fixed random
Gaussian projection of standardised cat4 to 768 dims (width control), plus single layers for reference.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402

OUT = ROOT / 'research_reset' / 'experiments' / 'E021_layer_probe'
DENSE = ('nyu', 'diode_indoor', 'diode_outdoor', 'eth3d')
CELLS_PER_IMAGE = 400


def gt_normals(depth, valid, K):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    X = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    dx = X[:, 2:] - X[:, :-2]; dy = X[2:] - X[:-2]
    n = np.cross(dx[1:-1], dy[:, 1:-1])
    ok = valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1] & valid[1:-1, 1:-1]
    nn_ = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nn_, 1e-12)
    n = np.where((n * X[1:-1, 1:-1]).sum(-1, keepdims=True) > 0, -n, n)          # orient toward the camera
    N = np.zeros((h, w, 3)); V = np.zeros((h, w), bool)
    N[1:-1, 1:-1] = n; V[1:-1, 1:-1] = ok & (nn_[..., 0] > 0)
    return N, V


def extract(device):
    model, info = MA.load_moge2('moge2_vitb', device, verify=True)
    cohort = DI.V5Cohort(exclude_locked=True)
    rng = np.random.default_rng(0)
    feats = {k: [] for k in ('sum', 'l2', 'l5', 'l8', 'l11')}
    tg = {'rel': [], 'norm': [], 'norm_ok': [], 'edge': [], 'img': [], 'domain': [], 'scene': []}
    for n, (domain, idx, scene) in enumerate(cohort.index()):
        s = cohort.load(domain, idx)
        f = DI.resize_short_side(s, 384)
        img = torch.from_numpy(f.rgb).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.no_grad():
            e = MA.encode_layers(model, img, 1200, layers=[2, 8])
        bh, bw = e['base_h'], e['base_w']
        H, W = f.hw
        ld = np.where(f.valid, np.log(np.maximum(f.depth, 1e-6)), np.nan)
        N, NV = gt_normals(f.depth.astype(np.float64), f.valid, f.K) if domain in DENSE else (None, None)
        rows = []
        for i in range(bh):
            for j in range(bw):
                r0, r1 = int(i * H / bh), int((i + 1) * H / bh); c0, c1 = int(j * W / bw), int((j + 1) * W / bw)
                cell = ld[r0:r1, c0:c1]
                if np.isfinite(cell).mean() < 0.5:
                    continue
                med = float(np.nanmedian(cell)); rngv = float(np.nanmax(cell) - np.nanmin(cell))
                nm, nok = np.zeros(3), False
                if N is not None and NV[r0:r1, c0:c1].mean() >= 0.5:
                    m = N[r0:r1, c0:c1][NV[r0:r1, c0:c1]].mean(0); nm = m / max(np.linalg.norm(m), 1e-9); nok = True
                rows.append((i, j, med, rngv, nm, nok))
        if not rows:
            continue
        pick = rng.choice(len(rows), min(CELLS_PER_IMAGE, len(rows)), replace=False)
        rows = [rows[p] for p in pick]
        meds = np.array([r[2] for r in rows])
        ii = torch.tensor([r[0] for r in rows]); jj = torch.tensor([r[1] for r in rows])
        feats['sum'].append(e['features'][0, :, ii, jj].T.cpu().half().numpy())
        for l in (2, 5, 8, 11):
            feats[f'l{l}'].append(e['layers'][l][0, :, ii, jj].T.cpu().half().numpy())
        tg['rel'].append(meds - meds.mean()); tg['edge'].append(np.array([r[3] > 0.1 for r in rows]))
        tg['norm'].append(np.stack([r[4] for r in rows])); tg['norm_ok'].append(np.array([r[5] for r in rows]))
        tg['img'].append(np.full(len(rows), n)); tg['domain'] += [domain] * len(rows); tg['scene'] += [scene] * len(rows)
    out = {k: np.concatenate(v) for k, v in feats.items()}
    out.update({k: (np.concatenate(v) if k not in ('domain', 'scene') else np.array(v)) for k, v in tg.items()})
    return out, info


def ridge_fit(X, Y, lam_rel=1e-2):
    d = X.shape[1]
    A = X.T @ X
    lam = lam_rel * np.trace(A) / d
    return np.linalg.solve(A + lam * np.eye(d), X.T @ Y)


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg))


def main(argc: int, *argv: str) -> int:
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT.mkdir(parents=True, exist_ok=True)
    D, info = extract(device)
    scenes = D['scene']; doms = D['domain']
    # scene5 folds over images' scenes, stratified by domain (same rule as the E012 screen)
    keys = sorted(set(zip(doms, scenes)))
    fold_of = dict(zip(keys, DI.group_kfold([k[1] for k in keys], 5, 'research_reset_scene5', strata=[k[0] for k in keys])))
    fold = np.array([fold_of[(d, s)] for d, s in zip(doms, scenes)])
    cat4 = np.concatenate([D['l2'], D['l5'], D['l8'], D['l11']], 1).astype(np.float32)
    sets = {'sum': D['sum'].astype(np.float32), 'l11': D['l11'].astype(np.float32), 'cat_tapped': np.concatenate([D['l5'], D['l11']], 1).astype(np.float32),
            'cat4': cat4}
    rp = np.random.default_rng(1).standard_normal((cat4.shape[1], 768)).astype(np.float32) / math.sqrt(cat4.shape[1])
    res = {}
    for name in list(sets) + ['rp768']:
        pred_rel = np.zeros(len(fold)); pred_norm = np.zeros((len(fold), 3)); pred_edge = np.zeros(len(fold))
        for f in range(5):
            tr, te = fold != f, fold == f
            X = sets['cat4'] if name == 'rp768' else sets[name]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xs = (X - mu) / sd
            if name == 'rp768':
                Xs = Xs @ rp
            Xs = np.c_[Xs, np.ones(len(Xs))]
            Y = np.c_[D['rel'], D['norm'], D['edge'].astype(float)]
            wm = tr & D['norm_ok']
            B = ridge_fit(Xs[tr], Y[tr][:, [0, 4]])
            Bn = ridge_fit(Xs[wm], Y[wm][:, 1:4])
            pr = Xs[te] @ B
            pred_rel[te] = pr[:, 0]; pred_edge[te] = pr[:, 1]; pred_norm[te] = Xs[te] @ Bn
        # per-image demeaning of relative-depth predictions (target is per-image demeaned)
        for im in np.unique(D['img']):
            k = D['img'] == im
            pred_rel[k] -= pred_rel[k].mean()
        r2 = 1 - np.mean((pred_rel - D['rel']) ** 2) / np.mean(D['rel'] ** 2)
        ok = D['norm_ok']
        pn = pred_norm[ok] / np.maximum(np.linalg.norm(pred_norm[ok], axis=1, keepdims=True), 1e-9)
        ang = np.degrees(np.arccos(np.clip((pn * D['norm'][ok]).sum(1), -1, 1)))
        per_dom = {d: float(1 - np.mean((pred_rel[doms == d] - D['rel'][doms == d]) ** 2) / np.mean(D['rel'][doms == d] ** 2)) for d in sorted(set(doms))}
        res[name] = {'dims': int(sets['cat4'].shape[1] if name == 'cat4' else (768 if name == 'rp768' else sets[name].shape[1])),
                     'r2_rel_logdepth': float(r2), 'normal_mean_angle_deg': float(ang.mean()), 'normal_median_angle_deg': float(np.median(ang)),
                     'edge_auc': auc(pred_edge, D['edge'].astype(bool)), 'r2_rel_per_domain': per_dom}
    res['_meta'] = {'cells': int(len(fold)), 'normal_cells': int(D['norm_ok'].sum()), 'edge_rate': float(D['edge'].mean()),
                    'model_sha256': info['sha256'], 'tokens': 1200, 'cells_per_image_max': CELLS_PER_IMAGE}
    s, c4, rp_ = res['sum'], res['cat4'], res['rp768']
    gain_r2 = c4['r2_rel_logdepth'] - s['r2_rel_logdepth']; gain_ang = s['normal_mean_angle_deg'] - c4['normal_mean_angle_deg']
    rp_gain_r2 = rp_['r2_rel_logdepth'] - s['r2_rel_logdepth']; rp_gain_ang = s['normal_mean_angle_deg'] - rp_['normal_mean_angle_deg']
    res['_rule'] = {'gain_r2': gain_r2, 'gain_normal_deg': gain_ang, 'rp_gain_r2': rp_gain_r2, 'rp_gain_normal_deg': rp_gain_ang,
                    'supported': bool((gain_r2 >= 0.05 and rp_gain_r2 >= 0.5 * gain_r2) or (gain_ang >= 1.0 and rp_gain_ang >= 0.5 * gain_ang))}
    (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, json.dumps(v)[:300])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
