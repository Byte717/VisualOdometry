"""Inference of a RepModel on cached views: log depth at the identical GT sample pixels as the T0 cache (unknown- and known-camera regimes) and full-map metrics.

Exact deployable path: image -> fed grid (short side 384) -> forward -> MoGe LM solve (U: focal+shift, K: shift at the true focal) -> D -> bilinear to the GT grid
-> pixels. The identity-initialised model must reproduce the cached T0 values (tests / `check_t0`).
"""
from __future__ import annotations

import importlib.util
import time

import numpy as np
import torch

from depthModelMax.v6 import campaign as C, cache as CA, data as D
from depthModelMax.v6.rep.model import RepModel, solve_camera
from depthModelMax.v6.rep import views as VW

N_PIX = CA.N_PIX


def cache_pick(foundation, view_id, h, w):
    z = np.load(C.SCRATCH / 'cache' / foundation / f'{view_id}.npz')
    yx = z['yx']
    r = np.rint(yx[:, 0] * h - 0.5).astype(np.int64)
    c = np.rint(yx[:, 1] * w - 0.5).astype(np.int64)
    return r * w + c, z


def _logD_at(model, out, t, shape, idx, regime='U'):
    from depthModelMax.v5 import diagnostics as dg
    if not np.isfinite(t):
        return None
    d = RepModel.depth_map(out, torch.tensor([t], device=out['points'].device, dtype=out['points'].dtype), regime)[0].cpu()
    valid = torch.isfinite(d) & (d > 0)
    pred, pv = dg.to_gt_grid(d, valid, shape)
    v = pred.flatten()[torch.from_numpy(idx)]
    ok = pv.flatten()[torch.from_numpy(idx)] & (v > 0)
    return torch.log(torch.where(ok, v, torch.full_like(v, float('nan')))).numpy().astype(np.float32), pred, pv


@torch.inference_mode()
def predict(model, recs, device, foundation='A.vitb', num_tokens=1800, keep_maps=False, log=None, every=200):
    """Returns dict of arrays aligned with `recs`: logD_u, logD_k (V,2048) NaN-padded, gt, solver focals/shifts, g, fail flags (+ maps if keep_maps)."""
    model.eval()
    V = len(recs)
    res = {k: np.full((V, N_PIX), np.nan, np.float32) for k in ('logD_u', 'logD_k', 'gt')}
    for k in ('focal_u', 'focal_true', 'shift_u', 'shift_k', 'l_std', 'sec', 'cam'):
        res[k] = np.full(V, np.nan, np.float64)
    res['g'] = np.full((V, 2), np.nan, np.float64)
    res['fail_u'] = np.zeros(V, bool); res['fail_k'] = np.zeros(V, bool)
    maps = []
    t0 = time.time()
    for i, rec in enumerate(recs):
        ts = time.perf_counter()
        rgb, depth = D.load_sample(D.sample_dir(rec), rec['id'])
        h, w = depth.shape
        idx, z = cache_pick(foundation, rec['view_id'], h, w)
        img, Kf = CA.feed(rgb, depth, tuple(rec['K_view']))
        fh, fw = img.shape[-2:]
        f_true = D.moge_focal(Kf, fh, fw)
        out = model(img[None].to(device), num_tokens)
        fu, tu = solve_camera(out, None)
        fk, tk = solve_camera(out, [f_true])
        ru = _logD_at(model, out, float(tu[0]), (h, w), idx)
        rk = _logD_at(model, out, float(tk[0]), (h, w), idx, 'K')
        res['gt'][i, :len(idx)] = z['gt']
        if ru is None: res['fail_u'][i] = True
        else: res['logD_u'][i, :len(idx)] = ru[0]
        if rk is None: res['fail_k'][i] = True
        else: res['logD_k'][i, :len(idx)] = rk[0]
        res['focal_u'][i], res['shift_u'][i], res['shift_k'][i] = float(fu[0]), float(tu[0]), float(tk[0])
        res['g'][i] = out['g'][0].cpu().numpy()
        res['focal_true'][i] = f_true
        if out.get('cam') is not None:
            res['cam'][i] = float(out['cam'][0])
        res['l_std'][i] = float(out['l'].std()) if out['l'] is not None else 0.0
        if keep_maps:
            maps.append({'U': None if ru is None else (ru[1].numpy(), ru[2].numpy()), 'K': None if rk is None else (rk[1].numpy(), rk[2].numpy()), 'depth_gt': depth, 'rec': rec})
        res['sec'][i] = time.perf_counter() - ts
        if log and (i + 1) % every == 0:
            log(f'  predict {i + 1}/{V} {time.time() - t0:.0f}s')
    if keep_maps:
        res['maps'] = maps
    return res


def baseline_from_cache(recs, foundation='A.vitb'):
    """T0 = the cached unmodified-foundation values (same pixels)."""
    V = len(recs)
    lu, lk, gt = (np.full((V, N_PIX), np.nan, np.float32) for _ in range(3))
    for i, r in enumerate(recs):
        z = np.load(C.SCRATCH / 'cache' / foundation / f"{r['view_id']}.npz")
        n = len(z['gt'])
        lu[i, :n], lk[i, :n], gt[i, :n] = z['logD_u'], z['logD_k'], z['gt']
    return {'logD_u': lu, 'logD_k': lk, 'gt': gt}


def absrel_views(logD, gt):
    from depthModelMax.v6 import cachedata as cd
    return cd.absrel_rows(logD, gt)


def _fullmap_module():
    p = C.CAMPAIGN / 'session2' / 'src' / 's2_09_fullmap.py'
    spec = importlib.util.spec_from_file_location('s2_09_fullmap', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fullmap_metrics(res_maps, regime):
    """Full-valid-pixel metrics of predicted maps at the GT grid (list from predict(keep_maps=True)), plus affine-aligned (scale+shift on depth) AbsRel."""
    fm = _fullmap_module()
    rows = []
    for m in res_maps:
        rec, gt = m['rec'], m['depth_gt']
        if m[regime] is None:
            rows.append({'failed': True, 'view_id': rec['view_id'], 'family': rec['family']}); continue
        pred, pv = m[regime]
        pred = np.where(pv & (pred > 0), pred, np.nan)
        K = tuple(rec['K_view'])
        row = fm.map_metrics(pred, gt, VW.HI[rec['dataset']], K=K, dense=rec['dataset'] != 'av2', normals_ok=rec['dataset'] == 'arkitscenes')
        valid = (gt >= 0.1) & (gt <= VW.HI[rec['dataset']]) & np.isfinite(gt) & np.isfinite(pred)
        if valid.sum() > 100:
            p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
            A = np.stack([p, np.ones_like(p)], 1)
            wgt = 1 / g
            sol = np.linalg.lstsq(A * wgt[:, None], g * wgt, rcond=None)[0]
            row['absrel_affine_aligned'] = float(np.mean(np.abs(A @ sol - g) / g))
            row['median_depth_ratio'] = float(np.median(p / g))
        rows.append({'view_id': rec['view_id'], 'family': rec['family'], 'dataset': rec['dataset'], 'group': rec['gkey'], **row})
    return rows
