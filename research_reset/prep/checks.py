"""Real-sample validation of a dataset adapter (used by `prepare_data validate`): the checks that session 3 applied by hand to Hypersim/TartanAir, generalised.

Per frame: alignment and units, depth range, validity, intrinsics plausibility, planar-vs-range (RANSAC planes), upstream normals (camera-facing fraction),
RGB-depth edge alignment (shift test), 16-bit log-depth round trip, independent check against the pretrained MoGe-2 ViT-B (predicted FoV vs ground-truth K, metric
scale ratio: catches unit/intrinsics errors of orders of magnitude, NOT a precision check because MoGe-2 saw these datasets), then the UNMODIFIED upstream
perspective augmentation (3D consistency P' = R P) and dataset-specific checks (ARKit upright rotation, AV2 lidar projection).  Results: experiments/S4_real_data/<dataset>.json,
figures/fig_s4_<dataset>.png, figure arrays in experiments/S4_real_data/figure_data_<dataset>.npz."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from research_reset.data import interface as DI
from research_reset.prep.common import Item
from research_reset.training import moge_format as MF
from research_reset.training import real_adapters as RA

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'research_reset' / 'experiments' / 'S4_real_data'
FIG = REPO / 'research_reset' / 'figures'


def items_of(x, name):
    out = []
    for sf in sorted((x.state / name).glob('*.json')):
        j = json.loads(sf.read_text())
        out += [Item(name, i['scene'], i['frame'], i['info']) for i in j.get('items', [])]
    return out


def upstream_normals(depth, K, valid):
    from research_reset.training import compat
    compat.install()
    import utils3d
    h, w = depth.shape
    d = np.where(valid, depth, np.nan).astype(np.float32)
    n, m = utils3d.np.depth_map_to_normal_map(d, intrinsics=MF.normalized_intrinsics(K, h, w), mask=np.isfinite(d), edge_threshold=88)
    return np.where(m[..., None], n, np.nan), m


def rays(K, h, w):
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
    return (r / np.linalg.norm(r, axis=-1, keepdims=True)).astype(np.float32)


def edge_alignment(rgb, depth, valid, max_shift=6, n_pts=20000, seed=0):
    """Correlation between depth discontinuity (log-depth contrast against the neighbourhood median) and image edge strength, as a function of an artificial image shift.
    A correct RGB-depth alignment peaks at shift (0, 0)."""
    import cv2
    from scipy.spatial import cKDTree
    if max(depth.shape) > 800:                                   # compare at <= 640 px so that +-6 px is a meaningful search window
        f = 640 / max(depth.shape)
        sz = (int(depth.shape[1] * f), int(depth.shape[0] * f))
        rgb = cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, sz, interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    E = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    v, u = np.nonzero(valid)
    rs = np.random.default_rng(seed)
    if len(u) < 200:
        return None
    sel = rs.choice(len(u), min(n_pts, len(u)), replace=False)
    pu, pv = u[sel], v[sel]
    allp = np.stack([u, v], 1)
    # subsample the tree for speed on dense maps
    tp = allp[rs.choice(len(allp), min(len(allp), 200000), replace=False)]
    tree = cKDTree(tp)
    zt = np.log(depth[tp[:, 1], tp[:, 0]])
    nb = tree.query_ball_point(np.stack([pu, pv], 1), r=5.0)
    c = np.array([abs(np.log(depth[b_v, b_u]) - np.median(zt[idx])) if len(idx) > 3 else 0.0 for (b_u, b_v, idx) in zip(pu, pv, nb)])
    H, W = E.shape
    best, table = None, {}
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            uu, vv = np.clip(pu + dx, 0, W - 1), np.clip(pv + dy, 0, H - 1)
            r = float(np.corrcoef(c, E[vv, uu])[0, 1]) if c.std() > 0 else 0.0
            table[(dx, dy)] = r
    (bx, by) = max(table, key=table.get)
    far = [r for (dx, dy), r in table.items() if max(abs(dx), abs(dy)) >= max_shift]
    return {'corr_at_0': table[(0, 0)], 'best_shift': [bx, by], 'corr_best': table[(bx, by)], 'corr_far_mean': float(np.mean(far)), 'peak_at_zero_within_1px': abs(bx) <= 1 and abs(by) <= 1}


_MODEL = {}


def model_consistency(s, tokens=1800):
    import torch
    from research_reset.models import moge_adapter as MA
    if 'm' not in _MODEL:
        _MODEL['m'], _ = MA.load_moge2('moge2_vitb', 'cpu')
        _MODEL['m'].eval()
    m = _MODEL['m']
    h, w = s.hw
    sc = min(1.0, math.sqrt(450000 / (h * w)))
    import cv2
    img = cv2.resize(s.rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else s.rgb
    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255)
    with torch.no_grad():
        o = m.infer(t, num_tokens=tokens, use_fp16=False)
    Kn = o['intrinsics'].numpy()
    fov_pred = math.degrees(2 * math.atan(0.5 / Kn[0, 0]))
    fov_gt = math.degrees(2 * math.atan(0.5 * w / s.K[0, 0]))
    pd = o['depth'].numpy(); pm = np.isfinite(pd) & (pd > 0)
    gd = cv2.resize(s.depth, (pd.shape[1], pd.shape[0]), interpolation=cv2.INTER_NEAREST); gv = cv2.resize(s.valid.astype(np.uint8), (pd.shape[1], pd.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    mm = pm & gv & np.isfinite(gd)
    ratio = float(np.exp(np.median(np.log(pd[mm] / gd[mm])))) if mm.sum() > 50 else None
    return {'fov_x_pred_deg': fov_pred, 'fov_x_gt_deg': fov_gt, 'fov_ratio': fov_pred / fov_gt, 'median_depth_ratio_pred_over_gt': ratio}


def frame_checks(ds, item, s, ex, with_model=True) -> Dict:
    h, w = s.hw
    rec = {'sample': s.sample_id, 'scene': item.scene, 'hw': [h, w], 'K': s.K.round(3).tolist(), 'valid_fraction': float(s.valid.mean()),
           'depth_m': {'min': float(s.depth[s.valid].min()), 'median': float(np.median(s.depth[s.valid])), 'max': float(s.depth[s.valid].max())},
           'fov_x_deg': math.degrees(2 * math.atan(0.5 * w / s.K[0, 0])), 'principal_point_offset_px': [float(s.K[0, 2] - (w - 1) / 2), float(s.K[1, 2] - (h - 1) / 2)],
           'validation_problems': DI.validate(s), 'rgb_depth_shape_equal': s.rgb.shape[:2] == s.depth.shape}
    sparse = s.valid.mean() < 0.2
    rec['sparse_label'] = bool(sparse)
    if not sparse:
        rec['plane_test'] = RA.planar_vs_range_test(s.depth, s.valid, s.K)
        n, m = upstream_normals(s.depth, s.K, s.valid)
        rec['upstream_normals_facing_camera_fraction'] = float(((np.nan_to_num(n) * rays(s.K, h, w)).sum(-1) < 0)[m].mean())
    rec['edge_alignment'] = edge_alignment(s.rgb, s.depth, s.valid)
    # 16-bit log depth round trip
    import tempfile
    from research_reset.training import compat
    compat.install()
    from moge.utils.io import read_depth, write_depth
    d = np.where(s.valid, s.depth, np.nan).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        write_depth(Path(td) / 'd.png', d); r = read_depth(Path(td) / 'd.png')
    ok = np.isfinite(d)
    rec['depth_png16_roundtrip_max_rel_err'] = float((np.abs(r[ok] - d[ok]) / d[ok]).max())
    if with_model:
        rec['model_consistency'] = model_consistency(s)
    return rec


def augmentation_checks(x, name, n_draws=12):
    """Run the unmodified upstream per-sample processing on the prepared data and verify P' = R P (3D consistency) and the masks."""
    import moge.train.dataloader as DL
    from research_reset.training.data import UpstreamBatches
    from research_reset.prep import common as C
    pub = json.loads(C.PUBLISHED_UPSTREAM_CONFIG.read_text())
    cfg = pub['data']
    cfg['datasets'] = [dict({k: v for k, v in d.items() if k not in ('depth', 'depth_unit')}, depth_unit=1, path=str(x.prepared / name)) for d in cfg['datasets'] if d['name'] == name]   # we store metres (published ARKit config reads millimetres)
    recs = []
    orig = DL.sample_perspective

    def wrapped(*a, **k):
        o = orig(*a, **k); recs.append(o); return o
    DL.sample_perspective = wrapped
    rows = []
    try:
        ub = UpstreamBatches(cfg, 2, seed=5, workspace=x.root / 'ws_val')
        pipe = ub.pipe
        gen = pipe._sample_batch()
        for _ in range(max(1, n_draws // 2)):
            for inst in next(gen):
                recs.clear()
                raw = pipe._load_instance(inst)
                raw_depth, raw_K = raw['depth'].copy(), raw['intrinsics'].copy()
                out = pipe._process_instance(raw)
                if out['label_type'] == 'invalid':
                    rows.append({'invalid': True}); continue
                Kt = out['intrinsics'].numpy().astype(np.float64)
                R = [r for r in recs if np.allclose(r[0], Kt, atol=1e-5)][-1][1]
                th, tw = out['depth'].shape
                dt = out['depth'].numpy()
                uv = np.stack(np.meshgrid((np.arange(tw) + .5) / tw, (np.arange(th) + .5) / th), -1)
                T = Kt @ R @ np.linalg.inv(raw_K)
                best = None
                for flip in (False, True):
                    u2 = uv.copy()
                    if flip:
                        u2[..., 0] = 1 - u2[..., 0]
                    Pt = np.concatenate([u2, np.ones((th, tw, 1))], -1) @ np.linalg.inv(Kt).T * dt[..., None]
                    src = np.concatenate([u2, np.ones((th, tw, 1))], -1) @ np.linalg.inv(T).T
                    src = src[..., :2] / src[..., 2:]
                    rh, rw = raw_depth.shape
                    cx = np.clip(np.floor(src[..., 0] * rw).astype(int), 0, rw - 1); cy = np.clip(np.floor(src[..., 1] * rh).astype(int), 0, rh - 1)
                    inside = (src[..., 0] > 0) & (src[..., 0] < 1) & (src[..., 1] > 0) & (src[..., 1] < 1)
                    dr = raw_depth[cy, cx]
                    Pr = np.concatenate([src[..., :2], np.ones((th, tw, 1))], -1) @ np.linalg.inv(raw_K).T * dr[..., None]
                    ok = inside & np.isfinite(dr) & np.isfinite(dt) & (dt > 0)
                    if ok.sum() < 30:
                        continue
                    e = np.linalg.norm(Pt[ok] - Pr[ok] @ R.T, axis=-1) / np.linalg.norm(Pt[ok], axis=-1)
                    c = {'flip': flip, 'median_rel_err': float(np.median(e)), 'p90_rel_err': float(np.percentile(e, 90)), 'n': int(ok.sum())}
                    if best is None or c['median_rel_err'] < best['median_rel_err']:
                        best = c
                fin, inf_ = out['depth_mask_fin'].numpy(), out['depth_mask_inf'].numpy()
                rows.append({'out_hw': [th, tw], 'depth_consistency_3d': best, 'is_metric': bool(out['is_metric']), 'label_type': out['label_type'],
                             'mask_fin_fraction': float(fin.mean()), 'mask_inf_fraction': float(inf_.mean()), 'finite_depth_fraction': float(np.isfinite(dt).mean()),
                             'normal_nan_fraction': float(np.isnan(out['normal'].numpy()).any(-1).mean())})
                if sum(1 for r in rows if 'image' in r) < 2:
                    rows[-1]['image'] = out['image'].numpy()[:, ::3, ::3]; rows[-1]['depth'] = dt[::3, ::3]
    finally:
        DL.sample_perspective = orig
    return rows


def arkit_rotation_check(ds, item, s):
    """The upright rotation must preserve 3D structure: back-projected points of the rotated frame equal the original points rotated about the optical axis."""
    from research_reset.prep.arkit import ROT_K
    i = item.info
    if i['sky'] == 'Up':
        return {'sky': 'Up', 'checked': False}
    from PIL import Image
    d = ds.raw / 'arkitscenes' / str(i['video'])
    raw = np.array(Image.open(d / 'highres_depth' / f"{i['video']}_{i['stamp']}.png")).astype(np.float32) * 1e-3
    w, h, fx, fy, cx, cy, _ = ds._pincam(i['video'], i['stamp'])
    Ko = DI.K_from_vector([fx, fy, cx, cy])
    def pts(depth, K):
        hh, ww = depth.shape
        u, v = np.meshgrid(np.arange(ww), np.arange(hh))
        return np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    P0 = pts(raw, Ko)
    k = ROT_K[i['sky']]
    P0r = np.rot90(P0, k).copy()           # rotate the point image like the pixels
    # rotating pixels about the optical axis by angle a maps (x, y) -> R(a)(x, y); depth unchanged
    P1 = pts(s.depth, s.K)
    ok = (np.rot90(raw, k) > 0)
    cands = []
    for a in (0, 90, 180, 270):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        Q = P0r.copy(); Q[..., 0] = ca * P0r[..., 0] - sa * P0r[..., 1]; Q[..., 1] = sa * P0r[..., 0] + ca * P0r[..., 1]
        cands.append((float(np.median(np.linalg.norm(P1[ok] - Q[ok], axis=-1))), a))
    err, a = min(cands)
    return {'sky': i['sky'], 'checked': True, 'median_point_error_m': err, 'matching_axis_rotation_deg': a}


def av2_checks(ds, item, s, ex):
    i = item.info
    n_pts = ex['points_ego'].shape[0]
    return {'lidar_points': n_pts, 'projected_pixels': int(s.valid.sum()), 'projected_fraction_of_points': float(s.valid.sum() / n_pts), 'dt_ms': s.meta['dt_ms'],
            'cam': i['cam'], 'k1k2k3': s.meta['k1k2k3'], 'depth_percentiles_m': np.percentile(s.depth[s.valid], [1, 50, 99]).round(2).tolist()}


def draw(x, name, frames, aug_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    pick = frames[:3]
    n = len(pick) + min(2, len([r for r in aug_rows if 'image' in r]))
    fig, ax = plt.subplots(n, 4, figsize=(15, 3.1 * n))
    ax = np.atleast_2d(ax)
    store = {}
    for i, (s, nm, cap) in enumerate(pick):
        d = np.where(s.valid, np.log(np.maximum(s.depth, 1e-3)), np.nan)
        sparse = s.valid.mean() < 0.2
        a = ax[i]
        a[0].imshow(s.rgb); a[0].set_title(cap, fontsize=7)
        if sparse:
            import cv2
            dd = cv2.dilate(np.nan_to_num(d, nan=-9).astype(np.float32), np.ones((7, 7), np.uint8))
            a[1].imshow(s.rgb); v, u = np.nonzero(s.valid); a[1].scatter(u, v, c=np.log(s.depth[v, u]), s=0.6, cmap='turbo'); a[1].set_title('LiDAR points projected (log z)', fontsize=7)
        else:
            a[1].imshow(d, cmap='turbo'); a[1].set_title(f'planar depth (log m) {s.depth[s.valid].min():.1f}-{s.depth[s.valid].max():.0f} m', fontsize=7)
        if not sparse:
            n_, m_ = upstream_normals(s.depth, s.K, s.valid)
            a[2].imshow(np.clip(np.nan_to_num(n_) * .5 + .5, 0, 1)); a[2].set_title('upstream normals (from depth)', fontsize=7)
        else:
            a[2].imshow(np.zeros_like(s.rgb)); a[2].set_title('sparse label: no normals', fontsize=7)
        mk = np.zeros((*s.hw, 3)); mk[s.valid] = (.2, .7, .3); a[3].imshow(mk); a[3].set_title(f'valid {s.valid.mean():.3f} (green)', fontsize=7)
        for q in a: q.axis('off')
        store[f'{i}_rgb'] = s.rgb[::6, ::6]; store[f'{i}_depth'] = s.depth[::6, ::6]
    j = len(pick)
    for r in [r for r in aug_rows if 'image' in r][:2]:
        a = ax[j]; j += 1
        a[0].imshow(r['image'].transpose(1, 2, 0)); a[0].set_title('upstream augmented view', fontsize=7)
        a[1].imshow(np.where(np.isfinite(r['depth']), np.log(np.maximum(r['depth'], 1e-3)), np.nan), cmap='turbo'); a[1].set_title('warped depth', fontsize=7)
        a[2].text(.1, .5, f"3D consistency median rel err\n{r['depth_consistency_3d']['median_rel_err']:.1e}  (flip={r['depth_consistency_3d']['flip']})\nmask_fin {r['mask_fin_fraction']:.2f} inf {r['mask_inf_fraction']:.2f}", fontsize=8)
        a[3].axis('off')
        for q in a[:3]: q.axis('off')
    plt.tight_layout(); plt.savefig(FIG / f'fig_s4_{name}.png', dpi=100); plt.close()
    np.savez_compressed(OUT / f'figure_data_{name}.npz', **store)


def run(x) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {}
    for name in x.names:
        ds = x.ds[name]
        items = items_of(x, name)
        if not items:
            x.log(f'[validate] {name}: no prepared items'); continue
        x.log(f'[validate] {name}: {len(items)} items')
        recs, frames = [], []
        for it in items:
            s, ex = ds.load(it)
            r = frame_checks(ds, it, s, ex)
            if name == 'ARKitScenes':
                r['rotation_check'] = arkit_rotation_check(ds, it, s)
            if name == 'Argoverse2':
                r['av2'] = av2_checks(ds, it, s, ex)
            if name == 'Hypersim' and ex.get('normal_gt') is not None:
                n_, m_ = upstream_normals(s.depth, s.K, s.valid)
                g = ex['normal_gt']; mm = m_ & np.isfinite(g).all(-1)
                cos = np.clip((np.nan_to_num(n_) * g).sum(-1), -1, 1)[mm]
                r['hypersim_gt_normals'] = {'median_deg_signed': float(np.median(np.degrees(np.arccos(cos)))), 'median_deg_sign_agnostic': float(np.median(np.degrees(np.arccos(np.abs(cos))))),
                                            'gt_facing_camera_fraction': float(((g * rays(s.K, *s.hw)).sum(-1) < 0)[s.valid].mean())}
            recs.append(r); frames.append((s, name, f"{s.sample_id}"))
            x.log(f'   {s.sample_id}: fov {r["fov_x_deg"]:.1f} deg, valid {r["valid_fraction"]:.3f}, depth {r["depth_m"]["median"]:.2f} m, model fov ratio {r["model_consistency"]["fov_ratio"]:.2f}, '
                  f'depth ratio {r["model_consistency"]["median_depth_ratio_pred_over_gt"]}, edge peak ok {r["edge_alignment"] and r["edge_alignment"]["peak_at_zero_within_1px"]}')
        aug = augmentation_checks(x, name)
        ea = [r['edge_alignment'] for r in recs if r['edge_alignment']]
        pooled = {'frames_with_peak_within_1px': int(sum(e['peak_at_zero_within_1px'] for e in ea)), 'frames': len(ea), 'frames_corr0_gt_far': int(sum(e['corr_at_0'] > e['corr_far_mean'] for e in ea)),
                  'mean_corr0_minus_far': float(np.mean([e['corr_at_0'] - e['corr_far_mean'] for e in ea])), 'median_abs_best_shift_px': float(np.median([max(abs(e['best_shift'][0]), abs(e['best_shift'][1])) for e in ea]))}
        res = {'dataset': name, 'edge_alignment_pooled': pooled, 'frames': recs, 'augmentation': [{k: v for k, v in r.items() if k not in ('image', 'depth')} for r in aug], 'conventions': ds.conventions(),
               'licence': ds.licence}
        (OUT / f'{name}.json').write_text(json.dumps(res, indent=1, default=float))
        draw(x, name, frames, aug)
        allres[name] = res
    return 0
