"""Session 3: validate the Hypersim and TartanAir adapters on real files and run the UNMODIFIED upstream MoGe-2 data path on them.

Checks per sample (all numeric, written to experiments/S3_real_data/results.json):
  alignment/units/range-vs-planar/validity/intrinsics/normal orientation/invalid handling/16-bit depth round trip, then the upstream
  perspective augmentation: 3D consistency of the warped depth (P' = R P), normal consistency, mask semantics.
Figures: RGB | depth | normals (upstream, GT) | masks, original and augmented views, with the underlying arrays in figure_data.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.training import compat  # noqa: E402

compat.install()
import utils3d  # noqa: E402  (aliased to the pinned utils3d_moge)
from research_reset.data import interface as DI  # noqa: E402
from research_reset.training import moge_format as MF  # noqa: E402
from research_reset.training import real_adapters as RA  # noqa: E402

SCRATCH = ROOT / 'DepthModelMax_Research/.scratch/research_reset_s3_20261219'
REAL = SCRATCH / 'real'
OUT = ROOT / 'research_reset/experiments/S3_real_data'
FIG = ROOT / 'research_reset/figures'
HYP = {'ai_001_001': [0, 30, 60], 'ai_037_002': [0, 30], 'ai_023_005': [0, 30]}
TA = {('abandonedfactory', 'Easy', 'P000'): [0, 200, 400], ('neighborhood', 'Easy', 'P000'): [0, 300]}


def angle_stats(a, b, m):
    cos = np.clip((a * b).sum(-1), -1, 1)[m]
    ang = np.degrees(np.arccos(cos))
    angabs = np.degrees(np.arccos(np.clip(np.abs(cos), 0, 1)))
    return {'n': int(m.sum()), 'median_deg': float(np.median(ang)), 'median_deg_sign_agnostic': float(np.median(angabs)), 'p90_deg': float(np.percentile(ang, 90)), 'frac_lt10deg': float((ang < 10).mean()),
            'frac_flipped_gt90deg': float((cos < 0).mean())}


def upstream_normals(depth, K_px, valid):
    h, w = depth.shape
    Kn = MF.normalized_intrinsics(K_px, h, w)
    d = np.where(valid, depth, np.nan).astype(np.float32)
    n, m = utils3d.np.depth_map_to_normal_map(d, intrinsics=Kn, mask=np.isfinite(d), edge_threshold=88)
    return np.where(m[..., None], n, np.nan), m


def check_roundtrip(depth, valid, sky=None):
    from moge.utils.io import read_depth, write_depth
    import tempfile
    d = np.where(valid, depth, np.nan).astype(np.float32)
    if sky is not None:
        d = np.where(sky & ~valid, np.inf, d)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'd.png'
        write_depth(p, d)
        nbytes = p.stat().st_size
        r = read_depth(p)
    ok = np.isfinite(d)
    rel = np.abs(r[ok] - d[ok]) / d[ok]
    return {'max_rel_err': float(rel.max()), 'median_rel_err': float(np.median(rel)), 'nan_preserved': bool((np.isnan(r) == np.isnan(d)).all()),
            'inf_preserved': bool((np.isinf(r) == np.isinf(d)).all()), 'png_bytes': nbytes}


def hypersim_checks(res, fig_rows):
    for scene, frames in HYP.items():
        for f in frames:
            s, ex = RA.load_hypersim(REAL / 'hypersim', scene, f)
            h, w = s.hw
            rec = {'sample': s.sample_id, 'scene': scene, 'hw': [h, w], 'K': s.K.round(4).tolist(), 'virtual_rotation_deg': s.meta['virtual_rotation_deg'],
                   'meters_per_asset_unit_unused': s.meta['meters_per_asset_unit']}
            rng = ex['range']
            rec['range_m'] = {'min': float(np.nanmin(rng)), 'median': float(np.nanmedian(rng)), 'max': float(np.nanmax(rng))}
            rec['planar_m'] = {'min': float(s.depth[s.valid].min()), 'median': float(np.median(s.depth[s.valid])), 'max': float(s.depth[s.valid].max())}
            rec['nan_fraction'] = float(1 - s.valid.mean())
            rec['entity_minus1_equals_nan'] = bool(((ex['entity'] == -1) == ~s.valid).all())
            rec['planar_le_range_everywhere'] = bool((s.depth[s.valid] <= rng[s.valid] * 1.0001).all())
            # range vs planar hypothesis (the stored values are RANGE: the range hypothesis must win)
            rec['plane_test_on_stored_values'] = RA.planar_vs_range_test(np.where(s.valid, rng, 0), s.valid, s.K)
            # naive standard-pinhole treatment (f = 886.81, no tilt-shift, centre principal point) vs the exact virtual-frame model
            Kn = DI.K_from_vector([886.81, 886.81, w / 2 - 0.5, h / 2 - 0.5])
            naive = DI.to_planar(DI.DepthSample(rgb=s.rgb, depth=np.where(s.valid, rng, 0).astype(np.float32), valid=s.valid, K=Kn, depth_type='range',
                                                dataset='Hypersim', scene=scene, sample_id='x', split='t', exposure='t'))
            rel = np.abs(naive.depth[s.valid] - s.depth[s.valid]) / s.depth[s.valid]
            rec['naive_standard_pinhole_planar_depth_rel_diff'] = {'median': float(np.median(rel)), 'max': float(rel.max())}
            # normals: upstream depth-derived vs Hypersim GT (virtual frame)
            nu, mu = upstream_normals(s.depth, s.K, s.valid)
            gt = ex['normal_gt']
            m = mu & np.isfinite(gt).all(-1)
            rec['normals_upstream_vs_gt_exact'] = angle_stats(np.nan_to_num(nu), gt, m)
            nn, mn = upstream_normals(naive.depth, Kn, s.valid)
            gt_naive = ex['normal_gt'] @ ex['Rq'].astype(np.float32)          # undo the virtual rotation: GT in the original OpenCV frame
            rec['normals_upstream_vs_gt_naive'] = angle_stats(np.nan_to_num(nn), gt_naive, mn & np.isfinite(gt_naive).all(-1))
            # orientation: GT normals face the camera (dot with the viewing ray < 0); upstream normals too
            rays = hypersim_rays_virtual(s.K, h, w)
            rec['gt_normals_facing_camera_fraction'] = float(((gt * rays).sum(-1) < 0)[s.valid].mean())
            rec['upstream_normals_facing_camera_fraction'] = float(((np.nan_to_num(nu) * rays).sum(-1) < 0)[mu].mean())
            rec['depth_png16_roundtrip'] = check_roundtrip(s.depth, s.valid)
            rec['validation_problems'] = DI.validate(s)
            res['hypersim'].append(rec)
            fig_rows.append((s, nu, gt, None))
            print('hypersim', s.sample_id, 'normals exact', rec['normals_upstream_vs_gt_exact']['median_deg'], 'naive', rec['normals_upstream_vs_gt_naive']['median_deg'])


def hypersim_rays_virtual(K, h, w):
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
    return (r / np.linalg.norm(r, axis=-1, keepdims=True)).astype(np.float32)


def tartan_checks(res, fig_rows):
    for (env, lvl, traj), frames in TA.items():
        for f in frames:
            s, ex = RA.load_tartanair(REAL / 'tartanair', env, lvl, traj, f)
            h, w = s.hw
            rec = {'sample': s.sample_id, 'scene': s.scene, 'hw': [h, w], 'K': s.K.tolist()}
            rec['depth_m'] = {'min': float(s.depth[s.valid].min()), 'median': float(np.median(s.depth[s.valid])), 'max_non_sky': float(s.depth[s.valid].max())}
            rec['sky_fraction'] = float(ex['sky'].mean()); rec['sky_sentinel'] = float(ex['raw'].max())
            rec['plane_test_on_stored_values'] = RA.planar_vs_range_test(s.depth, s.valid, s.K)
            nu, mu = upstream_normals(s.depth, s.K, s.valid)
            rays = hypersim_rays_virtual(s.K, h, w)
            rec['upstream_normals_facing_camera_fraction'] = float(((np.nan_to_num(nu) * rays).sum(-1) < 0)[mu].mean())
            rec['depth_png16_roundtrip'] = check_roundtrip(s.depth, s.valid, sky=ex['sky'])
            rec['validation_problems'] = DI.validate(s)
            res['tartanair'].append(rec)
            fig_rows.append((s, nu, None, ex['sky']))
            print('tartanair', s.sample_id, rec['plane_test_on_stored_values'])


def convert_all(root):
    """Write the real samples in MoGe format and the scene-grouped split indices."""
    import shutil
    if root.exists():
        shutil.rmtree(root)
    info = {}
    for scene, frames in HYP.items():
        for f in frames:
            s, _ = RA.load_hypersim(REAL / 'hypersim', scene, f)
            MF.write_instance(root / 'Hypersim', f'{scene}/cam_00/{f:04d}', s)
    for (env, lvl, traj), frames in TA.items():
        for f in frames:
            s, ex = RA.load_tartanair(REAL / 'tartanair', env, lvl, traj, f)
            MF.write_instance(root / 'TartanAir', f'{env}/{lvl}/{traj}/{f:06d}', s, sky=ex['sky'])
    for ds in ('Hypersim', 'TartanAir'):
        rels = sorted(str(p.parent.relative_to(root / ds)) for p in (root / ds).rglob('meta.json'))
        MF.write_index(root / ds, rels)
        scene_of = (lambda r: r.split('/')[0]) if ds == 'Hypersim' else (lambda r: '/'.join(r.split('/')[:3]))
        info[ds] = {'instances': len(rels), 'scenes': sorted({scene_of(r) for r in rels}),
                    'split_counts': MF.write_split_indices(root / ds, rels, scene_of, salt='s3real', dataset=ds)}
    return info


def data_config(root):
    cfg = json.loads((ROOT / 'research_reset/configs/upstream_moge2_train_v2.json').read_text())
    d = cfg['data']
    keep = [x for x in d['datasets'] if x['name'] in ('Hypersim', 'TartanAir')]
    for x in keep:
        x['path'] = str(root / x['name'])
    d['datasets'] = keep
    return cfg


def augmentation_checks(root, res, fig_rows):
    """Run upstream _sample_batch/_load_instance/_process_instance on the real files; record (R, K') of the chosen warp."""
    import torch
    import moge.train.dataloader as DL
    from research_reset.training.data import UpstreamBatches
    cfg = data_config(root)
    recs = []
    orig = DL.sample_perspective

    def wrapped(*a, **k):
        out = orig(*a, **k); recs.append(out); return out
    DL.sample_perspective = wrapped
    try:
        ub = UpstreamBatches(cfg['data'], batch_size=4, seed=3, workspace=SCRATCH / 'ws_real')
        pipe = ub.pipe
        counts = {}
        rows = []
        gen = pipe._sample_batch()
        for _ in range(12):
            batch = next(gen)
            for inst in batch:
                recs.clear()
                raw = pipe._load_instance(inst)
                raw_depth = raw['depth'].copy(); raw_K = raw['intrinsics'].copy()
                ds = raw['dataset']; counts[ds] = counts.get(ds, 0) + 1
                out = pipe._process_instance(raw)
                if out['label_type'] == 'invalid':
                    rows.append({'dataset': ds, 'invalid': True}); continue
                Kt = out['intrinsics'].numpy().astype(np.float64)
                match = [r for r in recs if np.allclose(r[0], Kt, atol=1e-5)]
                R = match[-1][1]
                th, tw = out['depth'].shape
                depth_t = out['depth'].numpy()
                # 3D consistency: P' = R P_raw (pure rotation + intrinsics change preserves the 3D point; MoGe augmentation has no translation)
                uv = np.stack(np.meshgrid((np.arange(tw) + .5) / tw, (np.arange(th) + .5) / th), -1)
                T = Kt @ R @ np.linalg.inv(raw_K)
                best = None
                for flip in (False, True):
                    u2 = uv.copy()
                    if flip:                      # horizontal-flip augmentation: output column x holds the warped column (w-1-x); K' has cx = .5 so it stays valid
                        u2[..., 0] = 1 - u2[..., 0]
                    Pt = np.concatenate([u2, np.ones((th, tw, 1))], -1) @ np.linalg.inv(Kt).T * depth_t[..., None]
                    src = np.concatenate([u2, np.ones((th, tw, 1))], -1) @ np.linalg.inv(T).T
                    src = src[..., :2] / src[..., 2:]
                    rh, rw = raw_depth.shape
                    cx = np.clip(np.floor(src[..., 0] * rw).astype(int), 0, rw - 1); cy = np.clip(np.floor(src[..., 1] * rh).astype(int), 0, rh - 1)
                    inside = (src[..., 0] > 0) & (src[..., 0] < 1) & (src[..., 1] > 0) & (src[..., 1] < 1)
                    dr = raw_depth[cy, cx]
                    Pr = np.concatenate([(src[..., :2]), np.ones((th, tw, 1))], -1) @ np.linalg.inv(raw_K).T * dr[..., None]
                    pred = Pr @ R.T
                    ok = inside & np.isfinite(dr) & np.isfinite(depth_t) & (depth_t > 0)
                    if ok.sum() < 50:
                        continue
                    e = np.linalg.norm(Pt[ok] - pred[ok], axis=-1) / np.linalg.norm(Pt[ok], axis=-1)
                    cand = {'flip': flip, 'median_rel_err': float(np.median(e)), 'p90_rel_err': float(np.percentile(e, 90)), 'n': int(ok.sum())}
                    if best is None or cand['median_rel_err'] < best['median_rel_err']:
                        best = cand
                # normal consistency: upstream warped+rotated normals vs normals recomputed from the warped depth with the new intrinsics
                nt = out['normal'].numpy()
                Kpx = np.array([[Kt[0, 0] * tw, 0, Kt[0, 2] * tw - .5], [0, Kt[1, 1] * th, Kt[1, 2] * th - .5], [0, 0, 1]])
                nrec, mrec = upstream_normals(depth_t, Kpx, np.isfinite(depth_t))
                mm = mrec & np.isfinite(nt).all(-1)
                nang = angle_stats(np.nan_to_num(nrec), np.nan_to_num(nt), mm) if mm.sum() > 50 else None
                fin, inf_ = out['depth_mask_fin'].numpy(), out['depth_mask_inf'].numpy()
                rows.append({'dataset': ds, 'path': Path(raw['path']).relative_to(root).as_posix(),
                             'out_hw': [th, tw], 'fov_x_deg_raw': float(np.degrees(2 * np.arctan(0.5 / raw_K[0, 0]))),
                             'fov_x_deg_out': float(np.degrees(2 * np.arctan(0.5 / Kt[0, 0]))), 'is_metric': bool(out['is_metric']),
                             'label_type': out['label_type'], 'depth_consistency_3d': best, 'normal_consistency_warped': nang,
                             'mask_fin_fraction': float(fin.mean()), 'mask_inf_fraction': float(inf_.mean()),
                             'depth_finite_fraction': float(np.isfinite(depth_t).mean()), 'depth_max_m': float(np.nanmax(np.where(np.isfinite(depth_t), depth_t, np.nan)))})
                if len(fig_rows) < 40 and (ds, len(rows)) and sum(1 for r in fig_rows if r[0] == 'aug' and r[1] == ds) < 3:
                    fig_rows.append(('aug', ds, out))
        res['augmentation'] = {'draws_per_dataset': counts, 'samples': rows}
        # sampling-weight check on 4000 draws of the upstream sampler (published weights renormalised to the two datasets present)
        ub2 = UpstreamBatches(cfg['data'], batch_size=4, seed=11, workspace=SCRATCH / 'ws_real2')
        g2 = ub2.pipe._sample_batch(); c2 = {}
        for _ in range(1000):
            for inst in next(g2):
                c2[inst['dataset']] = c2.get(inst['dataset'], 0) + 1
        tot = sum(c2.values()); w_pub = {x['name']: x['weight'] for x in cfg['data']['datasets']}; wt = sum(w_pub.values())
        res['sampling'] = {'draws': tot, 'empirical': {k: v / tot for k, v in c2.items()}, 'expected_renormalised': {k: v / wt for k, v in w_pub.items()}}
    finally:
        DL.sample_perspective = orig


def draw_figures(fig_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    store = {}

    def nrm_img(n):
        return np.clip((np.nan_to_num(n, nan=0.0) * 0.5 + 0.5), 0, 1)

    def dimg(d, m):
        x = np.where(m, np.log(np.maximum(d, 1e-3)), np.nan)
        return x
    raw = [r for r in fig_rows if r[0] != 'aug']
    pick = [r for r in raw if r[0].dataset == 'Hypersim'][::2][:3] + [r for r in raw if r[0].dataset == 'TartanAir'][::2][:3]
    fig, ax = plt.subplots(len(pick), 5, figsize=(17, 2.9 * len(pick)))
    for i, (s, nu, gt, sky) in enumerate(pick):
        a = ax[i]
        a[0].imshow(s.rgb); a[0].set_title(f'{s.sample_id}', fontsize=7)
        im = a[1].imshow(dimg(s.depth, s.valid), cmap='turbo'); a[1].set_title(f'planar depth (log m); {s.depth[s.valid].min():.1f}-{s.depth[s.valid].max():.0f} m', fontsize=7)
        a[2].imshow(nrm_img(nu)); a[2].set_title('upstream normals (from depth)', fontsize=7)
        if gt is not None:
            a[3].imshow(nrm_img(gt)); a[3].set_title('GT normals (virtual OpenCV frame)', fontsize=7)
        else:
            a[3].imshow(np.zeros((*s.hw, 3))); a[3].set_title('no GT normals in this dataset', fontsize=7)
        mk = np.zeros((*s.hw, 3)); mk[s.valid] = (.2, .7, .3)
        if sky is not None:
            mk[sky & ~s.valid] = (.2, .4, 1.0)
        a[4].imshow(mk); a[4].set_title('valid (green) / sky=+inf (blue) / unknown (black)', fontsize=7)
        for x in a: x.axis('off')
        store[f'raw{i}_rgb'] = s.rgb[::4, ::4]; store[f'raw{i}_depth'] = s.depth[::4, ::4]
    plt.tight_layout(); plt.savefig(FIG / 'fig_s3_real_samples.png', dpi=110); plt.close()
    aug = [r for r in fig_rows if r[0] == 'aug']
    if aug:
        fig, ax = plt.subplots(len(aug), 5, figsize=(17, 2.9 * len(aug)))
        for i, (_, ds, o) in enumerate(aug):
            a = ax[i]; d = o['depth'].numpy(); fin = o['depth_mask_fin'].numpy(); inf_ = o['depth_mask_inf'].numpy()
            a[0].imshow(o['image'].permute(1, 2, 0).numpy()); a[0].set_title(f'{ds}: augmented view', fontsize=7)
            a[1].imshow(np.where(np.isfinite(d), np.log(np.maximum(d, 1e-3)), np.nan), cmap='turbo'); a[1].set_title(f'warped depth (log m), metric={bool(o["is_metric"])}', fontsize=7)
            a[2].imshow(nrm_img(o['normal'].numpy())); a[2].set_title('warped+rotated normals', fontsize=7)
            a[3].imshow(fin, cmap='gray'); a[3].set_title(f'depth_mask_fin ({fin.mean():.2f})', fontsize=7)
            a[4].imshow(inf_, cmap='gray'); a[4].set_title(f'depth_mask_inf ({inf_.mean():.2f})', fontsize=7)
            for x in a: x.axis('off')
            store[f'aug{i}_image'] = o['image'].numpy()[:, ::4, ::4]; store[f'aug{i}_depth'] = d[::4, ::4]
        plt.tight_layout(); plt.savefig(FIG / 'fig_s3_real_augmented.png', dpi=110); plt.close()
    np.savez_compressed(OUT / 'figure_data.npz', **store)


def main(argc: int, *argv: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {'hypersim': [], 'tartanair': []}
    fig_rows = []
    hypersim_checks(res, fig_rows)
    tartan_checks(res, fig_rows)
    res['conversion'] = convert_all(SCRATCH / 'moge_data')
    augmentation_checks(SCRATCH / 'moge_data', res, fig_rows)
    draw_figures(fig_rows)
    (OUT / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    print('done', OUT / 'results.json')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
