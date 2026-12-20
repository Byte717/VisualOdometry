"""D003a: synthetic tests of MoGe's focal/shift solver (`recover_focal_shift`) with known focal, shift and geometry.

Generative model (the one the solver assumes): uv = f * xy / (z_pred + t) with uv the diagonal-normalised view-plane grid,
f the focal relative to half the image diagonal, so xy = uv * z_true / f and z_pred = z_true - t0 (the network's affine
ambiguity). A perfect solver returns (f0, t0). CPU only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402


def scenes(H, W):
    import numpy as np
    v, u = np.mgrid[0:H, 0:W]
    uu, vv = (u / (W - 1) - .5) * 2, (v / (H - 1) - .5) * 2
    rng = np.random.default_rng(3)
    smooth = np.zeros((H, W))
    for _ in range(6):
        a, b, ph, amp = rng.uniform(0.5, 3, 2).tolist() + [rng.uniform(0, 6.28), rng.uniform(.05, .15)]
        smooth += amp * np.sin(a * uu * 3 + b * vv * 3 + ph)
    out = {
        'room_box': np.where(np.abs(uu) > 0.7, 1.0 + 1.2 * (np.abs(uu) - 0.7) * -1 + 1.0, 2.0) * (1 - 0.25 * vv * (vv > 0.3)),
        'street_ground': np.where(vv > -0.2, 0.9 / np.maximum(vv + 0.25, 1e-2) * 0.35, 6.0).clip(0.3, 6.0),
        'tilted_plane': 1.0 + 0.4 * uu,
        'fronto_parallel_wall': np.full((H, W), 1.0),
        'nearly_flat_1pct': 1.0 + 0.01 * uu,
        'smooth_random': np.exp(smooth),
        'two_depth_layers': np.where(uu > 0, 0.6, 2.0) + 0 * vv,
    }
    return {k: np.asarray(v_, dtype=np.float64) for k, v_ in out.items()}


def make_points(z_true, f0, t0, noise=0.0, pp_shift=(0.0, 0.0), rng=None):
    import numpy as np
    import torch
    from moge.utils.geometry_torch import normalized_view_plane_uv
    H, W = z_true.shape
    uv = normalized_view_plane_uv(W, H, dtype=torch.float64).numpy()
    uv_true = uv + np.array(pp_shift)[None, None]       # principal point displaced from the centre by pp_shift (view-plane units)
    xy = uv_true * z_true[..., None] / f0
    z_pred = z_true - t0
    pts = np.concatenate([xy, z_pred[..., None]], -1)
    if noise:
        pts = pts * (1 + noise * rng.standard_normal(pts.shape))
    return torch.from_numpy(pts).float()[None]


def run_solver(pts, mask, focal=None, solver='moge_lm'):
    import torch
    if solver == 'moge_lm':
        from moge.utils.geometry_torch import recover_focal_shift
    else:
        from depthModelMax.v5.geometry import recover_focal_shift_robust as recover_focal_shift
    f, t = recover_focal_shift(pts, mask, focal=None if focal is None else torch.tensor([float(focal)]))
    return float(f[0]), float(t[0])


def depth_error(z_true, t0, f_est, t_est, pts):
    """Relative error of the recovered planar depth z_pred + t_est against the true depth, after removing the (unobservable) global
    scale by the median, and the median bias itself."""
    import numpy as np
    z = pts[0, ..., 2].numpy().astype(np.float64) + t_est
    ratio = z / z_true
    pos = z > 0
    return {'nonpositive_px': int((~pos).sum()), 'median_ratio': float(np.median(ratio)),
            'shape_absrel_after_median': float(np.median(np.abs(ratio / np.median(ratio) - 1)))}


def main(argc, *argv):
    import numpy as np
    import torch
    camp.setup_path()
    H, W = 48, 64
    rng = np.random.default_rng(0)
    rows = []

    def record(tag, scene, f0, t0, noise=0.0, pp=(0, 0), keep=1.0, focal_given=None, mask_kind='all', trial=0):
        z = SC[scene]
        pts = make_points(z, f0, t0, noise, pp, rng)
        if mask_kind == 'all':
            m = torch.ones(1, H, W, dtype=torch.bool)
        elif mask_kind == 'random':
            m = torch.from_numpy(rng.random((1, H, W)) < keep)
        elif mask_kind == 'top_half_sky':
            m = torch.ones(1, H, W, dtype=torch.bool)
            m[:, :H // 3] = False
        elif mask_kind == 'strip':
            m = torch.zeros(1, H, W, dtype=torch.bool)
            m[:, H // 2 - 1:H // 2 + 1] = True
        n_mask = int(m.sum())
        for solver in ('moge_lm', 'robust'):
            row = {'solver': solver, 'test': tag, 'scene': scene, 'f0': f0, 't0': t0, 'noise': noise, 'pp_shift': list(pp), 'keep': keep,
                   'focal_given': focal_given, 'mask': mask_kind, 'trial': trial, 'mask_px': n_mask}
            try:
                f, t = run_solver(pts, m, focal_given, solver)
                row.update(f_est=f, t_est=t, f_rel_err=(f - f0) / f0 if focal_given is None else (focal_given - f0) / f0, t_err=t - t0)
                row.update(depth_error(z, t0, f, t, pts))
                row['negative_focal'] = bool(f <= 0)
            except Exception as e:  # recorded
                row['error'] = f'{type(e).__name__}: {e}'
            rows.append(row)

    SC = scenes(H, W)
    # 1. correct camera info: recovery over (focal, shift, scene)
    for scene in SC:
        for f0 in (0.7, 1.0, 1.3, 1.8):
            for t0 in (-0.5, -0.2, 0.0, 0.2, 0.5):
                record('unknown_exact', scene, f0, t0)
                record('known_exact_focal', scene, f0, t0, focal_given=f0)
    # 2. perturbed given focal
    for scene in ('room_box', 'street_ground', 'smooth_random', 'tilted_plane'):
        for e in (-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3):
            record('known_perturbed_focal', scene, 1.2, 0.1, focal_given=1.2 * (1 + e))
    # 3. perturbed principal point (view-plane units; 0.05 ~ 5% of the diagonal ~ typical KITTI cx offsets are ~ 0.01-0.04)
    for scene in ('room_box', 'street_ground', 'smooth_random'):
        for pp in ((0.0, 0.0), (0.02, 0.0), (0.05, 0.0), (0.0, 0.05), (0.1, 0.05)):
            record('unknown_pp_shift', scene, 1.2, 0.1, pp=pp)
            record('known_pp_shift', scene, 1.2, 0.1, pp=pp, focal_given=1.2)
    # 4. noise (multiplicative on all coordinates), 10 trials
    for scene in ('room_box', 'street_ground', 'smooth_random'):
        for noise in (0.0, 0.005, 0.02, 0.05, 0.1):
            for k in range(10):
                record('unknown_noise', scene, 1.2, 0.1, noise=noise, trial=k)
                record('known_noise', scene, 1.2, 0.1, noise=noise, focal_given=1.2, trial=k)
    # 5. sparse / structured masks
    for scene in ('room_box', 'street_ground', 'smooth_random'):
        for keep in (1.0, 0.3, 0.1, 0.03, 0.01):
            for k in range(10):
                record('unknown_sparse_mask', scene, 1.2, 0.1, keep=keep, mask_kind='random', trial=k)
        for mk in ('top_half_sky', 'strip'):
            record('unknown_structured_mask', scene, 1.2, 0.1, mask_kind=mk)
            record('known_structured_mask', scene, 1.2, 0.1, mask_kind=mk, focal_given=1.2)
    # 6. large affine shifts relative to the depth (shift comparable to or larger than the scene depth)
    for scene in ('room_box', 'smooth_random', 'street_ground'):
        for t0 in (0.8, 1.0, 1.5, 2.0, -1.0):
            record('unknown_large_shift', scene, 1.2, t0)
            record('known_large_shift', scene, 1.2, t0, focal_given=1.2)
    import pandas as pd
    df = pd.DataFrame(rows)
    out = camp.CAMPAIGN / 'experiments' / 'D003_solver'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'synthetic_solver.csv', index=False)

    def success(g):
        ok = (g['f_rel_err'].abs() < 0.05) & (g['t_err'].abs() < 0.05) & (g['nonpositive_px'] == 0)
        return ok.mean()
    summ = []
    for (solver, tag), g in df.groupby(['solver', 'test']):
        g2 = g.dropna(subset=['t_err'])
        summ.append({'solver': solver, 'test': tag, 'n': int(len(g)), 'errors': int(g['error'].notna().sum()) if 'error' in g else 0,
                     'success_rate(|df/f|<5%,|dt|<.05,no z<=0)': float(success(g2)),
                     'median_abs_f_rel_err': float(g2['f_rel_err'].abs().median()), 'median_abs_t_err': float(g2['t_err'].abs().median()),
                     'p95_abs_t_err': float(g2['t_err'].abs().quantile(.95)), 'negative_focal': int(g2['negative_focal'].sum()),
                     'runs_with_nonpositive_depth': int((g2['nonpositive_px'] > 0).sum()),
                     'median_depth_ratio(z+t/z_true)': float(g2['median_ratio'].median())})
    camp.save_json(out / 'synthetic_summary.json', summ)
    print(pd.DataFrame(summ).to_string())
    by_scene = df[df.test == 'unknown_exact'].groupby(['solver', 'scene']).apply(lambda g: pd.Series({'success': float(success(g.dropna(subset=['t_err']))), 'max_abs_f_rel_err': float(g['f_rel_err'].abs().max())}))
    print(by_scene)
    by_scene.to_csv(out / 'unknown_exact_by_scene.csv')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
