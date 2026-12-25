"""X23 solves, RULES.md sections 1-2. Built on MoGe's pinned solver (moge/utils/geometry_torch.py recover_focal_shift and
moge/utils/geometry_numpy.py solve_optimal_focal_shift / solve_optimal_shift), imported, not copied.

Units. MoGe's solve works in uv = (pixel centre - optical centre) / (half diagonal of the map) and returns a focal in those units; the
network's affine map is (x, y, z_net) and depth = (z_net + shift) x m. Here:
- window_solve: MoGe's own steps (nearest downsampling to 64 x 64, the model's mask p > .5, the same least squares), run on the pixels of
  one window of the frame only, with uv measured from the frame's TRUE optical centre (its K; for T, L and the frames cut or padded
  symmetrically from T this is the frame centre, i.e. MoGe's own uv) in units of the whole frame's half diagonal. The focal comes back
  in frame pixels (f_px) and in the original photo's pixel units (f_orig = f_px x f_photo / f_frame_true: the frame's pixels converted with
  the ratio of true focals). v = ln(f_orig / f_photo) = ln(f_px / f_frame_true). v < 0: the map implies a wider view than true.
- moge_solve: exactly what MoGe's infer() does on the whole frame (U: focal and shift; K: shift for the focal from the true fov).
- identity_predict: step 0's predictor: U-mode metric points rebuilt from the U depth and U focal with rays through the image centre (as
  MoGe's solve assumes), then the K shift solved on them with the true focal by solve_optimal_shift; the shift is the predicted metres
  that K adds (D_pred). D_obs = d_K - d_U.
- estimands: v, ln m and the window error e = median ln(depth / truth) on the window's truth pixels (no mask, X17's 'new' score).
usage: python x23_solve.py   (a short demonstration on a made-up map; the tests are in x23_selftest.py)"""
import math
import sys

import x23_paths

x23_paths.setup()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from moge.utils.geometry_torch import normalized_view_plane_uv, recover_focal_shift  # noqa: E402
from moge.utils.geometry_numpy import solve_optimal_focal_shift, solve_optimal_shift  # noqa: E402

DOWN = (64, 64)                                    # MoGe's downsample_size


def half_diag(hw):
    return (hw[0]**2+hw[1]**2)**.5/2


def frame_uv(hw, K):
    """uv of every pixel centre of a frame of size hw, rays from K's principal point, in units of the frame's half diagonal (torch float32,
    (h, w, 2)). MoGe's normalized_view_plane_uv itself when the principal point is the frame centre."""
    h, w = hw; n = half_diag(hw); uv = normalized_view_plane_uv(w, h, dtype=torch.float32)
    dx, dy = (w/2-float(K[0, 2]))/n, (h/2-float(K[1, 2]))/n
    if dx != 0 or dy != 0:
        uv = uv+torch.tensor([dx, dy], dtype=torch.float32)
    return uv


def _t(a, dtype=torch.float32):
    return a.detach().to('cpu', dtype) if isinstance(a, torch.Tensor) else torch.as_tensor(np.asarray(a), dtype=dtype)


def window_solve(points, mask, rect, K, f_photo, focal_px=None):
    """MoGe's focal (and shift) solve on one window. points: affine map (h, w, 3); mask: bool (h, w) (MoGe: mask probability > .5);
    rect: (x0, y0, w, h) in frame pixels; K: the frame's true intrinsics (pixels); f_photo: the photo's true focal (pixels), the unit of
    f_orig; focal_px: None (U: focal and shift) or a focal in frame pixels (K: shift only). Returns dict(f_px, f_orig, v, shift, n_solve)."""
    P, M = _t(points), _t(mask, torch.bool); h, w = P.shape[:2]; n = half_diag((h, w)); uv = frame_uv((h, w), K)
    x0, y0, ww, hh = rect; P, U, M = P[y0:y0+hh, x0:x0+ww], uv[y0:y0+hh, x0:x0+ww], M[y0:y0+hh, x0:x0+ww]
    P = F.interpolate(P.permute(2, 0, 1)[None], DOWN, mode='nearest')[0].permute(1, 2, 0).numpy()
    U = F.interpolate(U.permute(2, 0, 1)[None], DOWN, mode='nearest')[0].permute(1, 2, 0).numpy()
    M = (F.interpolate(M.to(torch.float32)[None, None], DOWN, mode='nearest')[0, 0] > 0).numpy()
    p, u = P[M], U[M]; fK = float(K[0, 0])
    if len(u) < 2:                                 # MoGe's own fallback (focal 1, shift 0)
        f = 1.*n if focal_px is None else float(focal_px); return dict(f_px=f, f_orig=f*f_photo/fK, v=math.log(f/fK), shift=0., n_solve=int(len(u)))
    if focal_px is None:
        s, f = solve_optimal_focal_shift(u, p); f = float(f)*n
    else:
        s = solve_optimal_shift(u, p, float(focal_px)/n); f = float(focal_px)
    return dict(f_px=f, f_orig=f*f_photo/fK, v=math.log(f/fK), shift=float(s), n_solve=int(len(u)))


def moge_focal_from_fov(fov_deg, hw):
    """infer()'s focal (units of the half diagonal) for a known horizontal fov, float32 as in infer()."""
    a = hw[1]/hw[0]; return a/(1+a**2)**.5/torch.tan(torch.deg2rad(torch.as_tensor(fov_deg, dtype=torch.float32)/2))


def moge_solve(points, mask, fov_deg=None):
    """What MoGe's infer() runs on the whole frame: recover_focal_shift(points, mask_binary[, focal]). Returns dict(focal_n, shift, fov):
    fov as infer() reports it (2 atan(.5 / fx), fx = focal / 2 x sqrt(1 + a^2) / a)."""
    P, M = _t(points)[None], _t(mask, torch.bool)[None]; h, w = P.shape[1:3]; a = w/h
    if fov_deg is None:
        f, s = recover_focal_shift(P, M)
    else:
        f, s = recover_focal_shift(P, M, focal=moge_focal_from_fov(fov_deg, (h, w))[None].expand(1))
    f, s = float(f[0]), float(s[0]); fx = f/2*(1+a**2)**.5/a
    return dict(focal_n=f, f_px=f*half_diag((h, w)), shift=s, fov=math.degrees(2*math.atan(.5/fx)))


def fov_over(f, half_width):
    """Horizontal view in degrees spanned by half_width (same units as f) at focal f."""
    return math.degrees(2*math.atan(half_width/f))


def depth_from(points, shift, m):
    """MoGe's depth with forced projection: (z_net + shift) x m (numpy float64)."""
    z = _t(points)[..., 2].numpy().astype(np.float64); return (z+shift)*m


def window_error(depth, truth, rect=None):
    """e = median ln(depth / truth) over the window's pixels with truth (> 0) and a usable depth; X17's 'new' score, no mask. (e, n)."""
    d, g = np.asarray(depth, np.float64), np.asarray(truth, np.float64)
    if rect is not None:
        x0, y0, w, h = rect; d, g = d[y0:y0+h, x0:x0+w], g[y0:y0+h, x0:x0+w]
    k = (g > 0) & np.isfinite(d) & (d > 0)
    return (float(np.median(np.log(d[k]/g[k]))) if k.any() else float('nan')), int(k.sum())


def v_of(f_px, K):
    return math.log(f_px/float(K[0, 0]))


def identity_predict(depth_U, x, y, hw, f_U_px, f_true_px, mask=None):
    """Step 0: predicted metres added by K (D_pred). depth_U: U-mode metric depth at pixels (x, y) (integer column, row) of a frame of size
    hw; f_U_px, f_true_px: the U focal and the true focal in that frame's pixels. Rays through the image centre, as MoGe's solve assumes.
    Points with no usable depth, or outside mask, are left out. Returns (D_pred, n)."""
    d = np.asarray(depth_U, np.float64); x = np.asarray(x, np.float64); y = np.asarray(y, np.float64); h, w = hw; n = half_diag(hw)
    k = np.isfinite(d) & (d > 0)
    if mask is not None:
        k &= np.asarray(mask, bool)
    u = np.stack([(x[k]+.5-w/2)/n, (y[k]+.5-h/2)/n], -1); fu = f_U_px/n
    xyz = np.stack([d[k]*u[:, 0]/fu, d[k]*u[:, 1]/fu, d[k]], -1)
    if len(u) < 2:
        return float('nan'), int(len(u))
    return float(solve_optimal_shift(u.astype(np.float32), xyz.astype(np.float32), f_true_px/n)), int(len(u))


def identity_full(points, mask, shift_U, focal_U_n, m, fov_true_deg):
    """Step 1's exact repeat of step 0 on the full map: the U depth map (z_net + s_U) m and the U focal rebuild the U metric points over the
    whole frame (rays through the centre); MoGe's own recover_focal_shift with the true focal gives the shift on them: D_pred (metres)."""
    P = _t(points).to(torch.float64); h, w = P.shape[:2]; uv = normalized_view_plane_uv(w, h, dtype=torch.float64)
    d = (P[..., 2]+shift_U)*m; xyz = torch.stack([d*uv[..., 0]/focal_U_n, d*uv[..., 1]/focal_U_n, d], -1).to(torch.float32)
    f = moge_focal_from_fov(fov_true_deg, (h, w))[None].expand(1)
    return float(recover_focal_shift(xyz[None], _t(mask, torch.bool)[None], focal=f)[1][0])


def made_up_map(hw, f_px, shift, m, centre=None, seed=0, mask_rows=0):
    """An affine map that is exactly a pinhole view at focal f_px (frame pixels) about centre (default the frame centre) of a scene with
    depths 4..60 m, stored as MoGe stores it: z_net = depth / m - shift, xy = (depth / m) uv / f. Returns (points (h, w, 3) float32,
    mask bool, depth metres)."""
    rng = np.random.default_rng(seed); h, w = hw; cx, cy = (w/2, h/2) if centre is None else centre; y, x = np.mgrid[:h, :w].astype(np.float64)
    d = 4+56*np.clip(1-(y/h)**.7, 0, 1)*(.6+.4*np.cos(x/(w/6)))+rng.uniform(0, .5, hw)
    zn = d/m; P = np.stack([zn*(x+.5-cx)/f_px, zn*(y+.5-cy)/f_px, zn-shift], -1).astype(np.float32)
    M = np.ones(hw, bool); M[:mask_rows] = False
    return P, M, d


def main(argc: int, *argv: str) -> int:
    hw = (375, 1242); K = np.array([[736., 0, 621], [0, 736., 187.5], [0, 0, 1]]); P, M, d = made_up_map(hw, 650., .3, 10.)
    print('made-up map at focal 650 px, shift .3 (network units), m 10: MoGe whole frame', moge_solve(P, M))
    for name, r in (('full', (0, 0, 1242, 375)), ('L window', (244, 0, 754, 375)), ('HC rows', (0, 74, 1242, 226))):
        o = window_solve(P, M, r, K, 721.54); print(f'window solve {name}: f_px {o["f_px"]:.2f}, v {o["v"]:+.4f} (true ln(650/736) = {math.log(650/736):+.4f}), shift {o["shift"]:.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
