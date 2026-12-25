"""X28 step 2 amendment: readers for the makers' release (L515 RGB camera = the benchmark's camera) and the copy check C4.
Rules: experiments/X28_hammer_ruler/RULES_STEP2.md. iLab CPU. Fetched members live under <rel> = /common/users/$USER/x28/downloads/release/<recording>/...
- Poses: l515_rgb/_pose/<frame>.txt, a 4x4 matrix per frame. Convention (camera-to-world or world-to-camera, OpenCV or OpenGL axes) and unit are decided by the scale-free rules of RULES_STEP2 2.
- D-ToF: l515_depth/depth/<frame>.png (16-bit, 1 step = 1 mm, 0 = no value), moved into the RGB view with each recording's extrinsics/l515_depth_to_rgb.txt.
- Makers' truth: l515_rgb/_gt/<frame>.png and l515_depth/_gt/<frame>.png (16-bit, 1 step = 1 mm).
- The release's intrinsics put pixel centres at whole numbers (cx_release = cx_copy - .5); the copy's K (from meta.json) puts them at +.5."""
import os

import numpy as np

FLIP = np.diag([1., -1., -1.])                                                                          # OpenGL camera axes (y up, z back) to OpenCV (y down, z forward)


def mat(p):
    T = np.loadtxt(p).reshape(4, 4); R = T[:3, :3]
    ok = np.allclose(T[3], [0, 0, 0, 1], atol=1e-6) and np.allclose(R.T @ R, np.eye(3), atol=1e-4) and abs(np.linalg.det(R)-1) < 1e-4
    if not ok: raise ValueError(f'not a rigid 4x4 pose: {p}')
    return T


def K_of(p):
    return np.loadtxt(p).reshape(3, 3)


def png16(p):
    import cv2
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED); assert a is not None and a.dtype == np.uint16 and a.ndim == 2, ('not a 16-bit depth png', p, None if a is None else (a.dtype, a.shape))
    return a.astype(np.float64)/1000.                                                                    # metres; 0 = no value


def instance(p):
    """The instance map with palette indices kept (PIL); 2-D."""
    from PIL import Image
    a = np.array(Image.open(p))
    if a.ndim == 3:
        assert (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all(), ('colour instance map', p); a = a[..., 0]
    return a


class Poses:
    """Camera centres and rotations of the benchmark camera. conv: 'c2w' (X_world = R x_cam + t) or 'w2c' (x_cam = R X_world + t); axes: 'cv' or 'gl';
    unit: metres per file unit (1 or .001). All three are fixed by RULES_STEP2 2 before any distance is compared."""
    def __init__(self, rel, conv, unit, axes='cv'):
        self.rel, self.conv, self.unit, self.F = rel, conv, unit, (np.eye(3) if axes == 'cv' else FLIP)

    def T(self, i):
        rec, f = i.split('/'); return mat(f'{self.rel}/{rec}/l515_rgb/_pose/{f}.txt')

    def centre(self, i):
        T = self.T(i); R, t = T[:3, :3], T[:3, 3]*self.unit; return t if self.conv == 'c2w' else -R.T @ t   # the axis convention does not move the centre

    def camera_rotation(self, i):
        T = self.T(i); R = T[:3, :3]; return (R if self.conv == 'c2w' else R.T) @ self.F                  # OpenCV camera to world

    def robot_centre_distance(self, a, b):
        return float(np.linalg.norm(self.centre(a)-self.centre(b)))

    def relative_rotation(self, a, b):
        """Rotation taking camera-A coordinates to camera-B coordinates (what cv2.solvePnPRansac returns: x_B = R x_A + t)."""
        Ra, Rb = self.camera_rotation(a), self.camera_rotation(b); return Rb.T @ Ra


def rot_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1))))


CANDIDATES = [(c, ax) for c in ('c2w', 'w2c') for ax in ('cv', 'gl')]


def decide_convention(pairs, rel, pnp_rot):
    """RULES_STEP2 2: of {c2w, w2c} x {OpenCV, OpenGL axes}, the one whose relative rotations agree with PnP's (rotation only: scale-free) within 1 degree
    in at least half of the pairs and in at least 20 points more pairs than the runner-up. pnp_rot: {(a, b): 3x3 rotation from A to B}. Returns ((conv, axes) | None, shares)."""
    share = {}
    for conv, ax in CANDIDATES:
        P = Poses(rel, conv, 1., ax); ok = [rot_angle(P.relative_rotation(a, b).T @ R) <= 1. for (a, b), R in pnp_rot.items()]; share[f'{conv}/{ax}'] = float(np.mean(ok)) if ok else 0.
    order = sorted(share, key=share.get, reverse=True); best, second = order[0], order[1]
    return (tuple(best.split('/')) if share[best] >= .5 and share[best]-share[second] >= .2 else None), share


def decide_unit(steps):
    """RULES_STEP2 2: median distance between the camera centres of X16's usable pairs, in file units: metres if in [.002, 1.5], millimetres if in [2, 1500]; otherwise stop."""
    m = float(np.median(steps))
    if .002 <= m <= 1.5: return 1., m
    if 2 <= m <= 1500: return .001, m
    return None, m


def tof_in_rgb(rel, i, K_rgb, hw, invert=False, z=None):
    """The L515 D-ToF depth of frame i moved into the RGB view with the recording's own extrinsics (inverted if invert): nearest pixel, nearest depth wins.
    The release's depth intrinsics put pixel centres at whole numbers; the copy's K_rgb puts them at +.5."""
    rec, f = i.split('/'); Kd = K_of(f'{rel}/{rec}/l515_depth/intrinsics.txt'); T = mat(f'{rel}/{rec}/extrinsics/l515_depth_to_rgb.txt'); T = np.linalg.inv(T) if invert else T
    d = png16(f'{rel}/{rec}/l515_depth/depth/{f}.png') if z is None else z; v, u = np.nonzero(d > 0); zz = d[v, u]
    X = np.stack([(u-Kd[0, 2])/Kd[0, 0]*zz, (v-Kd[1, 2])/Kd[1, 1]*zz, zz], 1) @ T[:3, :3].T+T[:3, 3]
    ok = X[:, 2] > 0; X = X[ok]; pu = K_rgb[0, 0]*X[:, 0]/X[:, 2]+K_rgb[0, 2]-.5; pv = K_rgb[1, 1]*X[:, 1]/X[:, 2]+K_rgb[1, 2]-.5
    ui, vi = np.round(pu).astype(int), np.round(pv).astype(int); h, w = hw; k = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h); ui, vi, zr = ui[k], vi[k], X[k, 2]
    out = np.full(hw, np.inf); np.minimum.at(out, (vi, ui), zr); out[~np.isfinite(out)] = 0; return out


def extrinsic_direction(rel, i, K_rgb, hw):
    """RULES_STEP2 3: which of T and T^-1 moves the makers' depth-view truth onto their RGB-view truth (truth against truth; no sensor). Returns (invert, median |ln| as given, inverted)."""
    rec, f = i.split('/'); gd = png16(f'{rel}/{rec}/l515_depth/_gt/{f}.png'); gr = png16(f'{rel}/{rec}/l515_rgb/_gt/{f}.png'); res = []
    for inv in (False, True):
        m = tof_in_rgb(rel, i, K_rgb, hw, inv, gd); k = (m > 0) & (gr > 0); res.append(float(np.median(np.abs(np.log(m[k]/gr[k])))) if k.sum() > 1000 else np.inf)
    return res[1] < res[0], res[0], res[1]


def cos_map(K, hw):
    h, w = hw; y, x = np.mgrid[:h, :w]; a, b = (x+.5-K[0, 2])/K[0, 0], (y+.5-K[1, 2])/K[1, 1]; return 1/np.sqrt(1+a*a+b*b)


def c4_frame(copy_truth, makers_truth, cosm=None):
    """RULES_STEP2 4: per-frame statistic of the copy check: median of ln(makers / copy) over pixels valid in both, its 5th and 95th percentile,
    the share within .005, the pixels used; with cosm, the slope of the ln ratio on ln(1/cos) (range against axis depth)."""
    k = (copy_truth > 0) & (makers_truth > 0)
    if k.sum() < 1000: return None
    r = np.log(makers_truth[k]/copy_truth[k]); out = dict(med=float(np.median(r)), p5=float(np.percentile(r, 5)), p95=float(np.percentile(r, 95)), within=float(np.mean(np.abs(r) <= .005)), n=int(k.sum()))
    if cosm is not None:
        xx = -np.log(cosm[k]); out['ray_slope'] = float(np.polyfit(xx, r, 1)[0]) if np.ptp(xx) > 1e-3 else None
    return out
