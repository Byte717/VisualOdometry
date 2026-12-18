"""ETH3D high-res multi-view (DSLR) scenes: COLMAP-format calibration, THIN_PRISM_FISHEYE distortion model, GT depth maps (float32 dumps matching the DISTORTED images).

Documented facts used (https://www.eth3d.net/documentation, fetched 2026-12-18): poses are world->camera (x right, y down, z forward), Hamilton quaternion, metres (registered to the
laser scans); pixel coordinate origin = top-left CORNER of the image; depth maps are row-major float32, +inf = no GT, with the size of the original images. Whether the depth is the
planar z or the ray length is NOT documented -> `depth_convention_residuals` measures it on real GT (cross-view test), nothing is assumed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_cameras(path):
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        t = line.split()
        cams[int(t[0])] = {'model': t[1], 'w': int(t[2]), 'h': int(t[3]), 'params': [float(x) for x in t[4:]]}
    return cams


def read_images(path):
    """images.txt -> dict name -> {'T_cw': 4x4 (world->camera), 'T_wc', 'cam_id'}. Image lines alternate with keypoint lines."""
    rows = [l for l in Path(path).read_text().splitlines() if l and not l.startswith('#')]
    out = {}
    for i in range(0, len(rows), 2):
        t = rows[i].split()
        q = np.array([float(x) for x in t[1:5]])
        tv = np.array([float(x) for x in t[5:8]])
        w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        T_cw = np.eye(4); T_cw[:3, :3] = R; T_cw[:3, 3] = tv
        T_wc = np.eye(4); T_wc[:3, :3] = R.T; T_wc[:3, 3] = -R.T @ tv
        out[Path(t[9]).name] = {'T_cw': T_cw, 'T_wc': T_wc, 'cam_id': int(t[8]), 'path': t[9]}
    return out


def thin_prism_fisheye_project(xn, yn, params):
    """Normalised undistorted coords (x/z, y/z) -> distorted pixel coords in the corner convention (ETH3D documentation)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = params
    r = np.sqrt(xn * xn + yn * yn)
    theta = np.arctan(r)
    scale = np.where(r > 1e-12, theta / np.maximum(r, 1e-12), 1.0)
    ud, vd = xn * scale, yn * scale
    th2 = theta * theta
    tr = 1 + k1 * th2 + k2 * th2 ** 2 + k3 * th2 ** 3 + k4 * th2 ** 4
    un = ud * tr + 2 * p1 * ud * vd + p2 * (th2 + 2 * ud * ud) + sx1 * th2
    vn = vd * tr + 2 * p2 * ud * vd + p1 * (th2 + 2 * vd * vd) + sy1 * th2
    return fx * un + cx, fy * vn + cy


def undistort_maps(cam, out_hw, out_K_centre):
    """For an ideal pinhole output camera (pixel-centre K) return the source pixel coordinates (CENTRE convention) in the distorted image for every output pixel,
    and the normalised ray norm factor sqrt(1 + xn^2 + yn^2) (for ray-length depth conversion)."""
    ho, wo = out_hw
    fx, fy, cx, cy = out_K_centre
    v, u = np.mgrid[0:ho, 0:wo].astype(np.float64)
    xn, yn = (u - cx) / fx, (v - cy) / fy
    us, vs = thin_prism_fisheye_project(xn, yn, cam['params'])
    return us - 0.5, vs - 0.5, np.sqrt(1 + xn * xn + yn * yn)


def sample_depth_block(depth, us, vs, ss=1, hi_ratio=1.1, min_frac=0.25):
    """Robust depth at the (low-resolution) output grid from the sparse full-resolution GT: nearest-neighbour samples on an ss x ss sub-grid per output pixel (given as
    arrays of shape (ss*ho, ss*wo)), median of finite samples; rejected where fewer than min_frac are finite or max/min > hi_ratio (edge)."""
    h, w = depth.shape
    ui, vi = np.rint(us).astype(np.int64), np.rint(vs).astype(np.int64)
    ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    d = np.full(us.shape, np.inf, np.float32)
    d[ok] = depth[vi[ok], ui[ok]]
    ho, wo = us.shape[0] // ss, us.shape[1] // ss
    blocks = d.reshape(ho, ss, wo, ss).transpose(0, 2, 1, 3).reshape(ho, wo, ss * ss)
    fin = np.isfinite(blocks)
    frac = fin.mean(-1)
    big = np.where(fin, blocks, -np.inf).max(-1)
    small = np.where(fin, blocks, np.inf).min(-1)
    with np.errstate(all='ignore'):
        med = np.nanmedian(np.where(fin, blocks, np.nan), axis=-1)
    good = (frac >= min_frac) & (big <= hi_ratio * small)
    return np.where(good, med, 0.0).astype(np.float32), good


class Scene:
    def __init__(self, root, name):
        self.root, self.name = Path(root), name
        base = self.root / name
        self.cams = read_cameras(base / 'dslr_calibration_jpg' / 'cameras.txt')
        self.imgs = read_images(base / 'dslr_calibration_jpg' / 'images.txt')
        self.names = sorted(self.imgs)

    def raw_depth(self, image_name):
        cam = self.cams[self.imgs[image_name]['cam_id']]
        d = np.fromfile(self.root / self.name / 'ground_truth_depth' / 'dslr_images' / image_name, dtype=np.float32)
        return d.reshape(cam['h'], cam['w'])

    def view(self, image_name, out_w=776, depth_convention='z', ss=4, out_hw=None, out_K=None, min_frac=0.25):
        """Undistorted pinhole view (output size out_w x round(out_w*h/w), horizontal FOV equal to the distorted camera's central 'f' scaled) with centre-convention K.
        Returns dict rgb (uint8), depth (float32 planar z, 0 invalid), K, T_wc, hw."""
        import cv2
        im = self.imgs[image_name]
        cam = self.cams[im['cam_id']]
        s = out_w / cam['w']
        ho, wo = (int(round(cam['h'] * s)), out_w) if out_hw is None else out_hw
        fx, fy = cam['params'][0] * s, cam['params'][1] * s
        K = (fx, fy, (wo - 1) / 2.0, (ho - 1) / 2.0) if out_K is None else out_K       # centre convention
        us, vs, rayn = undistort_maps(cam, (ho, wo), K)
        img = cv2.imread(str(self.root / self.name / 'images' / 'dslr_images' / image_name))[:, :, ::-1]
        rgb = cv2.remap(img, us.astype(np.float32), vs.astype(np.float32), cv2.INTER_AREA if False else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dep = self.raw_depth(image_name)
        # supersampled sample grid for the depth
        sub = (np.arange(ss) + 0.5) / ss - 0.5
        v, u = np.mgrid[0:ho * ss, 0:wo * ss].astype(np.float64)
        uc, vc = (u // ss) + sub[(u % ss).astype(int)], (v // ss) + sub[(v % ss).astype(int)]
        xn, yn = (uc - K[2]) / K[0], (vc - K[3]) / K[1]
        ud, vd = thin_prism_fisheye_project(xn, yn, cam['params'])
        d, good = sample_depth_block(dep, ud - 0.5, vd - 0.5, ss, min_frac=min_frac)
        if depth_convention == 'ray':                                  # ray length -> planar z
            d = d / rayn
        return {'rgb': rgb, 'depth': d, 'K': K, 'T_wc': im['T_wc'], 'hw': (ho, wo), 'name': image_name}
