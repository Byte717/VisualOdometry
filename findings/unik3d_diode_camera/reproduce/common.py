"""Shared helpers. Reads UniK3D's own rho() and DIODE camera from a UniK3D checkout at run time
(no UniK3D code is stored here) and re-implements UniK3D's eval_3d pixel selection."""
import ast
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

UNIK3D_COMMIT = '29f7862f3c3ee79c53ef0153dfc901ce511df575'
H, W = 768, 1024                      # DIODE frame size
MEASURED_LENS = (1336.0, 1321.0)      # first rotation fit (on MoGe's re-encoded copy of DIODE's photos); see README
REFIT_LENS = (1336.05, 1320.03)       # rotation-fit medians on the makers' own photos (pan, tilt); see README
MOGE_LENS = (1321.38, 1321.74)        # intrinsics stored in MoGe's DIODE copy (meta.json)


def checkout_commit(unik3d_dir):
    try:
        return subprocess.run(['git', '-C', str(unik3d_dir), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def load_unik3d_rho(unik3d_dir):
    """Return UniK3D's rho() exactly as defined in unik3d/utils/evaluation_depth.py,
    extracted with ast so the rest of that module (and its dependencies) is not imported."""
    src = (Path(unik3d_dir) / 'unik3d/utils/evaluation_depth.py').read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'rho')
    ns = {'torch': torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'evaluation_depth.py', 'exec'), ns)
    return ns['rho'], fn.lineno, fn.end_lineno


def load_diode_indoor_camera(unik3d_dir):
    """Return (fx, fy, cx, cy) of DiodeIndoor.CAM_INTRINSIC['ALL'] in unik3d/datasets/diode.py."""
    src = (Path(unik3d_dir) / 'unik3d/datasets/diode.py').read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DiodeIndoor')
    for node in cls.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'CAM_INTRINSIC':
            call = node.value.values[0]               # torch.tensor([...])
            K = ast.literal_eval(call.args[0])
            return (float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])), node.lineno
    raise RuntimeError('DiodeIndoor.CAM_INTRINSIC not found')


def rays(fx, fy, cx, cy, h=H, w=W):
    """Pinhole rays ((u - cx)/fx, (v - cy)/fy, 1) at pixel centres u, v = index + 0.5, shape (1, 3, h, w).
    Same convention as UniK3D's Pinhole.reconstruct (pixel centres at +0.5); written independently."""
    u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    r = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], 0)
    return torch.from_numpy(r.astype(np.float32))[None]


def rho_eval3d(rho, gt_points, pred_points, mask=None):
    """Mirror UniK3D eval_3d (evaluation_depth.py): nearest-exact downsample of GT points,
    predicted points and mask to <= 75,000 valid pixels, then rho on valid pixels. Returns %."""
    h, w = gt_points.shape[-2:]
    m = torch.ones(1, 1, h, w, dtype=torch.bool) if mask is None else torch.as_tensor(mask)[None, None]
    n = int(m.sum())
    if n == 0:
        return None
    ratio = min(1.0, (75000 / n) ** 0.5)
    hm, wm = int(h * ratio), int(w * ratio)
    g = F.interpolate(gt_points, size=(hm, wm), mode='nearest-exact')
    p = F.interpolate(pred_points, size=(hm, wm), mode='nearest-exact')
    mm = F.interpolate(m.float(), size=(hm, wm), mode='nearest-exact').bool()[0, 0]
    if not mm.any():
        return None
    gg, pp = g[0][:, mm], p[0][:, mm]
    return 100 * rho(gg.unsqueeze(0).permute(0, 2, 1), pp.unsqueeze(0).permute(0, 2, 1)).item()


def rho_closed_form(gt_cam, pred_cam, h=H, w=W, thr=15.0, lo=0.5):
    """Independent check: exact integral of the share-within-theta curve over [lo, thr] degrees,
    full resolution, numpy. rhoA = mean(clip((thr - max(e, lo)) / (thr - lo), 0, 1)) * 100."""
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)

    def r(c):
        fx, fy, cx, cy = c
        return np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1)
    a, b = r(gt_cam), r(pred_cam)
    err = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))
    return 100 * float(np.mean(np.clip((thr - np.maximum(err, lo)) / (thr - lo), 0, 1))), float(err.max())
