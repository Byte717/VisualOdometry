"""Pinhole intrinsics: per-dataset calibration, and exact updates for every image transform. Pure Python.

Convention (OpenCV): pixel (i, j) has its centre at (u, v) = (j, i); K = (fx, fy, cx, cy) in pixels.
A camera ray for pixel (u, v) is r = ((u - cx) / fx, (v - cy) / fy, 1).

Image transforms change K, never the scene, so they never change ground-truth depth:

* resize by (sx, sy):   fx' = sx fx,  cx' = sx (cx + 0.5) - 0.5   (same for y)
* crop at (x0, y0):     cx' = cx - x0, cy' = cy - y0
* pad left/top by p:    cx' = cx + p_left, cy' = cy + p_top  (bottom/right padding: unchanged)
* horizontal flip:      cx' = (W - 1) - cx                      (W = width after the flip)
* camera zoom (crop a window, resize it to the output): crop then resize; depth unchanged.

A *scene-scale* relabel is a different thing: zooming the image by s and dividing depth by s keeps K's focal
length and pretends the world is 1/s as large (the "canonical camera" transform of Metric3D). It is only
used, and named, as ``zoom_mode='canonical'`` for models without camera input (see ``data/dataset.py``).

Missing-camera policy: a dataset without a calibration entry has ``intrinsics_for(meta) is None``. Models that
use camera rays refuse such data (no calibration is fabricated); camera-free models do not need K.
"""

from __future__ import annotations

from dataclasses import dataclass

Intrinsics = tuple  # (fx, fy, cx, cy) in pixels


@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int          # image size the calibration refers to
    height: int
    quality: str        # calibrated | exact | nominal
    source: str


# Native intrinsics of each dataset as published (not inferred from depth labels).
CALIBRATION = {
    'nyu': Calibration(518.8579, 519.4696, 325.5824, 253.7362, 640, 480, 'calibrated',
                       'NYU Depth V2 toolbox (camera_params.m), Kinect RGB camera'),
    'diode': Calibration(886.81, 927.06, 512.0, 384.0, 1024, 768, 'calibrated',
                         'DIODE devkit intrinsics (FARO scanner panorama re-projection)'),
    'vkitti2': Calibration(725.0087, 725.0087, 620.5, 187.0, 1242, 375, 'exact',
                           'Virtual KITTI 2 intrinsic.txt (synthetic, exact)'),
    # Hypersim: most scenes use a 60 degree horizontal field of view at 1024x768 (fx = fy = 886.81); a few
    # scenes use tilt-shift cameras whose principal point differs. The cache does not record the per-scene
    # matrix, so this nominal camera is used and flagged; the same nominal model already converts its
    # ray distances to planar depth in data/hypersim.py.
    'hypersim': Calibration(886.8100, 886.8100, 511.5, 383.5, 1024, 768, 'nominal',
                            'Hypersim nominal 60 deg HFOV (per-scene tilt-shift cameras not modelled)'),
}


def scale(K: Intrinsics, sx: float, sy: float) -> Intrinsics:
    fx, fy, cx, cy = K
    return (fx * sx, fy * sy, sx * (cx + 0.5) - 0.5, sy * (cy + 0.5) - 0.5)


def crop(K: Intrinsics, x0: float, y0: float) -> Intrinsics:
    fx, fy, cx, cy = K
    return (fx, fy, cx - x0, cy - y0)


def pad(K: Intrinsics, left: float = 0, top: float = 0) -> Intrinsics:
    fx, fy, cx, cy = K
    return (fx, fy, cx + left, cy + top)


def flip(K: Intrinsics, width: int) -> Intrinsics:
    fx, fy, cx, cy = K
    return (fx, fy, (width - 1) - cx, cy)


def resize_to(K: Intrinsics, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> Intrinsics:
    """Whole-image resize from (H, W) to (H', W')."""
    return scale(K, dst_hw[1] / src_hw[1], dst_hw[0] / src_hw[0])


def zoom(K: Intrinsics, window_xywh: tuple[int, int, int, int], out_hw: tuple[int, int]) -> Intrinsics:
    """Camera zoom: crop the window (x0, y0, w, h) and resize it to (H', W'). Depth is unchanged."""
    x0, y0, w, h = window_xywh
    return scale(crop(K, x0, y0), out_hw[1] / w, out_hw[0] / h)


def intrinsics_for(meta: dict) -> Intrinsics | None:
    """K at a cache's stored resolution (meta width/height), or None if the dataset has no calibration."""
    cal = CALIBRATION.get(meta.get('dataset'))
    if cal is None:
        return None
    return resize_to((cal.fx, cal.fy, cal.cx, cal.cy), (cal.height, cal.width), (int(meta['height']), int(meta['width'])))


def quality_for(meta: dict) -> str:
    cal = CALIBRATION.get(meta.get('dataset'))
    return cal.quality if cal else 'missing'


def ray(K: Intrinsics, u: float, v: float) -> tuple[float, float, float]:
    fx, fy, cx, cy = K
    return ((u - cx) / fx, (v - cy) / fy, 1.0)


def project(K: Intrinsics, X: float, Y: float, Z: float) -> tuple[float, float]:
    fx, fy, cx, cy = K
    return (fx * X / Z + cx, fy * Y / Z + cy)
