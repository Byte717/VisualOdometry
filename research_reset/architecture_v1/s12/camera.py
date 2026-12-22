"""Metric pinhole views and the frozen calibrated-camera readout."""

import cv2
import numpy as np


def panorama_view(rgb, distance, far_m, hw, horizontal_fov, yaw=0., pitch=0.):
    """HABI OpenCV-aligned panorama to RGB, planar metres, and pixel-centre K."""
    if rgb.shape != (*distance.shape, 3) or distance.ndim != 2 or not np.isfinite(far_m) or far_m <= 0:
        raise ValueError('Expected paired panorama arrays and a positive far plane')
    h, w = hw
    if min(h, w) < 2 or not 0 < horizontal_fov < 170 or not np.isfinite([yaw, pitch]).all():
        raise ValueError('Invalid perspective camera')
    f = (w / 2) / np.tan(np.deg2rad(horizontal_fov) / 2)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    x, y = np.meshgrid((np.arange(w) - cx) / f, (np.arange(h) - cy) / f)
    length = np.sqrt(1 + x*x + y*y)
    yaw, pitch = np.deg2rad([yaw, pitch])
    yp = np.cos(pitch) * y + np.sin(pitch)
    zp = np.cos(pitch) - np.sin(pitch) * y
    xp = np.cos(yaw) * x + np.sin(yaw) * zp
    zp = np.cos(yaw) * zp - np.sin(yaw) * x
    hp, wp = distance.shape
    mx = ((np.arctan2(xp, zp) / (2*np.pi) + .5) * wp) % wp + .5
    my = (np.arctan2(yp, np.hypot(xp, zp)) / np.pi + .5) * hp - .5
    maps = mx.astype(np.float32), my.astype(np.float32)

    def project(image, interpolation):
        # Wrap only longitude. Latitude terminates at the poles.
        padded = cv2.copyMakeBorder(image, 0, 0, 1, 1, cv2.BORDER_WRAP)
        return cv2.remap(padded, *maps, interpolation, borderMode=cv2.BORDER_REPLICATE)

    raw = project(distance.astype(np.float32, copy=False), cv2.INTER_NEAREST)
    valid = np.isfinite(raw) & (raw > 0) & (raw < far_m)
    depth = np.full((h, w), np.nan, np.float32)
    np.divide(raw, length, out=depth, where=valid)
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float32)
    return project(rgb, cv2.INTER_LINEAR), depth, k


def metric_camera_response(depth_u, depth_k, valid_u, valid_k):
    """Codex H14 fixed (alpha=1, beta=0); support depends only on predictions."""
    if len({d.shape for d in (depth_u, depth_k, valid_u, valid_k)}) != 1:
        raise ValueError('Expected U and K predictions on the same grid')
    use = valid_u & valid_k & np.isfinite(depth_u) & np.isfinite(depth_k) & (depth_u > 0) & (depth_k > 0)
    if not use.any():
        raise ValueError('No model-valid support shared by U and K')
    mean = float(np.mean(np.log(depth_k[use].astype(np.float64)) - np.log(depth_u[use].astype(np.float64))))
    return np.where(use, depth_u * np.exp(mean), 0).astype(np.float32), mean
