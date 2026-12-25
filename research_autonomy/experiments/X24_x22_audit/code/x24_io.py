"""X24's own reading of a stored benchmark photo (MoGe evaluation layout) and its own score. No code of X22 is used.

A photo folder holds image.jpg, depth.png and meta.json.
- depth.png: 16-bit, 0 = unknown, 65535 = infinite, else log-spaced between the text fields `near` and `far`; an optional `unit` multiplies.
- meta.json: `intrinsics`, a 3x3 matrix normalised by width and height (centre of the first pixel at 0.5/W).
"""
import json
import math
import os

import numpy as np
from PIL import Image


def read_rgb(path):
    """uint8 HxWx3 RGB. JPEG decoded by OpenCV, as the benchmark's own reader does."""
    import cv2                       # imported here so that the score can be tested where OpenCV is missing
    a = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise IOError(f'cannot decode {path}')
    return a[:, :, ::-1].copy()


def read_depth(path):
    """float64 HxW metres; nan where unknown, inf where infinite."""
    with Image.open(path) as im:
        info = dict(im.info)
        raw = np.array(im)
    if raw.dtype != np.uint16:
        raw = raw.astype(np.uint16)
    near, far = float(info['near']), float(info['far'])
    t = (raw.astype(np.float64) - 1.0)/65533.0
    d = np.exp((1.0 - t)*math.log(near) + t*math.log(far))
    if 'unit' in info:
        d = d*float(info['unit'])
    d[raw == 0] = np.nan
    d[raw == 65535] = np.inf
    return d


def read_K_norm(path):
    m = np.array(json.load(open(path))['intrinsics'], dtype=np.float64)
    assert m.shape == (3, 3), m.shape
    return m


def K_pixels(Kn, h, w):
    """Normalised (u in 0..1 across the width) to OpenCV pixels (centre of the first pixel at 0)."""
    K = np.array([[Kn[0, 0]*w, Kn[0, 1]*w, Kn[0, 2]*w - 0.5],
                  [0.0, Kn[1, 1]*h, Kn[1, 2]*h - 0.5],
                  [0.0, 0.0, 1.0]])
    return K


def fov_x_deg(K, w):
    return math.degrees(2*math.atan(w/(2*K[0, 0])))


def read_photo(folder):
    rgb = read_rgb(os.path.join(folder, 'image.jpg'))
    depth = read_depth(os.path.join(folder, 'depth.png'))
    Kn = read_K_norm(os.path.join(folder, 'meta.json'))
    h, w = rgb.shape[:2]
    if depth.shape != (h, w):
        raise ValueError(f'{folder}: depth {depth.shape} vs photo {(h, w)}')
    return rgb, depth, Kn, K_pixels(Kn, h, w)


def measured(truth):
    return np.isfinite(truth) & (truth > 0)


def far_cut_count(truth, factor=1000.0):
    """How many measured points MoGe's loader would drop on this photo (above factor x the 1st percentile). Description only."""
    m = measured(truth)
    if not m.any():
        return 0
    lim = np.quantile(truth[m], 0.01)*factor
    return int((truth[m] > lim).sum())


def score(pred, truth, mask=None):
    """Signed median of ln(pred) - ln(truth) over measured points where pred is finite and > 0. float64.
    Returns (e or None, n scored, n measured, cover)."""
    m = measured(truth) if mask is None else (mask & measured(truth))
    n_truth = int(m.sum())
    pred = np.asarray(pred, dtype=np.float64)
    if pred.shape != truth.shape:
        raise ValueError(f'pred {pred.shape} vs truth {truth.shape}')
    ok = m & np.isfinite(pred) & (pred > 0)
    n = int(ok.sum())
    cover = n/n_truth if n_truth else 0.0
    if n_truth == 0 or cover < 0.99:
        return None, n, n_truth, cover
    r = np.log(pred[ok]) - np.log(truth[ok])
    return float(np.median(r)), n, n_truth, cover
