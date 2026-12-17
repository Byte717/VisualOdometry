"""V6 training/evaluation data: selective acquisition, camera conventions, and scene-level partitions.

Sample record (npz): rgb (H,W,3) uint8; depth (H,W) float32 metres, 0 = no ground truth; K = (fx, fy, cx, cy) in pixels of that grid
(pixel-centre convention, the same as the V5 cohort: cx = c*w - 0.5 for a normalised principal point c); meta JSON string.
Depth is planar z (distance along the optical axis), never Euclidean.

Partition rule (fixed BEFORE any model is fitted): bucket = SHA-256('v6split1:' + dataset + ':' + group) mod 100:
  < 60 train, < 80 dev (candidate ranking), < 90 confirm (gate only, never ranks), else final (LOCKED: never fetched or evaluated here).
`group` is the physical scene unit: an Argoverse-2 log, a SUN RGB-D capture session (proxy, see `sun_group`).
"""
from __future__ import annotations

import hashlib
import math
import re

SALT = 'v6split1'


def bucket(dataset, group):
    h = int(hashlib.sha256(f'{SALT}:{dataset}:{group}'.encode()).hexdigest(), 16) % 100
    return 'train' if h < 60 else 'dev' if h < 80 else 'confirm' if h < 90 else 'final'


def stable_pick(items, key, n, salt):
    """Deterministic pseudo-random n of items by SHA-256 order (independent of input order)."""
    return sorted(items, key=lambda x: hashlib.sha256(f'{salt}:{key(x)}'.encode()).hexdigest())[:n]


def scale_K(K, sx, sy):
    """Pixel-centre-consistent intrinsics after resizing an image by (sx, sy): u' = (u + .5) sx - .5."""
    fx, fy, cx, cy = K
    return (fx * sx, fy * sy, (cx + .5) * sx - .5, (cy + .5) * sy - .5)


def crop_K(K, x0, y0):
    """Intrinsics after cropping the image to start at pixel (x0, y0): only the principal point moves."""
    fx, fy, cx, cy = K
    return (fx, fy, cx - x0, cy - y0)


def moge_focal(K, h, w):
    """MoGe focal convention (focal relative to half the image diagonal) from the pixel fx (MoGe uses fx only for the FOV)."""
    from depthModelMax.v5.diagnostics import focal_from_fx
    return focal_from_fx(K[0], h, w)


def hfov_deg(K, w):
    return math.degrees(2 * math.atan(w / (2 * K[0])))


def sun_group(path):
    """SUN RGB-D has no scene ids. Proxy group = sensor + subset + capture date and hour parsed from the sample directory name."""
    p = path.split('/')
    sensor, subset, name = p[1], p[2], p[3]
    m = re.search(r'(20\d\d[-_]\d\d[-_]\d\d)[-_](\d\d)', name)
    return f'{sensor}/{subset}/' + (f'{m.group(1).replace("_", "-")}_{m.group(2)}' if m else name)


# ----------------------------------------------------------------------------------------------------------------------
# storage: {id}.jpg (RGB) + {id}.png (uint16 depth, units of 1/256 m, 0 = invalid) under SCRATCH/data/<dataset>/
# ----------------------------------------------------------------------------------------------------------------------
DEPTH_UNIT = 1.0 / 256.0


def save_sample(dirpath, sid, rgb, depth, jpg_bytes=None):
    import cv2
    import numpy as np
    from pathlib import Path
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    if jpg_bytes is not None:
        (d / f'{sid}.jpg').write_bytes(jpg_bytes)
    else:
        cv2.imwrite(str(d / f'{sid}.jpg'), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    q = np.where(depth > 0, np.clip(np.round(depth / DEPTH_UNIT), 1, 65535), 0).astype(np.uint16)
    cv2.imwrite(str(d / f'{sid}.png'), q)


def load_sample(dirpath, sid):
    import cv2
    import numpy as np
    from pathlib import Path
    d = Path(dirpath)
    rgb = cv2.imread(str(d / f'{sid}.jpg'))[:, :, ::-1].copy()
    q = cv2.imread(str(d / f'{sid}.png'), cv2.IMREAD_UNCHANGED)
    return rgb, q.astype(np.float32) * DEPTH_UNIT


def manifest(datasets=('av2', 'sunrgbd')):
    """All acquired sample records (list of dicts) from the campaign manifests, de-duplicated by id."""
    import json
    from . import campaign as C
    out, seen = [], set()
    for d in datasets:
        p = C.CAMPAIGN / 'manifests' / f'{d}_samples.jsonl'
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r['id'] not in seen:
                seen.add(r['id'])
                out.append(r)
    return out


def sample_dir(rec):
    from . import campaign as C
    return C.SCRATCH / 'data' / rec['dataset']


def crop_view(rgb, depth, K, frac, rng):
    """Random crop keeping `frac` of each side (>= a synthetic zoom of 1/frac): returns (rgb, depth, K) of the crop.
    The scene depth values are unchanged; only the principal point moves (crop_K). Normalised focal fx/width grows by 1/frac."""
    h, w = depth.shape
    ch, cw = int(round(h * frac)), int(round(w * frac))
    y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    return rgb[y0:y0 + ch, x0:x0 + cw], depth[y0:y0 + ch, x0:x0 + cw], crop_K(K, x0, y0), (y0, x0)
