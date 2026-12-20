"""Read-only access to V6 campaign data (sample images/depth, cache evaluation arrays, manifests). Never writes; never imports `depthModelMax.v6.campaign` (its
ledger/events helpers write shared state). Image decoding replicates `depthModelMax.v6.data.load_sample` (JPEG + 16-bit PNG depth in units of 1/256 m).

Two kinds of data are kept apart:
  * DEPLOYMENT inputs: the RGB image only (`load_rgb`).
  * EVALUATION-only data: ground-truth depth, true intrinsics, the cache's GT-valid pixel locations and oracle quantities (`load_eval_*`, `true_focal_norm`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import focal as F, runtime as RT

PILOTS = RT.PILOTS
DEPTH_UNIT = 1.0 / 256.0          # = depthModelMax.v6.data.DEPTH_UNIT (checked by smoke/check_environment.py)


def __getattr__(name):                      # PEP 562: CAMPAIGN / SCRATCH follow the runtime (real or mock) at access time
    if name == 'CAMPAIGN':
        return RT.campaign()
    if name == 'SCRATCH':
        return RT.scratch()
    raise AttributeError(name)


def sample_paths(rec, scratch=None):
    d = Path(scratch or RT.scratch()) / 'data' / rec['dataset']
    return d / f"{rec['id']}.jpg", d / f"{rec['id']}.png"


def load_rgb(rec, scratch=None):
    """DEPLOYMENT input: uint8 RGB (H,W,3)."""
    import cv2
    jpg, _ = sample_paths(rec, scratch)
    img = cv2.imread(str(jpg))
    if img is None:
        raise FileNotFoundError(jpg)
    return img[:, :, ::-1].copy()


def load_eval_depth(rec, scratch=None):
    """EVALUATION only: ground-truth planar depth (H,W) float32 metres, 0 = invalid."""
    import cv2
    _, png = sample_paths(rec, scratch)
    q = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    if q is None:
        raise FileNotFoundError(png)
    return q.astype(np.float32) * DEPTH_UNIT


def true_focal_norm(rec):
    """EVALUATION only: dataset-intrinsics focal in the MoGe convention, from the sample record (K = fx, fy, cx, cy on the record's own grid `hw`)."""
    h, w = rec['hw']
    return F.norm_from_px(rec['K'][0], h, w)


def eval_cache_path(foundation, view_id, scratch=None):
    return Path(scratch or RT.scratch()) / 'cache' / foundation / f'{view_id}.npz'


def load_eval_cache(foundation, view_id, scratch=None):
    """EVALUATION only: arrays of the session cache (gt at GT-valid pixels, yx, scalars incl. the foundation's solver focal `focal_u`)."""
    z = np.load(eval_cache_path(foundation, view_id, scratch))
    return {'gt': z['gt'], 'yx': z['yx'], 'logD_u': z['logD_u'], 'logD_k': z['logD_k'], 'scalars': json.loads(str(z['scalars']))}


def solver_focal_from_cache(foundation, view_id, scratch=None):
    """The foundation's own predicted (solver) focal for the view, from the existing cache: a model OUTPUT (deployment-valid), not ground truth."""
    z = np.load(eval_cache_path(foundation, view_id, scratch))
    return float(json.loads(str(z['scalars']))['focal_u'])
