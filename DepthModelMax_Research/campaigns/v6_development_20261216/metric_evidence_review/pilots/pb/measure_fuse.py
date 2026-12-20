"""Pilot PB glue (CPU): dense-pass depth maps + detections + gravity + priors -> per-view fused records (pb/pipeline.view_record). DEPLOYMENT-valid inputs only.

File formats (written by common/run_dense_pass.py and pb/run_pb.py `detect`):
  dense/<view_id>.npz       arms as half-resolution float16 depth maps named <arm> (e.g. solver_lo, solver, solver_hi, cons_lo, cons, cons_hi) + hw_grid (full-res grid of the maps)
  detections/<view_id>.npz  boxes, scores, labels, masks (np.packbits of N x (H*W) booleans at the ORIGINAL image resolution), mask_hw
  gravity records           pa geocalib.jsonl lines with g_cam (unit 'down' vector in the camera frame, sign convention to be confirmed by smoke/check_geocalib_conventions)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import focal as F
from . import detect_segment as DS, pipeline as PL


def load_detections(path):
    z = np.load(path, allow_pickle=False)
    n = len(z['scores'])
    h, w = [int(v) for v in z['mask_hw']]
    masks = np.unpackbits(z['masks'], axis=1)[:, :h * w].reshape(n, h, w).astype(bool) if n else np.zeros((0, h, w), bool)
    return [{'label': str(z['labels'][i]), 'score': float(z['scores'][i]), 'box': z['boxes'][i].tolist(), 'mask_full': masks[i]} for i in range(n)]


def load_depth_arms(path, names, factor=2):
    z = np.load(path)
    grid = tuple(int(v) for v in (z['hw_grid'] if 'hw_grid' in z.files else z['hw_fed']))        # grid of the FULL-resolution depth maps (the foundation's own output grid)
    return {n: (z[n].astype(np.float64) if n in z.files else None) for n in names}, grid


def instances_on_grid(dets, grid_hw_fed, factor=2, min_score=0.0):
    out = []
    for d in dets:
        if d['score'] < min_score or d['label'] not in DS.VOCAB:
            continue
        out.append({'entry_id': DS.VOCAB[d['label']], 'mask': DS.mask_to_grid(d['mask_full'], grid_hw_fed, factor), 'score': d['score'], 'label': d['label']})
    return out


def run_view(view_id, dense_path, det_path, g_cam, arm_prefix, focal_assumed, h, priors, regime, y_base, sigma_base, b_f, sigma_f, focal_cues, params=None, instance_meas_sd=0.05,
             focal_spread=0.0):
    """arm_prefix 'solver' or 'cons' selects <prefix>_lo / <prefix> / <prefix>_hi; focal_assumed is the (predicted) focal those arms were solved at."""
    names = {'lo': f'{arm_prefix}_lo', 'mid': arm_prefix, 'hi': f'{arm_prefix}_hi'}
    maps, grid = load_depth_arms(dense_path, list(names.values()))
    depths = {k: maps[v] for k, v in names.items()}
    focals = {'lo': focal_assumed * np.exp(-h), 'mid': focal_assumed, 'hi': focal_assumed * np.exp(h)}
    dets = load_detections(det_path) if Path(det_path).exists() else []
    inst = instances_on_grid(dets, grid)
    up = -np.asarray(g_cam, float)
    up = up / np.linalg.norm(up)
    return PL.view_record(view_id, depths, focals, inst, up, priors, regime, y_base, sigma_base, b_f, sigma_f, focal_cues, params, instance_meas_sd, focal_spread)
