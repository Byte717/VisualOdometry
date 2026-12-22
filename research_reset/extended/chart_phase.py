"""E012: analyze chart seams and geometric-mean phase reconciliation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s11.data import normal_from_depth
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .plane_charts import ARMS, CELL, ChartNet, SEEDS, H, W, scenes, score
from .replay import within


HERE = Path(__file__).resolve().parent
MARGIN = 14
PHASES = ((0, 0), (0, 2), (2, 0), (2, 2))


def seam_metrics(pred, truth, camera):
    known = np.ones_like(truth, dtype=bool)
    smooth = ~within(masked_jumps(truth, known) > .10, 1)
    p, g = np.log(pred), np.log(truth)
    y, x = np.indices(truth.shape)
    result = {}
    for axis, direction, coords in ((1, 'x', x), (0, 'y', y)):
        p_diff, g_diff = (np.diff(v, axis=axis) for v in (p, g))
        smooth_pairs = smooth[:, :-1] & smooth[:, 1:] if axis == 1 else smooth[:-1, :] & smooth[1:, :]
        eligible = smooth_pairs & (abs(g_diff) < .05)
        end = coords[:, 1:] if axis == 1 else coords[1:, :]
        seam = end % CELL == 0
        for condition, mask in (('seam', eligible & seam), ('interior', eligible & ~seam)):
            err = (p_diff - g_diff)[mask]
            result[f'{direction}_{condition}_links'] = len(err)
            result[f'{direction}_{condition}_slope_mae'] = float(abs(err).mean()) if len(err) else None
            result[f'{direction}_{condition}_slope_bias'] = float(err.mean()) if len(err) else None
    p_norm, g_norm = (normal_from_depth(v, camera).numpy() for v in (pred, truth))
    sides = (x % CELL == 0) | (x % CELL == CELL-1) | (y % CELL == 0) | (y % CELL == CELL-1)
    valid = smooth & np.isfinite(p_norm).all(-1) & np.isfinite(g_norm).all(-1)
    for condition, take in (('seam', valid & sides), ('interior', valid & ~sides)):
        a, b = p_norm[take], g_norm[take]
        c = (a*b).sum(-1) / (np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)).clip(min=1e-9)
        result[f'{condition}_normals'] = len(c)
        result[f'{condition}_normal_mae_deg'] = float(np.degrees(np.arccos(c.clip(-1., 1.))).mean()) if len(c) else None
    return result


def crop_intrinsics(camera):
    crop = camera.copy()
    crop[0, 0] *= W/(W - 2*MARGIN)
    crop[1, 1] *= H/(H - 2*MARGIN)
    crop[0, 2] = (camera[0, 2]*W - MARGIN)/(W - 2*MARGIN)
    crop[1, 2] = (camera[1, 2]*H - MARGIN)/(H - 2*MARGIN)
    return crop


@torch.inference_mode()
def replay(checkpoint, panels):
    arm, seed = checkpoint['arm'], checkpoint['seed']
    path = Path(checkpoint['checkpoint'])
    if sha256_file(path) != checkpoint['sha256']:
        raise ValueError(f'Chart endpoint changed: {path}')
    stored = torch.load(path, weights_only=True, map_location='cpu')
    model = ChartNet(arm)
    model.load_state_dict(stored['weights'])
    for family, (rgb, depth, _, cameras, _) in panels.items():
        predictions = []
        for dy, dx in PHASES:
            shifted = torch.roll(rgb, (dy, dx), dims=(-2, -1))
            restored = torch.roll(model(shifted), (-dy, -dx), dims=(-2, -1))
            predictions.append(restored[:, 0].numpy())
        stack = np.array(predictions)
        interior = np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
        for i, (target, camera) in enumerate(zip(depth[:, 0].numpy(), cameras)):
            views = stack[:, i, MARGIN:-MARGIN, MARGIN:-MARGIN]
            log_depth = np.log(views)
            ensemble = np.exp(log_depth.mean(0))
            jitter = float(np.sqrt(np.mean((log_depth[1:] - log_depth[0])**2)))
            base = dict(arm=arm, seed=seed, family=family, scene=i)
            diagnostic = dict(base, phase_rms_log=jitter, **seam_metrics(stack[0, i], target, camera))
            for mode, p in (('native', views[0]), ('four_phase', ensemble)):
                yield diagnostic, dict(base, readout=mode, **score(p, target[interior], crop_intrinsics(camera)))


def summarize(rows, categories, metrics):
    collect = defaultdict(list)
    for row in rows:
        collect[tuple(row[k] for k in categories)].append(row)
    out = []
    for keys, values in collect.items():
        record = dict(zip(categories, keys), scenes=len({v['scene'] for v in values}),
                      seeds=len({v['seed'] for v in values}))
        for metric in metrics:
            kept = [v[metric] for v in values if v.get(metric) is not None]
            if kept:
                record[metric] = np.mean(kept)
        out.append(record)
    return out


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    out = HERE / 'experiments' / 'E012'
    if (out / 'done.json').exists():
        raise FileExistsError('E012 is already complete')
    start = time.monotonic()
    manifest = HERE / 'experiments' / 'E011' / 'done.json'
    runs = json.loads(manifest.read_text())['runs']
    panels = {name: scenes(seed, name, 24) for seed, name in
              zip((21429, 93161, 13271), ('familiar', 'fov_texture_shift', 'curved'))}
    if {(r['arm'], r['seed']) for r in runs} != {(a, s) for a in ARMS for s in SEEDS}:
        raise ValueError('E011 panel not complete')
    diagnostics, metrics = [], []
    for run in runs:
        for detail, record in replay(run, panels):
            if record['readout'] == 'native':
                diagnostics.append(detail)
            metrics.append(record)
    if len(diagnostics) != 648 or len(metrics) != 1296:
        raise ValueError('Incomplete E012 replay')
    for name, rows in (('seam_per_scene', diagnostics), ('crop_per_scene', metrics),
                       ('seam_summary', summarize(diagnostics, ('arm', 'family'), tuple(diagnostics[0])[4:])),
                       ('crop_summary', summarize(metrics, ('arm', 'family', 'readout'),
                                                  ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_f1', 'normal_mae_deg')))):
        write_csv(out / f'{name}.csv', rows)
    save(out / 'done.json', dict(status='complete', source_sha256=sha256_file(args.snapshot),
                                 checkpoints_sha256=sha256_file(manifest), code_identity=code_identity(),
                                 stages=PHASES, margin=MARGIN, rows=len(metrics), device='cpu',
                                 seconds=time.monotonic() - start))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
