"""Audit how well predicted surface normals specify nearby log-depth ratios."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .distribution_queue import verify_source
from .reconstruct import JUMP, positive
from .replay import within
from .train_natural_depth import CAPTURE_ROOT, TOKENS, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent


def rays(shape, intrinsics):
    y, x = np.indices(shape, dtype=np.float64)
    fx, fy, cx, cy = intrinsics
    return np.stack((((x+.5)/shape[1]-cx)/fx, ((y+.5)/shape[0]-cy)/fy, np.ones(shape)), axis=-1)


def plane_difference(r0, r1, n0, n1):
    values = []
    mask = np.ones(r0.shape[:-1], dtype=bool)
    for n in (n0, n1):
        a, b = (np.einsum('...k,...k->...', n, r) for r in (r0, r1))
        mask &= (np.abs(a) >= .10) & (np.abs(b) >= .10) & (np.sign(a) == np.sign(b))
        values.append(np.log(np.maximum(np.abs(a), .10)) - np.log(np.maximum(np.abs(b), .10)))
    return .5*(values[0] + values[1]), mask


def ratio_fields(vectors, normals):
    horizontal = plane_difference(vectors[:, :-1], vectors[:, 1:], normals[:, :-1], normals[:, 1:])
    vertical = plane_difference(vectors[:-1], vectors[1:], normals[:-1], normals[1:])
    return horizontal, vertical


def compare(gt, camera, normal, depth, valid, focal, case):
    gt_valid = positive(gt)
    valid = valid & positive(depth)
    solid = gt_valid & valid & ~within(masked_jumps(gt, gt_valid) > JUMP, 2)
    truth_log = np.log(np.where(gt_valid, gt, 1)).astype(np.float64)
    pred_log = np.log(np.where(valid, depth, 1)).astype(np.float64)
    h, w = gt.shape
    diagonal = np.hypot(h, w)
    native = (.5*focal*diagonal/w, .5*focal*diagonal/h, .5, .5)
    calibrated = (camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2])
    regimes = {'U': ratio_fields(rays(gt.shape, native), normal),
               'K_diagnostic': ratio_fields(rays(gt.shape, calibrated), normal)}
    rows, loops = [], []
    for regime, ((dx, ok_x), (dy, ok_y)) in regimes.items():
        supports = []
        pair_axes = (('horizontal', 1, dx, ok_x, solid[:, :-1] & solid[:, 1:]),
                     ('vertical', 0, dy, ok_y, solid[:-1] & solid[1:]))
        for direction, (axis, index, estimate, known, pair) in enumerate(pair_axes):
            truth = np.diff(truth_log, axis=index)
            base = np.diff(pred_log, axis=index)
            eligible = pair & (abs(truth) <= .04)
            supported = eligible & known & np.isfinite(estimate)
            supports.append(supported)
            shared = eligible & regimes['U'][direction][1] & regimes['K_diagnostic'][direction][1]
            n = int(supported.sum())
            rows.append(dict(case, regime=regime, axis=axis, pairs=n, eligible_pairs=int(eligible.sum()),
                             both_regimes_pairs=int(shared.sum()),
                             coverage=n/int(eligible.sum()) if eligible.any() else 0.,
                             normal_ratio_mae=float(abs(estimate[supported]-truth[supported]).mean()) if n else None,
                             depth_ratio_mae=float(abs(base[supported]-truth[supported]).mean()) if n else None,
                             both_regimes_normal_mae=float(abs(estimate[shared]-truth[shared]).mean()) if shared.any() else None))
        sx, sy = supports
        square = sx[:-1] & sx[1:] & sy[:, :-1] & sy[:, 1:]
        curl = abs(dx[:-1] + dy[:, 1:] - dx[1:] - dy[:, :-1])[square]
        bx, by = np.diff(pred_log, axis=1), np.diff(pred_log, axis=0)
        control = abs(bx[:-1] + by[:, 1:] - bx[1:] - by[:, :-1])[square]
        loops.append(dict(case, regime=regime, eligible_loops=len(curl),
                          normal_mean_abs_loop=float(curl.mean()) if len(curl) else None,
                          normal_p95_abs_loop=float(np.quantile(curl, .95)) if len(curl) else None,
                          depth_max_abs_loop=float(control.max()) if len(control) else None))
    return rows, loops


def gate(rows):
    outcomes = []
    for arm in ('initial', 'R158'):
        for axis in ('horizontal', 'vertical'):
            matched = [r for r in rows if r['arm'] == arm and r['axis'] == axis and r['regime'] == 'U']
            deltas = [r['normal_ratio_mae']-r['depth_ratio_mae'] for r in matched if r['pairs']]
            enough = len(deltas) == 4 and min(r['coverage'] for r in matched) >= .90
            wins = sum(delta < 0 for delta in deltas)
            mean = float(np.mean(deltas)) if deltas else None
            outcomes.append(dict(arm=arm, axis=axis, group_wins=wins, mean_delta=mean,
                                 passed=bool(enough and wins >= 3 and mean < 0)))
    eligible = [arm for arm in ('initial', 'R158') if all(r['passed'] for r in outcomes if r['arm'] == arm)]
    return dict(eligible_normal_branches=eligible, outcomes=outcomes)


@torch.inference_mode()
def audit(model, records, arm, device, deadline, swap):
    rows, loops = [], []
    for record in records:
        assert_resources(deadline, swap)
        rgb, gt, camera = frame_arrays(record)
        image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
        encoded = ma.encode(model, image, TOKENS)
        encoded['image_hw'] = gt.shape
        raw = ma.decode(model, encoded)
        recovered = ma.recover_depth(raw['points'].cpu(), raw['mask'].cpu(), raw['log_scale'].cpu())
        focal = float(recovered['focal'])
        if not np.isfinite(focal) or focal <= 0:
            raise ValueError(f'Invalid RGB-predicted focal on {record["id"]}')
        case = dict(arm=arm, family=record['family'], id=record['id'], group=record['group'],
                    model_focal=focal, tokens=TOKENS)
        pairs, curl = compare(gt, camera, raw['normal'][0].cpu().numpy(), recovered['depth'][0].numpy(),
                              recovered['valid'][0].numpy(), focal, case)
        rows.extend(pairs)
        loops.extend(curl)
    return rows, loops


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E052'
    if (out/'done.json').exists():
        raise FileExistsError('E052 already completed')
    with numerical_slot(wait=args.wait_turn):
        verify_source(args.snapshot)
        start = time.monotonic()
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E052 expects MPS, found {device}')
        swap, _ = mac_memory()
        prior = json.loads((HERE/'experiments'/'E047'/'done.json').read_text())
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if weights != prior['weights']:
            raise ValueError('Stock checkpoints do not match E047')
        records = [r for r in frozen_frames() if r['role'] == 'dev' and r['family'] == 'ARKitScenes']
        model, _ = ma.load_moge2('moge2_vitl', str(device))
        rows, loops = audit(model, records, 'initial', device, start+180, swap)
        state = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
        if state['step'] != 384 or model.load_state_dict(state['weights'], strict=False).unexpected_keys:
            raise ValueError('Unexpected R158 model state')
        del state
        paired, curl = audit(model, records, 'R158', device, start+180, swap)
        rows.extend(paired)
        loops.extend(curl)
        write_csv(out/'ratios.csv', rows)
        write_csv(out/'loop_errors.csv', loops)
        decision = gate(rows)
        save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                                  weights=weights, inputs={r['id']:r['sha256'] for r in records}, tokens=TOKENS,
                                  rows=len(rows), fit=False, seconds=time.monotonic()-start, **decision,
                                  **memory_report(device)))
        print(f'E052: {len(rows)} matched directional rows; eligible branches={decision["eligible_normal_branches"]}',
              flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
