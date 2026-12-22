"""Attribute a checkpoint's real geometry changes inside its decoder."""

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
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .appearance_intervention import readout
from .checkpoint_geometry import HERE, outcomes
from .distribution_queue import verify_source
from .replay import score_case
from .train_natural_depth import CAPTURE_ROOT, FIT_FILE, TOKENS, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


ARMS = ('initial', 'both_adapted', 'point_adapted', 'neck_adapted')
MASK_ARM = 'adapted_solver_mask'


@torch.inference_mode()
def evaluate(records, device, deadline, swap):
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    tuned = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
    if tuned['step'] != 384:
        raise ValueError('E045 expects R158@384')
    prefixes = ('neck.', 'points_head.', 'mask_head.')
    altered = {prefix: {k: v for k, v in tuned['weights'].items() if k.startswith(prefix)}
               for prefix in prefixes}
    if any(not group for group in altered.values()):
        raise ValueError('The verified checkpoint does not contain all three decoder groups')
    baseline = {prefix: {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in altered[prefix]}
                for prefix in prefixes}
    rows = []
    for r in records:
        assert_resources(deadline, swap)
        for group in baseline.values():
            model.load_state_dict(group, strict=False)
        rgb, depth, camera = frame_arrays(r)
        image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
        encoded = ma.encode(model, image, TOKENS)
        encoded['image_hw'] = depth.shape
        initial = ma.decode(model, encoded)
        mask, gauge = initial['mask'], initial['log_scale']
        results, diagnostics = {}, {}
        results['initial'], diagnostics['initial'] = readout(initial['points'], mask, gauge)
        for name, neck, point in (('point_adapted',False,True), ('neck_adapted',True,False),
                                  ('both_adapted',True,True)):
            model.load_state_dict((altered if neck else baseline)['neck.'], strict=False)
            model.load_state_dict((altered if point else baseline)['points_head.'], strict=False)
            predicted = ma.decode(model, encoded)
            results[name], diagnostics[name] = readout(predicted['points'], mask, gauge)
        model.load_state_dict(altered['mask_head.'], strict=False)
        refreshed = ma.decode(model, encoded)
        torch.testing.assert_close(refreshed['points'], predicted['points'], atol=1e-6, rtol=2e-5)
        results[MASK_ARM], diagnostics[MASK_ARM] = readout(refreshed['points'], refreshed['mask'], gauge)
        detail = dict(panel='s12_development', family=r['family'], scene=r['group'], id=r['id'],
                      tokens=TOKENS, regime='U', role='development', scale='official_RGB_gauge')
        rows.extend(dict(s, **diagnostics[s['arm']]) for s in score_case(detail, depth, camera, results, treated=None))
        print(f'E045 {r["id"]}: decoder factorial and solver mask scored', flush=True)
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E045'
    if (out/'done.json').exists():
        raise FileExistsError('E045 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+180
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E045 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        anchor = json.loads((HERE/'experiments'/'E006'/'done.json').read_text())['anchor_sha256']
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if weights != {'initial': WEIGHT_SHA, 'R158': anchor}:
            raise ValueError('Base or R158 checkpoint changed')
        records = [r for r in frozen_frames() if r['role'] == 'dev']
        rows = evaluate(records, device, deadline, swap)
        summary, effects = outcomes([r for r in rows if r['arm'] in ARMS], arms=ARMS, factors=('neck','point'))
        masks = []
        for r in rows:
            if r['arm'] != MASK_ARM:
                continue
            fixed = next(s for s in rows if s['id'] == r['id'] and s['arm'] == 'both_adapted')
            keys = ('aligned_abs_rel', 'wide_error', 'normal_mae_deg', 'edge_precision', 'edge_recall', 'edge_f1',
                    'coverage', 'focal', 'shift')
            masks.append(dict(family=r['family'], scene=r['scene'], id=r['id'],
                              **{k: r[k]-fixed[k] for k in keys if r.get(k) is not None and fixed.get(k) is not None}))
        for name, data in (('per_scene', rows), ('summary', summary), ('factorial_effects', effects), ('mask_changes', masks)):
            write_csv(out/f'{name}.csv', data)
        save(out/'done.json', dict(code_identity=code_identity(), source_sha256=sha256_file(args.snapshot),
                                  inputs_sha256=sha256_file(FIT_FILE), weights=weights, tokens=TOKENS,
                                  rows=len(rows), seconds=time.monotonic()-start, **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
