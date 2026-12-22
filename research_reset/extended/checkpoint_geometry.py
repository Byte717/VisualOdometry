"""Checkpoint-factor interventions for RGB-only MoGe-2 geometry."""

import argparse
from collections import defaultdict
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
from .distribution_queue import verify_source
from .replay import score_case
from .train_natural_depth import CAPTURE_ROOT, FIT_FILE, TOKENS, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
ARMS = ('initial', 'R158', 'initial_encoder_adapted_head', 'adapted_encoder_initial_head')
METRICS = ('aligned_abs_rel', 'edge_f1', 'normal_mae_deg', 'wide_error', 'wide_order_error',
           'common_coverage', 'coverage')


def outcomes(rows, *, arms=ARMS, factors=('encoder', 'head')):
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row['family'], row['scene']][row['arm']] = row
    result, effects = [], []
    weights = {
        factors[0]+'_main': (-.5, .5, -.5, .5),
        factors[1]+'_main': (-.5, .5, .5, -.5),
        'interaction': (1., 1., -1., -1.),
    }
    for family in ('ARKitScenes', 'Argoverse2'):
        units = [group for (name, _), group in by_group.items() if name == family]
        if len(units) != 4 or any(set(group) != set(arms) for group in units):
            raise ValueError(f'Incomplete four-arm E044 match for {family}')
        records = {arm: dict(arm=arm, family=family, groups=len(units)) for arm in arms}
        for metric in METRICS:
            if any(group[arm].get(metric) is None for group in units for arm in arms):
                continue
            values = np.array([[group[arm][metric] for arm in arms] for group in units])
            for arm, value in zip(arms, values.mean(axis=0)):
                records[arm][metric] = float(value)
            for name, vector in weights.items():
                differences = values @ np.array(vector)
                resample = np.random.default_rng(88291).integers(len(units), size=(4000,len(units)))
                low, high = np.quantile(differences[resample].mean(axis=1), [.025, .975])
                effects.append(dict(family=family, effect=name, metric=metric, groups=len(units),
                                    delta=float(differences.mean()), low=float(low), high=float(high)))
        result.extend(records.values())
    return result, effects


@torch.inference_mode()
def trial(records, device, deadline, swap):
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    base, cases = {}, []
    for row in records:
        assert_resources(deadline, swap)
        rgb, depth, camera = frame_arrays(row)
        image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
        encoded = ma.encode(model, image, TOKENS)
        encoded['image_hw'] = depth.shape
        outputs = ma.decode(model, encoded)
        z, _ = readout(outputs['points'], outputs['mask'], outputs['log_scale'])
        base[row['id']] = dict(feature=encoded, scale=outputs['log_scale'], initial=z)
        cases.append((row, rgb, depth, camera))
    tuned = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
    if tuned['step'] != 384:
        raise ValueError('E044 expects the verified R158@384 checkpoint')
    frozen_head_keys = [key for key in tuned['weights'] if not key.startswith('encoder.')]
    original = model.state_dict()
    old_head = {key: original[key].detach().cpu().clone() for key in frozen_head_keys}
    del original
    unexpected = model.load_state_dict(tuned['weights'], strict=False).unexpected_keys
    if unexpected:
        raise ValueError(f'Unknown R158 checkpoint keys: {unexpected}')
    del tuned
    adapted_encodings, results = {}, {}
    for row, rgb, truth, _ in cases:
        assert_resources(deadline, swap)
        sid = row['id']
        official = base[sid]
        image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
        adapted = ma.encode(model, image, TOKENS)
        adapted['image_hw'] = truth.shape
        adapted_encodings[sid] = adapted
        results[sid] = {'initial': official['initial']}
        for name, enc in (('R158', adapted), ('initial_encoder_adapted_head', official['feature'])):
            decoded = ma.decode(model, enc)
            results[sid][name] = readout(decoded['points'], decoded['mask'], official['scale'])[0]
    model.load_state_dict(old_head, strict=False)
    del old_head
    rows = []
    for row, _, truth, camera in cases:
        assert_resources(deadline, swap)
        sid = row['id']
        decoded = ma.decode(model, adapted_encodings[sid])
        results[sid]['adapted_encoder_initial_head'] = readout(decoded['points'], decoded['mask'], base[sid]['scale'])[0]
        detail = dict(panel='s12_development', family=row['family'], scene=row['group'],
                      id=sid, tokens=TOKENS, regime='U', role='development', scale='official_RGB_gauge')
        rows.extend(score_case(detail, truth, camera, results[sid], treated=None))
        print(f'E044 {sid}: all four component combinations scored', flush=True)
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E044'
    if (out/'done.json').exists():
        raise FileExistsError('E044 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+180
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        compat.install()
        dev = select_device('mps')
        if dev.type != 'mps':
            raise RuntimeError(f'E044 expects MPS, discovered {dev}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        anchor = json.loads((HERE/'experiments'/'E006'/'done.json').read_text())['anchor_sha256']
        weights = {'initial':sha256_file(ma.CHECKPOINTS['moge2_vitl']), 'R158':sha256_file(CAPTURE_ROOT)}
        if weights != {'initial': WEIGHT_SHA, 'R158': anchor}:
            raise ValueError('Missing verified original or R158 checkpoint')
        records = [r for r in frozen_frames() if r['role'] == 'dev']
        rows = trial(records, dev, deadline, swap)
        summary, effects = outcomes(rows)
        for name, records in (('per_scene',rows),('summary',summary),('factorial_effects',effects)):
            write_csv(out/f'{name}.csv', records)
        save(out/'done.json', dict(code_identity=code_identity(), source_sha256=sha256_file(args.snapshot),
                                  inputs_sha256=sha256_file(FIT_FILE), weights=weights, tokens=TOKENS,
                                  arms=list(ARMS), rows=len(rows), seconds=time.monotonic()-start,
                                  **memory_report(dev)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
