"""Independent procedural replication of private pooled metric features."""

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
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from .angular_extent import scenes as single_marker
from .distribution_queue import verify_source
from .factored_gauge import evaluate, fit, render
from .private_extent import RoutedExtent
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E037'
ARMS = ('shared_pool', 'shared_dense', 'private_pool')
SEEDS = (11117, 27311, 61817, 91457, 30529)
PANELS = {'single_reference': 71957, 'two_references': 11053, 'occluded_reference': 23057}
TRAIN_SEEDS, TRAIN_GROUPS = (17273, 67651), 128
STEPS, BATCH = 320, 6
ENDPOINTS = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_precision', 'edge_recall', 'edge_f1',
             'normal_mae_deg', 'wide_error', 'gauge_error', 'dose_response', 'dose_error', 'centred_shape_drift')


class PrivatePoolStudy(RoutedExtent):
    def forward(self, rgb):
        if self.arm != 'shared_dense':
            return super().forward(rgb)
        raw, gauge = self.components(rgb)
        return raw + gauge[:, None, None]


def dual_marker(seed, panel, count, keep=(0, 1)):
    rng = np.random.default_rng(seed+83)
    result = []
    for rgb, _, gt, support, camera, gauge, dose in render(seed, 'ambiguous', count):
        h, w = gt.shape
        y, x = np.indices((h, w), dtype=np.float32)
        left, right = rng.integers(8, w//2-8), rng.integers(w//2+8, w-8)
        lower, upper = rng.integers(8, h-8, 2)
        square = np.maximum(abs(y+.5-lower), abs(x+.5-left))
        disk = np.hypot(y+.5-upper, x+.5-right)
        sign = 1. if panel == 'train' else -1.
        gain = rng.uniform(.73, .82, (3, 1, 1))
        rgb_tilt = rng.uniform(-.05, .05, (3, 1, 1))
        offset = .10 + sign*.17*(gauge-1.1) + rgb_tilt
        occluded = rng.integers(2) if panel == 'occluded_reference' else -1
        views = []
        for level in (gauge, gauge+dose):
            photo = rgb.copy()
            for index, (distance, nominal, channel) in enumerate(((square, 11.5, 2), (disk, 7.5, 1))):
                if index == occluded or index not in keep:
                    continue
                footprint = np.clip(nominal*np.exp(-level)+.5-distance, 0., 1.)
                photo[channel] += (.94-photo[channel])*footprint
            views.append(np.clip(photo*gain + offset, 0., 1.).astype(np.float32))
        result.append((views[0], views[1], gt, support, camera, gauge, dose))
    return result


def analyse(rows):
    by = defaultdict(dict)
    for r in rows:
        by[r['arm'], r['family']][r['seed'], r['scene']] = r
    rng = np.random.default_rng(72321)
    seed_draw = rng.integers(len(SEEDS), size=(4000, len(SEEDS), 1))
    scene_draw = rng.integers(24, size=(4000, 1, 24))
    summary, contrasts, checks = [], [], {}
    for (arm, family), records in by.items():
        summary.append(dict(arm=arm, family=family, seeds=len(SEEDS), scenes=24,
                            **{metric: float(np.mean([r[metric] for r in records.values()]))
                               for metric in ENDPOINTS}))
        if arm == 'private_pool':
            continue
        candidate = by['private_pool', family]
        outcomes, deltas = {}, {}
        for metric in ENDPOINTS:
            d = np.array([candidate[s, j][metric]-records[s, j][metric] for s in SEEDS for j in range(24)])
            d = d.reshape(len(SEEDS), 24)
            low, high = np.quantile(d[seed_draw, scene_draw].mean(axis=(1, 2)), [.025, .975])
            deltas[metric] = float(d.mean())
            outcomes[metric] = float(high)
            contrasts.append(dict(arm='private_pool', ref=arm, family=family, metric=metric,
                                  delta=float(d.mean()), low=float(low), high=float(high)))
        if family != 'occluded_reference':
            response = float(np.mean([r['dose_response'] for r in candidate.values()]))
            checks[f'{family}/{arm}'] = dict(metric=outcomes['abs_rel'] < 0,
                                           boundaries=deltas['edge_f1'] >= -.01,
                                           normals=deltas['normal_mae_deg'] <= 1.,
                                           response=response >= .5 and deltas['dose_error'] <= 0)
    return summary, contrasts, checks


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E037'
    if (out/'done.json').exists():
        raise FileExistsError('E037 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+540
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E037 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(study='E037', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__), seeds=list(SEEDS),
                    train_seeds=list(TRAIN_SEEDS), train_groups_per_family=TRAIN_GROUPS, panels=PANELS,
                    steps=STEPS, batch=BATCH, device=str(device), precision='float32')
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Existing E037 plan differs')
        save(path, plan)
        train = single_marker(TRAIN_SEEDS[0], 'train', TRAIN_GROUPS) + dual_marker(TRAIN_SEEDS[1], 'train', TRAIN_GROUPS)
        pairs = [(rgb, scene[2]+dose, scene[3]) for scene in train
                 for rgb, dose in zip(scene[:2], (0., scene[-1]))]
        data = tuple(torch.from_numpy(np.stack(field)) for field in zip(*pairs))
        panels = {'single_reference': single_marker(PANELS['single_reference'], 'reversed_exposure', 24)}
        for key in ('two_references', 'occluded_reference'):
            panels[key] = dual_marker(PANELS[key], key, 24)
        runs, rows = [], []
        for arm in ARMS:
            for seed in SEEDS:
                model, run = fit(arm, seed, data, plan, device, deadline, swap,
                                 model_factory=PrivatePoolStudy, scratch=SCRATCH)
                observations = evaluate(model, arm, seed, panels, device, deadline, swap)
                runs.append(run)
                rows.extend(observations)
                save(out/f'{arm}_{seed}.json', dict(run, rows=observations))
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == s}) != 1 for s in SEEDS):
            raise ValueError('E037 private pooling and ordinary controls must match initial tensors')
        summary, contrasts, checks = analyse(rows)
        for name, observations in (('per_scene', rows), ('summary', summary), ('paired_changes', contrasts)):
            write_csv(out/f'{name}.csv', observations)
        advance = all(all(outcomes.values()) for outcomes in checks.values())
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), checks=checks,
                                  gate_passed=advance, seconds=time.monotonic()-start, **memory_report(device)))
        print(f'E037 transfer screen: {"pass" if advance else "does not advance"} {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
