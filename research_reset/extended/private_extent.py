"""Factorial test of branch-specific features for a geometric metric readout."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from .angular_extent import ExtentNet, log_width, normalised_rgb, scenes
from .distribution_queue import verify_source
from .factored_gauge import evaluate, fit
from .plane_charts import SEEDS, summarize
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E036'
ARMS = ('shared_pool', 'shared_extent', 'private_pool', 'private_extent')
PANELS = {'familiar': 85329, 'reversed_exposure': 42157, 'blurred_marker': 20149}
TRAIN_SEED, TRAIN_GROUPS = 55321, 128
STEPS, BATCH = 240, 6


class RoutedExtent(ExtentNet):
    def __init__(self, arm):
        super().__init__(arm)
        self.aux = deepcopy(self.features)
        for layer in self.aux:
            if isinstance(layer, nn.Conv2d):
                layer.reset_parameters()

    def components(self, rgb):
        normalised = normalised_rgb(rgb)
        if self.arm.startswith('private'):
            shape_features = self.features(rgb)
            metric_features = self.aux(normalised)
        else:
            shape_features = (self.features(rgb) + self.aux(rgb)) / 2.
            metric_features = (self.features(normalised) + self.aux(normalised)) / 2.
        shape = self.shape(shape_features)[:, 0]
        vote, logits = self.votes(metric_features).unbind(1)
        weights = (4.*logits.flatten(1)).softmax(-1).reshape_as(logits)
        gauge = 1.1 + (vote*weights).sum(dim=(-1, -2))
        if self.arm.endswith('extent'):
            gauge = gauge + .5*math.log(rgb.shape[-2]*rgb.shape[-1]) - log_width(weights)
        return shape, gauge


def gates(summary, pairs):
    result = {(r['arm'], r['family']): r for r in summary}
    relative = {(r['ref'], r['family'], r['metric']): r for r in pairs}
    panel = 'reversed_exposure'
    checks = {}
    for arm in ('private_pool', 'shared_pool'):
        checks[arm] = dict(
            metric=bool(relative[arm, panel, 'abs_rel']['high'] < 0),
            familiar=bool(relative[arm, 'familiar', 'abs_rel']['delta'] <= .02),
            boundaries=bool(relative[arm, panel, 'edge_f1']['delta'] >= -.01),
            normals=bool(relative[arm, panel, 'normal_mae_deg']['delta'] <= 1.),
            response=bool(result['private_extent', panel]['dose_response'] >= .5
                          and relative[arm, panel, 'dose_error']['delta'] < 0),
        )
    return checks


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E036'
    if (out/'done.json').exists():
        raise FileExistsError('E036 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start + 420
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E036 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(study='E036', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__),
                    seeds=list(SEEDS), train_seed=TRAIN_SEED, train_groups=TRAIN_GROUPS, panels=PANELS,
                    steps=STEPS, batch=BATCH, device=str(device), precision='float32')
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('E036 experiment plan differs')
        save(path, plan)
        training = [(rgb, s[2]+dose, s[3]) for s in scenes(TRAIN_SEED, 'train', TRAIN_GROUPS)
                    for rgb, dose in zip(s[:2], (0., s[-1]))]
        training = tuple(torch.from_numpy(np.stack(field)) for field in zip(*training))
        panels = {key: scenes(seed, key, 24) for key, seed in PANELS.items()}
        rows, runs = [], []
        for arm in ARMS:
            for seed in SEEDS:
                model, run = fit(arm, seed, training, plan, device, deadline, swap,
                                 model_factory=RoutedExtent, scratch=SCRATCH)
                observations = evaluate(model, arm, seed, panels, device, deadline, swap)
                runs.append(run)
                rows.extend(observations)
                save(out/f'{arm}_{seed}.json', dict(run, rows=observations))
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
            raise ValueError('Feature routing contrast must preserve initialization and parameter counts')
        extra = ('gauge_error', 'dose_response', 'dose_error', 'centred_shape_drift')
        summary, pairs = summarize(rows, contrast_arm='private_extent',
                                   controls=('private_pool', 'shared_pool', 'shared_extent'), extra_metrics=extra)
        _, shared = summarize(rows, contrast_arm='shared_extent', controls=('shared_pool',), extra_metrics=extra)
        checks = gates(summary, pairs)
        for name, values in (('per_scene', rows), ('summary', summary), ('paired_changes', pairs+shared)):
            write_csv(out/f'{name}.csv', values)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), checks=checks,
                                  gate_passed=all(all(v.values()) for v in checks.values()),
                                  seconds=time.monotonic()-start, **memory_report(device)))
        print(f'E036 matched transfer screen: {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
