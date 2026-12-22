"""Test a learned angular measurement against ordinary pooled metric cues."""

import argparse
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
from .distribution_queue import verify_source
from .factored_gauge import GaugeNet, evaluate, fit, render
from .plane_charts import SEEDS, summarize
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E035'
ARMS = ('raw_pool', 'normalised_pool', 'extent')
PANELS = {'familiar': 83477, 'reversed_exposure': 50491, 'blurred_marker': 97151}
TRAIN_SEED, TRAIN_GROUPS = 38517, 128
STEPS, BATCH = 240, 6


def normalised_rgb(rgb):
    residual = rgb - rgb.mean(dim=(-2, -1), keepdim=True)
    variance = residual.square().mean(dim=(-2, -1), keepdim=True)
    return residual / variance.clamp_min(.015**2).sqrt()


def log_width(weights):
    height, width = weights.shape[-2:]
    x = torch.arange(width, dtype=weights.dtype, device=weights.device)
    y = torch.arange(height, dtype=weights.dtype, device=weights.device)
    marginals = (weights.sum(-2), weights.sum(-1))
    variances = [(mass * (coord-(mass*coord).sum(-1, keepdim=True)).square()).sum(-1)
                 for mass, coord in zip(marginals, (x, y))]
    return .25 * sum(torch.log1p(12 * variance) for variance in variances)


class ExtentNet(GaugeNet):
    def __init__(self, arm):
        super().__init__(arm)
        nn.init.zeros_(self.votes[-1].weight)
        nn.init.zeros_(self.votes[-1].bias)

    def components(self, rgb):
        shape = self.shape(self.features(rgb))[:, 0]
        metric_rgb = rgb if self.arm == 'raw_pool' else normalised_rgb(rgb)
        vote, logits = self.votes(self.features(metric_rgb)).unbind(1)
        weights = (4.*logits.flatten(1)).softmax(-1).reshape_as(logits)
        gauge = 1.1 + (vote*weights).sum(dim=(-1, -2))
        if self.arm == 'extent':
            gauge = gauge + .5*math.log(rgb.shape[-2]*rgb.shape[-1]) - log_width(weights)
        return shape, gauge

    def forward(self, rgb):
        shape, gauge = self.components(rgb)
        return shape - shape.mean(dim=(-2, -1), keepdim=True) + gauge[:, None, None]


def scenes(seed, panel, count):
    choice = np.random.default_rng(seed + 14)
    data = []
    for base, _, first_depth, mask, k, gauge, dose in render(seed, 'ambiguous', count):
        height, width = first_depth.shape
        x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        cx, cy = choice.integers(8, width-8), choice.integers(8, height-8)
        distance = np.maximum(abs(x+.5-cx), abs(y+.5-cy))
        sign = -1. if panel in ('reversed_exposure', 'blurred_marker') else 1.
        gain = choice.uniform(.76, .82, (3, 1, 1))
        offset = .10 + (sign*.18*(gauge-1.1)) + choice.uniform(-.01, .01, (3, 1, 1))
        tint = choice.uniform(.87, .96)
        both = []
        for level in (gauge, gauge+dose):
            volume = np.clip(12*np.exp(-level) + .5 - distance, 0., 1.)
            if panel == 'blurred_marker':
                volume = cv2.GaussianBlur(volume, (5, 5), 1.05)
            original = base.copy()
            original[2] += volume * (tint-original[2])
            # Both levels see the same per-channel exposure perturbation.
            both.append(np.clip(gain*original + offset, 0., 1.).astype(np.float32))
        data.append((both[0], both[1], first_depth, mask, k, gauge, dose))
    return data


def gate(summary, comparisons):
    result = {(r['arm'], r['family']): r for r in summary}
    deltas = {(r['ref'], r['family'], r['metric']): r for r in comparisons}
    panel = 'reversed_exposure'
    by_control = {}
    for arm in ('raw_pool', 'normalised_pool'):
        by_control[arm] = dict(
            metric=bool(deltas[arm, panel, 'abs_rel']['high'] < 0),
            familiar=bool(deltas[arm, 'familiar', 'abs_rel']['delta'] <= .02),
            boundaries=bool(deltas[arm, panel, 'edge_f1']['delta'] >= -.01),
            normals=bool(deltas[arm, panel, 'normal_mae_deg']['delta'] <= 1.),
            response=bool(result['extent', panel]['dose_response'] >= .5
                          and deltas[arm, panel, 'dose_error']['delta'] < 0),
        )
    return by_control


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E035'
    if (out/'done.json').exists():
        raise FileExistsError('E035 already completed')
    with numerical_slot(wait=args.wait_turn):
        started = time.monotonic()
        deadline = started+420
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E035 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(study='E035', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__), seeds=list(SEEDS),
                    train_seed=TRAIN_SEED, train_groups=TRAIN_GROUPS, panels=PANELS, steps=STEPS,
                    batch=BATCH, device=str(device), precision='float32')
        plan_path = out/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing E035 plan differs')
        save(plan_path, plan)
        cases = scenes(TRAIN_SEED, 'train', TRAIN_GROUPS)
        pairs = [(rgb, scene[2]+dose, scene[3]) for scene in cases
                 for rgb, dose in zip(scene[:2], (0., scene[-1]))]
        training = tuple(torch.from_numpy(np.stack(field)) for field in zip(*pairs))
        panels = {panel: scenes(seed, panel, 24) for panel, seed in PANELS.items()}
        runs, rows = [], []
        for arm in ARMS:
            for seed in SEEDS:
                model, run = fit(arm, seed, training, plan, device, deadline, swap,
                                 model_factory=ExtentNet, scratch=SCRATCH)
                observations = evaluate(model, arm, seed, panels, device, deadline, swap)
                save(out/f'{arm}_{seed}.json', dict(run, rows=observations))
                runs.append(run)
                rows.extend(observations)
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
            raise ValueError('E035 does not preserve matched initialization')
        summary, paired = summarize(rows, contrast_arm='extent', controls=('raw_pool', 'normalised_pool'),
                                    extra_metrics=('gauge_error', 'dose_response', 'dose_error', 'centred_shape_drift'))
        checks = gate(summary, paired)
        for name, observations in (('per_scene', rows), ('summary', summary), ('paired_changes', paired)):
            write_csv(out/f'{name}.csv', observations)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), checks=checks,
                                  gate_passed=all(all(v.values()) for v in checks.values()),
                                  seconds=time.monotonic()-started, **memory_report(device)))
        print(f'E035 matched transfer screen: {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
