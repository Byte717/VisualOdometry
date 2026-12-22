"""Matched RGB cue composition with a learned shared metric ambiguity."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from .angular_extent import normalised_rgb
from .distribution_queue import verify_source
from .factored_gauge import render
from .metric_evidence import posterior
from .plane_charts import SEEDS, checkpoint, score, summarize, weights_hash
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'E039'
ARMS = ('ordinary', 'correlated')
PANELS = {'clean': 32119, 'noisy': 78233, 'partial': 48151, 'absent': 93179}
TRAIN_SCENES, TRAIN_SEED, STEPS, BATCH = 160, 65137, 240, 6


class CueNet(nn.Module):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = candidate
        self.shape = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(24, 1, 3, padding=1))
        self.cues = nn.Sequential(nn.Conv2d(3, 24, 5, padding=2), nn.SiLU(),
                                  nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
                                  nn.Conv2d(24, 5, 1))
        self.prior_mean = nn.Parameter(torch.tensor(1.1))
        self.prior_strength = nn.Parameter(torch.tensor(1.))
        nn.init.zeros_(self.shape[-1].weight)
        nn.init.zeros_(self.shape[-1].bias)
        nn.init.zeros_(self.cues[-1].weight)
        nn.init.zeros_(self.cues[-1].bias)

    def forward(self, rgb):
        shape = self.shape(rgb)[:, 0]
        shape = shape-shape.mean(dim=(-2, -1), keepdim=True)
        regions = torch.cat(rgb.chunk(2, dim=-1), dim=0)
        maps = self.cues(normalised_rgb(regions)).flatten(2)
        attention = maps[:, :1].softmax(-1)
        evidence = (maps[:, 1:]*attention).sum(-1).reshape(2, len(rgb), 4).transpose(0, 1)
        vote, precision, visibility, common_variance = evidence.unbind(-1)
        precision = F.softplus(precision) + .02
        tau2 = .05 * F.softplus(common_variance.mean(-1)) + .002
        prior_precision = F.softplus(self.prior_strength) + .02
        vote = vote + 1.1
        mean, variance = posterior(vote, precision, visibility.sigmoid(),
                                   tau2 if self.candidate else 0., self.prior_mean, prior_precision)
        if not self.candidate:
            variance = variance+tau2
        return shape+mean[:, None, None], mean, variance, visibility


def scenes(seed, panel, count):
    rng = np.random.default_rng(seed+94)
    cases = []
    for index, (image, _, depth, support, camera, g, dose) in enumerate(render(seed, 'ambiguous', count)):
        h, w = depth.shape
        y, x = np.indices((h, w), dtype=np.float32)
        present = np.ones(2, dtype=np.float32)
        if panel == 'absent' or (panel == 'train' and index % 8 == 7):
            present[:] = 0.
        elif panel == 'partial' or (panel == 'train' and index % 8 in (4, 5, 6)):
            present[int(rng.integers(2))] = 0.
        noisy = (panel == 'noisy') or (panel in ('train', 'partial') and index % 2 == 1)
        common = rng.normal(0., .23 if noisy else .04)
        scatter = common + rng.normal(0., .05, 2)
        cx1, cx2, cy1, cy2 = rng.integers(8, w//2-8), rng.integers(w//2+8, w-8), *rng.integers(8, h-8, 2)
        distances = (np.maximum(abs(x+.5-cx1), abs(y+.5-cy1)), np.hypot(x+.5-cx2, y+.5-cy2))
        views = []
        for level in (g, g+dose):
            rgb = image.copy()
            for visible, radius, distance, shift, channel in zip(present, (12., 9.), distances, scatter, (2, 1)):
                alpha = visible*np.clip(radius*np.exp(-level-shift)+.5-distance, 0., 1.)
                if noisy:
                    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.05)
                rgb[channel] += (.94-rgb[channel])*alpha
            views.append(rgb)
        cases.append((views[0], views[1], depth, support, camera, g, dose, present))
    return cases


def gaussian_nll(mean, variance, target):
    return .5*((mean-target).square()/variance + variance.log() + math.log(2*math.pi))


def fit(arm, seed, arrays, device, plan, deadline, swap):
    torch.manual_seed(seed)
    model = CueNet(arm == 'correlated')
    init = weights_hash(model)
    params = sum(p.numel() for p in model.parameters())
    model.to(device)
    rng = torch.Generator().manual_seed(seed+124)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    path = SCRATCH/f'{arm}-{seed}.pt'
    step, trace = 0, []
    if path.exists():
        old = torch.load(path, map_location='cpu', weights_only=True)
        if old['plan'] != plan or old['init'] != init:
            raise ValueError('E039 checkpoint plan mismatch')
        model.load_state_dict(old['weights'])
        opt.load_state_dict(old['optimizer'])
        rng.set_state(old['rng'])
        step, trace = old['step'], old['trace']

    def preserve():
        checkpoint(path, plan=plan, init=init, step=step, trace=trace, rng=rng.get_state(),
                   weights=model.state_dict(), optimizer=opt.state_dict())

    while step < STEPS:
        if step % 16 == 0:
            try:
                assert_resources(deadline, swap)
            except (TimeoutError, RuntimeError):
                preserve()
                raise
        ids = torch.randint(len(arrays[0]), (BATCH,), generator=rng)
        rgb, truth, mask, gauge, visible = (a[ids].to(device) for a in arrays)
        depth, mean, variance, logits = model(rgb)
        pixel = F.smooth_l1_loss(depth, truth, beta=.10, reduction='none')
        point = ((pixel*mask).sum((-2, -1))/mask.sum((-2, -1))).mean()
        objective = (point + .05*gaussian_nll(mean, variance, gauge).mean()
                     + .03*F.binary_cross_entropy_with_logits(logits, visible))
        if not torch.isfinite(objective):
            preserve()
            raise ArithmeticError(f'E039 nonfinite loss in {arm}')
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        step += 1
        trace.append(float(objective.detach()))
        if step % 120 == 0:
            preserve()
            print(f'E039 {arm} seed={seed} step={step} loss={trace[-1]:.5f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, params=params, init=init, path=str(path), sha256=sha256_file(path))


@torch.inference_mode()
def evaluate(model, arm, seed, panels, device, deadline, swap):
    rows = []
    for family, cases in panels.items():
        assert_resources(deadline, swap)
        for index, (rgb, paired, gt, _, camera, g, dose, visible) in enumerate(cases):
            depth, mean, variance, visibility = model(torch.from_numpy(np.stack((rgb, paired))).to(device))
            mean, var = mean.cpu().numpy(), float(variance[0])
            error = float(mean[0]-g)
            width = 2*1.6448536269514722*math.sqrt(var)
            rows.append(dict(arm=arm, seed=seed, family=family, scene=index,
                             **score(depth[0].exp().cpu().numpy(), np.exp(gt), camera),
                             nll_gauge=.5*(error**2/var+math.log(2*math.pi*var)), gauge_width=width,
                             gauge_coverage=float(abs(error) <= width/2),
                             dose_response=float((mean[1]-mean[0])/dose),
                             visibility_brier=float(np.mean((visibility[0].sigmoid().cpu().numpy()-visible)**2))))
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E039'
    if (out/'done.json').exists():
        raise FileExistsError('E039 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+540
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E039 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(study='E039', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__), seeds=list(SEEDS),
                    panels=PANELS, steps=STEPS, batch=BATCH, train_seed=TRAIN_SEED, train_scenes=TRAIN_SCENES,
                    device=str(device), precision='float32')
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('E039 run identity differs')
        save(path, plan)
        fitting = scenes(TRAIN_SEED, 'train', TRAIN_SCENES)
        fit_pairs = [(rgb, depth+shift, mask, np.float32(gauge+shift), visible)
                     for first, second, depth, mask, _, gauge, dose, visible in fitting
                     for rgb, shift in ((first, 0.), (second, dose))]
        arrays = tuple(torch.from_numpy(np.stack(series)) for series in zip(*fit_pairs))
        panels = {key: scenes(value, key, 24) for key, value in PANELS.items()}
        runs, rows = [], []
        for arm in ARMS:
            for seed in SEEDS:
                model, run = fit(arm, seed, arrays, device, plan, deadline, swap)
                observations = evaluate(model, arm, seed, panels, device, deadline, swap)
                save(out/f'{arm}_{seed}.json', dict(run, rows=observations))
                rows.extend(observations)
                runs.append(run)
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == s}) != 1 for s in SEEDS):
            raise ValueError('E039 control must preserve parameter count and initialization')
        extra = ('nll_gauge', 'gauge_width', 'gauge_coverage', 'dose_response', 'visibility_brier')
        summary, paired = summarize(rows, contrast_arm='correlated', controls=('ordinary',), extra_metrics=extra)
        values = {(r['family'], r['metric']): r for r in paired}

        def delta(family, metric):
            return values[family, metric]['delta']
        checks = dict(noisy_raw=bool(values['noisy', 'abs_rel']['high'] < 0),
                      noisy_nll=bool(delta('noisy', 'nll_gauge') < 0),
                      partial_nll=bool(delta('partial', 'nll_gauge') < 0),
                      geometry=all(delta(p, 'abs_rel') <= .02 and delta(p, 'edge_f1') >= -.01
                                   and delta(p, 'normal_mae_deg') <= 1. for p in ('clean', 'partial')))
        for name, records in (('per_scene', rows), ('summary', summary), ('paired_changes', paired)):
            write_csv(out/f'{name}.csv', records)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), checks=checks,
                                  gate_passed=all(checks.values()), seconds=time.monotonic()-start,
                                  **memory_report(device)))
        print(f'E039 transfer screen: {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
