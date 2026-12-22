"""Match two RGB depth decoders that differ only in dense log-depth centering."""

import argparse
import json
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
from .distribution_queue import verify_source
from .plane_charts import SEEDS, checkpoint, score, summarize, weights_hash
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E034'
HEIGHT, WIDTH = 40, 60
ARMS = ('ordinary', 'centred')
TRAIN_SEED, TRAIN_SCENES = 46921, 128
PANELS = {'familiar': 40321, 'reversed_exposure': 73143, 'ambiguous': 22531}
STEPS, BATCH, DEADLINE_SECONDS = 192, 6, 420


class GaugeNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.features = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(24, 24, 3, padding=1), nn.SiLU())
        self.shape = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 1, bias=False))
        self.votes = nn.Sequential(nn.Conv2d(24, 24, 5, padding=2), nn.SiLU(),
                                   nn.Conv2d(24, 24, 3, dilation=2, padding=2), nn.SiLU(),
                                   nn.Conv2d(24, 2, 1))
        nn.init.zeros_(self.shape[-1].weight)

    def components(self, rgb):
        features = self.features(rgb)
        shape = self.shape(features)[:, 0]
        vote, logits = self.votes(features).flatten(2).unbind(1)
        gauge = 1.1 + (vote * logits.softmax(-1)).sum(-1)
        return shape, gauge

    def forward(self, rgb):
        shape, gauge = self.components(rgb)
        if self.arm == 'centred':
            shape = shape - shape.mean(dim=(-2, -1), keepdim=True)
        return shape + gauge[:, None, None]


def render(seed, panel, count):
    rng = np.random.default_rng(seed)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    u, v = (x+.5)/WIDTH, (y+.5)/HEIGHT
    cases = []
    for index in range(count):
        foreground = ((u-rng.uniform(.28, .65))/.22)**2 + ((v-.45)/.41)**2 < 1.
        thin = (abs(x-rng.integers(8, WIDTH-8)) <= 1) & (v > .22) & (v < .89)
        ground = .30-.50*v + .10*u
        relative = np.where(thin, -.57, np.where(foreground, -.28+.21*u, ground))
        relative += rng.uniform(-.12, .12)*(v-.5)
        relative -= relative.mean()
        gauge = rng.uniform(.65, 1.55)
        dose = .25 if gauge <= 1.30 else -.25
        phase = rng.uniform(0., 2*np.pi, 2)
        texture = .055*np.sin(14*u+13*v+phase[0]) + .04*np.cos(18*v+phase[1])
        illumination = .27*(gauge-1.1)
        if panel == 'reversed_exposure':
            illumination *= -1.
        if panel == 'ambiguous':
            illumination = rng.uniform(-.12, .12)
        rgb = np.stack((.50 + .67*relative + texture,
                        .42 + illumination + texture + .11*foreground,
                        .32 + .05*texture + .10*thin)).astype(np.float32)
        rgb += rng.normal(0., .016, rgb.shape).astype(np.float32)
        cx, cy = rng.integers(8, WIDTH-8), rng.integers(7, HEIGHT-7)
        marker_distance = np.maximum(abs(x+.5-cx), abs(y+.5-cy))
        views = []
        for level in (gauge, gauge+dose):
            view = rgb.copy()
            if panel != 'ambiguous':
                half_width = 10.8 * np.exp(-level)
                marker = np.clip(half_width+.5-marker_distance, 0., 1.)
                view[2] = view[2]*(1-marker) + .93*marker
            views.append(np.clip(view, 0., 1.))
        support = np.ones_like(thin)
        if index % 3 == 1:
            support = rng.random(relative.shape) < .25
        if index % 3 == 2:
            support = y % 4 == index % 4
        camera = np.array([[36/WIDTH, 0., .5], [0., 36/HEIGHT, .5], [0., 0., 1.]], dtype=np.float32)
        cases.append((views[0], views[1], (relative+gauge).astype(np.float32), support, camera, gauge, dose))
    return cases


def fit(arm, seed, training, plan, device, deadline, swap, *, model_factory=GaugeNet, scratch=SCRATCH):
    torch.manual_seed(seed)
    model = model_factory(arm)
    init = weights_hash(model)
    count = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    draws = torch.Generator().manual_seed(seed + 642)
    path = scratch/f'{arm}-{seed}.pt'
    step, losses = 0, []
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['plan'] != plan or state['init'] != init:
            raise ValueError('Existing metric-level checkpoint has a different plan')
        step, losses = state['step'], state['losses']
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        draws.set_state(state['draws'])

    def preserve():
        checkpoint(path, plan=plan, init=init, step=step, losses=losses, draws=draws.get_state(),
                   weights=model.state_dict(), optimizer=optimizer.state_dict())

    images, depth, mask = training
    budget = plan['steps']
    while step < budget:
        if step % 16 == 0:
            try:
                assert_resources(deadline, swap)
            except (TimeoutError, RuntimeError):
                preserve()
                raise
        idx = torch.randint(len(images), (plan['batch'],), generator=draws)
        available = mask[idx].to(device)
        proposal = model(images[idx].to(device))
        loss = F.smooth_l1_loss(proposal, depth[idx].to(device), beta=.10, reduction='none')
        loss = ((loss*available).sum((-2, -1))/available.sum((-2, -1))).mean()
        if not torch.isfinite(loss):
            preserve()
            raise ArithmeticError(f'Invalid {arm} training loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        losses.append(float(loss.detach()))
        if step % (budget//2) == 0 or step == budget:
            preserve()
            print(f'{plan.get("study", "E034")} {arm} seed={seed} step={step} loss={losses[-1]:.5f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, params=count, init=init, path=str(path), sha256=sha256_file(path))


@torch.inference_mode()
def evaluate(model, arm, seed, panels, device, deadline, swap):
    rows = []
    for family, scenes in panels.items():
        assert_resources(deadline, swap)
        for index, (rgb, changed, gt, _, camera, gauge, dose) in enumerate(scenes):
            point, counterfactual = model(torch.from_numpy(np.stack((rgb, changed))).to(device)).cpu().numpy()
            change = counterfactual-point
            predicted_dose = float(change.mean())
            rows.append(dict(arm=arm, seed=seed, family=family, scene=index,
                             **score(np.exp(point), np.exp(gt), camera),
                             gauge_error=abs(float(point.mean())-gauge),
                             dose_response=predicted_dose/dose,
                             dose_error=abs(predicted_dose/dose-1.),
                             centred_shape_drift=float(abs(change-predicted_dose).mean())))
    return rows


def promotion(summary, comparisons):
    delta = {(r['family'], r['metric']): r for r in comparisons}
    reverse = 'reversed_exposure'
    results = {(r['arm'], r['family']): r for r in summary}
    checks = dict(
        reverse_metric=delta[reverse, 'abs_rel']['high'] < 0,
        familiar_metric=delta['familiar', 'abs_rel']['delta'] <= .02,
        reverse_boundaries=delta[reverse, 'edge_f1']['delta'] >= -.01,
        reverse_normals=delta[reverse, 'normal_mae_deg']['delta'] <= 1.,
        reverse_response=(delta[reverse, 'dose_error']['delta'] < 0
                          and results['centred', reverse]['dose_response'] >= .5),
    )
    return {key: bool(value) for key, value in checks.items()}


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E034'
    if (out/'done.json').exists():
        raise FileExistsError('E034 already completed')
    with numerical_slot(wait=args.wait_turn):
        verify_source(args.snapshot)
        start = time.monotonic()
        deadline = start + DEADLINE_SECONDS
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E034 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__),
                    seeds=list(SEEDS), train_seed=TRAIN_SEED, train_scenes=TRAIN_SCENES, panels=PANELS,
                    steps=STEPS, batch=BATCH, device=str(device), precision='float32')
        plan_path = out/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing E034 plan differs')
        save(plan_path, plan)
        cases = render(TRAIN_SEED, 'train', TRAIN_SCENES)
        training = tuple(torch.from_numpy(np.stack([scene[i] for scene in cases])) for i in (0, 2, 3))
        panels = {key: render(value, key, 24) for key, value in PANELS.items()}
        runs, rows = [], []
        for seed in SEEDS:
            for arm in ARMS:
                model, run = fit(arm, seed, training, plan, device, deadline, swap)
                runs.append(run)
                output = evaluate(model, arm, seed, panels, device, deadline, swap)
                save(out/f'{arm}_{seed}.json', dict(run, rows=output))
                rows.extend(output)
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == s}) != 1 for s in SEEDS):
            raise ValueError('E034 control and candidate initialization differ')
        summary, paired = summarize(rows, contrast_arm='centred', controls=('ordinary',),
                                    extra_metrics=('gauge_error', 'dose_response', 'dose_error', 'centred_shape_drift'))
        checks = promotion(summary, paired)
        for name, data in (('per_scene', rows), ('summary', summary), ('paired_changes', paired)):
            write_csv(out/f'{name}.csv', data)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), checks=checks,
                                  gate_passed=all(checks.values()), seconds=time.monotonic()-start,
                                  **memory_report(device)))
        print(f'E034 transfer screen: {"pass" if all(checks.values()) else "does not advance"} {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
