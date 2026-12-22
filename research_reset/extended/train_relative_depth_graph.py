"""Run one bounded matched test of RGB-only regional log-depth integration."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .depth_distributions import localized_f1
from .distribution_queue import verify_source
from .plane_charts import SEEDS, checkpoint, score, summarize, weights_hash
from .relative_depth_graph import ARMS, RelationalDecoder


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'E030'
HEIGHT, WIDTH = 40, 60
TRAIN_SEED, TRAIN_SCENES = 46151, 96
PANEL_SEEDS = {'familiar': 38321, 'corner_gauge': 71843, 'thin_texture': 19531}
STEPS, BATCH = 128, 6


def render(seed, panel, count):
    rng = np.random.default_rng(seed)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    u, v = (x+.5)/WIDTH, (y+.5)/HEIGHT
    result = []
    for index in range(count):
        cuts_x = np.arange(1, 4)*(WIDTH//4) + rng.integers(-2, 3, 3)
        cuts_y = np.arange(1, 4)*(HEIGHT//4) + rng.integers(-2, 3, 3)
        region = rng.uniform(-.65, .65, (4, 4))[np.searchsorted(cuts_y, y), np.searchsorted(cuts_x, x)]
        gauge = rng.uniform(.65, 1.50)
        angle = rng.uniform(0., 2*np.pi)
        tilt = .16*(np.cos(angle)*(u-.5) + np.sin(angle)*(v-.5))
        width = rng.integers(1, 3) if panel == 'thin_texture' else rng.integers(2, 5)
        occluder = (np.abs(x - rng.integers(8, WIDTH-8)) < width*.5) & (v > .14) & (v < .86)
        truth = gauge + np.where(occluder, -.9 + tilt/2, region + tilt)
        phase = rng.uniform(0., 2*np.pi, 3)
        texture = .055*np.sin(14*u + 12*v + phase[0]) + .03*np.cos(20*v + phase[1])
        if panel == 'thin_texture':
            texture = .10*np.sin(27*u + phase[0])*np.cos(31*v + phase[1]) + .06*np.sin(22*(u+v))
        rgb = np.stack((.5 + .40*region + texture, .38 + .31*occluder + texture,
                        .48 + .13*tilt + .7*texture))
        if panel == 'corner_gauge':
            cy, cx = rng.choice([2, HEIGHT-3]), rng.choice([3, WIDTH-4])
            height, width = 3, 4
        else:
            cy, cx = rng.integers(3, HEIGHT-3), rng.integers(4, WIDTH-4)
            height, width = 6, 8
        patch = (y >= cy-height//2) & (y < cy-height//2+height)
        patch &= (x >= cx-width//2) & (x < cx-width//2+width)
        rgb[1, patch] = .95
        rgb[2, patch] = .16 + .64*(gauge-.65)/.85
        rgb = np.clip(rgb + rng.normal(0., .022, rgb.shape), 0., 1.).astype(np.float32)
        support = np.ones_like(occluder)
        if index % 3 == 1:
            support = rng.random(truth.shape) < .25
        if index % 3 == 2:
            support = y % 4 == index % 4
        distance_squared = (x-cx)**2 + (y-cy)**2
        remote = distance_squared > .65**2 * distance_squared.max()
        focal = rng.uniform(.80, 1.25)
        camera = np.array([[focal/2, 0., .5], [0., focal*WIDTH/(2*HEIGHT), .5], [0., 0., 1.]], dtype=np.float32)
        result.append((rgb, truth.astype(np.float32), support, camera, remote, occluder))
    return result


def assert_resources(deadline, initial_swap):
    if time.monotonic() >= deadline:
        raise TimeoutError('Regional graph study reached its compute deadline')
    swap, free = mac_memory()
    if free < 25 or swap-initial_swap > 512:
        raise RuntimeError(f'Memory limit: free {free}%, additional swap {swap-initial_swap} MiB')


def train(arm, seed, data, plan, device, deadline, swap):
    torch.manual_seed(seed)
    model = RelationalDecoder(arm)
    init = weights_hash(model)
    params = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    random = torch.Generator().manual_seed(seed + 199)
    path = SCRATCH / f'{arm}-{seed}.pt'
    step, trace = 0, []
    if path.exists():
        prior = torch.load(path, map_location='cpu', weights_only=True)
        if prior['plan'] != plan or prior['init'] != init:
            raise ValueError('Refusing to resume a mismatched graph checkpoint')
        step, trace = prior['step'], prior['trace']
        model.load_state_dict(prior['model'])
        opt.load_state_dict(prior['optimizer'])
        random.set_state(prior['sampler'])

    def preserve():
        checkpoint(path, plan=plan, init=init, step=step, trace=trace, sampler=random.get_state(),
                   model=model.state_dict(), optimizer=opt.state_dict())

    images, labels, mask = data
    while step < STEPS:
        if step % 16 == 0:
            try:
                assert_resources(deadline, swap)
            except (TimeoutError, RuntimeError):
                preserve()
                raise
        ids = torch.randint(len(images), (BATCH,), generator=random)
        pred = model(images[ids].to(device))
        support = mask[ids].to(device)
        pixel_loss = F.smooth_l1_loss(pred, labels[ids].to(device), beta=.10, reduction='none')
        loss = ((pixel_loss*support).sum((-2, -1)) / support.sum((-2, -1))).mean()
        if not torch.isfinite(loss):
            preserve()
            raise ArithmeticError(f'Invalid {arm} loss at step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        step += 1
        trace.append(float(loss.detach()))
        if step % 64 == 0:
            preserve()
            print(f'E030 {arm} seed={seed} step={step}: {trace[-1]:.5f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, params=params, init=init, path=str(path), sha256=sha256_file(path))


@torch.inference_mode()
def evaluate(model, arm, seed, panels, device, deadline, swap):
    rows = []
    for panel, cases in panels.items():
        assert_resources(deadline, swap)
        for i, (rgb, truth, _, calibration, far, occluder) in enumerate(cases):
            estimate = model(torch.from_numpy(rgb)[None].to(device))[0].exp().cpu().numpy()
            depth = np.exp(truth)
            rows.append(dict(arm=arm, family=panel, seed=seed, scene=i, protocol='synthetic_RGB_U_raw_and_aligned',
                             **score(estimate, depth, calibration), remote_pixels=int(far.sum()),
                             remote_abs_rel=float(np.abs(estimate[far]/depth[far]-1).mean()),
                             occluder_f1=localized_f1(estimate, depth, occluder)))
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E030'
    if (out / 'done.json').exists():
        raise FileExistsError('E030 already complete')
    verify_source(args.snapshot)
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E030 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(start+600, swap)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        plan = dict(study='E030', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), torch=str(torch.__version__),
                    seeds=list(SEEDS), train_seed=TRAIN_SEED, train_scenes=TRAIN_SCENES, panels=PANEL_SEEDS,
                    steps=STEPS, batch=BATCH, device=str(device), precision='float32')
        plan_path = out/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing E030 plan differs')
        save(plan_path, plan)
        fitting = render(TRAIN_SEED, 'train', TRAIN_SCENES)
        data = tuple(torch.from_numpy(np.stack(field)) for field in list(zip(*fitting))[:3])
        panels = {name: render(seed, name, 24) for name, seed in PANEL_SEEDS.items()}
        runs, rows = [], []
        for arm in ARMS:
            for seed in SEEDS:
                model, run = train(arm, seed, data, plan, device, start+600, swap)
                observations = evaluate(model, arm, seed, panels, device, start+600, swap)
                save(out/f'{arm}_{seed}.json', dict(run, rows=observations))
                runs.append(run)
                rows.extend(observations)
                del model
        if len({r['params'] for r in runs}) != 1 or any(
                len({r['init'] for r in runs if r['seed'] == seed}) != 1 for seed in SEEDS):
            raise ValueError('Arms differ at initialization')
        summaries, comparisons = summarize(rows, contrast_arm='graph', controls=('ordinary', 'one_round'),
                                           extra_metrics=('remote_abs_rel', 'occluder_f1'))
        for name, records in (('per_scene', rows), ('summary', summaries), ('paired_changes', comparisons)):
            write_csv(out/f'{name}.csv', records)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows),
                                  wall_seconds=time.monotonic()-start, **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
