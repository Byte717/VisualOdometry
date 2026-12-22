"""Physical camera-rotation supervision with uniform and failure-driven sampling."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, save
from .decoder_adapt import (MODULES, SEEDS, atomic_weights, calibrated_log_depth, corpus, guard,
                            load_real, loss_for, score, source_identity, synthetic, weights)
from .paired_train import CELLS, HELD
from .virtual_camera import model_cpu

ARMS = ('ordinary', 'paired', 'failure_driven')
CELL_NAMES = ('mild_yaw', 'hard_yaw', 'mild_pitch', 'hard_pitch', 'roll', 'coupled')
STRENGTH = np.array([[4, 1, 0], [9, 2, 0], [1, 4, 0], [2, 9, 0], [1, 2, 13], [7, 7, 9]])
TRAIN_TOKENS = 432
FIT_START = 980000
FIT_SIZE = 4096
EVAL_START = 991000


def rigid_rotation(angles):
    a, b, c = np.deg2rad(angles)
    x, y, z = np.cos([a, b, c])
    u, v, w = np.sin([a, b, c])
    yaw = np.array([[x, 0., u], [0., 1., 0.], [-u, 0., x]])
    pitch = np.array([[1., 0., 0.], [0., y, -v], [0., v, y]])
    roll = np.array([[z, -w, 0.], [w, z, 0.], [0., 0., 1.]])
    return torch.from_numpy((roll @ pitch @ yaw).astype(np.float32))


def warp_camera(rgb, z, K, angles):
    """Map target rays back to the source and change axial depth under rotation."""
    h, w = z.shape[-2:]
    y, x = torch.meshgrid((torch.arange(h) + .5) / h,
                          (torch.arange(w) + .5) / w, indexing='ij')
    rotation = rigid_rotation(angles)
    K_target = K.clone()
    K_target[0, 0, 2] = .5
    K_target[0, 1, 2] = .5
    for span in (.89, .82, .75, .68, .60, .52, .44, .35):
        K_target[:, :2, :2] = K[:, :2, :2] / span
        target_ray = torch.stack(((x - .5) / K_target[0, 0, 0],
                                  (y - .5) / K_target[0, 1, 1],
                                  torch.ones_like(x)), -1)
        source_ray = target_ray @ rotation
        ray_z = source_ray[..., 2]
        u = K[0, 0, 0] * source_ray[..., 0] / ray_z + K[0, 0, 2]
        v = K[0, 1, 1] * source_ray[..., 1] / ray_z + K[0, 1, 2]
        on_image = (ray_z > .05) & (u >= .5 / w) & (u <= 1. - .5 / w) & (v >= .5 / h) & (v <= 1. - .5 / h)
        if bool(on_image.all()):
            grid = (2. * torch.stack((u, v), -1) - 1.)[None]
            break
    else:
        # Keep every requested scene. Fall back to a centrally composed identity
        # view when the requested angle cannot be constructed without padding.
        if np.any(angles):
            return warp_camera(rgb, z, K, np.zeros(3))
        raise ValueError('Cannot form a supported centered viewing frustum')
    rotated_rgb = F.grid_sample(rgb, grid, align_corners=False)
    rotated_z = F.grid_sample(z[:, None], grid, mode='nearest', align_corners=False)[:, 0] / ray_z
    return rotated_rgb, rotated_z, K_target, grid, -ray_z.log(), span, bool(np.any(angles))


def ray_pullback(depth, grid):
    # The shared sampler uses four gathers with an MPS-supported backward.
    from .decoder_adapt import warp_depth
    return warp_depth(depth, grid)


def rotate_loss(raw, z, K, grid, correction, arm):
    ordinary, parts = loss_for(raw, z, K, grid, 'ordinary')
    if arm == 'ordinary':
        return ordinary, parts[0], ordinary.new_zeros(())
    predicted, _, _ = calibrated_log_depth(raw['points'], raw['log_scale'], K)
    difference = predicted[1] - ray_pullback(predicted[0], grid) - correction
    scale = difference.mean()
    local = F.smooth_l1_loss(difference - scale, torch.zeros_like(difference), beta=.08)
    paired = scale.abs() + local
    return ordinary + .30 * paired, parts[0], paired


def take_cell(rng, estimates, arm):
    if arm != 'failure_driven':
        return int(rng.integers(len(CELL_NAMES)))
    centered = (estimates - estimates.mean()) / .22
    weight = np.exp(centered - centered.max())
    p = .55 * weight / weight.sum() + .45 / len(weight)
    return int(rng.choice(len(CELL_NAMES), p=p))


def held_views(raw_dev):
    cases = list(raw_dev)
    for i, (sid, ds, (rgb, z, K)) in enumerate(raw_dev):
        axis = STRENGTH[(i+1) % len(CELL_NAMES)] * np.array([1., -1., 1.])
        new_rgb, new_z, new_K, _, _, _, _ = warp_camera(rgb, z, K, axis)
        cases.append((sid + '_rot', ds + '_rot', (new_rgb, new_z, new_K)))
    return cases


def swap_mib():
    status = subprocess.run(['/usr/sbin/sysctl', '-n', 'vm.swapusage'], text=True,
                            check=True, capture_output=True).stdout
    match = re.search(r'used\s*=\s*([\d.]+)([KMG])', status)
    if match is None:
        raise OSError('Cannot read macOS swap usage')
    return float(match[1]) * {'K': 1/1024, 'M': 1., 'G': 1024.}[match[2]]


def adapt(args, arm, seed, fit, dev, out, deadline, stop, initial_swap):
    completed = out / f'{seed}-{arm}.json'
    if completed.exists():
        return True
    device = torch.device('mps')
    guard(device, deadline, preflight=True)
    model, model_sha = model_cpu('b')
    model.to(device).requires_grad_(False)
    for key in MODULES:
        getattr(model, key).requires_grad_(True)
    spatial = list(model.neck.parameters()) + list(model.points_head.parameters())
    scale = list(model.scale_head.parameters())
    optimizer = torch.optim.AdamW([dict(params=spatial, lr=4e-6), dict(params=scale, lr=8e-6)],
                                  weight_decay=.01, foreach=False)
    if not (out / 'baseline.json').exists():
        save(out / 'baseline.json', score(model, dev, device))
    state_path = out / f'{seed}-{arm}.pt'
    curve = []
    ema = np.full((3, len(CELL_NAMES)), .35)
    last_step = 0
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        last_step = state['step']
        curve = state['curve']
        ema = np.asarray(state['ema'], dtype=np.float64)
        for key, values in state['weights'].items():
            getattr(model, key).load_state_dict(values)
        if 'optimizer' in state:
            optimizer.load_state_dict(state['optimizer'])
        del state
    print(f'{args.stage} {seed} {arm} from {last_step} of {args.steps}', flush=True)
    for step in range(last_step, args.steps):
        if stop[0]:
            return False
        rng = np.random.default_rng(np.random.SeedSequence([seed + 121, step]))
        source = min(2, step % 4)
        if source < 2:
            samples = fit[source]
            rgb, label, K = samples[int(rng.integers(len(samples)))]
        else:
            index = int(rng.integers(FIT_SIZE))
            rgb, label, K = synthetic(FIT_START + index, CELLS[index % len(CELLS)])
        cell = take_cell(rng, ema[source], arm)
        direction = rng.choice((-1., 1.), size=3) * rng.uniform(.65, 1.0, 3)
        view, target, target_K, grid, correction, span, did_rotate = warp_camera(rgb, label, K, STRENGTH[cell]*direction)
        images, targets, intrinsics = (torch.cat((a, b)).to(device) for a, b in
                                        ((rgb, view), (label, target), (K, target_K)))
        grid, correction = grid.to(device), correction.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            encoded = ma.encode(model, images, TRAIN_TOKENS)
        raw = ma.decode(model, encoded)
        total, metric, consistency = rotate_loss(raw, targets, intrinsics, grid, correction, arm)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(spatial + scale, 1.)
        d = dict(step=step+1, source=source, cell=CELL_NAMES[cell], crop_span=span,
                 did_rotate=did_rotate, total=float(total.detach().cpu()), metric=float(metric.detach().cpu()),
                 consistency=float(consistency.detach().cpu()), gradient=float(norm.detach().cpu()))
        if not all(np.isfinite(d[k]) for k in ('total', 'metric', 'consistency', 'gradient')):
            raise FloatingPointError(f'Nonfinite rotation training update {d}')
        optimizer.step()
        ema[source, cell] = .92 * ema[source, cell] + .08 * d['metric']
        curve.append(d)
        checkpoint = ((step + 1) % 60 == 0 or step + 1 == args.steps or stop[0])
        if checkpoint:
            if args.stage != 'H28':
                state = dict(weights=weights(model), step=step+1, curve=curve, ema=ema.tolist())
                if step+1 != args.steps:
                    state['optimizer'] = optimizer.state_dict()
                atomic_weights(state_path, state)
                del state
            print(f'{args.stage} {seed} {arm} {step+1}/{args.steps} metric={d["metric"]:.4f} paired={d["consistency"]:.4f}', flush=True)
        if checkpoint or step % 10 == 0:
            guard(device, deadline)
        if checkpoint or step % 30 == 0:
            growth = swap_mib() - initial_swap
            if growth > 512:
                raise MemoryError(f'Rotation training stopped after {growth:.1f} MiB of swap growth')
    summary = dict(arm=arm, seed=seed, baseline_sha=model_sha, steps=args.steps, per_image=score(model, dev, device),
                   resources=guard(device, deadline), swap_mib=swap_mib(),
                   weights_sha=ma.sha256_file(state_path) if state_path.exists() else None)
    if args.stage == 'H28':
        summary['pilot_updates'] = curve
    save(completed, summary)
    return True


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('H28','H29'), default='H29')
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--seconds', type=int, default=14400)
    args = p.parse_args(argv[1:])
    start = time.monotonic()
    deadline = start + args.seconds
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS unavailable')
    guard(torch.device('mps'), deadline, preflight=True)
    initial_swap = swap_mib()
    source = dict(source_identity(), rotation=sha256(Path(__file__).read_bytes()).hexdigest())
    digest = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    if args.stage == 'H29' and not (RUNS / f'H28-{digest}-4' / 'done.json').is_file():
        raise ValueError('Complete the four-step matched pilot with the same source before full training')
    out = RUNS / f'{args.stage}-{digest}-{args.steps}'
    out.mkdir(exist_ok=True)
    fit_rows, held_rows = corpus()
    real = [[load_real(r) for r in fit_rows if r['dataset'] == name]
            for name in sorted({r['dataset'] for r in fit_rows})]
    held = [(r['id'], r['dataset'], load_real(r)) for r in held_rows]
    held.extend((f'sim_{EVAL_START+i}', 'render', synthetic(EVAL_START+i, cell))
                for i, cell in enumerate(HELD))
    dev = held_views(held)
    seeds = SEEDS if args.stage == 'H29' else SEEDS[:1]
    save(out / 'protocol.json', dict(source=source, arms=ARMS, seeds=seeds, steps=args.steps, train_tokens=TRAIN_TOKENS,
                                     train_rows=fit_rows, dev_rows=held_rows,
                                     synthetic_fit=[FIT_START, FIT_START+FIT_SIZE-1],
                                     synthetic_dev=[EVAL_START,EVAL_START+len(HELD)-1],
                                     augmentation_cells=CELL_NAMES, angles=STRENGTH.tolist(),
                                     rule='Uniform direct and paired use the same draws. Adaptive uses within-source EMA and 45% exploration. External sets excluded.'))
    stop = [False]

    def request_stop(*_):
        stop[0] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    append_event(dict(stage=args.stage, status='started', source=digest, epoch_s=time.time()))
    for seed in seeds:
        for arm in ARMS:
            if not adapt(args, arm, seed, real, dev, out, deadline, stop, initial_swap):
                return 130
            torch.mps.empty_cache()
    with (out/'per_frame.csv').open('w', newline='') as stream:
        panel = [('frozen', '', json.loads((out/'baseline.json').read_text()))]
        for seed in seeds:
            for arm in ARMS:
                panel.append((arm, seed, json.loads((out/f'{seed}-{arm}.json').read_text())['per_image']))
        for i, (arm, seed, rows) in enumerate(panel):
            records = [dict(split=('render' if r['family'].startswith('render') else 'real')+
                                  ('_rotated' if r['id'].endswith('_rot') else '_native'),
                            arm=arm, seed=seed, id=r['id'], family=r['family'], group=r['id'],
                            n=r['present'], raw_absrel=r['absrel'], aligned_absrel=r['aligned_absrel'],
                            delta1=r['delta1'], log_bias=r['log_bias'], coverage=r['model_coverage']) for r in rows]
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            if i == 0:
                writer.writeheader()
            writer.writerows(records)
    record = dict(stage=args.stage,status='completed',source=digest,epoch_s=time.time(),wall_s=time.monotonic()-start,
                  steps=args.steps, device='mps', command=list(argv))
    save(out / 'done.json', record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
