"""Matched RGB-only MoGe-2 decoder adaptation with crop-consistency supervision."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import resource
import signal
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from depthModelMax.v5.config import code_identity
from ..confirm_camera import rows as confirmation_rows
from ..resources import guard_thermal
from ..run import RUNS, append_event, quality, save
from .paired_train import CELLS, HELD, render
from .virtual_camera import model_cpu

STAGED = data.RESEARCH / '.scratch' / 'research_reset_s11' / 'extra'
PROVENANCE = data.ROOT / 'research_reset' / 'architecture_v1' / 's11' / 'extra_manifest.json'
ARMS = ('ordinary', 'paired')
SEEDS = (613, 1907)
RESOLUTION = 196
TOKENS = 256
MODULES = ('neck', 'points_head', 'scale_head')
CHECKPOINT_EVERY = 40
SOURCE_FILES = (
    Path(__file__), Path(__file__).with_name('paired_train.py'),
    Path(__file__).with_name('virtual_camera.py'), Path(ma.__file__),
)


def source_identity():
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in SOURCE_FILES}


def corpus():
    rows = json.loads(PROVENANCE.read_text())
    reserved = confirmation_rows()
    for field in ('id', 'sample_id', 'rgb_sha256', 'scene'):
        if {r[field] for r in rows} & {r[field] for r in reserved}:
            raise ValueError(f'Training cohort intersects the 40 frozen scenes by {field}')
    groups = {(r['dataset'], r['scene']) for r in rows}
    if len(rows) != 18 or len(groups) != len(rows) or any(r['role'] != 'train' for r in rows):
        raise ValueError('The S11 expansion training cohort does not match its intended protocol')
    fit, dev = [], []
    for domain in sorted({r['dataset'] for r in rows}):
        members = sorted((r for r in rows if r['dataset'] == domain),
                         key=lambda r: sha256(('H23-dev-v1:' + r['id']).encode()).digest())
        dev.extend(members[:3])
        fit.extend(members[3:])
    return fit, dev


def prepare(rgb, depth, K):
    h, w = depth.shape
    target = (round(h * RESOLUTION / max(h, w)), round(w * RESOLUTION / max(h, w)))
    im = torch.from_numpy(np.ascontiguousarray(rgb))[None].float() / 255.
    depth = torch.from_numpy(np.asarray(depth, dtype=np.float32))[None]
    im = F.interpolate(im, size=target, mode='bilinear', align_corners=False, antialias=True)
    depth = F.interpolate(depth[:, None], size=target, mode='nearest-exact')[:, 0]
    valid = torch.isfinite(depth) & (depth >= .25) & (depth <= 100.)
    z = torch.where(valid, depth, 0.)
    return im, z, torch.from_numpy(np.asarray(K, dtype=np.float32))[None]


def load_real(row):
    path = STAGED / (row['id'] + '.npz')
    if ma.sha256_file(path) != row['staged_sha256']:
        raise ValueError(f'Changed staged depth asset {row["id"]}')
    with np.load(path, allow_pickle=False) as f:
        return prepare(f['rgb'], f['z'], f['intrinsics'])


def synthetic(index, cell):
    rgb, log_z, camera = render(index, cell)
    focal, cx, cy = camera
    fx = np.exp(focal)
    h, w = log_z.shape
    K = [[fx, 0., .5 + cx], [0., fx * w / h, .5 + cy], [0., 0., 1.]]
    return prepare(rgb, np.exp(log_z), K)


def crop_pair(rgb, z, K, rng):
    span = float(rng.uniform(.66, .94))
    # Centered crops preserve the deployment solver's principal-point convention.
    matrix = torch.tensor([[[span, 0., 0.], [0., span, 0.]]])
    grid = F.affine_grid(matrix, rgb.shape, align_corners=False)
    crop_rgb = F.grid_sample(rgb, grid, mode='bilinear', padding_mode='border', align_corners=False)
    crop_z = F.grid_sample(z[:, None], grid, mode='nearest', padding_mode='border', align_corners=False)[:, 0]
    crop_K = K.clone()
    crop_K[:, :2, :2] /= span
    crop_K[:, :2, 2] = .5 + (K[:, :2, 2] - .5) / span
    return (torch.cat((rgb, crop_rgb)), torch.cat((z, crop_z)), torch.cat((K, crop_K)), grid)


def calibrated_log_depth(points, log_scale, K):
    """Solve the axial origin with fixed training intrinsics and no label mask."""
    _, h, w, _ = points.shape
    x = (torch.arange(w, device=points.device) + .5) / w
    y = (torch.arange(h, device=points.device) + .5) / h
    ry, rx = torch.meshgrid(y, x, indexing='ij')
    uv = torch.stack((rx, ry), -1)
    f = torch.stack((K[:, 0, 0], K[:, 1, 1]), -1)
    ray = (uv[None] - K[:, None, None, :2, 2]) / f[:, None, None]
    z = points[..., 2]
    offset_xy = points[..., :2] - ray * z[..., None]
    t = (ray * offset_xy).sum((1, 2, 3)) / ray.square().sum((1, 2, 3)).clamp_min(1e-6)
    along = z + t[:, None, None]
    residual = points[..., :2] - ray * along[..., None]
    log_depth = along.clamp_min(.01).log() + log_scale[:, None, None]
    return log_depth, residual, along


def warp_depth(log_depth, grid):
    """Bilinear pullback with a gather backward supported by CPU and MPS."""
    h, w = log_depth.shape
    x = ((grid[0, ..., 0] + 1.) * w / 2. - .5).clamp(0, w - 1)
    y = ((grid[0, ..., 1] + 1.) * h / 2. - .5).clamp(0, h - 1)
    ix, iy = x.floor().long(), y.floor().long()
    jx, jy = (ix + 1).clamp_max(w - 1), (iy + 1).clamp_max(h - 1)
    wx, wy = x - ix, y - iy
    flat = log_depth.flatten()
    top = torch.lerp(flat[iy * w + ix], flat[iy * w + jx], wx)
    bottom = torch.lerp(flat[jy * w + ix], flat[jy * w + jx], wx)
    return torch.lerp(top, bottom, wy)


def loss_for(raw, targets, K, grid, arm):
    log_depth, residual, along = calibrated_log_depth(raw['points'], raw['log_scale'], K)
    valid = targets > 0
    per_pixel = F.smooth_l1_loss(log_depth, targets.clamp_min(.25).log(), beta=.08, reduction='none')
    metric = (per_pixel * valid).sum((1, 2)).div(valid.sum((1, 2)).clamp_min(1)).mean()
    reprojection = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.05)
    positive = F.relu(.015 - along).mean()
    agreement = log_depth.new_zeros(())
    if arm == 'paired':
        warped = warp_depth(log_depth[0], grid)
        diff = log_depth[1] - warped
        bias = diff.mean()
        agreement = bias.abs() + F.smooth_l1_loss(diff, torch.ones_like(diff) * bias, beta=.08)
    return metric + .1 * reprojection + .1 * positive + .30 * agreement, (metric, reprojection, positive, agreement)


def guard(device, deadline, preflight=False):
    if time.monotonic() > deadline:
        raise MemoryError('Decoder adaptation reached its wall-time allowance')
    headroom = subprocess.run(['/usr/bin/memory_pressure', '-Q'], text=True, check=True, capture_output=True)
    pct = int(headroom.stdout.strip().split()[-1].strip('%'))
    thermal = guard_thermal()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if pct < (34 if preflight else 27) or rss > 5_000_000_000:
        raise MemoryError(f'Decoder guard: free={pct}% peak RSS={rss}')
    state = dict(free_pct=pct, thermal=thermal, max_rss=rss)
    if device.type == 'mps':
        processes = subprocess.run(['/bin/ps', '-Ao', 'comm,args'], check=True, capture_output=True, text=True)
        for line in processes.stdout.splitlines():
            if 'python' in line.split(maxsplit=1)[0].lower() and 'research_reset.architecture_v1.s11' in line:
                raise MemoryError('Session 11 is using compute')
        memory = torch.mps.driver_allocated_memory()
        if memory > 9_000_000_000:
            raise MemoryError(f'Decoder MPS driver crossed 9 GB: {memory}')
        state['mps_driver'] = memory
    return state


def weights(model):
    return {name: {key: value.detach().cpu() for key, value in getattr(model, name).state_dict().items()}
            for name in MODULES}


def score(model, cohort, device):
    report = []
    with torch.inference_mode():
        for identity, family, (image, label, _) in cohort:
            encoded = ma.encode(model, image.to(device), TOKENS)
            raw = ma.decode(model, encoded)
            pred = ma.recover_depth(raw['points'].cpu(), raw['mask'].cpu(), raw['log_scale'].cpu())
            z = label[0].numpy()
            good = z > 0
            depth = pred['depth'][0].numpy()
            supported = pred['valid'][0].numpy()
            if not np.isfinite(depth).all() or not good.any():
                raise FloatingPointError(f'Invalid held-depth score on {identity}')
            scores = quality(z[good], np.maximum(.01, depth[good]), 0.)
            report.append(dict(id=identity, family=family, present=int(good.sum()),
                               model_coverage=float(supported[good].mean()),
                               nonpositive=float((depth[good] <= 0).mean()),
                               **dict(zip(('absrel', 'aligned_absrel', 'delta1', 'log_bias'), scores))))
    return report


def atomic_weights(path, state):
    tmp = path.with_suffix('.part')
    torch.save(state, tmp)
    tmp.replace(path)


def one_arm(arm, seed, opts, out, examples, dev, deadline, stop):
    path = out / f'{seed}-{arm}.pt'
    finished = out / f'{seed}-{arm}.json'
    if finished.is_file():
        return True
    device = torch.device(opts.device)
    guard(device, deadline, preflight=True)
    model, model_sha = model_cpu('b')
    model.to(device).requires_grad_(False)
    for name in MODULES:
        getattr(model, name).requires_grad_(True)
    spatial = list(model.neck.parameters()) + list(model.points_head.parameters())
    groups = [{'params': spatial, 'lr': 4e-6}, {'params': list(model.scale_head.parameters()), 'lr': 8e-6}]
    trainable = [p for group in groups for p in group['params']]
    optimizer = torch.optim.AdamW(groups, weight_decay=.01, foreach=False)
    start = 0
    curve = []
    if path.exists():
        prior = torch.load(path, map_location='cpu', weights_only=True)
        start, curve = prior['step'], prior['curve']
        for name, state in prior['weights'].items():
            getattr(model, name).load_state_dict(state)
        if 'optimizer' in prior:
            optimizer.load_state_dict(prior['optimizer'])
        del prior
    elif not (out / 'baseline.json').exists():
        base = score(model, dev, device)
        save(out / 'baseline.json', base)
        if opts.stage == 'H21' and device.type == 'mps':
            cpu = score(model.to('cpu'), dev[:2], torch.device('cpu'))
            mismatch = max(abs(a['absrel'] - b['absrel']) for a, b in zip(cpu, base))
            save(out / 'backend_parity.json', dict(absrel_difference=mismatch, cpu=cpu, mps=base[:2]))
            if mismatch > .003:
                raise ArithmeticError(f'CPU/MPS depth replay discrepancy: {mismatch}')
            model.to(device)
    print(f'{opts.stage} {seed} {arm} step {start}/{opts.steps}, parameters={sum(p.numel() for p in trainable)}', flush=True)
    for step in range(start, opts.steps):
        if stop[0]:
            return False
        rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
        if step % 4 < 2:
            # Alternate the two families independently of the number of eligible scenes.
            candidates = examples[step % 4]
            sample = candidates[int(rng.integers(len(candidates)))]
        else:
            index = int(rng.integers(1024))
            sample = synthetic(910000 + index, CELLS[index % len(CELLS)])
        rgb, z, K, grid = (t.to(device) for t in crop_pair(*sample, rng))
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            encoded = ma.encode(model, rgb, TOKENS)
        raw = ma.decode(model, encoded)
        loss, parts = loss_for(raw, z, K, grid, arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.)
        summary = dict(step=step + 1, total=float(loss.detach().cpu()), grad=float(norm.detach().cpu()),
                       terms=[float(p.detach().cpu()) for p in parts])
        if not all(np.isfinite(x) for x in (summary['total'], summary['grad'], *summary['terms'])):
            raise FloatingPointError(f'Non-finite training update {step + 1}: {summary}')
        optimizer.step()
        curve.append(summary)
        checkpoint = (step + 1) % CHECKPOINT_EVERY == 0 or step + 1 == opts.steps or stop[0]
        if checkpoint and opts.stage != 'H21':
            content = dict(weights=weights(model), step=step + 1, curve=curve)
            if step + 1 != opts.steps:
                content['optimizer'] = optimizer.state_dict()
            atomic_weights(path, content)
            del content
        if checkpoint:
            print(f'{opts.stage} {seed} {arm} step {step+1}/{opts.steps} loss={summary["total"]:.5f}', flush=True)
        if step % 10 == 0 or checkpoint:
            guard(device, deadline)
    result = dict(seed=seed, arm=arm, steps=opts.steps, parameters=sum(p.numel() for p in trainable),
                  resources=guard(device, deadline), per_image=score(model, dev, device),
                  checkpoint_sha256=ma.sha256_file(path) if path.is_file() else None, baseline_sha=model_sha)
    if opts.stage == 'H21':
        result['update_curve'] = curve
    save(finished, result)
    if device.type == 'mps':
        del model, optimizer, groups, trainable, spatial
        torch.mps.empty_cache()
    return True


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=720)
    p.add_argument('--stage', choices=('H21', 'H23'), default='H23')
    p.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    p.add_argument('--seconds', type=int, default=14400)
    opts = p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if opts.steps < 1:
        p.error('Positive step budget required')
    if opts.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process')
    deadline = time.monotonic() + opts.seconds
    guard(torch.device(opts.device), deadline, preflight=True)
    fit, held = corpus()
    source = source_identity()
    digest = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS / f'{opts.stage}-{digest}-{opts.device}-{opts.steps}'
    out.mkdir(exist_ok=True)
    examples = [[load_real(row) for row in fit if row['dataset'] == domain]
                for domain in sorted({row['dataset'] for row in fit})]
    dev = [(row['id'], row['dataset'], load_real(row)) for row in held]
    dev += [(f'render_{940001+i}', 'render', synthetic(940001+i, cell)) for i, cell in enumerate(HELD)]
    protocol = dict(stage=opts.stage, source=source, fit=fit, dev=held, seeds=SEEDS,
                    v5_code_identity=code_identity(),
                    arms=ARMS, synthetic_fit=[910000, 911023], synthetic_dev=[x[0] for x in dev[-len(HELD):]],
                    steps=opts.steps, tokens=TOKENS, resolution_long_edge=RESOLUTION, device=opts.device,
                    score='Raw and median-scaled axial depth, RGB-only focal/shift solve, all ground-truth label pixels',
                    external='H14, DSEC and TUM excluded from data and ranking')
    save(out / 'protocol.json', protocol)
    stop = [False]

    def request_stop(*_):
        stop[0] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    start = time.monotonic()
    append_event(dict(stage=opts.stage, status='started', source=digest, epoch_s=time.time()))
    seeds = SEEDS[:1] if opts.stage == 'H21' else SEEDS
    for seed in seeds:
        for arm in ARMS:
            if not one_arm(arm, seed, opts, out, examples, dev, deadline, stop):
                return 130
    with (out / 'per_image.csv').open('w', newline='') as stream:
        for i, (name, rows) in enumerate(
                [('frozen', json.loads((out / 'baseline.json').read_text()))] +
                [(f'{seed}-{arm}', json.loads((out / f'{seed}-{arm}.json').read_text())['per_image'])
                 for seed in seeds for arm in ARMS]):
            records = [dict(run=name, **row) for row in rows]
            writer = csv.DictWriter(stream, fieldnames=records[0].keys())
            if i == 0:
                writer.writeheader()
            writer.writerows(records)
    result = dict(stage=opts.stage, status='completed', epoch_s=time.time(), source=digest, device=opts.device,
                  wall_s=time.monotonic()-start, cases=len(dev), command=list(argv))
    save(out / 'done.json', result)
    append_event(result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
