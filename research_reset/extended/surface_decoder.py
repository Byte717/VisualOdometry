"""Learn RGB metric anchors and conservative integration of projective normal cues."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.backend import empty_cache, memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .distribution_queue import verify_source
from .orthogonal_depth import registered_cache
from .plane_charts import checkpoint, weights_hash
from .projective_normals import ratio_fields, rays
from .ray_point_readout import HERE, SCRATCH as ANCHOR_CACHE, samples
from .replay import score_case, summarize
from .train_natural_depth import CAPTURE_ROOT, SEEDS, STEPS, TOKENS, development_gate, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


SCRATCH = ANCHOR_CACHE.with_name('E053')
SWEEPS = 6
HALO = SWEEPS + 1
PATCH_SHAPE = (24, 32)


def differences(field):
    return field.diff(dim=-1), field.diff(dim=-2)


def transpose_difference(horizontal, vertical):
    return (F.pad(horizontal, (1, 0)) - F.pad(horizontal, (0, 1))
            + F.pad(vertical, (0, 0, 1, 0)) - F.pad(vertical, (0, 0, 0, 1)))


def solve_residual(horizontal, vertical, weight_x, weight_y, steps=SWEEPS):
    source = transpose_difference(weight_x*horizontal, weight_y*vertical)
    residual = torch.zeros_like(source)
    for _ in range(steps):
        dx, dy = differences(residual)
        error = source - residual - transpose_difference(weight_x*dx, weight_y*dy)
        residual = residual + .2*error
    return residual


class SurfaceDecoder(nn.Module):
    def __init__(self, projection, candidate):
        super().__init__()
        if projection['mode'] not in ('exp', 'sinh_exp'):
            raise ValueError('This study expects an exponential axial point projection')
        self.candidate = candidate
        self.width = projection['weight'].shape[1]
        self.axial = nn.Linear(self.width, 1)
        self.readout = nn.Linear(self.width+2, 3)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        with torch.no_grad():
            self.axial.weight.copy_(projection['weight'][2:3])
            self.axial.bias.copy_(projection['bias'][2:3])

    def forward(self, features, normal_diffs, normal_valid, valid, shift, scale):
        axial = self.axial(features).squeeze(-1).exp() + shift
        valid = valid & (axial > 0)
        anchor = axial.clamp_min(.001).log() + scale
        dx, dy = differences(anchor)
        weight_x = (valid[..., :, :-1] & valid[..., :, 1:] & normal_valid[..., :, :-1, 0])
        weight_y = (valid[..., :-1, :] & valid[..., 1:, :] & normal_valid[..., :-1, :, 1])
        weight_x = weight_x * (-(dx.detach()/.04).square()).exp()
        weight_y = weight_y * (-(dy.detach()/.04).square()).exp()
        ex = (normal_diffs[..., :, :-1, 0] - dx).clamp(-.10, .10)
        ey = (normal_diffs[..., :-1, :, 1] - dy).clamp(-.10, .10)
        flux_x, flux_y = weight_x*ex, weight_y*ey
        cue_x = F.pad(flux_x, (1, 0)) - F.pad(flux_x, (0, 1))
        cue_y = F.pad(flux_y, (0, 0, 1, 0)) - F.pad(flux_y, (0, 0, 0, 1))
        field = torch.cat((F.layer_norm(features, (self.width,)), 10*cue_x[..., None], 10*cue_y[..., None]), dim=-1)
        metric, horizontal, vertical = self.readout(field).unbind(-1)
        if not self.candidate:
            ordinary = .15*(metric + 10*horizontal*cue_x + 10*vertical*cue_y).tanh()
            return anchor + ordinary, valid, torch.zeros_like(anchor)
        gx = .75*(.5*(horizontal[..., :, :-1] + horizontal[..., :, 1:])).tanh()*ex
        gy = .75*(.5*(vertical[..., :-1, :] + vertical[..., 1:, :])).tanh()*ey
        residual = solve_residual(gx, gy, weight_x, weight_y)
        return anchor + .15*metric.tanh() + residual, valid, residual


@torch.inference_mode()
def cache_normals(records, identity, device, deadline, swap):
    missing = [r for r in records if not (SCRATCH/f'{r["id"]}.pt').exists()]
    if not missing:
        return
    retained = sum(path.stat().st_size for path in SCRATCH.glob('*.pt'))
    incoming = sum(10*r['label_shape'][0]*r['label_shape'][1]+16384 for r in missing)
    if retained + incoming > 64_000_000:
        raise RuntimeError('E053 normal-cache estimate exceeds 64 MB')
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    state = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
    if state['step'] != 384 or model.load_state_dict(state['weights'], strict=False).unexpected_keys:
        raise ValueError('Changed R158 normal branch')
    del state
    for index, record in enumerate(missing, 1):
        assert_resources(deadline, swap)
        rgb, truth, _ = frame_arrays(record)
        image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
        encoded = ma.encode(model, image, TOKENS)
        encoded['image_hw'] = truth.shape
        raw = ma.decode(model, encoded)
        gauge = ma.recover_depth(raw['points'].cpu(), raw['mask'].cpu(), raw['log_scale'].cpu())
        h, w = truth.shape
        half_diag_focal = float(gauge['focal'])*np.hypot(h, w)/2
        if not np.isfinite(half_diag_focal) or half_diag_focal <= 0:
            raise ValueError(f'E053 invalid RGB predicted focal: {record["id"]}')
        camera = (half_diag_focal/w, half_diag_focal/h, .5, .5)
        (dx, mx), (dy, my) = ratio_fields(rays(truth.shape, camera), raw['normal'][0].cpu().numpy())
        diffs = np.zeros((h, w, 2), np.float32)
        known = np.zeros((h, w, 2), dtype=bool)
        diffs[:, :-1, 0], diffs[:-1, :, 1] = np.where(mx, dx, 0), np.where(my, dy, 0)
        known[:, :-1, 0], known[:-1, :, 1] = mx, my
        checkpoint(SCRATCH/f'{record["id"]}.pt', identity=identity, sample=record['sha256'],
                   normal_diffs=torch.from_numpy(diffs), normal_valid=torch.from_numpy(known))
        if index % 8 == 0 or index == len(missing):
            print(f'E053 native normal relations: {index}/{len(missing)} this attempt', flush=True)
    del model
    empty_cache(device)


def attach_samples(records, weights, baseline_cache, baseline_identity, identity):
    fitting, development = samples(records, weights, baseline_cache, baseline_identity)
    train_iter, dev_iter = iter(fitting), iter(development)
    for record in records:
        sample = next(train_iter)[0] if record['role'] == 'train' else next(dev_iter)[3]
        info = torch.load(SCRATCH/f'{record["id"]}.pt', map_location='cpu', weights_only=True)
        if info['identity'] != identity or info['sample'] != record['sha256']:
            raise ValueError(f'Normal cache identity mismatch on {record["id"]}')
        for key in ('normal_diffs', 'normal_valid'):
            if info[key].shape != (*sample['valid'].shape, 2):
                raise ValueError(f'Normal raster size mismatch on {record["id"]}')
            sample[key] = info[key]
    return fitting, development


def slices(sample, ids, device):
    keys = ('features', 'normal_diffs', 'normal_valid', 'valid')
    rasters = [sample[k] if ids is None else sample[k][ids] for k in keys]
    return [array.to(device) for array in (*rasters, sample['shift'], sample['log_scale'])]


def training_loss(model, frame, generator, device):
    sample, depth, _, pairs = frame
    centers = pairs[torch.randint(len(pairs), (4,), generator=generator), :2]
    h, w = depth.shape
    ph, pw = PATCH_SHAPE
    offsets_y = torch.arange(-ph//2-HALO, ph//2+HALO)
    offsets_x = torch.arange(-pw//2-HALO, pw//2+HALO)
    y = centers[:, 0, None, None] + offsets_y[None, :, None]
    x = centers[:, 1, None, None] + offsets_x[None, None, :]
    inside = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    ids = y.clamp(0, h-1), x.clamp(0, w-1)
    features, diffs, known, valid, shift, scale = slices(sample, ids, device)
    support = inside.to(device) & valid
    logdepth, _, _ = model(features, diffs, known, support, shift, scale)
    region = (..., slice(HALO, -HALO), slice(HALO, -HALO))
    z = depth[ids].to(device)[region]
    observed = support[region] & z.isfinite() & (z > 0)
    target = torch.where(observed, z, 1).log()
    predicted = logdepth[region]
    residual = F.smooth_l1_loss(predicted[observed], target[observed], beta=.10)
    dx, dy = differences(predicted-target)
    px = observed[..., :, :-1] & observed[..., :, 1:]
    py = observed[..., :-1, :] & observed[..., 1:, :]
    jumps = torch.cat((dx[px], dy[py]))
    jump_loss = F.smooth_l1_loss(jumps, torch.zeros_like(jumps), reduction='sum', beta=.10)
    return residual + .30*jump_loss/max(1, jumps.numel())


def fit(projection, samples_fit, seed, arm, plan, device, deadline, swap):
    model = SurfaceDecoder(projection, candidate=arm == 'candidate')
    initial = weights_hash(model)
    count = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    rng = torch.Generator().manual_seed(seed+134)
    out = SCRATCH/f'{arm}-{seed}.pt'
    step = 0
    if out.exists():
        saved = torch.load(out, weights_only=True, map_location='cpu')
        if saved['plan'] != plan or saved['initial'] != initial:
            raise ValueError('E053 checkpoint identity differs')
        step = saved['step']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['rng'])
    while step < STEPS:
        if step % 16 == 0:
            assert_resources(deadline, swap)
        frame = samples_fit[int(torch.randint(len(samples_fit), (), generator=rng))]
        loss = training_loss(model, frame, rng, device)
        if not torch.isfinite(loss):
            raise ArithmeticError(f'E053 {arm} nonfinite loss at {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % 64 == 0:
            checkpoint(out, plan=plan, initial=initial, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       rng=rng.get_state(), step=step)
            print(f'E053 {arm} seed={seed} step={step} loss={float(loss.detach()):.6f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, params=count, initial=initial, path=str(out), sha256=sha256_file(out))


@torch.inference_mode()
def score(models, development, seed, device, deadline, swap, prefix, check=False):
    rows, changes = [], []
    for record, gt, camera, sample, baselines in development:
        assert_resources(deadline, swap)
        arguments = slices(sample, None, device)
        predictions = dict(baselines)
        for arm, model in models.items():
            logz, valid, correction = model(*arguments)
            pred = torch.where(valid, logz.exp(), 0).cpu().numpy()
            if check:
                ref = baselines['R158']
                np.testing.assert_array_equal(pred > 0., ref > 0.)
                np.testing.assert_allclose(pred, ref, atol=.0005, rtol=.00003)
                changes.append(dict(id=record['id'], valid_pixels=int((ref > 0).sum()),
                                    max_absolute_depth_change_m=float(abs(pred-ref).max())))
                continue
            predictions[arm] = pred
            changes.append(dict(seed=seed, arm=arm, id=record['id'], family=record['family'],
                                mean_abs_log_integration=float(correction.abs()[valid].mean()),
                                sum_log_integration=float(correction.sum())))
        if not check:
            case = dict(panel=f'{prefix}{seed}', family=record['family'], scene=record['group'], id=record['id'],
                        role='development', seed=seed, tokens=TOKENS, regime='U')
            rows.extend(score_case(case, gt, camera, predictions, treated=None))
    return rows, changes


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E053'
    if (out/'done.json').exists():
        raise FileExistsError('E053 already completed')
    with numerical_slot(wait=args.wait_turn):
        started = time.monotonic()
        deadline = started+900
        verify_source(args.snapshot)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E053 expects MPS, found {device}')
        swap, _ = mac_memory()
        normal_receipt = HERE/'experiments'/'E052'/'done.json'
        prerequisite = json.loads(normal_receipt.read_text())
        parent = json.loads((HERE/'experiments'/'E047'/'done.json').read_text())
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if (weights != prerequisite['weights'] or weights != parent['weights']
                or 'R158' not in prerequisite['eligible_normal_branches']
                or (HERE/'logs'/'E052.exit').read_text().strip() != '0'):
            raise ValueError('E053 requires the verified passing R158 directional screen')
        for key, digest in parent['activation_cache_sha256'].items():
            if sha256_file(ANCHOR_CACHE/key) != digest:
                raise ValueError(f'Changed E047 anchor activation: {key}')
        records = frozen_frames()
        baseline, base_identity, provenance = registered_cache(records)
        if provenance != parent['provenance']:
            raise ValueError('Changed stock outputs or cohort')
        projection = torch.load(ANCHOR_CACHE/'point_projection.pt', weights_only=True, map_location='cpu')
        SCRATCH.mkdir(parents=True, exist_ok=True)
        identity = dict(source_sha256=sha256_file(args.snapshot), weights=weights, torch=str(torch.__version__),
                        normal_receipt_sha256=sha256_file(normal_receipt), tokens=TOKENS)
        cache_normals(records, identity, device, deadline, swap)
        fitting, dev = attach_samples(records, weights, baseline, base_identity, identity)
        prefix = 'surface_dev_seed_'
        _, initial_checks = score({'candidate': SurfaceDecoder(projection, True).to(device)},
                                  dev, None, device, deadline, swap, prefix, check=True)
        write_csv(out/'initial_check.csv', initial_checks)
        plan = dict(identity, protocol_sha256=sha256_file(out/'protocol.md'), code_identity=code_identity(),
                    steps=STEPS, seeds=list(SEEDS), device=str(device), precision='FP32', sweeps=SWEEPS,
                    cache_sha256={r['id']:sha256_file(SCRATCH/f'{r["id"]}.pt') for r in records})
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Existing E053 plan differs')
        save(path, plan)
        rows, effects, runs = [], [], []
        for seed in SEEDS:
            models, matched = {}, []
            for arm in ('ordinary', 'candidate'):
                models[arm], run = fit(projection, fitting, seed, arm, plan, device, deadline, swap)
                matched.append(run)
            if len({(run['params'], run['initial']) for run in matched}) != 1:
                raise ValueError('Mismatched E053 warm-start capacity or initialization')
            runs.extend(matched)
            observations, changes = score(models, dev, seed, device, deadline, swap, prefix)
            rows.extend(observations)
            effects.extend(changes)
            save(out/f'seed_{seed}.json', observations)
        summary, paired = summarize(rows, 'E053', extra_references=('ordinary',), primary_reference='R158')
        gate = development_gate(summary, rows, arms=4, panel_prefix=prefix)
        for name, data in (('per_scene', rows), ('summary', summary), ('paired_changes', paired),
                           ('integration_changes', effects)):
            write_csv(out/f'{name}.csv', data)
        save(out/'development_gate.json', gate)
        save(out/'done.json', dict(plan, runs=runs, rows=len(rows), gate_passed=gate['passed'],
                                  seconds=time.monotonic()-started, **memory_report(device)))
        print(f'E053: {len(rows)} rows; development gate={gate["passed"]}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
