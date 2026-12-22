"""Warm-start a trainable point projection with a projective ray alternative."""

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

from depthModelMax.v5.backend import empty_cache, memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .distribution_queue import verify_source
from .orthogonal_depth import registered_cache
from .plane_charts import checkpoint, weights_hash
from .replay import score_case, summarize
from .train_natural_depth import CAPTURE_ROOT, SEEDS, STEPS, TOKENS, cached_tensor, development_gate, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'E047'


def remap(logits, mode):
    if mode == 'linear':
        return logits
    if mode == 'sinh':
        return logits.sinh()
    xy, z = logits.split((2, 1), dim=-1)
    if mode == 'exp':
        return torch.cat((xy*z.exp(), z.exp()), dim=-1)
    if mode == 'sinh_exp':
        return torch.cat((xy.sinh(), z.exp()), dim=-1)
    raise ValueError(f'Unknown point remapping: {mode}')


class PointReadout(nn.Module):
    def __init__(self, initial, candidate):
        super().__init__()
        self.candidate = candidate
        self.mode = initial['mode']
        width = initial['weight'].shape[1]
        self.point = nn.Linear(width, 3)
        self.routing = nn.Linear(width, 3, bias=False)
        with torch.no_grad():
            self.point.weight.copy_(initial['weight'])
            self.point.bias.copy_(initial['bias'])
        nn.init.zeros_(self.routing.weight)

    def forward(self, features, shift):
        xyz = remap(self.point(features), self.mode)
        axial = xyz[..., 2:]+shift
        raw = self.routing(features)
        if self.candidate:
            raw = raw.sum(-1, keepdim=True)/math.sqrt(3)
        transformed = torch.cat((xyz[..., :2], axial), dim=-1)*(.6*raw.tanh()).exp()
        return torch.cat((transformed[..., :2], transformed[..., 2:]-shift), dim=-1)


@torch.inference_mode()
def cache_points(records, weights, device, deadline, swap):
    missing = [r for r in records if not (SCRATCH/f'{r["id"]}.pt').exists()]
    initfile = SCRATCH/'point_projection.pt'
    if not missing and initfile.exists():
        return
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    state = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
    if state['step'] != 384 or model.load_state_dict(state['weights'], strict=False).unexpected_keys:
        raise ValueError('Unexpected R158@384 weights')
    del state
    projection = model.points_head.output_blocks[-1]
    if projection.kernel_size != (1, 1) or projection.bias is None or projection.out_channels != 3:
        raise ValueError('Expected the native last point projection to be a biased channelwise affine layer')
    initial = dict(weight=projection.weight.detach().cpu()[:, :, 0, 0],
                   bias=projection.bias.detach().cpu(), mode=model.remap_output, weights=weights)
    if not initfile.exists():
        checkpoint(initfile, **initial)
    captured = []
    hook = projection.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    retained = sum(p.stat().st_size for p in SCRATCH.glob('*.pt'))
    try:
        for index, record in enumerate(missing):
            assert_resources(deadline, swap)
            rgb, labels, _ = frame_arrays(record)
            image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
            encoded = ma.encode(model, image, TOKENS)
            encoded['image_hw'] = labels.shape
            decoded = ma.decode(model, encoded)
            features = F.interpolate(captured.pop(), labels.shape, mode='bilinear', align_corners=False)
            native = decoded['points']
            rebuilt = remap(F.conv2d(features, projection.weight, projection.bias).permute(0, 2, 3, 1), initial['mode'])
            torch.testing.assert_close(native, rebuilt, atol=2e-5, rtol=8e-5)
            reserved = features.numel()*features.element_size() + 12*labels.size
            if retained + reserved > 1_500_000_000:
                raise RuntimeError('E047 activation storage reached its 1.5 GB bound')
            recovered = ma.recover_depth(native.cpu(), decoded['mask'].cpu(), decoded['log_scale'].cpu())
            target = SCRATCH/f'{record["id"]}.pt'
            checkpoint(target, features=features[0].permute(1, 2, 0).cpu().contiguous(),
                       mask=decoded['mask'].cpu(), log_scale=decoded['log_scale'].cpu(),
                       shift=recovered['shift'].reshape(()), valid=recovered['valid'][0],
                       sample=record['sha256'], weights=weights)
            retained += target.stat().st_size
            if (index+1)%8 == 0 or index+1 == len(missing):
                print(f'E047 native point input verified and staged: {index+1}/{len(missing)}', flush=True)
    finally:
        hook.remove()
    del model
    empty_cache(device)


def samples(records, weights, cache, identity):
    fit, dev = [], []
    for record in records:
        _, truth, camera = frame_arrays(record)
        data = torch.load(SCRATCH/f'{record["id"]}.pt', map_location='cpu', weights_only=True)
        if data['weights'] != weights or data['sample'] != record['sha256']:
            raise ValueError('Warm-start activation cache identity changed')
        z = torch.from_numpy(truth)
        valid = torch.isfinite(z) & (z > 0) & data['valid']
        if record['role'] == 'train':
            # Use measured neighbours; duplicate a ray if neither contiguous pair is available.
            y, x = torch.where(valid)
            if len(y) < 64:
                raise ValueError(f'Insufficient measured baseline-supported training rays: {record["id"]}')
            ny = (y+1).clamp_max(z.shape[0]-1)
            nx = (x+1).clamp_max(z.shape[1]-1)
            vertical = valid[ny, x] & (ny != y)
            horizontal = valid[y, nx] & (nx != x)
            neighbour_y = torch.where(vertical, ny, y)
            neighbour_x = torch.where(~vertical & horizontal, nx, x)
            pairs = torch.stack((y, x, neighbour_y, neighbour_x), dim=1)
            fit.append((data, z, camera, pairs))
        else:
            baseline = {key: cached_tensor(cache/f'{key}_{record["id"]}.pt', record, identity)['baseline'].numpy()
                        for key in ('initial', 'adapted')}
            dev.append((record, truth, camera, data, {'initial': baseline['initial'], 'R158': baseline['adapted']}))
    return fit, dev


@torch.inference_mode()
def verify_initial_depth(initial, development, device, *, make_readout=PointReadout):
    model = make_readout(initial, candidate=True).to(device).eval()
    checks = []
    for record, _, _, data, baseline in development:
        pts = model(data['features'].to(device), data['shift'].to(device))[None].cpu()
        out = ma.recover_depth(pts, data['mask'], data['log_scale'])
        valid = out['valid'][0].numpy()
        reference = baseline['R158']
        if not valid.any() or not np.array_equal(valid, reference > 0):
            raise ArithmeticError(f'Initial depth support changed on {record["id"]}')
        actual = out['depth'][0].numpy()[valid]
        expected = reference[valid]
        np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=3e-5)
        checks.append(dict(id=record['id'], valid_pixels=int(valid.sum()),
                           max_absolute_depth_change_m=float(abs(actual-expected).max())))
    return checks


def train(arm, seed, initial, data, plan, device, deadline, swap, *,
          make_readout=PointReadout, scratch=SCRATCH, study='E047'):
    torch.manual_seed(seed)
    model = make_readout(initial, candidate=arm == 'candidate')
    init = weights_hash(model)
    count = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    draw = torch.Generator().manual_seed(seed+134)
    path = scratch/f'{arm}-{seed}.pt'
    step = 0
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['plan'] != plan or state['init'] != init:
            raise ValueError(f'Different {study} checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        draw.set_state(state['rng'])
        step = state['step']
    while step < STEPS:
        if step % 16 == 0:
            assert_resources(deadline, swap)
        sample, z, k, pairs = data[int(torch.randint(len(data), (), generator=draw))]
        selected = pairs[torch.randperm(len(pairs), generator=draw)[:4096]]
        coords = selected.reshape(-1, 2, 2)
        y, x = coords.unbind(-1)
        observations = sample['features'][y, x].to(device)
        truth = z[y, x].log().to(device)
        shift = sample['shift'].to(device)
        points = model(observations, shift)
        axial = (points[..., 2]+shift).clamp_min(.001)
        log_depth = axial.log()+sample['log_scale'].to(device)
        target_rays = torch.stack((((x+.5)/z.shape[1]-k[0,2])/k[0,0],
                                   ((y+.5)/z.shape[0]-k[1,2])/k[1,1]), dim=-1).to(device)
        ray = points[..., :2]/axial[..., None]
        loss = (F.smooth_l1_loss(log_depth, truth, beta=.10)
                + .30*F.smooth_l1_loss(log_depth.diff(dim=1), truth.diff(dim=1), beta=.10)
                + .10*F.smooth_l1_loss(ray, target_rays, beta=.05))
        if not torch.isfinite(loss):
            raise ArithmeticError(f'{study} nonfinite {arm} fit at update {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step % 64 == 0:
            checkpoint(path, plan=plan, init=init, step=step, model=model.state_dict(),
                       optimizer=optimizer.state_dict(), rng=draw.get_state())
            print(f'{study} {arm} seed={seed} step={step}, loss={float(loss.detach()):.5f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, init=init, params=count, path=str(path), sha256=sha256_file(path))


@torch.inference_mode()
def evaluate(models, dev, seed, device, deadline, swap, *, panel_prefix='warm_dev_seed_'):
    rows = []
    shifts = []
    for record, truth, camera, data, baseline in dev:
        assert_resources(deadline, swap)
        predictions = dict(baseline)
        for arm, model in models.items():
            points = model(data['features'].to(device), data['shift'].to(device))[None].cpu()
            out = ma.recover_depth(points, data['mask'], data['log_scale'])
            predictions[arm] = torch.where(out['valid'], out['depth'], 0.)[0].numpy()
            shifts.append(dict(id=record['id'], family=record['family'], seed=seed, arm=arm,
                               initial_shift=float(data['shift']), recovered_shift=float(out['shift']),
                               recovered_focal=float(out['focal']), initial_RGB_metric_scale=float(data['log_scale'].exp())))
        detail = dict(panel=f'{panel_prefix}{seed}', family=record['family'], scene=record['group'],
                      id=record['id'], tokens=TOKENS, regime='U', role='development', seed=seed)
        rows.extend(score_case(detail, truth, camera, predictions, treated=None))
    return rows, shifts


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E047'
    if (out/'done.json').exists():
        raise FileExistsError('E047 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+900
        verify_source(args.snapshot)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E047 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        expected = json.loads((HERE/'experiments'/'E006'/'done.json').read_text())['anchor_sha256']
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if weights != {'initial': WEIGHT_SHA, 'R158': expected}:
            raise ValueError('Official or R158 checkpoint identity changed')
        records = frozen_frames()
        registered, identity, provenance = registered_cache(records)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cache_points(records, weights, device, deadline, swap)
        initial = torch.load(SCRATCH/'point_projection.pt', map_location='cpu', weights_only=True)
        if initial['weights'] != weights:
            raise ValueError('Different native initialization')
        fitting, dev = samples(records, weights, registered, identity)
        initial_checks = verify_initial_depth(initial, dev, device)
        cache_paths = [p for p in SCRATCH.glob('*.pt') if not p.name.startswith(('ordinary-', 'candidate-'))]
        plan = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(), provenance=provenance,
                    protocol_sha256=sha256_file(out/'protocol.md'), weights=weights, seeds=list(SEEDS),
                    steps=STEPS, tokens=TOKENS, activation_cache_sha256={p.name: sha256_file(p) for p in cache_paths})
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Existing E047 plan differs')
        save(path, plan)
        rows, gauges, runs = [], [], []
        for seed in SEEDS:
            models = {}
            for arm in ('ordinary', 'candidate'):
                models[arm], record = train(arm, seed, initial, fitting, plan, device, deadline, swap)
                runs.append(record)
            if len({r['init'] for r in runs if r['seed'] == seed}) != 1 or len({r['params'] for r in runs}) != 1:
                raise ValueError('Warm projection and ordinary control are not matched')
            r, g = evaluate(models, dev, seed, device, deadline, swap)
            rows.extend(r)
            gauges.extend(g)
            save(out/f'seed_{seed}.json', r)
        summary, paired = summarize(rows, 'E047', extra_references=('ordinary',), primary_reference='R158')
        gate = development_gate(summary, rows, arms=4, panel_prefix='warm_dev_seed_')
        for name, records in (('per_scene', rows), ('summary', summary), ('paired_changes', paired),
                              ('camera_recovery', gauges), ('initial_check', initial_checks)):
            write_csv(out/f'{name}.csv', records)
        save(out/'development_gate.json', gate)
        save(out/'done.json', dict(plan, runs=runs, rows=len(rows), gate_passed=gate['passed'],
                                  seconds=time.monotonic()-start, **memory_report(device)))
        print(f'E047 natural development: {"pass" if gate["passed"] else "does not advance"}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
