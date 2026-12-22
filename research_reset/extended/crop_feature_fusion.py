"""Train an order-invariant fusion of overlapping RGB crop features."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time

import cv2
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
from .plane_charts import checkpoint
from .ray_point_readout import HERE, SCRATCH as WARM_CACHE, evaluate, remap, samples, train, verify_initial_depth
from .replay import summarize
from .train_natural_depth import CAPTURE_ROOT, SEEDS, STEPS, TOKENS, development_gate, frame_arrays, frozen_frames
from .train_relative_depth_graph import assert_resources


SCRATCH = WARM_CACHE.with_name('E050')
CACHE_CAP = 1_000_000_000


class CropReadout(nn.Module):
    def __init__(self, initial, candidate):
        super().__init__()
        self.candidate = candidate
        self.mode = initial['mode']
        self.width = initial['weight'].shape[1]
        self.embedding = nn.Linear(self.width, 16)
        self.fuse = nn.Linear(self.width + 32, self.width)
        self.point = nn.Linear(self.width, 3)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)
        with torch.no_grad():
            self.point.weight.copy_(initial['weight'])
            self.point.bias.copy_(initial['bias'])

    def forward(self, features, _shift):
        full, horizontal, vertical = features.split(self.width, dim=-1)
        normalized = F.layer_norm(full, (self.width,))
        a = self.embedding(F.layer_norm(horizontal, (self.width,)) - normalized).tanh()
        b = self.embedding(F.layer_norm(vertical, (self.width,)) - normalized).tanh()
        mean = (a + b)/math.sqrt(2)
        difference = (a - b)/math.sqrt(2)
        if self.candidate:
            difference = difference.abs()
        update = self.fuse(torch.cat((normalized, mean, difference), dim=-1))
        return remap(self.point(full + .25*update.tanh()), self.mode)


def align_crop(features, hw, image_hw, bounds):
    height, width = image_hw
    top, left, bottom, right = bounds
    y = (torch.arange(hw[0], dtype=features.dtype) + .5)*height/hw[0]
    x = (torch.arange(hw[1], dtype=features.dtype) + .5)*width/hw[1]
    sy = 2*(y-top)/(bottom-top) - 1
    sx = 2*(x-left)/(right-left) - 1
    gy, gx = torch.meshgrid(sy, sx, indexing='ij')
    grid = torch.stack((gx, gy), dim=-1)[None]
    return F.grid_sample(features, grid, align_corners=False, padding_mode='border')[0]


def blend_strips(first, second, axis, length, start, end):
    count = first.shape[axis]
    centers = (torch.arange(count, dtype=first.dtype) + .5)*length/count
    t = ((centers-start)/(end-start)).clamp(0, 1)
    weight = t.square()*(3 - 2*t)
    weight = weight[None, :] if axis == -1 else weight[:, None]
    return torch.lerp(first, second, weight)


@torch.inference_mode()
def cache_crops(records, identity, channels, device, deadline, swap):
    missing = [r for r in records if not (SCRATCH/f'{r["id"]}.pt').exists()]
    if not missing:
        return
    retained = sum(path.stat().st_size for path in SCRATCH.glob('*.pt'))
    reserve = sum(4*channels*math.prod(r['label_shape']) + 16384 for r in missing)
    if retained + reserve > CACHE_CAP or shutil.disk_usage(SCRATCH).free < 20_000_000_000 + reserve:
        raise RuntimeError('Insufficient reserved storage for crop feature staging')
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    state = torch.load(CAPTURE_ROOT, weights_only=True, mmap=True, map_location='cpu')
    if state['step'] != 384 or model.load_state_dict(state['weights'], strict=False).unexpected_keys:
        raise ValueError('Unexpected R158 crop encoder state')
    del state
    captured = []
    hook = model.points_head.output_blocks[-1].register_forward_pre_hook(
        lambda _, inputs: captured.append(inputs[0]))
    try:
        for index, record in enumerate(missing, 1):
            rgb, labels, _ = frame_arrays(record)
            height, width = rgb.shape[-2:]
            image = torch.from_numpy(rgb)[None].to(device, torch.float32)/255.
            y, x = height//4, width//4
            boxes = ((0, 0, height, width-x), (0, x, height, width),
                     (0, 0, height-y, width), (y, 0, height, width))
            aligned = []
            for bounds in boxes:
                assert_resources(deadline, swap)
                top, left, bottom, right = bounds
                encoded = ma.encode(model, image[..., top:bottom, left:right].contiguous(), TOKENS)
                ma.decode(model, encoded)
                features = captured.pop().cpu()
                aligned.append(align_crop(features, labels.shape, (height, width), bounds))
            a = blend_strips(aligned[0], aligned[1], -1, width, x, width-x)
            b = blend_strips(aligned[2], aligned[3], -2, height, y, height-y)
            crops = torch.cat((a, b)).permute(1, 2, 0).to(torch.float16).contiguous()
            if not torch.isfinite(crops).all():
                raise ArithmeticError(f'Nonfinite staged RGB features on {record["id"]}')
            checkpoint(SCRATCH/f'{record["id"]}.pt', crops=crops, identity=identity, sample=record['sha256'])
            if index % 4 == 0 or index == len(missing):
                print(f'E050 ray-aligned RGB crop features: {index}/{len(missing)} this attempt', flush=True)
    finally:
        hook.remove()
    del model, image, encoded
    empty_cache(device)


def stage_training(records, weights, cache, identity, crop_identity):
    fit, dev = samples(records, weights, cache, identity)
    fit_iter, dev_iter = iter(fit), iter(dev)
    for record in records:
        data = next(fit_iter)[0] if record['role'] == 'train' else next(dev_iter)[3]
        path = SCRATCH/f'{record["id"]}.pt'
        entry = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        features = data['features']
        if (entry['identity'] != crop_identity or entry['sample'] != record['sha256']
                or entry['crops'].shape != (*features.shape[:2], 2*features.shape[-1])):
            raise ValueError(f'Crop cache does not match sample geometry: {path}')
        data['features'] = torch.cat((features, entry['crops']), dim=-1)
    return fit, dev


@torch.inference_mode()
def crop_effect(models, dev, seed, device, deadline, swap):
    rows = []
    for record, _, _, data, _ in dev:
        assert_resources(deadline, swap)
        features = data['features'].to(device)
        full = features.chunk(3, dim=-1)[0]
        repeated = torch.cat((full, full, full), dim=-1)
        for arm, model in models.items():
            depths = []
            for values in (features, repeated):
                points = model(values, None)[None].cpu()
                depths.append(ma.recover_depth(points, data['mask'], data['log_scale']))
            valid = depths[0]['valid'] & depths[1]['valid']
            change = (depths[0]['depth'][valid].log() - depths[1]['depth'][valid].log()).abs()
            rows.append(dict(seed=seed, id=record['id'], family=record['family'], arm=arm,
                             paired_pixels=int(valid.sum()),
                             mean_absolute_log_change=float(change.mean()) if valid.any() else None))
    return rows


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E050'
    if (out/'done.json').exists():
        raise FileExistsError('E050 already completed')
    with numerical_slot(wait=args.wait_turn):
        started = time.monotonic()
        deadline = started + 900
        verify_source(args.snapshot)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E050 expects MPS, found {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        parent = HERE/'experiments'/'E047'/'done.json'
        warm = json.loads(parent.read_text())
        if (HERE/'logs'/'E047.exit').read_text().strip() != '0' or warm['rows'] != 64:
            raise ValueError('Incomplete E047 warm feature cache')
        for key, expected in warm['activation_cache_sha256'].items():
            if sha256_file(WARM_CACHE/key) != expected:
                raise ValueError(f'Changed warm cache file: {key}')
        if (sha256_file(CAPTURE_ROOT) != warm['weights']['R158']
                or sha256_file(ma.CHECKPOINTS['moge2_vitl']) != warm['weights']['initial']):
            raise ValueError('Changed official or adapted model checkpoint')
        initial = torch.load(WARM_CACHE/'point_projection.pt', weights_only=True, map_location='cpu')
        records = frozen_frames()
        cache, identity, provenance = registered_cache(records)
        if provenance != warm['provenance']:
            raise ValueError('Changed E043 cohort or baseline predictions')
        SCRATCH.mkdir(parents=True, exist_ok=True)
        crop_identity = dict(encoder=warm['weights']['R158'], source=sha256_file(args.snapshot),
                             tokens=TOKENS, torch=str(torch.__version__))
        cache_crops(records, crop_identity, initial['weight'].shape[1], device, deadline, swap)
        fit, dev = stage_training(records, warm['weights'], cache, identity, crop_identity)
        initial_checks = verify_initial_depth(initial, dev, device, make_readout=CropReadout)
        plan = dict(crop_identity, code_identity=code_identity(), warm_receipt=sha256_file(parent),
                    protocol_sha256=sha256_file(out/'protocol.md'), weights=warm['weights'], seeds=list(SEEDS),
                    steps=STEPS, crop_passes=4, device=str(device), precision='FP32 with FP16 crop cache',
                    cache_sha256={r['id']: sha256_file(SCRATCH/f'{r["id"]}.pt') for r in records})
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('Existing E050 plan differs')
        save(path, plan)
        rows, runs, sensitivity = [], [], []
        prefix = 'crop_dev_seed_'
        for seed in SEEDS:
            models, matched = {}, []
            for arm in ('ordinary', 'candidate'):
                models[arm], run = train(arm, seed, initial, fit, plan, device, deadline, swap,
                                         make_readout=CropReadout, scratch=SCRATCH, study='E050')
                matched.append(run)
            if len({(run['params'], run['init']) for run in matched}) != 1:
                raise ValueError('E050 initialization or capacity not matched')
            runs.extend(matched)
            observations, _ = evaluate(models, dev, seed, device, deadline, swap, panel_prefix=prefix)
            rows.extend(observations)
            save(out/f'seed_{seed}.json', observations)
            sensitivity.extend(crop_effect(models, dev, seed, device, deadline, swap))
        summary, paired = summarize(rows, 'E050', extra_references=('ordinary',), primary_reference='R158')
        gate = development_gate(summary, rows, arms=4, panel_prefix=prefix)
        for name, items in (('summary', summary), ('paired_changes', paired), ('per_scene', rows),
                            ('initial_check', initial_checks), ('crop_sensitivity', sensitivity)):
            write_csv(out/f'{name}.csv', items)
        save(out/'development_gate.json', gate)
        save(out/'done.json', dict(plan, rows=len(rows), runs=runs, gate_passed=gate['passed'],
                                  seconds=time.monotonic()-started, **memory_report(device)))
        print(f'E050 natural development: {"pass" if gate["passed"] else "does not advance"}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
