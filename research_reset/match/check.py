"""Does every model train here, and how long does a step take?  Synthetic photos; nothing is learned or reported as a result.

    python -m research_reset.match.check [--models moge_s,depthpro_s] [--batch 4] [--steps 3]
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from research_reset.match import bench
from research_reset.match.bench import SCRATCH

DINO = SCRATCH / 'weights/dinov2_vits14_pretrain.pth'
NAMES = ('moge_s', 'depthpro_s', 'depthpro_s_nofov', 'depthpro_s_one', 'detail_depth', 'ray_range', 'tile_depth')


def build(name: str):
    if name == 'moge_s':
        from research_reset.match.moge_s import MoGeS
        return MoGeS()
    if name.startswith('depthpro_s'):
        from research_reset.match.depthpro_s import DepthProS
        return DepthProS(name)
    from research_reset.match import candidates, variants
    if name in variants.BUILD:
        return variants.BUILD[name]()
    return {'detail_depth': candidates.DetailDepth, 'ray_range': candidates.RayRange, 'tile_depth': candidates.TileDepth}[name]()


def synthetic(batch: int, device):
    """A tilted wall at 2-4 m, half the images with sharp labels, a hole in each depth map."""
    h, w = 480, 640
    u = torch.linspace(0, 1, w, device=device)
    depth = (2 + 2 * u).expand(batch, h, w).clone()
    depth[:, 100:160, 200:300] = 0
    K = torch.tensor([[550.0, 0, 320], [0, 550, 240], [0, 0, 1]], device=device).repeat(batch, 1, 1)
    return {'image': torch.rand(batch, 3, h, w, device=device), 'depth': depth, 'valid': depth > 0, 'K': K,
            'sharp': torch.arange(batch, device=device) % 2 == 0}


def run(name: str, batch: int, steps: int, device) -> dict:
    torch.manual_seed(0)
    model = build(name)
    model.load_encoder(torch.load(DINO, map_location='cpu', weights_only=True))
    model.to(device).train()
    encoder, rest = model.param_groups()
    opt = torch.optim.AdamW([{'params': encoder, 'lr': 1e-5}, {'params': rest, 'lr': 2e-4}])
    data = synthetic(batch, device)
    times, losses = [], []
    for step in range(steps + 1):
        began = time.time()
        opt.zero_grad(set_to_none=True)
        loss, _ = model.loss(data, step)
        loss.backward()
        if step == 0:
            silent = [n for n, p in model.named_parameters() if p.requires_grad and (p.grad is None or not p.grad.abs().sum() > 0)]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        times.append(time.time() - began)
    model.eval()
    began = time.time()
    out = model.predict(data['image'])
    result = {'model': name, 'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'batch': batch,
              'seconds_per_step': round(sum(times[1:]) / steps, 3), 'predict_seconds_per_image': round((time.time() - began) / batch, 3),
              'loss_first': round(losses[0], 4), 'loss_last': round(losses[-1], 4), 'finite': all(math.isfinite(x) for x in losses),
              'depth_shape': list(out['depth'].shape), 'depth_positive': bool((out['depth'] > 0).all()),
              'parameters_without_gradient': len(silent), 'first_without_gradient': silent[:4]}
    if device.type == 'mps':
        result['gpu_GB'] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    if device.type == 'cuda':
        result['gpu_GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        torch.cuda.reset_peak_memory_stats()
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(NAMES))
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--steps', type=int, default=3)
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    device = bench.pick_device(a.device)
    bad = 0
    for name in a.models.split(','):
        try:
            print(json.dumps(run(name, a.batch, a.steps, device)), flush=True)
        except Exception as error:
            bad += 1
            print(json.dumps({'model': name, 'error': repr(error)[:600]}), flush=True)
        if device.type == 'mps':
            torch.mps.empty_cache()
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
