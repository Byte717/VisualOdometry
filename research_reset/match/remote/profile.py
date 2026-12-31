"""Parameters, operations, GPU latency and memory of designs, per 640 x 480 photo.

    python -m research_reset.match.remote.profile --run NAME --designs a,b,c        # a job of the night queue
    python -m research_reset.match.remote.profile --out FILE.json --designs a,b     # anywhere

Per design (random weights: none of these depends on the weights):
  params_M            all parameters; trainable_M: those with requires_grad; active_M: those that received a non-zero
                      gradient in one training step of the loss on a synthetic batch of 2 (an unused head is not active)
  gflop_inference     cost.py's protocol: torch's FlopCounterMode on the CPU, attention added by hand, two operations
                      per multiply-add; one photo, camera not given
  gflop_train         the same for one forward and backward of the loss, per photo
  latency_ms          median of ITERS forward passes of model.predict on one photo, fp32, after WARMUP passes, with the GPU
                      synchronised around each; p10 and p90 next to it
  vram_inference_mb   peak memory allocated by that pass; vram_train_mb for the training step at batch 2
Latency means something only on an idle GPU: gpu_used_by_others_mb is recorded and a run above LIMIT_MB is marked
contaminated; keep such numbers out of any comparison.  Not measured on a CPU-only machine (the fields are None).
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from research_reset.match import bench, check, cost
from research_reset.match.train import CAMPAIGN, write

ITERS, WARMUP, LIMIT_MB = 50, 10, 500


def counts(model) -> dict:
    train_step = model.train()
    batch = check.synthetic(2, torch.device('cpu'))
    for p in model.parameters():
        p.grad = None
    model.loss(batch, 0)[0].backward()
    active = sum(p.numel() for p in model.parameters() if p.grad is not None and bool(p.grad.abs().sum() > 0))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    del train_step
    return {'params_M': round(total / 1e6, 3), 'trainable_M': round(trainable / 1e6, 3), 'active_M': round(active / 1e6, 3)}


def flops(model) -> dict:
    model = copy.deepcopy(model).cpu().eval()
    data = check.synthetic(2, torch.device('cpu'))
    with cost.counter() as inference:
        with torch.no_grad():
            model.predict(data['image'][:1])
    model.train()
    with cost.counter() as training:
        model.loss(data, 0)[0].backward()
    return {'gflop_inference': round(inference.get_total_flops() / 1e9, 2), 'gflop_train': round(training.get_total_flops() / 2e9, 2)}


def timing(model, device, iters: int = ITERS, warmup: int = WARMUP) -> dict:
    cuda = device.type == 'cuda'
    model = copy.deepcopy(model).to(device).eval()
    x = torch.rand(1, 3, 480, 640, device=device)

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
    out = {'device': str(device), 'latency_ms': None, 'latency_p10_ms': None, 'latency_p90_ms': None, 'vram_inference_mb': None,
           'vram_train_mb': None, 'gpu_used_by_others_mb': None, 'contaminated': None}
    if cuda:
        free, total = torch.cuda.mem_get_info()
        out['gpu_used_by_others_mb'] = round((total - free - torch.cuda.memory_allocated()) / 2 ** 20)
        out['contaminated'] = out['gpu_used_by_others_mb'] > LIMIT_MB
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup):
            model.predict(x)
        seconds = []
        for _ in range(iters):
            began = clock()
            model.predict(x)
            seconds.append(clock() - began)
    ms = np.array(seconds) * 1e3
    out.update({'latency_ms': round(float(np.median(ms)), 2), 'latency_p10_ms': round(float(np.percentile(ms, 10)), 2),
                'latency_p90_ms': round(float(np.percentile(ms, 90)), 2)})
    if cuda:
        out['vram_inference_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        model.loss(check.synthetic(2, device), 0)[0].backward()
        out['vram_train_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        torch.cuda.empty_cache()
    return out


def profile(name: str, build, device, iters: int = ITERS) -> dict:
    torch.manual_seed(0)
    model = build(name)
    return {**counts(copy.deepcopy(model)), **flops(model), **timing(model, device, iters)}


def main(argc: int, *argv: str) -> int:
    from research_reset.match.remote import diagnose
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--designs', required=True)
    ap.add_argument('--run', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--iters', type=int, default=ITERS)
    a = ap.parse_args(argv[1:])
    if bool(a.run) == bool(a.out):
        ap.error('give --run (a queue job) or --out')
    device = bench.pick_device(None)
    path = CAMPAIGN / 'experiments' / a.run / 'result.json' if a.run else Path(a.out)
    table = {}
    for name in a.designs.split(','):
        table[name] = profile(name, diagnose.build, device, a.iters)
        print(name, table[name], flush=True)
    write(path, {'status': 'complete', 'protocol': 'remote/profile.py: 640 x 480, camera not given, fp32, batch 1 (training step batch 2)',
                 'designs': table})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
