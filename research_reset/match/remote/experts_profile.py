"""Cost of the expert arms (remote/experts.py) against the dense baseline: step time, latency, memory, active FLOP.

    python -m research_reset.match.remote.experts_profile --run NAME [--designs a,b] [--impls gather,masked]   # a queue job
    python -m research_reset.match.remote.experts_profile --out FILE.json --designs detail12_moge5_blur_xc1       # anywhere

Per design (random weights: none of these depends on the weights; torch.manual_seed(0) before each build) and, for top-k /
hash FFN arms, per implementation (gather: index_select -> expert -> index_add over the experts; masked: every expert on every
token, multiplied by its gate):
  accounting          experts.accounting: total and active parameters, approximate GFLOP (baseline measured + analytic delta)
  train_step_ms       median wall time of one optimiser step (loss forward and backward per micro-batch of MICRO photos, as
                      train.py, then an AdamW step with its two groups) on a synthetic batch of TRAIN_BATCH photos, after
                      WARMUP steps, GPU synchronised around each
  latency_ms          median wall time of model.predict per batch size (default 1 and 8), fp32, after WARMUP calls;
                      latency_per_photo_ms = latency / batch
  peak_memory_mb      torch.cuda.max_memory_allocated: 'train' for the step, 'infer_<b>' per batch size (None off an NVIDIA chip)
  gpu_used_by_others_mb / contaminated   as remote/profile.py: latency means something only on an idle GPU
A CPU run (the smoke test in tests/test_experts.py) measures wall time only and proves nothing about the GPU.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from research_reset.match.remote import experts as ex

ITERS, WARMUP, LIMIT_MB = 20, 5, 500
DEFAULT = ('detail12_moge5_blur',) + tuple('%s_%s' % (ex.BASE, k) for k in ex.SPECS)


def build(name: str):
    if name in ex.BUILDERS:
        return ex.BUILDERS[name]()
    if name == ex.BASE:
        from research_reset.match import variants_moge
        return variants_moge.Detail12Moge5Blur()
    if name == ex.BASE + '_vitb':
        from research_reset.match.remote import vitb
        return vitb.Detail12Moge5BlurViTB()
    from research_reset.match.remote import diagnose                 # other designs of the package (heavier imports)
    return diagnose.build(name)


def synthetic(batch: int, device, size: Tuple[int, int] = (480, 640)) -> Dict[str, torch.Tensor]:
    """check.synthetic at any size: a tilted wall at 2-4 m, half the photos with sharp labels, a hole in each depth map."""
    h, w = size
    u = torch.linspace(0, 1, w, device=device)
    depth = (2 + 2 * u).expand(batch, h, w).clone()
    depth[:, h // 5:h // 3, w // 3:w // 2] = 0
    f = 550.0 * w / 640
    K = torch.tensor([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], device=device).repeat(batch, 1, 1)
    return {'image': torch.rand(batch, 3, h, w, device=device), 'depth': depth, 'valid': depth > 0, 'K': K,
            'sharp': torch.arange(batch, device=device) % 2 == 0}


def _median_ms(fn, iters: int, warmup: int, cuda: bool) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        began = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - began)
    return round(float(np.median(times)) * 1e3, 3)


def profile(name: str, device, size: Tuple[int, int] = (480, 640), train_batch: int = 8, batches: Sequence[int] = (1, 8),
            iters: int = ITERS, warmup: int = WARMUP, impl: Optional[str] = None, micro: int = 2) -> Dict:
    cuda = device.type == 'cuda'
    torch.manual_seed(0)
    model = build(name)
    if impl is not None:
        model.set_impl(impl)
    out = {'design': name, 'impl': impl, 'device': str(device), 'size': list(size), 'train_batch': train_batch, 'micro': micro,
           'accounting': ex.accounting(model, impl or 'gather'), 'peak_memory_mb': None,
           'gpu_used_by_others_mb': None, 'contaminated': None}
    model.to(device)
    if cuda:
        free, total = torch.cuda.mem_get_info()
        out['gpu_used_by_others_mb'] = round((total - free - torch.cuda.memory_allocated()) / 2 ** 20)
        out['contaminated'] = out['gpu_used_by_others_mb'] > LIMIT_MB
        out['peak_memory_mb'] = {}

    old, rest = model.param_groups()
    opt = torch.optim.AdamW([{'params': old, 'lr': 1e-5}, {'params': rest, 'lr': 2e-4}])
    data = synthetic(train_batch, device, size)
    model.train()

    def step():                                                  # as train.py: micro-batches, gradients accumulated
        opt.zero_grad(set_to_none=True)
        for i in range(0, train_batch, micro):
            part = {k: v[i:i + micro] for k, v in data.items()}
            (model.loss(part, 0)[0] * (len(part['image']) / train_batch)).backward()
        opt.step()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    out['train_step_ms'] = _median_ms(step, iters, warmup, cuda)
    if cuda:
        out['peak_memory_mb']['train'] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    del opt
    model.eval()
    out['latency_ms'], out['latency_per_photo_ms'] = {}, {}
    for b in batches:
        x = torch.rand(b, 3, *size, device=device)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            ms = _median_ms(lambda: model.predict(x), iters, warmup, cuda)
        out['latency_ms'][str(b)] = ms
        out['latency_per_photo_ms'][str(b)] = round(ms / b, 3)
        if cuda:
            out['peak_memory_mb']['infer_%d' % b] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    del model
    if cuda:
        torch.cuda.empty_cache()
    return out


def main(argc: int, *argv: str) -> int:
    from research_reset.match import bench
    from research_reset.match.train import CAMPAIGN, write

    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--designs', default=','.join(DEFAULT))
    ap.add_argument('--impls', default='gather,masked', help='implementations compared for top-k / hash FFN arms')
    ap.add_argument('--run', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--iters', type=int, default=ITERS)
    ap.add_argument('--warmup', type=int, default=WARMUP)
    ap.add_argument('--train-batch', type=int, default=8)
    ap.add_argument('--micro', type=int, default=2)
    ap.add_argument('--batches', default='1,8')
    ap.add_argument('--size', default='480x640', help='H x W')
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv[1:])
    if bool(a.run) == bool(a.out):
        ap.error('give --run (a queue job) or --out')
    device = bench.pick_device(a.device)
    size = tuple(int(v) for v in a.size.split('x'))
    batches = [int(v) for v in a.batches.split(',')]
    path = CAMPAIGN / 'experiments' / a.run / 'result.json' if a.run else Path(a.out)
    rows = []
    result = {'status': 'running', 'protocol': 'remote/experts_profile.py: fp32, %s, train batch %d in micro-batches of %d, inference batches %s, '
              'median of %d after %d warm-up' % (a.size, a.train_batch, a.micro, a.batches, a.iters, a.warmup), 'rows': rows}
    for name in a.designs.split(','):
        key = name.split('_vitb_', 1)[1] if '_vitb_' in name else name[len(ex.BASE) + 1:]
        spec = ex.SPECS.get(key)
        impls = [None]
        if spec is not None and spec.part == 'ffn' and spec.route in ('top1', 'top2', 'hash'):
            impls = a.impls.split(',')
        for impl in impls:
            try:
                row = profile(name, device, size, a.train_batch, batches, a.iters, a.warmup, impl, a.micro)
            except RuntimeError as err:                          # e.g. out of memory: recorded, the others still run
                row = {'design': name, 'impl': impl, 'error': str(err)[:500]}
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            rows.append(row)
            print(row, flush=True)
            write(path, result)
    result['status'] = 'complete'
    write(path, result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
