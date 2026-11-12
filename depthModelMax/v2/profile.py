"""Hardware profiling: measure candidate configurations and recommend the largest useful one.

  python -m depthModelMax.v2.profile --out RUNS/profile [--hours 40] [--two-gpu]

Each candidate runs in its own subprocess on one GPU (so an out-of-memory
failure cannot poison later candidates) with synthetic batches at the real
shapes, in stage-3 (fine-tuning) mode, which is the memory peak. Recorded:
trainable parameters, peak allocated/reserved VRAM, forward+backward time,
optimizer-step time, images/s, and images reachable in the budget.

Selection: among candidates that fit (peak reserved <= --vram-limit GiB) and
reach at least --min-images in the budget with both GPUs, choose the largest
backbone, then the most trainable parameters, then the highest throughput.
Giant is therefore chosen only if it can make real optimisation progress.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ORDER = {'small': 0, 'base': 1, 'large': 2, 'giant': 3}
CANDIDATES = [
    # backbone, unfreeze_blocks, batch per GPU, grad checkpointing
    ('giant', 8, 2, True), ('giant', 16, 2, True), ('giant', -1, 1, True),
    ('large', -1, 4, False), ('large', -1, 4, True), ('large', -1, 8, True), ('large', 12, 6, False),
    ('base', -1, 8, False),
]


def run_one(backbone, unfreeze, batch, ckpt, crop, steps, env, nproc=1, extra=()) -> dict:
    cmd = [sys.executable, '-m', 'depthModelMax.v2.train', '--run-dir', os.devnull, '--profile-one',
           '--backbone', backbone, '--unfreeze-blocks', str(unfreeze), '--batch', str(batch), '--crop', crop,
           '--profile-steps', str(steps), *(['--grad-ckpt'] if ckpt else []), *extra]
    if nproc > 1:
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', str(nproc), *cmd[1:]]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    for line in proc.stdout.splitlines():
        if line.startswith('PROFILE_JSON '):
            return {'ok': True, **json.loads(line[len('PROFILE_JSON '):])}
    tail = (proc.stderr or proc.stdout)[-600:]
    return {'ok': False, 'backbone': backbone, 'unfreeze_blocks': unfreeze, 'batch_per_gpu': batch, 'grad_ckpt': ckpt,
            'error': 'out of memory' if 'out of memory' in tail.lower() else tail}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--crop', default='336x448')
    p.add_argument('--hours', type=float, default=40.0)
    p.add_argument('--gpus', type=int, default=2, help='GPUs the real run will use (throughput scaling)')
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--vram-limit', type=float, default=22.5)
    p.add_argument('--min-images', type=float, default=1.5e6, help='minimum images seen in the budget to count as useful')
    p.add_argument('--two-gpu', action='store_true', help='re-measure the winner with 2-GPU DDP')
    p.add_argument('--only', help='comma list of backbones to try')
    p.add_argument('--ablation', default='query', help='model/loss setting to profile (memory differs per head)')
    a = p.parse_args(argv)
    extra = ('--ablation', a.ablation)
    a.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': os.environ.get('PROFILE_GPU', '0')}
    results = []
    for backbone, unfreeze, batch, ckpt in CANDIDATES:
        if a.only and backbone not in a.only.split(','):
            continue
        print(f'[profile] {backbone} unfreeze={unfreeze} batch={batch} ckpt={ckpt} ...', flush=True)
        r = run_one(backbone, unfreeze, batch, ckpt, a.crop, a.steps, env, extra=extra)
        if r['ok']:
            # Scale to the real run: GPUs in parallel, ~8% lost to DDP all-reduce over PCIe (no NVLink) and validation.
            r['est_images_budget'] = int(r['images_per_s'] * a.gpus * 0.92 * a.hours * 3600)
            r['fits'] = max(r.get('peak_reserved_gib', [0])) <= a.vram_limit
            print(f'    {r["step_s"]:.3f} s/step, {r["images_per_s"]:.1f} img/s/GPU, peak {r.get("peak_reserved_gib")} GiB, '
                  f'trainable {r["params_trainable"]:,}, ~{r["est_images_budget"]:,} images in {a.hours} h', flush=True)
        else:
            print(f'    failed: {r["error"][:200]}', flush=True)
        results.append(r)
    useful = [r for r in results if r['ok'] and r['fits'] and r['est_images_budget'] >= a.min_images]
    useful.sort(key=lambda r: (ORDER[r['backbone']], r['params_trainable'], r['images_per_s']), reverse=True)
    choice = useful[0] if useful else None
    if choice and a.two_gpu:
        env2 = {**os.environ}
        env2.pop('CUDA_VISIBLE_DEVICES', None)
        choice['ddp_2gpu'] = run_one(choice['backbone'], choice['unfreeze_blocks'], choice['batch_per_gpu'],
                                     choice['grad_ckpt'], a.crop, a.steps, env2, nproc=2, extra=extra)
    (a.out / 'profile.json').write_text(json.dumps({'results': results, 'choice': choice, 'hours': a.hours}, indent=2))
    if choice:
        rec = {'ablation': a.ablation, 'backbone': choice['backbone'], 'unfreeze_blocks': choice['unfreeze_blocks'],
               'batch': choice['batch_per_gpu'], 'grad_ckpt': choice['grad_ckpt'], 'crop': a.crop}
        (a.out / 'recommended.json').write_text(json.dumps(rec, indent=2))
        print(f'[profile] recommended: {json.dumps(rec)} -> {a.out / "recommended.json"}')
    else:
        print('[profile] no candidate met the memory and throughput requirements; see profile.json')
    return 0 if choice else 1


if __name__ == '__main__':
    sys.exit(main())
