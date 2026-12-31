"""Train one level-field model, then score it.  Every model gets the same photos, budget, optimiser and schedule.

    python -m research_reset.match.train --model moge_s --run moge_s__s0 [--steps 2000 --batch 8 --micro 2 --seed 0]
                                         [--lr-encoder 1e-5 --lr-new 2e-4] [--sources arkit,hypersim] [--no-bench]

Checkpoints every 200 steps and resumes from the last one.  The development split (arkit_dev) is the only one a choice may
be based on; NYUv2, iBims-1 and DIODE are reported next to the released models and never used to choose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.match import bench, data
from research_reset.match.check import build

# the level field's folder unless a later campaign names its own
CAMPAIGN = bench.REPO / os.environ.get('MATCH_CAMPAIGN', 'DepthModelMax_Research/campaigns/depthpro75_20261227')
RUNS = bench.SCRATCH / 'runs'
DINO = bench.SCRATCH / 'weights/dinov2_vits14_pretrain.pth'
DEV = ('arkit_dev', 'hypersim_dev')                                  # choices may rest on these only
SPLITS = DEV + ('nyu', 'ibims', 'diode_in')


def code_digest() -> str:
    here = Path(__file__).resolve().parent
    files = sorted(here.glob('*.py')) + sorted((here.parent / 'third_party/depth_pro_s').rglob('*.py'))
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(bench.REPO).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def schedule(step: int, steps: int, warm: int) -> float:
    if step < warm:
        return (step + 1) / warm
    x = (step - warm) / max(1, steps - warm)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, x)))


def predictor(model, device):
    """bench.py's predict(image, K): photos larger than the training size are shrunk to 640 wide, depth brought back."""
    @torch.no_grad()
    def predict(image, K):
        h, w = image.shape[:2]
        scale = min(1.0, data.W / w)
        small = image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        x = torch.from_numpy(small.astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(device)
        Ks = None
        if K is not None:
            Ks = torch.from_numpy(np.diag([sw / w, sh / h, 1.0]).astype(np.float32) @ K)[None].to(device)
        depth = model.predict(x, Ks)['depth'][0].float().cpu().numpy()
        return depth if (sh, sw) == (h, w) else cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    return predict


@torch.no_grad()
def average_in(shadow: dict, model, step: int):
    """Running average of the weights, over about the last 1,000 steps by the end.  Training itself is untouched."""
    decay = min(0.999, (1 + step) / (10 + step))
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            shadow[name].lerp_(value, 1 - decay)
        else:
            shadow[name].copy_(value)


def score(model, device, run: str, result: dict, no_bench: bool):
    """Every split's per-photo scores and result.json for the weights now in the model."""
    out = CAMPAIGN / 'experiments' / run
    model.eval()
    for split in DEV if no_bench else SPLITS:
        for protocol in ('U', 'K'):
            if split == 'diode_in' and protocol == 'K':                               # the archive's DIODE focal is doubtful
                continue
            summary, _ = bench.score(predictor(model, device), split, protocol, csv_path=out / f'per_image_{split}_{protocol}.csv')
            result['splits'][f'{split}_{protocol}'] = summary
            write(out / 'result.json', result)
            print(run, split, protocol, {k: round(summary[k], 4) for k in ('absrel', 'd1', 'absrel_si', 'size')}, flush=True)
    result['status'] = 'complete'
    write(out / 'result.json', result)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--model', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--micro', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr-encoder', type=float, default=1e-5)
    ap.add_argument('--lr-new', type=float, default=2e-4)
    ap.add_argument('--sources', default='arkit')
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--no-bench', action='store_true', help='score the development split only')
    ap.add_argument('--zoom-max', type=float, default=None, help='longest training zoom (default 1.25)')
    ap.add_argument('--zoom-min', type=float, default=None, help='shortest training zoom (default 0.8; below 1 pads)')
    ap.add_argument('--centre', type=float, default=None, help='largest crop offset from the middle, as a fraction')
    ap.add_argument('--still', type=float, default=None, help='share of training photos kept as they are: no zoom, no border')
    ap.add_argument('--encoder', default=None, help='adapted encoder weights under SCRATCH/runs, e.g. NAME/encoder.pt')
    ap.add_argument('--ema-run', default=None, help='also average the weights while training and score the average as this run')
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    device = bench.pick_device(a.device)

    out, scratch = CAMPAIGN / 'experiments' / a.run, RUNS / a.run
    scratch.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    model = build(a.model)
    model.load_encoder(torch.load(RUNS / a.encoder if a.encoder else DINO, map_location='cpu', weights_only=True))
    model.to(device).train()
    stream = data.Stream(a.sources.split(','), a.batch, a.seed, a.zoom_max or 1.25, a.zoom_min or 0.8, a.centre, a.still or 0.0)

    cfg = {k: v for k, v in vars(a).items() if k not in ('device', 'no_bench') and v is not None}
    encoder, rest = model.param_groups()
    groups = []
    for params, lr in ((encoder, a.lr_encoder), (rest, a.lr_new)):                    # no weight decay on biases and norms
        for decay, chosen in ((0.05, [p for p in params if p.ndim > 1]), (0.0, [p for p in params if p.ndim <= 1])):
            groups.append({'params': chosen, 'lr': lr, 'base_lr': lr, 'weight_decay': decay})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    identity = {'config': cfg, 'data': stream.manifest(), 'code_sha256': code_digest(),
                'git': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=bench.REPO, capture_output=True, text=True).stdout.strip(),
                'params': sum(p.numel() for p in model.parameters()), 'torch': torch.__version__, 'device': str(device)}
    if a.encoder:
        identity['encoder_sha256'] = hashlib.sha256((RUNS / a.encoder).read_bytes()).hexdigest()

    start, done_seconds, last, shadow = 0, 0.0, scratch / 'last.pt', None
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        if ck['config'] != cfg or ck['data_sha256'] != identity['data']['sha256']:
            raise SystemExit(f'{a.run}: the checkpoint was made with another configuration or data set; use a new run name')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        start, done_seconds = ck['step'], ck['seconds']
        if a.ema_run:
            shadow = {k: v.to(device) for k, v in ck['ema'].items()}
        print(f'resumed at step {start}', flush=True)
    if a.ema_run and shadow is None:
        shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    write(out / 'config.json', identity)

    log = (out / 'train.jsonl').open('a')
    began, skipped = time.time(), 0
    # an NVIDIA chip outruns the photo loading, so there the next batch is prepared while this one trains (same batches)
    loader, pending = ThreadPoolExecutor(1) if device.type == 'cuda' else None, None
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * schedule(step, a.steps, min(a.warmup, max(1, a.steps // 10)))
        if loader is None:
            batch = stream(step, device)
        else:
            ready = pending.result() if pending else stream(step, 'cpu')
            pending = loader.submit(stream, step + 1, 'cpu') if step + 1 < a.steps else None
            batch = {k: v.to(device) for k, v in ready.items()}
        opt.zero_grad(set_to_none=True)
        logs = {}
        for i in range(0, a.batch, a.micro):
            part = {k: v[i:i + a.micro] for k, v in batch.items()}
            loss, terms = model.loss(part, step)
            (loss * (len(part['image']) / a.batch)).backward()
            for k, v in terms.items():
                logs[k] = logs.get(k, 0) + v * len(part['image']) / a.batch
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
            if shadow is not None:
                average_in(shadow, model, step)
        else:
            skipped += 1
            if skipped > max(5, a.steps // 100):
                raise RuntimeError(f'{skipped} steps with non-finite gradients')
        if step % 20 == 0 or step == a.steps - 1:
            seconds = done_seconds + time.time() - began
            rec = {'step': step, 'seconds': round(seconds, 1), 'grad_norm': float(norm), 'skipped': skipped,
                   **{k: round(v, 5) for k, v in logs.items()}}
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(a.run, json.dumps(rec), flush=True)
        if (step + 1) % 200 == 0 or step == a.steps - 1:
            tmp = scratch / 'last.tmp'
            torch.save({'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': step + 1, 'config': cfg,
                        'data_sha256': identity['data']['sha256'], 'seconds': done_seconds + time.time() - began,
                        **({'ema': shadow} if shadow is not None else {})}, tmp)
            os.replace(tmp, last)

    trained = {'skipped_steps': skipped, 'train_seconds': round(done_seconds + time.time() - began, 1)}
    score(model, device, a.run, {**identity, 'status': 'scoring', **trained, 'splits': {}}, a.no_bench)
    if shadow is not None:                                      # the averaged weights, saved and scored as their own run
        model.load_state_dict(shadow)
        averaged = {**identity, 'config': {**cfg, 'run': a.ema_run, 'averaged_from': a.run}}
        (RUNS / a.ema_run).mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict(), 'step': a.steps, 'config': averaged['config']}, RUNS / a.ema_run / 'last.pt')
        write(CAMPAIGN / 'experiments' / a.ema_run / 'config.json', averaged)
        score(model, device, a.ema_run, {**averaged, 'status': 'scoring', **trained, 'splits': {}}, a.no_bench)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
