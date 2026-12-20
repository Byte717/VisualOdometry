"""Bounded, paired cached-feature experiment. Invoke from repo root with -m, using a new output directory."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.evaluation.metrics import score
from research_reset.training.run_experiment import UPSTREAM
from research_reset.training.trainer import compute_loss
from .branches import verify_moge
from .model import Architecture, ma
from .scenes import render

TRAIN = range(100, 112)
DEV = range(200, 208)
TOKENS = 192
SEED = 51
KEYS = ('abs_rel', 'aligned_abs_rel', 'edge_f1')


def load(name, device):
    verify_moge(ma.CHECKPOINTS['moge2_'+name], name)
    return ma.load_moge2('moge2_'+name, device)[0].requires_grad_(False)


def predict(out):
    r = ma.recover_depth(out['points'], out['mask'], out['metric_scale'].log())
    return r['depth'][0].cpu(), r['valid'][0].cpu()


def params(model):
    return {'total': sum(p.numel() for p in model.parameters()),
            'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main(argc: int, *argv: str) -> int:
    path, device = Path(argv[1]), argv[2]
    path.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    def log(kind, **data):
        elapsed = time.monotonic()-start
        if device == 'mps':
            torch.mps.synchronize()
            data['driver_bytes'] = torch.mps.driver_allocated_memory()
        row = dict(kind=kind, elapsed_s=elapsed, max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **data)
        with (path/'events.jsonl').open('a') as f:
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
        if kind != 'step':
            print(f'{elapsed:.1f}s', kind, data.get('arm', ''), data.get('metrics', ''), flush=True)
        if elapsed > 900 or data.get('driver_bytes', 0) > 10_000_000_000:
            raise RuntimeError('Local resource limit reached')

    recipe = UPSTREAM['loss']['A']
    loss_cfg = {'A': {'points': {k: recipe['points'][k] for k in ('global', 'normal')},
                      'metric_scale': recipe['metric_scale']}}
    log('config', revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        code_identity=code_identity(), argv=argv, seed=SEED, train=list(TRAIN), dev=list(DEV),
        torch=torch.__version__, precision='fp32', device=device, tokens=TOKENS, loss_cpu=loss_cfg,
        weights={k: ma.sha256_file(p) for k, p in ma.CHECKPOINTS.items()})
    data = {i: render(i) for i in (*TRAIN, *DEV)}
    base = load('vitb', 'cpu')
    with torch.no_grad():
        rgb = data[100]['image']
        cpu = base(rgb, TOKENS)
        base = base.to(device)
        ref = base(rgb.to(device), TOKENS)
        err = {k: (ref[k].cpu()-v).abs().max().item() for k, v in cpu.items()}
        log('backend', cpu_device_max_abs=err, shape={k: list(v.shape) for k, v in ref.items()})
        if max(err.values()) > .05:
            raise RuntimeError(err)
        preds = {'B': {i: predict(base(data[i]['image'].to(device), TOKENS)) for i in DEV}}
        log('reference', arm='B', **params(base))
        large = load('vitl', device)
        preds['L'] = {i: predict(large(data[i]['image'].to(device), TOKENS)) for i in DEV}
        log('reference', arm='L', **params(large))
        del large
        preds['ensemble'] = {}
        for i in DEV:
            a, ma_ = preds['B'][i]
            b, mb = preds['L'][i]
            preds['ensemble'][i] = ((a*b).clamp_min(0).sqrt(), ma_ & mb)

    cache = {}
    arms = {'concat': dict(mode='concat', detail=False), 'gate': dict(mode='gate'),
            'attention': dict(mode='attention'), 'plain_bins': dict(mode='ordered', routing=False),
            'ordered': dict(mode='ordered')}
    for arm, opts in arms.items():
        torch.manual_seed(SEED)
        model = Architecture(base, **opts).to(device)
        if model.source not in cache:
            cache[model.source] = {i: model.cache(s['image'].to(device), TOKENS) for i, s in data.items()}
        enc = cache[model.source]
        with torch.no_grad():
            init = model.forward_features(enc[100])
            diff = max((init[k]-v).abs().max().item() for k, v in ref.items())
            log('init', arm=arm, options=opts, parity=diff, **params(model),
                shapes={k: list(v.shape) for k, v in enc[100].items() if torch.is_tensor(v)})
            if diff != 0:
                raise RuntimeError('Initialization mismatch')
        cfg = {**loss_cfg, 'distribution_weight': .05 if opts['mode'] == 'ordered' else 0}
        opt = torch.optim.AdamW(model.adapter.parameters(), lr=1e-4)
        model.train()
        for i in TRAIN:
            opt.zero_grad(set_to_none=True)
            output = model.forward_features(enc[i])
            loss, stats = compute_loss({k: v.cpu() for k, v in output.items()}, data[i], cfg, 'cpu')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.adapter.parameters(), 1., error_if_nonfinite=True)
            if not norm > 0 or not loss.isfinite():
                raise RuntimeError('Invalid training signal')
            opt.step()
            log('step', arm=arm, scene=i, loss=loss.item(), grad_norm=norm.item(), **stats)
        with torch.no_grad():
            model.eval()
            preds[arm] = {i: predict(model.forward_features(enc[i])) for i in DEV}
        log('trained', arm=arm)
        del opt, model, output, loss

    rows = []
    for i in DEV:
        gt = data[i]['depth'][0]
        common = gt.isfinite()
        for p in preds.values():
            depth, valid = p[i]
            common = common & valid & depth.isfinite() & (depth > 0)
        for arm, p in preds.items():
            depth, valid = p[i]
            metrics = score(depth, common, gt, gt.isfinite())
            native = (valid & depth.isfinite() & (depth > 0) & gt.isfinite()).sum().item()
            row = dict(arm=arm, scene=i, gt=int(gt.isfinite().sum()), native_valid=native,
                       common_valid=int(common.sum()), failed=metrics is None)
            if metrics:
                row.update({k: metrics.get(k) for k in KEYS})
            rows.append(row)
    (path/'per_image.json').write_text(json.dumps(rows, indent=1, allow_nan=False))
    for arm in preds:
        items = [r for r in rows if r['arm'] == arm]
        log('result', arm=arm, metrics={k: float(np.mean([r[k] for r in items])) for k in KEYS},
            valid=sum(r['common_valid'] for r in items), gt=sum(r['gt'] for r in items))
    log('complete')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
