"""Local, resumable MoGe-2 adaptation with pinned upstream losses."""

import argparse
from collections import OrderedDict
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from depthModelMax.v5.backend import select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.train import (
    WEIGHT_SHA, event, mac_memory, resource_check, write_npz,
)
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from research_reset.training.trainer import compute_loss
from .data import Corpus, RECIPE, SCRATCH, as_batch, seed_of, synthetic


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, obj):
    part = path.with_suffix('.part')
    part.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    part.replace(path)


def save_state(path, obj):
    if shutil.disk_usage(path.parent).free < 20_000_000_000:
        raise RuntimeError('Scratch volume has less than 20 GB free')
    part = path.with_suffix('.part')
    torch.save(obj, part)
    part.replace(path)


class MPSDinoLayerNorm(torch.nn.LayerNorm):
    """Use CPU FP32 for the shared DINO norm's unreliable MPS backward."""

    def forward(self, x):
        if not torch.is_grad_enabled() or not self.weight.requires_grad:
            return super().forward(x)
        out = F.layer_norm(x.float().cpu(), self.normalized_shape, self.weight.float().cpu(),
                           self.bias.float().cpu(), self.eps)
        return out.to(device=x.device, dtype=x.dtype)


class Fit:
    def __init__(self, args, workspace):
        self.args = args
        self.ws = workspace
        self.device = select_device('auto')
        if self.device.type != 'mps' and not args.bench:
            raise RuntimeError('MPS is unavailable; refusing an unbenchmarked long CPU run')
        self.start = time.monotonic()
        self.start_swap, free = mac_memory()
        if free < 25:
            raise RuntimeError(f'Only {free}% free reported before model setup')
        self.model, info = ma.load_moge2('moge2_vitl', str(self.device))
        if self.device.type == 'mps':
            backbone = self.model.encoder.backbone
            layers = [(backbone, 'norm')]
            for block in backbone.blocks[-2:]:
                layers.extend((block, name) for name in ('norm1', 'norm2'))
            for module, name in layers:
                norm = getattr(module, name)
                repaired = MPSDinoLayerNorm(norm.normalized_shape, eps=norm.eps, device=self.device)
                repaired.load_state_dict(norm.state_dict())
                setattr(module, name, repaired)
        if args.checkpointing:
            self.model.enable_gradient_checkpointing()
        self.params = dict(self.model.named_parameters())
        self.block = self.model.encoder.backbone.blocks
        self.encoder = [p for name, p in self.params.items() if name.startswith('encoder.')]
        self.scale = [p for name, p in self.params.items() if name.startswith('scale_head.')]
        self.decoder = [p for name, p in self.params.items() if not name.startswith(('encoder.', 'scale_head.'))]
        self.optimizer = torch.optim.AdamW([dict(params=self.encoder), dict(params=self.decoder),
                                          dict(params=self.scale)])
        self.lrates = (args.encoder_lr, args.decoder_lr, args.scale_lr)
        self.recipe = json.loads(RECIPE.read_text())['loss']
        for label in ('A', 'B', 'C'):
            if args.no_scale_loss:
                self.recipe[label].pop('metric_scale', None)
            if args.global_geometry:
                self.recipe[label]['points'] = {'global': self.recipe[label]['points']['global']}
                self.recipe[label].pop('normal', None)
        self.corpus = Corpus(workspace, args.views, args.seed, clean=args.clean, expanded=args.expanded)
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.cache_requests = 0
        self.mode = None
        self.best = None
        self.step = 0
        self.stop_signal = False
        self.attempt = time.time_ns()
        snapshot = os.environ.get('RR_S11_SOURCE')
        assets = self.corpus.training
        source = {p.name: ma.sha256_file(p) for p in (Path(__file__), Path(__file__).with_name('data.py'))}
        self.signature = digest(dict(args={k: v for k, v in vars(args).items()
                                          if k not in ('resume', 'seconds', 'stop_at')},
                                     source=source, code=code_identity(), data=self.corpus.dataset_digests, ids=assets,
                                     device=str(self.device), torch=str(torch.__version__),
                                     recipe=self.recipe, weights=WEIGHT_SHA))
        self.info = dict(arguments=vars(args), signature=self.signature, device=str(self.device),
                         model=info['name'], params=info['params'], weights=WEIGHT_SHA, ids=assets,
                         data_digests=self.corpus.dataset_digests, rejected_labels=self.corpus.label_changes,
                         losses=self.recipe, model_config=info['config'], initial_swap_mib=self.start_swap,
                         code_identity=code_identity(), source=source, source_snapshot=snapshot,
                         source_snapshot_sha256=ma.sha256_file(Path(snapshot)) if snapshot else None)

    def set_scope(self, mode):
        if mode == self.mode:
            return
        self.model.encoder.requires_grad_(False)
        if mode == 'late':
            self.block[-2:].requires_grad_(True)
            self.model.encoder.backbone.norm.requires_grad_(True)
            self.model.encoder.output_projections.requires_grad_(True)
        elif mode == 'full':
            self.model.encoder.requires_grad_(True)
        if mode != 'frozen':
            self.cache.clear()
        self.model.scale_head.requires_grad_(self.args.scale_lr > 0)
        self.active = [p for p in self.params.values() if p.requires_grad]
        self.mode = mode
        event('scope', mode=mode, trainable=sum(p.numel() for p in self.active))

    def check(self, step, system=False):
        stats = resource_check(self.start, self.args.seconds, self.device)
        if system:
            swap, free = mac_memory()
            stats.update(swap_mb=swap, free_pct=free)
            if free < 20 or swap - self.start_swap > 768:
                raise MemoryError(f'Memory stop at {step}: {free}% free, {swap-self.start_swap:.1f} MiB swap growth')
        return stats

    def forward(self, batch, tokens, key=None):
        cached = self.mode == 'frozen' and key is not None and self.args.cache
        self.cache_requests += int(cached)
        if cached and key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            enc = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in self.cache[key].items()}
        else:
            autocast = (torch.autocast(self.device.type, dtype=torch.bfloat16) if self.args.bf16
                        else nullcontext())
            with autocast:
                enc = ma.encode(self.model, batch['image'].to(self.device), tokens)
            enc['image_hw'] = tuple(batch['depth'].shape[-2:])
            enc['features'] = enc['features'].float()
            enc['cls'] = enc['cls'].float()
            if cached:
                self.cache[key] = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in enc.items()}
                if len(self.cache) > 96:
                    self.cache.popitem(last=False)
        output = ma.decode(self.model, enc)
        output['metric_scale'] = output.pop('log_scale').exp()
        return output

    def rates(self, step):
        args = self.args
        factor = min(1., step / 32) * (.25 + .75*.5*(1 + math.cos(math.pi*(step-1)/args.steps)))
        warm = min(1., max(0., (step - args.unfreeze_at) / 32))
        for ix, (group, rate) in enumerate(zip(self.optimizer.param_groups, self.lrates)):
            group['lr'] = factor * rate * (warm if ix == 0 else 1.)

    def update(self, step):
        args = self.args
        self.set_scope('frozen' if step <= args.unfreeze_at else args.encoder)
        self.rates(step)
        terms = {}
        images = []
        data_seconds = 0.
        begin = time.monotonic()
        for micro in range(args.accum):
            random.seed(seed_of(args.seed, step, micro, 'loss'))
            torch.manual_seed(seed_of(args.seed, step, micro, 'loss'))
            if args.synthetic:
                sid, view, batch = 'synthetic', 0, self.synthetic_batch
            else:
                load_start = time.monotonic()
                draw_step = 1 if args.repeat_view else step
                sid, view, batch = self.corpus.sample(draw_step, micro, args.accum, args.mixture)
                data_seconds += time.monotonic() - load_start
            # Alternate resolution within each real-source stream. A direct
            # step-parity rule would always train AV2 at the higher resolution.
            draw = (step - 1) * args.accum + micro
            tokens = args.low_tokens
            if args.resolution_at and step >= args.resolution_at and (draw//4 + draw//2 + draw%2) % 2 == 0:
                tokens = args.high_tokens
            out = self.forward(batch, tokens, (sid, view, tokens))
            out = {name: value.float().cpu() for name, value in out.items() if value is not None}
            loss, row = compute_loss(out, batch, self.recipe, 'cpu')
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at {step}, micro {micro}, {sid}')
            (loss / args.accum).backward()
            for key, value in dict(row, total=float(loss.detach())).items():
                terms[key] = terms.get(key, 0.) + value/args.accum
            images.append(dict(id=sid, view=view, label=batch['label_type'][0], tokens=tokens))
        norm = torch.nn.utils.clip_grad_norm_(self.active, 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step = step
        if self.device.type == 'mps':
            torch.mps.synchronize()
            if step % 16 == 0:
                torch.mps.empty_cache()
        return dict(step=step, images=images, scope=self.mode, loss=terms, grad_norm=float(norm),
                    attempt=self.attempt, step_seconds=time.monotonic()-begin,
                    data_seconds=data_seconds, cache_hits=self.cache_hits, cache_requests=self.cache_requests,
                    lr=[g['lr'] for g in self.optimizer.param_groups], **self.check(step, step % 16 == 0 or step == 1))

    def weights(self):
        # Only parameters with Adam state have been updated. Scope changes
        # are monotone, and the full parameter groups remain stable.
        return {k: p.detach().cpu() for k, p in self.params.items() if p in self.optimizer.state}

    def checkpoint(self):
        save_state(self.ws/'latest.pt', dict(weights=self.weights(), optimizer=self.optimizer.state_dict(),
                                            step=self.step, best=self.best, signature=self.signature))

    def restore(self):
        state = torch.load(self.ws/'latest.pt', map_location='cpu', weights_only=True, mmap=True)
        if state['signature'] != self.signature:
            raise ValueError('Resume requires identical code, data and training options')
        if not set(state['weights']) <= set(self.params):
            raise ValueError('Checkpoint parameter schema does not match current model')
        self.model.load_state_dict(state['weights'], strict=False)
        self.optimizer.load_state_dict(state['optimizer'])
        self.step, self.best = state['step'], state['best']
        event('resume', step=self.step)

    @torch.no_grad()
    def evaluate(self):
        preds = {}
        rows = {}
        for sid, frame in self.corpus.dev.items():
            batch = dict(image=torch.from_numpy(frame.rgb.transpose(2, 0, 1))[None].float()/255,
                         depth=torch.from_numpy(frame.depth)[None])
            out = self.forward(batch, 1728)
            rec = ma.recover_depth(out['points'].cpu(), out['mask'].cpu(), out['metric_scale'].cpu().log())
            pred = torch.where(rec['valid'], rec['depth'], 0)[0].numpy()
            preds[sid] = pred
            valid = np.isfinite(frame.depth) & (frame.depth > 0) & np.isfinite(pred) & (pred > 0)
            ratio = pred[valid] / frame.depth[valid]
            if len(ratio) < 10:
                raise ArithmeticError(f'Too little native prediction support for {sid}')
            log_scale = float(np.median(np.log(ratio)))
            coverage = float(valid.sum()/np.isfinite(frame.depth).sum())
            rows[sid] = dict(domain=frame.dataset, raw=float(np.mean(abs(ratio-1))),
                             aligned=float(np.mean(abs(ratio * np.exp(-log_scale)-1))),
                             coverage=coverage)
        # Selection uses a fixed GT denominator and charges each missing
        # prediction one unit of error. Report paired-support metrics separately.
        metric = float(np.mean([r['coverage'] * (.5*r['raw'] + .5*r['aligned']) + (1-r['coverage'])
                               for r in rows.values()]))
        write_npz(self.ws/f'pred_{self.step:04}.npz', **preds)
        atomic_json(self.ws/f'eval_{self.step:04}.json', dict(step=self.step, value=metric, rows=rows))
        if self.best is None or metric < self.best['value']:
            self.best = dict(step=self.step, value=metric)
            if self.step:
                save_state(self.ws/'best.pt', dict(weights=self.weights(), **self.best, signature=self.signature))
        event('eval', step=self.step, dev_metric=metric, best=self.best, **self.check(self.step, True))

    def run(self):
        args = self.args
        workspace = self.ws
        atomic_json(workspace/f'config_{self.attempt}.json', self.info)
        if args.resume:
            self.restore()
        if args.synthetic:
            self.synthetic_batch = as_batch(synthetic(110001))
        if not args.bench and self.step == 0:
            self.set_scope('frozen')
            self.evaluate()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop_signal', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'stop_signal', True))
        last = args.stop_at or args.steps
        with (workspace/'updates.jsonl').open('a') as trace:
            for step in range(self.step + 1, last + 1):
                row = self.update(step)
                print(json.dumps(row, allow_nan=False), file=trace, flush=True)
                if args.bench or step % 32 == 0 or step == last:
                    event('update', **row)
                if not args.bench and (step % args.interval == 0 or step == last or self.stop_signal):
                    self.evaluate()
                    self.checkpoint()
                if self.stop_signal:
                    break
        atomic_json(workspace/'done.json', dict(updates=self.step, best=self.best,
                                               finished=self.step == args.steps, fallbacks=self.corpus.fallbacks,
                                               cache_hits=self.cache_hits, cache_requests=self.cache_requests,
                                               **self.check(self.step, True)))
        return self.step == last


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--steps', type=int, default=640)
    parser.add_argument('--stop-at', type=int)
    parser.add_argument('--seconds', type=float, default=6800)
    parser.add_argument('--interval', type=int, default=64)
    parser.add_argument('--accum', type=int, default=2)
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--seed', type=int, default=11117)
    parser.add_argument('--encoder', choices=('frozen', 'late', 'full'), default='late')
    parser.add_argument('--unfreeze-at', type=int, default=128)
    parser.add_argument('--encoder-lr', type=float, default=5e-7)
    parser.add_argument('--decoder-lr', type=float, default=2.5e-5)
    parser.add_argument('--scale-lr', type=float, default=1e-5)
    parser.add_argument('--low-tokens', type=int, default=1200)
    parser.add_argument('--high-tokens', type=int, default=1728)
    parser.add_argument('--resolution-at', type=int, default=320)
    parser.add_argument('--mixture', choices=('real', 'mixed'), default='real')
    for name in ('clean', 'checkpointing', 'bf16', 'bench', 'synthetic', 'resume', 'repeat-view',
                 'expanded', 'no-scale-loss', 'global-geometry'):
        parser.add_argument(f'--{name}', action='store_true')
    parser.add_argument('--cache', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv[1:])
    if (min(args.steps, args.accum, args.views, args.interval, args.low_tokens, args.high_tokens) < 1
            or args.stop_at is not None and not 0 < args.stop_at <= args.steps
            or (args.synthetic or args.repeat_view) and not args.bench):
        parser.error('Invalid run lengths, views or synthetic test flags')
    workspace = SCRATCH/'runs'/args.run
    if not args.run or Path(args.run).name != args.run or args.run == '..':
        parser.error('Run ID must be a single directory name')
    if not args.bench and not os.environ.get('RR_S11_SOURCE'):
        parser.error('Set RR_S11_SOURCE to the campaign source snapshot before training')
    workspace.mkdir(parents=True, exist_ok=args.resume)
    compat.install()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    if ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA:
        raise ValueError('Unexpected initial weights')
    return 0 if Fit(args, workspace).run() else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
