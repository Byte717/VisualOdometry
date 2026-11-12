"""DepthModelMax V2 trainer (single GPU, DDP, or FSDP2), time-budgeted and resumable.

Stages
  0  environment, GPU, backbone-weight, and dataset validation
  1  smoke test: forward/backward/optimizer steps (lr = 0) in both training
     modes; the measured step times set how many steps fit the time budget
  2  train decoder + refiner with the backbone frozen
  3  fine-tune the last ``--unfreeze-blocks`` backbone blocks (-1 = all) with a
     smaller backbone learning rate
  4  re-validate the best checkpoint and (optionally) evaluate it on official
     held-out splits, which are never used for training or selection

Launch with torchrun, e.g.
  torchrun --standalone --nproc-per-node 2 -m depthModelMax.v2.train --run-dir RUN --data-root DATA \
      --ablation query --init-from OLD_RUN/checkpoints/best_infer.pt

The default ablation is ``query``: learned distance-conditioned similarity
maps, with metric depth recovered by the differentiable ratio-curve fit and
supervised end to end (see ``losses.py``). ``--init-from`` copies compatible
weights from an older V2 checkpoint (read-only) into a NEW run; the optimizer
starts fresh. Training needs CUDA; CPU runs require ``--allow-cpu``.

Normally started through ``scripts/max train`` (see ``cli.py``). Stop gracefully
by creating ``RUN/STOP`` (``scripts/max stop`` does this): every rank sees it
after the current optimizer step, before any validation starts, and between
validation batches; the latest checkpoint is written and the process exits 0.
``RUN/status.json`` carries the trainer state (starting, smoke_test, training,
validating, saving, stopping, stopped, final_eval, finished) and
``RUN/heartbeat`` is touched after every step. ``--resume`` continues from ``RUN/checkpoints/latest.pt``
including optimizer, schedule, data stream position, and RNG state.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import platform
import random
import signal
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import dataset as _dataset_module
from .data.dataset import TrainDataset, ValDataset, WeightedDistributedSampler, build_splits, gpu_color_augment

if getattr(_dataset_module, 'DATASET_API', 1) < 2 or not hasattr(WeightedDistributedSampler, 'draw_fractions'):
    raise ImportError(f'{_dataset_module.__file__} is older than train.py (needs DATASET_API >= 2: domain-balanced '
                      'sampling, draw_fractions, per-row domains). Sync the whole depthModelMax/v2 directory.')
from .losses import ABLATIONS, LossConfig, compute_losses, make_targets
from .metrics import depth_metrics
from .model import (DepthModelV2, ModelConfig, count_parameters, init_from_checkpoint, normalize, prepare_input,
                    restore_map)

FULL_FORMAT = 'depthmax_v2_full'
INFER_FORMAT = 'depthmax_v2_infer'
CODE_VERSION = 'v2-query-1'   # bump when model/loss semantics change in a way resume should warn about


# ----------------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--config', type=Path, help='JSON of argument defaults (e.g. the profiler recommendation)')
    p.add_argument('--datasets', default='nyu:1,diode:1.5,hypersim:1,vkitti2:0.5',
                   help='name:weight list; datasets whose caches are not ready are skipped')
    p.add_argument('--no-domain-balance', action='store_true',
                   help='sample rows of mixed-domain datasets (DIODE indoor+outdoor) uniformly instead of per domain')
    p.add_argument('--ablation', choices=sorted(ABLATIONS), default='query')
    p.add_argument('--init-from', type=Path, help='older V2 checkpoint (best_infer.pt or latest.pt) to copy compatible '
                   'weights from; read only, new run only, optimizer not loaded')
    p.add_argument('--init-exclude', action='append', default=[], help='regex of parameter names not to copy (repeatable)')
    p.add_argument('--allow-cpu', action='store_true', help='permit running without CUDA (tests only)')
    # learned query decoder / curve fit
    p.add_argument('--query-channels', type=int, default=96)
    p.add_argument('--query-stride', type=int, choices=(2, 4), default=4)
    p.add_argument('--query-blocks', type=int, default=2)
    p.add_argument('--query-chunk', type=int, default=8)
    p.add_argument('--no-query-checkpoint', action='store_true', help='keep per-query activations instead of recomputing')
    p.add_argument('--mixture-components', type=int, default=16)
    p.add_argument('--fit-candidates', type=int, default=256)
    p.add_argument('--fit-sigma', type=float, default=0.1, help='softmin posterior std (log-depth) at the end of training and at inference')
    p.add_argument('--fit-sigma-start', type=float, default=0.3, help='softmin std at step 0 (cosine-annealed to --fit-sigma)')
    p.add_argument('--fit-anneal-frac', type=float, default=0.3, help='fraction of all steps over which the softmin std anneals')
    p.add_argument('--infer-queries', type=int, default=32)
    p.add_argument('--recovery-queries', type=int, default=24, help='GT-independent training queries used by the depth fit')
    p.add_argument('--ratio-weight', type=float, help='override the ablation\'s similarity-loss weight')
    p.add_argument('--short-side', type=int, default=384, help='pixel scale of training caches / validation inputs')
    p.add_argument('--backbone', choices=('small', 'base', 'large', 'giant'), default='large')
    p.add_argument('--bins', type=int, default=64)
    p.add_argument('--no-refiner', action='store_true')
    p.add_argument('--crop', default='336x448', help='training crop HxW (multiples of 14)')
    p.add_argument('--batch', type=int, default=4, help='images per GPU per micro-step')
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--hours', type=float, default=40.0, help='wall-clock training budget for stages 1-3')
    p.add_argument('--stage2-frac', type=float, default=0.12, help='fraction of the budget with the backbone frozen')
    p.add_argument('--stage2-steps', type=int, help='override measured schedule')
    p.add_argument('--stage3-steps', type=int, help='override measured schedule (0 skips fine-tuning)')
    p.add_argument('--unfreeze-blocks', type=int, default=-1, help='backbone blocks trained in stage 3 (-1 = all)')
    p.add_argument('--lr', type=float, default=2e-4, help='new layers')
    p.add_argument('--lr-backbone', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--grad-ckpt', action='store_true', help='activation checkpointing in the backbone')
    p.add_argument('--fsdp', action='store_true', help='FSDP2 sharding instead of DDP (for models whose full training state does not fit one GPU)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--val-every', type=int, help='steps between validations (default: about every 30 min)')
    p.add_argument('--max-val', type=int, default=300, help='validation images per dataset')
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--ckpt-every-min', type=float, default=30.0)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-steps', type=int, default=6)
    p.add_argument('--final-eval', action='store_true', help='stage 4: evaluate best weights on official held-out splits')
    p.add_argument('--no-pretrained', action='store_true', help='random backbone (tests only)')
    p.add_argument('--backbone-depth', type=int, help='truncate backbone blocks (tests only)')
    p.add_argument('--profile-one', action='store_true', help='synthetic-data memory/speed probe, prints JSON')
    p.add_argument('--profile-steps', type=int, default=8)
    args = p.parse_args(argv)
    if args.config:
        defaults = json.loads(args.config.read_text())
        explicit = {a.dest for a in p._actions if any(s in (argv or sys.argv[1:]) for s in a.option_strings)}
        for k, v in defaults.items():
            k = k.replace('-', '_')
            if hasattr(args, k) and k not in explicit:
                setattr(args, k, v)
    args.crop = tuple(int(v) for v in str(args.crop).lower().split('x'))
    if any(v % 14 for v in args.crop):
        p.error('--crop sides must be multiples of 14')
    return args


# ----------------------------------------------------------------------------
# Distributed helpers
# ----------------------------------------------------------------------------

def setup_dist(allow_cpu: bool = False):
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if torch.cuda.is_available():
        if local >= torch.cuda.device_count():
            raise SystemExit(f'LOCAL_RANK {local} but only {torch.cuda.device_count()} CUDA devices are visible')
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
        cuda_probe(device)
    elif allow_cpu:
        device = torch.device('cpu')
    else:
        raise SystemExit('CUDA is not available (torch.cuda.is_available() is False). GPU training refuses to fall '
                         'back to CPU; check the venv\'s torch build, the driver, and CUDA_VISIBLE_DEVICES, '
                         'or pass --allow-cpu for a CPU test run.')
    if world > 1:
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=30),
                                device_id=device if device.type == 'cuda' else None)
    return rank, local, world, device


def cuda_probe(device: torch.device) -> None:
    """Fail fast unless this rank can really allocate and compute on its GPU (before any data or model work)."""
    try:
        a = torch.randn(1024, 1024, device=device)
        b = (a @ a.T).sum().item()
        free, total = torch.cuda.mem_get_info(device)
    except Exception as error:  # driver/toolkit mismatch, busy or broken device
        raise SystemExit(f'CUDA device {device} failed an allocation/matmul test: {type(error).__name__}: {error}')
    if not math.isfinite(b):
        raise SystemExit(f'CUDA device {device} returned a non-finite matmul result')
    if free < 2 * 2**30:
        raise SystemExit(f'CUDA device {device} has only {free / 2**30:.1f} of {total / 2**30:.1f} GiB free; '
                         'another process is using it (see nvidia-smi)')


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def all_reduce(t: torch.Tensor, op=None) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


def log(msg: str) -> None:
    if is_main():
        print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------
# Model / optimizer construction
# ----------------------------------------------------------------------------

# Arguments that change the model or loss; on --resume they are taken from the checkpoint.
MODEL_ARG_KEYS = ('backbone', 'ablation', 'bins', 'no_refiner', 'unfreeze_blocks', 'fsdp', 'backbone_depth', 'crop',
                  'query_channels', 'query_stride', 'query_blocks', 'query_chunk', 'no_query_checkpoint',
                  'mixture_components', 'fit_candidates', 'fit_sigma', 'fit_sigma_start', 'fit_anneal_frac',
                  'infer_queries', 'recovery_queries', 'ratio_weight', 'short_side', 'no_domain_balance')


def model_config(args) -> ModelConfig:
    ab = ABLATIONS[args.ablation]
    overrides = {'depth': args.backbone_depth} if args.backbone_depth else {}
    kw = dict(backbone=args.backbone, head=ab['head'], bins=args.bins, refiner=not args.no_refiner,
              grad_checkpointing=args.grad_ckpt, pretrained=not args.no_pretrained, backbone_overrides=overrides,
              query_channels=args.query_channels, query_stride=args.query_stride, query_blocks=args.query_blocks,
              query_chunk=args.query_chunk, query_checkpoint=not args.no_query_checkpoint,
              mixture_components=args.mixture_components, fit_candidates=args.fit_candidates,
              fit_sigma=args.fit_sigma, infer_queries=args.infer_queries, input_short_side=args.short_side)
    kw.update(ab.get('model', {}))
    if args.no_refiner:
        kw['refiner'] = False
    return ModelConfig(**kw)


def loss_config(args) -> LossConfig:
    kw = dict(ABLATIONS[args.ablation]['loss'])
    kw['recovery_queries'] = args.recovery_queries
    if args.ratio_weight is not None:
        kw['ratio'] = args.ratio_weight
    return LossConfig(**kw)


def fit_sigma_at(args, step: int, total_steps: int) -> float:
    """Softmin width schedule: cosine from --fit-sigma-start to --fit-sigma over --fit-anneal-frac of training.

    A wide softmin early gives every candidate near the fit a gradient while
    the responses are still far from ratio curves; annealing sharpens the
    recovered depth. The model additionally keeps sigma >= 1.5 candidate steps.
    """
    start, end = args.fit_sigma_start, args.fit_sigma
    if start is None or start <= end:
        return end
    anneal = max(1, int(args.fit_anneal_frac * max(1, total_steps)))
    t = min(1.0, step / anneal)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * t))


def param_groups(model: DepthModelV2, args) -> list[dict]:
    groups = {('backbone', True): [], ('backbone', False): [], ('new', True): [], ('new', False): []}
    for name, p in model.named_parameters():
        part = 'backbone' if name.startswith('backbone.') else 'new'
        decay = p.ndim > 1 and 'pos_embed' not in name and 'cls_token' not in name and 'reg_token' not in name
        groups[(part, decay)].append(p)
    out = []
    for (part, decay), params in groups.items():
        if params:
            out.append({'params': params, 'part': part, 'base_lr': args.lr_backbone if part == 'backbone' else args.lr,
                        'weight_decay': args.weight_decay if decay else 0.0, 'lr': 0.0})
    return out


def build(args, device, stage: int, state: dict | None):
    """Model + wrapper + optimizer for a stage, optionally loading a full state."""
    cfg = model_config(args)
    if state is not None:
        cfg = dataclasses.replace(cfg, pretrained=False)
    model = DepthModelV2(cfg)
    if state is not None:
        model.load_state_dict(state['model'])
    elif getattr(args, 'init_from', None):
        report = init_from_checkpoint(model, args.init_from, args.init_exclude, log=log)
        if is_main() and not args.profile_one:
            write_json(args.run_dir / 'init_report.json', report)
    trainable_backbone = model.set_backbone_trainable(args.unfreeze_blocks if stage >= 3 else 0)
    model.to(device)
    if args.fsdp and dist.is_initialized():
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if device.type == 'cuda' else None
        kw = {'mp_policy': mp} if mp else {}
        for block in model.backbone.blocks:
            fully_shard(block, **kw)
        # Keep the query distances (forward kwargs) in fp32; autocast already handles the image.
        root_mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False) \
            if device.type == 'cuda' else None
        fully_shard(model, **({'mp_policy': root_mp} if root_mp else {}))
        wrapped = model
    elif dist.is_initialized():
        wrapped = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None,
            gradient_as_bucket_view=True, find_unused_parameters=False)
    else:
        wrapped = model
    fused = device.type == 'cuda' and not args.fsdp
    optimizer = torch.optim.AdamW(param_groups(model, args), betas=(0.9, 0.999), fused=fused)
    if state is not None and state.get('optimizer') is not None:
        load_optimizer(model, optimizer, state['optimizer'], args)
    return model, wrapped, optimizer, trainable_backbone


def load_optimizer(model, optimizer, osd, args) -> None:
    if args.fsdp and dist.is_initialized():
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict
        set_optimizer_state_dict(model, optimizer, osd, options=StateDictOptions(full_state_dict=True))
    else:
        optimizer.load_state_dict(osd)


def gather_state(model, optimizer, args) -> tuple[dict, dict | None]:
    """Full (unsharded) model and optimizer state on CPU. Collective under FSDP."""
    if args.fsdp and dist.is_initialized():
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_state_dict
        options = StateDictOptions(full_state_dict=True, cpu_offload=True)
        if optimizer is None:   # get_state_dict needs an optimizer; weights-only saves use the model API
            return get_model_state_dict(model, options=options), None
        msd, osd = get_state_dict(model, optimizer, options=options)
        return msd, osd
    msd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return msd, optimizer.state_dict() if optimizer is not None else None


def set_lr(optimizer, stage: int, step_in_stage: int, stage_steps: int, warmup: int) -> float:
    warm = min(1.0, (step_in_stage + 1) / max(1, min(warmup, stage_steps // 5 + 1)))
    progress = min(1.0, step_in_stage / max(1, stage_steps))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    factor = warm * (0.02 + 0.98 * cosine)
    for g in optimizer.param_groups:
        g['lr'] = 0.0 if (g['part'] == 'backbone' and stage < 3) else g['base_lr'] * factor
    return factor


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------

def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    torch.save(obj, tmp)
    with open(tmp, 'r+b') as f:  # writable handle: fsync needs one on Windows
        os.fsync(f.fileno())
    if path.exists():
        prev = path.with_name(path.stem + '.prev' + path.suffix)
        os.replace(path, prev)  # keep one older copy in case the newest is ever unreadable
    os.replace(tmp, path)


def rng_state() -> dict:
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s.get('cuda') and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            torch.cuda.set_rng_state_all(s['cuda'])


def backbone_revision(timm_id: str) -> str:
    """timm id plus the Hugging Face snapshot hash of the cached weights, when available."""
    try:
        from huggingface_hub import try_to_load_from_cache
        for fname in ('model.safetensors', 'pytorch_model.bin'):
            path = try_to_load_from_cache(f'timm/{timm_id}', fname)
            if isinstance(path, str):
                return f'timm/{timm_id}@{Path(path).parent.name}'
    except Exception:
        pass
    return f'timm/{timm_id}'


def load_full(path: Path) -> dict:
    blob = torch.load(path, map_location='cpu', weights_only=False)
    if blob.get('format') != FULL_FORMAT:
        raise ValueError(f'{path} is not a full V2 training checkpoint')
    return blob


def latest_valid_checkpoint(ckpt_dir: Path) -> Path | None:
    for name in ('latest.pt', 'latest.prev.pt'):
        path = ckpt_dir / name
        if path.is_file():
            try:
                load_full(path)
                return path
            except Exception as error:  # truncated or corrupt: fall back to the previous one
                log(f'checkpoint {path} unreadable ({error}); trying the previous one')
    return None


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

@torch.no_grad()
def validate(model, wrapped, val_splits, device, amp: bool, rank: int, world: int, stopper=None) -> dict:
    """Held-out training-side scenes at the training pixel scale. Selection uses the refined depth only.

    Query heads also report the curve-fit depth before refinement (``fit_abs_rel``)
    and the similarity-map error at the inference queries (``ratio_mse``).
    """
    wrapped.eval()
    short = model.config.input_short_side
    results = {}
    for split in val_splits:
        ds = ValDataset(split, short)
        n = len(ds)
        steps = math.ceil(n / world)  # every rank runs the same number of forwards (required by FSDP)
        # abs_rel, rmse, d1, images, fit_abs_rel, ratio_sq_sum, ratio_count
        sums = torch.zeros(7, device=device, dtype=torch.float64)
        for k in range(steps):
            # Every rank reaches the same k, so this collective is safe; a stop request aborts validation.
            if stopper is not None and k % 8 == 0 and stopper.check(device):
                wrapped.train()
                return {'aborted': True}
            i = k * world + rank
            item = ds[min(i, n - 1)]
            rgb = item['rgb'][None].to(device).float() / 255
            x, valid = prepare_input(rgb, short, model.patch)
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                out = wrapped(x)
            gt = item['depth'].to(device)
            size = gt.shape[-2:]
            pred = restore_map(out['log_depth'], x.shape[-2:], valid, size).exp()[:, 0]
            if i >= n:
                continue
            mask = item['mask'].to(device)
            rows = depth_metrics(pred, gt, mask)
            if not rows:
                continue
            r = rows[0]
            sums[:4] += torch.tensor([r['abs_rel'], r['rmse'], r['d1'], 1.0], device=device, dtype=torch.float64)
            if 'S' in out:
                fit = restore_map(out['coarse_log_depth'], x.shape[-2:], valid, size).exp()[:, 0]
                fr = depth_metrics(fit, gt, mask)
                sums[4] += fr[0]['abs_rel'] if fr else 0.0
                S = restore_map(out['S'], x.shape[-2:], valid, size)                     # (1,Q,H,W)
                lq = out['queries'].float().log()[:, :, None, None]
                m = (mask & (gt > 0))[:, None]
                target = torch.exp(-(lq - gt.clamp_min(1e-6).log()[:, None]).abs())
                sums[5] += ((S - target).square() * m).sum().double()
                sums[6] += (m.sum() * S.shape[1]).double()
        all_reduce(sums)
        c = max(1.0, sums[3].item())
        res = {'abs_rel': sums[0].item() / c, 'rmse': sums[1].item() / c, 'd1': sums[2].item() / c,
               'images': int(sums[3].item())}
        if model.is_query_head:
            res['fit_abs_rel'] = sums[4].item() / c
            res['ratio_mse'] = sums[5].item() / max(1.0, sums[6].item())
        results[split.name] = res
    wrapped.train()
    if results:
        # Equal weight per dataset/domain so large datasets do not hide regressions on small ones.
        results['score'] = sum(r['abs_rel'] for r in results.values()) / len(results)
    return results


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

class Stopper:
    """Graceful stop on SIGTERM/SIGINT or a STOP file; agreed across ranks."""

    def __init__(self, run_dir: Path) -> None:
        self.flag = False
        self.stop_file = run_dir / 'STOP'
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError):
                signal.signal(sig, self._handle)

    def _handle(self, *_):
        self.flag = True

    def check(self, device) -> bool:
        local = self.flag or self.stop_file.exists()
        t = torch.tensor([1.0 if local else 0.0], device=device)
        return all_reduce(t, dist.ReduceOp.MAX if dist.is_initialized() else None).item() > 0


def to_device(batch: dict, device, train: bool) -> tuple[torch.Tensor, ...]:
    rgb = batch['rgb'].to(device, non_blocking=True).float() / 255
    if train:
        rgb = gpu_color_augment(rgb)
    return (normalize(rgb), batch['depth'].to(device, non_blocking=True), batch['mask'].to(device, non_blocking=True),
            batch['dmin'].to(device), batch['dmax'].to(device))


def micro_step(model, wrapped, batch, device, amp, lcfg, scale: float, sync: bool) -> dict[str, float]:
    x, depth, mask, dmin, dmax = to_device(batch, device, True)
    targets = make_targets(depth, mask, dmin, dmax, lcfg, model.log_min, model.log_max,
                           queries=model.is_query_head or lcfg.ratio > 0)
    ctx = contextlib.nullcontext() if sync or not hasattr(wrapped, 'no_sync') else wrapped.no_sync()
    with ctx:
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            if model.is_query_head:
                # One backbone pass; all queries decoded from shared features. Recovery queries drive the
                # differentiable depth fit, supervision queries only add similarity maps.
                out = wrapped(x, queries=targets['recovery_queries'], extra_queries=targets['supervision_queries'])
            else:
                out = wrapped(x)
        terms = compute_losses(model, out, targets, lcfg)
        (terms['total'] * scale).backward()
    return {k: v.detach() for k, v in terms.items()}


def optimizer_step(model, optimizer, clip: float) -> float:
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(params, clip) if params else torch.zeros(())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    norm = norm.full_tensor() if hasattr(norm, 'full_tensor') else norm
    return float(norm)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def environment_report(device, world) -> dict:
    rep = {'host': socket.gethostname(), 'python': sys.version.split()[0], 'torch': torch.__version__,
           'platform': platform.platform(), 'world_size': world, 'device': str(device),
           'cuda': torch.version.cuda, 'gpus': []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            rep['gpus'].append({'index': i, 'name': prop.name, 'memory_gib': round(prop.total_memory / 2**30, 1)})
        rep['bf16'] = torch.cuda.is_bf16_supported()
    return rep


def profile_one(args, device, rank, world) -> None:
    """Synthetic forward/backward/optimizer probe of one configuration (stage-3 mode)."""
    torch.manual_seed(0)
    args.no_pretrained = True  # identical memory/speed; avoids downloading every candidate's weights
    args.init_from = None
    model, wrapped, optimizer, trainable_bb = build(args, device, 3, None)
    lcfg = loss_config(args)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    H, W = args.crop
    B = args.batch
    batch = {'rgb': torch.randint(0, 255, (B, 3, H, W), dtype=torch.uint8),
             'depth': torch.rand(B, 1, H, W) * 9 + 0.5, 'mask': torch.ones(B, 1, H, W, dtype=torch.bool),
             'dmin': torch.full((B,), 0.1), 'dmax': torch.full((B,), 10.0)}
    for g in optimizer.param_groups:
        g['lr'] = 0.0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    times, fb, opt = [], [], []
    for i in range(args.profile_steps):
        sync = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None
        sync()
        t0 = time.perf_counter()
        micro_step(model, wrapped, batch, device, amp, lcfg, 1.0, True)
        sync()
        t1 = time.perf_counter()
        optimizer_step(model, optimizer, args.clip)
        sync()
        t2 = time.perf_counter()
        if i >= 2:
            fb.append(t1 - t0)
            opt.append(t2 - t1)
            times.append(t2 - t0)
    counts = count_parameters(model)
    result = {'backbone': args.backbone, 'ablation': args.ablation, 'unfreeze_blocks': args.unfreeze_blocks, 'batch_per_gpu': B,
              'crop': list(args.crop), 'grad_ckpt': args.grad_ckpt, 'fsdp': args.fsdp, 'world_size': world,
              'params_total': counts['total'], 'params_trainable': counts['trainable'],
              'trainable_backbone': trainable_bb,
              'fwd_bwd_s': float(np.median(fb)), 'optimizer_s': float(np.median(opt)), 'step_s': float(np.median(times)),
              'images_per_s': B * world / float(np.median(times))}
    if device.type == 'cuda':
        peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30, torch.cuda.max_memory_reserved(device) / 2**30], device=device)
        peaks = [peak.clone() for _ in range(world)]
        if dist.is_initialized():
            dist.all_gather(peaks, peak)
        result['peak_allocated_gib'] = [round(p[0].item(), 2) for p in peaks]
        result['peak_reserved_gib'] = [round(p[1].item(), 2) for p in peaks]
    result['images_in_40h'] = int(result['images_per_s'] * 40 * 3600)
    if is_main():
        print('PROFILE_JSON ' + json.dumps(result), flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    rank, local, world, device = setup_dist(args.allow_cpu)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.profile_one:
        profile_one(args, device, rank, world)
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    run = args.run_dir
    ckpt_dir, log_dir = run / 'checkpoints', run / 'logs'
    if is_main():
        os.umask(0o077)
        for d in (run, ckpt_dir, log_dir):
            d.mkdir(parents=True, exist_ok=True)
    barrier()
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    stopper = Stopper(run)
    status_extra: dict = {}

    def set_status(state: str, **extra) -> None:
        """RUN/status.json: what the trainer is doing now (read by scripts/max status)."""
        status_extra.update(extra)
        if is_main():
            write_json(run / 'status.json', {**status_extra, 'state': state, 'pid': os.getpid(),
                                             'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'code_version': CODE_VERSION})

    def heartbeat() -> None:
        if is_main():
            (run / 'heartbeat').touch()

    set_status('starting')

    # ---------------- Stage 0: environment, data, weights ----------------
    log('stage 0: environment and data validation')
    env = environment_report(device, world)
    log(json.dumps(env))
    weights = dict((kv.split(':')[0], float(kv.split(':')[1]) if ':' in kv else 1.0) for kv in args.datasets.split(','))
    train_splits, val_splits, data_info = build_splits(args.data_root, list(weights), seed=args.seed, max_val=args.max_val)
    log('datasets: ' + json.dumps(data_info))
    if not train_splits:
        raise SystemExit(f'no training data ready under {args.data_root}; run scripts/prepare_max_data.sh')
    state = None
    resume_path = latest_valid_checkpoint(ckpt_dir) if args.resume else None
    if args.resume and resume_path is None:
        raise SystemExit(f'--resume given but no valid checkpoint in {ckpt_dir}')
    if not args.resume and (ckpt_dir / 'latest.pt').exists():
        raise SystemExit(f'{ckpt_dir / "latest.pt"} exists; use --resume or a new --run-dir (checkpoints are never overwritten)')
    if args.init_from and not args.resume:
        src = args.init_from.expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f'--init-from {src} does not exist')
        if src.is_relative_to(run.resolve()):
            raise SystemExit(f'--init-from {src} is inside the new run directory {run}; use a NEW --run-dir')
        args.init_from = src
        log(f'initializing a new run from {src} (read only; its run directory is never written)')
    if resume_path:
        state = load_full(resume_path)
        saved_args = state['args']
        for key in MODEL_ARG_KEYS:
            if key in saved_args and saved_args[key] != getattr(args, key) and not (key == 'crop' and tuple(saved_args[key]) == args.crop):
                log(f'resume: using saved {key}={saved_args[key]} (command line had {getattr(args, key)})')
                setattr(args, key, tuple(saved_args[key]) if key == 'crop' else saved_args[key])
        log(f'resuming from {resume_path} at stage {state["stage"]} step {state["step"]}')
    # Download pretrained weights once (rank 0) before other ranks read the cache.
    if state is None and not args.no_pretrained:
        if is_main():
            DepthModelV2(dataclasses.replace(model_config(args), pretrained=True))
        barrier()

    train_ds = TrainDataset(train_splits, args.crop)
    ds_weights = [weights[s.name] for s in train_splits]
    epoch_size = max(1000, len(train_ds))
    sampler = WeightedDistributedSampler(train_ds, ds_weights, epoch_size, rank, world, args.seed,
                                         domain_balance=not args.no_domain_balance)
    draws = sampler.draw_fractions()
    for s, frac, groups in zip(train_splits, draws, train_ds.groups):
        doms = [s.domain_of(int(s.indices[g[0]])) for g in groups if len(g)]
        sizes = [len(g) for g in groups if len(g)]
        shares = list(frac.values())
        detail = ', '.join(f'{d}: {n} rows, {100 * p:.1f}% of draws' for d, n, p in
                           zip(doms, sizes, shares if len(shares) == len(doms) else [sum(shares) * n / max(1, sum(sizes)) for n in sizes]))
        log(f'train data {s.name}: {len(s.indices)} rows ({detail})')

    def loader():
        return DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                          pin_memory=device.type == 'cuda', drop_last=True, persistent_workers=False,
                          prefetch_factor=4 if args.workers else None)

    sched = state['schedule'] if state else None
    lcfg = loss_config(args)
    step_images = args.batch * args.accum * world
    budget_s = args.hours * 3600

    # ---------------- Stage 1: smoke test and schedule ----------------
    if sched is None:
        log('stage 1: smoke test (lr = 0, weights unchanged)')
        set_status('smoke_test')
        timings = {}
        init_state = None
        for stage in (2, 3):
            if stage == 3 and args.stage3_steps == 0:
                continue
            if stopper.check(device):
                log('stop requested during the smoke test; no checkpoint exists yet')
                set_status('stopped', reason='stop requested before the first checkpoint')
                if dist.is_initialized():
                    dist.destroy_process_group()
                return 0
            model, wrapped, optimizer, trainable_bb = build(args, device, stage, init_state)
            if init_state is None:
                init_state = {'model': {k: v.clone() for k, v in gather_state(model, None, args)[0].items()}}
            for g in optimizer.param_groups:
                g['lr'] = 0.0
            it = iter(loader())
            times = []
            for i in range(args.smoke_steps):
                t0 = time.perf_counter()
                for a in range(args.accum):
                    terms = micro_step(model, wrapped, next(it), device, amp, lcfg, 1 / args.accum, a == args.accum - 1)
                gnorm = optimizer_step(model, optimizer, args.clip)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)
                bad = [k for k, v in terms.items() if not torch.isfinite(v)]
                if bad or not math.isfinite(gnorm):
                    raise SystemExit(f'smoke test: non-finite {bad or "gradient norm"} in stage {stage}')
            t = float(np.median(times[1:] if len(times) > 2 else times))
            counts = count_parameters(model)
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.0
            timings[stage] = {'step_s': t, 'trainable': counts['trainable'], 'trainable_backbone': trainable_bb,
                              'peak_gib': round(peak, 2), 'losses': {k: float(v) for k, v in terms.items()}}
            log(f'  stage {stage} mode: {t:.3f} s/step, {step_images / t:.1f} img/s, trainable {counts["trainable"]:,}, '
                f'peak {peak:.1f} GiB, losses {timings[stage]["losses"]}')
            del model, wrapped, optimizer, it
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        usable = budget_s * 0.92  # leave time for validation and checkpoints
        s2 = args.stage2_steps if args.stage2_steps is not None else int(usable * args.stage2_frac / timings[2]['step_s'])
        s3 = args.stage3_steps if args.stage3_steps is not None else (
            int(usable * (1 - args.stage2_frac) / timings[3]['step_s']) if 3 in timings else 0)
        val_every = args.val_every or max(50, int(1800 / timings.get(3, timings[2])['step_s']))
        sched = {'stage2_steps': max(1, s2), 'stage3_steps': max(0, s3), 'val_every': val_every, 'timings': timings,
                 'budget_hours': args.hours, 'step_images': step_images}
        log(f'schedule: {json.dumps({k: v for k, v in sched.items() if k != "timings"})}')
        state = {'model': init_state['model'], 'optimizer': None, 'stage': 2, 'step': 0, 'step_in_stage': 0,
                 'epoch': 0, 'offset': 0, 'elapsed': 0.0, 'best': None, 'history': []}
        if is_main():
            write_json(run / 'config.json', {'code_version': CODE_VERSION,
                                             'args': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                                             'model_config': model_config(args).to_dict(), 'loss_config': lcfg.to_dict(),
                                             'schedule': sched, 'environment': env})
            write_json(run / 'data_splits.json', {'weights': weights, 'info': data_info,
                                                  'train': {s.name: s.indices.tolist() for s in train_splits},
                                                  'val': {s.name: s.indices.tolist() for s in val_splits}})

    # ---------------- Stages 2 and 3 ----------------
    stage = state['stage']
    best = state.get('best')
    history = state.get('history', [])
    elapsed0 = state.get('elapsed', 0.0)
    t_start = time.time()
    if state.get('rng'):
        set_rng_state(state['rng'])
    else:
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        random.seed(args.seed + rank)

    def elapsed() -> float:
        return elapsed0 + time.time() - t_start

    def save(model, optimizer, stage, step, step_in_stage, tag='latest') -> None:
        msd, osd = gather_state(model, optimizer, args)
        if is_main():
            blob = {'format': FULL_FORMAT, 'model': msd, 'optimizer': osd, 'stage': stage, 'step': step,
                    'step_in_stage': step_in_stage, 'epoch': sampler.epoch, 'offset': consumed[0],
                    'elapsed': elapsed(), 'best': best, 'history': history[-2000:], 'schedule': sched,
                    'args': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                    'model_config': model_config(args).to_dict(), 'loss_config': lcfg.to_dict(),
                    'backbone_id': backbone_revision(model.backbone_id), 'rng': rng_state(),
                    'code_version': CODE_VERSION, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
            atomic_save(blob, ckpt_dir / f'{tag}.pt')
            write_json(ckpt_dir / f'{tag}.json', {'file': f'{tag}.pt', 'format': FULL_FORMAT, 'stage': stage, 'step': step,
                                                  'saved': blob['saved'], 'bytes': (ckpt_dir / f'{tag}.pt').stat().st_size,
                                                  'code_version': CODE_VERSION, 'model_config': blob['model_config']})
            log(f'saved {ckpt_dir / (tag + ".pt")} (stage {stage}, step {step})')
        barrier()

    def save_infer(model, metrics, step) -> None:
        msd, _ = gather_state(model, None, args)
        if is_main():
            atomic_save({'format': INFER_FORMAT, 'state_dict': msd,
                         'model_config': dataclasses.replace(model_config(args), pretrained=False).to_dict(),
                         'backbone_id': backbone_revision(model.backbone_id), 'step': step, 'val': metrics,
                         'input': 'RGB in [0,1], ImageNet mean/std normalization, H and W multiples of 14 (use model.predict)',
                         'output': 'metric depth in meters', 'code_version': CODE_VERSION}, ckpt_dir / 'best_infer.pt')
            write_json(ckpt_dir / 'best_infer.json', {'file': 'best_infer.pt', 'format': INFER_FORMAT, 'step': step,
                                                      'val': metrics, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')})
        barrier()

    consumed = [state.get('offset', 0)]  # per-rank samples consumed in the current virtual epoch
    sampler.set_state(state.get('epoch', 0), consumed[0])
    step = state['step']
    step_in_stage = state['step_in_stage']
    last_ckpt = time.time()
    stop_reason = None

    def batches():
        while True:
            sampler.set_state(sampler.epoch, consumed[0])
            for batch in loader():
                consumed[0] += args.batch
                yield batch
            sampler.set_state(sampler.epoch + 1, 0)
            consumed[0] = 0

    while stage <= 3:
        stage_steps = sched['stage2_steps'] if stage == 2 else sched['stage3_steps']
        if step_in_stage >= stage_steps:
            stage, step_in_stage = stage + 1, 0
            continue
        model, wrapped, optimizer, trainable_bb = build(args, device, stage, state)
        state = None  # free the CPU copy
        counts = count_parameters(model)
        log(f'stage {stage}: {stage_steps - step_in_stage} steps remaining, trainable {counts["trainable"]:,} '
            f'(backbone {trainable_bb:,}), {step_images} images/step')
        set_status('training', step=step, stage=stage, total_steps=sched['stage2_steps'] + sched['stage3_steps'], best=best)
        meter, t_log = {}, time.perf_counter()
        it = batches()
        while step_in_stage < stage_steps:
            factor = set_lr(optimizer, stage, step_in_stage, stage_steps, args.warmup)
            if model.is_query_head:
                model.fit_sigma_train = fit_sigma_at(args, step, sched['stage2_steps'] + sched['stage3_steps'])
            for a in range(args.accum):
                terms = micro_step(model, wrapped, next(it), device, amp, lcfg, 1 / args.accum, a == args.accum - 1)
                for k, v in terms.items():
                    meter[k] = meter.get(k, 0.0) + float(v) / args.accum
            gnorm = optimizer_step(model, optimizer, args.clip)
            step += 1
            step_in_stage += 1
            meter['grad_norm'] = meter.get('grad_norm', 0.0) + gnorm
            meter['n'] = meter.get('n', 0) + 1
            heartbeat()
            if not math.isfinite(gnorm):
                log(f'warning: non-finite gradient norm at step {step}')
            if step % args.log_every == 0:
                dt = time.perf_counter() - t_log
                n = meter.pop('n')
                row = {'step': step, 'stage': stage, 'lr_factor': round(factor, 5),
                       **({'fit_sigma': round(model.fit_sigma_train, 4)} if model.is_query_head else {}),
                       **{k: round(v / n, 5) for k, v in meter.items()},
                       'img_s': round(n * step_images / dt, 2), 'elapsed_h': round(elapsed() / 3600, 3),
                       'time': time.strftime('%Y-%m-%d %H:%M:%S')}
                if device.type == 'cuda':
                    row['peak_gib'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                history.append(row)
                if is_main():
                    with (log_dir / 'metrics.jsonl').open('a') as f:
                        f.write(json.dumps(row) + '\n')
                set_status('training', **row, total_steps=sched['stage2_steps'] + sched['stage3_steps'], best=best)
                log(' '.join(f'{k}={v}' for k, v in row.items() if k != 'time'))
                meter, t_log = {}, time.perf_counter()
            end_of_stage = step_in_stage >= stage_steps
            # Stop and budget are checked after every optimizer step and BEFORE validation, so a stop
            # request never waits for a validation pass.
            if stopper.check(device):
                stop_reason = 'stop requested'
            elif elapsed() > budget_s:
                stop_reason = 'time budget reached'
            if stop_reason:
                set_status('stopping', step=step, reason=stop_reason)
                save(model, optimizer, stage, step, step_in_stage)
                break
            if step % sched['val_every'] == 0 or end_of_stage:
                set_status('validating', step=step)
                metrics = validate(model, wrapped, val_splits, device, amp, rank, world, stopper)
                if metrics.get('aborted'):
                    stop_reason = 'stop requested'
                    log(f'stop requested during validation at step {step}; validation abandoned')
                    set_status('stopping', step=step, reason=stop_reason)
                    save(model, optimizer, stage, step, step_in_stage)
                    break
                log(f'validation step {step}: {json.dumps(metrics)}')
                if is_main():
                    with (log_dir / 'validation.jsonl').open('a') as f:
                        f.write(json.dumps({'step': step, 'stage': stage, **metrics}) + '\n')
                if metrics and (best is None or metrics['score'] < best['score']):
                    best = {'step': step, 'stage': stage, **metrics}
                    save_infer(model, metrics, step)
                    log(f'new best (mean AbsRel {metrics["score"]:.4f}) -> {ckpt_dir / "best_infer.pt"}')
                set_status('training', step=step, best=best, last_val={'step': step, **metrics})
            if end_of_stage:
                break
            if time.time() - last_ckpt > args.ckpt_every_min * 60:
                set_status('saving', step=step)
                save(model, optimizer, stage, step, step_in_stage)
                last_ckpt = time.time()
                set_status('training', step=step)
        if stop_reason:
            break
        # Stage complete: persist, then rebuild with the next stage's trainable set.
        stage, step_in_stage = stage + 1, 0
        save(model, optimizer, stage, step, 0)
        last_ckpt = time.time()
        del model, wrapped, optimizer, it
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if stage <= 3:
            state = load_full(ckpt_dir / 'latest.pt')

    if stop_reason:
        log(f'stopped: {stop_reason}; resume with --resume (latest checkpoint {ckpt_dir / "latest.pt"})')
        set_status('stopped', reason=stop_reason, step=step, best=best)
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0


    # ---------------- Stage 4 ----------------
    log(f'stage 4: training finished at step {step}; best {json.dumps(best)}')
    if args.final_eval and (ckpt_dir / 'best_infer.pt').exists() and not stopper.check(device):
        set_status('final_eval', step=step, best=best)
        if is_main():
            from .evaluate import evaluate_checkpoint
            evaluate_checkpoint(ckpt_dir / 'best_infer.pt', args.data_root, run / 'eval', device=device)
        # no barrier: evaluation can outlast the NCCL timeout; other ranks just exit
    set_status('finished', step=step, best=best)
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    sys.exit(main())
