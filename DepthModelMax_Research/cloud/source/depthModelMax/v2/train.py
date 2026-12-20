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

Distributed decisions (why multi-GPU runs cannot drift apart)
  Every collective must be issued by every rank in the same order. Each
  decision that leads to a different sequence of collectives is therefore
  made once and shared:
  * the schedule (stage lengths, validation interval) is computed on rank 0
    from the SLOWEST rank's smoke-test step times and broadcast; ranks then
    verify they hold identical integers;
  * after every optimizer step ONE all-reduce carries the stop request (any
    rank), the time-budget and checkpoint-due decisions (rank 0's clock
    only), and the values that decide the next collectives (step, stage,
    stage length, validate now, stage ends now), which must match on all
    ranks or training aborts at once with an explanation instead of hanging;
  * validation steps and stage ends follow from the shared step counter and
    schedule; "new best" is decided on rank 0 and broadcast;
  * on resume rank 0 picks the checkpoint file and broadcasts its path.
  (The first query_teacher run computed the schedule per rank from local
  timings, so the ranks disagreed on the stage-2 length: one rank started
  validation, a scalar all-reduce, while the other sent gradients, and NCCL
  timed out after 30 minutes.)

GPU count changes on resume (e.g. a 2-GPU checkpoint resumed on 1 GPU)
  The model and optimizer state are not sharded under DDP, so they load
  unchanged. The global batch (images per optimizer step) is preserved by
  recomputing ``--accum`` for the new GPU count (refused if impossible unless
  ``--allow-batch-change``), so the step-indexed learning-rate schedule and
  stage lengths keep their meaning. The data stream keeps the saved epoch
  length and continues at the same global position. The saved time budget
  and elapsed time are kept; ``--budget-hours`` sets a new total explicitly.

Normally started through ``scripts/max train`` (see ``cli.py``). Stop gracefully
by creating ``RUN/STOP`` (``scripts/max stop`` does this): every rank sees it
after the current optimizer step, before any validation starts, and between
validation batches; the latest checkpoint is written and the process exits 0.
``RUN/status.json`` carries the trainer state (starting, smoke_test, training,
validating, saving, stopping, stopped, final_eval, finished) and
``RUN/heartbeat`` is touched after every step. ``--resume`` continues from ``RUN/checkpoints/latest.pt``
including optimizer, schedule, data stream position, and RNG state; the
checkpoint it starts from is first hard-linked (no copy, no extra space) into
``RUN/checkpoints/resume_points/stepNNNNNNN/`` so later saves never remove it.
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
import re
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

if getattr(_dataset_module, 'DATASET_API', 1) < 4 or not hasattr(WeightedDistributedSampler, 'draw_fractions'):
    raise ImportError(f'{_dataset_module.__file__} is older than train.py (needs DATASET_API >= 3: domain-balanced '
                      'sampling, draw_fractions, per-row domains, focal lengths, intrinsics, world-size independent '
                      'data stream). '
                      'Sync the whole depthModelMax/v2 directory.')
from .losses import ABLATIONS, LossConfig, compute_losses, make_targets
from .metrics import depth_metrics
from .model import (DepthModelV2, ModelConfig, count_parameters, init_from_checkpoint, normalize, prepare_input,
                    restore_map)
from .schedule import (ScheduleError, budget_seconds, convert_offset, lr_factor, plan_schedule, projection,
                       resume_batch_plan, saved_world_size, schedule_fingerprint, stream_epoch_size)

FULL_FORMAT = 'depthmax_v2_full'
INFER_FORMAT = 'depthmax_v2_infer'
# v2-query-2: rank-agreed schedule/decisions; checkpoints also record world, sampler_epoch_size, rng_ranks,
# optimizer_layout, train_items. Model and loss semantics are unchanged from v2-query-1.
CODE_VERSION = 'v2-query-2'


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
    p.add_argument('--canonical-focal', type=float, help='train on depth transformed to a canonical camera with this focal '
                   'length in px at the training scale (e.g. 443); inference then needs the image focal length. '
                   'New runs only (fixed for a run on resume); default off')
    p.add_argument('--backbone', choices=('small', 'base', 'large', 'giant'), default='large')
    p.add_argument('--bins', type=int, default=64)
    p.add_argument('--no-refiner', action='store_true')
    p.add_argument('--crop', default='336x448', help='training crop HxW (multiples of 14)')
    p.add_argument('--batch', type=int, default=4, help='images per GPU per micro-step')
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--global-batch', type=int, help='images per optimizer step; sets --accum = N / (batch x GPUs)')
    p.add_argument('--allow-batch-change', action='store_true',
                   help='on resume, accept a global batch different from the checkpoint\'s')
    p.add_argument('--hours', type=float, default=40.0, help='wall-clock training budget for stages 1-3 (new runs)')
    p.add_argument('--budget-hours', type=float, help='on resume: new TOTAL budget in hours (default: the saved budget)')
    p.add_argument('--stage2-frac', type=float, default=0.12, help='fraction of the budget with the backbone frozen')
    p.add_argument('--stage2-steps', type=int, help='override measured schedule')
    p.add_argument('--stage3-steps', type=int, help='override measured schedule (0 skips fine-tuning)')
    p.add_argument('--unfreeze-blocks', type=int, default=-1, help='backbone blocks trained in stage 3 (-1 = all)')
    p.add_argument('--lr', type=float, default=2e-4, help='new layers')
    p.add_argument('--lr-backbone', type=float, default=1e-5)
    p.add_argument('--llrd', type=float, default=1.0, help='layer-wise backbone lr decay in stage 3 (block i of N gets '
                   'lr_backbone * llrd^(N-i); embeddings llrd^(N+1)); 1.0 = off (default, as before)')
    p.add_argument('--stage3-lr-scale', type=float, default=1.0,
                   help='peak lr of the new layers in stage 3 relative to --lr (1.0 = as before)')
    p.add_argument('--stage3-warmup', type=int, help='warmup steps at the start of stage 3 (default --warmup)')
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--scale-aug', type=float, default=0.0, help='metric-consistent random zoom amplitude (0 = off; '
                   'e.g. 0.15: zoom in up to 1.15x with depth / zoom)')
    p.add_argument('--scale-aug-prob', type=float, default=0.5)
    p.add_argument('--zoom-mode', choices=('canonical', 'camera'), default='canonical',
                   help="random zoom: 'camera' = real zoom (intrinsics scale, depth unchanged; for camera-ray models), "
                        "'canonical' = scene-scale relabel (depth / zoom, focal kept; the earlier behaviour)")
    p.add_argument('--backbone-weight-decay', type=float,
                   help='AdamW weight decay of backbone weights (default: --weight-decay). 0 avoids shrinking the '
                        'pretrained DINOv2 weights toward zero during fine-tuning')
    p.add_argument('--unfreeze-warmup-frac', type=float, default=0.0,
                   help='gradual unfreezing: for this fraction of stage 3 only the last --unfreeze-warmup-blocks blocks '
                        'train, then --unfreeze-blocks (single GPU only; 0 = off)')
    p.add_argument('--unfreeze-warmup-blocks', type=int, default=8)
    p.add_argument('--early-stop-patience', type=int, default=0,
                   help='stage 3 only: finish when the selection score has not improved for this many validations '
                        '(0 = off). Never before --early-stop-min-frac of stage 3')
    p.add_argument('--early-stop-min-frac', type=float, default=0.4)
    p.add_argument('--select-metric', choices=('mean', 'geomean'), default='mean',
                   help='checkpoint selection over validation sets: arithmetic mean AbsRel (earlier runs) or geometric '
                        'mean (equal weight to RELATIVE changes on every set, so DIODE outdoor cannot dominate)')
    p.add_argument('--grad-ckpt', action='store_true', help='activation checkpointing in the backbone')
    p.add_argument('--fsdp', action='store_true', help='FSDP2 sharding instead of DDP (for models whose full training state does not fit one GPU)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--val-every', type=int, help='steps between validations (default: about every 30 min)')
    p.add_argument('--max-val', type=int, default=300, help='validation images per dataset')
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--ckpt-every-min', type=float, default=30.0)
    p.add_argument('--nccl-timeout-min', type=float, default=30.0, help='collective timeout (a safety net only; '
                   'ranks agree on every decision, see the module docstring)')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke-steps', type=int, default=6)
    p.add_argument('--bench', action='store_true', help='measure real-data training throughput in both stage modes '
                   '(lr = 0), write RUN/bench.json, write no checkpoint, and exit')
    p.add_argument('--final-eval', action='store_true', help='stage 4: evaluate best weights on official held-out splits')
    p.add_argument('--no-pretrained', action='store_true', help='random backbone (tests only)')
    p.add_argument('--backbone-depth', type=int, help='truncate backbone blocks (tests only)')
    p.add_argument('--profile-one', action='store_true', help='synthetic-data memory/speed probe, prints JSON')
    p.add_argument('--profile-steps', type=int, default=8)
    raw = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(raw)
    explicit = {a.dest for a in p._actions
                if any(x == s or x.startswith(s + '=') for s in a.option_strings for x in raw)}
    if args.config:
        defaults = json.loads(args.config.read_text())
        for k, v in defaults.items():
            k = k.replace('-', '_')
            if hasattr(args, k) and k not in explicit:
                setattr(args, k, v)
    args.crop = tuple(int(v) for v in str(args.crop).lower().split('x'))
    if any(v % 14 for v in args.crop):
        p.error('--crop sides must be multiples of 14')
    args._explicit = sorted(explicit)
    return args


def saved_args(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if not k.startswith('_')}


# ----------------------------------------------------------------------------
# Distributed helpers
# ----------------------------------------------------------------------------

def setup_dist(allow_cpu: bool = False, timeout_min: float = 30.0):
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
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=timeout_min),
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


def gpu_identity(device) -> dict:
    """Which physical GPU this process really uses, verified against the launcher's expectation.

    ``scripts/max`` sets CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<physical ids> (so physical GPU 1 is
    cuda:0 here), MAX_GPU_IDS and MAX_GPU_UUIDS. A UUID mismatch stops the run before any work.
    """
    if device.type != 'cuda':
        return {'device': str(device)}
    idx = device.index or 0
    prop = torch.cuda.get_device_properties(idx)
    norm = lambda u: (lambda t: t[4:] if t.startswith('gpu-') else t)(str(u or '').strip().lower())
    uuid = norm(getattr(prop, 'uuid', ''))
    phys = [x.strip() for x in os.environ.get('MAX_GPU_IDS', '').split(',')]
    want = [norm(x) for x in os.environ.get('MAX_GPU_UUIDS', '').split(',')]
    expected = want[idx] if idx < len(want) else ''
    info = {'logical': f'cuda:{idx}', 'physical_id': int(phys[idx]) if idx < len(phys) and phys[idx].isdigit() else None,
            'uuid': uuid, 'name': prop.name, 'total_gib': round(prop.total_memory / 2**30, 1),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'cuda_device_order': os.environ.get('CUDA_DEVICE_ORDER'), 'verified': bool(expected and uuid == expected)}
    if expected and uuid and uuid != expected:
        raise SystemExit(f'GPU isolation check failed: {info["logical"]} is GPU {uuid}, but physical GPU '
                         f'{info["physical_id"]} ({expected}) was requested (CUDA_VISIBLE_DEVICES='
                         f'{info["cuda_visible_devices"]}, CUDA_DEVICE_ORDER={info["cuda_device_order"]})')
    return info


def _loader_worker_init(_worker_id: int) -> None:
    """DataLoader workers: one OpenCV thread each (two runs share the CPUs; torch already uses one per worker)."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def all_reduce(t: torch.Tensor, op=None) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


def all_max(value: float, device) -> float:
    """Largest value over ranks (e.g. the slowest rank's step time)."""
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    return all_reduce(t, dist.ReduceOp.MAX if dist.is_initialized() else None).item()


def broadcast_object(obj, src: int = 0):
    """Rank ``src``'s Python object on every rank."""
    if not dist.is_initialized():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def gather_objects(obj) -> list:
    if not dist.is_initialized():
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


class RankDesync(RuntimeError):
    """Ranks disagree on a counter that must be identical; raised on every rank, so nothing hangs."""


def agree(device, match: tuple = (), any_rank: tuple = (), rank0: tuple = (),
          where: str = '') -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """One collective: OR of ``any_rank`` flags, rank 0's ``rank0`` flags, and an equality check of ``match``.

    ``match`` holds integers every rank must agree on (step, stage, stage length, whether this step validates
    or ends the stage). MAX of (x, -x) gives (max, -min), so equality is verified in the same all-reduce and
    every rank detects a mismatch and raises together, instead of one rank entering a collective the other
    never reaches. Every rank must call this at the same point with the same number of values.
    """
    if not dist.is_initialized():
        return tuple(bool(f) for f in any_rank), tuple(bool(f) for f in rank0)
    r0 = dist.get_rank() == 0
    vals = [float(bool(f)) for f in any_rank] + [float(bool(f) and r0) for f in rank0]
    for x in match:
        vals += [float(x), -float(x)]
    t = torch.tensor(vals, device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    v = t.tolist()
    n, m = len(any_rank), len(rank0)
    bad = [(j, -v[n + m + 2 * j + 1], v[n + m + 2 * j]) for j in range(len(match))
           if v[n + m + 2 * j] != -v[n + m + 2 * j + 1]]
    if bad:
        detail = ', '.join(f'value {j}: {lo:g}..{hi:g}' for j, lo, hi in bad)
        raise RankDesync(f'ranks disagree at {where or "a decision point"} ({detail}; this rank: {tuple(match)}). '
                         'Aborting instead of waiting for an NCCL timeout; resume from the latest checkpoint.')
    return tuple(x > 0 for x in v[:n]), tuple(x > 0 for x in v[n:n + m])


def rank0_decides(flag: bool, device) -> bool:
    """Rank 0's boolean on every rank."""
    return agree(device, rank0=(flag,))[1][0]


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
                  'infer_queries', 'recovery_queries', 'ratio_weight', 'short_side', 'no_domain_balance',
                  'canonical_focal')
# Model keys added after the first V2 checkpoints: an older checkpoint was trained with these values.
LEGACY_MODEL_DEFAULTS = {'canonical_focal': None}
# Training hyperparameters that are kept from the checkpoint on resume unless given explicitly on the command line
# (so a setting passed once with "resume -- --llrd 0.9" survives later resumes).
STICKY_TRAIN_KEYS = ('zoom_mode', 'backbone_weight_decay', 'unfreeze_warmup_frac', 'unfreeze_warmup_blocks',
                     'early_stop_patience', 'early_stop_min_frac', 'select_metric',
                     'datasets', 'seed', 'lr', 'lr_backbone', 'llrd', 'stage3_lr_scale', 'stage3_warmup', 'weight_decay',
                     'warmup', 'clip', 'scale_aug', 'scale_aug_prob', 'max_val', 'ckpt_every_min', 'log_every')


def apply_saved_args(args, saved: dict) -> list[str]:
    """Resume: model/loss settings from the checkpoint; sticky training settings unless explicit. Returns notes."""
    notes = []
    for key in MODEL_ARG_KEYS:
        if key in saved:
            value = saved[key]
        elif key in LEGACY_MODEL_DEFAULTS:
            value = LEGACY_MODEL_DEFAULTS[key]
        else:
            continue
        if key == 'crop' and value is not None:
            value = tuple(value)
        if value != getattr(args, key):
            notes.append(f'using saved {key}={value} (command line had {getattr(args, key)})')
            setattr(args, key, value)
    explicit = set(getattr(args, '_explicit', ()))
    for key in STICKY_TRAIN_KEYS:
        if key not in saved or saved[key] == getattr(args, key):
            continue
        if key in explicit:
            notes.append(f'CHANGED {key}: {saved[key]} -> {getattr(args, key)} (explicit on the command line)')
        else:
            notes.append(f'keeping saved {key}={saved[key]}')
            setattr(args, key, saved[key])
    return notes


def model_config(args) -> ModelConfig:
    ab = ABLATIONS[args.ablation]
    overrides = {'depth': args.backbone_depth} if args.backbone_depth else {}
    kw = dict(backbone=args.backbone, head=ab['head'], bins=args.bins, refiner=not args.no_refiner,
              grad_checkpointing=args.grad_ckpt, pretrained=not args.no_pretrained, backbone_overrides=overrides,
              query_channels=args.query_channels, query_stride=args.query_stride, query_blocks=args.query_blocks,
              query_chunk=args.query_chunk, query_checkpoint=not args.no_query_checkpoint,
              mixture_components=args.mixture_components, fit_candidates=args.fit_candidates,
              fit_sigma=args.fit_sigma, infer_queries=args.infer_queries, input_short_side=args.short_side,
              canonical_focal=getattr(args, 'canonical_focal', None))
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


_BLOCK = re.compile(r'^backbone\.blocks\.(\d+)\.')
_EMBED = ('backbone.cls_token', 'backbone.reg_token', 'backbone.pos_embed', 'backbone.mask_token', 'backbone.patch_embed.')


def backbone_layer_id(name: str, num_blocks: int) -> int:
    """0 = embeddings, i + 1 = block i, num_blocks + 1 = everything after the blocks (final norm)."""
    m = _BLOCK.match(name)
    if m:
        return int(m.group(1)) + 1
    if name.startswith(_EMBED):
        return 0
    return num_blocks + 1


def param_groups(model: DepthModelV2, args) -> tuple[list[dict], list[list[str]]]:
    """AdamW groups and their parameter names (the layout saved with the optimizer state).

    With ``--llrd 1`` (default) the groups are exactly the original four, in
    the original order: backbone/decay, backbone/no-decay, new/decay,
    new/no-decay. With ``--llrd < 1`` backbone groups are split per layer.
    """
    llrd = float(getattr(args, 'llrd', 1.0) or 1.0)
    nblocks = len(model.backbone.blocks)
    groups: dict[tuple, list] = {key: [] for key in (('backbone', True), ('backbone', False), ('new', True), ('new', False))}
    for name, p in model.named_parameters():
        part = 'backbone' if name.startswith('backbone.') else 'new'
        decay = p.ndim > 1 and 'pos_embed' not in name and 'cls_token' not in name and 'reg_token' not in name
        key = (part, decay)
        if part == 'backbone' and llrd != 1.0:
            key = (part, decay, backbone_layer_id(name, nblocks))
            groups.setdefault(key, [])
        groups[key].append((name, p))
    out, layout = [], []
    for key, items in groups.items():
        if not items:
            continue
        part, decay = key[0], key[1]
        base = args.lr_backbone if part == 'backbone' else args.lr
        if len(key) == 3:
            base = base * llrd ** (nblocks + 1 - key[2])
        out.append({'params': [p for _, p in items], 'part': part, 'base_lr': base,
                    'weight_decay': (_backbone_wd(args) if part == 'backbone' else args.weight_decay) if decay else 0.0,
                    'lr': 0.0})
        layout.append([n for n, _ in items])
    return out, layout


def _backbone_wd(args) -> float:
    v = getattr(args, 'backbone_weight_decay', None)
    return args.weight_decay if v is None else v


def backbone_blocks_for(args, stage: int, step_in_stage: int, stage_steps: int) -> int:
    """Trainable backbone blocks: 0 in stage 2; in stage 3 the last few first (gradual unfreezing), then all."""
    if stage < 3:
        return 0
    frac = getattr(args, 'unfreeze_warmup_frac', 0.0) or 0.0
    if frac > 0 and step_in_stage < int(frac * stage_steps):
        n = args.unfreeze_warmup_blocks
        return n if args.unfreeze_blocks < 0 else min(n, args.unfreeze_blocks)
    return args.unfreeze_blocks


def legacy_layout(model: DepthModelV2) -> list[list[str]]:
    """Optimizer layout of checkpoints that predate ``optimizer_layout`` (always the four llrd-free groups)."""
    return param_groups(model, argparse.Namespace(llrd=1.0, lr=1.0, lr_backbone=1.0, weight_decay=0.0))[1]


def build(args, device, stage: int, state: dict | None, blocks: int | None = None):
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
    trainable_backbone = model.set_backbone_trainable(blocks if blocks is not None else (args.unfreeze_blocks if stage >= 3 else 0))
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
        # broadcast_buffers=False: the only buffers are constants (Fourier frequencies, fit grid, bin centres),
        # so per-forward buffer broadcasts were extra collectives with nothing to synchronize.
        wrapped = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == 'cuda' else None,
            gradient_as_bucket_view=True, find_unused_parameters=False, broadcast_buffers=False)
    else:
        wrapped = model
    fused = device.type == 'cuda' and not args.fsdp
    groups, layout = param_groups(model, args)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=fused)
    optimizer.layout = layout
    if state is not None and state.get('optimizer') is not None:
        load_optimizer(model, optimizer, state['optimizer'], args, state.get('optimizer_layout') or legacy_layout(model))
    return model, wrapped, optimizer, trainable_backbone


def load_optimizer(model, optimizer, osd, args, saved_layout: list[list[str]]) -> None:
    """Load AdamW state; by parameter name when the group layout changed (e.g. --llrd) or keys are FQNs (FSDP).

    The group hyperparameters (base lr, weight decay) always come from the
    current arguments (which on resume default to the checkpoint's), so an
    explicit --lr on resume takes effect.
    """
    keys = list(osd.get('state', {}).keys())
    fqn_keyed = bool(keys) and isinstance(keys[0], str)
    if args.fsdp and dist.is_initialized():
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict
        if not fqn_keyed:
            flat = [n for g in saved_layout for n in g]
            osd = {'state': {flat[i]: v for i, v in osd['state'].items()},
                   'param_groups': [{**{k: v for k, v in g.items() if k != 'params'}, 'params': names}
                                    for g, names in zip(osd['param_groups'], saved_layout)]}
        set_optimizer_state_dict(model, optimizer, osd, options=StateDictOptions(full_state_dict=True))
        return
    current = [{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups]
    if not fqn_keyed and saved_layout == optimizer.layout:
        optimizer.load_state_dict(osd)
    else:
        if fqn_keyed:
            by_name = dict(osd['state'])
        else:
            flat = [n for g in saved_layout for n in g]
            if keys and len(flat) <= max(keys):
                raise RuntimeError('optimizer state does not match the saved parameter layout')
            by_name = {flat[i]: v for i, v in osd['state'].items()}
        now = [n for g in optimizer.layout for n in g]
        sd = optimizer.state_dict()
        sd['state'] = {i: by_name[n] for i, n in enumerate(now) if n in by_name}
        optimizer.load_state_dict(sd)
        log(f'optimizer state mapped by parameter name: {len(sd["state"])} of {len(by_name)} parameters with state '
            f'(groups {len(saved_layout)} -> {len(optimizer.layout)})')
    for g, hp in zip(optimizer.param_groups, current):
        g.update(hp)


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


def set_lr(optimizer, stage: int, step_in_stage: int, stage_steps: int, warmup: int, new_scale: float = 1.0) -> float:
    factor = lr_factor(step_in_stage, stage_steps, warmup)
    for g in optimizer.param_groups:
        if g['part'] == 'backbone':
            g['lr'] = 0.0 if stage < 3 else g['base_lr'] * factor
        else:
            g['lr'] = g['base_lr'] * factor * (new_scale if stage >= 3 else 1.0)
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


def rng_state(device=None) -> dict:
    cuda = None
    if torch.cuda.is_available():
        cuda = torch.cuda.get_rng_state(device if device is not None and device.type == 'cuda' else 'cuda')
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': cuda}


def set_rng_state(s: dict, device=None) -> None:
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    cuda = s.get('cuda')
    if cuda is not None and torch.cuda.is_available():
        with contextlib.suppress(Exception):
            if isinstance(cuda, (list, tuple)):   # checkpoints before v2-query-2: all devices of rank 0
                torch.cuda.set_rng_state_all(cuda)
            else:
                torch.cuda.set_rng_state(cuda, device if device is not None and device.type == 'cuda' else 'cuda')


def reseed(seed: int, rank: int, step: int) -> None:
    s = (seed * 1_000_003 + rank * 7_919 + step) % 2**31
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)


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


def snapshot_resume_point(ckpt_dir: Path, source: Path, step: int) -> Path | None:
    """Hard-link the checkpoint a resume starts from (plus best_infer) into resume_points/stepNNNNNNN/.

    Checkpoints are only ever replaced by rename, never rewritten in place, so
    a hard link keeps this exact file even after later saves rotate
    latest.pt -> latest.prev.pt -> gone. Costs no disk space. If the
    filesystem cannot hard-link, nothing is copied (a full copy can be tens of
    GB) and a warning is logged.
    """
    dest = ckpt_dir / 'resume_points' / f'step{int(step):07d}'
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.name + f'.tmp-{os.getpid()}')
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        for src in (source, source.with_suffix('.json'), ckpt_dir / 'best_infer.pt', ckpt_dir / 'best_infer.json'):
            if src.is_file():
                os.link(src, tmp / src.name)
        os.replace(tmp, dest)
        return dest
    except OSError as error:
        log(f'warning: could not hard-link the resume checkpoint into {dest} ({error}); it is not snapshotted')
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
        return None


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

DIST_BINS = (0.0, 2.0, 5.0, 10.0, 30.0, float('inf'))   # meters: AbsRel by ground-truth distance
FOCAL_PROBE = 1.15      # camera models: focal length x this on a few images per split
FOCAL_PROBE_IMAGES = 16
VAL_SUMS = ('abs_rel', 'rmse', 'd1', 'images', 'fit_abs_rel', 'ratio_sq', 'ratio_count', 'fit_d1',
            'log_scale', 'log_scale_sq', 'aligned_abs_rel', 'fit_log_scale', 'edge_err', 'edge_n',
            'cal_near', 'cal_near_n', 'cal_far', 'cal_far_n', 'fsens', 'fsens_n') + tuple(
    f'bin{k}_{x}' for k in range(len(DIST_BINS) - 1) for x in ('err', 'n'))


def selection_score(results: dict, metric: str) -> float:
    vals = [r['abs_rel'] for r in results.values() if isinstance(r, dict) and r.get('images')]
    if not vals:
        return float('inf')
    if metric == 'geomean':
        return math.exp(sum(math.log(max(v, 1e-6)) for v in vals) / len(vals))
    return sum(vals) / len(vals)


def _median_log_ratio(pred: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> float:
    return float(pred[m].clamp_min(1e-6).median().log() - gt[m].median().log())


@torch.no_grad()
def validate(model, runner, val_splits, device, amp: bool, rank: int, world: int, stopper=None,
             select_metric: str = 'mean') -> dict:
    """Held-out training-side scenes at the training pixel scale. Selection uses the refined depth only.

    ``runner`` is the module to call: the bare model under DDP (evaluation
    needs no DDP hooks or collectives), the sharded model under FSDP.
    Per split (all metric, no rescaling, unless named otherwise):
      abs_rel/rmse/d1   refined depth (the model output; ``score`` is their mean AbsRel)
      fit_abs_rel/fit_d1  curve-fit depth before the RGB refiner (query heads); refiner_gain = fit - refined
      ratio_mse         similarity-map error against min(q/z, z/q) at the inference queries
      scale_bias        exp(mean per-image log(median pred / median gt)) - 1: global over/under-estimation
      scale_spread      std of that per-image log ratio (scale that varies image to image)
      aligned_abs_rel   AbsRel after per-image median scaling: a DIAGNOSTIC of shape error, not metric depth
      edge_abs_rel      AbsRel within 2 px of ground-truth depth edges (>10% neighbour jump): boundary accuracy
      abs_rel_by_m      AbsRel per ground-truth distance band (pixel-weighted): {'0-2': .., '2-5': .., ...}
      ratio_bias_near / ratio_bias_far  mean S - min(q/z, z/q) for queries within 15% of / beyond e x the true
                        depth: calibration of the learned responses (the fit assumes the ideal curve shape)
      focal_sensitivity (camera models) d log(median depth) / d log f with the image fixed, from a second pass
                        with f x 1.15 on the first images; geometry says 1 (same pixels at a longer focal length
                        mean a farther surface); 0 means the camera input is ignored
    ``score`` is the selection metric (``select_metric``: mean or geometric mean of AbsRel over the sets);
    ``score_mean`` and ``score_geomean`` are both reported.
    """
    model.eval()
    short = model.config.input_short_side
    results = {}
    for split in val_splits:
        ds = ValDataset(split, short)
        n = len(ds)
        steps = math.ceil(n / world)  # every rank runs the same number of forwards (required by FSDP)
        sums = torch.zeros(len(VAL_SUMS), device=device, dtype=torch.float64)
        for k in range(steps):
            # Every rank reaches the same k, so this collective is safe; a stop request aborts validation.
            if stopper is not None and k % 8 == 0 and stopper.check(device):
                model.train()
                return {'aborted': True}
            i = k * world + rank
            item = ds[min(i, n - 1)]
            rgb = item['rgb'][None].to(device).float() / 255
            x, valid = prepare_input(rgb, short, model.patch)
            gt = item['depth'].to(device)
            size = tuple(gt.shape[-2:])
            K = model.input_camera(item.get('camera'), 1, size, valid, device) if model.config.camera_rays else None
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                out = runner(x, camera=K) if K is not None else runner(x)
                if K is not None and k < FOCAL_PROBE_IMAGES:    # every rank runs the same number of forwards
                    K2 = K.clone()
                    K2[:, :2] *= FOCAL_PROBE
                    out2 = runner(x, camera=K2)
            cam = model.camera_scale(item.get('focal') or None, size, valid) if model.config.canonical_focal else 1.0
            pred = restore_map(out['log_depth'], x.shape[-2:], valid, size).exp()[:, 0] * cam
            if i >= n:
                continue
            mask = item['mask'].to(device)
            rows = depth_metrics(pred, gt, mask)
            if not rows:
                continue
            r = rows[0]
            m = mask[0] & (gt[0] > 0)
            ls = _median_log_ratio(pred[0], gt[0], m)
            aligned = pred[0][m] * math.exp(-ls)
            add = {'abs_rel': r['abs_rel'], 'rmse': r['rmse'], 'd1': r['d1'], 'images': 1.0, 'log_scale': ls,
                   'log_scale_sq': ls * ls, 'aligned_abs_rel': float(((aligned - gt[0][m]).abs() / gt[0][m]).mean())}
            rel = (pred[0] - gt[0]).abs() / gt[0].clamp_min(1e-6)
            for b in range(len(DIST_BINS) - 1):
                mb = m & (gt[0] >= DIST_BINS[b]) & (gt[0] < DIST_BINS[b + 1])
                add[f'bin{b}_err'], add[f'bin{b}_n'] = float(rel[mb].sum()), float(mb.sum())
            lg = torch.where(m, gt[0].clamp_min(1e-6).log(), torch.zeros_like(gt[0]))
            jump = torch.zeros_like(lg, dtype=torch.bool)
            both_x, both_y = m[:, 1:] & m[:, :-1], m[1:, :] & m[:-1, :]
            jump[:, 1:] |= both_x & ((lg[:, 1:] - lg[:, :-1]).abs() > 0.1)
            jump[1:, :] |= both_y & ((lg[1:, :] - lg[:-1, :]).abs() > 0.1)
            band = F.max_pool2d(jump[None, None].float(), 5, 1, 2)[0, 0].bool() & m
            add['edge_err'], add['edge_n'] = float(rel[band].sum()), float(band.sum())
            if K is not None and k < FOCAL_PROBE_IMAGES:
                p2 = restore_map(out2['log_depth'], x.shape[-2:], valid, size)[0, 0]
                p1 = restore_map(out['log_depth'], x.shape[-2:], valid, size)[0, 0]
                add['fsens'] = float((p2[m] - p1[m]).median()) / math.log(FOCAL_PROBE)
                add['fsens_n'] = 1.0
            if 'S' in out:
                fit = restore_map(out['coarse_log_depth'], x.shape[-2:], valid, size).exp()[:, 0] * cam
                fr = depth_metrics(fit, gt, mask)
                if fr:
                    add.update(fit_abs_rel=fr[0]['abs_rel'], fit_d1=fr[0]['d1'],
                               fit_log_scale=_median_log_ratio(fit[0], gt[0], m))
                S = restore_map(out['S'], x.shape[-2:], valid, size)                     # (1,Q,H,W)
                lq = out['queries'].float().log()[:, :, None, None]
                mm = (mask & (gt > 0))[:, None]
                gt_c = (gt / cam).clamp_min(1e-6)   # responses live in the model's (canonical) depth units
                target = torch.exp(-(lq - gt_c.log()[:, None]).abs())
                add['ratio_sq'] = float(((S - target).square() * mm).sum())
                add['ratio_count'] = float(mm.sum() * S.shape[1])
                dist_q = (lq - gt_c.log()[:, None]).abs()
                near, far = mm & (dist_q < 0.15), mm & (dist_q > 1.0)
                add['cal_near'], add['cal_near_n'] = float(((S - target) * near).sum()), float(near.sum())
                add['cal_far'], add['cal_far_n'] = float(((S - target) * far).sum()), float(far.sum())
            sums += torch.tensor([add.get(key, 0.0) for key in VAL_SUMS], device=device, dtype=torch.float64)
        all_reduce(sums)
        v = dict(zip(VAL_SUMS, sums.tolist()))
        c = max(1.0, v['images'])
        mean_ls = v['log_scale'] / c
        res = {'abs_rel': v['abs_rel'] / c, 'rmse': v['rmse'] / c, 'd1': v['d1'] / c, 'images': int(v['images']),
               'scale_bias': math.exp(mean_ls) - 1, 'scale_spread': math.sqrt(max(0.0, v['log_scale_sq'] / c - mean_ls ** 2)),
               'aligned_abs_rel': v['aligned_abs_rel'] / c,
               'edge_abs_rel': v['edge_err'] / v['edge_n'] if v['edge_n'] else None,
               'abs_rel_by_m': {f'{DIST_BINS[b]:g}-{DIST_BINS[b + 1]:g}': v[f'bin{b}_err'] / v[f'bin{b}_n']
                                for b in range(len(DIST_BINS) - 1) if v[f'bin{b}_n'] > 0}}
        if v['fsens_n']:
            res['focal_sensitivity'] = v['fsens'] / v['fsens_n']
        if model.is_query_head:
            res.update(fit_abs_rel=v['fit_abs_rel'] / c, fit_d1=v['fit_d1'] / c,
                       fit_scale_bias=math.exp(v['fit_log_scale'] / c) - 1,
                       refiner_gain=v['fit_abs_rel'] / c - v['abs_rel'] / c,
                       ratio_mse=v['ratio_sq'] / max(1.0, v['ratio_count']),
                       ratio_bias_near=v['cal_near'] / v['cal_near_n'] if v['cal_near_n'] else None,
                       ratio_bias_far=v['cal_far'] / v['cal_far_n'] if v['cal_far_n'] else None)
        results[split.name] = res
    model.train()
    if results:
        # Equal weight per dataset/domain so large datasets do not hide regressions on small ones.
        mean, geo = selection_score(results, 'mean'), selection_score(results, 'geomean')
        results['score_mean'], results['score_geomean'] = mean, geo
        results['score'] = geo if select_metric == 'geomean' else mean
        results['score_metric'] = select_metric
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

    def local(self) -> bool:
        return self.flag or self.stop_file.exists()

    def check(self, device) -> bool:
        t = torch.tensor([1.0 if self.local() else 0.0], device=device)
        return all_reduce(t, dist.ReduceOp.MAX if dist.is_initialized() else None).item() > 0


def to_device(batch: dict, device, train: bool) -> tuple[torch.Tensor, ...]:
    rgb = batch['rgb'].to(device, non_blocking=True).float() / 255
    if train:
        rgb = gpu_color_augment(rgb)
    return (normalize(rgb), batch['depth'].to(device, non_blocking=True), batch['mask'].to(device, non_blocking=True),
            batch['dmin'].to(device), batch['dmax'].to(device))


def micro_step(model, wrapped, batch, device, amp, lcfg, scale: float, sync: bool,
               canonical_focal: float | None = None) -> dict[str, torch.Tensor]:
    x, depth, mask, dmin, dmax = to_device(batch, device, True)
    if canonical_focal:
        # Canonical camera: z_c = z * F / f (f = focal at the cached training scale; zoom augmentation already
        # rescaled depth for its magnification). Invalid pixels stay 0.
        k = canonical_focal / batch['focal'].to(device).float().clamp_min(1.0)
        depth, dmin, dmax = depth * k.view(-1, 1, 1, 1), dmin * k, dmax * k
    targets = make_targets(depth, mask, dmin, dmax, lcfg, model.log_min, model.log_max,
                           queries=model.is_query_head or lcfg.ratio > 0)
    kw = {'camera': batch['camera'].to(device).float()} if model.config.camera_rays else {}
    ctx = contextlib.nullcontext() if sync or not hasattr(wrapped, 'no_sync') else wrapped.no_sync()
    with ctx:
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            if model.is_query_head:
                # One backbone pass; all queries decoded from shared features. Recovery queries drive the
                # differentiable depth fit, supervision queries only add similarity maps.
                out = wrapped(x, queries=targets['recovery_queries'], extra_queries=targets['supervision_queries'], **kw)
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


def append_jsonl(path: Path, obj) -> None:
    with path.open('a') as f:
        f.write(json.dumps(obj, default=str) + '\n')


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
             'dmin': torch.full((B,), 0.1), 'dmax': torch.full((B,), 10.0),
             'camera': torch.tensor([[0.9 * W, 0.9 * W, (W - 1) / 2, (H - 1) / 2]] * B)}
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


def smoke_test(args, device, loader, lcfg, amp, stopper, step_images) -> tuple[dict | None, dict | None]:
    """Stage 1: lr = 0 steps in both training modes on real data. Returns (timings, initial model state).

    Step times are the SLOWEST rank's (all-reduce MAX), and a non-finite value
    on any rank stops every rank, so no rank continues alone. Returns
    (None, None) if a stop was requested.
    """
    timings, init_state = {}, None
    for stage in (2, 3):
        if stage == 3 and args.stage3_steps == 0:
            continue
        if stopper.check(device):
            return None, None
        model, wrapped, optimizer, trainable_bb = build(args, device, stage, init_state)
        if init_state is None and not args.bench:
            init_state = {'model': {k: v.clone() for k, v in gather_state(model, None, args)[0].items()}}
        for g in optimizer.param_groups:
            g['lr'] = 0.0
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        it = iter(loader())
        times, bad, terms = [], [], {}
        for _ in range(args.smoke_steps):
            t0 = time.perf_counter()
            for a in range(args.accum):
                terms = micro_step(model, wrapped, next(it), device, amp, lcfg, 1 / args.accum, a == args.accum - 1,
                                   args.canonical_focal)
            gnorm = optimizer_step(model, optimizer, args.clip)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
            bad = [k for k, v in terms.items() if not torch.isfinite(v)] + ([] if math.isfinite(gnorm) else ['gradient norm'])
            # every rank runs every smoke step (DDP collectives); the decision is made after the loop
        if all_max(1.0 if bad else 0.0, device) > 0:
            raise SystemExit(f'smoke test: non-finite {bad or "values on another rank"} in stage {stage}')
        local_t = float(np.median(times[1:] if len(times) > 2 else times))
        t = all_max(local_t, device)
        counts = count_parameters(model)
        peak = all_max(torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.0, device)
        timings[stage] = {'step_s': t, 'local_step_s': local_t, 'trainable': counts['trainable'],
                          'trainable_backbone': trainable_bb, 'peak_gib': round(peak, 2),
                          'img_s': step_images / t, 'losses': {k: float(v) for k, v in terms.items()}}
        log(f'  stage {stage} mode: {t:.3f} s/step (slowest rank), {step_images / t:.1f} img/s, trainable '
            f'{counts["trainable"]:,}, peak {peak:.1f} GiB, losses {timings[stage]["losses"]}')
        del model, wrapped, optimizer, it
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return timings, init_state


def main(argv=None) -> int:
    args = parse_args(argv)
    rank, local, world, device = setup_dist(args.allow_cpu, args.nccl_timeout_min)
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

    gpus_used = gather_objects(gpu_identity(device))   # every rank's physical GPU (collective; all ranks call it)

    def set_status(state: str, **extra) -> None:
        """RUN/status.json: what the trainer is doing now (read by scripts/max status and watch)."""
        status_extra.update(extra)
        if is_main():
            write_json(run / 'status.json', {**status_extra, 'state': state, 'pid': os.getpid(), 'world': world, 'gpu': gpus_used,
                                             'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'code_version': CODE_VERSION})

    def heartbeat() -> None:
        if is_main():
            (run / 'heartbeat').touch()

    def finish() -> int:
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    set_status('starting')

    # ---------------- Stage 0: environment, data, weights ----------------
    log('stage 0: environment and data validation')
    env = environment_report(device, world)
    env['gpu_assignment'] = gpus_used
    log(json.dumps(env))
    for g in gpus_used:
        if 'uuid' in g:
            log(f'using physical GPU {g["physical_id"] if g["physical_id"] is not None else "?"} as {g["logical"]}: {g["name"]} '
                f'{g["total_gib"]} GiB, uuid {g["uuid"]} ({"verified" if g["verified"] else "not verified: started without scripts/max"}); '
                f'CUDA_VISIBLE_DEVICES={g["cuda_visible_devices"]}')
    state = None
    resume_path = None
    resume_notes: list[str] = []
    if args.resume:
        # Rank 0 chooses the file; every rank loads exactly that one.
        found = latest_valid_checkpoint(ckpt_dir) if is_main() else None
        chosen = broadcast_object(str(found) if found else None)
        if chosen is None:
            raise SystemExit(f'--resume given but no valid checkpoint in {ckpt_dir}')
        resume_path = Path(chosen)
    elif args.bench:
        if (ckpt_dir / 'latest.pt').exists():
            raise SystemExit(f'--bench writes no checkpoints and must use a fresh --run-dir ({ckpt_dir} has checkpoints)')
    elif (ckpt_dir / 'latest.pt').exists():
        raise SystemExit(f'{ckpt_dir / "latest.pt"} exists; use --resume or a new --run-dir (checkpoints are never overwritten)')
    if args.bench:
        args.no_pretrained, args.init_from = True, None   # throughput does not depend on the weights
    if args.init_from and not args.resume:
        src = args.init_from.expanduser().resolve()
        if not src.is_file():
            raise SystemExit(f'--init-from {src} does not exist')
        if src.is_relative_to(run.resolve()):
            raise SystemExit(f'--init-from {src} is inside the new run directory {run}; use a NEW --run-dir')
        args.init_from = src
        log(f'initializing a new run from {src} (read only; its run directory is never written)')
    saved_world = world
    if resume_path:
        state = load_full(resume_path)
        resume_notes += apply_saved_args(args, state['args'])
        saved_world = saved_world_size(state)
        target = state['schedule'].get('step_images')
        if args.allow_batch_change and args.global_batch:
            target = args.global_batch
        try:
            args.accum, note = resume_batch_plan(target, args.batch, args.accum, world, args.allow_batch_change)
        except ScheduleError as error:
            raise SystemExit(f'resume refused: {error}')
        if note:
            resume_notes.append(note)
        if saved_world != world:
            resume_notes.append(f'GPU count changed {saved_world} -> {world}: model and optimizer state load unchanged; '
                                'the data stream continues at the same global position, but the per-GPU '
                                'micro-batch composition and the random augmentation/query draws differ from an '
                                f'uninterrupted {saved_world}-GPU run')
        for n in resume_notes:
            log(f'resume: {n}')
        log(f'resuming from {resume_path} at stage {state["stage"]} step {state["step"]}')
        if is_main():
            snap = snapshot_resume_point(ckpt_dir, resume_path, state['step'])
            if snap:
                log(f'resume point kept at {snap} (hard links; later saves never remove it)')
    elif args.global_batch:
        try:
            args.accum, note = resume_batch_plan(args.global_batch, args.batch, args.accum, world, False)
        except ScheduleError as error:
            raise SystemExit(f'--global-batch: {error}')
        if note:
            log(note)
    weights = dict((kv.split(':')[0], float(kv.split(':')[1]) if ':' in kv else 1.0) for kv in args.datasets.split(','))
    train_splits, val_splits, data_info = build_splits(args.data_root, list(weights), seed=args.seed, max_val=args.max_val)
    log('datasets: ' + json.dumps(data_info))
    if not train_splits:
        raise SystemExit(f'no training data ready under {args.data_root}; run ./scripts/max data')
    # Download pretrained weights once (rank 0) before other ranks read the cache.
    if state is None and not args.no_pretrained:
        if is_main():
            DepthModelV2(dataclasses.replace(model_config(args), pretrained=True))
        barrier()

    train_ds = TrainDataset(train_splits, args.crop, scale_aug=args.scale_aug, scale_aug_prob=args.scale_aug_prob,
                            zoom_mode=args.zoom_mode)
    if model_config(args).camera_rays:
        # Missing-camera policy: camera-ray models train only on data with documented intrinsics (camera.py).
        missing = [s.name for s, K in zip(train_splits, train_ds.intrinsics) if K is None]
        missing += [s.name for s in val_splits if s.intrinsics() is None]
        if missing:
            raise SystemExit(f'camera-ray model, but no calibration for {sorted(set(missing))}; add it to camera.CALIBRATION '
                             'or remove the dataset (intrinsics are never guessed)')
        from .camera import quality_for
        log('intrinsics: ' + ', '.join(f'{s.name} {tuple(round(v, 1) for v in K)} ({quality_for(s.meta)})'
                                       for s, K in zip(train_splits, train_ds.intrinsics)))
    if args.unfreeze_warmup_frac > 0 and world > 1:
        raise SystemExit('--unfreeze-warmup-frac changes the trainable set mid-stage, which DDP/FSDP cannot follow; '
                         'use it with one GPU per run')
    if args.zoom_mode == 'camera' and args.scale_aug > 0 and not model_config(args).camera_rays:
        log('warning: camera zoom without camera input: the model sees the same scene at several focal lengths '
            'with unchanged depth and no way to know the focal length')
    ds_weights = [weights[s.name] for s in train_splits]
    if state is not None:
        stream = state.get('sampler_epoch_size') or stream_epoch_size(len(train_ds), saved_world)
        if state.get('train_items') not in (None, len(train_ds)):
            log(f'warning: training rows changed since the checkpoint ({state["train_items"]} -> {len(train_ds)}); '
                'the data stream cannot continue exactly')
    else:
        stream = stream_epoch_size(len(train_ds), world)
    sampler = WeightedDistributedSampler(train_ds, ds_weights, stream, rank, world, args.seed,
                                         domain_balance=not args.no_domain_balance, stream_size=stream)
    draws = sampler.draw_fractions()
    for s, frac, groups, focal in zip(train_splits, draws, train_ds.groups, train_ds.focals):
        doms = [s.domain_of(int(s.indices[g[0]])) for g in groups if len(g)]
        sizes = [len(g) for g in groups if len(g)]
        shares = list(frac.values())
        detail = ', '.join(f'{d}: {n} rows, {100 * p:.1f}% of draws' for d, n, p in
                           zip(doms, sizes, shares if len(shares) == len(doms) else [sum(shares) * n / max(1, sum(sizes)) for n in sizes]))
        log(f'train data {s.name}: {len(s.indices)} rows ({detail}); focal {focal:.0f} px at the training scale'
            + (f' -> depth x {args.canonical_focal / focal:.3f} (canonical {args.canonical_focal:g} px)'
               if args.canonical_focal and focal else ''))
    if args.canonical_focal and any(f <= 0 for f in train_ds.focals):
        raise SystemExit('--canonical-focal needs a known focal length for every training dataset (NATIVE_FOCAL)')

    def loader():
        return DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                          pin_memory=device.type == 'cuda', drop_last=True, persistent_workers=False,
                          prefetch_factor=4 if args.workers else None,
                          worker_init_fn=_loader_worker_init if args.workers else None)

    sched = state['schedule'] if state else None
    lcfg = loss_config(args)
    step_images = args.batch * args.accum * world
    if state is not None:
        try:
            budget_s, note = budget_seconds(sched, args.budget_hours, state.get('elapsed', 0.0))
        except ScheduleError as error:
            raise SystemExit(f'resume refused: {error}')
        if note:
            log(f'resume: {note}')
            resume_notes.append(note)
        sched = {**sched, 'budget_hours': budget_s / 3600}
    else:
        budget_s = (args.budget_hours or args.hours) * 3600

    # ---------------- Stage 1: smoke test and schedule ----------------
    if sched is None or args.bench:
        log('stage 1: smoke test (lr = 0, weights unchanged)' + (' [benchmark]' if args.bench else ''))
        set_status('smoke_test')
        timings, init_state = smoke_test(args, device, loader, lcfg, amp, stopper, step_images)
        if timings is None:
            log('stop requested during the smoke test; no checkpoint exists yet')
            set_status('stopped', reason='stop requested before the first checkpoint')
            return finish()
        if args.bench:
            result = {'world': world, 'batch': args.batch, 'accum': args.accum, 'step_images': step_images,
                      'workers': args.workers, 'grad_ckpt': args.grad_ckpt, 'crop': list(args.crop), 'ablation': args.ablation,
                      'backbone': args.backbone, 'steps_measured': args.smoke_steps,
                      'stages': {str(k): {kk: v[kk] for kk in ('step_s', 'img_s', 'peak_gib', 'local_step_s')}
                                 for k, v in timings.items()},
                      'environment': env, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
            if is_main():
                write_json(run / 'bench.json', result)
                print('BENCH_JSON ' + json.dumps(result), flush=True)
            set_status('finished', bench=True)
            return finish()
        # One authoritative schedule: computed on rank 0 from the slowest rank's times, broadcast, verified.
        planned = plan_schedule(timings, args.budget_hours or args.hours, args.stage2_frac, step_images,
                                args.stage2_steps, args.stage3_steps, args.val_every) if is_main() else None
        sched = broadcast_object(planned)
        fp = schedule_fingerprint(sched)
        agree(device, match=fp, where='schedule check (stage-2 steps, stage-3 steps, validation interval, images/step)')
        log(f'schedule: {json.dumps({k: v for k, v in sched.items() if k != "timings"})}')
        total_gib = min((g.get('total_gib') or 0.0) for g in gpus_used) if device.type == 'cuda' else 0.0
        for st, t in timings.items():
            if total_gib and t['peak_gib'] > 0.9 * total_gib:
                log(f'warning: stage {st} peak {t["peak_gib"]} GiB is within 10% of the {total_gib} GiB card; another '
                    'process on this GPU or fragmentation could cause an out-of-memory error later')
        state = {'model': init_state['model'], 'optimizer': None, 'stage': 2, 'step': 0, 'step_in_stage': 0,
                 'epoch': 0, 'offset': 0, 'elapsed': 0.0, 'best': None, 'history': []}
        if is_main():
            write_json(run / 'config.json', {'code_version': CODE_VERSION, 'args': saved_args(args), 'gpu': gpus_used,
                                             'model_config': model_config(args).to_dict(), 'loss_config': lcfg.to_dict(),
                                             'schedule': sched, 'environment': env})
            write_json(run / 'data_splits.json', {'weights': weights, 'info': data_info,
                                                  'train': {s.name: s.indices.tolist() for s in train_splits},
                                                  'val': {s.name: s.indices.tolist() for s in val_splits}})
        resumed = False
    else:
        resumed = True
        if is_main():
            append_jsonl(log_dir / 'resumes.jsonl', {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'from': str(resume_path),
                                                     'step': state['step'], 'stage': state['stage'], 'world': world,
                                                     'saved_world': saved_world, 'batch': args.batch, 'accum': args.accum,
                                                     'step_images': step_images, 'budget_hours': budget_s / 3600,
                                                     'elapsed_hours': state.get('elapsed', 0.0) / 3600,
                                                     'notes': resume_notes, 'gpu': gpus_used, 'code_version': CODE_VERSION})
    sched['step_images'] = step_images
    total_steps = sched['stage2_steps'] + sched['stage3_steps']

    # ---------------- Stages 2 and 3 ----------------
    stage = state['stage']
    best = state.get('best')
    history = state.get('history', [])
    elapsed0 = state.get('elapsed', 0.0)
    t_start = time.time()
    if not resumed:
        torch.manual_seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        random.seed(args.seed + rank)
    elif state.get('rng_ranks') and len(state['rng_ranks']) == world and saved_world == world:
        set_rng_state(state['rng_ranks'][rank], device)
    else:
        # Older checkpoints stored only rank 0's RNG (restoring it on every rank would give all ranks identical
        # augmentation and query draws), and a GPU-count change has no matching per-rank state.
        reseed(args.seed, rank, state['step'])
        log('resume: random state re-seeded per rank from (seed, rank, step); exact RNG continuation is not possible '
            'for this checkpoint / GPU count')

    def elapsed() -> float:
        return elapsed0 + time.time() - t_start

    def save(model, optimizer, stage, step, step_in_stage, tag='latest') -> None:
        msd, osd = gather_state(model, optimizer, args)
        rngs = gather_objects(rng_state(device))
        if is_main():
            blob = {'format': FULL_FORMAT, 'model': msd, 'optimizer': osd, 'stage': stage, 'step': step,
                    'step_in_stage': step_in_stage, 'epoch': sampler.epoch, 'offset': consumed[0],
                    'elapsed': elapsed(), 'best': best, 'history': history[-2000:], 'schedule': sched,
                    'args': saved_args(args), 'model_config': model_config(args).to_dict(), 'loss_config': lcfg.to_dict(),
                    'backbone_id': backbone_revision(model.backbone_id), 'rng': rngs[0], 'rng_ranks': rngs,
                    'world': world, 'sampler_epoch_size': sampler.epoch_size, 'train_items': len(train_ds),
                    'optimizer_layout': getattr(optimizer, 'layout', None), 'gpu': gpus_used,
                    'code_version': CODE_VERSION, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
            atomic_save(blob, ckpt_dir / f'{tag}.pt')
            write_json(ckpt_dir / f'{tag}.json', {'file': f'{tag}.pt', 'format': FULL_FORMAT, 'stage': stage, 'step': step,
                                                  'saved': blob['saved'], 'bytes': (ckpt_dir / f'{tag}.pt').stat().st_size,
                                                  'world': world, 'step_images': step_images, 'gpu': gpus_used,
                                                  'elapsed_hours': round(blob['elapsed'] / 3600, 3),
                                                  'budget_hours': round(budget_s / 3600, 3), 'total_steps': total_steps,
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
                         'output': 'metric depth in meters' + (f' (canonical camera {args.canonical_focal:g} px: pass '
                                                               'focal= to predict)' if args.canonical_focal else ''),
                         'gpu': gpus_used, 'code_version': CODE_VERSION}, ckpt_dir / 'best_infer.pt')
            write_json(ckpt_dir / 'best_infer.json', {'file': 'best_infer.pt', 'format': INFER_FORMAT, 'step': step, 'gpu': gpus_used,
                                                      'val': metrics, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')})
        barrier()

    offset = state.get('offset', 0)
    consumed = [convert_offset(offset, saved_world, world) if resumed else offset]  # per-rank samples in this epoch
    if resumed and saved_world != world:
        log(f'resume: data stream offset {offset} per rank x {saved_world} -> {consumed[0]} per rank x {world} '
            f'(epoch {state.get("epoch", 0)}, epoch length {sampler.epoch_size})')
    sampler.set_state(state.get('epoch', 0), consumed[0])
    step = state['step']
    step_in_stage = state['step_in_stage']
    last_ckpt = time.time()
    stop_reason = None
    early_stopped = False
    warned_budget = False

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
        # Stage (re)start handshake: every rank must be at the same step and stage before building.
        agree(device, match=(step, stage, stage_steps), where=f'start of stage {stage}')
        blocks_now = backbone_blocks_for(args, stage, step_in_stage, stage_steps)
        model, wrapped, optimizer, trainable_bb = build(args, device, stage, state, blocks_now)
        runner = wrapped if (args.fsdp and dist.is_initialized()) else model
        state = None  # free the CPU copy
        counts = count_parameters(model)
        warmup = args.stage3_warmup if (stage >= 3 and args.stage3_warmup is not None) else args.warmup
        new_scale = args.stage3_lr_scale if stage >= 3 else 1.0
        log(f'stage {stage}: {stage_steps - step_in_stage} steps remaining, trainable {counts["trainable"]:,} '
            f'(backbone {trainable_bb:,}), {step_images} images/step ({world} GPU x {args.batch} x accum {args.accum})'
            + (f', llrd {args.llrd}, new-layer lr x {new_scale}, warmup {warmup}' if stage >= 3 else ''))
        set_status('training', step=step, stage=stage, total_steps=total_steps, best=best)
        meter, t_log = {}, time.perf_counter()
        it = batches()
        while step_in_stage < stage_steps:
            want = backbone_blocks_for(args, stage, step_in_stage, stage_steps)
            if want != blocks_now:      # gradual unfreezing (single process; checked at startup)
                trainable_bb = model.set_backbone_trainable(want)
                log(f'step {step}: backbone trainable blocks {blocks_now} -> {want} ({trainable_bb:,} parameters)')
                blocks_now = want
            factor = set_lr(optimizer, stage, step_in_stage, stage_steps, warmup, new_scale)
            if model.is_query_head:
                model.fit_sigma_train = fit_sigma_at(args, step, total_steps)
            for a in range(args.accum):
                terms = micro_step(model, wrapped, next(it), device, amp, lcfg, 1 / args.accum, a == args.accum - 1,
                                   args.canonical_focal)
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
                proj = projection(sched, stage, step_in_stage, dt / n, elapsed(), budget_s)
                row = {'step': step, 'stage': stage, 'lr_factor': round(factor, 5),
                       **({'fit_sigma': round(model.fit_sigma_train, 4)} if model.is_query_head else {}),
                       **{k: round(v / n, 5) for k, v in meter.items()},
                       'img_s': round(n * step_images / dt, 2), 'elapsed_h': round(elapsed() / 3600, 3),
                       'eta_h': proj['eta_h'], 'budget_left_h': proj['budget_left_h'], 'world': world,
                       'time': time.strftime('%Y-%m-%d %H:%M:%S')}
                if device.type == 'cuda':
                    row['peak_gib'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                history.append(row)
                if is_main():
                    append_jsonl(log_dir / 'metrics.jsonl', row)
                set_status('training', **row, total_steps=total_steps, best=best)
                log(' '.join(f'{k}={v}' for k, v in row.items() if k != 'time'))
                if not proj['fits_budget'] and not warned_budget:
                    warned_budget = True
                    log(f'warning: at {row["img_s"]} img/s the remaining {total_steps - step} steps need about '
                        f'{proj["eta_h"]} h but only {proj["budget_left_h"]} h of the budget are left. Training will '
                        'stop at the budget with a resumable checkpoint, before the learning-rate schedule ends. To '
                        f'finish: ./scripts/max resume --run {run.name} --hours {proj["hours_needed_total"]} (new total)')
                meter, t_log = {}, time.perf_counter()
            end_of_stage = step_in_stage >= stage_steps
            validate_now = step % sched['val_every'] == 0 or end_of_stage
            # ONE agreed decision per step (see the module docstring): a stop request from any rank, rank 0's
            # time budget and checkpoint clock, and an equality check of everything that decides the next
            # collectives (step, stage, stage length, validate now, stage ends now). Checked BEFORE validation,
            # so a stop request never waits for a validation pass.
            (stop_req,), (budget_hit, ckpt_due) = agree(
                device, match=(step, stage, stage_steps, validate_now, end_of_stage), any_rank=(stopper.local(),),
                rank0=(elapsed() > budget_s, time.time() - last_ckpt > args.ckpt_every_min * 60), where='after a step')
            if stop_req:
                stop_reason = 'stop requested'
            elif budget_hit:
                stop_reason = 'time budget reached'
            if stop_reason:
                set_status('stopping', step=step, reason=stop_reason)
                save(model, optimizer, stage, step, step_in_stage)
                break
            if validate_now:
                set_status('validating', step=step)
                metrics = validate(model, runner, val_splits, device, amp, rank, world, stopper, args.select_metric)
                if metrics.get('aborted'):
                    stop_reason = 'stop requested'
                    log(f'stop requested during validation at step {step}; validation abandoned')
                    set_status('stopping', step=step, reason=stop_reason)
                    save(model, optimizer, stage, step, step_in_stage)
                    break
                log(f'validation step {step}: {json.dumps(metrics)}')
                if is_main():
                    append_jsonl(log_dir / 'validation.jsonl', {'step': step, 'stage': stage, **metrics})
                improved = rank0_decides(bool(metrics) and (best is None or metrics['score'] < best['score']), device)
                if improved:
                    best = {'step': step, 'stage': stage, **metrics}
                    save_infer(model, metrics, step)
                    log(f'new best ({args.select_metric} AbsRel {metrics["score"]:.4f}) -> {ckpt_dir / "best_infer.pt"}')
                set_status('training', step=step, best=best, last_val={'step': step, **metrics})
                if (stage >= 3 and args.early_stop_patience > 0 and best is not None
                        and step_in_stage >= args.early_stop_min_frac * stage_steps
                        and step - int(best['step']) >= args.early_stop_patience * sched['val_every']):
                    early_stopped = True
                    log(f'early stop at step {step}: no improvement for {args.early_stop_patience} validations since '
                        f'step {best["step"]} (best {best["score"]:.4f}); best_infer.pt keeps the best weights')
                    save(model, optimizer, stage, step, step_in_stage)
                    break
            if end_of_stage:
                break
            if ckpt_due:
                set_status('saving', step=step)
                save(model, optimizer, stage, step, step_in_stage)
                last_ckpt = time.time()
                set_status('training', step=step)
        if stop_reason or early_stopped:
            break
        # Stage complete: persist, then rebuild with the next stage's trainable set.
        stage, step_in_stage = stage + 1, 0
        save(model, optimizer, stage, step, 0)
        last_ckpt = time.time()
        del model, wrapped, runner, optimizer, it
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if stage <= 3:
            state = load_full(ckpt_dir / 'latest.pt')

    if stop_reason:
        log(f'stopped: {stop_reason}; resume with --resume (latest checkpoint {ckpt_dir / "latest.pt"})')
        set_status('stopped', reason=stop_reason, step=step, best=best)
        return finish()

    # ---------------- Stage 4 ----------------
    log(f'stage 4: training finished at step {step}{" (early stop)" if early_stopped else ""}; best {json.dumps(best)}')
    if early_stopped:
        status_extra['early_stopped'] = True
    if args.final_eval and (ckpt_dir / 'best_infer.pt').exists() and not stopper.check(device):
        set_status('final_eval', step=step, best=best)
        if is_main():
            from .evaluate import evaluate_checkpoint
            evaluate_checkpoint(ckpt_dir / 'best_infer.pt', args.data_root, run / 'eval', device=device)
        # no barrier: evaluation can outlast the NCCL timeout; other ranks just exit
    set_status('finished', step=step, best=best)
    return finish()


if __name__ == '__main__':
    sys.exit(main())
