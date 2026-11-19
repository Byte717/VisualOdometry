"""V3 single-GPU trainer: time-budgeted, deadline-bounded, resumable. One process per run, one GPU, no NCCL.

    python -m depthModelMax.v3.train --run-dir RUN --arch geometry --plan PLAN.json [--resume]

Normally launched by the V3 scheduler (``scheduler.py``) with CUDA_DEVICE_ORDER=PCI_BUS_ID and
CUDA_VISIBLE_DEVICES=<physical GPU>; the expected UUID comes in MAX_GPU_UUIDS and is verified here.

Schedule (``budget.py``): ``stage2_steps`` with the DINOv2 backbone frozen (it runs without autograd), then
``stage3_steps`` fine-tuning with gradual unfreezing (top 8 -> 16 -> all 24 blocks), layer-wise LR decay 0.85,
a halved decoder LR and a fresh warmup at the stage change, cosine decay to 2%. Validation every ``val_every``
steps (identical steps for every architecture), at the stage change, at fixed training hours (time-matched
comparisons) and at the end. Selection uses EMA weights (Polyak averaging, decay 0.999).

Files (RUN/): status.json (live state), heartbeat, config.json, logs/metrics.jsonl, logs/validation.jsonl,
logs/events.jsonl, checkpoints/latest.pt (+ latest.prev.pt; full state incl. optimizer, EMA, sampler, RNG,
elapsed time), checkpoints/best_infer.pt (best EMA weights) + .json, checkpoints/final.pt (hard link of the
last latest.pt), checkpoints/snapshots/{step,time}_*.pt (bf16 EMA weights at step / time marks).

Stopping: RUN/STOP or SIGTERM -> checkpoint and exit 0 ('stopped'); run budget or global deadline -> checkpoint
and 'stopped' with reason 'budget'; plan complete -> final validation, checkpoint, 'finished'. Elapsed training
time is stored in every checkpoint and is never reset on resume.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import CODE_VERSION
from . import budget as B
from . import procs as Pr
from . import report as RP
from .config import (ABLATIONS, CANONICAL_ZOOM_ABLATION, LossConfig, SHARED, by_arch, identity_problem, matched_mismatches,
                     preset, zoom_mode_for)
from .data import WeightedDistributedSampler, build, gpu_color_augment, make_loader, make_train_dataset
from .evaluation import validate
from .losses import compute_losses, targets
from .model import FULL_FORMAT, INFER_FORMAT, SGTT, clean_state, component_of, count_parameters, normalize

TIME_MARKS_H = (2.0, 4.0, 6.0, 8.0)
TOKEN_PARAMS = ('queries', 'unknown_cam', 'level')
_BLOCK = re.compile(r'^pyramid\.vit\.blocks\.(\d+)\.')
_EMBED = ('pyramid.vit.cls_token', 'pyramid.vit.reg_token', 'pyramid.vit.pos_embed', 'pyramid.vit.patch_embed',
          'pyramid.vit.mask_token')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='V3 trainer (one GPU)')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--arch', choices=('direct', 'scale', 'geometry'), required=True)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--plan', required=True, help='JSON (or @file) with total_steps, stage2_steps, stage3_steps, val_every')
    p.add_argument('--shared', default='{}', help='JSON overrides of config.SHARED (tests)')
    p.add_argument('--loss', default='{}', help='JSON overrides of LossConfig (ablations)')
    p.add_argument('--zoom-mode', choices=('camera', 'canonical'),
                   help='ablation only: depth-label convention of the zoom augmentation (default: config.SHARED, camera)')
    p.add_argument('--model', default='{}', help='JSON overrides of ModelConfig (ablations, tests); branch flags follow --arch')
    p.add_argument('--micro-batch', type=int, default=4)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--channels-last', action='store_true')
    p.add_argument('--compile', action='store_true', help='regional torch.compile of the ViT blocks (benchmark-gated)')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--prefetch', type=int, default=4)
    p.add_argument('--budget-hours', type=float, default=10.0, help='this run\'s own training-time budget')
    p.add_argument('--deadline', type=float, default=0.0, help='absolute unix time to stop at (global budget)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--extend-from', type=Path, help='full checkpoint of a finished run to continue (extension run)')
    p.add_argument('--extend-peak', type=float, default=0.3, help='extension LR peak (fraction of the stage-3 peak)')
    p.add_argument('--allow-cpu', action='store_true')
    p.add_argument('--no-pretrained', action='store_true', help='random backbone (tests)')
    p.add_argument('--backbone', default='large')
    p.add_argument('--max-steps', type=int, default=0, help='stop (resumably) after this many steps in this process')
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--no-snapshots', action='store_true')
    p.add_argument('--uncertainty', action='store_true', help='enable the optional uncertainty head')
    p.add_argument('--expected-img-s', type=float, default=0.0, help='benchmark throughput (warn when far below)')
    p.add_argument('--ablation', choices=sorted(ABLATIONS), help='a registered, separately identified experiment (config.ABLATIONS): '
                   'applies its model / loss overrides, requires --run-dir .../v3_<tag> and a config matched to its baseline')
    p.add_argument('--allow-mismatch', action='store_true', help='record (instead of refusing) differences from the baseline')
    p.add_argument('--control', help='run directory NAME (sibling of --run-dir) of the control extension a warm-started ablation is '
                   'compared with: same checkpoint, plan, data order, optimizer, schedule, no change (required with --extend-from)')
    return p.parse_args(argv)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def append_jsonl(path: Path, obj) -> None:
    with path.open('a') as f:
        f.write(json.dumps(obj, default=str) + '\n')


def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def atomic_save(obj, path: Path, keep_prev: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    torch.save(obj, tmp)
    with open(tmp, 'r+b') as f:
        os.fsync(f.fileno())
    if keep_prev and path.exists():
        os.replace(path, path.with_name(path.stem + '.prev' + path.suffix))
    os.replace(tmp, path)


def load_plan(text: str) -> dict:
    return json.loads(Path(text[1:]).read_text() if text.startswith('@') else text)


def gpu_sample(uuid: str | None) -> dict:
    """Temperature, SM clock, power and thermal-throttle flags of this GPU from nvidia-smi (best effort)."""
    if not shutil.which('nvidia-smi'):
        return {}
    sel = ['-i', uuid if uuid.startswith('GPU-') else f'GPU-{uuid}'] if uuid else []
    for fields in ('temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,'
                   'clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown',
                   'temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,'
                   'clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown',
                   'temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used'):
        try:
            r = subprocess.run(['nvidia-smi', *sel, f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return {}
        if r.returncode == 0 and r.stdout.strip():
            v = [x.strip() for x in r.stdout.strip().splitlines()[0].split(',')]

            def num(x):
                try:
                    return float(x)
                except ValueError:
                    return None
            out = {'temp': num(v[0]), 'sm_mhz': num(v[1]), 'power_w': num(v[2]), 'util': num(v[3]), 'mem_mib': num(v[4])}
            if len(v) >= 7:
                out['thermal_throttle'] = any(x.lower() in ('active', '1') for x in v[5:7])
            return out
    return {}


class Stopper:
    def __init__(self, run: Path) -> None:
        self.flag = False
        self.file = run / 'STOP'
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError):
                signal.signal(sig, self._handle)

    def _handle(self, *_):
        self.flag = True

    def __call__(self) -> bool:
        return self.flag or self.file.exists()


def layer_id(name: str, blocks: int) -> int:
    m = _BLOCK.match(name)
    if m:
        return int(m.group(1)) + 1
    if name.startswith(_EMBED):
        return 0
    return blocks + 1


def _grouped(model: SGTT) -> tuple[int, dict]:
    nb = model.pyramid.block_count()
    groups: dict[tuple, list] = {}
    for name, p in model.named_parameters():
        if name.startswith('pyramid.vit.'):
            groups.setdefault(('backbone', layer_id(name, nb)), []).append((name, p))
        else:
            decay = p.ndim > 1 and not name.endswith(TOKEN_PARAMS)   # learned queries / tokens are not decayed
            groups.setdefault(('new', decay), []).append((name, p))
    return nb, groups


def param_groups(model: SGTT, shared: dict) -> list[dict]:
    """AdamW groups: new layers (decay / no decay) at ``lr``; DINOv2 per layer at lr_backbone * llrd^(depth from top),
    without weight decay (decaying pretrained weights toward zero is not a sensible prior)."""
    nb, groups = _grouped(model)
    out = []
    for key in sorted(groups, key=lambda k: (k[0], str(k[1]))):
        part = key[0]
        if part == 'backbone':
            base = shared['lr_backbone'] * shared['llrd'] ** max(0, nb - key[1])   # top block + final norm at the peak
            wd = 0.0
        else:
            base, wd = shared['lr'], (shared['weight_decay'] if key[1] else 0.0)
        out.append({'params': [p for _, p in groups[key]], 'part': part, 'base_lr': base, 'weight_decay': wd, 'lr': 0.0,
                    'key': f'{key[0]}:{key[1]}'})
    return out


def param_names_by_group(model: SGTT) -> list[list[str]]:
    """Parameter names in the exact order of ``param_groups`` (group by group)."""
    _, groups = _grouped(model)
    return [[n for n, _ in groups[key]] for key in sorted(groups, key=lambda k: (k[0], str(k[1])))]


def load_optimizer_warm(opt, src: dict, names: list[list[str]]) -> int:
    """Carry a parent's AdamW state into an optimizer whose model has ADDED parameters (the refiner gate): the moments and
    step counts of every parameter present in both are kept, matched by NAME (the parent's order is this model's order
    without ``refiner.gate.*``); the new parameters start fresh. Without this the warm-started experiment would restart
    Adam while its control continues the parent's moments, which would be a confound. Returns the number carried over."""
    parent_names = [[n for n in g if not n.startswith('refiner.gate.')] for g in names]
    if [len(g['params']) for g in src['param_groups']] != [len(g) for g in parent_names]:
        raise ValueError('parent optimizer groups do not match this model apart from the gate')
    pidx, i = {}, 0
    for g in parent_names:
        for n in g:
            pidx[n] = i
            i += 1
    cur = opt.state_dict()
    state, i = {}, 0
    for g in names:
        for n in g:
            if n in pidx and pidx[n] in src['state']:
                state[i] = src['state'][pidx[n]]
            i += 1
    opt.load_state_dict({'state': state, 'param_groups': cur['param_groups']})
    return len(state)


def set_lr(opt, new_scale: float, bb_scale: float) -> None:
    for g in opt.param_groups:
        g['lr'] = g['base_lr'] * (bb_scale if g['part'] == 'backbone' else new_scale)


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ep = [p for p in ema.parameters()]
    mp = [p.detach() for p in model.parameters()]
    torch._foreach_lerp_(ep, mp, 1.0 - decay)
    for eb, mb in zip(ema.buffers(), model.buffers()):
        eb.copy_(mb)


def rng_state(device) -> dict:
    cuda = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': cuda}


def set_rng_state(s: dict, device) -> None:
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    if s.get('cuda') is not None and device.type == 'cuda':
        torch.cuda.set_rng_state(s['cuda'], device)


def latest_checkpoint(ckpt: Path):
    for name in ('latest.pt', 'latest.prev.pt'):
        p = ckpt / name
        if p.is_file():
            try:
                blob = torch.load(p, map_location='cpu', weights_only=False)
                if blob.get('format') == FULL_FORMAT:
                    return p, blob
            except Exception as error:  # noqa: BLE001  truncated or corrupt: try the older one
                print(f'checkpoint {p} unreadable ({error}); trying the previous one', flush=True)
    return None, None


def verify_gpu(device) -> dict:
    info = {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'physical': os.environ.get('MAX_GPU_IDS')}
    if device.type != 'cuda':
        return info
    prop = torch.cuda.get_device_properties(device)
    uuid = str(getattr(prop, 'uuid', '') or '').lower().replace('gpu-', '')
    want = (os.environ.get('MAX_GPU_UUIDS') or '').split(',')[0].strip().lower().replace('gpu-', '')
    info.update(name=prop.name, total_gib=round(prop.total_memory / 2**30, 2), uuid=uuid, verified=bool(want) and uuid == want)
    if want and uuid and uuid != want:
        raise SystemExit(f'GPU isolation failed: cuda:0 is {uuid}, expected physical GPU {info["physical"]} ({want})')
    return info


def grad_norms_by_component(model: SGTT) -> dict[str, float]:
    """Pre-clip gradient L2 norm per parameter component (backbone / pyramid / depth_head / scale / surface / refiner)."""
    groups: dict[str, list] = {}
    for n, p in model.named_parameters():
        if p.grad is not None:
            groups.setdefault(component_of(n), []).append(torch.linalg.vector_norm(p.grad.detach().float()))
    return {c: round(float(torch.linalg.vector_norm(torch.stack(v))), 6) for c, v in groups.items()}


def record_failure(run: Path, message: str, tb: str | None) -> None:
    """Failure record + failed status + error event + report, for any exception that ends the trainer. Never raises."""
    try:
        (run / 'logs').mkdir(parents=True, exist_ok=True)
        st = {}
        try:
            st = json.loads((run / 'status.json').read_text())
        except (OSError, ValueError):
            pass
        write_json(run / 'logs' / 'failure.json', {'time': now(), 'where': 'training', 'message': message, 'traceback': tb,
                                                   'command': ' '.join(sys.argv), 'step': st.get('step'), 'pid': os.getpid()})
        if st.get('state') not in ('finished', 'failed'):
            st.update(state='failed', reason=message[:300], updated=now(), updated_epoch=time.time())
            write_json(run / 'status.json', st)
        append_jsonl(run / 'logs' / 'events.jsonl', {'time': now(), 'kind': 'error', 'text': message[:500]})
    except Exception:  # noqa: BLE001
        pass
    RP.refresh(run.parent, f'error in {run.name}', force=True, wait=True, timeout=20.0)


def micro_step(model: SGTT, cfg, lcfg: LossConfig, batch: dict, device, amp: bool, scale: float,
               camera_dropout: float = 0.0, channels_last: bool = False) -> dict:
    """One forward/backward on a loader batch (uint8 RGB, depth, mask, camera, camera_ok). ``scale`` multiplies the
    loss before backward (1 / accumulation steps; 0 = finite check only). Non-finite losses are not backpropagated."""
    rgb = batch['rgb'].to(device, non_blocking=True).float() / 255
    x = normalize(gpu_color_augment(rgb))
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    depth = batch['depth'].to(device, non_blocking=True).float()
    mask = batch['mask'].to(device, non_blocking=True)
    cam = batch['camera'].to(device).float()
    known = batch['camera_ok'].to(device).bool()
    focal = torch.where(known, cam[:, 0], torch.zeros_like(cam[:, 0]))
    cam_loss = torch.where(known[:, None], cam, torch.zeros_like(cam)) if lcfg.normal > 0 else None   # K for the loss only
    if cfg.uses_camera and camera_dropout > 0:
        known = known & (torch.rand(known.shape, device=device) >= camera_dropout)
    tg = targets(depth, mask, lcfg)
    with torch.autocast(device.type, torch.bfloat16, enabled=amp):
        out = model(x, cam if cfg.uses_camera else None, known if cfg.uses_camera else None)
    terms = compute_losses(out, tg, lcfg, focal if cfg.uses_camera else None, cam_loss)
    if torch.isfinite(terms['total']) and scale != 0.0:
        (terms['total'] * scale).backward()
    return {k: v.detach() for k, v in terms.items()}


def load_warm(module: torch.nn.Module, state: dict) -> list[str]:
    """Load a parent checkpoint into a model that may have ADDED parameters (the optional refiner gate): everything
    must match except missing ``refiner.gate.*`` keys, which keep their zero (identity) initialisation."""
    missing, unexpected = module.load_state_dict(clean_state(state), strict=False)
    bad = [k for k in missing if not k.startswith('refiner.gate.')]
    if bad or unexpected:
        raise RuntimeError(f'parent checkpoint does not fit this model: missing {bad[:5]}, unexpected {list(unexpected)[:5]}')
    return list(missing)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    """Run the trainer; any exception that ends it is recorded (logs/failure.json, status, report) and re-raised."""
    args = parse_args(argv)
    run = args.run_dir.expanduser().resolve()
    try:
        return _main(args)
    except KeyboardInterrupt:
        raise
    except SystemExit as exit_:
        if exit_.code not in (0, None):
            record_failure(run, str(exit_.code), None)
        raise
    except BaseException as error:  # noqa: BLE001
        record_failure(run, f'{type(error).__name__}: {error}', traceback.format_exc())
        raise


def _main(args) -> int:  # noqa: C901  (one linear training procedure)
    shared = {**SHARED, **json.loads(args.shared)}
    if args.zoom_mode:
        shared['zoom_mode'] = args.zoom_mode
    if args.extend_from:
        args.extend_from = Path(args.extend_from).expanduser().resolve()      # control and experiment name the same file
    abl = ABLATIONS[args.ablation] if args.ablation else None
    if abl and abl.arch != args.arch:
        raise SystemExit(f'--ablation {abl.tag} is defined for --arch {abl.arch}, not {args.arch}')
    if abl and args.extend_from and not args.control:
        raise SystemExit('a warm-started ablation (--extend-from) must name its control with --control <run dir name>: an extension '
                         'of the SAME checkpoint with the same plan and no change. Comparing it with a baseline that received '
                         'fewer training steps would not be a controlled experiment.')
    lcfg = LossConfig.from_dict({**LossConfig().to_dict(), **(abl.loss if abl else {}), **json.loads(args.loss)})
    plan = load_plan(args.plan)
    run = args.run_dir.expanduser().resolve()
    ckpt_dir, log_dir = run / 'checkpoints', run / 'logs'
    if args.micro_batch * args.accum != shared['global_batch'] and not plan.get('allow_batch_change'):
        raise SystemExit(f'micro-batch {args.micro_batch} x accum {args.accum} != global batch {shared["global_batch"]}')
    if not args.resume and (ckpt_dir / 'latest.pt').exists():
        raise SystemExit(f'{ckpt_dir / "latest.pt"} exists: use --resume (checkpoints are never overwritten by a new run)')
    for d in (run, ckpt_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit('CUDA is not available (training needs the Lambda GPUs; --allow-cpu is for tests only)')
    device = torch.device('cuda:0' if torch.cuda.is_available() and not args.allow_cpu else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    stopper = Stopper(run)
    exp = by_arch(args.arch)
    status: dict = {'run': run.name, 'arch': args.arch, 'title': exp.title, 'code_version': CODE_VERSION, 'warnings': [],
                    'tag': abl.tag if abl else None}

    def set_status(state: str, **extra) -> None:
        status.update(extra)
        status.update(state=state, pid=os.getpid(), updated=now(), updated_epoch=time.time())
        write_json(run / 'status.json', status)

    def event(kind: str, text: str) -> None:
        append_jsonl(log_dir / 'events.jsonl', {'time': now(), 'kind': kind, 'text': text})
        print(f'[{now()}] {kind}: {text}', flush=True)
        if kind in ('warning', 'error'):
            status['warnings'] = (status.get('warnings') or [])[-7:] + [f'{now()[11:16]} {text[:160]}']
        if kind == 'error':
            RP.refresh(run.parent, f'error in {run.name}: {text[:80]}', force=True)

    def refresh_report(trigger: str, min_interval: float = 0.0, wait: bool = False) -> None:
        """Rewrite _v3/report.md in the background (never blocks or fails training). ``wait`` only at start (no thread may be
        alive when the DataLoader workers fork) and at the end of the run."""
        RP.refresh(run.parent, trigger, min_interval, force=not min_interval, wait=wait)

    set_status('starting')
    gpu = verify_gpu(device)
    status['gpu'] = gpu
    event('info', f'{exp.title} on {gpu.get("name", device)} (physical GPU {gpu.get("physical")}, uuid '
                  f'{gpu.get("uuid")}, {"verified" if gpu.get("verified") else "unverified"})')

    # ---------------- state ----------------
    state = None
    if args.resume:
        path, state = latest_checkpoint(ckpt_dir)
        if state is None:
            raise SystemExit(f'--resume: no readable checkpoint in {ckpt_dir}')
        event('info', f'resuming from {path} at step {state["step"]} (elapsed {state["elapsed"] / 3600:.2f} h)')
        if state['plan']['total_steps'] != plan['total_steps'] and not plan.get('extension'):
            event('warning', f'plan given ({plan["total_steps"]} steps) differs from the checkpoint\'s '
                             f'({state["plan"]["total_steps"]}); the checkpoint\'s plan is kept')
        plan = state['plan']
        if state.get('loss_config'):                      # a resume continues the run's own objective
            lcfg = LossConfig.from_dict(state['loss_config'])
        gb = state['args']['micro_batch'] * state['args']['accum']
        if args.micro_batch * args.accum != gb:
            raise SystemExit(f'resume refused: {args.micro_batch} x {args.accum} images/step differs from the '
                             f'checkpoint\'s {gb} (the global batch must stay fixed)')
    parent = None
    if args.extend_from and state is None:
        parent = torch.load(args.extend_from, map_location='cpu', weights_only=False)
        if parent.get('format') != FULL_FORMAT:
            raise SystemExit(f'--extend-from {args.extend_from} is not a full V3 checkpoint')
        if parent['args']['arch'] != args.arch:
            raise SystemExit('--extend-from: architecture mismatch')
        plan = {**plan, 'extension': {'parent': str(args.extend_from), 'parent_step': parent['step'],
                                      'parent_bytes': Path(args.extend_from).stat().st_size,
                                      'peak': args.extend_peak, 'warmup': 300}}
        event('info', f'extension of {args.extend_from} (parent step {parent["step"]}): {plan["total_steps"]} more steps, '
                      f'LR peak x{args.extend_peak}')

    # ---------------- data ----------------
    train_splits, val_splits, probe_splits, data_info = build(args.data_root, shared['datasets'], shared['seed'],
                                                              shared['max_val'], shared['nyu_guard'], shared['train_probe'])
    if not train_splits:
        raise SystemExit(f'no training data under {args.data_root}')
    overrides = {k: v for k, v in json.loads(args.model).items() if k not in ('scale_branch', 'surface_branch')}
    if state is not None:
        overrides = {k: v for k, v in state['model_config'].items() if k not in ('pretrained', 'grad_checkpointing')}
    elif parent is not None:
        overrides = {k: v for k, v in parent['model_config'].items() if k not in ('pretrained', 'grad_checkpointing')}
    overrides = {**{'backbone': args.backbone, 'uncertainty': args.uncertainty}, **overrides}
    if abl and state is None:
        overrides.update(abl.model)                      # a resumed run already carries its own model config
    overrides.pop('arch', None)
    cfg = preset(args.arch, **{**overrides, 'grad_checkpointing': args.grad_ckpt,
                               'pretrained': not (args.no_pretrained or state is not None or parent is not None)})
    if state is not None:
        shared['zoom_mode'] = (state.get('shared') or {}).get('zoom_mode', shared.get('zoom_mode', 'camera'))
    elif parent is not None:
        shared['zoom_mode'] = (parent.get('shared') or {}).get('zoom_mode', shared.get('zoom_mode', 'camera'))
    problem = identity_problem(run.name, cfg, lcfg, abl)
    if problem and not args.allow_mismatch:
        raise SystemExit(problem)
    zoom = zoom_mode_for(args.arch, shared)
    ablation = CANONICAL_ZOOM_ABLATION if zoom == 'canonical' else None
    status['zoom_mode'] = zoom
    if ablation:
        status['ablation'] = ablation
        event('warning', f'ABLATION {ablation}: zoomed crops are relabelled depth / s with the focal length kept; '
                         'this run is not part of the primary three-way comparison'
                         + (' (and the intrinsics given to this camera-aware model keep the original focal length)'
                            if cfg.uses_camera else ''))
    train_ds = make_train_dataset(train_splits, shared['crop'], zoom, shared['scale_aug'], shared['scale_aug_prob'])
    if cfg.uses_camera:
        missing = [s.name for s, K in zip(train_splits, train_ds.intrinsics) if K is None]
        missing += [s.name for s in val_splits if s.intrinsics() is None]
        if missing:
            raise SystemExit(f'camera-aware model but no calibration for {sorted(set(missing))} (never guessed)')
    small = [s.name for s in train_splits if s.meta['height'] < shared['crop'][0] or s.meta['width'] < shared['crop'][1]]
    if small:
        event('warning', f'caches smaller than the crop {tuple(shared["crop"])}: {small}. Their crops are zero-padded '
                         '(GT masked) but the network gets no padding mask, so the zero-mean constraints include padding')
    weights = data_info['weights']
    stream = max(1000, len(train_ds))
    sampler = WeightedDistributedSampler(train_ds, [weights[s.name] for s in train_splits], stream, 0, 1, shared['seed'],
                                         domain_balance=True, stream_size=stream)
    if state is not None:
        sampler.set_state(state['epoch'], state['offset'])
    loader = make_loader(train_ds, sampler, args.micro_batch, args.workers, args.prefetch, device.type == 'cuda')

    matched_check = None
    if abl and state is None:
        ref_name = args.control or abl.baseline
        base_cfg = Pr.read_json(run.parent / ref_name / 'config.json', None)
        if base_cfg is None:
            matched_check = [f'reference config {run.parent / ref_name / "config.json"} not found: cannot verify the protocol']
        else:
            matched_check = matched_mismatches(base_cfg, {
                'shared': shared, 'plan': plan, 'zoom_mode': zoom, 'model_config': cfg.to_dict(), 'loss_config': lcfg.to_dict(),
                'train_rows': {s.name: len(s.indices) for s in train_splits}, 'val_rows': {s.name: len(s.indices) for s in val_splits},
                'args': {'extend_from': str(args.extend_from) if args.extend_from else None}},
                abl, warm_start=parent is not None, control=bool(args.control))
        if matched_check and not args.allow_mismatch:
            raise SystemExit(f'ablation {abl.tag} is NOT a controlled comparison with {abl.baseline}:\n  - '
                             + '\n  - '.join(matched_check) + '\n(fix the cause, e.g. use the baseline plan and an identical data '
                             'setup; --allow-mismatch records the differences instead of refusing)')
        event('info', f'ablation {abl.tag}: matched to {args.control or abl.baseline} (shared settings, plan, datasets actually used, validation rows)'
                      if not matched_check else f'ablation {abl.tag}: MISMATCH ACCEPTED: ' + '; '.join(matched_check))
    # ---------------- model ----------------
    model = SGTT(cfg)
    if state is not None:
        model.load_state_dict(clean_state(state['model']))
    elif parent is not None:
        fresh_keys = load_warm(model, parent['model'])
        if fresh_keys:
            event('info', f'warm start: {len(fresh_keys)} new tensors keep their identity initialisation ({fresh_keys[0]}, ...)')
    model.to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    if state is not None and state.get('ema'):
        ema.load_state_dict(clean_state(state['ema']))
    elif parent is not None and parent.get('ema'):
        load_warm(ema, parent['ema'])
    groups = param_groups(model, shared)
    fused = device.type == 'cuda'
    try:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=fused)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
        fused = False
    src_opt = (state or parent or {}).get('optimizer')
    if src_opt is not None:
        try:
            try:
                opt.load_state_dict(src_opt)
            except ValueError:                                    # a warm start into a model with added parameters
                if parent is None:
                    raise
                carried = load_optimizer_warm(opt, src_opt, param_names_by_group(model))
                event('info', f'warm start: AdamW state of {carried} parameters carried over by name from the parent '
                              '(identical to the control); the new parameters start fresh')
            for g, mine in zip(opt.param_groups, groups):         # base LRs come from the code, not the file
                g['base_lr'], g['part'], g['weight_decay'] = mine['base_lr'], mine['part'], mine['weight_decay']
        except (ValueError, KeyError) as error:
            event('warning', f'optimizer state not loaded ({error}); moments restart')
    counts = count_parameters(model)
    step = int(state['step']) if state else 0
    elapsed0 = float(state['elapsed']) if state else 0.0
    best = state.get('best') if state else None
    scores = list(state.get('scores', [])) if state else []
    marks_done = set(state.get('marks_done', [])) if state else set()
    nonfinite_total = int(state.get('nonfinite', 0)) if state else 0
    if state is not None and state.get('rng'):
        with contextlib.suppress(Exception):
            set_rng_state(state['rng'], device)
    else:
        random.seed(shared['seed'])
        np.random.seed(shared['seed'])
        torch.manual_seed(shared['seed'])
    resumed, extending = state is not None, parent is not None
    start_step = step
    start_offset = int(state['offset']) if state else 0
    del state, parent, src_opt                     # free the CPU copy (several GB incl. optimizer moments)
    total = int(plan['total_steps'])
    budget_s = args.budget_hours * 3600
    t_start = time.time()

    def elapsed() -> float:
        return elapsed0 + time.time() - t_start

    if not resumed:
        write_json(run / 'config.json', {
            'code_version': CODE_VERSION, 'arch': args.arch, 'title': exp.title, 'branches': exp.branches,
            'model_config': cfg.to_dict(), 'loss_config': lcfg.to_dict(), 'shared': {k: v for k, v in shared.items()},
            'plan': plan, 'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'parameters': counts, 'zoom_mode': zoom, 'ablation': ablation, 'data': data_info, 'gpu': gpu, 'host': socket.gethostname(),
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'created': now(), 'git_commit': RP.git_info().get('commit'),
            'tag': abl.tag if abl else None, 'baseline': abl.baseline if abl else None, 'control': args.control, 'matched_check': matched_check,
            'warm_start_from': str(args.extend_from) if args.extend_from else None,
            'train_rows': {s.name: len(s.indices) for s in train_splits},
            'val_rows': {s.name: len(s.indices) for s in val_splits}})
    refresh_report(f'run started: {run.name}', wait=True)
    event('info', f'parameters: total {counts["total"]:,}, new {counts["new"]:,} '
                  + ', '.join(f'{k} {v:,}' for k, v in counts.items() if k not in ('total', 'trainable', 'new')))
    event('info', f'plan: {total} steps ({plan["stage2_steps"]} frozen + {plan["stage3_steps"]} fine-tuning), '
                  f'validation every {plan["val_every"]}; {args.micro_batch} x {args.accum} = '
                  f'{args.micro_batch * args.accum} images/step; zoom labels {zoom}; budget {args.budget_hours:.2f} h'
                  + (f', deadline {time.strftime("%Y-%m-%d %H:%M", time.localtime(args.deadline))}' if args.deadline else ''))

    if args.compile and device.type == 'cuda':
        try:
            for blk in model.pyramid.vit.blocks:
                blk.compile()
            event('info', 'regional torch.compile enabled for the ViT blocks')
        except Exception as error:  # noqa: BLE001
            event('warning', f'torch.compile unavailable ({error}); eager mode')

    def uncompile() -> None:
        for blk in model.pyramid.vit.blocks:
            if getattr(blk, '_compiled_call_impl', None) is not None:
                blk._compiled_call_impl = None

    # ---------------- checkpoint writers ----------------
    def save(tag: str = 'latest') -> None:
        set_status('saving', step=step)
        blob = {'format': FULL_FORMAT, 'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': opt.state_dict(),
                'step': step, 'elapsed': elapsed(), 'epoch': sampler.epoch, 'offset': consumed[0], 'best': best,
                'scores': scores, 'marks_done': sorted(marks_done), 'nonfinite': nonfinite_total, 'plan': plan,
                'shared': shared, 'args': {'arch': args.arch, 'micro_batch': args.micro_batch, 'accum': args.accum,
                                           'backbone': args.backbone},
                'model_config': cfg.to_dict(), 'loss_config': lcfg.to_dict(), 'rng': rng_state(device),
                'code_version': CODE_VERSION, 'saved': now(), 'gpu': gpu}
        atomic_save(blob, ckpt_dir / f'{tag}.pt')
        write_json(ckpt_dir / f'{tag}.json', {'file': f'{tag}.pt', 'step': step, 'elapsed_h': round(elapsed() / 3600, 3),
                                             'saved': blob['saved'], 'bytes': (ckpt_dir / f'{tag}.pt').stat().st_size})
        event('info', f'saved {tag}.pt at step {step}')
        refresh_report(f'checkpoint saved: {run.name} {tag}.pt at step {step}', min_interval=60.0)

    def save_weights(path: Path, metrics: dict | None, dtype=torch.float32, keep_prev: bool = False) -> None:
        sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in ema.state_dict().items()}
        atomic_save({'format': INFER_FORMAT, 'state_dict': sd, 'model_config': {**cfg.to_dict(), 'pretrained': False},
                     'step': step, 'elapsed_h': elapsed() / 3600, 'val': metrics, 'arch': args.arch,
                     'weights': 'EMA', 'input': 'RGB in [0,1]; use SGTT.predict(rgb01, camera=(fx, fy, cx, cy))',
                     'output': 'metric depth (optical-axis Z) in meters', 'code_version': CODE_VERSION}, path,
                    keep_prev=keep_prev)

    def disk_free_gib() -> float:
        return shutil.disk_usage(ckpt_dir).free / 2**30

    # ---------------- validation ----------------
    last_val_s = [120.0]

    def run_validation(reason: str) -> dict | None:
        nonlocal best
        set_status('validating', step=step, val_reason=reason)
        res = validate(ema, val_splits, probe_splits, device, amp, stopper, cfg.input_short_side)
        if res.get('aborted'):
            return None
        last_val_s[0] = res['seconds']
        row = {'step': step, 'elapsed_h': round(elapsed() / 3600, 4), 'reason': reason, 'stage': B.stage_of(step, plan)[0]
               if step < total else 3, 'time': now(), **res}
        if plan.get('extension'):
            row['parent_step'] = plan['extension']['parent_step']
        append_jsonl(log_dir / 'validation.jsonl', row)
        scores.append(res['score'])
        summary = {'step': step, 'elapsed_h': row['elapsed_h'], 'score': res['score'], 'score_core': res['score_core'],
                   **{f'{k}_{m}': v.get(m) for k, v in res['splits'].items() for m in ('abs_rel', 'd1', 'rmse')}}
        if best is None or res['score'] < best['score']:
            best = summary
            save_weights(ckpt_dir / 'best_infer.pt', res, keep_prev=False)
            write_json(ckpt_dir / 'best_infer.json', {'file': 'best_infer.pt', 'weights': 'EMA', **summary})
            event('info', f'new best at step {step}: geomean AbsRel {res["score"]:.4f} (core {res["score_core"]:.4f})')
        status['last_val'] = summary
        status['last_val_diag'] = {k: {m: v.get(m) for m in ('g_err', 'local_abs', 'focal_sensitivity', 'gate_mean',
                                                              'active_tokens', 'token_entropy', 'plane_valid_frac',
                                                              'surface_abs_rel', 'freeform_abs_rel', 'aligned_abs_rel',
                                                              'scale_bias', 'normal_err_deg') if v.get(m) is not None}
                                   for k, v in res['splits'].items()}
        status['gap'] = res.get('generalisation_gap')
        set_status('training', best=best)
        refresh_report(f'validation at step {step} ({run.name}, {reason})')
        return res

    # ---------------- data stream ----------------
    consumed = [start_offset]

    def batches():
        while True:
            sampler.set_state(sampler.epoch, consumed[0])
            for b in loader:
                consumed[0] += args.micro_batch
                yield b
            sampler.set_state(sampler.epoch + 1, 0)
            consumed[0] = 0

    it = batches()
    trainable_now = None

    def apply_trainable(n_blocks: int) -> None:
        nonlocal trainable_now
        if n_blocks != trainable_now:
            n = model.pyramid.set_trainable_blocks(n_blocks)
            event('info', f'step {step}: trainable ViT blocks {trainable_now} -> {n_blocks} ({n:,} parameters)')
            trainable_now = n_blocks

    def micro(batch, scale: float) -> dict:
        return micro_step(model, cfg, lcfg, batch, device, amp, scale, shared.get('camera_dropout', 0.0),
                          args.channels_last)

    # ---------------- smoke check (fresh runs): real data, finite, no update ----------------
    if not resumed and not extending:
        set_status('smoke_test', step=0, total_steps=total)
        apply_trainable(0)
        terms = micro(next(it), 0.0)
        bad = [k for k, v in terms.items() if not torch.isfinite(v)]
        opt.zero_grad(set_to_none=True)
        if bad:
            set_status('failed', reason=f'smoke test: non-finite {bad}')
            raise SystemExit(f'smoke test: non-finite {bad} on real data')
        event('info', 'smoke test on real data: finite losses ' + ', '.join(f'{k}={float(v):.3f}' for k, v in terms.items()
                                                                        if not k.startswith('diag_')))

    # ---------------- training loop ----------------
    set_status('training', step=step, total_steps=total, micro_batch=args.micro_batch, accum=args.accum,
               budget_h=args.budget_hours, deadline=args.deadline, val_every=plan['val_every'], best=best,
               stage2_steps=plan['stage2_steps'], extension=plan.get('extension'))
    meter: dict = {}
    t_log = time.perf_counter()
    last_ckpt = time.time()
    last_gpu = 0.0
    consecutive_bad = 0
    pilot_first: list[float] = []
    pilot_last: list[float] = []
    stop_reason = None
    finished = False
    step_images = args.micro_batch * args.accum
    while True:
        if step >= total:
            finished = True
            break
        if stopper():
            stop_reason = 'stop requested'
            break
        if elapsed() >= budget_s:
            stop_reason = 'budget: run time budget used'
            break
        if args.deadline and time.time() >= args.deadline:
            stop_reason = 'budget: global deadline reached'
            break
        if args.max_steps and step >= start_step + args.max_steps:
            stop_reason = 'stop requested (max-steps)'
            break
        apply_trainable(-1 if plan.get('extension') else B.trainable_blocks(step, plan, shared['unfreeze']))
        new_s, bb_s = B.lr_scales(step, plan, shared)
        set_lr(opt, new_s, bb_s)
        bad_step = False
        acc: dict = {}
        for a in range(args.accum):
            try:
                terms = micro(next(it), 1.0 / args.accum)
            except torch.OutOfMemoryError:
                set_status('failed', reason='out of memory', step=step)
                event('error', f'CUDA out of memory at step {step} with micro-batch {args.micro_batch}')
                return 3
            except Exception as error:  # noqa: BLE001
                if args.compile and step == start_step:
                    event('warning', f'compiled step failed ({type(error).__name__}: {error}); falling back to eager')
                    uncompile()
                    args.compile = False
                    opt.zero_grad(set_to_none=True)
                    bad_step = True
                    break
                raise
            if not torch.isfinite(terms['total']):
                bad_step = True
            for k, v in terms.items():
                acc[k] = acc.get(k, 0.0) + float(v) / args.accum
        params = [p for p in model.parameters() if p.grad is not None]
        log_now = (step + 1) % args.log_every == 0 or step + 1 == total
        last_gn = grad_norms_by_component(model) if (log_now and params) else None      # pre-clip, logged steps only
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, shared['clip'])) if params else 0.0
        if bad_step or not math.isfinite(gnorm):
            opt.zero_grad(set_to_none=True)
            consecutive_bad += 1
            nonfinite_total += 1
            event('warning', f'non-finite loss/gradient at step {step}: update skipped ({consecutive_bad} in a row)')
            if consecutive_bad > 25:
                set_status('failed', reason='numerical: 25 consecutive non-finite steps', step=step)
                event('error', 'numerical: 25 consecutive non-finite steps')
                return 4
            continue
        consecutive_bad = 0
        for k, v in acc.items():                       # only successful steps enter the logged averages
            meter[k] = meter.get(k, 0.0) + v
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema_update(ema, model, min(shared['ema'], (1 + step) / (10 + step)))
        step += 1
        meter['grad_norm'] = meter.get('grad_norm', 0.0) + gnorm
        meter['clipped'] = meter.get('clipped', 0.0) + float(gnorm > shared['clip'])    # fraction of steps clipped per window
        meter['n'] = meter.get('n', 0) + 1
        if not resumed and not extending and step <= shared['pilot_steps']:
            (pilot_first if step <= 50 else pilot_last if step > shared['pilot_steps'] - 50 else []).append(float(terms['total']))
            if step == shared['pilot_steps'] and pilot_first and pilot_last:
                a0, a1 = sum(pilot_first) / len(pilot_first), sum(pilot_last) / len(pilot_last)
                event('info', f'pilot gate at step {step}: mean loss {a0:.4f} -> {a1:.4f}')
                if a1 > 1.05 * a0:
                    set_status('failed', reason=f'pilot gate: loss rose {a0:.3f} -> {a1:.3f} in the first {step} steps')
                    event('error', f'pilot gate: loss rose {a0:.3f} -> {a1:.3f} in the first {step} steps')
                    save()
                    return 5
        (run / 'heartbeat').touch()
        if step % args.log_every == 0 or step == total:
            dt = time.perf_counter() - t_log
            n = max(1, meter.pop('n', 1))
            row = {'step': step, 'stage': B.stage_of(step - 1, plan)[0], 'blocks': trainable_now, 'lr_new': round(new_s, 5),
                   'lr_bb': round(bb_s, 5), **{k: round(v / n, 5) for k, v in meter.items()},
                   'img_s': round(n * step_images / dt, 2), 'step_s': round(dt / n, 4), 'elapsed_h': round(elapsed() / 3600, 4),
                   'time': now()}
            if last_gn:
                row['gn'] = last_gn
            if device.type == 'cuda':
                row['peak_gib'] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                row['reserved_gib'] = round(torch.cuda.max_memory_reserved(device) / 2**30, 2)
                if time.time() - last_gpu > 60:
                    last_gpu = time.time()
                    gs = gpu_sample(gpu.get('uuid'))
                    row['gpu'] = gs
                    status['gpu_now'] = gs
                    if gs.get('temp') and gs['temp'] >= 83:
                        event('warning', f'GPU temperature {gs["temp"]:.0f} C'
                                         + (' with thermal slowdown active' if gs.get('thermal_throttle') else ''))
                    elif gs.get('thermal_throttle'):
                        event('warning', 'thermal slowdown active (clocks reduced)')
            append_jsonl(log_dir / 'metrics.jsonl', row)
            to_next = plan['val_every'] - step % plan['val_every']
            set_status('training', **{k: v for k, v in row.items() if k != 'gpu'}, total_steps=total,
                       next_val_s=round(to_next * row['step_s'], 0), budget_left_h=round((budget_s - elapsed()) / 3600, 3))
            if args.expected_img_s and step == 4 * args.log_every and row['img_s'] < 0.6 * args.expected_img_s:
                event('warning', f'throughput {row["img_s"]} img/s is far below the benchmark '
                                 f'{args.expected_img_s:.1f} img/s (data loading or another GPU process?)')
            meter, t_log = {}, time.perf_counter()
        # ---- validation: plan steps, stage change, time marks ----
        reason = None
        if step % plan['val_every'] == 0:
            reason = 'step'
        if step == plan['stage2_steps'] and not plan.get('extension'):
            reason = reason or 'stage change'
        hours = elapsed() / 3600
        for mark in TIME_MARKS_H:
            if hours >= mark and mark not in marks_done:
                marks_done.add(mark)
                reason = reason or f'time {mark:g} h'
                if not args.no_snapshots and disk_free_gib() > 60:
                    save_weights(ckpt_dir / 'snapshots' / f'time_{mark:04.1f}h.pt', None, torch.bfloat16)
        if reason and step < total:
            res = run_validation(reason)
            if res is None:
                stop_reason = 'stop requested'
                break
            if step in plan.get('step_marks', []) and not args.no_snapshots and disk_free_gib() > 60:
                save_weights(ckpt_dir / 'snapshots' / f'step_{step:07d}.pt', res, torch.bfloat16)
            meter, t_log = {}, time.perf_counter()     # throughput excludes validation time
        if time.time() - last_ckpt > shared['ckpt_minutes'] * 60:
            save()
            last_ckpt = time.time()
            set_status('training')
            meter, t_log = {}, time.perf_counter()     # throughput excludes checkpoint writes

    # ---------------- end ----------------
    if finished:
        res = run_validation('final')
        if res is not None and not args.no_snapshots and disk_free_gib() > 60:
            save_weights(ckpt_dir / 'snapshots' / f'step_{step:07d}.pt', res, torch.bfloat16)
        save()
        final = ckpt_dir / 'final.pt'
        with contextlib.suppress(OSError):
            final.unlink()
        try:
            os.link(ckpt_dir / 'latest.pt', final)          # same file, no extra space; later saves only rename
        except OSError:
            shutil.copy2(ckpt_dir / 'latest.pt', final)
        set_status('finished', step=step, best=best, elapsed_h=round(elapsed() / 3600, 3), nonfinite=nonfinite_total)
        event('info', f'finished {step} steps in {elapsed() / 3600:.2f} h; best {json.dumps(best)}')
        refresh_report(f'run finished: {run.name}', wait=True)
        return 0
    save()
    set_status('stopped', reason=stop_reason, step=step, best=best, elapsed_h=round(elapsed() / 3600, 3))
    event('info', f'stopped at step {step}: {stop_reason}')
    refresh_report(f'run stopped: {run.name} ({stop_reason})', wait=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
