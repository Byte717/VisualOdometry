"""One V4 training run (one candidate): ``python -m depthModelMax.v4.train --config configs/A3.json --run-dir RUN ...``

Resumable and safe to kill: ``ckpt/latest.pt`` holds the model, optimizer, step, learning-rate position, RNG states,
data-sampler state, GPU-seconds, best score and the exact config + parent; a restart continues from it and refuses to
continue with a different config digest. Weights of every validation winner go to ``ckpt/best.pt``.

Exit codes (``common``): 0 finished, 75 interrupted/budget (resumable), 7 rejected by the scheduler, 3 non-finite,
4 CUDA OOM, 5 data integrity, 6 GPU busy, 1 other failure. Mixed precision: encoder bf16, neck/heads fp32 (MoGe's own
``enable_mixed_precision``). Validation replicates the official ``infer`` (fp16 autocast, hooks removed).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import signal
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import (EXIT_FAILED, EXIT_GPU_BUSY, EXIT_INTERRUPTED, EXIT_OK, EXIT_REJECTED, DataIntegrityError, NonFiniteError, Paths,
                     append_line, classify_exception, git_identity, now, read_json, register_worker_launch, sha256_file, write_json, write_text)
from .config import CandidateConfig, load_frozen, problems


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, required=True, help='frozen candidate config (runs/_v4/configs/<id>.json)')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--teacher-cache', type=Path, help='runs/_v4/teacher_cache (required for configs that use a teacher)')
    p.add_argument('--teacher-shards', type=int, default=2, help='number of shards in the declared teacher-cache plan')
    p.add_argument('--parent-ckpt', type=Path, help='best.pt of the parent run (resolved by the scheduler)')
    p.add_argument('--parent-digest', help='required frozen configuration digest of the parent checkpoint')
    p.add_argument('--deadline-ts', type=float, help='absolute epoch seconds: stop with a checkpoint before this time')
    p.add_argument('--smoke', type=int, default=0, help='run this many steps only (preflight): tiny validation, no best.pt promotion')
    p.add_argument('--micro-batch', type=int, help='override the micro-batch (keeps batch*accum constant)')
    p.add_argument('--grad-checkpointing', action='store_true')
    p.add_argument('--checkpoint-limit-gib', type=float, default=120.0)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--val-images', type=int, default=100, help='images per dev set in the in-training validation')
    p.add_argument('--log-every', type=int, default=25)
    p.add_argument('--diag-every', type=int, default=250)
    return p.parse_args(argv)


class Stopper:
    def __init__(self, run: Path) -> None:
        self.run, self.term = run, False
        signal.signal(signal.SIGTERM, self._h)
        signal.signal(signal.SIGINT, self._h)

    def _h(self, *_: Any) -> None:
        self.term = True

    def reject_requested(self) -> bool:
        return (self.run / 'STOP_REJECT').exists()

    def __call__(self) -> bool:
        return self.term or self.reject_requested()


def atomic_save(obj: Any, path: Path, keep_prev: bool = False, quota_root: Optional[Path] = None,
                limit_bytes: Optional[int] = None) -> None:
    import torch
    from .storage import checkpoint_bytes, checkpoint_reservation, require_space
    def size(value: Any) -> int:
        if torch.is_tensor(value):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(size(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(size(v) for v in value)
        return 0
    estimate = size(obj) + 256 * 2**20
    reservation = (checkpoint_reservation(quota_root, estimate, limit_bytes) if quota_root is not None and limit_bytes is not None
                   else contextlib.nullcontext())
    with reservation:
        require_space(path, estimate)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
        torch.save(obj, tmp)
        require_space(path, 0)
        if quota_root is not None and limit_bytes is not None and checkpoint_bytes(quota_root) > limit_bytes:
            raise OSError(28, 'checkpoint storage cap exceeded during temporary write; checkpoint not published')
        with open(tmp, 'rb') as f:
            os.fsync(f.fileno())
        digest = sha256_file(tmp)
        checksum = path.with_name(path.name + '.sha256')
        if keep_prev and path.exists():
            old_valid = checksum.is_file() and checksum.read_text().strip() == sha256_file(path)
            if old_valid:
                os.replace(path, path.with_name(path.name + '.prev'))
                os.replace(checksum, path.with_name(path.name + '.prev.sha256'))
            else:
                # Preserve a verified previous checkpoint when replacing a corrupt latest.
                os.replace(path, path.with_name(path.name + '.corrupt-' + uuid.uuid4().hex))
        os.replace(tmp, path)
        write_text(checksum, digest + '\n')


def load_verified_checkpoint(path: Path, expected_config: str) -> tuple:
    """Use latest or its checksummed previous copy; never resume an unverified checkpoint."""
    import torch
    from .storage import CheckpointIdentityError, load_verified

    def validate(blob: Any) -> None:
        if blob.get('config_digest') != expected_config or blob.get('resume_schema') != 2:
            raise CheckpointIdentityError('config or resume schema mismatch')
        for key in ('model', 'opt', 'step', 'epoch', 'offset', 'rng', 'best_step'):
            if key not in blob:
                raise ValueError(f'missing {key}')
        for key in ('cpu', 'cuda', 'numpy_generator', 'numpy_global', 'python', 'color_generator'):
            if key not in blob['rng']:
                raise ValueError(f'missing RNG state {key}')

    try:
        return load_verified(path, lambda p: torch.load(p, map_location='cpu', weights_only=False), validate)
    except ValueError as error:
        raise DataIntegrityError(str(error)) from error


def load_base(P: Paths, student_id: str, device: Any):
    from . import registry
    registry.require_enabled(student_id)
    st = registry.verify(student_id, P.hf, compute_hash=True)
    if not st.ok:
        raise DataIntegrityError(f'{student_id}: {st.reason}')
    from moge.model.v2 import MoGeModel
    return MoGeModel.from_pretrained(st.path).to(device), st


def load_parent(student: Any, path: Path) -> Dict[str, Any]:
    import torch
    checksum = path.with_name(path.name + '.sha256')
    if not checksum.is_file() or checksum.read_text().strip() != sha256_file(path):
        raise DataIntegrityError(f'parent checkpoint {path} is missing a matching checksum')
    blob = torch.load(path, map_location='cpu', weights_only=False)
    state = blob['model'] if 'model' in blob else blob
    missing, unexpected = student.load_state_dict(state, strict=False)
    foreign = [k for k in missing if not k.startswith('heads.')]
    if unexpected or foreign:
        raise DataIntegrityError(f'parent checkpoint {path} does not match the student: unexpected {unexpected[:3]}, missing {foreign[:3]}')
    return {'path': str(path), 'sha256': sha256_file(path), 'new_heads_initialised': len(missing),
            'parent_config_digest': blob.get('config_digest')}


def set_mixed_precision(student: Any, on: bool) -> None:
    import torch
    if on:
        student.base.enable_mixed_precision(torch.bfloat16)
    else:
        for h in getattr(student.base, '_autocast_handles', []):
            h.remove()
        student.base._autocast_handles = []


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    register_worker_launch()
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=True)
    status_path = run / 'status.json'
    P = Paths()
    try:
        return _run(args, P)
    except BaseException as error:  # noqa: BLE001  every failure becomes a classified exit code + a durable record
        code = classify_exception(error) if isinstance(error, Exception) else EXIT_FAILED
        tb = traceback.format_exc()
        try:
            write_json(run / 'failure.json', {'time': now(), 'type': type(error).__name__, 'message': str(error), 'traceback': tb,
                                             'exit_code': code, 'launch_token': os.environ.get('V4_LAUNCH_TOKEN')})
            st = read_json(status_path, {}) or {}
            write_json(status_path, {**st, 'state': 'waiting_for_gpu' if code == EXIT_GPU_BUSY else 'failed',
                                     'exit_code': code, 'message': str(error)[:500], 'updated': now()})
        except OSError as state_error:
            print(f'could not persist failure state: {state_error}', file=sys.stderr, flush=True)
        print(tb, file=sys.stderr, flush=True)
        return code


def _run(args: argparse.Namespace, P: Paths) -> int:  # noqa: C901  (one linear training procedure)
    import numpy as np
    import torch

    from ..v2.data.dataset import WeightedDistributedSampler, gpu_color_augment
    from ..v3 import budget as v3budget
    from ..v3.data import parse_weights
    from . import gpu, student_data
    from .evaluation import evaluate_sets
    from .gpsd import GPSDEstimator, GPSDStudent, cam_features_batch
    from . import losses as L
    from .teacher import TeacherReader, expected_shards

    run: Path = args.run_dir
    cfg: CandidateConfig = load_frozen(args.config)
    from . import registry
    registry.require_enabled(cfg.model.student)
    if cfg.teacher:
        registry.require_enabled(cfg.teacher)
    errs = problems(cfg)
    if errs:
        raise DataIntegrityError(f'invalid config {cfg.id}: {errs}')
    if cfg.train.steps <= 0:
        raise DataIntegrityError(f'{cfg.id} is an untrained candidate; nothing to train')
    t = cfg.train
    total_steps = args.smoke or t.steps
    status_path, metrics_path = run / 'status.json', run / 'metrics.jsonl'
    ckpt_dir = run / 'ckpt'
    stopper = Stopper(run)
    lock, ginfo = gpu.acquire(P)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.smoke:
        raise RuntimeError('training needs a GPU')
    torch.manual_seed(t.seed)
    np.random.seed(t.seed)
    random.seed(t.seed)

    def status(state: str, **extra: Any) -> None:
        st = read_json(status_path, {}) or {}
        write_json(status_path, {**st, 'state': state, 'config': cfg.id, 'config_digest': cfg.digest(), 'pid': os.getpid(), 'gpu': ginfo,
                                 'updated': now(), **extra})

    def log(kind: str, **row: Any) -> None:
        append_line(metrics_path, json.dumps({'t': time.time(), 'kind': kind, **row}, default=float))

    # ---- model ----
    base, ckpt_status = load_base(P, cfg.model.student, device)
    base.train()
    student = GPSDStudent(base, cfg.model)
    parent = None
    if args.parent_ckpt:
        if not args.parent_digest:
            raise DataIntegrityError('a parent checkpoint requires its frozen configuration digest')
        parent = load_parent(student, args.parent_ckpt)
        if parent['parent_config_digest'] != args.parent_digest:
            raise DataIntegrityError('parent checkpoint does not match the scheduled parent configuration')
    elif args.parent_digest:
        raise DataIntegrityError('parent digest was supplied without a parent checkpoint')
    if args.grad_checkpointing:
        student.base.enable_gradient_checkpointing()
    set_mixed_precision(student, True)
    tr = student.configure_trainable(t)
    params = [p for g in tr['param_groups'] for p in g['params']]
    opt = torch.optim.AdamW(tr['param_groups'], weight_decay=t.weight_decay, betas=(0.9, 0.999))
    for g in opt.param_groups:
        g['base_lr'] = g['lr']

    # ---- data ----
    teacher = None
    if cfg.teacher and args.teacher_cache:
        from ..v3 import data as v3data
        tr_splits, vl_splits, _, _ = v3data.build(P.data, cfg.data.datasets, cfg.data.split_seed, cfg.data.max_val, cfg.data.nyu_guard, 0)
        expected = expected_shards(P, cfg.teacher, tr_splits, vl_splits, cfg.data, args.teacher_shards)
        teacher = TeacherReader(args.teacher_cache, cfg.teacher, list(expected), expected)
    if cfg.teacher and (teacher is None or not any(len(v) for v in teacher.index.values())):
        raise DataIntegrityError(f'{cfg.id} needs the {cfg.teacher} teacher cache at {args.teacher_cache}: build it first')
    ds, train_splits, val_splits, info = student_data.build(P.data, cfg.data, teacher, t.crop)
    weights = parse_weights(cfg.data.datasets)
    sampler = WeightedDistributedSampler(ds, [weights.get(s.name, 1.0) for s in train_splits], 20000, 0, 1, t.seed, domain_balance=True)
    from .datasets import dev_sets as make_dev_sets
    from .evaluation import SELECTION_DOMAINS
    dev_sets = [d for d in make_dev_sets(P.data, cfg.data) if d.score_key in SELECTION_DOMAINS]
    if {d.score_key for d in dev_sets} != set(SELECTION_DOMAINS):
        raise DataIntegrityError(f'development validation lacks selection domains: have {sorted(d.score_key for d in dev_sets)}, need {list(SELECTION_DOMAINS)}')
    micro, accum = t.batch, t.accum
    if args.micro_batch:
        total = t.batch * t.accum
        micro, accum = args.micro_batch, max(1, total // args.micro_batch)
    if args.smoke:
        micro, accum = min(micro, 2), 1

    # ---- resume ----
    step, epoch, offset, best_score, best_step, gpu_seconds, bad_steps = 0, 0, 0, float('inf'), 0, 0.0, 0
    rng = np.random.default_rng(t.seed)
    gen = torch.Generator(device=device if device.type == 'cuda' else 'cpu')
    gen.manual_seed(t.seed * 1000)
    latest = ckpt_dir / 'latest.pt'
    resumed = False
    if (latest.exists() or latest.with_name(latest.name + '.prev').exists()) and not args.smoke:
        blob, resumed_path = load_verified_checkpoint(latest, cfg.digest())
        if parent != blob.get('parent'):
            raise DataIntegrityError('parent checkpoint identity differs from the saved run')
        student.load_state_dict(blob['model'])
        opt.load_state_dict(blob['opt'])
        step, epoch, offset = blob['step'], blob['epoch'], blob['offset']
        best_score, best_step, gpu_seconds, bad_steps = blob['best_score'], blob['best_step'], blob['gpu_seconds'], blob.get('bad_steps', 0)
        torch.set_rng_state(blob['rng']['cpu'])
        if device.type == 'cuda' and blob['rng'].get('cuda') is not None:
            torch.cuda.set_rng_state(blob['rng']['cuda'])
        rng.bit_generator.state = blob['rng']['numpy_generator']
        gen.set_state(blob['rng']['color_generator'])
        np.random.set_state(blob['rng']['numpy_global'])
        random.setstate(blob['rng']['python'])
        parent = blob.get('parent')
        resumed = True
    status('running', step=step, total_steps=total_steps, resumed=resumed, parent=parent, parameters={k: v for k, v in tr.items() if k != 'param_groups'},
           data=info.get('splits') if isinstance(info, dict) else None, teacher=teacher.identity() if teacher else None, git=git_identity(),
           registry_checkpoint=ckpt_status.to_dict(), micro_batch=micro, accum=accum,
           camera_policy={'known_probability': cfg.model.known_camera_prob, 'allowed_quality': ['calibrated', 'exact'],
                          'mixed_batch': 'all cameras unknown when any sample lacks verified calibration',
                          'teacher': 'full-image teacher uses known camera for calibrated/exact datasets; student sees crops and random camera availability'})
    if not resumed:
        log('start', config=cfg.to_dict(), digest=cfg.digest(), parent=parent, micro_batch=micro, accum=accum,
            parameters={k: v for k, v in tr.items() if k != 'param_groups'})
    seg_start = time.time()

    def elapsed_gpu() -> float:
        return gpu_seconds + (time.time() - seg_start)

    def save(tag: str = 'latest', **extra: Any) -> None:
        atomic_save({'model': student.state_dict(), 'opt': opt.state_dict(), 'step': step, 'epoch': epoch, 'offset': offset,
                     'resume_schema': 2, 'best_step': best_step, 'best_score': best_score, 'gpu_seconds': elapsed_gpu(), 'bad_steps': bad_steps, 'config_digest': cfg.digest(),
                     'config': cfg.to_dict(), 'parent': parent, 'time': now(), 'git': git_identity(),
                     'rng': {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state() if device.type == 'cuda' else None,
                             'numpy_generator': rng.bit_generator.state, 'numpy_global': np.random.get_state(),
                             'python': random.getstate(), 'color_generator': gen.get_state()}, **extra},
                    ckpt_dir / f'{tag}.pt', keep_prev=True, quota_root=P.jobs, limit_bytes=int(args.checkpoint_limit_gib * 2**30))

    def save_best(score: float, res: Dict[str, Any]) -> None:
        if args.smoke:
            return
        atomic_save({'model': student.state_dict(), 'config_digest': cfg.digest(), 'config': cfg.to_dict(), 'step': step, 'best_step': step,
                     'optimization_occurred': step > 0, 'checkpoint_role': 'trained_candidate' if step > 0 else 'parent_fallback', 'score': score,
                     'parent': parent, 'time': now()}, ckpt_dir / 'best.pt', quota_root=P.jobs, limit_bytes=int(args.checkpoint_limit_gib * 2**30))
        write_json(ckpt_dir / 'best.json', {'step': step, 'score': score, 'abs_rel_by_domain': res.get('abs_rel_by_domain'),
                                            'config_digest': cfg.digest(), 'sha256': sha256_file(ckpt_dir / 'best.pt'), 'time': now()})

    def validate() -> Dict[str, Any]:
        was = student.training
        set_mixed_precision(student, False)
        student.eval()
        try:
            est = GPSDEstimator(student, device, num_tokens=t.tokens_eval, use_fp16=True)
            res = evaluate_sets(est, dev_sets, 'common', 'unknown', device, max_images=(4 if args.smoke else args.val_images),
                                keep_per_image=False, extra=False, stopper=stopper)
        finally:
            set_mixed_precision(student, True)
            student.train(was)
            student.base.train(was)
        return res

    def batches():
        nonlocal epoch, offset
        while True:
            sampler.set_state(epoch, offset)
            draw_sampler = student_data.SeededDrawSampler(sampler, t.seed, epoch, offset)
            loader = student_data.make_loader(ds, draw_sampler, micro, args.workers, t.seed, epoch)
            for batch in loader:
                offset += micro
                yield batch
            epoch, offset = epoch + 1, 0

    if not resumed and not args.smoke:
        res0 = validate()                                  # step-0 validation: the run's own baseline on the identical images
        if res0.get('aborted'):
            return EXIT_INTERRUPTED
        log('val', step=0, score=float(res0['score']), abs_rel_by_domain=res0.get('abs_rel_by_domain'), gpu_seconds=elapsed_gpu(), initial=True)
        if not math.isfinite(float(res0['score'])):
            raise DataIntegrityError('initial evaluation has incomplete or invalid selection-domain coverage')
        best_score = float(res0['score'])
        save_best(best_score, res0)                        # the initial weights are the first best (a run can never end worse than its start)
    stream = batches()
    student.train()
    last_val_step = step
    final_status, exit_code = 'finished', EXIT_OK
    window: Dict[str, float] = {}
    nwin = 0
    t_log = time.time()
    while step < total_steps:
        if stopper.term:
            final_status, exit_code = 'interrupted', EXIT_INTERRUPTED
            break
        if stopper.reject_requested():
            final_status, exit_code = 'rejected', EXIT_REJECTED
            break
        if args.deadline_ts and time.time() > args.deadline_ts - 120:
            final_status, exit_code = 'budget', EXIT_INTERRUPTED
            break
        factor = v3budget.lr_factor(step, total_steps, t.warmup)
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * factor
        opt.zero_grad(set_to_none=True)
        step_parts: Dict[str, float] = {}
        skipped = False
        known_step = bool(rng.random() < cfg.model.known_camera_prob)
        for _ in range(accum):
            batch = next(stream)
            batch = {k: (v.to(device, non_blocking=True) if hasattr(v, 'to') else v) for k, v in batch.items()}
            rgb = batch['rgb'].float() / 255.0
            if cfg.data.color_aug:
                rgb = gpu_color_augment(rgb, gen)
            B, _, H, W = rgb.shape
            Ks = [tuple(map(float, k)) if ok else None for k, ok in zip(batch['K'].tolist(), batch['k_ok'].tolist())]
            cam, fovs = cam_features_batch(Ks if known_step else [None] * B, H, W, device)
            step_parts['known_camera_fraction'] = step_parts.get('known_camera_fraction', 0.0) + (1.0 if fovs else 0.0) / accum
            tokens = int(rng.integers(t.tokens_train[0], t.tokens_train[1] + 1))
            out = student(rgb, tokens, fov_x=fovs, cam=cam)
            total, parts, bad = L.compute(out, batch, cfg.loss)
            if bad or not bool(torch.isfinite(total)):
                skipped = True
                log('nonfinite', step=step, terms=bad)
                break
            (total / accum).backward()
            for k, v in parts.items():
                step_parts[k] = step_parts.get(k, 0.0) + float(v.detach()) / accum
            last_out = out
            last_batch = batch
        if skipped:
            bad_steps += 1
            opt.zero_grad(set_to_none=True)
            if bad_steps > t.max_bad_steps:
                raise NonFiniteError(f'{bad_steps} non-finite steps (limit {t.max_bad_steps})')
            continue
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, t.clip)) if params else 0.0
        if not math.isfinite(gnorm):
            bad_steps += 1
            opt.zero_grad(set_to_none=True)
            log('nonfinite_grad', step=step)
            if bad_steps > t.max_bad_steps:
                raise NonFiniteError(f'{bad_steps} non-finite steps (limit {t.max_bad_steps})')
            continue
        opt.step()
        step += 1
        for k, v in step_parts.items():
            window[k] = window.get(k, 0.0) + v
        window['grad_norm'] = window.get('grad_norm', 0.0) + gnorm
        window['clipped'] = window.get('clipped', 0.0) + float(gnorm > t.clip)
        nwin += 1
        if step % args.log_every == 0 or step == total_steps:
            row = {k: v / nwin for k, v in window.items()}
            row.update(step=step, lr=opt.param_groups[0]['lr'], gpu_seconds=elapsed_gpu(), step_s=(time.time() - t_log) / max(1, nwin),
                       vram_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0.0, epoch=epoch, bad_steps=bad_steps)
            with torch.no_grad():
                row['delta_global_mean'] = float(last_out['delta_global'].mean())
                row['delta_global_absmax'] = float(last_out['delta_global'].abs().max())
                if last_out.get('gate') is not None:
                    row['gate'] = L.gate_stats(last_out['gate'])
            log('train', **row)
            window, nwin, t_log = {}, 0, time.time()
        if args.diag_every and step % args.diag_every == 0 and not args.smoke:
            with torch.enable_grad():
                batch = last_batch
                out = student(batch['rgb'].float() / 255.0, int(t.tokens_train[0]), fov_x=None)
                _, parts, _ = L.compute(out, batch, cfg.loss)
                gd = L.gradient_diagnostics(parts, cfg.loss, [g['params'][0] for g in tr['param_groups'] if g['params']])
                log('grad_diag', step=step, terms=gd, scale=L.scale_bias_stats(out['delta_global'].detach(), out['log_depth_base'].detach(), batch['gt'], batch['gt_mask']))
                opt.zero_grad(set_to_none=True)
        if step % t.val_every == 0 or step == total_steps:
            res = validate()
            if res.get('aborted'):
                continue
            score = float(res['score'])
            log('val', step=step, score=score, abs_rel_by_domain=res.get('abs_rel_by_domain'), gpu_seconds=elapsed_gpu(), seconds=res.get('seconds'),
                sets={k: {kk: vv for kk, vv in v.items() if kk in ('abs_rel', 'rmse', 'd1', 'scale_bias', 'images', 'pred_valid_fraction')} for k, v in res['sets'].items()})
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_step = step
                save_best(score, res)
            save()
            last_val_step = step
            status('running', step=step, total_steps=total_steps, last_val=score, best=best_score, gpu_seconds=elapsed_gpu())
    # ---- end ----
    if final_status == 'finished' and last_val_step != step:
        final_status, exit_code = 'interrupted', EXIT_INTERRUPTED      # the final validation was aborted: the last weights were never validated
    if step != last_val_step and final_status != 'finished':
        save()
    elif final_status == 'finished':
        save()
    gpu_seconds = elapsed_gpu()
    status(final_status if final_status != 'finished' else 'finished', step=step, best=best_score, gpu_seconds=gpu_seconds, exit_code=exit_code)
    write_json(run / 'result.json', {'status': final_status, 'step': step, 'total_steps': total_steps, 'best_score': best_score,
                                     'best_step': best_step, 'optimization_occurred': step > 0,
                                     'best_role': 'trained_candidate' if best_step > 0 else 'parent_fallback', 'parent': parent, 'gpu_seconds': gpu_seconds,
                                     'config': cfg.id, 'config_digest': cfg.digest(), 'best_checkpoint': str(ckpt_dir / 'best.pt') if (ckpt_dir / 'best.pt').exists() else None,
                                     'resumable': exit_code == EXIT_INTERRUPTED, 'finished_at': now(), 'launch_token': os.environ.get('V4_LAUNCH_TOKEN')})
    if lock is not None:
        lock.release()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
