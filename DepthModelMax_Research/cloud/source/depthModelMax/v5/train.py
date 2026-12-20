"""V5 optimizer worker. One independent candidate per assigned GPU."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from ..v4 import gpu
from ..v4.common import (DataIntegrityError, EXIT_GPU_BUSY, EXIT_INTERRUPTED, EXIT_OK, NonFiniteError,
                         append_line, classify_exception, now, read_json, register_worker_launch, sha256_file, write_json)
from ..v4.train import Stopper, atomic_save, load_verified_checkpoint, set_mixed_precision
from .config import CROP, GRAD_CLIP, LEARNING_RATE, WEIGHT_DECAY, Paths, Recipe


def _checkpoint_keys(model, tuning):
    groups = model.groups()
    entries = {'decoder': groups['heads'], 'correction': groups['calib'] + groups['local']}
    if tuning == 'lora':
        entries['lora'] = [(name, p) for name, p in groups['encoder'] if '.qkv.down.' in name or '.qkv.up.' in name]
    else:
        entries['encoder'] = model.encoder_block_params(4)
    if not entries['decoder'] or not entries.get(tuning if tuning == 'lora' else 'encoder'):
        raise RuntimeError('the official model has no matching decoder/backbone parameters')
    return entries


def checkpoint_weights(model, blob, recipe):
    state = model.state_dict()
    keys = {name for group in _checkpoint_keys(model, recipe.tuning).values() for name, _ in group}
    keys.update(name for name, _ in model.named_buffers() if name in state)
    if keys != set(blob['model']):
        raise DataIntegrityError('checkpoint has different adaptation tensors')
    model.load_state_dict({**state, **blob['model']}, strict=True)


def _resume_identity(recipe):
    return {k: v for k, v in recipe.to_dict().items() if k not in ('id', 'steps', 'parent_sha256')}


def train(args, paths, recipe, device, gpu_info, stopper):
    import numpy as np
    import torch
    from ..v4 import student_data
    from ..v4.evaluation import evaluate_set
    from ..v4.gpsd import cam_features_batch
    from ..v3.data import WeightedDistributedSampler, gpu_color_augment
    from . import data, models
    from .config import CONTROLLED_TOKENS, DEV_DOMAINS
    from .decomposition import StudentEstimator, install_lora, make_student, reference_depth, training_loss

    run = args.run_dir
    ckpt = run / 'ckpt'
    metrics = run / 'metrics.jsonl'
    torch.manual_seed(recipe.seed)
    rng = np.random.default_rng(recipe.seed)
    np.random.seed(recipe.seed)
    random.seed(recipe.seed)
    color = torch.Generator(device=device).manual_seed(recipe.seed + 1000)
    torch.set_num_threads(1)
    base, _ = models.load_base(paths, recipe.capacity, device)
    model = make_student(base, asdict(recipe.model), recipe.arm)
    reference = None
    if recipe.anchored:
        reference, _ = models.load_base(paths, recipe.capacity, device)
        reference.requires_grad_(False)
        reference.enable_mixed_precision(torch.bfloat16)
    if recipe.tuning == 'lora':
        install_lora(model)
    for param in model.parameters():
        param.requires_grad_(False)
    groups = _checkpoint_keys(model, recipe.tuning)
    staged = [p for key in ('encoder', 'lora') for _, p in groups.get(key, [])]
    for key in ('decoder', 'correction'):
        for _, param in groups[key]:
            param.requires_grad_(True)
    params = [p for values in groups.values() for _, p in values]
    optimizer = torch.optim.AdamW(
        [{'params': [p for _, p in entries], 'lr': LEARNING_RATE[name], 'name': name}
         for name, entries in groups.items() if entries], weight_decay=WEIGHT_DECAY, foreach=False)
    if args.grad_checkpointing or recipe.capacity == 'vitl':
        model.base.enable_gradient_checkpointing()
    set_mixed_precision(model, True)

    frozen = data.load_frozen(paths, recipe.data_digest)
    teacher = None if args.probe and not data.teacher_complete(paths, frozen) else data.open_teacher(paths, frozen)
    train_set, weights, split_info = data.train_dataset(paths, frozen, teacher, CROP)
    dev_sets = data.eval_sets(paths, frozen, 'dev')
    sampler = WeightedDistributedSampler(train_set, weights, 20000, 0, 1, recipe.seed, domain_balance=True)
    micro = args.micro_batch or recipe.micro_batch
    if micro < 1 or recipe.effective_batch % micro:
        raise ValueError('micro-batch must divide the frozen effective batch')
    accum = recipe.effective_batch // micro
    step = epoch = offset = best_step = bad_steps = bad_streak = stale = images = 0
    best_score = math.inf
    finished_gpu_seconds = 0.
    visited = bytearray(len(train_set))
    draws = [0] * len(train_set.splits)
    teacher_images = 0
    latest = ckpt / 'latest.pt'
    best = ckpt / 'best.pt'
    resumed_from = None
    resumed_parent = False
    train_identity = recipe.identity()
    existing = [p for p in (latest, best) if p.exists() or p.with_name(p.name + '.prev').exists()]
    if existing:
        candidates = []
        failures = []
        for path in existing:
            # Load sequentially so resuming a large model doesn't duplicate optimizer states.
            try:
                state, recovered = load_verified_checkpoint(path, train_identity)
                candidates.append((state['step'], path))
                del state
            except DataIntegrityError as error:
                from ..v4.storage import CheckpointIdentityError
                if isinstance(error.__cause__, CheckpointIdentityError):
                    raise
                failures.append(str(error))
        if not candidates:
            raise DataIntegrityError(f'no verified recovery checkpoint: {failures}')
        _, source = max(candidates, key=lambda item: item[0])
        blob, recovered = load_verified_checkpoint(source, train_identity)
        resumed_from = str(recovered)
    elif args.parent:
        if recipe.parent_sha256 != sha256_file(args.parent):
            raise DataIntegrityError('continuation checkpoint differs from the frozen parent')
        blob, recovered = load_verified_checkpoint(args.parent, args.parent_digest)
        if recovered != args.parent or _resume_identity(Recipe(**blob['config'])) != _resume_identity(recipe):
            raise DataIntegrityError('continuation cannot restore the same training trajectory')
        resumed_from = str(recovered)
        resumed_parent = True
    if resumed_from:
        checkpoint_weights(model, blob, recipe)
        optimizer.load_state_dict(blob['opt'])
        step, epoch, offset = (blob[key] for key in ('step', 'epoch', 'offset'))
        best_score, best_step, stale = blob['best_score'], blob['best_step'], blob['stale']
        images, bad_steps = blob['images'], blob['bad_steps']
        bad_streak = blob.get('bad_streak', 0)
        visited, draws, teacher_images = bytearray(blob['visited']), blob['draws'], blob['teacher_images']
        finished_gpu_seconds = 0. if resumed_parent else blob['gpu_seconds']
        torch.set_rng_state(blob['rng']['cpu'])
        torch.cuda.set_rng_state(blob['rng']['cuda'], device)
        color.set_state(blob['rng']['color_generator'])
        rng.bit_generator.state = blob['rng']['numpy_generator']
        np.random.set_state(blob['rng']['numpy_global'])
        random.setstate(blob['rng']['python'])
        if resumed_parent:
            # The continuation keeps this compatible, validated parent if it never improves.
            best_score, best_step, stale = math.inf, 0, 0
        del blob

    started = time.monotonic()
    def gpu_seconds():
        return finished_gpu_seconds + time.monotonic() - started

    def log(kind, **values):
        row = {'kind': kind, 'step': step, 't': time.time(), 'gpu_seconds': gpu_seconds(), **values}
        append_line(metrics, json.dumps(row, allow_nan=False))
        if kind != 'train' or step % 100 == 0:
            print(json.dumps(row, allow_nan=False), flush=True)

    def save(path, keep_previous):
        persistent = model.state_dict()
        changed = {name for entries in groups.values() for name, _ in entries}
        changed.update(name for name, _ in model.named_buffers() if name in persistent)
        atomic_save({
            'model': {name: persistent[name] for name in sorted(changed)}, 'opt': optimizer.state_dict(),
            'step': step, 'epoch': epoch, 'offset': offset, 'resume_schema': 2, 'config_digest': train_identity,
            'config': recipe.to_dict(), 'best_step': best_step, 'best_score': best_score, 'stale': stale,
            'gpu_seconds': gpu_seconds(), 'bad_steps': bad_steps, 'bad_streak': bad_streak, 'images': images, 'visited': bytes(visited),
            'draws': draws, 'teacher_images': teacher_images,
            'rng': {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device),
                    'color_generator': color.get_state(), 'numpy_generator': rng.bit_generator.state,
                    'numpy_global': np.random.get_state(), 'python': random.getstate()},
        }, path, keep_prev=keep_previous, quota_root=paths.jobs, limit_bytes=args.checkpoint_limit_gib * 2**30)

    def status(phase, **values):
        write_json(run / 'status.json', {'state': phase, 'updated': now(), 'config': recipe.id, 'step': step,
                                        'total_steps': args.probe_steps if args.probe else recipe.steps or None,
                                        'gpu': gpu_info, 'images': images, 'gpu_seconds': gpu_seconds(), **values})

    def validate(initial=False):
        set_mixed_precision(model, False)
        estimator = StudentEstimator(model, device, CONTROLLED_TOKENS)
        try:
            scores = {}
            for eval_set in dev_sets:
                if eval_set.score_key not in DEV_DOMAINS:
                    continue
                result = evaluate_set(estimator, eval_set, 'common', 'unknown', device, extra=False,
                                      max_images=2 if args.probe else 24, keep_per_image=False,
                                      stopper=lambda: stopper() or time.time() >= args.deadline_ts)
                if result.get('status') == 'aborted':
                    return None
                if result['status'] != 'ok':
                    log('val_incomplete', domain=eval_set.name, coverage=result.get('coverage'))
                    return None
                scores[eval_set.score_key] = result['abs_rel']
            if set(scores) != set(DEV_DOMAINS):
                raise DataIntegrityError('validation is missing predefined domains')
            score = math.exp(sum(math.log(max(x, 1e-12)) for x in scores.values()) / len(scores))
            log('val', score=score, abs_rel_by_domain=scores, initial=initial)
            return score
        finally:
            model.train()
            set_mixed_precision(model, True)

    def stream():
        nonlocal epoch, offset
        while True:
            sampler.set_state(epoch, offset)
            within = student_data.SeededDrawSampler(sampler, recipe.seed, epoch, offset)
            loader = student_data.make_loader(train_set, within, micro, args.workers, recipe.seed, epoch)
            for batch in loader:
                offset += micro
                yield batch
            epoch, offset = epoch + 1, 0

    status('running', resumed_from=resumed_from)
    total_params = sum(p.numel() for p in model.parameters())
    trained_params = sum(p.numel() for p in params)
    log('start' if not resumed_from else 'resume', config=recipe.to_dict(), effective_batch=recipe.effective_batch,
        micro_batch=micro, accumulation=accum, total_parameters=total_params, trainable_parameters=trained_params,
        parameter_groups={k: sum(p.numel() for _, p in values) for k, values in groups.items()},
        split_info=split_info, resumed_from=resumed_from, learning_rates=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if args.probe or not resumed_from or resumed_parent:
        baseline = validate(initial=True)
        if baseline is not None and resumed_parent:
            # Revalidate the promoted parent on the identical development probe.
            best_score, best_step = baseline, step
            save(best, True)
    model.train()
    batches = stream()
    guard_seconds = 0 if args.probe else 120
    logging_interval = 25
    step_seconds = []
    peak_vram = torch.cuda.max_memory_allocated(device)
    last_save = time.monotonic()
    last_stage = None
    checked_backbone = False
    result_status = 'finished'
    limit = args.probe_steps if args.probe else recipe.steps
    attempt_step = step
    while not limit or step < limit:
        if stopper():
            result_status = 'interrupted'
            break
        if time.time() >= args.deadline_ts - guard_seconds:
            result_status = 'budget'
            break
        unfreeze = step >= recipe.unfreeze_at
        if last_stage is not unfreeze:
            for param in staged:
                param.requires_grad_(unfreeze)
            last_stage = unfreeze
            log('stage', stage='backbone_and_decoder' if unfreeze else 'decoder', trainable_parameters=sum(
                p.numel() for p in params if p.requires_grad))
        start_step = time.monotonic()
        for group in optimizer.param_groups:
            group_step = max(0, step - recipe.unfreeze_at) if group['name'] in ('encoder', 'lora') else step
            warmup = max(1, recipe.warmup)
            factor = min((group_step + 1) / warmup, math.sqrt(warmup / (group_step + 1)))
            group['lr'] = LEARNING_RATE[group['name']] * factor
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        known = rng.random() < recipe.model.known_camera_prob
        for _ in range(accum):
            batch = next(batches)
            rows, splits = batch.pop('training_index'), batch.pop('dataset')
            for index, split in zip(rows.tolist(), splits.tolist()):
                visited[index] = 1
                draws[split] += 1
            images += len(rows)
            teacher_images += int(batch['teacher_available'].sum())
            cameras = [tuple(map(float, k)) if known and ok else None
                       for k, ok in zip(batch['K'].tolist(), batch['k_ok'].tolist())]
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            rgb = gpu_color_augment(batch['rgb'].float() / 255., color)
            cam, fovs = cam_features_batch(cameras, *rgb.shape[-2:], device)
            anchor = reference_depth(reference, rgb, recipe.tokens, fovs) if reference is not None else None
            out = model(rgb, recipe.tokens, fov_x=fovs, cam=cam)
            loss, terms = training_loss(out, batch, recipe, anchor)
            if not bool(torch.isfinite(loss)):
                break
            (loss / accum).backward()
            for key, value in terms.items():
                losses[key] = losses.get(key, 0.) + float(value.detach()) / accum
            del out, batch, rgb, anchor, terms
        else:
            norm = float(torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP))
            if math.isfinite(norm) and norm > 0:
                if unfreeze and not checked_backbone:
                    norms = [float(p.grad.detach().float().norm()) for p in staged if p.grad is not None]
                    if not norms or not any(n > 0 and math.isfinite(n) for n in norms):
                        raise NonFiniteError('backbone stage did not receive a finite nonzero gradient')
                    log('backbone_gradient', tensors_with_grad=len(norms), max_tensor_norm=max(norms))
                    checked_backbone = True
                optimizer.step()
                bad_streak = 0
                step += 1
                step_seconds.append(time.monotonic() - start_step)
                peak_vram = max(peak_vram, torch.cuda.max_memory_allocated(device))
                if step % logging_interval == 0 or args.probe:
                    log('train', losses=losses, gradient_norm=norm, images=images, teacher_images=teacher_images,
                        learning_rates={g['name']: g['lr'] for g in optimizer.param_groups},
                        step_seconds=step_seconds[-1], peak_vram_gib=peak_vram / 2**30)
                    status('running', best=best_score if math.isfinite(best_score) else None, images_per_second=recipe.effective_batch / step_seconds[-1])
                if step % recipe.validation_steps == 0 or (limit and step == limit):
                    # Release gradients before validation (important on the ViT-L path).
                    optimizer.zero_grad(set_to_none=True)
                    score = validate()
                    if args.probe and score is None:
                        raise RuntimeError('optimizer probe did not complete the planned validation manifest')
                    if score is not None and step > recipe.unfreeze_at:
                        prior = best_score
                        if score < best_score:
                            best_score, best_step = score, step
                            stale = 0 if score < prior * .995 else stale + 1
                            save(best, True)
                        else:
                            stale += 1
                    save(latest, True)
                    last_save = time.monotonic()
                    if not limit and stale >= recipe.plateau_validations:
                        result_status = 'converged'
                        break
                elif time.monotonic() - last_save >= 900:
                    save(latest, True)
                    last_save = time.monotonic()
                continue
        optimizer.zero_grad(set_to_none=True)
        bad_steps += 1
        bad_streak += 1
        log('bad_step', attempts=bad_steps, consecutive=bad_streak)
        if bad_streak > 8:
            raise NonFiniteError('consecutive non-finite or zero-gradient optimizer steps')
    if result_status == 'budget' and step > recipe.unfreeze_at and not best.is_file() and time.time() < args.deadline_ts:
        score = validate()
        if score is not None:
            best_score, best_step = score, step
            save(best, True)
    save(latest, True)
    if args.probe and (step <= attempt_step or not step_seconds):
        raise RuntimeError('GPU probe did not complete its optimizer step')
    coverage = {}
    for i, split in enumerate(train_set.splits):
        start, end = train_set.offsets[i:i + 2]
        coverage[split.name] = {'available': int(end - start), 'unique_seen': sum(visited[start:end]), 'draws': draws[i]}
    result = {'status': result_status, 'step': step, 'best_step': best_step,
              'best_score': best_score if math.isfinite(best_score) else None, 'images': images,
              'teacher_images': teacher_images, 'coverage': coverage, 'effective_batch': recipe.effective_batch,
              'epoch': epoch, 'sampler_offset': offset, 'resumed_from': resumed_from,
              'gpu_seconds': gpu_seconds(), 'average_step_s': float(np.median(step_seconds)) if step_seconds else None,
              'peak_vram_gib': peak_vram / 2**30, 'total_parameters': total_params, 'trainable_parameters': trained_params,
              'latest': str(latest), 'best': str(best) if best.is_file() else None, 'recipe_digest': train_identity}
    status(result_status, **{k: v for k, v in result.items() if k != 'status'})
    return result


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--deadline-ts', type=float, required=True)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--parent-digest')
    parser.add_argument('--checkpoint-limit-gib', type=int, default=120)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--grad-checkpointing', action='store_true')
    parser.add_argument('--micro-batch', type=int)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--probe-steps', type=int, default=2)
    args = parser.parse_args(argv[1:argc])
    if sys.platform != 'linux':
        parser.error('V5 training runs on Linux CUDA only')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get('V4_LAUNCH_TOKEN')
    lock = None
    try:
        register_worker_launch()
        paths = Paths()
        lock, gpu_info = gpu.acquire(paths)
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('V5 training requires a CUDA GPU with BF16 support')
        recipe = Recipe(**read_json(args.config))
        result = train(args, paths, recipe, torch.device('cuda:0'), gpu_info, Stopper(args.run_dir))
        if result['status'] == 'converged':
            result.update(status='finished', termination='development validation plateau')
        write_json(args.run_dir / 'result.json', {**result, 'launch_token': token})
        return EXIT_INTERRUPTED if result['status'] in ('interrupted', 'budget') else EXIT_OK
    except Exception as error:
        code = classify_exception(error)
        traceback.print_exc()
        write_json(args.run_dir / 'failure.json', {'message': str(error), 'exit_code': code, 'launch_token': token})
        write_json(args.run_dir / 'status.json', {'state': 'waiting_for_gpu' if code == EXIT_GPU_BUSY else 'failed',
                                                'message': str(error), 'exit_code': code})
        return code
    finally:
        if lock:
            lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
