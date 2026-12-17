"""Bounded adaptation of frozen V5 initialization with development-only promotion."""
from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

from ..v4.common import DataIntegrityError, append_line, write_json
from ..v4.storage import load_verified
from ..v4.config import ModelSpec
from .config import CONTROLLED_TOKENS, STUDENTS
from .statistics import paired, score

PILOT_STEPS = 192
VALIDATE_EVERY = 64
CLIP = .5
EFFECTIVE_BATCH = 4
RECIPES = {
    'scalar': {'local': 'none', 'lr': 2e-3},
    'scale': {'local': 'none', 'lr': 3e-5},
    'scale_local': {'local': 'gated', 'lr': 2e-5},
}
ADAPTATION = {
    'decoder': {'local': 'none', 'lr': 1e-5, 'base_lr': 8e-7, 'decoder': True, 'lora': False},
    'lora': {'local': 'none', 'lr': 1e-5, 'base_lr': 4e-6, 'decoder': False, 'lora': True},
    'joint': {'local': 'none', 'lr': 1e-5, 'base_lr': 6e-7, 'decoder': True, 'lora': True},
}


def spec_for(capacity, method):
    return ModelSpec(student=STUDENTS[capacity], global_calib=True, local=(RECIPES | ADAPTATION)[method]['local'],
                     max_global_log=.25, max_local_log=.035)


def qualify(candidate, initialization, *, minimum=.02):
    domains = tuple(initialization)
    baseline, adapted = (score(x, domains) for x in (initialization, candidate))
    if not domains or baseline is None or adapted is None:
        return {'passed': False, 'why': 'missing required coverage'}
    raw = paired(candidate, initialization, domains)
    shape = paired(candidate, initialization, domains, metric='aligned_abs_rel')
    if not raw['ok'] or not shape['ok']:
        return {'passed': False, 'why': 'could not establish paired coverage', 'raw': raw, 'shape': shape}
    changes = {d: candidate[d]['abs_rel'] / initialization[d]['abs_rel'] - 1 for d in domains}
    aligned = {d: candidate[d]['aligned_abs_rel'] / initialization[d]['aligned_abs_rel'] - 1 for d in domains}
    passed = (raw['ok'] and shape['ok'] and raw['point'] <= -minimum and raw['ci95'][1] < 0
              and max(changes.values()) <= .05 and max(aligned.values()) <= .02 and shape['ci95'][1] <= .01)
    return {'passed': passed, 'point': adapted / baseline - 1, 'raw': raw, 'shape': shape,
            'per_domain_raw': changes, 'per_domain_aligned': aligned}


def evaluate(est, cohort, device, stop):
    from . import benchmark

    results = {}
    for ds, identity in cohort:
        if stop():
            raise InterruptedError('phase deadline before completing development validation')
        print(f'Validating {identity["cohort"]}/{ds.name}', flush=True)
        results[ds.name] = benchmark.evaluate(est, ds, 'common', 'unknown', device, stopper=stop,
                                              verified_identity=identity, recovery=True)
    return results


def build(paths, capacity, method, device):
    from .decomposition import StudentEstimator, make_student
    from .models import load_base

    base, kwargs = load_base(paths, capacity, device)
    spec = asdict(spec_for(capacity, method))
    model = make_student(base, spec, 'C' if spec['local'] == 'none' else 'G')
    model.base.eval().requires_grad_(False)
    if method in ADAPTATION:
        recipe = ADAPTATION[method]
        if recipe['lora']:
            from .decomposition import install_lora
            install_lora(model)
        if recipe['decoder']:
            for name, tensor in model.base.named_parameters():
                if name.startswith(('neck.', 'points_head.', 'scale_head.')):
                    tensor.requires_grad_(True)
    est = StudentEstimator(model, device, CONTROLLED_TOKENS)
    return est, spec, kwargs


def _loss(model, reader, ds, index, known, device, anchor_model=None, anchor_weight=0.):
    import torch
    from torch.nn import functional as F

    from ..v4.evaluation import feed_image
    from ..v4.gpsd import cam_features_batch
    from ..v2.metrics import eigen_crop_mask
    from .benchmark import _unpack
    from .config import CONTROLLED_SHORT

    rgb, gt, camera = _unpack(ds, index, reader)
    gt = torch.tensor(gt, device=device, dtype=torch.float32)
    lo, hi = ds.depth_range
    mask = torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
    if ds.eigen_crop:
        mask &= eigen_crop_mask(*gt.shape, device)
    if int(mask.sum()) < 64:
        return None
    image, intrinsics = feed_image(rgb, 'common', camera if known else None, torch.device('cpu'),
                                   short=CONTROLLED_SHORT)
    image = image.to(device)
    features, fovs = cam_features_batch([intrinsics], *image.shape[-2:], device)
    dtype = torch.float16
    if anchor_model is not None:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    out = model(image[None], CONTROLLED_TOKENS, fov_x=fovs, cam=features, autocast_dtype=dtype)
    raw = out['log_depth'].exp()
    valid = out['raw_depth_valid'] & torch.isfinite(raw) & (raw > 0)
    depth = torch.where(valid, raw, 0.)
    if tuple(gt.shape) != tuple(depth.shape[-2:]):
        depth = F.interpolate(depth[:, None], gt.shape, mode='bilinear', align_corners=False)[:, 0]
        valid = F.interpolate(valid[:, None].float(), gt.shape, mode='bilinear', align_corners=False)[:, 0] >= 1 - 1e-6
    if not bool(valid[0][mask].all()):
        return None
    error = depth[0][mask] / gt[mask] - 1.
    metric = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.05)
    # Penalize local drift even where a synthetic teacher would have supervised it.
    geometry = out['local_centered'].abs().mean()
    if anchor_model is not None:
        from ..v4.gpsd import depth_from_output
        from .decomposition import split_target

        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=dtype, enabled=dtype is not None):
            original = anchor_model(image[None], num_tokens=CONTROLLED_TOKENS)
        original_depth = depth_from_output(original, fovs)['depth']
        reference_mask = torch.isfinite(original_depth) & (original_depth > 0) & out['raw_depth_valid']
        if reference_mask.sum() < 64:
            return None
        reference_log = torch.where(reference_mask, original_depth, 1.).log()
        drift = torch.where(reference_mask, out['log_depth'] - reference_log, 0.)
        mean_drift, shape_drift, _ = split_target(drift, reference_mask)
        geometry = geometry + anchor_weight * (4 * shape_drift[reference_mask].abs().mean() + .10 * mean_drift.abs().mean())
    return metric + .25 * geometry + .05 * out['delta_global'].square().mean()


def restore_adaptation(model, method, item):
    model.heads.load_state_dict(item['heads'], strict=True)
    if method in ADAPTATION:
        parameters = dict(model.base.named_parameters())
        expected = {name for name, p in parameters.items() if p.requires_grad}
        saved = item.get('adapted', {})
        if not expected or expected != set(saved):
            raise DataIntegrityError('checkpoint pretrained-weight adaptation differs from the recipe')
        for name in sorted(expected):
            parameters[name].data.copy_(saved[name])


def train_variant(paths, run, capacity, method, seed, training, development, reference, device,
                  deadline, *, confirm=None, parent=None, window=None):
    import random

    import torch

    from .train import atomic_save

    torch.manual_seed(seed)
    est, spec, kwargs = build(paths, capacity, method, device)
    model = est.model
    if method == 'scalar':
        model.heads.requires_grad_(False)
        model.heads.global_calib.out.bias.requires_grad_(True)
    active = dict((n, p) for n, p in model.base.named_parameters() if p.requires_grad)
    head_params = [p for p in model.heads.parameters() if p.requires_grad]
    parameters = head_params + list(active.values())
    base_count = sum(p.numel() for p in active.values())
    count = sum(p.numel() for p in parameters)
    recipe = (RECIPES | ADAPTATION)[method]
    if bool(active) != (method in ADAPTATION) or not count:
        raise DataIntegrityError('trainable model weights differ from the declared recipe')
    rates = [recipe['lr']]
    groups = [{'params': head_params, 'lr': rates[0]}]
    anchor_model = None
    if active:
        from .models import load_base
        rates.append(recipe['base_lr'] * window['rate_factor'])
        groups.append({'params': list(active.values()), 'lr': rates[-1]})
        anchor_model, _ = load_base(paths, capacity, device)
        anchor_model.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(groups, weight_decay=.01)
    run.mkdir(parents=True, exist_ok=True)
    best_file = run / 'best.pt'
    step = best_step = total = rejected = unproductive = origin_step = 0
    best = None
    since = time.monotonic()
    latest = run / 'latest.pt'

    def validate(item):
        if item['spec'] != spec or item['seed'] != seed:
            raise DataIntegrityError('continuation differs from its admitted recipe')
        if window and item.get('method') != method:
            raise DataIntegrityError('continuation changes the pretrained parameters eligible to train')

    def restore(source):
        item, _ = load_verified(source, lambda file: torch.load(file, map_location='cpu', weights_only=True), validate)
        return item

    if latest.is_file() or latest.with_name('latest.pt.prev').is_file():
        item = restore(latest)
        step = item['step']
        origin_step = item.get('origin_step', 0)
        total, rejected = item.get('images_processed', 0), item.get('rejected_images', 0)
        unproductive = item.get('unproductive', 0)
        if best_file.is_file() or best_file.with_name('best.pt.prev').is_file():
            retained = restore(best_file)
            best, best_step = retained['validation'], retained['step']
        restore_adaptation(model, method, item)
        optimizer.load_state_dict(item['optimizer'])
    elif parent:
        item = restore(Path(parent))
        restore_adaptation(model, method, item)
        optimizer.load_state_dict(item['optimizer'])
        step = best_step = origin_step = item['step']
        best = item['validation']
        atomic_save(item, best_file, keep_prev=True)
    elif window and window.get('calibration'):
        calibration = window['calibration']
        from ..v4.common import sha256_file
        if sha256_file(Path(calibration['checkpoint'])) != calibration['sha256']:
            raise DataIntegrityError('calibration initialization changed')
        item = torch.load(calibration['checkpoint'], map_location='cpu', weights_only=True)
        if item['spec'] != spec:
            raise DataIntegrityError('calibration initialization specifies a different head')
        model.heads.load_state_dict(item['heads'], strict=True)
    latest_step = step
    log = run / 'training.jsonl'
    stop = lambda: time.time() >= deadline
    atomic_save_path = run / 'latest.pt'

    def record(kind, **row):
        import json
        values = {'kind': kind, 'step': step, 't': time.time(), **row}
        append_line(log, json.dumps(values, allow_nan=False))
        print(values, flush=True)

    train_sets = [ds for ds, _ in training]
    buffers = [ds.open() for ds in train_sets]
    limit = min(window['steps'] + origin_step, math.inf) if window else PILOT_STEPS if parent is None else math.inf
    interval = window['interval'] if window else VALIDATE_EVERY
    anchor_weight = window['anchor'] if window else 0.
    cutoff = deadline - (120 if window else 0)
    attempt, batch_attempt = 0, 0
    termination = 'pilot exposure'
    record('start', method=method, seed=seed, trainable_parameters=count, effective_batch=EFFECTIVE_BATCH,
           learning_rate=recipe['lr'], base_learning_rate=rates[-1] if active else None,
           pretrained_parameters_updated=base_count, max_global_log=spec['max_global_log'], max_local_log=spec['max_local_log'])
    while step < limit and time.time() < cutoff:
        optimizer.zero_grad(set_to_none=True)
        model.heads.train()
        model.base.eval()
        losses = []
        for i in range(EFFECTIVE_BATCH):
            index = (step * EFFECTIVE_BATCH + i) % len(train_sets)
            ds, reader = train_sets[index], buffers[index]
            rng = random.Random(f'{seed}:{step}:{batch_attempt}:{i}')
            row = int(ds.rows[rng.randrange(len(ds.rows))])
            loss = _loss(model, reader, ds, row, rng.random() < .25, device, anchor_model, anchor_weight)
            total += 1
            if loss is None or not bool(torch.isfinite(loss)):
                rejected += 1
                continue
            (loss / EFFECTIVE_BATCH).backward()
            losses.append(float(loss.detach()))
        attempt += 1
        batch_attempt += 1
        if len(losses) != EFFECTIVE_BATCH:
            if attempt >= 32 and rejected / total > .15:
                termination = 'too many invalid training predictions'
                break
            continue
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, CLIP))
        if not math.isfinite(norm) or norm <= 0:
            termination = 'nonfinite or zero gradient'
            break
        optimizer.step()
        step += 1
        batch_attempt = 0
        if step % 16 == 0:
            record('train', mean_loss=sum(losses) / len(losses), preclip_norm=norm, images=total, rejected=rejected)
        if step % interval or stop():
            continue
        model.heads.eval()
        try:
            val = evaluate(est, development, device, stop)
        except InterruptedError:
            termination = 'training wall-clock ceiling reached during validation'
            break
        verdict = qualify(val, reference)
        record('validation', gate=verdict)
        payload = {'heads': model.heads.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                   'spec': spec, 'seed': seed, 'validation': verdict, 'images_processed': total,
                   'rejected_images': rejected, 'unproductive': unproductive, 'origin_step': origin_step}
        if window:
            payload.update(method=method, adapted={name: p.detach() for name, p in active.items()})
        latest_step = step
        better = verdict['passed'] and (best is None or verdict['point'] < best['point'] - .002)
        if better:
            atomic_save(payload, best_file, keep_prev=True)
            best, best_step, unproductive = verdict, step, 0
            write_json(run / 'best_development.json', val)
        else:
            unproductive += 1
        payload['unproductive'] = unproductive
        atomic_save(payload, atomic_save_path, keep_prev=True)
        if parent is None and unproductive >= 2 and best is None and verdict.get('point', .0) > .03:
            termination = 'early rejection on pilot development'
            break
        if parent is not None and unproductive >= (6 if window else 3):
            termination = 'development plateau'
            break
    if stop() and termination == 'pilot exposure':
        termination = 'training wall-clock ceiling'
    check = None
    if best is not None and confirm is not None and not stop():
        check_sets, check_reference = confirm
        retained = torch.load(best_file, map_location='cpu', weights_only=True)
        restore_adaptation(model, method, retained)
        model.heads.eval()
        try:
            checked = evaluate(est, check_sets, device, stop)
        except InterruptedError:
            check = {'passed': False, 'why': 'deadline interrupted independent confirmation'}
        else:
            write_json(run / 'confirmation.json', checked)
            check = qualify(checked, check_reference, minimum=.01)
    result = {'name': run.name, 'capacity': capacity, 'method': method, 'spec': spec, 'seed': seed, 'step': step,
              'new_optimizer_steps': step - origin_step, 'selected_step': best_step, 'latest_validated_step': latest_step, 'images_processed': total,
              'rejected_images': rejected, 'checkpoint': str(best_file) if best else None,
              'development': best, 'confirmation': check, 'gpu_seconds': time.monotonic() - since,
              'termination': termination, 'pretrained_parameters_updated': base_count, 'window': window}
    write_json(run / 'result.json', result)
    return result
