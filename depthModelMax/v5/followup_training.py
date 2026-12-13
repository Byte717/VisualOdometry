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


def spec_for(capacity, method):
    return ModelSpec(student=STUDENTS[capacity], global_calib=True, local=RECIPES[method]['local'],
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
    model = make_student(base, spec, 'C' if method == 'scale' else 'G')
    model.base.eval().requires_grad_(False)
    est = StudentEstimator(model, device, CONTROLLED_TOKENS)
    return est, spec, kwargs


def _loss(model, reader, ds, index, known, device):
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
    out = model(image[None], CONTROLLED_TOKENS, fov_x=fovs, cam=features, autocast_dtype=torch.float16)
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
    return metric + .25 * geometry + .05 * out['delta_global'].square().mean()


def train_variant(paths, run, capacity, method, seed, training, development, reference, device,
                  deadline, *, confirm=None, parent=None):
    import random

    import torch

    from .train import atomic_save

    torch.manual_seed(seed)
    est, spec, kwargs = build(paths, capacity, method, device)
    model = est.model
    if method == 'scalar':
        model.heads.requires_grad_(False)
        model.heads.global_calib.out.bias.requires_grad_(True)
    parameters = [p for p in model.heads.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    if any(p.requires_grad for p in model.base.parameters()) or not count:
        raise DataIntegrityError('expected a frozen backbone and trainable corrections')
    optimizer = torch.optim.AdamW(parameters, lr=RECIPES[method]['lr'], weight_decay=.01)
    run.mkdir(parents=True, exist_ok=True)
    best_file = run / 'best.pt'
    step = best_step = total = rejected = unproductive = origin_step = 0
    best = None
    since = time.monotonic()
    latest = run / 'latest.pt'

    def validate(item):
        if item['spec'] != spec or item['seed'] != seed:
            raise DataIntegrityError('continuation differs from its admitted recipe')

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
        model.heads.load_state_dict(item['heads'], strict=True)
        optimizer.load_state_dict(item['optimizer'])
    elif parent:
        item = restore(Path(parent))
        model.heads.load_state_dict(item['heads'], strict=True)
        optimizer.load_state_dict(item['optimizer'])
        step = best_step = origin_step = item['step']
        best = item['validation']
        atomic_save(item, best_file, keep_prev=True)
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
    limit = PILOT_STEPS if parent is None else math.inf
    attempt, batch_attempt = 0, 0
    termination = 'pilot exposure'
    record('start', method=method, seed=seed, trainable_parameters=count, effective_batch=EFFECTIVE_BATCH,
           learning_rate=RECIPES[method]['lr'], max_global_log=spec['max_global_log'], max_local_log=spec['max_local_log'])
    while step < limit and not stop():
        optimizer.zero_grad(set_to_none=True)
        model.heads.train()
        model.base.eval()
        losses = []
        for i in range(EFFECTIVE_BATCH):
            index = (step * EFFECTIVE_BATCH + i) % len(train_sets)
            ds, reader = train_sets[index], buffers[index]
            rng = random.Random(f'{seed}:{step}:{batch_attempt}:{i}')
            row = int(ds.rows[rng.randrange(len(ds.rows))])
            loss = _loss(model, reader, ds, row, rng.random() < .25, device)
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
        if step % VALIDATE_EVERY or stop():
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
        if parent is not None and unproductive >= 3:
            termination = 'development plateau'
            break
    if stop() and termination == 'pilot exposure':
        termination = 'training wall-clock ceiling'
    check = None
    if best is not None and confirm is not None and not stop():
        check_sets, check_reference = confirm
        retained = torch.load(best_file, map_location='cpu', weights_only=True)
        model.heads.load_state_dict(retained['heads'], strict=True)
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
              'termination': termination}
    write_json(run / 'result.json', result)
    return result
