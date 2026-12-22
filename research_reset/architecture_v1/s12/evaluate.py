"""Freeze development-ranked weights and evaluate independent panels."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.backend import select_device
from research_reset.architecture_v1.s10.score import measure, write_csv
from research_reset.architecture_v1.s10.train import resource_check, write_npz
from research_reset.evaluation.metrics import DEPTH_BINS, to_gt_grid
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .camera import metric_camera_response
from .data import ARMS
from .probe import HERE, SCRATCH, save, scratch_headroom
from .train import STEPS, WEIGHT_SHA, numerical_slot, snapshot

TOKENS = (1728, 3600)
REGIMES = ('U', 'K', 'K_metric')
METRICS = ('abs_rel', 'rmse_m', 'delta1', 'aligned_abs_rel', 'aligned_rmse_m', 'aligned_delta1',
           'edge_f1', 'wide_error', 'wide_order_error', 'coverage', 'common_coverage')


def freeze_selection():
    """Compare the eight fixed development scenes before accessing reserved panels."""
    best = {}
    curve = []
    for arm in ARMS:
        base = SCRATCH / 'runs' / arm
        done = json.loads((base / 'done.json').read_text())
        if done['updates'] != STEPS or done['finished'] is not True:
            raise ValueError(f'Matched arm unfinished: {arm}')
        selected = done['best']
        report = json.loads((base / f'eval_{selected["step"]:04}.json').read_text())
        if report['value'] != selected['value'] or len(report['rows']) != 8:
            raise ValueError(f'Missing or inconsistent development report: {arm}')
        path = base / 'best.pt' if selected['step'] else None
        best[arm] = dict(**selected, overlay=str(path) if path else None,
                         sha256=ma.sha256_file(path) if path else WEIGHT_SHA)
        for step in range(0, STEPS + 1, 64):
            row = json.loads((base / f'eval_{step:04}.json').read_text())
            for sid, scores in row['rows'].items():
                curve.append(dict(arm=arm, step=step, id=sid, role='dev', regime='U',
                                  tokens=1728, support='native', composite=row['value'], **scores))
    candidate = min(ARMS, key=lambda arm: best[arm]['value'])
    result = dict(base_sha256=WEIGHT_SHA, candidate=candidate, control='R50', arms=best,
                  objective='fixed eight-scene development composite, 1728 tokens, U',
                  inference_tokens=list(TOKENS), regimes=list(REGIMES))
    target = HERE / 'selection.json'
    if target.exists() and json.loads(target.read_text()) != result:
        raise ValueError('Session 12 evaluation selection already frozen')
    save(target, result)
    write_csv(HERE / 'development_curves.csv', curve)
    print(json.dumps(result), flush=True)


def panel(role):
    for family, key, plan in (('Booster', 'booster', 'booster_plan.json'),
                              ('SPECTRA', 'spectra_final', 'spectra_frames.json')):
        if role == 'confirm' and family == 'SPECTRA':
            continue
        root = SCRATCH / key
        rows = json.loads((root / 'manifest.json').read_text())
        planned = [r for r in json.loads((HERE / plan).read_text()) if r['role'] == role]
        actual = [r for r in rows['samples'] if r['role'] == role]
        fields = ('scene', 'group') if family == 'Booster' else ('sequence', 'timestamp', 'group')
        actual_keys = [tuple(r[k] for k in fields) for r in actual]
        planned_keys = [tuple(r[k] for k in fields) for r in planned]
        if actual_keys != planned_keys:
            raise ValueError(f'{family} {role} is incomplete or no longer matches the frozen panel')
        route_blocks = (json.loads((HERE / 'spectra_route_blocks.json').read_text())
                        if family == 'SPECTRA' else {})
        for row in actual:
            if family == 'Booster':
                sid = row['scene']
                path = root / 'prepared' / f'{sid}.npz'
            else:
                sid = row['sequence'] + '_' + row['timestamp']
                path = root / 'prepared' / row['sequence'] / (row['timestamp'] + '.npz')
                row = dict(row, group=route_blocks[row['sequence']])
            if ma.sha256_file(path) != row['sha256']:
                raise ValueError(f'Reserved sample digest changed: {path}')
            yield family, sid, row, path


def predict(model, image, k, tokens, target_shape):
    output = ma.decode(model, ma.encode(model, image, tokens))
    points, mask = output['points'].cpu(), output['mask'].cpu()
    scale = output['log_scale'].cpu()
    fov = math.degrees(2 * math.atan(.5 / float(k[0, 0])))
    unknown = ma.recover_depth(points, mask, scale)
    known = ma.recover_depth(points, mask, scale, fov_x=fov)
    depth_u, depth_k = [result['depth'][0].numpy() for result in (unknown, known)]
    valid_u, valid_k = [result['valid'][0].numpy() for result in (unknown, known)]
    if (valid_u & valid_k & np.isfinite(depth_u) & np.isfinite(depth_k) & (depth_u > 0) & (depth_k > 0)).any():
        metric, change = metric_camera_response(depth_u, depth_k, valid_u, valid_k)
    else:
        metric, change = np.zeros_like(depth_u), None
    arrays = {}
    for regime, z, mask in zip(REGIMES, (depth_u, depth_k, metric), (valid_u, valid_k, metric > 0)):
        z = torch.from_numpy(z)
        valid = torch.from_numpy(mask) & torch.isfinite(z) & (z > 0)
        depth, support = to_gt_grid(z, valid, target_shape)
        arrays[regime] = torch.where(support, depth, 0).numpy()
    return arrays, change


def infer(role, selection, cases, output):
    checkpoint = ma.CHECKPOINTS['moge2_vitl']
    if ma.sha256_file(checkpoint) != WEIGHT_SHA:
        raise ValueError('Initial model digest changed')
    compat.install()
    device = select_device('auto')
    if device.type != 'mps':
        raise RuntimeError('Session 12 inference is budgeted for local MPS')
    source = snapshot()
    variants = dict(initial=dict(overlay=None, sha256=WEIGHT_SHA))
    variants.update({arm: selection['arms'][arm] for arm in ('R50', selection['candidate'])})
    for arm, frozen in variants.items():
        records = output / arm
        records.mkdir(exist_ok=True)
        opts = dict(selection=frozen, snapshot_sha256=source['sha256'], role=role, tokens=list(TOKENS),
                    data={sid: row['sha256'] for _, sid, row, _ in cases})
        manifest = records / 'inference.json'
        if manifest.exists() and json.loads(manifest.read_text()) != opts:
            raise ValueError(f'Inference identity changed: {arm}')
        save(manifest, opts)
        expected = [(records / f'{sid}_{tok}.npz', row['sha256'])
                    for _, sid, row, _ in cases for tok in TOKENS]
        pending = set()
        for dest, sample_sha in expected:
            marker = dest.with_suffix('.json')
            if not marker.exists():
                pending.add(dest)
                continue
            previous = json.loads(marker.read_text())
            if previous['sample_sha256'] != sample_sha or previous['prediction_sha256'] != ma.sha256_file(dest):
                raise ValueError(f'Cached inference identity changed: {dest}')
        if not pending:
            continue
        start = time.monotonic()
        with torch.no_grad():
            model, _ = ma.load_moge2('moge2_vitl', str(device))
            if frozen['overlay']:
                overlay = Path(frozen['overlay'])
                if ma.sha256_file(overlay) != frozen['sha256']:
                    raise ValueError(f'Frozen weights digest changed: {overlay}')
                state = torch.load(overlay, weights_only=True, map_location='cpu', mmap=True)
                if not state['weights'] or state['step'] != frozen['step']:
                    raise ValueError(f'Unexpected overlay state: {overlay}')
                load = model.load_state_dict(state['weights'], strict=False)
                if load.unexpected_keys:
                    raise ValueError(f'Unexpected overlay keys: {load.unexpected_keys}')
                del state
            for family, sid, row, path in cases:
                if not any(records / f'{sid}_{tokens}.npz' in pending for tokens in TOKENS):
                    continue
                scratch_headroom(100_000_000)
                with np.load(path, allow_pickle=False) as data:
                    rgb, k = data['rgb'], data['intrinsics']
                h, w = rgb.shape[:2]
                shape = (h, w)
                size = (round(w * 384 / min(h, w)), round(h * 384 / min(h, w)))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                image = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(device).float() / 255.
                for tokens in TOKENS:
                    dest = records / f'{sid}_{tokens}.npz'
                    marker = dest.with_suffix('.json')
                    if dest not in pending:
                        continue
                    fields = dict(family=family, id=sid, tokens=tokens, sample_sha256=row['sha256'],
                                  camera_center=k[:2, 2].tolist())
                    try:
                        pred, change = predict(model, image, k, tokens, shape)
                        fields.update(status='ok', camera_log_response=change)
                    except (ArithmeticError, ValueError) as exc:
                        pred = {name: np.zeros(shape, np.float32) for name in REGIMES}
                        fields.update(status='failed', reason=str(exc))
                    write_npz(dest, **pred)
                    save(marker, dict(fields, prediction_sha256=ma.sha256_file(dest)))
                    print(json.dumps(dict(arm=arm, **fields, **resource_check(start, 1800, device))), flush=True)
            del model
            torch.mps.empty_cache()
    return list(variants)


def score(cases, output, variants):
    scores = []
    ranges = []
    for family, sid, row, path in cases:
        with np.load(path, allow_pickle=False) as arrays:
            labels = {'measured': arrays['z']}
            if family == 'SPECTRA':
                dense = arrays['dense']
                # Filled SPECTRA labels are a separate diagnostic on all valid
                # dense pixels; the primary metric uses direct measurements.
                labels['dense_diagnostic'] = dense
        predictions = {}
        for arm in variants:
            for tokens in TOKENS:
                path = output / arm / f'{sid}_{tokens}.npz'
                with np.load(path, allow_pickle=False) as data:
                    for regime in REGIMES:
                        predictions[arm, tokens, regime] = data[regime]
        masks = {key: np.isfinite(p) & (p > 0) for key, p in predictions.items()}
        joint = np.logical_and.reduce(list(masks.values()))
        for label, gt in labels.items():
            gt_valid = np.isfinite(gt) & (gt > 0)
            n_gt = int(gt_valid.sum())
            common = gt_valid & joint
            for key, depth in predictions.items():
                arm, tokens, regime = key
                native_support = masks[key] & gt_valid
                native = int(native_support.sum())
                for support_name, support in (('paired', common), ('native', native_support)):
                    n = int(support.sum())
                    record = dict(family=family, id=sid, group=row['group'], role=row['role'], label=label, arm=arm,
                                  tokens=tokens, regime=regime, support=support_name, pixels=n, gt_pixels=n_gt,
                                  native_pixels=native, rgb_protocol='common_short_384',
                                  status=('ok' if n >= 10 else
                                          'missing_reference' if n_gt < 10 else 'insufficient_support'),
                                  coverage=native / max(n_gt, 1), common_coverage=int(common.sum()) / max(n_gt, 1))
                    if n >= 10:
                        record.update(measure(depth, gt, support, family == 'Booster' or label == 'dense_diagnostic'))
                        aligned = depth[support].astype(np.float64) * np.exp(-record['median_log_scale'])
                        ref = gt[support]
                        record.update(aligned_rmse_m=float(np.sqrt(np.mean((aligned - ref)**2))),
                                      aligned_delta1=float(np.mean(np.abs(np.log(aligned / ref)) < np.log(1.25))))
                        if support_name == 'paired':
                            result = {key: record[key] for key in
                                      ('family', 'id', 'group', 'role', 'label', 'arm', 'tokens', 'regime', 'support')}
                            ratio = depth[support].astype(np.float64) / ref
                            ratio_aligned = aligned / ref
                            for lo, hi in zip(DEPTH_BINS, DEPTH_BINS[1:]):
                                pick = (ref >= lo) & (ref < hi)
                                count = int(pick.sum())
                                gt_count = int((gt_valid & (gt >= lo) & (gt < hi)).sum())
                                ranges.append(dict(result, min_m=lo, max_m=hi, pixels=count, gt_pixels=gt_count,
                                                   raw_abs_rel=float(np.abs(ratio[pick]-1).mean()) if count else None,
                                                   aligned_abs_rel=float(np.abs(ratio_aligned[pick]-1).mean()) if count else None))
                    scores.append(record)
    write_csv(output / 'per_image.csv', scores)
    if ranges:
        write_csv(output / 'paired_depth_bands.csv', ranges)
    return scores


def summarize(rows, output):
    columns = ('role', 'label', 'support', 'arm', 'tokens', 'regime')
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = tuple(row[col] for col in ('family', *columns))
        families[key][row['group']].append(row)
    aggregate = []
    for key, groups in sorted(families.items()):
        result = dict(zip(('family', *columns), key), groups=len(groups))
        images = [r for frames in groups.values() for r in frames]
        result.update(images=len(images), failures=sum(r['status'] != 'ok' for r in images),
                      missing_references=sum(r['status'] == 'missing_reference' for r in images),
                      pixels=sum(r['pixels'] for r in images), gt_pixels=sum(r['gt_pixels'] for r in images))
        for metric in METRICS:
            kept = []
            for frames in groups.values():
                values = [r[metric] for r in frames if r.get(metric) is not None]
                if values:
                    kept.append(float(np.mean(values)))
            result[metric] = float(np.mean(kept)) if kept else None
            result[metric + '_groups'] = len(kept)
        aggregate.append(result)
    combined = defaultdict(list)
    for row in aggregate:
        combined[tuple(row[key] for key in columns)].append(row)
    for key, cohort in combined.items():
        if len(cohort) != 2:
            continue
        result = dict(zip(columns, key), family='equal_family_mean')
        for metric in METRICS:
            values = [row[metric] for row in cohort]
            result[metric] = float(np.mean(values)) if all(v is not None for v in values) else None
        aggregate.append(result)
    write_csv(output / 'summary.csv', aggregate)


def paired_changes(rows, candidate, output):
    groups = defaultdict(dict)
    for row in rows:
        if row['support'] == 'paired':
            groups[row['family'], row['label'], row['tokens']][row['id'], row['arm'], row['regime']] = row
    records = []
    metrics = ('abs_rel', 'aligned_abs_rel', 'edge_f1', 'rmse_m', 'delta1', 'wide_error')
    for (family, label, tokens), cohort in sorted(groups.items()):
        arms = sorted({r['arm'] for r in cohort.values()})
        ids = sorted({r['id'] for r in cohort.values()})
        comparisons = [((arm, 'K_metric'), (arm, 'K')) for arm in arms]
        comparisons += [((arm, 'K'), (arm, 'U')) for arm in arms]
        comparisons += [((candidate, 'U'), (arm, 'U')) for arm in ('initial', 'R50') if arm != candidate]
        comparisons.append((('R50', 'U'), ('initial', 'U')))
        for (arm_a, mode_a), (arm_b, mode_b) in comparisons:
            for metric in metrics:
                changes = defaultdict(list)
                for sid in ids:
                    a, b = (cohort[sid, arm_a, mode_a], cohort[sid, arm_b, mode_b])
                    if a.get(metric) is not None and b.get(metric) is not None:
                        changes[a['group']].append(a[metric] - b[metric])
                values = np.array([np.mean(v) for v in changes.values()])
                if len(values) >= 6:
                    rng = np.random.default_rng(12017)
                    replicate = rng.choice(values, size=(8192, len(values)), replace=True)
                    low, high = np.quantile(replicate.mean(axis=1), [.025, .975]).tolist()
                else:
                    low, high = None, None
                records.append(dict(family=family, label=label, tokens=tokens, support='paired',
                                    arm=arm_a, regime=mode_a, reference_arm=arm_b, reference_regime=mode_b,
                                    metric=metric, groups=len(values), paired_images=sum(len(v) for v in changes.values()),
                                    delta=float(values.mean()) if len(values) else None, ci025=low, ci975=high))
    write_csv(output / 'paired_changes.csv', records)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'confirm', 'final'))
    parser.add_argument('--wait-for-slot', action='store_true')
    args = parser.parse_args(argv[1:])
    if args.stage == 'freeze':
        freeze_selection()
        return 0
    selection = json.loads((HERE / 'selection.json').read_text())
    if selection['base_sha256'] != WEIGHT_SHA or selection['inference_tokens'] != list(TOKENS):
        raise ValueError('Frozen selection does not match the evaluation protocol')
    output = SCRATCH / 'evaluation' / args.stage
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.wait_for_slot:
        print('Waiting for the shared numerical slot', flush=True)
    with numerical_slot(wait=args.wait_for_slot):
        cases = list(panel(args.stage))
        variants = infer(args.stage, selection, cases, output)
        rows = score(cases, output, variants)
        summarize(rows, output)
        paired_changes(rows, selection['candidate'], output)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
