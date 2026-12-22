"""E015: local photometry and matched spatial-versus-CLS feature restoration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.backend import empty_cache, memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.data import read_rows
from research_reset.architecture_v1.s12.probe import SCRATCH, save
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .replay import BOOTSTRAP_SEED, score_case


HERE = Path(__file__).resolve().parent
TOKENS = 1200
CHECKPOINTS = ('initial', 'R158')
ARMS = ('clean', 'changed', 'cls_restore', 'local_restore', 'shift_control', 'spatial_restore', 'depth_restore')


def appearance(image):
    height, width = image.shape[-2:]
    y = (torch.arange(height, device=image.device) + .5) / height
    x = (torch.arange(width, device=image.device) + .5) / width
    horizontal = .5 + .5 * torch.cos(torch.pi * ((x - .28).abs() / .14).clamp(max=1))
    vertical = .5 + .5 * torch.cos(torch.pi * ((y - .52).abs() / .22).clamp(max=1))
    mask = (vertical[:, None] * horizontal[None, :])[None, None]
    color = image.new_tensor([.60, .82, .98])[None, :, None, None]
    return image.lerp(color * image.pow(1.35), mask), mask


def readout(points, mask, log_scale):
    result = ma.recover_depth(points.cpu(), mask.cpu(), log_scale.cpu())
    depth = torch.where(result['valid'], result['depth'], 0.)[0].numpy()
    gauges = dict(metric_scale=float(log_scale.exp()), focal=float(result['focal']), shift=float(result['shift']))
    return depth, gauges


@torch.inference_mode()
def trial(model, image, gt, camera, case, verify):
    changed, pixel_mask = appearance(image)
    clean, altered = [ma.encode(model, rgb, TOKENS) for rgb in (image, changed)]
    if verify:
        native = ma.decode(model, clean)
        direct = model(image, TOKENS)
        torch.testing.assert_close(native['points'], direct['points'], atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(native['mask'], direct['mask'], atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(native['log_scale'].exp(), direct['metric_scale'])
        del native, direct
    # Match S12: encode the full staged RGB raster and decode on the label grid.
    clean['image_hw'] = altered['image_hw'] = gt.shape
    # MPS area pooling requires divisible grids. Preserve the same pooling geometry on CPU.
    token_mask = F.interpolate(pixel_mask.cpu(), clean['features'].shape[-2:], mode='area').to(image.device)
    diff = clean['features'] - altered['features']
    correction = diff * token_mask
    shifted = correction.roll(clean['base_w'] // 2, dims=-1)
    a, b = (ma.decode(model, enc) for enc in (clean, altered))
    decoded = dict(clean=a, changed=b, cls_restore=dict(b, log_scale=a['log_scale']),
                   spatial_restore=dict(a, log_scale=b['log_scale']))
    for name, adjustment in (('local_restore', correction), ('shift_control', shifted)):
        decoded[name] = ma.decode(model, altered, features=altered['features'] + adjustment)
    predictions, gauges = {}, {}
    for name, raw in decoded.items():
        predictions[name], gauges[name] = readout(raw['points'], raw['mask'], raw['log_scale'])
    anchor, donor = (predictions[k] for k in ('clean', 'changed'))
    weight = F.interpolate(pixel_mask, gt.shape, mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    valid_blend = (anchor > 0) & (donor > 0)
    combined = donor.copy()
    combined[valid_blend] *= np.exp(weight[valid_blend] * np.log(anchor[valid_blend] / donor[valid_blend]))
    predictions['depth_restore'] = combined
    gauges['depth_restore'] = dict(metric_scale=None, focal=None, shift=None)
    common = np.logical_and.reduce([np.isfinite(p) & (p > 0) for p in predictions.values()])
    remote = (np.arange(weight.shape[1]) + .5) / weight.shape[1] >= .55
    regions = dict(core=common & (weight >= .5), remote=common & remote)
    records = []
    for row in score_case(case, gt, camera, predictions, treated=None):
        name = row['arm']
        scores = {}
        for region, support in regions.items():
            error = np.log(predictions[name][support] / anchor[support])
            scores[f'{region}_model_pixels'] = int(support.sum())
            scores[f'{region}_clean_drift'] = float(abs(error).mean()) if error.size else None
            # Remove the median log ratio on the full common model support for a shape-only diagnostic.
            gauge = float(np.median(np.log(predictions[name][common] / anchor[common])))
            scores[f'{region}_aligned_clean_drift'] = float(abs(error - gauge).mean()) if error.size else None
            paired = support & (gt > 0) & np.isfinite(gt)
            scores[f'{region}_gt_pixels'] = int(paired.sum())
            scores[f'{region}_abs_rel'] = float(abs(predictions[name][paired] / gt[paired] - 1).mean()) if paired.any() else None
        records.append(dict(row, **scores, **gauges[name]))
    signal = dict(grid=[clean['base_h'], clean['base_w']], feature_full_norm=float(diff.norm()),
                  local_correction_norm=float(correction.norm()), wrong_location_norm=float(shifted.norm()))
    return records, signal


def load_cases():
    cases = []
    for row, root in read_rows('R50'):
        if row['role'] != 'dev':
            continue
        path = root / f"{row['id']}.npz"
        digest = sha256_file(path)
        if digest != row['staged_sha256']:
            raise ValueError(f'Prepared development frame changed: {path}')
        with np.load(path, allow_pickle=False) as data:
            rgb, target, camera = (data[k] for k in ('rgb', 'z', 'intrinsics'))
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError(f'Unexpected frozen RGB raster at {path}')
        cases.append((row, rgb, target, camera, digest))
    if len(cases) != 8 or len({(r['dataset'], r['scene']) for r, *_ in cases}) != 8:
        raise ValueError('Require the fixed eight distinct S12 development groups')
    return cases


def summarize(rows):
    metrics = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_precision', 'edge_recall', 'edge_f1',
               'signed_jump_mae', 'normal_mae_deg', 'wide_error', 'common_coverage', 'metric_scale',
               'focal', 'shift', 'core_clean_drift', 'remote_clean_drift', 'core_aligned_clean_drift',
               'remote_aligned_clean_drift', 'core_abs_rel', 'remote_abs_rel')
    groups = defaultdict(dict)
    for row in rows:
        groups[row['weight'], row['family'], row['arm']][row['id']] = row
    summary, contrasts = [], []
    for (weight, family, arm), entries in groups.items():
        record = dict(weight=weight, family=family, arm=arm, groups=len(entries),
                      tokens=TOKENS, regime='U', pixels=sum(r['pixels'] for r in entries.values()))
        for metric in metrics:
            values = {sid: row[metric] for sid, row in entries.items() if row.get(metric) is not None}
            if not values:
                continue
            record[metric] = np.mean(list(values.values()))
            for reference in ('changed', 'shift_control'):
                if arm == reference or (reference == 'shift_control' and arm != 'local_restore'):
                    continue
                baseline = groups[weight, family, reference]
                differences = np.array([value - baseline[sid][metric] for sid, value in values.items()
                                        if baseline[sid].get(metric) is not None])
                if differences.size:
                    rng = np.random.default_rng(BOOTSTRAP_SEED)
                    sampled = rng.choice(differences, size=(4000, len(differences)), replace=True).mean(1)
                    lo, hi = np.quantile(sampled, [.025, .975])
                    contrasts.append(dict(weight=weight, family=family, arm=arm, reference=reference,
                                          metric=metric, groups=len(differences),
                                          delta=differences.mean(), low=lo, high=hi))
        summary.append(record)
    return summary, contrasts


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E015'
    if (out / 'done.json').exists():
        raise FileExistsError('E015 is already complete')
    with numerical_slot(wait=False):
        start = time.monotonic()
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        compat.install()
        device = select_device('mps')
        initial_swap, free = mac_memory()
        if device.type != 'mps' or free < 25:
            raise RuntimeError(f'E015 requires MPS and at least 25% free memory: {device}, {free}%')
        anchor_path = SCRATCH / 'runs' / 'R158' / 'latest.pt'
        prior = json.loads((HERE / 'experiments' / 'E006' / 'done.json').read_text())
        weights = {'initial': sha256_file(ma.CHECKPOINTS['moge2_vitl']), 'R158': sha256_file(anchor_path)}
        if weights != {'initial': WEIGHT_SHA, 'R158': prior['anchor_sha256']}:
            raise ValueError('MoGe ViT-L or R158 checkpoint differs from the verified anchors')
        cases = load_cases()
        plan = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(), weights=weights,
                    protocol_sha256=sha256_file(out / 'protocol.md'), torch=str(torch.__version__),
                    tokens=TOKENS, device=str(device), precision='float32',
                    inputs={r['id']: digest for r, _, _, _, digest in cases})
        prior_plan = out / 'plan.json'
        if prior_plan.exists() and json.loads(prior_plan.read_text()) != plan:
            raise ValueError('E015 is already registered with a different source or input identity')
        save(prior_plan, plan)
        all_rows, receipts = [], {}
        for name in CHECKPOINTS:
            model, _ = ma.load_moge2('moge2_vitl', str(device))
            if name == 'R158':
                checkpoint = torch.load(anchor_path, weights_only=True, mmap=True, map_location='cpu')
                if checkpoint['step'] != 384:
                    raise ValueError('Expected R158@384')
                if model.load_state_dict(checkpoint['weights'], strict=False).unexpected_keys:
                    raise ValueError('Unexpected keys from the R158 checkpoint')
                del checkpoint
            for index, (case, rgb, gt, k, digest) in enumerate(cases):
                file = out / f'{name}_{case["id"]}.json'
                if not file.exists():
                    swap, free = mac_memory()
                    if time.monotonic() - start > 450 or free < 25 or swap - initial_swap > 512:
                        raise RuntimeError(f'E015 resource stop: free={free}%, swap_delta={swap-initial_swap} MiB')
                    image = torch.from_numpy(rgb)[None].to(device=device, dtype=torch.float32) / 255.
                    match = dict(panel='s12_development', family=case['dataset'], scene=case['scene'],
                                 id=case['id'], weight=name, tokens=TOKENS, regime='U', role='development')
                    rows, signal = trial(model, image, gt, k, match, verify=(index == 0))
                    save(file, dict(rows=rows, signal=signal, data_sha256=digest, **memory_report(device)))
                    print(f'{name} {case["id"]}: {len(rows)} readouts; {time.monotonic()-start:.1f}s', flush=True)
                data = json.loads(file.read_text())
                if {row['arm'] for row in data['rows']} != set(ARMS) or data['data_sha256'] != digest:
                    raise ValueError(f'Incomplete or mismatched E015 receipt: {file}')
                all_rows.extend(data['rows'])
                receipts[file.name] = sha256_file(file)
            del model
            empty_cache(device)
        if len(all_rows) != len(CHECKPOINTS) * len(ARMS) * len(cases):
            raise ValueError('Incomplete paired E015 results')
        summary, contrasts = summarize(all_rows)
        for name, records in (('per_scene', all_rows), ('summary', summary), ('paired_changes', contrasts)):
            write_csv(out / f'{name}.csv', records)
        save(out / 'done.json', dict(plan, status='complete', receipts=receipts, rows=len(all_rows),
                                     seconds=time.monotonic() - start, **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
