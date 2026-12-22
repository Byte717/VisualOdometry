"""Score U-regime convergence and family-disjoint transfer on paired support."""

import argparse
from collections import defaultdict
import csv
import json
import time

import numpy as np
import torch

from research_reset.architecture_v1.s9 import external, experiment
from research_reset.evaluation.metrics import to_gt_grid
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .train import (Example, HERE, SCRATCH, WEIGHT_SHA, evaluation, event, manifest,
                    read_arrays, resource_check, trainable, write_npz)
from .supervision import wide_error


def read_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def targets():
    return {row['id']: (row, read_arrays(row)[1]) for row in manifest()}


def external_targets():
    return {sid: (dict(id=sid, role='external', dataset=sid.split('_')[0], scene=sid),
                  external.load_frame(row)[1]) for sid, row in external.scenes().items()}


def cases_for_inference(split):
    from depthModelMax.v4.evaluation import feed_image

    cases = []
    if split == 'external':
        for sid, row in external.scenes().items():
            rgb, gt, camera = external.load_frame(row)
            image, _ = feed_image(rgb, 'common', tuple(camera), torch.device('cpu'), short=384)
            label_grid = torch.empty(image.shape[-2:])
            cases.append((Example(sid, split, None, (image * 255)[None], label_grid, None, None, ()), gt.shape))
    else:
        for row in manifest():
            if row['role'] == 'dev':
                rgb, gt, _, _ = read_arrays(row)
                cases.append((Example(row['id'], split, None, torch.from_numpy(rgb)[None],
                                      torch.from_numpy(gt), None, None, ()), gt.shape))
    return cases


@torch.no_grad()
def infer(variants, resolutions, split):
    compat.install()
    torch.set_num_threads(4)
    start = time.monotonic()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    checkpoint = ma.CHECKPOINTS['moge2_vitl']
    if ma.sha256_file(checkpoint) != WEIGHT_SHA:
        raise ValueError('Unexpected base checkpoint')
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    cases = cases_for_inference(split)
    out = SCRATCH/'evaluation'/split
    out.mkdir(parents=True, exist_ok=True)
    base = {}
    for name, step in variants:
        workspace = SCRATCH/'runs'/name
        cfg = json.loads((workspace/'config.json').read_text())['args']
        updated = trainable(model, cfg['encoder'])
        if step > 0:
            path = workspace/f'weights_{step:04}.pt'
            state = torch.load(path, map_location='cpu', weights_only=True)
            if set(state) != set(updated):
                raise ValueError(f'Checkpoint schema mismatch: {path}')
            for key, value in state.items():
                if key not in base:
                    base[key] = updated[key].detach().cpu().clone()
                updated[key].copy_(value)
        for tokens in resolutions:
            tag = f'{name}_{step:04}_{tokens}'
            intermediate = out/f'{tag}.part.npz'
            evaluation(model, [ex for ex, _ in cases], intermediate, tokens, device, None)
            preds = read_predictions(intermediate)
            values = {}
            for ex, shape in cases:
                p = torch.from_numpy(preds[ex.id])
                p, support = to_gt_grid(p, p > 0, shape)
                values[ex.id] = torch.where(support, p, 0).numpy()
            write_npz(out/f'{tag}.npz', **values)
            intermediate.unlink()
            event('inference', variant=tag, split=split, frames=len(cases), **resource_check(start, 900, device))
        if step > 0:
            for key, value in base.items():
                if key in updated:
                    updated[key].copy_(value)


def measure(p, gt, valid, dense):
    ratio = p[valid].astype(np.float64) / gt[valid]
    log_error = np.log(ratio)
    med = float(np.median(log_error))
    return dict(abs_rel=float(np.abs(ratio - 1).mean()), aligned_abs_rel=float(np.abs(ratio*np.exp(-med) - 1).mean()),
                median_log_scale=med, abs_log_scale=abs(med), delta1=float(np.mean(np.abs(log_error) < np.log(1.25))),
                rmse_m=float(np.sqrt(np.mean((p[valid].astype(np.float64)-gt[valid])**2))),
                edge_f1=experiment.edge_f1(np.where(valid, p, 0), np.where(valid, gt, 0)) if dense else None,
                **wide_error(p, gt, valid))


def paired_scores(truth, predictions):
    result = []
    for sid, (row, gt) in truth.items():
        valid = np.isfinite(gt) & (gt > 0)
        available = {(name, step, tokens): pred[sid] for (name, step, tokens), pred in predictions.items() if sid in pred}
        masks = {key: np.isfinite(pred) & (pred > 0) for key, pred in available.items()}
        common = valid.copy()
        for mask in masks.values():
            common &= mask
        for (name, step, tokens), value in available.items():
            n = int(common.sum())
            n_gt = int(valid.sum())
            native = int((valid & masks[name, step, tokens]).sum())
            record = dict(run=name, step=step, tokens=tokens, regime='U', id=sid, role=row['role'],
                          dataset=row['dataset'], scene=row['scene'], pixels=n, gt_pixels=n_gt,
                          native_pixels=native, coverage=native/max(n_gt, 1), common_coverage=n/max(n_gt, 1),
                          status='ok' if n >= 10 else 'failed_common_support')
            if n >= 10:
                record.update(measure(value, gt, common, row['dataset'] in ('ARKitScenes', 'middlebury')))
            result.append(record)
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    pending = path.with_suffix('.part')
    with pending.open('w', newline='') as file:
        out = csv.DictWriter(file, fields)
        out.writeheader()
        out.writerows(rows)
    pending.replace(path)


def aggregate(rows):
    groups = defaultdict(list)
    keys = ('run', 'step', 'tokens', 'regime', 'role', 'dataset')
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    metrics = ('abs_rel', 'aligned_abs_rel', 'delta1', 'rmse_m', 'abs_log_scale', 'median_log_scale',
               'wide_error', 'wide_order_error', 'edge_f1', 'coverage', 'common_coverage')
    for group, parts in groups.items():
        scenes = defaultdict(list)
        for part in parts:
            scenes[part['scene']].append(part)
        summary = dict(zip(keys, group), frames=len(parts), scenes=len(scenes),
                       scored=sum(p['status'] == 'ok' for p in parts), pixels=sum(p['pixels'] for p in parts),
                       gt_pixels=sum(p['gt_pixels'] for p in parts))
        for metric in metrics:
            values = [[p[metric] for p in s if p.get(metric) is not None] for s in scenes.values()]
            means = [np.mean(v) for v in values if v]
            summary[metric] = np.mean(means) if means else None
        yield summary


def get_run_predictions(runs):
    values = {}
    for name in runs:
        workspace = SCRATCH/'runs'/name
        cfg = json.loads((workspace/'config.json').read_text())['args']
        for path in sorted(workspace.glob('pred_*.npz')):
            values[name, int(path.stem.split('_')[1]), cfg['tokens']] = read_predictions(path)
    return values


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('curve', 'infer', 'paired'))
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--split', choices=('dev', 'external'), default='dev')
    parser.add_argument('--tokens', nargs='+', type=int, default=[1728, 3600])
    parser.add_argument('--output', default=None)
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(4)
    if args.stage == 'infer':
        infer([(name, int(step)) for name, step in (arg.split(':') for arg in args.runs)], args.tokens, args.split)
        return 0
    if args.stage == 'curve':
        truth, pred = targets(), get_run_predictions(args.runs)
    else:
        truth = external_targets() if args.split == 'external' else targets()
        pred = {}
        for arg in args.runs:
            name, step, tokens = arg.split(':')
            path = SCRATCH/'evaluation'/args.split/f'{name}_{int(step):04}_{tokens}.npz'
            pred[name, int(step), int(tokens)] = read_predictions(path)
    rows = paired_scores(truth, pred)
    out = HERE/'results'
    out.mkdir(exist_ok=True)
    label = args.output or ('curve' if args.stage == 'curve' else args.split)
    write_csv(out/f'{label}_per_frame.csv', rows)
    write_csv(out/f'{label}.csv', list(aggregate(rows)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
