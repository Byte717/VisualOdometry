"""Record local throughput, scene-paired learning curves and fixed transfer scores."""

import argparse
import json
import statistics
import time

import numpy as np
import torch

from research_reset.architecture_v1.s10.score import (
    aggregate, cases_for_inference, external_targets, paired_scores, read_predictions, write_csv,
)
from research_reset.architecture_v1.s10.train import (
    SCRATCH as S10_SCRATCH, WEIGHT_SHA, evaluation, mac_memory, manifest, read_arrays, resource_check, write_npz,
)
from research_reset.evaluation.metrics import to_gt_grid
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .data import HERE, SCRATCH

OUT = HERE/'results'
METRICS = ('abs_rel', 'aligned_abs_rel', 'delta1', 'rmse_m', 'aligned_delta1', 'aligned_rmse_m',
           'wide_error', 'wide_order_error', 'edge_f1', 'median_log_scale', 'coverage', 'common_coverage')


def dev_targets():
    return {row['id']: (row, read_arrays(row)[1]) for row in manifest() if row['role'] == 'dev'}


def updates(workspace):
    path = workspace/'updates.jsonl'
    if not path.exists():
        return []
    unique = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        unique[row['step']] = row
    return list(unique.values())


def benchmark():
    data = []
    for path in sorted((SCRATCH/'runs').glob('B11_*')):
        trace = updates(path)
        options = sorted(path.glob('config_*.json'))
        exit_file = SCRATCH/f'{path.name}.exit'
        result = dict(run=path.name, status=int(exit_file.read_text()) if exit_file.exists() else None,
                      updates=len(trace))
        if options:
            cfg = json.loads(options[-1].read_text())['arguments']
            result.update({k: cfg[k] for k in ('accum', 'encoder', 'checkpointing', 'bf16', 'low_tokens')})
        if trace:
            steady = trace[1:] or trace
            first = trace[0]
            result.update(seconds_per_step=statistics.median(r['step_seconds'] for r in steady),
                          seconds_per_image=sum(r['step_seconds'] for r in steady) /
                          sum(len(r['images']) for r in steady),
                          driver_bytes=max(r['driver'] for r in trace),
                          max_rss=max(r['rss'] for r in trace), first_loss=first['loss']['total'],
                          first_grad_norm=first['grad_norm'])
            done_path = path/'done.json'
            if done_path.exists():
                done = json.loads(done_path.read_text())
                result.update(wall_seconds=done['seconds'], swap_change_mib=done['swap_mb']-first['swap_mb'],
                              min_free_pct=min(done['free_pct'], first['free_pct']),
                              invalid_views=len(done['fallbacks']))
        data.append(result)
    write_csv(OUT/'benchmark.csv', data)
    for record in data:
        print(json.dumps(record), flush=True)


def aggregate_macro(rows):
    summaries = list(aggregate(rows))
    for summary in summaries:
        for metric in ('aligned_delta1', 'aligned_rmse_m'):
            values = [r[metric] for r in rows if metric in r
                      and all(summary[k] == r[k] for k in ('run', 'step', 'tokens', 'regime', 'role', 'dataset'))]
            # The cohorts contain exactly one frame per scene.
            summary[metric] = float(np.mean(values)) if values else None
    groups = {}
    for row in summaries:
        groups.setdefault(tuple(row[k] for k in ('run', 'step', 'tokens', 'regime', 'role')), []).append(row)
    for key, group in groups.items():
        if len(group) != 2 or any(row['scored'] != row['frames'] for row in group):
            continue
        result = dict(zip(('run', 'step', 'tokens', 'regime', 'role'), key), dataset='equal_family_mean')
        for metric in METRICS:
            if all(r.get(metric) is not None for r in group):
                result[metric] = np.mean([r[metric] for r in group])
        for metric in ('frames', 'scenes', 'scored', 'pixels', 'gt_pixels'):
            result[metric] = sum(row[metric] for row in group)
        summaries.append(result)
    return summaries


def score(truth, pred, name):
    for key, values in pred.items():
        if set(values) != set(truth):
            raise ValueError(f'{key}: missing={set(truth) - set(values)}, unexpected={set(values) - set(truth)}')
    rows = paired_scores(truth, pred)
    common = {}
    for sid, (_, gt) in truth.items():
        valid = np.isfinite(gt) & (gt > 0)
        for values in pred.values():
            valid &= np.isfinite(values[sid]) & (values[sid] > 0)
        common[sid] = valid
    for row in rows:
        if row['status'] != 'ok':
            continue
        sid = row['id']
        valid = common[sid]
        pred_z = pred[row['run'], row['step'], row['tokens']][sid][valid].astype(np.float64)
        gt_z = truth[sid][1][valid]
        aligned_z = pred_z * np.exp(-row['median_log_scale'])
        row['aligned_rmse_m'] = float(np.sqrt(np.mean((aligned_z - gt_z) ** 2)))
        row['aligned_delta1'] = float(np.mean(abs(np.log(aligned_z / gt_z)) < np.log(1.25)))
    write_csv(OUT/f'{name}_per_scene.csv', rows)
    write_csv(OUT/f'{name}.csv', aggregate_macro(rows))
    return rows


def paired_contrasts(rows, reference, path):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('run', 'step', 'tokens', 'dataset'))
        groups.setdefault(key, {})[row['scene']] = row
    contrasts = []
    for (run, step, tokens, dataset), group in groups.items():
        base = groups.get((*reference, tokens, dataset))
        if base is None or set(base) != set(group) or (run, step) == reference:
            continue
        scenes = sorted(group)
        rng = np.random.default_rng(11117)
        draws = rng.integers(len(scenes), size=(4000, len(scenes)))
        for metric in METRICS:
            if any(group[s].get(metric) is None or base[s].get(metric) is None for s in scenes):
                continue
            diff = np.array([group[s][metric] - base[s][metric] for s in scenes])
            low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
            contrasts.append(dict(run=run, step=step, ref_run=reference[0], ref_step=reference[1],
                                  tokens=tokens, regime='U', dataset=dataset, scenes=len(scenes), metric=metric,
                                  change=float(diff.mean()), low=float(low), high=float(high)))
    if contrasts:
        write_csv(path, contrasts)


def curves(runs, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    pred = {}
    traces = []
    for name in runs:
        directory = SCRATCH/'runs'/name
        for path in sorted(directory.glob('pred_*.npz')):
            pred[name, int(path.stem.split('_')[1]), 1728] = read_predictions(path)
        for row in updates(directory):
            traces.append(dict(run=name, **{k: v for k, v in row.items() if k not in ('loss', 'images')},
                               images=json.dumps(row['images']), **row['loss']))
    stem = 'duration_development' if label == 'duration' else 'development'
    prefix = 'duration_' if label == 'duration' else ''
    rows = score(dev_targets(), pred, stem)
    write_csv(OUT/f'{prefix}updates.csv', traces)
    paired_contrasts(rows, (runs[0], 0), OUT/f'{stem}_vs_initial.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for col, domain in enumerate(('ARKitScenes', 'Argoverse2')):
        axes[0, col].set_title(domain)
        for run in runs:
            subsets = [row for row in aggregate(rows) if row['run'] == run and row['dataset'] == domain]
            subsets.sort(key=lambda r: r['step'])
            for row, metric in enumerate(('abs_rel', 'aligned_abs_rel')):
                axes[row, col].plot([r['step'] for r in subsets], [r[metric] for r in subsets], 'o-', label=run)
                axes[row, col].grid(alpha=.25)
        axes[1, col].set_xlabel('Optimizer updates')
    axes[0, 0].set_ylabel('Raw AbsRel')
    axes[1, 0].set_ylabel('Median-log aligned AbsRel')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('MoGe-2 ViT-L · 1,728 tokens at evaluation · U, paired dev support')
    fig.tight_layout()
    fig.savefig(OUT/f'{prefix}learning_curves.png', dpi=170)
    plt.close(fig)


@torch.no_grad()
def transfer(variants, splits, tokens, historical, label):
    compat.install()
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA:
        raise RuntimeError('Unexpected initial weights')
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    base = {}
    start = time.monotonic()
    initial_swap, _ = mac_memory()
    for split in splits:
        pred = {}
        cases = cases_for_inference(split)
        out = SCRATCH/'evaluations'/label/split
        out.mkdir(parents=True, exist_ok=True)
        for entry in ['untouched'] + variants:
            name, kind = entry.split(':') if ':' in entry else (entry, 'latest')
            step = 0
            if name != 'untouched':
                state = torch.load(SCRATCH/'runs'/name/f'{kind}.pt', map_location='cpu', weights_only=True, mmap=True)
                step = state['step']
                params = dict(model.named_parameters())
                for key, value in state['weights'].items():
                    if key not in base:
                        base[key] = params[key].detach().cpu().clone()
                    params[key].copy_(value)
                updated = list(state['weights'])
                del state
            for n in tokens:
                tmp = out/f'{name}_{kind}_{n}.raw.npz'
                evaluation(model, [example for example, _ in cases], tmp, n, device, None)
                values = read_predictions(tmp)
                for example, shape in cases:
                    x = torch.from_numpy(values[example.id])
                    x, mask = to_gt_grid(x, x > 0, shape)
                    values[example.id] = torch.where(mask, x, 0).numpy()
                tmp.unlink()
                write_npz(out/f'{name}_{kind}_{n}.npz', **values)
                pred[name if kind == 'latest' else f'{name}_{kind}', step, n] = values
                resource_check(start, 1200, device)
                swap, free = mac_memory()
                if free < 20 or swap - initial_swap > 768:
                    raise MemoryError(f'{free}% free and {swap - initial_swap:.1f} MiB swap growth')
                print(f'{split} {name} {step} {n} tokens: {len(values)} frames', flush=True)
            if name != 'untouched':
                for key in updated:
                    params[key].copy_(base[key])
        if historical:
            for run, step in (('O1200', 160), ('O1200', 320), ('O1728', 320)):
                for n in tokens:
                    path = S10_SCRATCH/'evaluation'/split/f'{run}_{step:04}_{n}.npz'
                    pred[f'S10_{run}', step, n] = read_predictions(path)
        name = f'{label}_{split}'
        rows = score(external_targets() if split == 'external' else dev_targets(), pred, name)
        paired_contrasts(rows, ('untouched', 0), OUT/f'{name}_vs_initial.csv')
        if variants:
            first = variants[0].replace(':', '_')
            step = next(step for run, step, _ in pred if run == first)
            paired_contrasts(rows, (first, step), OUT/f'{name}_vs_primary.csv')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('benchmark', 'curves', 'transfer'))
    parser.add_argument('runs', nargs='*')
    parser.add_argument('--split', nargs='+', choices=('dev', 'external'), default=['dev', 'external'])
    parser.add_argument('--tokens', nargs='+', type=int, default=[1728, 3600])
    parser.add_argument('--historical', action='store_true', help='Include same-grid saved Session 10 controls')
    parser.add_argument('--label', default='transfer', choices=('transfer', 'primary_transfer', 'duration', 'selected'))
    args = parser.parse_args(argv[1:])
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == 'benchmark':
        benchmark()
    elif args.stage == 'curves':
        curves(args.runs, args.label)
    else:
        transfer(args.runs, args.split, args.tokens, args.historical, args.label)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
