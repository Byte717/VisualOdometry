"""Verify local checkpoint resume and index the completed runs."""

import argparse
import json

import torch

from research_reset.models.moge_adapter import sha256_file
from research_reset.architecture_v1.s10.score import write_csv
from .analyze import OUT, SCRATCH, read_predictions, updates


def atomic_json(path, value):
    pending = path.with_suffix('.part')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def compare_tensors(left, right, report):
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError('Different tensor shape or dtype')
        delta = (left - right).abs()
        report['max_abs_difference'] = max(report['max_abs_difference'], float(delta.max()))
        report['difference_ss'] += float(delta.square().sum())
        report['reference_ss'] += float(right.square().sum())
        report['tensors'] += 1
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError('Different checkpoint entries')
        for key, value in left.items():
            compare_tensors(value, right[key], report)
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise ValueError('Different checkpoint sequence lengths')
        for value, reference in zip(left, right):
            compare_tensors(value, reference, report)
    elif left != right:
        raise ValueError(f'Different optimizer or checkpoint metadata: {left} != {right}')


def compare(left, right, max_abs, max_relative_l2):
    report = dict(tensors=0, max_abs_difference=0., difference_ss=0., reference_ss=0.)
    compare_tensors(left, right, report)
    relative = (report.pop('difference_ss') / max(report.pop('reference_ss'), 1e-30)) ** .5
    report.update(relative_l2=relative, max_abs_allowed=max_abs, relative_l2_allowed=max_relative_l2)
    if not (relative <= max_relative_l2 and report['max_abs_difference'] <= max_abs):
        raise ValueError(f'Checkpoint replay differs beyond FP32 tolerance: {report}')
    return report


def verify_resume(resumed, reference):
    left, right = [
        torch.load(SCRATCH/'runs'/name/'latest.pt', map_location='cpu', weights_only=True, mmap=True)
        for name in (resumed, reference)
    ]
    if left['step'] != right['step'] or len({r['attempt'] for r in updates(SCRATCH/'runs'/resumed)}) != 2:
        raise ValueError('Resume check did not exercise two attempts at the matched endpoint')
    measured = {}
    measured['weights'] = compare(left['weights'], right['weights'], 1e-6, 1e-6)
    left_opt, right_opt = left['optimizer'], right['optimizer']
    compare(left_opt['param_groups'], right_opt['param_groups'], 0., 0.)
    for key, absolute, relative in (('step', 0., 0.), ('exp_avg', 1e-5, 1e-3), ('exp_avg_sq', 1e-7, 1e-3)):
        a = {k: v[key] for k, v in left_opt['state'].items()}
        b = {k: v[key] for k, v in right_opt['state'].items()}
        measured[key] = compare(a, b, absolute, relative)
    preds = [read_predictions(SCRATCH/'runs'/name/f"pred_{left['step']:04}.npz")
             for name in (resumed, reference)]
    for sid, value in preds[0].items():
        if not ((value > 0) == (preds[1][sid] > 0)).all():
            raise ValueError(f'Checkpoint replay changed prediction coverage: {sid}')
    measured['prediction_m'] = compare({k: torch.from_numpy(v) for k, v in preds[0].items()},
                                       {k: torch.from_numpy(v) for k, v in preds[1].items()}, 1e-3, 1e-5)
    report = dict(resumed=resumed, uninterrupted=reference, steps=left['step'], comparisons=measured)
    atomic_json(OUT/'resume_check.json', report)
    print(json.dumps(report), flush=True)


def summarize():
    records = []
    results = []
    for workspace in sorted((SCRATCH/'runs').iterdir()):
        configs = [json.loads(p.read_text()) for p in sorted(workspace.glob('config_*.json'))]
        if not configs:
            continue
        trace = updates(workspace)
        done = workspace/'done.json'
        exit_path = SCRATCH/f'{workspace.name}.exit'
        exit_status = int(exit_path.read_text()) if exit_path.exists() else None
        run = dict(id=workspace.name, configs=configs, done=json.loads(done.read_text()) if done.exists() else None,
                   exit=exit_status, retained={})
        for kind in ('best', 'latest', 'matched'):
            path = workspace/f'{kind}.pt'
            if path.exists():
                state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
                run['retained'][kind] = dict(path=str(path), bytes=path.stat().st_size,
                                             sha256=sha256_file(path), step=state['step'],
                                             trained_parameters=sum(t.numel() for t in state['weights'].values()))
        records.append(run)
        args = configs[-1]['arguments']
        row = dict(run=workspace.name, updates=len(trace), exit=exit_status, bench=args['bench'],
                   planned=args['steps'], accum=args['accum'], encoder=args['encoder'],
                   n_images=sum(len(r['images']) for r in trace), sec_updates=sum(r['step_seconds'] for r in trace))
        if trace:
            row.update(peak_rss_bytes=max(r['rss'] for r in trace), peak_driver_bytes=max(r['driver'] for r in trace),
                       minimum_free_percent=min(r['free_pct'] for r in trace if 'free_pct' in r),
                       sampled_peak_swap_mib=max(r['swap_mb'] for r in trace if 'swap_mb' in r),
                       preprocessing_seconds=sum(r.get('data_seconds', 0.) for r in trace))
        if run['done']:
            row.update(finished=run['done']['finished'], final_attempt_seconds=run['done']['seconds'],
                       dev_best=run['done']['best']['step'] if run['done']['best'] else None)
        results.append(row)
    atomic_json(OUT/'replay.json', records)
    write_csv(OUT/'runs.csv', results)
    print(f'Indexed {len(results)} runs', flush=True)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('verify-resume', 'summarize'))
    parser.add_argument('runs', nargs='*')
    args = parser.parse_args(argv[1:])
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == 'verify-resume':
        verify_resume(*args.runs)
    else:
        summarize()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
