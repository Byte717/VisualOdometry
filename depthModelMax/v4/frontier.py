"""Run one model on the fixed V4 held-out sets, or render measured result files.

This is deliberately independent of the V4 campaign scheduler and never trains or downloads.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

DOMAINS = ('nyu_test', 'diode_indoor_test', 'diode_outdoor_test')
MODELS = ('a1', 'moge3_vitl', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large', 'da3_metric_large')


def json_safe(value):
    """Unavailable scores (including missing-domain infinity) are JSON null, never fabricated."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def run(args):
    import torch
    from . import bench
    from .common import Paths
    from .datasets import test_sets
    from .evaluation import evaluate_sets, profile_estimator
    from .predict import load_export
    from .integrity import export_file_hash

    if not torch.cuda.is_available():
        raise RuntimeError('a CUDA GPU is required for a comparable frontier measurement')
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('frontier timing requires a CUDA device')
    if args.model not in ('a1', 'moge3_vitl'):
        raise RuntimeError(f'{args.model}: adapter is not validated against its pinned official implementation; see FRONTIER.md')
    data = args.data.expanduser().resolve(strict=True)
    sets = test_sets(data)
    if {s.name for s in sets} != set(DOMAINS):
        raise RuntimeError('all three official NYU and DIODE held-out caches are required')
    if args.model == 'a1':
        if args.export is None:
            raise ValueError('--export is required for A1')
        est, _, cfg = load_export(args.export, str(device))
        identity = {'export': str(args.export.resolve()), 'checkpoint_sha256': export_file_hash(args.export / cfg['weights'])}
        provenance = json.loads((args.export / 'PROVENANCE.json').read_text())
        candidate = provenance.get('training', {}).get('candidate', {})
        train = candidate.get('train', {})
        trainable = None
        if candidate.get('id') == 'A1' and train.get('train_groups') == ['calib'] and train.get('encoder_blocks') == 0:
            trainable = sum(p.numel() for _, p in est.student.groups()['calib'])
    else:
        paths = Paths()
        loaded = bench.load_candidate(paths, args.model, device)
        if not loaded.ok:
            raise RuntimeError(f'cannot load official checkpoint: {loaded.exclusion}')
        est = loaded.estimator
        identity = loaded.status
        trainable = 0  # official checkpoint, without adaptation in this comparison
    output = args.output.expanduser().resolve()
    if args.export is not None:
        export = args.export.expanduser().resolve()
        if output == export or export in output.parents:
            raise ValueError('output cannot be in an export directory')
    if output.exists():
        raise FileExistsError(f'refusing to replace {output}')
    results = {}
    for camera in ('unknown', 'known'):
        for protocol in ('native', 'common'):
            print(f'{args.model}: {camera}, {protocol}', flush=True)
            results[f'{camera}_{protocol}'] = evaluate_sets(est, sets, protocol, camera, device, keep_per_image=True)
    # One fixed input size and camera mode across candidates for a directly comparable timing.
    # The known-camera profile uses a real dataset calibration scaled to the profile size.
    from ..v2.camera import quality_for, scale
    es = sets[0]
    K = es.intrinsics() if quality_for(es.meta) in ('calibrated', 'exact') else None
    h, w = 384, 512
    if K:
        K = scale(K, w / int(es.meta['width']), h / int(es.meta['height']))
    profiles = {'unknown_384x512': profile_estimator(est, (h, w), device, None, warmup=args.warmup, iters=args.iters)}
    if K is not None:
        profiles['known_384x512'] = profile_estimator(est, (h, w), device, K, warmup=args.warmup, iters=args.iters)
    # Inference exports do not preserve requires_grad flags from training. Do not mislabel them.
    payload = {'schema': 1, 'model': args.model, 'checkpoint': identity,
               'hardware': {'gpu': torch.cuda.get_device_name(device), 'device': str(device),
                            'torch': torch.__version__, 'cuda': torch.version.cuda, 'platform': platform.platform()},
               'evaluation': results, 'profiles': profiles,
               'training_costs': {'trainable_parameters': trainable, 'adaptation_gpu_hours': None,
                                  'teacher_inference_gpu_hours': None, 'preprocessing_gpu_hours': None},
               'training_cost_note': 'A1 trainable parameters counted from its recorded calibration-only parameter group; GPU costs require campaign records',
               'note': 'Model-specific internal resolution may differ even for equal input dimensions. FLOPs can omit custom kernels.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + '\n')
    print(f'Wrote {output}')


def render(paths):
    rows = [json.loads(Path(path).read_text()) for path in paths]
    if not rows:
        raise ValueError('supply at least one result JSON')
    result = ['| Model | Camera | Input | Domain | AbsRel | RMSE | δ1 | Aligned AbsRel | Scale bias |',
              '|---|---|---|---|---:|---:|---:|---:|---:|']
    signatures = {}
    for row in rows:
        for mode, run_data in row['evaluation'].items():
            camera, protocol = mode.split('_', 1)
            for domain in DOMAINS:
                data = run_data['sets'].get(domain, {})
                if data.get('status') != 'ok':
                    continue
                sig = json.dumps({k: data.get(k) for k in ('identity', 'depth_range_m', 'eigen_crop', 'expected_ids', 'gt_excluded_ids')}, sort_keys=True)
                key = (mode, domain)
                if key in signatures and signatures[key] != sig:
                    raise ValueError(f'different datasets/masks or image manifests for {mode} {domain}')
                signatures[key] = sig
                fmt = lambda k: f"{data[k]:.4f}" if k in data and math.isfinite(data[k]) else '—'
                result.append(f"| {row['model']} | {camera} | {protocol} | {domain} | {fmt('abs_rel')} | {fmt('rmse')} | {fmt('d1')} | {fmt('aligned_abs_rel')} | {fmt('scale_bias')} |")
    result += ['', '| Model | GPU | Profile | Median ms | Peak GiB | Parameters | Trainable parameters | FLOPs (partial) |',
               '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        for name, profile in row['profiles'].items():
            def val(k):
                v = profile.get(k)
                return '—' if v is None else f'{v:.3f}' if isinstance(v, float) else str(v)
            trainable = row.get('training_costs', {}).get('trainable_parameters')
            result.append(f"| {row['model']} | {row['hardware']['gpu']} | {name} | {val('latency_ms_median')} | {val('peak_vram_gib')} | {val('parameters')} | {trainable if trainable is not None else '—'} | {val('flops_measured')} |")
    return '\n'.join(result)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--export', type=Path)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iters', type=int, default=30)
    t = sub.add_parser('table')
    t.add_argument('results', nargs='+', type=Path)
    args = parser.parse_args(argv[1:argc])
    try:
        if args.command == 'table':
            print(render(args.results))
        else:
            if args.warmup < 1 or args.iters < 1:
                raise ValueError('warmup and iterations must be positive')
            run(args)
    except Exception as error:
        print(f'frontier comparison failed: {type(error).__name__}: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
