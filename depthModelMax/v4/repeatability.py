"""Bounded, Linux-only MoGe-3 repeatability diagnostic; never starts a campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import statistics
import sys
from typing import Any, Sequence


def summarize_relative(values: Sequence[float]) -> dict:
    """Describe relative depth differences over one fixed set of valid pixels."""
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('relative differences must be nonempty, finite and nonnegative')
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.99
    low, high = math.floor(position), math.ceil(position)
    percentile = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {'pixels': len(ordered), 'max': ordered[-1], 'median': statistics.median(ordered),
            'mean': statistics.fmean(ordered), 'p99': percentile,
            'fraction_gt_0_2_percent': sum(x > 0.002 for x in ordered) / len(ordered),
            'fraction_gt_1_percent': sum(x > 0.01 for x in ordered) / len(ordered)}


def camera_parameters(camera: str, width: int, intrinsics: Any) -> tuple:
    """Use the same horizontal-FOV conversion as the actual MoGe adapter and preflight."""
    if camera == 'unknown':
        return None, None
    if camera != 'known' or intrinsics is None or len(intrinsics) != 4 or width <= 0:
        raise ValueError('known camera requires four intrinsics and a positive image width')
    K = tuple(float(value) for value in intrinsics)
    if not all(math.isfinite(value) for value in K) or K[0] <= 0 or K[1] <= 0:
        raise ValueError('known camera intrinsics must be finite with positive focal lengths')
    return K, math.degrees(2 * math.atan(width / (2 * K[0])))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0, help='physical GPU index (default: 0)')
    parser.add_argument('--camera', choices=('unknown', 'known'), default='unknown', help='camera mode (default: unknown)')
    args = parser.parse_args(argv[1:argc])
    if sys.platform != 'linux':
        print('This diagnostic runs only on Linux/Lambda; no model or GPU work was started.', file=sys.stderr)
        return 2
    if args.gpu < 0:
        parser.error('--gpu must be nonnegative')
    os.environ.update({'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(args.gpu),
                       'MAX_GPU_IDS': str(args.gpu), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
    os.environ.pop('MAX_GPU_UUIDS', None)
    return run_diagnostic(args.gpu, args.camera)


def run_diagnostic(index: int, camera: str) -> int:
    """Load one verified teacher, then run three official inferences at each of two refinement settings."""
    from . import gpu, scheduler
    from .common import Paths, write_json
    from .launch import bootstrap_lock, lock_is_held
    P = Paths()
    if lock_is_held(bootstrap_lock(P)) or scheduler.supervisor_alive(P):
        raise RuntimeError('V4 startup or campaign is active; do not run this diagnostic alongside it')
    lock, gpu_info = gpu.acquire(P)
    if lock is None:
        raise RuntimeError('no exclusive GPU lock was acquired')
    try:
        import numpy as np
        import torch
        from ..v2.camera import quality_for
        from . import bench, registry
        from .config import DataSpec
        from .datasets import dev_sets
        from .estimators import to_rgb01
        from .preflight import capture_moge_adapter_call

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available in the existing environment')
        sets = dev_sets(P.data, DataSpec())
        es = next((s for s in sets if quality_for(s.meta) in ('calibrated', 'exact') and s.intrinsics() is not None), None)
        if es is None:
            raise RuntimeError('the same calibrated development-image selection used by preflight is unavailable')
        rgb_arr, _ = es.open()
        row = int(es.rows[0])
        image_array = np.asarray(rgb_arr[row])
        image = to_rgb01(image_array, torch.device('cuda:0'))
        intrinsics, fov = camera_parameters(camera, image.shape[-1], es.intrinsics())
        checkpoint = registry.verify('moge3_vitl', P.hf, compute_hash=True)
        if not checkpoint.ok:
            raise RuntimeError(f'MoGe-3 checkpoint verification failed: {checkpoint.reason}')
        loaded = bench.load_candidate(P, 'moge3_vitl', torch.device('cuda:0'))
        if not loaded.ok:
            raise RuntimeError(f'could not load verified MoGe-3: {loaded.exclusion}')
        estimator = loaded.estimator
        model = estimator.model
        if model.training or any(module.training for module in model.modules()):
            raise RuntimeError('the loaded model or a submodule is not in evaluation mode')
        original_kw = dict(estimator.kw)
        if original_kw.get('refine_steps') != 3:
            raise RuntimeError(f'unexpected preflight refinement settings: {original_kw}')

        def rng_state() -> str:
            state = (random.getstate(), np.random.get_state(), torch.get_rng_state().cpu().numpy().tobytes(),
                     torch.cuda.get_rng_state().cpu().numpy().tobytes())
            return hashlib.sha256(pickle.dumps(state, protocol=4)).hexdigest()

        report: dict[str, Any] = {'gpu': gpu_info, 'model': 'moge3_vitl', 'checkpoint_sha256': checkpoint.sha256,
                                  'split': es.name, 'image_row': row,
                                  'image_sha256': hashlib.sha256(image_array.tobytes()).hexdigest(),
                                  'image_shape': list(image_array.shape), 'camera': camera, 'intrinsics': intrinsics, 'fov_x': fov,
                                  'eval_mode': True, 'inference_mode': True, 'dtype': str(model.dtype),
                                  'input_dtype': str(image.dtype), 'base_inference_options': original_kw,
                                  'deterministic_algorithms_enabled': torch.are_deterministic_algorithms_enabled(),
                                  'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
                                  'cudnn_deterministic': torch.backends.cudnn.deterministic,
                                  'cudnn_benchmark': torch.backends.cudnn.benchmark,
                                  'relative_difference_definition': 'absolute depth difference divided by first run depth', 'modes': {}}
        for refinement in (3, 0):
            options = {**original_kw, 'refine_steps': refinement}
            estimator.kw = options
            samples, rng_changes = [], []
            adapter_detail = {}
            effective_tokens = options.get('num_tokens')
            if effective_tokens is None:
                minimum, maximum = model.num_tokens_range
                effective_tokens = int(minimum + (options['resolution_level'] / 9) * (maximum - minimum))
            print(f'Running three official MoGe-3 inferences with refine_steps={refinement}.', flush=True)
            for run in range(3):
                before = rng_state()
                with torch.inference_mode():
                    if not torch.is_inference_mode_enabled():
                        raise RuntimeError('inference mode is not active')
                    if run == 0:
                        pred, call = capture_moge_adapter_call(estimator, image_array, intrinsics)
                        if len(call['args']) != 1 or not torch.equal(call['args'][0], image) or call['kwargs'] != {'fov_x': fov, **options}:
                            raise RuntimeError('adapter input or inference options differ from the official calls')
                        depth, mask = call['depth'], call['mask']
                        valid = torch.isfinite(depth) & (depth > 0)
                        if mask is not None:
                            valid &= mask
                        shape_ok = tuple(pred.depth.shape) == tuple(depth.shape)
                        mask_ok = bool(shape_ok and torch.equal(valid, pred.valid) and valid.any())
                        parity = float(((pred.depth[valid] - depth[valid]).abs() / depth[valid].clamp_min(1e-6)).max()) if mask_ok else None
                        adapter_detail = {'shape_matches': shape_ok, 'mask_matches': mask_ok, 'max_relative_error': parity,
                                          'passed': bool(mask_ok and math.isfinite(parity) and parity <= 0.002)}
                    else:
                        output = model.infer(image, fov_x=fov, **options)
                        depth, mask = output['depth'], output.get('mask')
                        valid = torch.isfinite(depth) & (depth > 0)
                        if mask is not None:
                            valid &= mask
                    samples.append((depth.detach().clone(), valid.detach().clone()))
                rng_changes.append(before != rng_state())
                if model.training or any(module.training for module in model.modules()):
                    raise RuntimeError('model changed out of evaluation mode during diagnostic')
            if any(tuple(depth.shape) != tuple(samples[0][0].shape) for depth, _ in samples):
                raise RuntimeError('official inference output shape changed between runs')
            common = samples[0][1] & samples[1][1] & samples[2][1]
            count = int(common.sum().item())
            if count == 0:
                raise RuntimeError('no pixels are valid across all three official inferences')
            pairs = {}
            for first, second in ((0, 1), (0, 2), (1, 2)):
                a, b = samples[first][0][common], samples[second][0][common]
                relative = ((a - b).abs() / a.clamp_min(1e-6)).float()
                pairs[f'{first + 1}_vs_{second + 1}'] = summarize_relative(relative.cpu().tolist())
            report['modes'][str(refinement)] = {'options': options, 'effective_num_tokens': effective_tokens,
                                                'official_runs': 3, 'adapter': adapter_detail,
                                                'common_valid_pixels': count,
                                                'valid_pixels_each_run': [int(mask.sum().item()) for _, mask in samples],
                                                'mask_differences': [int((samples[0][1] != x[1]).sum().item()) for x in samples[1:]],
                                                'rng_state_changed_during_each_run': rng_changes, 'pairwise': pairs}
            del samples
        estimator.kw = original_kw
        report['interpretation'] = ('A changed RNG state indicates sampling from an observed RNG. An unchanged state does not '
                                    'prove CUDA or third-party kernels are deterministic. No acceptance threshold is inferred here.')
        output = P.state / ('moge3_repeatability_known.json' if camera == 'known' else 'moge3_repeatability.json')
        write_json(output, report)
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        print(f'Diagnostic saved to {output}; no campaign was started.', flush=True)
        return 0 if all(mode['adapter']['passed'] for mode in report['modes'].values()) else 1
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
