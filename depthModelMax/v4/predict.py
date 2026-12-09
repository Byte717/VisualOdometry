"""Run the verified A1 export on one JPEG or PNG; depth is planar z in meters."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

from .integrity import export_is_verified, export_file_hash


def validate_export(path: Path) -> dict:
    path = path.resolve(strict=True)
    if not path.is_dir() or not export_is_verified(path):
        raise ValueError(f'not a complete, checksum-verified export: {path}')
    cfg = json.loads((path / 'config.json').read_text())
    spec = cfg.get('gpsd_spec', {})
    if (cfg.get('kind') != 'gpsd' or cfg.get('name') != 'A1' or cfg.get('weights') != 'model.pt'
            or spec.get('student') != 'moge2_vitb_normal' or spec.get('global_calib') is not True
            or spec.get('local') != 'none'):
        raise ValueError('export is not the trained A1 global-calibration MoGe-2 ViT-B model')
    return cfg


def parse_camera(values, width, height):
    if all(x is None for x in values):
        return None
    if any(x is None for x in values):
        raise ValueError('supply all four intrinsics: --fx --fy --cx --cy')
    fx, fy, cx, cy = values
    if not all(math.isfinite(x) for x in values) or fx <= 0 or fy <= 0 or not (0 <= cx <= width and 0 <= cy <= height):
        raise ValueError('intrinsics must be finite; focal lengths positive; principal point inside the image')
    return tuple(values)


def load_export(path: Path, device: str):
    """Load the artifact's own inference.py and dependencies; never substitute a baseline."""
    path = path.resolve(strict=True)
    cfg = validate_export(path)
    for name in ('estimators', 'gpsd_model'):
        if name in sys.modules:
            raise RuntimeError(f'conflicting imported module {name}; use a fresh Python process')
    spec = importlib.util.spec_from_file_location('_v4_a1_export_inference', path / 'inference.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('cannot load exported inference.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path))
    old_bytecode_setting = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # importing the export must not add __pycache__ to it
    try:
        spec.loader.exec_module(module)
        estimator = module.load(device)
    finally:
        sys.dont_write_bytecode = old_bytecode_setting
    if 'moge.model.v3' in sys.modules:
        raise RuntimeError('unexpected MoGe-3 teacher module loaded during A1 inference')
    return estimator, module, cfg


def predict(args):
    from PIL import Image, UnidentifiedImageError
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    image_path = args.image.expanduser().resolve(strict=True)
    model_path = args.model.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if output == model_path or model_path in output.parents:
        raise ValueError('output must not be inside the model export directory')
    if image_path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
        raise ValueError('input must be a JPEG or PNG image')
    try:
        with Image.open(image_path) as im:
            if im.format not in ('JPEG', 'PNG'):
                raise ValueError('image content must be JPEG or PNG')
            width, height = im.size
            im.verify()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f'cannot read image {image_path}: {error}') from error
    camera = parse_camera((args.fx, args.fy, args.cx, args.cy), width, height)
    validate_export(model_path)
    output.mkdir(parents=True, exist_ok=True)
    names = {key: output / f'{image_path.stem}_{suffix}' for key, suffix in {
        'depth_npy': 'depth.npy', 'depth_16bit_png': 'depth_16bit.png',
        'depth_color_png': 'depth_color.png', 'comparison_png': 'comparison.png', 'summary_json': 'summary.json'}.items()}
    if any(p.exists() for p in names.values()):
        raise FileExistsError('one or more output files already exist; choose an empty output directory')
    estimator, exported, cfg = load_export(model_path, args.device)
    image = exported.read_image(image_path)
    if tuple(image.shape) != (height, width, 3):
        raise ValueError(f'export reader returned unexpected image shape {image.shape}')
    dev = estimator.device
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    result = estimator.predict(image, camera)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    seconds = time.perf_counter() - t0
    if 'moge.model.v3' in sys.modules:
        raise RuntimeError('unexpected MoGe-3 teacher module loaded during A1 inference')
    depth = result.depth.detach().float().cpu().numpy()
    valid = result.valid.detach().cpu().numpy()
    if depth.shape != (height, width) or valid.shape != depth.shape or valid.dtype != np.bool_:
        raise ValueError('export returned an invalid depth or mask shape/type')
    if not np.isfinite(depth).all() or np.any(depth[valid] <= 0) or np.any(depth[~valid] != 0):
        raise ValueError('export returned invalid depths or violated its zero-invalid convention')
    values = depth[valid]
    if not values.size:
        raise ValueError('the model returned no valid depth pixels')
    low, high = (float(x) for x in np.percentile(values, [5, 95]))
    if high <= low:
        high = low + max(abs(low) * 1e-6, 1e-6)
    # Zero is reserved for invalid pixels. Values outside the representable range saturate.
    encoded = np.zeros(depth.shape, dtype=np.uint16)
    encoded[valid] = np.clip(np.rint(depth[valid] * 1000), 1, 65535).astype(np.uint16)
    saturated = int(np.count_nonzero(values > 65.535))
    tiny = int(np.count_nonzero(values < 0.001))
    np.save(names['depth_npy'], depth.astype(np.float32, copy=False))
    Image.fromarray(encoded, mode='I;16').save(names['depth_16bit_png'])
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('black')
    shown = np.ma.masked_where(~valid, depth)
    norm = Normalize(vmin=low, vmax=high, clip=True)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    plot = ax.imshow(shown, cmap=cmap, norm=norm)
    ax.axis('off')
    fig.colorbar(plot, ax=ax, label='Predicted depth (m)')
    fig.savefig(names['depth_color_png'], dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    axes[0].imshow(image); axes[0].set_title('Input RGB'); axes[0].axis('off')
    plot = axes[1].imshow(shown, cmap=cmap, norm=norm)
    axes[1].set_title(f'Predicted depth (m)\nDisplay: {low:.3g}–{high:.3g} m')
    axes[1].axis('off')
    fig.colorbar(plot, ax=axes[1], label='Predicted depth (m)')
    fig.savefig(names['comparison_png'], dpi=150)
    plt.close(fig)
    info = {'input_filename': str(image_path), 'original_dimensions': {'width': width, 'height': height},
            'model_identifier': cfg['name'], 'checkpoint': {'path': str(model_path / cfg['weights']),
            'sha256': export_file_hash(model_path / cfg['weights'])}, 'camera_intrinsics_mode': result.meta.get('camera'),
            'intrinsics_pixels': camera, 'prediction_time_seconds': seconds, 'actual_device': str(dev),
            'valid_pixel_count': int(valid.sum()), 'invalid_pixel_count': int((~valid).sum()),
            'min_m': float(values.min()), 'max_m': float(values.max()), 'mean_m': float(values.mean(dtype=np.float64)),
            'median_m': float(np.median(values)), 'p05_m': float(np.percentile(values, 5)), 'p95_m': float(np.percentile(values, 95)),
            'display_range_m': [low, high], 'outputs': {k: str(v) for k, v in names.items()},
            'encoding': {'npy': 'float32 planar z-depth in meters; invalid = 0', 'png16': 'linear millimeters; 0 = invalid; valid rounded and clamped to 1..65535',
                         'png16_saturated_pixels_above_65_535m': saturated, 'png16_valid_pixels_below_1mm': tiny,
                         'color': 'viridis, clipped to the 5th–95th percentiles; black = invalid; display only'},
            'teacher_module_loaded': False, 'note': 'Predictions are estimates, not ground truth.'}
    names['summary_json'].write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    print(json.dumps(info, indent=2, allow_nan=False))


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='complete verified accuracy_A1 export directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    for name in ('fx', 'fy', 'cx', 'cy'):
        p.add_argument('--' + name, type=float)
    args = p.parse_args(argv[1:argc])
    try:
        predict(args)
    except Exception as error:
        print(f'A1 prediction failed: {type(error).__name__}: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
