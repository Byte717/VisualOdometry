"""Shared test helpers.

Two kinds of tests:
* pure-Python tests (no torch tensors, no data, no model): run anywhere, including the MacBook;
* heavy tests (``lambda_only``): torch tensors, tiny models, synthetic caches, CUDA. They are skipped unless
  V3_LAMBDA_TESTS=1 and the OS is not macOS. ``./scripts/train_v3.sh`` sets the variable on the Lambda workstation.
"""

from __future__ import annotations

import os
import platform
import tempfile
import unittest
from pathlib import Path

HEAVY = os.environ.get('V3_LAMBDA_TESTS') == '1' and platform.system() != 'Darwin'
lambda_only = unittest.skipUnless(HEAVY, 'heavy test: runs on the Lambda workstation (train_v3.sh sets V3_LAMBDA_TESTS=1)')
REPO = Path(__file__).resolve().parents[3]


class TempHome:
    """A throwaway $MAX_HOME (runs, data, state) for tests; restores the environment afterwards."""

    def __enter__(self) -> Path:
        self.tmp = tempfile.TemporaryDirectory()
        self.old = {k: os.environ.get(k) for k in ('MAX_HOME', 'MAX_RUNS', 'MAX_DATA', 'MAX_VENV')}
        home = Path(self.tmp.name)
        os.environ['MAX_HOME'] = str(home)
        for k in ('MAX_RUNS', 'MAX_DATA', 'MAX_VENV'):
            os.environ.pop(k, None)
        (home / 'runs').mkdir()
        return home

    def __exit__(self, *exc) -> None:
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()


def tiny_model_overrides(**extra) -> dict:
    """ModelConfig overrides for CPU-sized unit tests (random 4-block ViT, narrow decoder)."""
    return {'backbone': 'test_tiny', 'pretrained': False, 'width': 32, 'fine_ch': 32, 'heads': 2, 'context_layers': 1,
            'scale_tokens': 4, 'scale_layers': 1, 'surface_tokens': 6, 'surface_layers': 1, 'assign_dim': 16,
            'refine_hidden': 16, 'input_short_side': 70, **extra}


def write_synthetic_cache(root: Path, dataset: str = 'nyu', split: str = 'train', n: int = 12, H: int = 70, W: int = 84,
                          seed: int = 0) -> Path:
    """A V2-format cache (rgb.npy, depth.npy, manifest.jsonl, meta.json, COMPLETE) of tilted-plane rooms. Lambda only."""
    import json

    import numpy as np
    d = Path(root) / dataset / split
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    rgb = np.lib.format.open_memmap(d / 'rgb.npy', 'w+', np.uint8, (n, H, W, 3))
    dep = np.lib.format.open_memmap(d / 'depth.npy', 'w+', np.float16, (n, H, W))
    for i in range(n):
        base = 1.0 + 4.0 * rng.random()
        depth = base * (1.4 - 0.8 * v / H) * (1 + 0.2 * u / W)
        img = (rng.random((H, W, 3)) * 80 + 100 * (depth[..., None] / depth.max())).clip(0, 255)
        rgb[i] = img.astype(np.uint8)
        depth[rng.random((H, W)) < 0.05] = 0          # a few holes, like Kinect
        dep[i] = depth.astype(np.float16)
    del rgb, dep
    rows = [{'index': i, 'scene': f'block{i // 3:03d}', 'source': f'images/{split}/nyu_{i:04d}.png'} for i in range(n)]
    (d / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'meta.json').write_text(json.dumps({'cache_version': 1, 'dataset': dataset, 'split': split, 'count': n,
                                             'height': H, 'width': W, 'domain': 'indoor', 'min_depth': 0.001,
                                             'max_depth': 10.0, 'official_eval': False, 'mean_valid_fraction': 0.95}))
    (d / 'COMPLETE').write_text('1')
    return d
