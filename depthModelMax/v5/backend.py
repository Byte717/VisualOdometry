"""Device-agnostic helpers for local (CPU / MPS) execution of V5 inference and diagnostics.

CUDA behaviour is unchanged: on a CUDA host `select_device('auto')` returns cuda:0, fp16 autocast stays available and
the timing and memory helpers use the CUDA APIs. Nothing here imports `moge`; `add_pinned_moge` only extends sys.path.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

PINNED_MOGE = {'moge': '74fbce054ebed49800de42d0ad0e83495065719a',
               'utils3d_moge': '62f09d58509485564e24d5d9f6aac9ee9ebc0c37'}


def add_pinned_moge(campaign_root):
    """Make the pinned, source-only MoGe and utils3d_moge copies importable without touching site-packages."""
    third = Path(campaign_root) / 'third_party'
    for sub in ('moge_pinned', 'utils3d_moge_pinned'):
        path = str(third / sub)
        if not (third / sub).is_dir():
            raise FileNotFoundError(f'missing pinned source {path}')
        if path not in sys.path:
            sys.path.insert(0, path)
    return third


def select_device(preference='auto'):
    """cuda:0 > mps > cpu for 'auto'. An explicit unavailable backend raises instead of silently falling back."""
    preference = str(preference)
    if preference == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda:0')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    device = torch.device(preference)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable')
    return device


def autocast_dtype(device, precision='fp32'):
    """fp32 everywhere by default. fp16 only on CUDA (the historical campaign setting); other devices stay fp32."""
    if precision == 'fp32':
        return None
    if precision == 'fp16' and device.type == 'cuda':
        return torch.float16
    if precision == 'bf16' and device.type in ('cuda', 'cpu'):
        return torch.bfloat16
    raise ValueError(f'precision {precision!r} is not supported on {device.type}; use fp32')


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def empty_cache(device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()


def reset_peak(device):
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


def memory_report(device):
    """Bytes. CUDA: allocator peak. MPS: current driver allocation (no peak counter exists). Always: process max RSS."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss = rss if sys.platform == 'darwin' else rss * 1024      # macOS reports bytes, Linux KiB
    report = {'process_max_rss_bytes': int(rss)}
    if device.type == 'cuda':
        report['device_peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated(device))
    elif device.type == 'mps':
        report['mps_current_allocated_bytes'] = int(torch.mps.current_allocated_memory())
        report['mps_driver_allocated_bytes'] = int(torch.mps.driver_allocated_memory())
    return report


@contextlib.contextmanager
def timed(device, sink, key='seconds'):
    synchronize(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        synchronize(device)
        sink[key] = time.perf_counter() - start


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def _blob_parts(blob):
    config = blob.get('moge_model_config') or blob.get('model_config')
    state = blob.get('model') if 'model' in blob else blob.get('student_state')
    if config is None or state is None:
        raise KeyError(f'unrecognised checkpoint layout: {sorted(blob)}')
    return config, state


def load_export(directory, device, verify=True, tokens='common'):
    """Load a self-contained V5/V4 export directory (config.json + model.pt) as an estimator.

    Handles the three archived layouts: V5 exports (`model`, `moge_model_config`), the V4-A1 export (`student_state`,
    `model_config`, `gpsd_spec`) and the unmodified MoGe export (`kind: moge`). Weight-only deserialization
    (`weights_only=True`). The SHA-256 of the weights is checked against `artifact_manifest.json` when present.
    Returns (estimator, sha256)."""
    directory = Path(directory)
    cfg = json.loads((directory / 'config.json').read_text())
    weights = directory / cfg['weights']
    digest = sha256_file(weights) if verify else None
    manifest = directory / 'artifact_manifest.json'
    if verify and manifest.is_file():
        files = json.loads(manifest.read_text()).get('files', {})
        expected = files.get(cfg['weights'])
        if expected and expected != digest:
            raise ValueError(f'{weights}: sha256 {digest} != manifest {expected}')
    blob = torch.load(weights, map_location='cpu', weights_only=True)
    config, state = _blob_parts(blob)
    from moge.model.v2 import MoGeModel
    from .decomposition import StudentEstimator, make_student
    n_tokens = cfg['tokens'][tokens] if 'tokens' in cfg else cfg['num_tokens']
    base = MoGeModel(**config)
    if cfg['kind'] == 'moge':
        base.load_state_dict(state, strict=True)
        return MoGeBare(base.to(device).eval(), device, n_tokens, cfg['name']), digest
    student = make_student(base, cfg.get('spec') or cfg['gpsd_spec'], cfg.get('arm', 'C'))
    student.load_state_dict(state, strict=True)
    student.to(device)
    return StudentEstimator(student, device, n_tokens), digest


def load_pretrained_moge(path, device, tokens=1800, name='moge'):
    """An unmodified MoGe-2 `model.pt` (the pinned registry checkpoint) as a bare estimator."""
    from moge.model.v2 import MoGeModel
    blob = torch.load(path, map_location='cpu', weights_only=True)
    config, state = _blob_parts(blob)
    base = MoGeModel(**config)
    base.load_state_dict(state, strict=True)
    return MoGeBare(base.to(device).eval(), device, tokens, name), sha256_file(path)


class MoGeBare:
    """Unmodified MoGe-2 through `GPSDStudent` with no correction heads, so that base quantities are inspectable."""

    requires_intrinsics = False

    def __init__(self, base, device, tokens, name):
        from types import SimpleNamespace
        from .decomposition import DecomposedStudent, StudentEstimator
        spec = SimpleNamespace(global_calib=False, local='none', hidden=64, max_global_log=0.25, max_local_log=0.035,
                               local_level=2, gate_bias=0.0)
        self.student = DecomposedStudent(base, spec, centered=True, anchored=False)
        self.inner = StudentEstimator(self.student.to(device), device, tokens)
        self.device, self.tokens, self.name = device, tokens, name

    def modules(self):
        return [self.student]

    def __getattr__(self, name):
        return getattr(self.__dict__['inner'], name)

    def predict(self, image, intrinsics=None):
        return self.inner.predict(image, intrinsics)

    def predict_for_evaluation(self, image, intrinsics=None):
        return self.inner.predict_for_evaluation(image, intrinsics)


def environment_report():
    import platform
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(),
            'mps_available': bool(torch.backends.mps.is_available()), 'cuda_available': bool(torch.cuda.is_available()),
            'pid': os.getpid()}
