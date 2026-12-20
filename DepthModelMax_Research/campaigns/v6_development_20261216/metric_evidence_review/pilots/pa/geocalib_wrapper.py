"""GeoCalib (cvg/GeoCalib) runner: LOCAL weights only, weights-only deserialisation, SHA-256 verified, no network access, no GT.

NOT YET EXECUTED. Everything that touches torch/GeoCalib is imported lazily so that this module (and its pure helpers) can be imported and tested without them.
Deployment contract: input = one RGB image (uint8 HxWx3). Output = focal (pixels of THAT image), gravity, uncertainty fields. No intrinsics, no depth.

Why not `geocalib.GeoCalib(weights=<path>)`: the shipped class calls `torch.load` on the file and downloads from GitHub for named weights. Here the checkpoint is
read with `torch.load(..., weights_only=True)` after a SHA-256 check, and injected into the model class, so nothing is unpickled unsafely and nothing is fetched.
If the checkpoint is not loadable weights-only, the run STOPS (the pilot does not fall back to unsafe loading; escalate to the owner).

kornia: GeoCalib imports `kornia` at module import time (geocalib/utils.py). Preferred: kornia==0.8.2 installed with `pip install --target <scratch>/pylibs` (needs
authorisation; see DEPENDENCY_MANIFEST.json). Fallback (deviation, recorded in every output record as `preproc_backend='torchvision_shim'`): a stub `kornia` module so
that the import succeeds, with the preprocessor's `resize_backend='torchvision'`. That path changes resize numerics and must not be used for final numbers.
"""
from __future__ import annotations

import math
import sys
import time
import types
from pathlib import Path

import numpy as np

SEED = 0
EXPECTED = {'pinhole': {'bytes': 116074121, 'sha256': None}, 'distorted': {'bytes': 116143955, 'sha256': None}}   # sha256 recorded at first authorised download


def install_kornia_stub():
    """Deviation path only (see module docstring). Any attempt to USE kornia (rather than import it) raises."""
    if 'kornia' in sys.modules:
        return False
    stub = types.ModuleType('kornia')

    def _no(*a, **k):
        raise RuntimeError('kornia stub: the kornia resize backend was requested; use resize_backend="torchvision" or install kornia==0.8.2')
    stub.geometry = types.SimpleNamespace(transform=types.SimpleNamespace(resize=_no))
    sys.modules['kornia'] = stub
    return True


def verify_weights(path, expected_sha256=None, expected_bytes=None):
    from ..common.records import sha256_file
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if expected_bytes is not None and p.stat().st_size != expected_bytes:
        raise ValueError(f'size {p.stat().st_size} != expected {expected_bytes}')
    s = sha256_file(p)
    if expected_sha256 and s != expected_sha256:
        raise ValueError(f'sha256 {s} != expected {expected_sha256}')
    return s


class GeoCalibRunner:
    def __init__(self, weights_path, source_dir, device='cpu', allow_kornia_stub=False, expected_sha256=None):
        import torch
        self.torch, self.device = torch, torch.device(device)
        self.sha256 = verify_weights(weights_path, expected_sha256)
        if str(source_dir) not in sys.path:
            sys.path.insert(0, str(source_dir))          # vendored clone of cvg/GeoCalib in scratch; NOT pip-installed
        self.preproc_backend = 'kornia'
        try:
            import kornia  # noqa: F401
        except ImportError:
            if not allow_kornia_stub:
                raise ImportError('kornia is required by GeoCalib (see DEPENDENCY_MANIFEST.json); pass allow_kornia_stub=True only for a recorded deviation run')
            install_kornia_stub()
            self.preproc_backend = 'torchvision_shim'
        from geocalib import extractor as EX
        from geocalib.geocalib import GeoCalib as Model
        from geocalib.utils import ImagePreprocessor
        state = torch.load(str(weights_path), map_location='cpu', weights_only=True)          # raises if the file needs arbitrary unpickling -> STOP
        conf = {'resize': 320, 'edge_divisible_by': 32}
        if self.preproc_backend != 'kornia':
            conf['resize_backend'] = 'torchvision'

        class _Local(EX.GeoCalib):
            def __init__(inner):
                torch.nn.Module.__init__(inner)
                inner.model = Model()
                inner.model.flexible_load(state['model'])
                inner.model.eval()
                inner.image_processor = ImagePreprocessor(conf)

        self.net = _Local().to(self.device)

    def calibrate(self, rgb_u8):
        torch = self.torch
        img = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float().div(255.0).to(self.device)
        torch.manual_seed(SEED)                               # GeoCalib draws torch.rand bases (geocalib/modules.py:132): unseeded repeats of one image differ by up to ~1.3 % in f; seeded = reproducible
        t0 = time.perf_counter()
        res = self.net.calibrate(img)
        if self.device.type == 'mps':
            torch.mps.synchronize()
        out = summarize(res, rgb_u8.shape[:2])
        out.update({'forward_s': time.perf_counter() - t0, 'preproc_backend': self.preproc_backend, 'weights_sha256': self.sha256, 'device': str(self.device)})
        return out


def _np(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def roll_pitch_from_down_vector(g):
    """Own definitions (not GeoCalib's): g = unit 'down' direction in the camera frame (x right, y down, z forward).
    pitch_up = asin(-g_z) (positive when the optical axis points above the horizon); roll = atan2(g_x, g_y) (0 for an upright camera)."""
    g = np.asarray(g, float)
    g = g / np.linalg.norm(g)
    return math.asin(max(-1.0, min(1.0, -g[2]))), math.atan2(g[0], g[1])


def summarize(result, hw):
    """Flat JSON-able summary of a GeoCalib result dict (duck-typed). Units of GeoCalib's own roll/pitch/uncertainty fields are NOT assumed: raw values are stored
    next to our own geometry from the gravity vector, and smoke/check_geocalib_conventions must confirm the sign convention against a floor-plane normal."""
    h, w = hw
    cam, grav = result['camera'], result['gravity']
    f = _np(cam.f).reshape(-1)
    fx, fy = float(f[0]), float(f[1] if len(f) > 1 else f[0])
    g_raw = _np(grav.vec3d).reshape(-1)[:3]
    g = -g_raw / np.linalg.norm(g_raw)                         # canonical: unit DOWN vector in a y-down camera. GeoCalib's `vec3d` is the UP direction ((0,-1,0) for a level camera: Gravity.from_rp);
    pitch_up, roll = roll_pitch_from_down_vector(g)             # established empirically by the A3 check (smoke/check_geocalib_conventions) and by GeoCalib's own Gravity.from_rp source
    rec = {'f_px_x': fx, 'f_px_y': fy, 'f_norm': fx / (0.5 * math.hypot(w, h)), 'hw': [int(h), int(w)], 'g_cam': g.tolist(), 'g_raw_geocalib_vec3d': g_raw.tolist(), 'gravity_sign': 'g_cam = -vec3d (GeoCalib vec3d points UP in a y-down camera)', 'pitch_up_rad': pitch_up, 'roll_rad': roll,
           'geocalib_roll_pitch_raw': _np(grav.rp).reshape(-1).tolist() if hasattr(grav, 'rp') else None}
    for k in ('focal_uncertainty',):
        if k in result:
            rec[k] = _np(result[k]).reshape(-1).tolist()
    cov = result.get('covariance')
    if cov is not None:
        rec['covariance_raw'] = {k: _np(v).tolist() for k, v in cov.items()} if isinstance(cov, dict) else _np(cov).tolist()
    return rec
