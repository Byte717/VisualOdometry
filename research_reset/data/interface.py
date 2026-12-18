"""Unified sample interface for monocular metric depth research (research_reset).

Every dataset adapter returns ``DepthSample`` objects.  The interface fixes the physical meaning of the label:

* ``depth`` is metric, in metres, stored as PLANAR depth (distance along the optical axis, "z-depth") unless
  ``depth_type == 'range'`` (Euclidean distance from the camera centre).  ``to_planar`` converts range to planar
  depth with the pinhole model:  z(u, v) = r(u, v) / ||K^-1 [u, v, 1]^T||.
* ``valid`` marks pixels with a trusted label.  Invalid pixels carry 0 in ``depth`` and must never be scored.
* ``K`` is the 3x3 pinhole intrinsic matrix in pixels of THIS array (None if unknown).  Geometric augmentations
  update K so that planar depth at every surviving pixel is physically unchanged:
    - crop by (x0, y0):          cx -= x0, cy -= y0                        depth values unchanged
    - resize by factors (sx,sy): fx *= sx, fy *= sy, cx = (cx + .5) sx - .5, cy likewise   depth values unchanged
    - horizontal flip (width W): cx = (W - 1) - cx                         depth values unchanged
  A crop followed by a resize to the original size is a "zoom": the focal length grows, the depth does not.
  Depth must never be rescaled to mimic a focal change (that would change the scene, not the camera).
* Depth maps are resized with nearest-neighbour sampling of valid pixels only (no interpolation across
  discontinuities, no mixing of valid and invalid pixels).

Provenance fields (``dataset``, ``scene``, ``camera``, ``split``, ``exposure``) are mandatory so that splits can be
grouped by scene/trajectory and every inherited checkpoint's training exposure can be audited.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

DEPTH_TYPES = ('planar', 'range')
GT_SOURCES = ('lidar', 'rgbd', 'laser_scan', 'synthetic', 'sfm_mvs', 'stereo', 'pseudo_label')


@dataclasses.dataclass
class DepthSample:
    rgb: np.ndarray                    # (H, W, 3) uint8
    depth: np.ndarray                  # (H, W) float32 metres (0 where invalid)
    valid: np.ndarray                  # (H, W) bool
    K: Optional[np.ndarray]            # (3, 3) float64 pixels, or None
    depth_type: str = 'planar'
    units: str = 'm'
    dataset: str = ''
    scene: str = ''
    camera: Optional[str] = None
    sample_id: str = ''
    gt_source: str = ''
    gt_max_range_m: Optional[float] = None
    split: str = ''
    exposure: str = ''                 # e.g. 'exposed-diagnostic', 'train', 'fresh-dev'
    meta: Dict = dataclasses.field(default_factory=dict)

    @property
    def hw(self) -> Tuple[int, int]:
        return self.depth.shape[0], self.depth.shape[1]

    def record(self) -> Dict:
        """JSON-serialisable provenance record (no pixel data)."""
        return {'sample_id': self.sample_id, 'dataset': self.dataset, 'scene': self.scene, 'camera': self.camera,
                'hw': list(self.hw), 'K': None if self.K is None else self.K.tolist(), 'depth_type': self.depth_type,
                'units': self.units, 'gt_source': self.gt_source, 'gt_max_range_m': self.gt_max_range_m,
                'split': self.split, 'exposure': self.exposure, 'valid_pixels': int(self.valid.sum()), **self.meta}


def K_from_vector(k: Sequence[float]) -> np.ndarray:
    fx, fy, cx, cy = [float(v) for v in k]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def ray_norms(K: np.ndarray, h: int, w: int) -> np.ndarray:
    """||K^-1 [u, v, 1]|| for every pixel centre (u = column, v = row)."""
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.sqrt(x * x + y * y + 1.0)


def to_planar(s: DepthSample) -> DepthSample:
    if s.depth_type == 'planar':
        return s
    if s.depth_type != 'range':
        raise ValueError(f'unknown depth_type {s.depth_type}')
    if s.K is None:
        raise ValueError('range -> planar conversion needs intrinsics')
    z = np.where(s.valid, s.depth / ray_norms(s.K, *s.hw), 0.0).astype(np.float32)
    return dataclasses.replace(s, depth=z, depth_type='planar')


def to_range(s: DepthSample) -> DepthSample:
    if s.depth_type == 'range':
        return s
    if s.K is None:
        raise ValueError('planar -> range conversion needs intrinsics')
    r = np.where(s.valid, s.depth * ray_norms(s.K, *s.hw), 0.0).astype(np.float32)
    return dataclasses.replace(s, depth=r, depth_type='range')


def crop(s: DepthSample, x0: int, y0: int, w: int, h: int) -> DepthSample:
    H, W = s.hw
    if not (0 <= x0 and 0 <= y0 and x0 + w <= W and y0 + h <= H and w > 0 and h > 0):
        raise ValueError('crop outside image')
    K = None
    if s.K is not None:
        K = s.K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
    sl = (slice(y0, y0 + h), slice(x0, x0 + w))
    return dataclasses.replace(s, rgb=s.rgb[sl].copy(), depth=s.depth[sl].copy(), valid=s.valid[sl].copy(), K=K)


def _resize_rgb(rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    t = F.interpolate(t, (h, w), mode='bilinear', align_corners=False, antialias=True)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def resize(s: DepthSample, h: int, w: int) -> DepthSample:
    """Resize image (bilinear, antialiased) and label (nearest on pixel centres, valid pixels only)."""
    H, W = s.hw
    sx, sy = w / W, h / H
    rows = np.clip(((np.arange(h) + 0.5) / sy - 0.5).round().astype(int), 0, H - 1)
    cols = np.clip(((np.arange(w) + 0.5) / sx - 0.5).round().astype(int), 0, W - 1)
    depth = s.depth[rows][:, cols]
    valid = s.valid[rows][:, cols]
    K = None
    if s.K is not None:
        K = s.K.copy()
        K[0, 0] *= sx
        K[1, 1] *= sy
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return dataclasses.replace(s, rgb=_resize_rgb(s.rgb, h, w), depth=np.where(valid, depth, 0).astype(np.float32),
                               valid=valid, K=K)


def hflip(s: DepthSample) -> DepthSample:
    K = None
    if s.K is not None:
        K = s.K.copy()
        K[0, 2] = (s.hw[1] - 1) - K[0, 2]
    return dataclasses.replace(s, rgb=s.rgb[:, ::-1].copy(), depth=s.depth[:, ::-1].copy(), valid=s.valid[:, ::-1].copy(), K=K)


def zoom(s: DepthSample, factor: float, cx_frac: float = 0.5, cy_frac: float = 0.5) -> DepthSample:
    """Camera zoom by ``factor`` >= 1: crop a window of 1/factor size and resize back. Focal x factor; depth unchanged."""
    H, W = s.hw
    w, h = max(1, int(round(W / factor))), max(1, int(round(H / factor)))
    x0 = int(round((W - w) * cx_frac)); y0 = int(round((H - h) * cy_frac))
    return resize(crop(s, x0, y0, w, h), H, W)


def resize_short_side(s: DepthSample, short: int) -> DepthSample:
    H, W = s.hw
    if H <= W:
        h, w = short, int(round(W * short / H))
    else:
        w, h = short, int(round(H * short / W))
    return resize(s, h, w)


def validate(s: DepthSample) -> List[str]:
    """Returns a list of problems (empty if the sample satisfies the interface contract)."""
    p = []
    H, W = s.hw
    if s.rgb.shape != (H, W, 3) or s.rgb.dtype != np.uint8:
        p.append(f'rgb shape/dtype {s.rgb.shape} {s.rgb.dtype}')
    if s.depth.dtype != np.float32:
        p.append(f'depth dtype {s.depth.dtype}')
    if s.valid.shape != (H, W) or s.valid.dtype != bool:
        p.append('valid mask shape/dtype')
    if not np.isfinite(s.depth[s.valid]).all() or (s.depth[s.valid] <= 0).any():
        p.append('non-finite or non-positive depth at valid pixels')
    if (s.depth[~s.valid] != 0).any():
        p.append('invalid pixels must carry 0')
    if s.depth_type not in DEPTH_TYPES:
        p.append(f'depth_type {s.depth_type}')
    if s.units != 'm':
        p.append('units must be metres')
    if s.K is not None:
        if s.K.shape != (3, 3) or not (s.K[0, 0] > 0 and s.K[1, 1] > 0):
            p.append('bad K')
    for f in ('dataset', 'scene', 'sample_id', 'split', 'exposure'):
        if not getattr(s, f):
            p.append(f'missing provenance field {f}')
    if s.gt_source and s.gt_source not in GT_SOURCES:
        p.append(f'gt_source {s.gt_source}')
    if s.gt_max_range_m is not None and s.valid.any() and float(s.depth[s.valid].max()) > s.gt_max_range_m * 1.0001:
        p.append('depth beyond declared max range')
    return p


def group_bucket(dataset: str, group: str, salt: str, n: int = 100) -> int:
    """Deterministic hashed bucket of a scene/trajectory group (splits are made per group, never per frame)."""
    return int(hashlib.sha256(f'{salt}:{dataset}:{group}'.encode()).hexdigest(), 16) % n


def group_kfold(groups: Sequence[str], k: int, salt: str, strata: Optional[Sequence[str]] = None) -> List[int]:
    """Assign each item to one of k folds by group; groups never straddle folds.  Stratified by ``strata``
    (e.g. dataset) so every fold holds out a balanced share of every stratum."""
    groups = list(groups)
    strata = list(strata) if strata is not None else [''] * len(groups)
    fold_of_group: Dict[Tuple[str, str], int] = {}
    for st in sorted(set(strata)):
        gs = sorted({g for g, s in zip(groups, strata) if s == st},
                    key=lambda g: hashlib.sha256(f'{salt}:{st}:{g}'.encode()).hexdigest())
        for i, g in enumerate(gs):
            fold_of_group[(st, g)] = i % k
    return [fold_of_group[(s, g)] for g, s in zip(groups, strata)]


# ---------------------------------------------------------------------------------------------------------------
# Adapter: the V5 macOS diagnostic cohort (200 images; NYU, KITTI, ETH3D, DIODE indoor/outdoor; exposed data)
# ---------------------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
V5_COHORT = ROOT / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216' / 'cohort'
V5_MANIFEST = ROOT / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216' / 'manifests' / 'cohort_v1.json'
V5_GT = {  # (gt_source, depth range used by the historical protocol in metres)
    'nyu': ('rgbd', (0.001, 10.0)), 'diode_indoor': ('laser_scan', (0.1, 50.0)),
    'diode_outdoor': ('laser_scan', (0.1, 300.0)), 'kitti': ('lidar', (0.1, 80.0)), 'eth3d': ('laser_scan', (0.1, 100.0)),
}


V6_LOCK_SALT = 'v6split1'
V6_DATASET_NAME = {'eth3d': 'eth3d'}   # only ETH3D scenes of this cohort fall under a V6 partition rule


def v6_locked(domain: str, scene: str) -> bool:
    """True if the V6 partition rule (depthModelMax/v6/data.py: bucket = sha256('v6split1:<dataset>:<group>') mod 100;
    80-89 confirm, >= 90 final) assigns this scene to a LOCKED bucket.  Such images are never used by research_reset."""
    ds = V6_DATASET_NAME.get(domain)
    if ds is None:
        return False
    b = int(hashlib.sha256(f'{V6_LOCK_SALT}:{ds}:{scene}'.encode()).hexdigest(), 16) % 100
    return b >= 80


class V5Cohort:
    """Read-only adapter.  Depth is stored as planar z in metres (verified in the V5 macOS campaign).

    ``exclude_locked`` (default True) drops images whose scene is in a V6 confirm/final bucket (ETH3D delivery_area,
    terrace -> confirm; pipes -> final; 9 images).  Set False only to reproduce the pre-V6 V5 D001 numbers."""

    def __init__(self, root: Path = V5_COHORT, manifest: Path = V5_MANIFEST, exclude_locked: bool = True):
        self.root = Path(root)
        self.manifest = json.loads(Path(manifest).read_text())
        self.exclude_locked = exclude_locked

    def index(self) -> List[Tuple[str, int, str]]:
        out = []
        for domain, d in self.manifest['domains'].items():
            for e in d['entries']:
                if self.exclude_locked and v6_locked(domain, e['scene']):
                    continue
                out.append((domain, e['index'], e['scene']))
        return out

    def load(self, domain: str, index: int) -> DepthSample:
        z = np.load(self.root / domain / f'{index:03d}.npz', allow_pickle=False)
        entry = next(e for e in self.manifest['domains'][domain]['entries'] if e['index'] == index)
        source, (lo, hi) = V5_GT[domain]
        gt = z['gt'].astype(np.float32)
        valid = np.isfinite(gt) & (gt >= lo) & (gt <= hi)
        K = K_from_vector(z['K']) if 'K' in z.files else None
        return DepthSample(rgb=z['rgb'], depth=np.where(valid, gt, 0).astype(np.float32), valid=valid, K=K,
                           dataset=domain, scene=f"{domain}/{entry['scene']}", camera=domain, sample_id=f'{domain}_{index:03d}',
                           gt_source=source, gt_max_range_m=hi, split='diagnostic', exposure='exposed-diagnostic',
                           meta={'source_row': entry.get('source'), 'rgb_sha256': entry.get('rgb_sha256')})

    def __iter__(self) -> Iterator[DepthSample]:
        for domain, index, _ in self.index():
            yield self.load(domain, index)
