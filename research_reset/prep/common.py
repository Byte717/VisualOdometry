"""Shared definitions of the data-preparation tool: registry, V6 lock rule, selection, conversion to the upstream MoGe format,
provenance and the training-corpus manifest.  Dataset specifics live in one module per dataset (`hypersim.py`, ...)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from research_reset.data import interface as DI
from research_reset.training import compat
from research_reset.training.adapters import SPECS

PUBLISHED_UPSTREAM_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'upstream_moge2_train_v2.json'
TOOL_VERSION = 'prep/1.0 (session 4)'
V6_SALT = 'v6split1'
MIX_SALT = 's4mix1'          # scene-level train / dev / held split of OUR mixture (train < 80, dev 80-89, held >= 90)

# V6 dataset name and grouping unit for the scene-level exclusion of the V6 confirm/final partitions
V6_RULE = {'ARKitScenes': ('arkitscenes', 'visit'), 'Argoverse2': ('av2', 'log')}


def v6_bucket(dataset: str, group: str) -> int:
    return int(hashlib.sha256(f'{V6_SALT}:{dataset}:{group}'.encode()).hexdigest(), 16) % 100


def v6_locked(name: str, *groups: str) -> bool:
    """True when ANY of the given group ids (e.g. ARKit visit_id and video_id) falls in a V6 confirm (80-89) or final (>= 90) bucket.
    Conservative on purpose: the exact V6 grouping key of ARKitScenes is not recorded here, so both ids are checked."""
    if name not in V6_RULE:
        return False
    v6name = V6_RULE[name][0]
    return any(v6_bucket(v6name, g) >= 80 for g in groups if g)


@dataclasses.dataclass
class Item:
    dataset: str
    scene: str
    frame: str
    info: Dict = dataclasses.field(default_factory=dict)

    @property
    def rel(self) -> str:
        return f'{self.scene}/{self.frame}'


@dataclasses.dataclass
class Group:
    """Items that share downloads (one archive / log / video / building)."""
    dataset: str
    scene: str
    items: List[Item]
    info: Dict = dataclasses.field(default_factory=dict)


class Dataset:
    """Interface implemented by every dataset module."""
    name = ''
    licence = ''
    licence_ref = ''
    manual = False
    scene_key = 'scene'

    def __init__(self, store, raw: Path):
        self.store, self.raw = store, Path(raw)

    def plan(self, n_frames: int, mode: str, seed: int = 0) -> List[Group]: raise NotImplementedError
    def fetch(self, group: Group) -> None: raise NotImplementedError
    def load(self, item: Item): raise NotImplementedError      # -> (DepthSample, extras dict)
    def cleanup(self, group: Group) -> None: return None        # delete this group's raw files after conversion (storage management)
    def conventions(self) -> Dict: raise NotImplementedError
    def est_bytes_per_frame(self) -> float: raise NotImplementedError


MODES = {
    # frames_per_group is dataset specific; 'sample' = a few frames of a few scenes for adapter validation
    'sample': {'groups': 2, 'frames_per_group': 3},
    'pilot': {'total_frames': 30000},
}


def published_weights(names: Iterable[str]) -> Dict[str, float]:
    w = {n: SPECS[n].weight for n in names}
    t = sum(w.values())
    return {n: v / t for n, v in w.items()}


def frames_per_dataset(names: Iterable[str], total: int) -> Dict[str, int]:
    return {n: int(round(total * w)) for n, w in published_weights(names).items()}


def write_instance(root: Path, item: Item, s: DI.DepthSample, sky: Optional[np.ndarray] = None, jpeg: Optional[bytes] = None, extra: Optional[Dict] = None) -> Path:
    """MoGe format: image.jpg + 16-bit log depth.png + meta.json (normalised intrinsics).  `jpeg` (original JPEG bytes) is stored
    unchanged when the source is a JPEG and the array was not modified, avoiding a second lossy encoding."""
    compat.install()
    from moge.utils.io import write_depth, write_image
    from research_reset.training.moge_format import normalized_intrinsics
    problems = DI.validate(s)
    if problems:
        raise ValueError(f'{s.sample_id}: {problems}')
    s = DI.to_planar(s)
    d = Path(root) / item.dataset / item.scene / item.frame
    d.mkdir(parents=True, exist_ok=True)
    depth = np.where(s.valid, s.depth, np.nan).astype(np.float32)
    if sky is not None:
        depth = np.where(sky & ~s.valid, np.inf, depth)
    if not np.isfinite(depth).any():
        raise ValueError(f'{s.sample_id}: no finite depth')
    if jpeg is not None:
        (d / 'image.jpg').write_bytes(jpeg)
    else:
        write_image(d / 'image.jpg', s.rgb)
    write_depth(d / 'depth.png', depth)
    h, w = s.hw
    meta = {'intrinsics': normalized_intrinsics(s.K, h, w).tolist(), 'dataset': s.dataset, 'scene': item.scene, 'frame': item.frame, 'camera': s.camera,
            'sample_id': s.sample_id, 'gt_source': s.gt_source, 'depth_type_stored': 'planar_m', 'hw': [h, w],
            'valid_fraction': float(s.valid.mean()), 'sky_inf_fraction': float((sky & ~s.valid).mean()) if sky is not None else 0.0, **(extra or {})}
    (d / 'meta.json').write_text(json.dumps(meta))
    return d


def finalize_dataset(root: Path, name: str, spec_cfg: Dict) -> Dict:
    """Write `.index.txt` and the scene-grouped split indices for one dataset; returns counts."""
    from research_reset.training.moge_format import write_index, write_split_indices
    ds_root = Path(root) / name
    rels = sorted(str(p.parent.relative_to(ds_root)) for p in ds_root.rglob('meta.json'))
    if not rels:
        return {'instances': 0}
    write_index(ds_root, rels)
    counts = write_split_indices(ds_root, rels, lambda r: r.rsplit('/', 1)[0], salt=MIX_SALT, dataset=name)
    scenes = sorted({r.rsplit('/', 1)[0] for r in rels})
    return {'instances': len(rels), 'scenes': len(scenes), 'split_frames': counts}


def code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]
