"""Frozen V5 training and comparison settings."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..v4.common import Paths as V4Paths
from ..v4.config import DataSpec, ModelSpec


class Paths(V4Paths):
    def __init__(self):
        super().__init__()
        self.state = self.runs / '_v5'

    def gpu_lock(self, index):
        # Share the physical GPU lock with V4 workers, while keeping their artifacts separate.
        return self.runs / '_v4' / 'locks' / f'gpu{index}.lock'

    @property
    def frozen_data(self):
        return self.state / 'data_manifest.json'

    @property
    def prepared(self):
        return self.state / 'preflight.json'

    @property
    def paper(self):
        return self.state / 'paper_artifacts'


HOURS = (72, 120, 168)
TEACHER = 'moge3_vitl'
GIANT = 'moge3_vitg'
STUDENTS = {'vitb': 'moge2_vitb_normal', 'vitl': 'moge2_vitl_normal'}
# Pin the old subset independently so compatible V4 teacher shards remain reusable.
TEACHER_DATA = DataSpec()
DATA = DataSpec(datasets='nyu:1,diode:5,hypersim:1,vkitti2:0.75,tartanair:0.75', max_cache_images=30000)
DEV_DOMAINS = ('nyu', 'diode_indoor', 'diode_outdoor', 'hypersim', 'vkitti2')
NOVEL_DOMAINS = ('ibims_final', 'eth3d_final')
HISTORICAL_DOMAINS = ('nyu_test', 'diode_indoor_test', 'diode_outdoor_test')
OPTIONAL_BASELINES = ('da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large', GIANT)
FRONTIER = (TEACHER, *OPTIONAL_BASELINES)
CROP = (320, 448)
CONTROLLED_SHORT = 384
# 504 px DA3 long side, 1800 ViT tokens (~0.35 MP), and fixed Metric3D 616x1064
# are separate effective grids even when the presented input is identical.
CONTROLLED_TOKENS = 1800
NATIVE_TOKENS = {'vitb': 1800, 'vitl': 3600}
DOMAIN_MARGIN = 0.05
ACCURACY_MARGIN = 0.02
EFFICIENCY_MARGIN = 0.05
LATENCY_SPEEDUP = 2.0
LEARNING_RATE = {'decoder': 2e-5, 'encoder': 4e-6, 'correction': 2e-4, 'lora': 5e-5}
WEIGHT_DECAY = 0.01
ANCHOR_WEIGHT = 1.0
TEACHER_WEIGHT = 0.25
BRANCH_WEIGHT = 0.5
GRAD_CLIP = 1.0


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def code_identity():
    """Include the V4 modules that define the code executed by this campaign."""
    root = Path(__file__).resolve().parents[1]
    files = sorted(path for version in ('v4', 'v5', 'v3', 'v2') for path in (root / version).rglob('*.py')
                   if 'tests' not in path.relative_to(root).parts)
    return digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


@dataclass(frozen=True)
class Recipe:
    id: str
    arm: str
    capacity: str
    seed: int
    data_digest: str
    code_digest: str
    tuning: str = 'conventional'
    effective_batch: int = 8
    micro_batch: int = 1
    warmup: int = 100
    unfreeze_at: int = 250
    validation_steps: int = 250
    steps: int = 0  # 0 -> use convergence and the allotted wall clock
    parent_sha256: str | None = None
    plateau_validations: int = 6

    def __post_init__(self):
        if self.capacity not in STUDENTS or self.arm not in ('B', 'C', 'D', 'E', 'Eraw', 'F', 'G', 'Gshared'):
            raise ValueError('unknown training capacity or arm')
        if self.tuning not in ('conventional', 'lora') or not 0 < self.micro_batch <= self.effective_batch or self.effective_batch % self.micro_batch:
            raise ValueError('invalid tuning or effective batch')
        if min(self.validation_steps, self.plateau_validations) < 1 or min(self.steps, self.unfreeze_at, self.warmup) < 0:
            raise ValueError('invalid optimizer policy')
        if self.steps and self.steps <= self.unfreeze_at:
            raise ValueError('matched training must reach backbone adaptation')

    @property
    def tokens(self):
        return CONTROLLED_TOKENS if self.capacity == 'vitb' else 2400

    @property
    def anchored(self):
        return self.arm != 'B'

    @property
    def separated(self):
        return self.arm in ('F', 'G', 'Gshared')

    @property
    def model(self):
        arm = self.arm
        return ModelSpec(student=STUDENTS[self.capacity], global_calib=arm not in ('B', 'D'),
                         local='gated' if arm in ('E', 'Eraw', 'F', 'G', 'Gshared') else 'always' if arm == 'D' else 'none')

    def to_dict(self):
        return asdict(self)

    def identity(self):
        return digest(self.to_dict())
