"""V3 configuration: model / loss dataclasses, the three experiments, and the settings they share. Pure Python.

The three experiments differ ONLY in ``ModelConfig.scale_branch`` / ``surface_branch``. Backbone, data, crops,
augmentation (including the zoom and its depth labels), sampling weights, global batch, optimizer, learning-rate
schedule, validation images, selection metric and step plan are identical (``SHARED``), which
``tests/test_config.py`` checks. DirectDepth sees the same augmented RGB and the same metric depth labels as the
camera-aware models; it simply does not receive the intrinsics.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace

ARCHS = ('direct', 'scale', 'geometry')


@dataclass
class ModelConfig:
    arch: str = 'geometry'              # direct | scale | geometry (sets the two branch flags via ``preset``)
    # ---- shared visual foundation ----
    backbone: str = 'large'             # DINOv2 size (cached timm weights); 'test_tiny' only for unit tests
    pretrained: bool = True
    backbone_overrides: dict = field(default_factory=dict)
    grad_checkpointing: bool = False    # activation checkpointing inside the ViT blocks
    width: int = 256                    # feature-pyramid channels (strides 28/14/7/3.5)
    fine_ch: int = 128                  # stride-2 feature channels (heads, gate, refinement)
    context_layers: int = 2             # self-attention layers over the stride-14 pyramid level
    heads: int = 8
    # ---- B: camera-aware metric-scale transformer ----
    scale_branch: bool = True
    scale_tokens: int = 8
    scale_layers: int = 3
    local_scale: bool = True            # constrained local log-scale field s(x)
    local_scale_max: float = 0.5        # |s| <= this before centring (log units: x1.65)
    focal_prior: bool = True            # g += beta * log(f / ref_focal), beta learned (init focal_prior_init)
    focal_prior_init: float = 1.0
    ref_focal: float = 500.0            # px at the input scale
    ray_freqs: int = 6                  # Fourier frequencies of ray slopes
    # ---- C: learned 3D surface tokens ----
    surface_branch: bool = True
    surface_tokens: int = 24
    surface_layers: int = 3
    assign_dim: int = 64
    plane_eps: float = 0.02             # minimum n . ray (grazing angle ~89 deg) for a valid intersection
    gate_init: float = -1.0             # initial gate logit (w ~ 0.27): geometry is used from the start
    # ---- D: refinement ----
    convex_upsample: bool = True
    refine_hidden: int = 32
    refine_max: float = 0.3             # bounded full-resolution log-depth residual
    # ---- E: uncertainty (optional; off for the three experiments) ----
    uncertainty: bool = False
    # ---- ranges / input ----
    min_depth: float = 0.05
    max_depth: float = 300.0
    init_depth: float = 4.0             # initial predicted depth (m): log-depth heads start here
    input_short_side: int = 384         # training pixel scale; predict() resizes to it (intrinsics follow)

    def __post_init__(self) -> None:
        if self.arch not in ARCHS:
            raise ValueError(f'arch must be one of {ARCHS}')
        if self.surface_branch and not self.scale_branch:
            raise ValueError('surface_branch needs scale_branch: plane offsets are expressed relative to the global '
                             'scene log-scale g')

    @property
    def log_min(self) -> float:
        return math.log(self.min_depth)

    @property
    def log_max(self) -> float:
        return math.log(self.max_depth)

    @property
    def uses_camera(self) -> bool:
        return self.scale_branch

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'ModelConfig':
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def preset(arch: str, **overrides) -> ModelConfig:
    """The model of one experiment. Branch flags follow the architecture; anything else can be overridden."""
    flags = {'direct': dict(scale_branch=False, surface_branch=False),
             'scale': dict(scale_branch=True, surface_branch=False),
             'geometry': dict(scale_branch=True, surface_branch=True)}[arch]
    return ModelConfig(arch=arch, **{**flags, **overrides})


@dataclass
class LossConfig:
    """Weights of the loss terms (see losses.py). All depth terms are mean log-depth errors (dimensionless,
    comparable magnitudes); regularisers are small. Terms that do not apply to an architecture are skipped."""
    metric: float = 1.0          # |log z - log z*| of the final output (raw metric depth, never aligned)
    silog: float = 0.5           # scale-invariant log loss of the final output
    grad: float = 0.5            # multi-scale log-depth gradient matching (penalises fake bumps / texture copy)
    edge: float = 0.25           # extra |log| error inside a 2-px band around GT depth discontinuities
    coarse: float = 0.25         # |log| error of the pre-refinement (stride-2) prediction
    # ScaleDepth / GeometryFormer
    scale: float = 0.5           # global scale g toward the robust (median) GT offset of the (detached) current shape
    rel: float = 0.5             # SILog of r(x) alone: the relative branch must explain the shape by itself
    local: float = 0.1           # mean s(x)^2: the local correction stays a small correction
    camera: float = 0.1          # |log f_hat - log f|: image-only focal estimate (unknown-camera fallback)
    # GeometryFormer
    surface: float = 0.5         # truncated expected plane-fit error (robust, assignment-weighted)
    surface_tau: float = 0.25    # truncation (log units): non-planar pixels stop pulling the planes
    gate: float = 0.1            # BCE of w(x) toward "the surface hypothesis is the better one here"
    gate_temp: float = 0.05
    balance: float = 0.02        # token load balancing (usage entropy), MoE-style
    repel: float = 0.01          # repulsion between plane parameters of different tokens
    # optional uncertainty head
    uncertainty: float = 0.1     # Laplace NLL on the DETACHED residual (cannot down-weight hard pixels)
    edge_threshold: float = 0.1  # |delta log z*| between neighbours that defines a GT depth edge
    silog_lambda: float = 0.85
    grad_scales: int = 4

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'LossConfig':
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ----------------------------------------------------------------------------
# The three experiments
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Experiment:
    name: str          # run id (directory under $MAX_HOME/runs)
    arch: str
    title: str
    colour: str        # dashboard theme
    branches: tuple[str, ...]
    risk: int          # higher = structurally riskier (started first when the plan allows)


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment('v3_direct_depth', 'direct', 'DirectDepth', 'blue',
               ('DINOv2-L pyramid', 'direct log-depth', 'refinement'), 0),
    Experiment('v3_scale_depth', 'scale', 'ScaleDepth', 'purple',
               ('DINOv2-L pyramid', 'relative r(x)', 'camera scale transformer g', 'local s(x)', 'refinement'), 1),
    Experiment('v3_geometry_former', 'geometry', 'GeometryFormer', 'green',
               ('DINOv2-L pyramid', 'r + g + s', 'surface tokens', 'plane/freeform gate', 'refinement'), 2),
)
EXTENSION_SUFFIX = '_ext'
STATE_DIR = '_v3'            # $MAX_HOME/runs/_v3: scheduler state, queue log, preflight, report


def by_name(name: str) -> Experiment:
    base = name[:-len(EXTENSION_SUFFIX)] if name.endswith(EXTENSION_SUFFIX) else name
    for e in EXPERIMENTS:
        if e.name == base:
            return e
    raise KeyError(name)


def by_arch(arch: str) -> Experiment:
    for e in EXPERIMENTS:
        if e.arch == arch:
            return e
    raise KeyError(arch)


ZOOM_MODES = ('camera', 'canonical')
CANONICAL_ZOOM_ABLATION = 'canonical_zoom_relabel'


def zoom_mode_for(arch: str, shared: dict | None = None) -> str:
    """Depth-label convention of the zoom augmentation. The SAME for every architecture by default.

    'camera' (default, the primary comparison): a physical camera zoom. The intrinsics K scale with the
    magnification and the ground-truth optical-axis depth Z is unchanged. Camera-aware models receive the new K;
    DirectDepth receives the same pixels and the same depth labels but no intrinsics.
    'canonical' (explicit ablation ``CANONICAL_ZOOM_ABLATION`` only, via ``shared['zoom_mode']``): a scene-scale
    relabel, depth / s with the focal length kept (Metric3D's canonical camera). Never the default for any
    architecture; runs using it are labelled as the ablation in config.json / status.json.
    """
    mode = (shared or SHARED).get('zoom_mode', 'camera')
    if mode not in ZOOM_MODES:
        raise ValueError(f'zoom_mode must be one of {ZOOM_MODES}')
    return mode


# Shared by all three (the trainer's defaults; the scheduler passes them explicitly).
SHARED = {
    # data: identical to the V2 experiments so the internal validation images are the same images
    'datasets': 'nyu:1,diode:1.5,hypersim:1,vkitti2:0.5',
    'seed': 17,
    'crop': (336, 448),
    'max_val': 300,
    'train_probe': 48,             # fixed training images per dataset, evaluated without augmentation (overfit gap)
    'scale_aug': 0.35,             # zoom s log-uniform in [max(0.65, crop/image), 1.35], p = 0.5
    'zoom_mode': 'camera',         # physical camera zoom for ALL three (K changes, depth Z unchanged)
    'scale_aug_prob': 0.5,
    'nyu_guard': 5,                # drop NYU training frames within 5 recording indices of a held-out frame
    'camera_dropout': 0.1,         # camera-aware models: train with the unknown-camera token this often
    # optimisation
    'global_batch': 16,
    'lr': 2e-4,                    # new layers
    'lr_backbone': 1e-5,           # DINOv2 peak (top block); lower blocks get llrd^depth
    'llrd': 0.85,
    'weight_decay': 0.01,          # new layers; pretrained backbone weights get none
    'warmup': 300,
    'stage2_frac': 0.2,            # share of the step plan with the backbone frozen
    'stage3_lr_scale': 0.5,        # new-layer LR multiplier once the backbone trains
    'stage3_warmup': 1000,
    'unfreeze': ((0.0, 8), (0.2, 16), (0.4, -1)),   # (fraction of stage 3, trainable top blocks; -1 = all 24)
    'clip': 1.0,
    'ema': 0.999,
    'lr_floor': 0.02,
    # validation / selection
    'val_count': 16,               # validations over the initial step plan (identical steps for every run)
    'select': 'geomean',           # geometric mean of AbsRel over the validation sets (as the V2 experiments)
    'ckpt_minutes': 30.0,
    'pilot_steps': 300,
}
SELECTION_CORE = ('nyu', 'diode_indoor', 'diode_outdoor')


def shared_copy() -> dict:
    return {k: (tuple(v) if isinstance(v, tuple) else v) for k, v in SHARED.items()}


def extension_name(name: str) -> str:
    return name + EXTENSION_SUFFIX


def model_for(name: str, **overrides) -> ModelConfig:
    return replace(preset(by_name(name).arch), **overrides) if overrides else preset(by_name(name).arch)
