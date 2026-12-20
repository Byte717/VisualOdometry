"""V3 configuration: model / loss dataclasses, the three experiments, and the settings they share. Pure Python.

The three experiments differ ONLY in ``ModelConfig.scale_branch`` / ``surface_branch``. Backbone, data, crops,
augmentation (including the zoom and its depth labels), sampling weights, global batch, optimizer, learning-rate
schedule, validation images, selection metric and step plan are identical (``SHARED``), which
``tests/test_config.py`` checks. DirectDepth sees the same augmented RGB and the same metric depth labels as the
camera-aware models; it simply does not receive the intrinsics.
"""

from __future__ import annotations

import json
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
    # OPTIONAL experiment (default OFF = the original baseline, byte-identical state dict): a learned, depth-edge-
    # adaptive gate g(x) in (0, 2) on the refinement residual, rho = refine_max * tanh(g * raw). Zero-initialised,
    # so g = 1 exactly and the prediction equals the ungated model. See refine.py and README section 17.
    refine_edge_gate: bool = False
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
    # OPTIONAL camera-ray-aware surface-normal consistency (default weight 0 = OFF: the term is not even computed,
    # so every baseline loss value is unchanged). See losses.surface_normal_loss and README section 17.
    normal: float = 0.0          # weight of mean (1 - cos(angle)) between normals from predicted and GT depth
    normal_step: int = 2         # finite-difference half-width in pixels (averages 1-px label noise)
    normal_jump: float = 0.04    # max |delta log z*| to each of the 4 neighbours (no smoothing across boundaries)
    normal_max_depth: float = 80.0   # GT beyond this (m) is ignored: sparse / noisy LiDAR, 1 px spans metres
    normal_min_cos: float = 0.2  # ignore GT surfaces seen at a grazing angle (|n . ray| < this, ~78 deg incidence)
    normal_min_pixels: int = 64  # an image needs at least this many valid pixels to contribute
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


@dataclass(frozen=True)
class Ablation:
    """A separately identified experiment on top of one baseline architecture. NEVER one of the three baselines:
    it has its own run id (``run_name``), its own tag (recorded in config.json / status.json / the report) and must
    match its baseline in everything except the listed model / loss overrides (``matched_mismatches``)."""
    tag: str
    arch: str
    model: dict            # ModelConfig overrides
    loss: dict             # LossConfig overrides
    baseline: str          # run id of the unmodified baseline it is compared with
    question: str

    @property
    def run_name(self) -> str:
        return f'v3_{self.tag}'


ABLATIONS: dict[str, Ablation] = {a.tag: a for a in (
    Ablation('direct_edgegate', 'direct', {'refine_edge_gate': True}, {}, 'v3_direct_depth',
             'Does a learned depth-edge-adaptive gate on the refinement residual sharpen boundaries and thin structures '
             'without changing metric scale?'),
    Ablation('direct_normal', 'direct', {}, {'normal': 0.1}, 'v3_direct_depth',
             'Does a camera-ray-aware normal-consistency loss reduce surface-orientation error and median-aligned depth '
             'error without hurting raw metric accuracy?'),
)}

# Fields that may differ between an ablation and its baseline without being "the change" (execution details).
EXECUTION_ONLY = {'pretrained', 'grad_checkpointing'}


def _norm(v):
    return json.loads(json.dumps(v, default=list, sort_keys=True))


def matched_mismatches(base: dict, cur: dict, ablation: Ablation, warm_start: bool = False, control: bool = False) -> list[str]:
    """Why ``cur`` (the new run's config.json-style dict) is NOT a controlled ablation of ``base`` (the reference run's
    config.json: the baseline, or for a warm start the CONTROL extension), as human-readable problems; empty = matched.

    Compared: shared settings (dataset mixture, crop, optimizer, LR, augmentation, seed = data order, zoom convention),
    the step plan, the datasets actually used (train / validation row counts: a dataset whose cache became ready in only
    one of the runs shows up here), and model / loss configs (only the keys the ablation declares may differ). A warm start
    (extension from a checkpoint) additionally compares the extension block (parent checkpoint path, step and size, LR peak,
    warmup) and the ``extend_from`` argument, and REQUIRES a control: a warm-started model must never be compared with a
    baseline that received fewer training steps."""
    out: list[str] = []

    def diff(label, a, b, allowed=()):
        a, b = _norm(a or {}), _norm(b or {})
        for k in sorted(set(a) | set(b)):
            if k in allowed:
                continue
            if a.get(k) != b.get(k):
                out.append(f'{label}.{k}: reference {a.get(k)!r} vs this run {b.get(k)!r}')
    if warm_start and not control:
        out.append('a warm-started experiment needs a CONTROL: an extension of the same checkpoint with the same plan and no '
                   'change (run it without --ablation, then pass --control <its run dir name>)')
    diff('shared', base.get('shared'), cur.get('shared'))
    plan_keys = ('total_steps', 'stage2_steps', 'stage3_steps', 'val_every')
    diff('plan', {k: (base.get('plan') or {}).get(k) for k in plan_keys}, {k: (cur.get('plan') or {}).get(k) for k in plan_keys})
    if warm_start:
        ext_keys = ('parent', 'parent_step', 'parent_bytes', 'peak', 'warmup')
        diff('plan.extension', {k: ((base.get('plan') or {}).get('extension') or {}).get(k) for k in ext_keys},
             {k: ((cur.get('plan') or {}).get('extension') or {}).get(k) for k in ext_keys})
        diff('args', {'extend_from': (base.get('args') or {}).get('extend_from')}, {'extend_from': (cur.get('args') or {}).get('extend_from')})
    diff('train_rows (datasets actually used)', base.get('train_rows'), cur.get('train_rows'))
    diff('val_rows', base.get('val_rows'), cur.get('val_rows'))
    if base.get('zoom_mode') != cur.get('zoom_mode'):
        out.append(f'zoom_mode: reference {base.get("zoom_mode")!r} vs this run {cur.get("zoom_mode")!r}')
    # configs written before a field existed lack it: fill the defaults first (a missing key is its default)
    diff('model_config', ModelConfig.from_dict(base.get('model_config') or {'arch': ablation.arch}).to_dict(),
         ModelConfig.from_dict(cur.get('model_config') or {'arch': ablation.arch}).to_dict(), set(ablation.model) | EXECUTION_ONLY)
    diff('loss_config', LossConfig.from_dict(base.get('loss_config') or {}).to_dict(),
         LossConfig.from_dict(cur.get('loss_config') or {}).to_dict(), set(ablation.loss))
    return out


def identity_problem(run_name: str, model: ModelConfig, loss: LossConfig, ablation: Ablation | None) -> str | None:
    """Why this run may not use ``run_name``, or None. A modified model / loss can never carry the id of one of the three
    baselines (or their extensions), and a registered ablation must use its own run id: an improved model is never
    labelled as the original baseline."""
    base = run_name[:-len(EXTENSION_SUFFIX)] if run_name.endswith(EXTENSION_SUFFIX) else run_name
    modified = []
    if model.refine_edge_gate:
        modified.append('refine_edge_gate')
    if loss.normal > 0:
        modified.append('normal loss')
    if any(e.name == base for e in EXPERIMENTS) and (modified or ablation):
        return (f'run id {run_name!r} is reserved for the unmodified baseline; this run uses {modified or [ablation.tag]}. '
                f'Use --ablation <tag> with --run-dir .../v3_<tag> (or another v3_ run id)')
    if ablation and run_name != ablation.run_name:
        return f'ablation {ablation.tag} must run in a directory named {ablation.run_name} (got {run_name!r})'
    return None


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
