"""V4 configuration: immutable candidate configs (A0-A7 + controls) and the campaign budget. Pure Python.

Every candidate is one frozen dataclass tree written once to ``runs/_v4/configs/<id>.json`` when the campaign plan
is committed; the file is never rewritten (its SHA-256 is part of every checkpoint and result, ``verify_frozen``
refuses a changed file). Candidates differ only in the fields their hypothesis is about; ``matched_differences``
lists exactly which fields differ between two configs so a comparison can be audited.

Candidate identities (the controlled architecture ablation):
  A0  original MoGe-2 ViT-B normal                       no training
  A1  A0 + zero-initialised global log-scale correction  only the calibration head trains
  A2  distillation only (teacher + GT), no new modules   neck/heads train
  A3  A2 + global calibration
  A3c control: A3 continued for the SAME extra steps as A4-A6 with no local branch ("always off")
  A4  A3 + always-on local residual
  A5  A3 + learned risk-aware gated local residual (risk supervision)
  A6  A5 without risk supervision (gate learned from the depth loss only)
  A7  ViT-S efficiency student, recipe of the best configuration (derived at run time, then frozen)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common import json_hash, read_json, write_json

SCHEMA = 1
STUDENTS = ('moge2_vitb_normal', 'moge2_vits_normal')
LOCAL_MODES = ('none', 'always', 'gated')
GROUPS = ('calib', 'local', 'heads')            # trainable module groups (+ ``encoder_blocks`` top ViT blocks)
LOSS_NAMES = ('gt', 'teacher', 'structure', 'edge', 'normal', 'calib', 'risk', 'reg')
SELECTION_DOMAINS = ('nyu', 'diode_indoor', 'diode_outdoor')       # development-validation split names (score core)


@dataclass(frozen=True)
class LossWeights:
    gt: float = 1.0               # metric log-depth L1 against ground truth
    teacher: float = 0.0          # log-depth L1 against the cached teacher
    structure: float = 0.0        # scale-invariant relative structure
    edge: float = 0.0             # edge-aware depth-gradient consistency
    normal: float = 0.0           # surface-normal alignment (1 - cos)
    calib: float = 0.0            # per-image median metric-scale error
    risk: float = 0.0             # correction-risk (gate) calibration BCE
    reg: float = 0.0              # bounded residual regularisation


@dataclass(frozen=True)
class ModelSpec:
    student: str = 'moge2_vitb_normal'
    global_calib: bool = False
    local: str = 'none'                    # none | always | gated
    max_global_log: float = 0.7            # |delta_global| <= 0.7 (a factor of 2.0) through 0.7 * tanh(.)
    max_local_log: float = 0.25            # |delta_local| <= 0.25 (a factor of 1.28)
    hidden: int = 64                       # width of the calibration / local / gate heads
    local_level: int = 2                   # neck feature level used by the local head
    known_camera_prob: float = 0.5         # training: probability that normalised intrinsics are given to the heads
    gate_bias: float = 0.0                 # initial gate logit


@dataclass(frozen=True)
class TrainSpec:
    steps: int = 0                         # optimizer steps (0 = no training)
    batch: int = 2                         # 3090-oriented microbatch; Lambda preflight must verify actual VRAM
    accum: int = 8                         # preserve the original 16-image effective batch
    crop: Tuple[int, int] = (384, 512)
    train_groups: Tuple[str, ...] = ()     # subset of GROUPS that train
    encoder_blocks: int = 0                # top ViT blocks that also train (0 = encoder frozen)
    lr_new: float = 1e-3                   # calibration / local / gate heads
    lr_heads: float = 2e-5                 # pretrained neck + heads
    lr_encoder: float = 5e-6               # pretrained encoder blocks
    weight_decay: float = 1e-2
    warmup: int = 100
    clip: float = 1.0
    val_every: int = 250
    tokens_train: Tuple[int, int] = (1200, 1800)
    tokens_eval: int = 1800
    seed: int = 0
    max_bad_steps: int = 8                 # non-finite steps skipped before the run is declared diverged


@dataclass(frozen=True)
class DataSpec:
    datasets: str = 'nyu:1,diode:1.5,hypersim:1,vkitti2:0.5'
    nyu_guard: int = 5
    max_val: int = 300
    split_seed: int = 17
    max_cache_images: int = 12000          # teacher-cache size (deterministic stratified subsample of training rows)
    flip: bool = True
    color_aug: bool = True


@dataclass(frozen=True)
class CandidateConfig:
    id: str
    title: str
    hypothesis: str
    stage: int
    model: ModelSpec = field(default_factory=ModelSpec)
    loss: LossWeights = field(default_factory=LossWeights)
    train: TrainSpec = field(default_factory=TrainSpec)
    data: DataSpec = field(default_factory=DataSpec)
    teacher: Optional[str] = None          # registry id of the teacher (None = no teacher terms)
    parent: Optional[str] = None           # candidate id whose checkpoint initialises this one ('' = pretrained)
    parent_rule: str = ''                  # 'best_of:A2,A3': resolved by the scheduler from dev-validation results
    baseline: Optional[str] = None         # candidate id this one must beat to be promoted
    derived_from: Optional[str] = None
    schema: int = SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    def digest(self) -> str:
        return json_hash(self.to_dict())

    @property
    def trains(self) -> bool:
        return self.train.steps > 0


def _tuples(d: Any) -> Any:
    """JSON lists -> tuples for the dataclass fields that are tuples."""
    return tuple(d) if isinstance(d, list) else d


def from_dict(d: Dict[str, Any]) -> CandidateConfig:
    def build(cls, sub: Dict[str, Any]):
        return cls(**{k: _tuples(v) for k, v in sub.items() if k in {f.name for f in fields(cls)}})
    top = {k: v for k, v in d.items() if k not in ('model', 'loss', 'train', 'data')}
    return CandidateConfig(model=build(ModelSpec, d.get('model', {})), loss=build(LossWeights, d.get('loss', {})),
                           train=build(TrainSpec, d.get('train', {})), data=build(DataSpec, d.get('data', {})), **top)


def problems(c: CandidateConfig) -> List[str]:
    """Configuration errors (empty list = valid). Checked before a config is frozen and again by the trainer."""
    out: List[str] = []
    m, l, t = c.model, c.loss, c.train
    if m.student not in STUDENTS:
        out.append(f'unknown student {m.student!r}')
    if m.local not in LOCAL_MODES:
        out.append(f'unknown local mode {m.local!r}')
    bad = [g for g in t.train_groups if g not in GROUPS]
    if bad:
        out.append(f'unknown train groups {bad}')
    if ('calib' in t.train_groups) != (m.global_calib and t.steps > 0 and 'calib' in t.train_groups):
        out.append('train group "calib" requires model.global_calib')
    if 'local' in t.train_groups and m.local == 'none':
        out.append('train group "local" requires a local branch')
    if m.local != 'none' and t.steps > 0 and 'local' not in t.train_groups:
        out.append('a local branch that is never trained is dead weight: add the "local" group')
    if l.risk > 0 and m.local != 'gated':
        out.append('risk supervision needs the gated local branch')
    if m.local == 'gated' and t.steps > 0 and l.risk == 0 and c.id not in ('A6',):
        out.append('a gated candidate without risk supervision must be the A6 ablation')
    if (l.teacher or l.structure or l.edge or l.normal) and not c.teacher:
        if l.teacher > 0:
            out.append('teacher loss without a teacher')
    if (l.calib > 0 or l.reg > 0) and not (m.global_calib or m.local != 'none'):
        out.append('calibration / regularisation loss without a correction module')
    if t.steps and t.steps % t.val_every:
        out.append(f'steps {t.steps} is not a multiple of val_every {t.val_every}')
    if t.steps and not t.train_groups and not t.encoder_blocks:
        out.append('training steps but nothing is trainable')
    if t.steps == 0 and (m.global_calib or m.local != 'none'):
        out.append('an untrained candidate must not carry correction modules')
    if not (0 < m.max_global_log <= 2.0 and 0 < m.max_local_log <= 1.0):
        out.append('correction bounds out of range')
    if t.accum < 1 or t.batch < 1:
        out.append('batch / accum must be >= 1')
    return out


def matched_differences(a: CandidateConfig, b: CandidateConfig) -> List[str]:
    """Dotted names of the fields in which two configs differ (excluding identity fields)."""
    skip = {'id', 'title', 'hypothesis', 'derived_from', 'parent_rule'}
    da, db = a.to_dict(), b.to_dict()
    diffs: List[str] = []
    for k in da:
        if k in skip:
            continue
        if isinstance(da[k], dict):
            diffs += [f'{k}.{s}' for s in da[k] if da[k][s] != db[k].get(s)]
        elif da[k] != db[k]:
            diffs.append(k)
    return diffs


# ---------------------------------------------------------------------------
# Step plan and the standard candidates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepPlan:
    """Optimizer steps per stage. Candidates of one stage always share the same count (matched-step comparison)."""
    stage1: int = 1000      # A1 calibration screening
    stage2: int = 4000      # A2 / A3 distillation
    stage3: int = 4000      # extension of the best stage-2 candidate (controlled fine-tuning)
    stage4: int = 2000      # A3c / A4 / A5 / A6
    stage5: int = 4000      # A7 compact student
    val_every: int = 250

    def validate(self) -> List[str]:
        return [f'{k}={v} not a multiple of val_every={self.val_every}' for k, v in asdict(self).items()
                if k != 'val_every' and v % self.val_every]


def _dist_losses(**extra: float) -> LossWeights:
    base = dict(gt=1.0, teacher=0.5, structure=0.25, edge=0.25, normal=0.1)
    base.update(extra)
    return LossWeights(**base)


def standard_candidates(steps: StepPlan = StepPlan(), teacher: Optional[str] = 'moge3_vitl') -> Dict[str, CandidateConfig]:
    """The immutable configs known before any measurement. A7 and the stage-3 extension are derived later."""
    ve = steps.val_every
    t_ = lambda **k: TrainSpec(val_every=ve, **k)
    cands = [
        CandidateConfig(
            id='A0', title='Original MoGe-2 ViT-B normal', stage=0, baseline=None,
            hypothesis='Unmodified pretrained student; the reference every learned candidate must beat.',
            model=ModelSpec(), loss=LossWeights(gt=0.0), train=t_(steps=0)),
        CandidateConfig(
            id='A1', title='Global calibration only', stage=1, baseline='A0',
            hypothesis='A zero-initialised bounded global log-scale correction removes the metric-scale bias of the frozen student.',
            model=ModelSpec(global_calib=True),
            loss=LossWeights(gt=1.0, calib=1.0, reg=0.01),
            train=t_(steps=steps.stage1, train_groups=('calib',), lr_new=1e-3)),
        CandidateConfig(
            id='A2', title='Distillation only', stage=2, baseline='A0', teacher=teacher,
            hypothesis='Fine-tuning neck and heads against the teacher and ground truth improves the student without new modules.',
            model=ModelSpec(), loss=_dist_losses(),
            train=t_(steps=steps.stage2, train_groups=('heads',))),
        CandidateConfig(
            id='A3', title='Distillation + global calibration', stage=2, baseline='A2', teacher=teacher,
            hypothesis='Metric calibration complements geometry distillation.',
            model=ModelSpec(global_calib=True), loss=_dist_losses(calib=0.5, reg=0.01),
            train=t_(steps=steps.stage2, train_groups=('heads', 'calib'))),
    ]
    # stage 4: all four share the parent (resolved from dev-validation), the steps and the trainable groups
    loc_train = dict(steps=steps.stage4, train_groups=('calib', 'local'), lr_new=5e-4)
    loc_loss = lambda **k: _dist_losses(calib=0.5, reg=0.02, **k)
    cands += [
        CandidateConfig(
            id='A3c', title='Control: parent continued, no local branch', stage=4, baseline='A3', teacher=teacher,
            parent_rule='best_of:A3,A3ft,A2,A2ft',
            hypothesis='Matched-compute "always off" control: the same extra steps without any local residual.',
            model=ModelSpec(global_calib=True), loss=loc_loss(),
            train=t_(steps=steps.stage4, train_groups=('calib',), lr_new=5e-4)),
        CandidateConfig(
            id='A4', title='Always-on local residual', stage=4, baseline='A3c', teacher=teacher,
            parent_rule='best_of:A3,A3ft,A2,A2ft',
            hypothesis='A bounded spatially varying log-depth residual helps even without gating.',
            model=ModelSpec(global_calib=True, local='always'), loss=loc_loss(), train=t_(**loc_train)),
        CandidateConfig(
            id='A5', title='Full GPSD: risk-aware gated local residual', stage=4, baseline='A4', teacher=teacher,
            parent_rule='best_of:A3,A3ft,A2,A2ft',
            hypothesis='A learned gate supervised by correction risk applies the residual only where it helps, beating always-on and always-off.',
            model=ModelSpec(global_calib=True, local='gated'), loss=loc_loss(risk=0.25), train=t_(**loc_train)),
        CandidateConfig(
            id='A6', title='Gated local residual without risk supervision', stage=4, baseline='A4', teacher=teacher,
            parent_rule='best_of:A3,A3ft,A2,A2ft',
            hypothesis='If A5 does not beat A6 the risk objective contributes nothing.',
            model=ModelSpec(global_calib=True, local='gated'), loss=loc_loss(risk=0.0), train=t_(**loc_train)),
    ]
    return {c.id: c for c in cands}


def derive_stage3(parent: CandidateConfig, steps: StepPlan) -> CandidateConfig:
    """Controlled fine-tuning: the stage-2 winner continues with the top encoder blocks unfrozen at low LR."""
    c = replace(parent, id=f'{parent.id}ft', title=f'{parent.title} (controlled fine-tuning)', stage=3,
                parent=parent.id, parent_rule='', baseline=parent.id, derived_from=parent.id,
                hypothesis=f'Unfreezing the top encoder blocks of {parent.id} with discriminative learning rates helps.',
                train=replace(parent.train, steps=steps.stage3, encoder_blocks=4))
    return c


def derive_compact(best: CandidateConfig, steps: StepPlan) -> CandidateConfig:
    """A7: the recipe of the best configuration on the ViT-S student. ``best`` must be a trained candidate."""
    model = replace(best.model, student='moge2_vits_normal')
    train = replace(best.train, steps=steps.stage5, encoder_blocks=min(best.train.encoder_blocks, 4),
                    train_groups=tuple(sorted(set(best.train.train_groups) | {'heads'})), lr_heads=5e-5, lr_encoder=1e-5)
    return CandidateConfig(
        id='A7', title='MoGe-2 ViT-S efficiency student', stage=5, baseline=None, derived_from=best.id,
        hypothesis=f'The {best.id} recipe distilled into the 35M ViT-S student keeps most of the accuracy at a fraction of the compute.',
        model=model, loss=best.loss, train=train, data=best.data, teacher=best.teacher, parent=None, parent_rule='')


# ---------------------------------------------------------------------------
# Frozen files
# ---------------------------------------------------------------------------

def freeze(directory: Path, c: CandidateConfig) -> Path:
    """Write ``<id>.json`` once. A second call with an identical config is a no-op; a different one raises."""
    errs = problems(c)
    if errs:
        raise ValueError(f'{c.id}: invalid configuration: {errs}')
    path = Path(directory) / f'{c.id}.json'
    blob = {'config': c.to_dict(), 'digest': c.digest(), 'schema': SCHEMA}
    if path.exists():
        old = read_json(path, {})
        if old.get('digest') != c.digest():
            raise RuntimeError(f'{path} is frozen with digest {old.get("digest")} but this config has {c.digest()}')
        return path
    write_json(path, blob)
    return path


def load_frozen(path: Path) -> CandidateConfig:
    blob = read_json(path)
    if not blob:
        raise FileNotFoundError(path)
    c = from_dict(blob['config'])
    if c.digest() != blob.get('digest'):
        raise RuntimeError(f'{path}: stored digest does not match its contents (file was edited after freezing)')
    return c


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------

INITIAL_ENABLED_MODELS = ('moge3_vitl', 'moge2_vitb_normal')

@dataclass(frozen=True)
class CampaignConfig:
    budget_hours: float = 20.0               # global wall clock, from the committed plan
    final_reserve_hours: float = 1.75        # held back for held-out evaluation, export and report
    max_download_gb: float = 150.0           # additional data + model downloads (hard cap)
    max_checkpoint_gb: float = 120.0
    max_teacher_cache_gb: float = 60.0
    gpus: Tuple[int, ...] = (0, 1)
    max_attempts: int = 3                    # per job
    seed: int = 0
    # promotion / rejection (all on development-validation data; the held-out test is never used here)
    min_improvement_rel: float = 0.01        # relative score improvement over the baseline required for promotion
    domain_regression_limit_rel: float = 0.05    # no selection domain may be this much worse than the reference
    reject_after_fraction: float = 0.4       # never reject before this fraction of the planned steps
    min_validations_before_reject: int = 3
    reject_margin_rel: float = 0.03          # rejected when best-so-far is this much worse than the baseline and not improving
    near_tie_rel: float = 0.01               # winners closer than this need a bootstrap CI that excludes zero
    bootstrap_resamples: int = 1000
    teacher_order: Tuple[str, ...] = ('moge3_vitl',)
    enabled_models: Tuple[str, ...] = INITIAL_ENABLED_MODELS
    plan_safety: float = 0.92                # fraction of the training window the step plan may fill
    benchmark_candidates: Tuple[str, ...] = INITIAL_ENABLED_MODELS
    code_version: str = 'v4-gpsd-1'

    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


def campaign_from_dict(d: Dict[str, Any]) -> CampaignConfig:
    names = {f.name for f in fields(CampaignConfig)}
    return CampaignConfig(**{k: _tuples(v) for k, v in d.items() if k in names})


def validate_campaign(c: CampaignConfig) -> List[str]:
    out = []
    from . import registry
    if (len(set(c.enabled_models)) != len(c.enabled_models) or not set(INITIAL_ENABLED_MODELS).issubset(c.enabled_models) or
            not set(c.enabled_models).issubset(registry.REGISTRY) or c.benchmark_candidates != c.enabled_models or
            c.teacher_order != ('moge3_vitl',)):
        out.append('enabled models must be distinct known models, include MoGe-3 and MoGe-2 ViT-B, and match benchmarks and teachers')
    if c.budget_hours <= c.final_reserve_hours:
        out.append('budget_hours must exceed final_reserve_hours')
    if c.max_download_gb < 0 or c.max_checkpoint_gb <= 0 or c.max_teacher_cache_gb < 0:
        out.append('storage limits must be positive')
    if not c.gpus or len(set(c.gpus)) != len(c.gpus):
        out.append('gpus must be a non-empty list of distinct indices')
    if not 0 < c.plan_safety <= 1:
        out.append('plan_safety must be in (0, 1]')
    if c.reject_after_fraction < 0.2:
        out.append('reject_after_fraction < 0.2 would kill candidates on noisy early validation')
    if c.min_validations_before_reject < 2:
        out.append('min_validations_before_reject must be >= 2')
    return out
