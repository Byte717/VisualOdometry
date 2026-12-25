"""VO-Depth P1f heal runner (VOD-E005): heal a relaxed-tied DINOv2-L trunk towards the frozen untied DINOv2-L with
L_heal, then read the P1d probe closure (rule 6). Never downloads anything and never calls torch.cuda.

Plan of record: reasonedIdeas/REASONED_IDEAS.md P1 table row P1f (l.4292), L_heal (l.4363-4364), rule 6 (l.4300-4303),
S0 gate (l.4440); DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md VOD-E005 and Amendment 2
(augmentation, warm-up). The tying maths is tying.py; probe, frame selection, folds and bootstrap are p1.py's own
functions (the VOD-E004 P1d protocol).

Student and teacher
  teacher    untied DINOv2-L, tying.variant('L'): eval mode, every parameter frozen, run under torch.no_grad.
  student    tying.TyingBuilder(base).build(variant(--layout, rank=--rank, mode=m)) over the SAME base modules, with
             m from --init: vanilla -> 'vanilla', aligned -> 'i3', aligned+split -> 'i3split'. Its untied applications
             are the teacher's own frozen modules, so the identical prefix (B0 for F9) is computed once, by the teacher,
             on the one input tensor both models see.
  trainable  per TIED application only: lora_A/lora_B of qkv, proj, fc1, fc2; the four matrix biases; norm1/norm2
             (weight, bias); LayerScale ls1/ls2 (gamma). Frozen: the shared pair matrices, every untied (boundary)
             block, patch and position embedding, CLS/mask tokens, final norm (R15 1.2 rows 2-3; S0 table l.4439).
             Count per tied application at rank r and width d (MLP 4d): 16 d r (LoRA) + 15 d (9 d biases, 4 d norm,
             2 d LayerScale). F9 at r = 64, d = 1024: 18 x (1,048,576 + 15,360) = 19,150,848 trainable parameters.

Loss for one sample (f = student, g = teacher, both after the tap normalisation N = tying.tap_norm(--tap-norm), 'ln' by
default exactly as P1c/P1d use it; tokens are (1 + N_p) x d, CLS first, patch tokens j = 1..N_p):
  term(f, g) = (1/N_p) sum_j [1 - cos(f_j, g_j)]  +  (1/N_p) sum_j ||f_j - g_j||^2 / ||g_j||^2
  L_heal     = sum_{k=1..4} term(tap_k)  +  [1 - cos(f_CLS, g_CLS) at tap 4]  +  w_pair (1/P) sum_p term(pair_p)
  tap k      student tap k (tying.default_taps / the variant's taps: applications 6, 12, 18, 24 for 24 applications)
             against the teacher's tap k (applications 6, 12, 18, 24), as in p1.compare.
  pair p     tied pair (a, b): the student's two applications run on the TEACHER's stream entering block a, against the
             teacher's own blocks a then b on that input (the teacher stream after block b when b = a + 1).
  w_pair     1, mean over the P tied pairs (--pair-weight; the plan fixes neither weight nor reduction: REG detail
             fixed here and recorded in config.json). All parts are 0 when the student equals the teacher.
  Worked example (one token, d = 2, no normalisation): f = (1, 0), g = (2, 0) -> 1 - cos = 0, ||f - g||^2/||g||^2 = 0.25.
The loss is evaluated on --loss-device (cpu by default: "losses on CPU", R15 P4); on MPS the trainable norm1/norm2 run
their autograd on the CPU in fp32 (--mps-ln-fix cpu; the S11 MPS LayerNorm weight-gradient defect, l.3821) and a
device-vs-CPU gradient check runs before the first update (gradient_check: the last tied pair plus every application
after it, so the frozen boundary blocks' backward on the device is covered too).
With the 'ln' tap norm every token has ||g_j||^2 = d (up to eps), so the per-token relative term equals p1.compare's
tensor-level rel_k and is close to 2 (1 - cos_j): L_heal is then dominated by direction; per-token magnitude is
removed by the normalisation, exactly as in the P1c/P1d reads it is meant to restore.

Data (VOD-PREREG Amendment 2): train-bucket frames only (role 'train', group_bucket(dataset, group, 'vod1') in 0-79;
groups disjoint from the probe's dev_select groups, checked), RGB only (no GT is read by the heal). Sample index
s = (update - 1) x accum + micro; the frame is position s mod N of a seeded permutation of the N frames for epoch
s div N; the augmentation draws from numpy default_rng([seed, 0xA06, s]). Both are stateless, so a resumed run sees the
same stream. Augmentation: crop of area fraction a ~ U(0.5, 1.0) of the source with the source aspect kept, at a
uniform position; resize exactly as p1.preprocess to the 1200-token grid p1 uses for that image (p1.token_grid: 30 x 40
for the 4:3 frames); horizontal flip with p = 0.5; colour jitter brightness, contrast, saturation factors ~ U(0.9, 1.1)
in that order, clamp to [0, 1]; ImageNet normalisation. With a = 1, no flip and unit factors the tensor equals
p1.preprocess bit for bit (tested). Teacher and student see the identical tensor (one tensor, one embedding).

Optimisation: AdamW (0.9, 0.999, eps 1e-8), weight decay 0, LR 2e-4 after a linear warm-up over 50 updates
(lr_u = 2e-4 min(1, u/50), u = 1, 2, ...), batch 1 x accumulation 4, up to 3,000 updates, seed 0, MPS fp32,
per-application gradient checkpointing (torch.utils.checkpoint, non-reentrant). CPU only when --device cpu is given.

Stops (VOD-PREREG E005; status in summary.json, exit code 0 complete/truncated, 3 aborted/stopped/nonfinite, 130
interrupted, 1 failed):
  projection  mean s/update over updates 1-20 x 3000 / 3600 > 5.5 h -> keep going with no recipe change; the run ends
              at the 6 h wall cap (accumulated over resumes; a reserve for the final closure read is kept) and is
              'truncated' if it ends before 3,000 updates.
  peak        MPS driver allocation > 12 GB at any sample during updates 1-10 -> abort.
  memory      system free memory < 20 % or swap growth > 768 MiB since this process started -> stop (p1.mac_memory).
  non-finite  a non-finite loss term or gradient norm -> stop before the optimiser step, recorded.
  signals     SIGTERM (and SIGINT unless ignored, e.g. under nohup) -> 'interrupted' with latest.pt saved; a signal
              that arrives during the optimiser step + update counter + log row, or during a checkpoint write and its
              checkpoints.csv row, is deferred to the end of that section (resume never repeats an update).
train_log.csv gets one fsynced row per update. Checkpoints: trainable tensors only (no frozen weight), torch.save of a
dict, loaded with weights_only=True: u0750.pt / u1500.pt / u3000.pt (and final_uNNNN.pt when truncated) hold the
trainable tensors; latest.pt also holds the AdamW state and is rewritten at milestones, every 30 minutes and at any
stop. Every write is listed in checkpoints.csv with its sha256; --resume continues from latest.pt after checking it.
Checkpoint meta records the DINOv2-L sha256 (resume and the closure subcommand refuse other weights) and the
recursive research_reset/vodepth digest (a change across --resume is recorded in summary.json).

Closure reads (HL-1 at 750 and 1,500, the rule-6 read at 3,000 or at the last update of a truncated run): the P1d probe
of p1.py on the healed trunk, with p1d's frame selection (dev_select, bucket 80-89, hashed subset 'vod1-p1d', 240 or
all), 1200 tokens, labels (patch-mean log depth, >= 1 pixel, >= 8 patches), group folds (5, salt 'vod1-probe',
stratified by family), ridge grid {1e-2..1e4} with inner group CV, G = mean per-image SI-log RMSE, and the group
bootstrap (clustered by (family, group), stratified by family, 10,000 draws, seed 20261224) via p1.probe_summary.
G(L) and G(B) come from --p1d-ref when its protocol matches this run's (BLOCKING_KEYS: tokens, tap normalisation,
lambda grid, penalty, number of folds and fold salt, label thresholds, the exact ordered image list with family, group,
fold and labelled-patch count, and the DINOv2-L digest; differing selection arguments that yield the same image list
are reported, not blocking); otherwise they are recomputed (B needs the DINOv2-B weights). closure = (G(B) - G(healed)) / (G(B) - G(L)). Tap fidelity of the healed trunk against L on the same
images (p1.compare: cos_k = mean patch-token cosine after the tap normalisation) gives the healed tap-4 cosine for the
S0 gate bar min(0.95, cos_4 - 0.01) (l.4440).

Rule 6 (verbatim, l.4300-4303): "Healing kill (the only route kill). It applies to a healed trunk that finished its
planned budget, either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap:
(G(B) - G(healed)) / (G(B) - G(L)) >= 0.7. If it fails, try the next milder variant (T22 -> T24 -> F9) once. If all
fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design. If P1f was truncated, not
authorized, or the probe is uninformative, the result is "not decided; GPU S0 and G1 decide"."

CLI (repository root, shared env active):
  python -m research_reset.vodepth.heal run --exp-dir DIR --manifest M [--layout F9] [--rank 64] \
      [--init aligned+split] [--updates 3000] [--max-hours 6] [--p1d-ref DIR] [--device mps] [--resume]
  python -m research_reset.vodepth.heal closure --exp-dir DIR --ckpt PATH [--p1d-ref DIR] [--device mps]
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.data.interface import group_kfold  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

USE_ASSETS = True                       # assets.setup() + its environment(); tests switch the setup() call off
SCRATCH = REPO / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216'
CKPT_ROOT = SCRATCH / 'vod' / 'checkpoints' / 'heal'
INIT_MODES = {'vanilla': 'vanilla', 'aligned': 'i3', 'aligned+split': 'i3split'}
LAYOUTS = ('F9', 'F8', 'T24', 'T22')
TRAIN_BUCKETS = (0, 79)                 # R15 P0.4 / VOD-PREREG §5 train buckets (salt 'vod1')
TRAINABLE_KINDS = ('lora', 'bias', 'norm', 'layerscale')
RULE6_BAR = 0.7
S0_BAR_CAP = 0.95                       # l.4440: tap-4 cosine >= min(0.95, healed value - 0.01)
NEXT_MILDER = {'T22': 'T24', 'T24': 'F9', 'F9': 'F8'}   # rule 6 order; F9 -> F8 is the REG step (VOD-PREREG E005)
GRAD_CHECK_TOL = 1e-2                   # one-pair MPS vs CPU gradient check: relative L2 error per parameter kind
RULE6_TEXT = ('Healing kill (the only route kill). It applies to a healed trunk that finished its planned budget, '
              'either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap: '
              '(G(B) - G(healed)) / (G(B) - G(L)) >= 0.7. If it fails, try the next milder variant (T22 -> T24 -> F9) '
              'once. If all fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design. '
              'If P1f was truncated, not authorized, or the probe is uninformative, the result is "not decided; GPU S0 '
              'and G1 decide".')
NOT_DECIDED = 'not decided; GPU S0 and G1 decide'
EXIT = {'complete': 0, 'truncated': 0, 'aborted': 3, 'stopped': 3, 'nonfinite': 3, 'interrupted': 130, 'failed': 1}
LOG_FIELDS = ['update', 'samples', 'frames', 'loss', 'tap1', 'tap2', 'tap3', 'tap4', 'cos1', 'cos2', 'cos3', 'cos4',
              'rel1', 'rel2', 'rel3', 'rel4', 'cls', 'pair', 'pair_max', 'lr', 'grad_norm', 's_update', 'elapsed_s',
              'mps_current_bytes', 'mps_driver_bytes', 'mps_driver_max_bytes', 'rss_max_bytes', 'phys_footprint_bytes',
              'free_pct', 'swap_used_mib', 'swap_growth_mib']
PROBE_FIELDS = ['config', 'update', 'image', 'dataset', 'group', 'fold', 'lambda', 'g', 'n_patches', 'label_pixels',
                'source']
FID_FIELDS = ['config', 'update', 'image', 'dataset', 'group'] + [f'{m}{k}' for m in ('rel', 'cos', 'cls')
                                                                   for k in range(1, 5)] + ['rel_mean']
CKPT_FIELDS = ['time', 'kind', 'update', 'path', 'bytes', 'sha256', 'with_optimizer', 'elapsed_s']
CLOSURE_FIELDS = ['config', 'update', 'final', 'truncated', 'source', 'n_images', 'G', 'G_ci', 'G_L', 'G_B', 'gap',
                  'gap_ci', 'informative', 'closure', 'closure_ci', 'diff_vs_L', 'diff_vs_L_ci', 'cos1', 'cos2',
                  'cos3', 'cos4', 'rel1', 'rel2', 'rel3', 'rel4', 'cls4', 'ckpt', 'ckpt_sha256', 'seconds', 'time']


class Stop(Exception):
    """A registered stop: kind in {'aborted', 'stopped', 'nonfinite'}."""

    def __init__(self, kind: str, message: str, record: Optional[dict] = None):
        super().__init__(message)
        self.kind, self.record = kind, record or {}


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(path: Path) -> str:
    return T.sha256_file(path)


# --------------------------------------------------------------------------------------------------------------------
# Student, teacher, trainable set
# --------------------------------------------------------------------------------------------------------------------
def make_spec(layout: str, depth: int, rank, init: str, drops: Optional[Sequence[int]] = None,
              f8_untie: Optional[Tuple[int, int]] = None) -> T.TieSpec:
    if init not in INIT_MODES:
        raise ValueError(f'--init {init!r} not in {sorted(INIT_MODES)}')
    name = {'T24': f'T{depth}', 'T22': f'T{depth - 2}'}.get(layout, layout)
    spec = T.variant(name, depth, drops=drops or (), f8_untie=f8_untie, rank=rank, mode=INIT_MODES[init])
    if not spec.pairs:
        raise ValueError(f'layout {layout} has no tied pair: nothing to heal')
    return spec


class CPULayerNorm(nn.LayerNorm):
    """LayerNorm whose autograd runs on the CPU in fp32 when its affine parameters are trained (the S11 MPS LayerNorm
    weight-gradient defect, research_reset/architecture_v1/s11/train.py MPSDinoLayerNorm). Without gradients it is the
    ordinary module on its own device."""

    def forward(self, x):
        if not torch.is_grad_enabled() or not self.weight.requires_grad or x.device.type == 'cpu':
            return super().forward(x)
        out = F.layer_norm(x.float().cpu(), self.normalized_shape, self.weight.float().cpu(), self.bias.float().cpu(),
                           self.eps)
        return out.to(device=x.device, dtype=x.dtype)


def tied_positions(trunk: T.Trunk) -> List[int]:
    """0-based application indices of the tied applications (blocks named in spec.pairs)."""
    tied = {k for p in trunk.spec.pairs for k in p}
    return [i for i, k in enumerate(trunk.spec.blocks) if k in tied]


def pair_positions(trunk: T.Trunk) -> List[Tuple[int, int, int, int]]:
    """(a, b, i_a, i_b): original block indices and the student's 0-based application indices of each tied pair."""
    blocks = list(trunk.spec.blocks)
    return [(a, b, blocks.index(a), blocks.index(b)) for a, b in trunk.spec.pairs]


def apply_ln_fix(student: T.Trunk) -> int:
    """Replace norm1/norm2 of every tied application by CPULayerNorm (same values, new Parameters). Returns count."""
    n = 0
    for i in tied_positions(student):
        app = student.apps[i]
        for name in ('norm1', 'norm2'):
            old = getattr(app, name)
            if isinstance(old, CPULayerNorm):
                continue
            new = CPULayerNorm(old.normalized_shape, eps=old.eps, elementwise_affine=True,
                               device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(old.weight)
                new.bias.copy_(old.bias)
            new.train(old.training)
            setattr(app, name, new)
            n += 1
    return n


def param_kinds(student: T.Trunk) -> Dict[str, str]:
    """name -> kind for every student parameter: lora | bias | norm | layerscale (tied applications), shared (pair
    matrices), boundary (untied blocks) or embed (patch/position embedding, tokens, final norm)."""
    shared_ids = {id(p) for sw in student.shared for p in sw.parameters()}
    tied = set(tied_positions(student))
    kinds = {}
    for name, p in student.named_parameters():
        parts = name.split('.')
        if id(p) in shared_ids:
            kinds[name] = 'shared'
        elif parts[0] == 'apps' and int(parts[1]) in tied:
            leaf, owner = parts[-1], parts[-2]
            if leaf in ('lora_A', 'lora_B'):
                kinds[name] = 'lora'
            elif leaf == 'bias' and owner in T.MATRICES:
                kinds[name] = 'bias'
            elif owner in ('norm1', 'norm2') and leaf in ('weight', 'bias'):
                kinds[name] = 'norm'
            elif owner in ('ls1', 'ls2') and leaf == 'gamma':
                kinds[name] = 'layerscale'
            else:
                raise ValueError(f'unexpected parameter in a tied application: {name}')
        elif parts[0] == 'apps':
            kinds[name] = 'boundary'
        else:
            kinds[name] = 'embed'
    return kinds


def set_trainable(student: T.Trunk, teacher: T.Trunk) -> Dict[str, object]:
    """Freeze everything, then train exactly the TRAINABLE_KINDS. Asserts the split and returns counts."""
    student.requires_grad_(False)
    teacher.requires_grad_(False)
    kinds = param_kinds(student)
    params = dict(student.named_parameters())
    for name, kind in kinds.items():
        params[name].requires_grad_(kind in TRAINABLE_KINDS)
    teacher_ids = {id(p) for p in teacher.parameters()}
    counts: Dict[str, int] = {}
    for name, p in params.items():
        kind = kinds[name]
        counts[kind] = counts.get(kind, 0) + p.numel()
        assert p.requires_grad == (kind in TRAINABLE_KINDS), name
        if p.requires_grad:
            assert id(p) not in teacher_ids, f'trainable {name} is shared with the teacher'
    assert not any(p.requires_grad for p in teacher.parameters()), 'teacher has a trainable parameter'
    trainable = sum(v for k, v in counts.items() if k in TRAINABLE_KINDS)
    return dict(by_kind=counts, trainable=trainable, frozen=sum(counts.values()) - trainable,
                trainable_names=[n for n, k in kinds.items() if k in TRAINABLE_KINDS],
                student_unique_params=student.unique_params(), teacher_unique_params=teacher.unique_params())


def expected_trainable(d: int, hidden: int, rank: int, n_tied_apps: int) -> int:
    """Per tied application: LoRA r (in + out) on qkv (d -> 3d), proj (d -> d), fc1 (d -> h), fc2 (h -> d); biases
    3d + d + h + d; norms 4d; LayerScale 2d."""
    lora = rank * ((d + 3 * d) + (d + d) + (d + hidden) + (hidden + d))
    return n_tied_apps * (lora + (3 * d + d + hidden + d) + 4 * d + 2 * d)


def build_models(base, spec: T.TieSpec, device, ln_fix: bool = False, builder: Optional[T.TyingBuilder] = None):
    """(student, teacher, info) on the base's device; both in eval mode; trainable set applied and asserted."""
    rank = spec.rank if isinstance(spec.rank, int) else 0
    builder = builder or T.TyingBuilder(base, max_cached=max(128, 2 * rank))
    depth = len(base.blocks)
    teacher = builder.build(T.variant('L', depth)).eval()
    student = builder.build(spec).eval()
    n_fix = apply_ln_fix(student) if ln_fix else 0
    info = set_trainable(student, teacher)
    info['ln_fix_modules'] = n_fix
    info['spec'] = T.describe(student)
    info['common_prefix'] = T.common_prefix(student, teacher)
    return student, teacher, info


# --------------------------------------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------------------------------------
def _norm(h: torch.Tensor, kind: str, final_norm, loss_device) -> torch.Tensor:
    if kind == 'final':                       # the frozen final norm stays on its own device
        return T.tap_norm(h, kind, final_norm).to(loss_device)
    return T.tap_norm(h.to(loss_device), kind)


def token_terms(f: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patch tokens of (B, 1 + N, d) tensors: mean over tokens of 1 - cos and of ||f - g||^2 / ||g||^2."""
    fp, gp = f[:, 1:], g[:, 1:]
    one_minus_cos = (1 - F.cosine_similarity(fp, gp, dim=-1)).mean()
    rel = (((fp - gp) ** 2).sum(-1) / (gp ** 2).sum(-1).clamp_min(1e-30)).mean()
    return one_minus_cos, rel


@torch.no_grad()
def teacher_states(teacher: T.Trunk, x: torch.Tensor) -> List[torch.Tensor]:
    """states[i] = teacher stream after i applications (states[0] = embedding)."""
    h = teacher.embed(x)
    states = [h]
    for app in teacher.apps:
        h = app(h)
        states.append(h)
    return states


def _apply(app, h, ckpt: bool):
    if ckpt and torch.is_grad_enabled():
        return grad_checkpoint(app, h, use_reentrant=False, preserve_rng_state=False)   # no stochastic layer (eval)
    return app(h)


def student_taps(student: T.Trunk, teacher: T.Trunk, states: Sequence[torch.Tensor], x: torch.Tensor, ckpt: bool,
                 reuse_prefix: bool = True) -> List[torch.Tensor]:
    """Student taps. With reuse_prefix the identical leading applications (same module objects) are taken from the
    teacher's states; otherwise the student embeds the same tensor x itself and runs every application."""
    start = T.common_prefix(student, teacher) if reuse_prefix else 0
    out = {t: states[t] for t in student.taps if t <= start}
    h = states[start] if reuse_prefix else student.embed(x)
    for i in range(start, max(student.taps)):
        h = _apply(student.apps[i], h, ckpt)
        if i + 1 in student.taps:
            out[i + 1] = h
    return [out[t] for t in student.taps]


def heal_loss(student: T.Trunk, teacher: T.Trunk, x: torch.Tensor, norm: str = 'ln', pair_weight: float = 1.0,
              ckpt: bool = True, loss_device=None, reuse_prefix: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """L_heal for one input tensor x (1, 3, H, W) already on the model device (module docstring). Returns the loss
    (on loss_device) and its terms as floats."""
    loss_device = torch.device(loss_device) if loss_device is not None else x.device
    final = teacher.norm
    states = teacher_states(teacher, x)
    ref = [_norm(states[t], norm, final, loss_device) for t in teacher.taps]
    taps = student_taps(student, teacher, states, x, ckpt, reuse_prefix)
    if len(taps) != len(ref):
        raise ValueError(f'student has {len(taps)} taps, teacher {len(ref)}')
    terms: Dict[str, float] = {}
    total = None
    f_last = None
    for k, (t, g) in enumerate(zip(taps, ref), 1):
        f = _norm(t, norm, final, loss_device)
        omc, rel = token_terms(f, g)
        part = omc + rel
        total = part if total is None else total + part
        terms[f'tap{k}'] = float(part.detach())
        terms[f'cos{k}'] = 1.0 - float(omc.detach())
        terms[f'rel{k}'] = float(rel.detach())
        f_last = f
    cls = 1 - F.cosine_similarity(f_last[:, 0], ref[-1][:, 0], dim=-1).mean()
    total = total + cls
    terms['cls'] = float(cls.detach())
    pairs = pair_positions(student)
    if pair_weight and pairs:
        parts = []
        for a, b, ia, ib in pairs:
            h_in = states[a]                                  # teacher stream entering original block a
            if b == a + 1:
                target = states[b + 1]
            else:                                             # a dropped block sits between a and b (T22)
                with torch.no_grad():
                    target = teacher.apps[b](teacher.apps[a](h_in))
            out = _apply(student.apps[ib], _apply(student.apps[ia], h_in, ckpt), ckpt)
            omc, rel = token_terms(_norm(out, norm, final, loss_device), _norm(target, norm, final, loss_device))
            parts.append(omc + rel)
        stacked = torch.stack(parts)
        pair = stacked.mean()
        total = total + pair_weight * pair
        terms['pair'] = float(pair.detach())
        terms['pair_max'] = float(stacked.detach().max())
    else:
        terms['pair'] = terms['pair_max'] = 0.0
    terms['loss'] = float(total.detach())
    return total, terms


def gradient_check(student: T.Trunk, teacher: T.Trunk, x: torch.Tensor, norm: str = 'ln',
                   tol: float = GRAD_CHECK_TOL) -> dict:
    """Device-vs-CPU gradient check on one sample, run before the first update.

    Segment: the LAST tied pair (a, b) at student applications ia, ib = ia + 1, fed with the teacher's stream entering
    block a, followed by every remaining application up to the last tap (for F9: B17, B18, then the frozen boundary
    blocks B19..B23). Loss = pair term (as in heal_loss) + term(tap k) for every student tap produced inside the
    segment + (1 - cos) of CLS at the last tap, against the teacher's taps. The gradients of the segment's trainable
    parameters on the model device are compared with a CPU fp32 copy of the same applications: relative L2 error
    sqrt(sum (g_dev - g_cpu)^2 / sum g_cpu^2) per parameter kind must be <= tol.
    Review fix: the original check covered one pair's own term only, so a device backward defect in the INPUT gradient
    of the frozen boundary blocks (their LayerNorms keep running on MPS; the S11 defect was only characterised for
    trainable weights) would have gone unnoticed although every tap-4 gradient flows through them."""
    a, b, ia, ib = pair_positions(student)[-1]
    last = max(student.taps)
    seg = list(range(ia, last))
    taps = [(k, t) for k, t in enumerate(student.taps) if t - 1 >= ia]   # tap t = output of application t - 1
    final = teacher.norm
    with torch.no_grad():
        states = teacher_states(teacher, x)
        h_in = states[a]
        target = states[b + 1] if b == a + 1 else teacher.apps[b](teacher.apps[a](h_in))
        tgt_n = _norm(target, norm, final, 'cpu').detach()
        refs = {k: _norm(states[teacher.taps[k]], norm, final, 'cpu').detach() for k, _ in taps}
    del states

    def grads(apps, h, fnorm):
        for app in apps:
            for p in app.parameters():
                p.grad = None
        outs = {}
        for i, app in zip(seg, apps):
            h = app(h)
            outs[i] = h
        omc, rel = token_terms(_norm(outs[ib], norm, fnorm, 'cpu'), tgt_n)
        total = omc + rel
        f_last = None
        for k, t in taps:
            f = _norm(outs[t - 1], norm, fnorm, 'cpu')
            omc, rel = token_terms(f, refs[k])
            total = total + omc + rel
            f_last = f
        total = total + (1 - F.cosine_similarity(f_last[:, 0], refs[taps[-1][0]][:, 0], dim=-1).mean())
        total.backward()
        res = {}
        for i, app in zip(seg, apps):
            for n, p in app.named_parameters():
                if p.requires_grad:
                    res[f'apps.{i}.{n}'] = p.grad.detach().cpu().double().clone()
                    p.grad = None
        return res, float(total.detach())

    dev_apps = [student.apps[i] for i in seg]
    g_dev, l_dev = grads(dev_apps, h_in, final)
    cpu_apps = [copy.deepcopy(app).cpu().float() for app in dev_apps]     # one at a time: bounded device memory
    g_cpu, l_cpu = grads(cpu_apps, h_in.detach().cpu().float(), copy.deepcopy(final).cpu().float())
    del cpu_apps
    kinds = param_kinds(student)
    by: Dict[str, List[float]] = {}
    for k in g_cpu:
        kind = kinds.get(k, 'other')
        num, den = by.get(kind, [0.0, 0.0])
        by[kind] = [num + float(((g_dev[k] - g_cpu[k]) ** 2).sum()), den + float((g_cpu[k] ** 2).sum())]
    rel = {k: math.sqrt(n / d) if d > 0 else (0.0 if n == 0 else float('inf')) for k, (n, d) in by.items()}
    ok = bool(rel) and set(g_dev) == set(g_cpu) and all(v <= tol for v in rel.values())
    return dict(pair=[a, b], applications=[seg[0] + 1, seg[-1] + 1], taps=[t for _, t in taps],
                device=str(x.device), loss_device=l_dev, loss_cpu=l_cpu, n_params=len(g_cpu), rel_l2_by_kind=rel,
                tolerance=tol, passed=ok)


def lr_at(update: int, base_lr: float, warmup: int) -> float:
    """1-based update u: base * min(1, u / warmup) (linear warm-up, then constant)."""
    return base_lr * min(1.0, update / warmup) if warmup > 0 else base_lr


# --------------------------------------------------------------------------------------------------------------------
# Data and augmentation
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AugConfig:
    area: Tuple[float, float] = (0.5, 1.0)
    flip_p: float = 0.5
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.1
    enabled: bool = True


IDENTITY_AUG = AugConfig(area=(1.0, 1.0), flip_p=0.0, brightness=0.0, contrast=0.0, saturation=0.0)


def load_rgb(path: Path) -> np.ndarray:
    """The rgb array exactly as p1.load_npz returns it (HxWx3), without reading depth or any other label."""
    with np.load(path, allow_pickle=False) as z:
        rgb = np.asarray(z['rgb'])
    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f'{path}: rgb shape {rgb.shape}')
    return rgb


def augment(rgb: np.ndarray, tokens: int, rng: np.random.Generator, aug: AugConfig = AugConfig(),
            patch: int = 14) -> Tuple[torch.Tensor, dict]:
    """Seeded random resized crop (aspect kept) + flip + mild colour jitter, then p1's resize and normalisation to the
    token grid p1.token_grid(H, W, tokens) of the full image. Returns (x (1, 3, 14 h_p, 14 w_p), parameters)."""
    H, W = rgb.shape[:2]
    hp, wp = P.token_grid(H, W, tokens)
    if aug.enabled:
        a = float(rng.uniform(aug.area[0], aug.area[1]))
        s = math.sqrt(a)
        ch, cw = max(1, min(H, int(round(H * s)))), max(1, min(W, int(round(W * s))))
        y0 = int(rng.integers(0, H - ch + 1))
        x0 = int(rng.integers(0, W - cw + 1))
        flip = bool(rng.random() < aug.flip_p)
        fb = float(rng.uniform(1 - aug.brightness, 1 + aug.brightness))
        fc = float(rng.uniform(1 - aug.contrast, 1 + aug.contrast))
        fs = float(rng.uniform(1 - aug.saturation, 1 + aug.saturation))
    else:
        a, ch, cw, y0, x0, flip, fb, fc, fs = 1.0, H, W, 0, 0, False, 1.0, 1.0, 1.0
    crop = rgb[y0:y0 + ch, x0:x0 + cw]
    x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].to(torch.float32)
    if rgb.dtype == np.uint8:
        x = x / 255.0
    x = F.interpolate(x, size=(hp * patch, wp * patch), mode='bilinear', align_corners=False, antialias=True)
    if flip:
        x = x.flip(-1)
    if (fb, fc, fs) != (1.0, 1.0, 1.0):
        lum = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        x = x * fb
        x = x * fc + (x * lum).sum(1, keepdim=True).mean() * (1 - fc)
        x = x * fs + (x * lum).sum(1, keepdim=True) * (1 - fs)
        x = x.clamp(0.0, 1.0)
    mean = torch.tensor(P.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(P.STD).view(1, 3, 1, 1)
    params = dict(area=a, crop=[y0, x0, ch, cw], flip=flip, brightness=fb, contrast=fc, saturation=fs, grid=[hp, wp])
    return (x - mean) / std, params


class TrainStream:
    """Stateless seeded sample stream over the train frames (module docstring)."""

    def __init__(self, frames: Sequence[P.Frame], tokens: int, seed: int, aug: AugConfig = AugConfig()):
        if not frames:
            raise ValueError('no train frames')
        self.frames = sorted(frames, key=lambda f: f.id)
        self.tokens, self.seed, self.aug = tokens, int(seed), aug
        self._epoch, self._perm = None, None

    def frame_at(self, s: int) -> P.Frame:
        e, pos = divmod(int(s), len(self.frames))
        if e != self._epoch:
            self._perm = np.random.default_rng([self.seed, 0x5EED, e]).permutation(len(self.frames))
            self._epoch = e
        return self.frames[int(self._perm[pos])]

    def sample(self, s: int) -> Tuple[P.Frame, torch.Tensor, dict]:
        f = self.frame_at(s)
        x, params = augment(load_rgb(f.path), self.tokens, np.random.default_rng([self.seed, 0xA06, int(s)]), self.aug)
        return f, x, params


# --------------------------------------------------------------------------------------------------------------------
# Memory guards
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class GuardLimits:
    abort_driver_bytes: Optional[float] = 12e9     # VOD-PREREG E005 / l.4292: abort above 12 GB before update 10
    abort_before_update: int = 10                  # updates 1..10 are checked against abort_driver_bytes
    max_mem_bytes: Optional[float] = 24e9          # p1 --max-rss-gb default: whole-run cap on max RSS and MPS driver
    min_free_pct: Optional[float] = 20.0           # l.4142
    max_swap_growth_mib: Optional[float] = 768.0   # l.4142
    swap0_mib: Optional[float] = None


def memory_reading(device, with_system: bool = True) -> dict:
    """backend.memory_report (max RSS; MPS current and driver allocation) + physical footprint (macOS task_info via
    memprofile.process_memory) + p1.mac_memory (swap used MiB, system free %)."""
    rep = backend.memory_report(device)
    try:
        from research_reset.vodepth import memprofile
        rep['phys_footprint_bytes'] = memprofile.process_memory().get('footprint')
    except Exception:           # noqa: BLE001  (unreadable is recorded as missing, never fatal)
        rep['phys_footprint_bytes'] = None
    if with_system:
        rep['swap_used_mib'], rep['free_pct'] = P.mac_memory()
    return rep


def guard_decision(reading: dict, limits: GuardLimits, update: int) -> Optional[Tuple[str, str]]:
    """(status kind, message) when a registered stop fires for a reading taken during `update` (1-based), else None.
    Missing readings never fire."""
    drv = reading.get('mps_driver_allocated_bytes')
    if (limits.abort_driver_bytes is not None and drv is not None and update <= limits.abort_before_update
            and drv > limits.abort_driver_bytes):
        return 'aborted', (f'MPS driver allocation {drv / 1e9:.2f} GB > {limits.abort_driver_bytes / 1e9:.1f} GB at '
                           f'update {update} (<= {limits.abort_before_update})')
    if limits.max_mem_bytes is not None:
        for key in ('process_max_rss_bytes', 'mps_driver_allocated_bytes'):
            v = reading.get(key)
            if v is not None and v > limits.max_mem_bytes:
                return 'aborted', f'{key} {v / 1e9:.2f} GB > {limits.max_mem_bytes / 1e9:.1f} GB'
    free = reading.get('free_pct')
    if limits.min_free_pct is not None and free is not None and free < limits.min_free_pct:
        return 'stopped', f'system free memory {free}% < {limits.min_free_pct}%'
    swap = reading.get('swap_used_mib')
    if (limits.max_swap_growth_mib is not None and swap is not None and limits.swap0_mib is not None
            and swap - limits.swap0_mib > limits.max_swap_growth_mib):
        return 'stopped', f'swap grew {swap - limits.swap0_mib:.0f} MiB > {limits.max_swap_growth_mib:.0f} MiB'
    return None


# --------------------------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------------------------
def trainable_state(student: T.Trunk) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in student.named_parameters() if p.requires_grad}


def _to_cpu(o):
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().clone()
    if isinstance(o, dict):
        return {k: _to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_to_cpu(v) for v in o)
    return o


def save_checkpoint(path: Path, student: T.Trunk, meta: dict, optimizer=None) -> Tuple[int, str]:
    """Atomic torch.save of {'format', 'trainable': {name: tensor}, 'optimizer': AdamW state_dict or None, 'meta'}.
    Returns (bytes, sha256)."""
    obj = dict(format='vod-heal-ckpt-v1', trainable=trainable_state(student),
               optimizer=None if optimizer is None else _to_cpu(optimizer.state_dict()), meta=meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(obj, part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, path)
    return path.stat().st_size, sha256_file(path)


def load_checkpoint(path: Path, student: T.Trunk, optimizer=None) -> dict:
    """Weights-only load; the trainable names and shapes must match exactly. Returns meta."""
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if obj.get('format') != 'vod-heal-ckpt-v1':
        raise ValueError(f'{path}: not a heal checkpoint')
    params = {n: p for n, p in student.named_parameters() if p.requires_grad}
    state = obj['trainable']
    if set(state) != set(params):
        raise ValueError(f'{path}: trainable names differ ({len(set(state) ^ set(params))} mismatches)')
    with torch.no_grad():
        for n, p in params.items():
            if tuple(state[n].shape) != tuple(p.shape):
                raise ValueError(f'{path}: shape of {n} {tuple(state[n].shape)} != {tuple(p.shape)}')
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))
    if optimizer is not None:
        if obj.get('optimizer') is None:
            raise ValueError(f'{path} holds no optimiser state; resume needs latest.pt')
        optimizer.load_state_dict(obj['optimizer'])
    return obj.get('meta', {})


def check_weights_meta(meta: dict, weights_l_sha: Optional[str], path) -> None:
    """The trainable tensors are deltas on top of one DINOv2-L (the shared matrices are built from it), so a checkpoint
    is only meaningful on the base it was trained from. Checkpoints written before this field existed pass."""
    got = meta.get('weights_l_sha256')
    if got and weights_l_sha and got != weights_l_sha:
        raise ValueError(f'{path}: trained on DINOv2-L sha256 {got[:12]}, this run loads {weights_l_sha[:12]}')


# --------------------------------------------------------------------------------------------------------------------
# Probe protocol (VOD-E004 P1d) and closure
# --------------------------------------------------------------------------------------------------------------------
PROTOCOL_KEYS = ('tokens', 'tap_norm', 'lambdas', 'ridge_penalty', 'folds', 'fold_salt', 'min_pixels', 'min_patches',
                 'draws', 'boot_seed', 'subset_salt', 'n_images', 'pool', 'balance', 'roles', 'bucket_range',
                 'no_bucket_filter', 'ids_file', 'group_field')


def _lambdas(text) -> List[float]:
    return [float(v) for v in str(text).split(',') if str(v).strip()]


def protocol_params(cfg: dict) -> dict:
    """Canonical probe parameters from a p1d config.json (vars(args)) or from this runner's own args (same names)."""
    out = {}
    for k in PROTOCOL_KEYS:
        v = cfg.get(k)
        if k == 'lambdas':
            v = _lambdas(v)
        elif k == 'roles':
            v = [r for r in str(v or '').split(',') if r]
        elif k in ('pool', 'ids_file', 'group_field'):
            v = None if v in (None, '') else str(v)
        elif k in ('balance', 'no_bucket_filter'):
            v = bool(v)
        out[k] = v
    return out


# What determines a per-image G given the trunk: these must match for --p1d-ref values to be reused. The selection
# arguments (salt, n_images, pool, roles, buckets, ...) act only through the resulting image list, which is compared
# exactly (ids in order, family, group, fold, labelled-patch count); their differences are reported, not blocking
# (e.g. E004 run with --n-images 104 when exactly 104 dev_select frames exist).
BLOCKING_KEYS = ('tokens', 'tap_norm', 'lambdas', 'ridge_penalty', 'folds', 'fold_salt', 'min_pixels', 'min_patches',
                 'images', 'weights_l_sha256')


def protocol_hash(proto: dict) -> str:
    """sha256 of the blocking part of a probe protocol."""
    core = {k: proto.get(k) for k in BLOCKING_KEYS}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class ProbeSet:
    items: List[P.Item]                 # prepared (with targets), in p1d order
    keep: List[P.Item]                  # >= min_patches labelled patches
    folds: List[int]
    groups: List[str]
    fams: List[str]
    excluded: List[dict]
    failures: List[dict]
    skipped: List[dict]
    frames_eligible: int

    @property
    def ids(self) -> List[str]:
        return [it.frame.id for it in self.keep]

    def image_rows(self) -> List[list]:
        return [[it.frame.id, it.frame.dataset, it.frame.group, int(f), int(len(it.y))]
                for it, f in zip(self.keep, self.folds)]


def probe_args(args) -> dict:
    """This run's probe settings under p1d's argument names (the E004 protocol; defaults equal p1d's)."""
    return dict(tokens=args.tokens, tap_norm=args.tap_norm, lambdas=args.lambdas, ridge_penalty=args.ridge_penalty,
                folds=args.folds, fold_salt=args.fold_salt, min_pixels=args.min_pixels, min_patches=args.min_patches,
                draws=args.draws, boot_seed=args.boot_seed, subset_salt=args.probe_salt, n_images=args.probe_n_images,
                pool=None, balance=False, roles='dev_select', bucket_range=f'{P.DEV_SELECT[0]}-{P.DEV_SELECT[1]}',
                no_bucket_filter=False, ids_file=None, group_field=None)


def select_probe(manifest: Path, pa: dict) -> ProbeSet:
    """p1.main's p1d frame selection and preparation, then run_p1d's keep / folds."""
    skipped: List[dict] = []
    lo, hi = (int(v) for v in pa['bucket_range'].split('-'))
    frames = P.load_frames(manifest, None, (lo, hi), [r for r in pa['roles'].split(',') if r], None, P.SALT, None,
                           skipped)
    eligible = len(frames)
    pool = (P.balanced_subset if pa['balance'] else P.hashed_subset)(frames, pa['pool'] or pa['n_images'],
                                                                     pa['subset_salt'])
    frames = pool[:pa['n_images']] if pa['n_images'] else pool
    items, failures = P.prepare(frames, pa['tokens'], True, pa['min_pixels'])
    keep = [it for it in items if it.y is not None and len(it.y) >= pa['min_patches']]
    kept = {it.frame.id for it in keep}
    excluded = [dict(id=it.frame.id, labelled_patches=0 if it.y is None else int(len(it.y)))
                for it in items if it.frame.id not in kept]
    groups = [it.frame.group for it in keep]
    fams = [it.frame.dataset for it in keep]
    n_groups = len(set(zip(fams, groups)))
    if n_groups < pa['folds']:
        raise ValueError(f'probe: {n_groups} groups < {pa["folds"]} folds')
    folds = group_kfold(groups, pa['folds'], salt=pa['fold_salt'], strata=fams)
    return ProbeSet(items, keep, folds, groups, fams, excluded, failures, skipped, eligible)


def my_protocol(pa: dict, probe: ProbeSet, weights_sha: Dict[str, Optional[str]]) -> dict:
    proto = protocol_params(pa)
    proto['images'] = probe.image_rows()
    proto['weights_l_sha256'] = weights_sha.get('l')
    return proto


def load_p1d_ref(ref: Optional[Path], mine: dict, weights_b_sha: Optional[str] = None) -> dict:
    """Per-image G(L) and G(B) (and every other config) from an E004 p1d run directory, if its protocol matches this
    run's exactly. Returns dict(status 'match' | 'mismatch' | 'none' | 'error', reason, per {config: {id: g}},
    differences, hashes)."""
    out = dict(status='none', reason='no --p1d-ref', per={}, differences=[], dir=None if ref is None else str(ref))
    if ref is None:
        return out
    try:
        ref = Path(ref)
        cfg = json.loads((ref / 'config.json').read_text())
        env = json.loads((ref / 'environment.json').read_text()) if (ref / 'environment.json').exists() else {}
        summ = json.loads((ref / 'summary.json').read_text()) if (ref / 'summary.json').exists() else {}
        rows = P.read_csv(ref / 'per_image.csv')
    except Exception as e:      # noqa: BLE001  (recorded; the references are then recomputed)
        out.update(status='error', reason=f'{type(e).__name__}: {e}')
        return out
    per: Dict[str, Dict[str, float]] = {}
    order: Dict[str, List[str]] = {}
    meta: Dict[str, Dict[str, list]] = {}
    for r in rows:              # later rows win (p1d --resume re-runs), first position kept (p1d keep order)
        c, i = r['config'], r['image']
        if i not in per.setdefault(c, {}):
            order.setdefault(c, []).append(i)
        per[c][i] = float(r['g'])
        meta.setdefault(c, {})[i] = [i, r.get('dataset', ''), r.get('group', ''), int(r['fold']),
                                     int(r['n_patches'])]
    theirs = protocol_params(cfg)
    theirs['images'] = [meta['L'][i] for i in order.get('L', [])]
    theirs['weights_l_sha256'] = (env.get('weights', {}).get('dinov2_vitl14') or {}).get('sha256')
    diffs = [k for k in BLOCKING_KEYS if mine.get(k) != theirs.get(k)]
    info = [k for k in sorted(set(mine) | set(theirs)) if k not in BLOCKING_KEYS and mine.get(k) != theirs.get(k)]
    if cfg.get('cmd') not in (None, 'p1d'):
        diffs.insert(0, f'cmd={cfg.get("cmd")}')
    b_sha = (env.get('weights', {}).get('dinov2_vitb14') or {}).get('sha256')
    if weights_b_sha and b_sha and weights_b_sha != b_sha:
        diffs.append('weights_b_sha256')
    out.update(differences=diffs, selection_differences=info, hash_mine=protocol_hash(mine),
               hash_ref=protocol_hash(theirs),
               ref_status=summ.get('status'), weights_b_sha256=b_sha,
               configs=sorted(per))
    if diffs:
        out.update(status='mismatch', reason=f'protocol differs in {diffs}')
        return out
    ids = [row[0] for row in mine['images']]
    out['per'] = {c: v for c, v in per.items() if all(i in v for i in ids)}
    out.update(status='match', reason='protocol hash equal')
    return out


@torch.no_grad()
def fidelity_rows(trunk: T.Trunk, teacher: T.Trunk, probe: ProbeSet, device, norm: str) -> List[dict]:
    """p1.compare of the trunk's normalised taps against untied L on each probe image."""
    rows = []
    for it in probe.keep:
        x = it.x.to(device)
        states = teacher_states(teacher, x)
        refs = [P.norm_tap(states[t], norm, teacher.norm) for t in teacher.taps]
        taps = student_taps(trunk, teacher, states, x, ckpt=False)
        rows.append(dict(image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                         **P.compare([P.norm_tap(t, norm, teacher.norm) for t in taps], refs)))
    return rows


def probe_g(trunk: T.Trunk, probe: ProbeSet, pa: dict, device) -> dict:
    """p1d's per-image probe for one trunk: p1.extract_features + p1.RidgeProbe.fit_predict on the same folds."""
    ridge = P.RidgeProbe(_lambdas(pa['lambdas']), penalty=pa['ridge_penalty'])
    t0 = time.time()
    X = [P.extract_features(trunk, it, device, pa['tap_norm']) for it in probe.keep]
    fx = time.time() - t0
    res = ridge.fit_predict(X, [it.y for it in probe.keep], probe.folds)
    del X
    gc.collect()
    res['features_seconds'], res['probe_seconds'] = fx, time.time() - t0 - fx
    return res


def closure_table(per: Dict[str, Dict[str, float]], probe: ProbeSet, pa: dict) -> dict:
    """p1.probe_summary (same G, bootstrap, CIs and closure as p1d) over L, B and every healed read."""
    s = P.probe_summary(per, probe.ids, probe.groups, pa['draws'], pa['boot_seed'], None, {}, (0,),
                        strata=probe.fams)
    for k in ('rule4', 'rule4_primary', 'notes'):
        s.pop(k, None)
    return s


def rule6(final_read: Optional[dict], truncated: bool, layout: str, target: int) -> dict:
    """Rule 6 applied verbatim to the read of the trunk that finished its budget (module docstring)."""
    out = dict(rule=RULE6_TEXT, bar=RULE6_BAR, planned_updates=target, truncated=bool(truncated))
    if final_read is None:
        out.update(decision=NOT_DECIDED, reason='no final closure read (run stopped or probe not available)')
        return out
    cl, gap = final_read.get('closure'), final_read.get('gap') or {}
    out.update(update=final_read.get('update'), closure=cl, gap=gap)
    if truncated:
        out.update(decision=NOT_DECIDED, reason=f'P1f truncated at update {final_read.get("update")} of {target}')
    elif not gap or gap.get('point') is None:
        out.update(decision=NOT_DECIDED, reason='probe gap G(B) - G(L) not available')
    elif not gap.get('informative'):
        out.update(decision=NOT_DECIDED, reason='probe uninformative: the 95% CI of G(B) - G(L) includes 0')
    elif gap['point'] <= 0:
        out.update(decision=NOT_DECIDED, reason='anomalous probe: G(B) < G(L) with a CI excluding 0; closure undefined')
    elif cl is None or cl.get('point') is None or not math.isfinite(cl['point']):
        out.update(decision=NOT_DECIDED, reason='closure not computable')
    elif cl['point'] >= RULE6_BAR:
        out.update(decision='pass', reason=f'closure {cl["point"]:.4f} >= {RULE6_BAR}')
    else:
        nxt = NEXT_MILDER.get(layout)
        route = 'not decided until the next milder variant runs (VOD-PREREG E005)'
        if layout == 'F9':
            text = 'F9 failed; F8 not run (cap; owner ruling 6)'
        elif nxt is None:           # review fix: F8 has no successor ("next milder variant None not run here")
            text = f'{layout} failed; no milder variant follows {layout} in the registered order'
            route = ('rule 6: if all variants fail, the tied route stops; report this and ask the owner about a '
                     'DINOv2-B-width design')
        else:
            text = f'{layout} failed; next milder variant {nxt} not run here'
        out.update(decision='fail', reason=f'closure {cl["point"]:.4f} < {RULE6_BAR}', record=text, route=route)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------------------------------
def _parse_cell(v):
    """A CsvSink cell back to a value: '' -> None, JSON numbers/lists, else the string."""
    if v is None or v == '':
        return None
    try:
        return json.loads(v)
    except ValueError:
        return v


def _parse_ints(text) -> List[int]:
    return sorted({int(v) for v in str(text).split(',') if str(v).strip()})


def core_config(args) -> dict:
    """Settings that must not change across --resume."""
    skip = {'resume', 'stop_after_updates', 'cmd', 'func'}
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in skip}


class Healer:
    def __init__(self, args, exp_dir: Path, base_env: Optional[dict] = None, record_dir: Optional[Path] = None):
        """exp_dir holds the result tables (train_log, checkpoints, closure, per_image); record_dir (default exp_dir)
        holds this invocation's environment.json, frames.csv, probe_protocol.json and progress.json, so a later
        `closure` invocation never rewrites the run's own records."""
        self.args = args
        self.out = Path(exp_dir)
        self.rec = Path(record_dir) if record_dir is not None else self.out
        self.base_env = base_env or {}
        self.t_process = time.time()
        self.state = dict(update=0, elapsed_before=0.0, s_updates=[], projection=None, reads_done=[],
                          truncated=False, stops=[])
        self.status = 'failed'
        self.result: Dict[str, object] = {}
        self.ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else CKPT_ROOT / self.out.name
        self.sinks: Dict[str, P.CsvSink] = {}
        self.read_reserve_s = float(args.read_reserve_min) * 60.0
        self.mem_max = dict(mps_driver=0, mps_current=0, phys_footprint=0)
        self.code_digest: Optional[str] = None
        # SIGTERM / SIGINT: raised as KeyboardInterrupt, but deferred inside critical sections (optimiser step + state
        # and log update; checkpoint writes), so a stop never leaves stepped weights recorded at the previous update
        self._defer = 0
        self._pending_signal: Optional[str] = None
        self._closing = False

    @contextlib.contextmanager
    def critical(self):
        """Signals arriving inside are raised (as KeyboardInterrupt) when the outermost critical section ends."""
        self._defer += 1
        try:
            yield
        finally:
            self._defer -= 1
        if self._pending_signal and not self._defer and not self._closing:
            sig, self._pending_signal = self._pending_signal, None
            raise KeyboardInterrupt(sig)

    def on_signal(self, signum, frame):
        """No printing here: a handler that writes while the interrupted code is writing to the same buffered stream
        raises 'reentrant call'."""
        name = signal.Signals(signum).name
        if self._defer or self._closing:
            self._pending_signal = self._pending_signal or f'{name} (deferred to the end of a critical section)'
            return
        raise KeyboardInterrupt(name)

    # -- records ------------------------------------------------------------------------------------------------
    def log(self, msg: str):
        print(f'[{_now()} u={self.state["update"]}] {msg}', flush=True)

    def sink(self, name: str, fields: Sequence[str]) -> P.CsvSink:
        if name not in self.sinks:
            self.sinks[name] = P.CsvSink(self.out / name, fields)
        return self.sinks[name]

    def elapsed(self) -> float:
        return self.state['elapsed_before'] + (time.time() - self.t_process)

    def progress(self, **kw):
        P.atomic_json(self.rec / 'progress.json', dict(time=_now(), update=self.state['update'],
                                                       elapsed_s=self.elapsed(), status=self.status, **kw))

    # -- setup --------------------------------------------------------------------------------------------------
    def setup(self):
        a = self.args
        if a.device not in ('mps', 'cpu'):
            raise ValueError('--device must be mps or cpu (never cuda)')
        self.device = backend.select_device(a.device)          # raises if MPS is unavailable: no silent fallback
        if self.device.type == 'cpu':
            self.log('device cpu: requested explicitly with --device cpu (not a fallback)')
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        self.loss_device = torch.device('cpu') if a.loss_device == 'cpu' else self.device
        self.limits = GuardLimits(
            abort_driver_bytes=None if a.abort_gb is None or a.abort_gb < 0 else a.abort_gb * 1e9,
            abort_before_update=a.abort_before,
            max_mem_bytes=None if a.max_mem_gb is None or a.max_mem_gb < 0 else a.max_mem_gb * 1e9,
            min_free_pct=None if a.min_free_pct < 0 else a.min_free_pct,
            max_swap_growth_mib=None if a.max_swap_growth_mib < 0 else a.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        # weights (never downloaded)
        self.weights_l = P.find_weights(a.weights_l, P.DEFAULT_L, 'VOD_DINOV2_L')
        if self.weights_l is None:
            raise FileNotFoundError(f'DINOv2-L weights not found (--weights-l {a.weights_l}, $VOD_DINOV2_L, '
                                    f'{[str(d) for d in P.DEFAULT_L]}); this tool never downloads')
        self.weights_b = P.find_weights(a.weights_b, P.DEFAULT_B, 'VOD_DINOV2_B')
        if self.weights_b is None and a.weights_b:
            raise FileNotFoundError(f'--weights-b {a.weights_b} does not exist')
        # frames: train (heal) and dev_select (probe); disjoint groups
        skipped: List[dict] = []
        self.train_frames = P.load_frames(Path(a.manifest), None, TRAIN_BUCKETS, ['train'], None, P.SALT, None,
                                          skipped)
        self.pa = probe_args(a)
        self.probe = select_probe(Path(a.manifest), self.pa)
        tg = {(f.dataset, f.group) for f in self.train_frames}
        pg = {(it.frame.dataset, it.frame.group) for it in self.probe.items}
        if tg & pg:
            raise ValueError(f'train and probe frames share groups: {sorted(tg & pg)[:5]}')
        ok, failed = [], []
        for f in self.train_frames:         # every train frame must load (RGB only); failures are recorded
            try:
                load_rgb(f.path)
                ok.append(f)
            except Exception as e:  # noqa: BLE001
                failed.append(dict(id=f.id, path=str(f.path), error=f'{type(e).__name__}: {e}'))
        if not ok:
            raise RuntimeError('no loadable train frames')
        self.train_info = dict(n=len(ok), by_family=P.subset_counts(ok), load_failures=failed,
                               manifest_records_not_ok=skipped, ids_sha256=hashlib.sha256(
                                   '\n'.join(sorted(f.id for f in ok)).encode()).hexdigest())
        aug = AugConfig(area=(a.aug_area_min, a.aug_area_max), flip_p=a.aug_flip, brightness=a.aug_jitter,
                        contrast=a.aug_jitter, saturation=a.aug_jitter, enabled=not a.no_augment)
        self.stream = TrainStream(ok, a.tokens, a.seed, aug)
        P._write_table(self.rec / 'frames.csv',
                       [dict(role='train', id=f.id, dataset=f.dataset, group=f.group, bucket=f.bucket, path=str(f.path))
                        for f in self.stream.frames] +
                       [dict(role='probe', id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                             bucket=it.frame.bucket, path=str(it.frame.path), grid=list(it.grid),
                             kept=int(it.frame.id in set(self.probe.ids))) for it in self.probe.items])
        self.log(f'train frames {self.train_info["n"]} {self.train_info["by_family"]} ({len(failed)} failed); probe '
                 f'{len(self.probe.keep)} kept of {len(self.probe.items)} prepared ({self.probe.frames_eligible} '
                 f'eligible dev_select)')
        # environment record (assets.Experiment wrote the base; add weights, frames, code digests)
        weights = {'dinov2_vitl14': self.weights_l}
        if self.weights_b is not None:
            weights['dinov2_vitb14'] = self.weights_b
        from research_reset.vodepth import teacher_eval as TE
        extra = dict(dtype='float32', precision='fp32', seed=a.seed, loss_device=str(self.loss_device),
                     vodepth_sha256_recursive=TE.vodepth_digest(), reasoned_ideas_sha256=TE.reasoned_ideas_sha256(),
                     torch_mps_available=bool(torch.backends.mps.is_available()),
                     git_status_research_reset_depthModelMax=P._git('status', '--porcelain', '--', 'research_reset',
                                                                    'depthModelMax'),
                     train_frames=self.train_info, probe_frames=dict(n=len(self.probe.keep), ids_sha256=hashlib.sha256(
                         '\n'.join(self.probe.ids).encode()).hexdigest()))
        env = P.environment(self.device, weights, list(self.stream.frames) + [it.frame for it in self.probe.items],
                            extra, self.base_env)
        P.atomic_json(self.rec / 'environment.json', env)
        self.weights_sha = {'l': env['weights']['dinov2_vitl14']['sha256'],
                            'b': (env['weights'].get('dinov2_vitb14') or {}).get('sha256')}
        self.code_digest = (extra['vodepth_sha256_recursive'] or {}).get('combined')
        # models
        t0 = time.time()
        arch = json.loads(a.arch_l) if a.arch_l else None
        self.base = T.load_dinov2(self.weights_l, 'vit_large', torch.float32, arch).to(self.device)
        depth = len(self.base.blocks)
        drops = _parse_ints(a.drops) if a.drops else None
        f8 = T.parse_pairs(a.f8_untie)[0] if a.f8_untie else None
        rank = 'full' if str(a.rank) == 'full' else int(a.rank)
        self.spec = make_spec(a.layout, depth, rank, a.init, drops, f8)
        ln_fix = self.device.type == 'mps' and a.mps_ln_fix == 'cpu'
        self.student, self.teacher, self.model_info = build_models(self.base, self.spec, self.device, ln_fix)
        d = self.base.embed_dim
        hidden = self.base.blocks[0].mlp.fc1.out_features
        if isinstance(rank, int):
            exp = expected_trainable(d, hidden, rank, len(tied_positions(self.student)))
            assert self.model_info['trainable'] == exp, (self.model_info['trainable'], exp)
        self.model_info['build_seconds'] = time.time() - t0
        self.log(f'student {self.spec.label}: {self.model_info["trainable"]:,} trainable '
                 f'{ {k: v for k, v in self.model_info["by_kind"].items()} }, unique '
                 f'{self.model_info["student_unique_params"]:,}; teacher {self.model_info["teacher_unique_params"]:,}; '
                 f'LN fix modules {self.model_info["ln_fix_modules"]}; built in {self.model_info["build_seconds"]:.0f}s')
        self.params = [p for n, p in self.student.named_parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr_at(1, a.lr, a.warmup), betas=(0.9, 0.999), eps=1e-8,
                                     weight_decay=0.0)
        rep = memory_reading(self.device)
        self.log(f'memory after build: {rep}')
        # probe references
        self.my_proto = my_protocol(self.pa, self.probe, self.weights_sha)
        self.ref = load_p1d_ref(Path(a.p1d_ref) if a.p1d_ref else None, self.my_proto, self.weights_sha.get('b'))
        self.log(f'p1d reference: {self.ref["status"]} ({self.ref["reason"]})')
        P.atomic_json(self.rec / 'probe_protocol.json', dict(protocol=self.my_proto, hash=protocol_hash(self.my_proto),
                                                             ref={k: v for k, v in self.ref.items() if k != 'per'},
                                                             excluded=self.probe.excluded,
                                                             load_failures=self.probe.failures,
                                                             manifest_records_not_ok=self.probe.skipped))

    # -- checkpoints ----------------------------------------------------------------------------------------------
    def _disk_check(self, extra: int):
        """Before a checkpoint write: the campaign footprint cap (assets.footprint over the campaign scratch, when the
        checkpoint folder is inside it) and the free-space floor."""
        if extra <= 0:
            return
        if Path(os.path.realpath(self.ckpt_dir)).is_relative_to(Path(os.path.realpath(SCRATCH))):
            from research_reset.vodepth import assets as A
            try:
                A.footprint(A.SCRATCH, A.DISK_CAP, extra=extra, min_free=A.MIN_FREE)
            except A.CapExceeded as e:  # review fix: only the cap is a registered stop; any other error is a failure
                raise Stop('stopped', f'disk cap: {e}')
        p = self.ckpt_dir
        while not p.exists() and p != p.parent:
            p = p.parent
        free = shutil.disk_usage(p).free
        if free - extra < self.args.min_disk_free_gb * 1e9:
            raise Stop('stopped', f'disk: {free} B free, {extra} B checkpoint, keep >= {self.args.min_disk_free_gb} GB')

    def save(self, kind: str, path: Path, with_opt: bool) -> dict:
        n_train = sum(p.numel() for p in self.params)
        self._disk_check(int(n_train * 4 * (3 if with_opt else 1) * 1.05))
        meta = dict(update=self.state['update'], elapsed_s=self.elapsed(), spec_label=self.spec.label,
                    s_updates=list(self.state['s_updates']), projection=self.state['projection'],
                    reads_done=list(self.state['reads_done']), truncated=self.state['truncated'],
                    stops=list(self.state['stops']),
                    weights_l_sha256=self.weights_sha.get('l'), vodepth_sha256=self.code_digest,
                    config_sha256=hashlib.sha256(json.dumps(core_config(self.args), sort_keys=True,
                                                            default=str).encode()).hexdigest())
        with self.critical():       # the file and its checkpoints.csv row (sha256) are written together
            nbytes, sha = save_checkpoint(path, self.student, meta, self.opt if with_opt else None)
            row = dict(time=_now(), kind=kind, update=self.state['update'], path=str(path), bytes=nbytes, sha256=sha,
                       with_optimizer=int(with_opt), elapsed_s=self.elapsed())
            self.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        self.last_save = time.time()
        self.log(f'checkpoint {kind} -> {path.name} ({nbytes / 1e6:.1f} MB, sha256 {sha[:12]})')
        return row

    def save_latest(self, kind: str) -> dict:
        return self.save(kind, self.ckpt_dir / 'latest.pt', True)

    def _recorded(self, path: Path) -> Optional[dict]:
        """The last checkpoints.csv row of `path` if the file exists and still has that sha256, else None."""
        rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'] == str(path)]
        if rows and path.exists() and sha256_file(path) == rows[-1]['sha256']:
            return rows[-1]
        return None

    def resume(self):
        rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'].endswith('latest.pt')]
        path = self.ckpt_dir / 'latest.pt'
        if not rows or not path.exists():
            raise FileNotFoundError(f'--resume: no latest.pt recorded in {self.out / "checkpoints.csv"}')
        sha = sha256_file(path)
        if sha != rows[-1]['sha256']:
            raise ValueError(f'--resume: {path} sha256 {sha[:12]} != recorded {rows[-1]["sha256"][:12]}')
        meta = load_checkpoint(path, self.student, self.opt)
        if meta.get('spec_label') != self.spec.label:
            raise ValueError(f'--resume: checkpoint is {meta.get("spec_label")}, this run builds {self.spec.label}')
        check_weights_meta(meta, self.weights_sha.get('l'), path)
        if meta.get('vodepth_sha256') and meta['vodepth_sha256'] != self.code_digest:
            change = dict(at_update=meta.get('update'), before=meta['vodepth_sha256'], now=self.code_digest,
                          time=_now())
            self.result.setdefault('code_changed_on_resume', []).append(change)
            self.log(f'WARNING: research_reset/vodepth changed since the checkpoint (recursive digest '
                     f'{meta["vodepth_sha256"][:12]} -> {str(self.code_digest)[:12]}); recorded in summary.json')
        for k in ('update', 'elapsed_s', 's_updates', 'projection', 'reads_done', 'truncated', 'stops'):
            if k in meta:
                self.state['elapsed_before' if k == 'elapsed_s' else k] = meta[k]
        self.log(f'resumed from latest.pt at update {self.state["update"]} (elapsed {self.state["elapsed_before"]:.0f}s)')

    # -- MPS gradient check -------------------------------------------------------------------------------------
    def grad_check(self) -> dict:
        """gradient_check on the first training sample (last tied pair + the applications after it)."""
        _, x, _ = self.stream.sample(0)
        res = gradient_check(self.student, self.teacher, x.to(self.device), self.args.tap_norm)
        for p in self.params:
            p.grad = None
        P.free(self.device)
        self.log(f'gradient check {self.device} vs cpu on pair {res["pair"][0]}-{res["pair"][1]} + applications '
                 f'{res["applications"][0]}..{res["applications"][1]} (taps {res["taps"]}): {res["rel_l2_by_kind"]} '
                 f'-> {"PASS" if res["passed"] else "FAIL"}')
        return res

    # -- probe reads ----------------------------------------------------------------------------------------------
    def _per_from_csv(self) -> Dict[str, Dict[str, float]]:
        per: Dict[str, Dict[str, float]] = {}
        for r in P.read_csv(self.out / 'per_image.csv'):
            per.setdefault(r['config'], {})[r['image']] = float(r['g'])
        return per

    def _write_probe(self, label: str, update, res: dict, source: str):
        sink = self.sink('per_image.csv', PROBE_FIELDS)
        for it, f, gi in zip(self.probe.keep, self.probe.folds, res['g']):
            sink.write(dict(config=label, update=update, image=it.frame.id, dataset=it.frame.dataset,
                            group=it.frame.group, fold=f, **{'lambda': res['lam'][f]}, g=float(gi),
                            n_patches=len(it.y), label_pixels=it.label_pixels, source=source))

    def references(self) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str]]:
        """Per-image G of L and B: from the matching p1d reference, else from this run's earlier computation, else
        computed now (B only if DINOv2-B weights are available)."""
        ids = set(self.probe.ids)
        per, src = {}, {}
        mine = self._per_from_csv()
        for c in ('L', 'B'):
            if c in self.ref.get('per', {}):
                per[c], src[c] = self.ref['per'][c], f'p1d_ref:{self.ref["dir"]}'
            elif c in mine and set(mine[c]) >= ids:
                per[c], src[c] = mine[c], 'computed (earlier in this run)'
        if 'L' not in per:
            t0 = time.time()
            res = probe_g(self.teacher, self.probe, self.pa, self.device)
            self._write_probe('L', '', res, 'computed')
            per['L'] = {i: float(g) for i, g in zip(self.probe.ids, res['g'])}
            src['L'] = 'computed'
            self.log(f'G(L) = {np.mean(res["g"]):.5f} computed ({time.time() - t0:.0f}s)')
        if 'B' not in per:
            if self.weights_b is None:
                src['B'] = 'not available (no matching --p1d-ref and no DINOv2-B weights)'
            else:
                t0 = time.time()
                arch_b = json.loads(self.args.arch_b) if self.args.arch_b else None
                base_b = T.load_dinov2(self.weights_b, 'vit_base', torch.float32, arch_b).to(self.device)
                trunk_b = T.TyingBuilder(base_b).build(T.variant('B', len(base_b.blocks))).eval()
                res = probe_g(trunk_b, self.probe, self.pa, self.device)
                del trunk_b, base_b
                P.free(self.device)
                self._write_probe('B', '', res, 'computed')
                per['B'] = {i: float(g) for i, g in zip(self.probe.ids, res['g'])}
                src['B'] = 'computed'
                self.log(f'G(B) = {np.mean(res["g"]):.5f} computed ({time.time() - t0:.0f}s)')
        return per, src

    def closure_read(self, update: int, final: bool, ckpt_row: Optional[dict] = None, source: str = 'run') -> dict:
        t0 = time.time()
        label = f'healed_u{update:04d}'
        self.student.eval()
        self.log(f'closure read at update {update} ({"final" if final else "HL-1 diagnostic"})')
        res = probe_g(self.student, self.probe, self.pa, self.device)
        self._write_probe(label, update, res, source)
        fid = fidelity_rows(self.student, self.teacher, self.probe, self.device, self.pa['tap_norm'])
        fsink = self.sink('fidelity_per_image.csv', FID_FIELDS)
        for r in fid:
            fsink.write(dict(config=label, update=update, **r))
        fmean = {k: float(np.mean([r[k] for r in fid])) for k in fid[0] if k not in ('image', 'dataset', 'group')}
        refs, src = self.references()
        per = dict(refs)
        mine = self._per_from_csv()
        for c, v in mine.items():           # every healed read so far (paired bootstrap over the same draws)
            if c.startswith('healed_u'):
                per[c] = v
        zs = self.spec.label
        if zs in self.ref.get('per', {}):   # the zero-shot (update 0) read of the same spec, from E004 p1d
            per[f'zeroshot:{zs}'] = self.ref['per'][zs]
        table = closure_table(per, self.probe, self.pa)
        n = len(self.probe.keep)
        rec = self._closure_record(label, update, final, table, fmean, ckpt_row, time.time() - t0, source, n,
                                   truncated=bool(self.state['truncated']))
        self.sink('closure.csv', CLOSURE_FIELDS).write(rec)
        if f'zeroshot:{zs}' in per:
            z = self._closure_record(f'zeroshot:{zs}', 0, False, table, {}, None, 0.0, 'p1d_ref', n)
            if not any(r['config'] == z['config'] for r in P.read_csv(self.out / 'closure.csv')):
                self.sink('closure.csv', CLOSURE_FIELDS).write(z)
            self.result['zero_shot'] = z
        read = dict(update=update, label=label, final=final, G=rec['G'], closure=table.get('closure', {}).get(label),
                    gap=table.get('gap_B_minus_L'), informative=(table.get('gap_B_minus_L') or {}).get('informative'),
                    fidelity=fmean, tap4_cos=fmean.get('cos4'), reference_sources=src, seconds=rec['seconds'],
                    lambda_at_grid_edge=res['lam_at_grid_edge'], lambdas=res['lam'],
                    ckpt=None if ckpt_row is None else dict(path=ckpt_row['path'], sha256=ckpt_row['sha256']))
        self.result.setdefault('reads', []).append(read)
        self.result['closure_table'] = table
        self.read_reserve_s = max(self.read_reserve_s, 1.25 * (time.time() - t0))
        cl = read['closure'] or {}
        self.log(f'closure u{update}: G = {rec["G"]}, closure = {cl.get("point")} CI {cl.get("ci")}, tap-4 cos '
                 f'{fmean.get("cos4"):.5f} ({time.time() - t0:.0f}s; refs {src})')
        return read

    @staticmethod
    def _closure_record(label, update, final, table, fmean, ckpt_row, seconds, source, n_images,
                        truncated: Optional[bool] = None) -> dict:
        G, Gci = table.get('G', {}), table.get('G_ci', {})
        gap = table.get('gap_B_minus_L') or {}
        cl = (table.get('closure') or {}).get(label) or {}
        dv = (table.get('diff_vs_L') or {}).get(label) or {}
        inf = gap.get('informative')
        return dict(config=label, update=update, final=int(bool(final)),
                    truncated='' if truncated is None else int(bool(truncated)), source=source,
                    n_images=n_images, G=G.get(label), G_ci=Gci.get(label),
                    G_L=G.get('L'), G_B=G.get('B'), gap=gap.get('point'), gap_ci=gap.get('ci'),
                    informative=None if inf is None else int(bool(inf)), closure=cl.get('point'),
                    closure_ci=cl.get('ci'),
                    diff_vs_L=dv.get('point'), diff_vs_L_ci=dv.get('ci'),
                    **{k: fmean.get(k) for k in ('cos1', 'cos2', 'cos3', 'cos4', 'rel1', 'rel2', 'rel3', 'rel4',
                                                 'cls4')},
                    ckpt=None if ckpt_row is None else ckpt_row['path'],
                    ckpt_sha256=None if ckpt_row is None else ckpt_row['sha256'], seconds=seconds, time=_now())

    # -- training -----------------------------------------------------------------------------------------------
    def train(self):
        a = self.args
        target = int(a.updates)
        reads = sorted({r for r in _parse_ints(a.reads) if r <= target} | {target})
        ckpt_at = set(reads)
        accum = int(a.accum)
        cap_s = float(a.max_hours) * 3600.0
        self.last_save = time.time()
        log = self.sink('train_log.csv', LOG_FIELDS)
        # reads that were reached before an interruption but never completed: read their milestone checkpoints
        for r in reads:
            if r <= self.state['update'] and r not in self.state['reads_done'] and r != self.state['update']:
                path = self.ckpt_dir / f'u{r:04d}.pt'
                if path.exists():
                    self._read_from_ckpt(path, r, final=False)
        if self.state['update'] in reads and self.state['update'] not in self.state['reads_done']:
            # interrupted during this milestone's read: the milestone file already holds exactly this state. Review
            # fix: it used to be rewritten (new meta, new sha256), leaving the first checkpoints.csv row stale.
            u0 = self.state['update']
            path = self.ckpt_dir / f'u{u0:04d}.pt'
            row = self._recorded(path)
            if row is None:
                row = self.save('milestone', path, False)
            self._read_and_mark(u0, u0 == target, row)
            self.save_latest('latest@read')
        stop_after = a.stop_after_updates
        n_this_process = 0
        while self.state['update'] < target:
            if self.elapsed() + self.read_reserve_s > cap_s:
                self.state['truncated'] = True
                self.log(f'wall cap: elapsed {self.elapsed() / 3600:.2f} h + reserve {self.read_reserve_s / 60:.0f} '
                         f'min > {a.max_hours} h; stopping at update {self.state["update"]} (truncated)')
                break
            if stop_after is not None and n_this_process >= stop_after:
                raise KeyboardInterrupt(f'--stop-after-updates {stop_after}')
            u = self.state['update'] + 1
            t0 = time.time()
            lr = lr_at(u, a.lr, a.warmup)
            for g in self.opt.param_groups:
                g['lr'] = lr
            self.opt.zero_grad(set_to_none=True)
            acc: Dict[str, float] = {}
            frames, drv_max = [], 0
            for m in range(accum):
                s = (u - 1) * accum + m
                frame, x, _ = self.stream.sample(s)
                frames.append(frame.id)
                loss, terms = heal_loss(self.student, self.teacher, x.to(self.device), a.tap_norm, a.pair_weight,
                                        not a.no_grad_ckpt, self.loss_device)
                if not all(math.isfinite(v) for v in terms.values()):
                    raise Stop('nonfinite', f'non-finite loss at update {u}, sample {s} ({frame.id})',
                               dict(update=u, sample=s, frame=frame.id, terms=terms))
                (loss / accum).backward()
                del loss
                for k, v in terms.items():
                    acc[k] = acc.get(k, 0.0) + v / accum
                if u <= self.limits.abort_before_update:
                    rep = memory_reading(self.device, with_system=False)
                    drv_max = max(drv_max, rep.get('mps_driver_allocated_bytes') or 0)
                    hit = guard_decision(rep, self.limits, u)
                    if hit:
                        raise Stop(hit[0], hit[1], dict(update=u, reading=rep))
            gn = torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in self.params if p.grad is not None))
            gn = float(gn)
            if not math.isfinite(gn):
                raise Stop('nonfinite', f'non-finite gradient norm at update {u}', dict(update=u, terms=acc))
            # Review fix: the stepped weights, the update counter and the update's log row change together. A SIGTERM
            # (or Ctrl-C) between opt.step() and the counter used to save stepped weights as the previous update, so
            # --resume applied that update twice.
            with self.critical():
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                backend.synchronize(self.device)
                dt = time.time() - t0
                self.state['update'] = u
                n_this_process += 1
                if len(self.state['s_updates']) < a.project_updates:
                    self.state['s_updates'].append(dt)
                rep = memory_reading(self.device)
                drv = rep.get('mps_driver_allocated_bytes') or 0
                self.mem_max['mps_driver'] = max(self.mem_max['mps_driver'], drv, drv_max)
                self.mem_max['mps_current'] = max(self.mem_max['mps_current'],
                                                  rep.get('mps_current_allocated_bytes') or 0)
                self.mem_max['phys_footprint'] = max(self.mem_max['phys_footprint'],
                                                     rep.get('phys_footprint_bytes') or 0)
                swap = rep.get('swap_used_mib')
                log.write(dict(update=u, samples=u * accum, frames=';'.join(frames), **acc, lr=lr, grad_norm=gn,
                               s_update=dt, elapsed_s=self.elapsed(),
                               mps_current_bytes=rep.get('mps_current_allocated_bytes'),
                               mps_driver_bytes=rep.get('mps_driver_allocated_bytes'),
                               mps_driver_max_bytes=max(drv, drv_max), rss_max_bytes=rep.get('process_max_rss_bytes'),
                               phys_footprint_bytes=rep.get('phys_footprint_bytes'), free_pct=rep.get('free_pct'),
                               swap_used_mib=swap, swap_growth_mib=None if swap is None or self.limits.swap0_mib is None
                               else swap - self.limits.swap0_mib))
            hit = guard_decision(rep, self.limits, u)
            if hit:
                raise Stop(hit[0], hit[1], dict(update=u, reading=rep))
            if self.state['projection'] is None and len(self.state['s_updates']) >= a.project_updates:
                s_mean = float(np.mean(self.state['s_updates'][:a.project_updates]))
                hours = s_mean * target / 3600.0
                over = hours > a.project_hours
                self.state['projection'] = dict(updates=a.project_updates, s_per_update=s_mean, projected_hours=hours,
                                                limit_hours=a.project_hours, over=over,
                                                action=('continue to the wall cap with no recipe change; the run is '
                                                        'truncated if it ends before the planned updates') if over
                                                else 'continue')
                self.log(f'projection: {s_mean:.2f} s/update x {target} = {hours:.2f} h '
                         f'({"> " if over else "<= "}{a.project_hours} h) -> {self.state["projection"]["action"]}')
            if u % max(1, a.log_every) == 0 or u <= 10:
                self.log(f'loss {acc["loss"]:.5f} (taps {acc["tap1"]:.4f}/{acc["tap2"]:.4f}/{acc["tap3"]:.4f}/'
                         f'{acc["tap4"]:.4f}, cls {acc["cls"]:.4f}, pair {acc["pair"]:.4f}) lr {lr:.2e} '
                         f'|g| {gn:.3e} {dt:.2f}s/update driver {drv / 1e9:.2f} GB')
            self.progress(phase='train', last_loss=acc['loss'], s_update=dt, projection=self.state['projection'])
            if u in ckpt_at:
                row = self.save('milestone', self.ckpt_dir / f'u{u:04d}.pt', False)
                self.save_latest('latest@milestone')
                self._read_and_mark(u, u == target, row)
                self.save_latest('latest@read')
            elif time.time() - self.last_save >= a.ckpt_minutes * 60:
                self.save_latest('periodic')

    def _read_and_mark(self, update: int, final: bool, row: Optional[dict]):
        self.closure_read(update, final, row)
        if update not in self.state['reads_done']:
            self.state['reads_done'].append(update)

    def _read_from_ckpt(self, path: Path, update: int, final: bool):
        keep = trainable_state(self.student)
        try:
            load_checkpoint(path, self.student)
            rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'] == str(path)]
            self._read_and_mark(update, final, rows[-1] if rows else None)
        finally:
            with torch.no_grad():
                for n, p in self.student.named_parameters():
                    if n in keep:
                        p.copy_(keep[n].to(p.device))

    # -- run ------------------------------------------------------------------------------------------------------
    def run(self) -> int:
        a = self.args
        prev = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            old = signal.getsignal(sig)
            if sig == signal.SIGINT and old is not signal.default_int_handler:
                continue            # SIGINT ignored (nohup / background job) or handled by the caller: leave it
            try:
                signal.signal(sig, self.on_signal)
                prev[sig] = old
            except ValueError:      # not the main thread (tests)
                pass
        stop_record = None
        try:
            self.status = 'running'
            self.progress(phase='setup')
            self.setup()
            if a.resume:
                self.resume()
            if self.state['update'] == 0 and not a.no_grad_check:
                self.result['grad_check'] = self.grad_check()
                if not self.result['grad_check']['passed']:
                    raise RuntimeError(f'gradient check failed: {self.result["grad_check"]["rel_l2_by_kind"]}')
            self.train()
            target = int(a.updates)
            if self.state['update'] < target:      # truncated by the wall cap: checkpoint and read the last update
                u = self.state['update']
                self.state['truncated'] = True
                if u > 0 and u not in self.state['reads_done']:
                    row = self.save('final_truncated', self.ckpt_dir / f'final_u{u:04d}.pt', False)
                    self.save_latest('latest@final')
                    self._read_and_mark(u, True, row)
                    self.save_latest('latest@read')
                self.status = 'truncated'
            else:
                self.status = 'complete'
        except Stop as e:
            self.status = e.kind
            stop_record = dict(kind=e.kind, message=str(e), **e.record)
            self.state['stops'].append(stop_record)
            print(f'STOP ({e.kind}): {e}', file=sys.stderr, flush=True)
        except KeyboardInterrupt as e:
            self.status = 'interrupted'
            stop_record = dict(kind='interrupted', message=str(e) or 'KeyboardInterrupt')
            self.state['stops'].append(stop_record)
        except Exception as e:      # noqa: BLE001  (status and traceback recorded; non-zero exit)
            self.status = 'failed'
            self.result['error'] = f'{type(e).__name__}: {e}'
            self.result['traceback'] = traceback.format_exc()
            traceback.print_exc()
        finally:
            self._closing = True        # a second signal must not interrupt the stop checkpoint or the summary
            if self.status in ('aborted', 'stopped', 'nonfinite', 'interrupted') and getattr(self, 'opt', None) \
                    is not None and self.state['update'] > 0:
                try:
                    self.save_latest(f'latest@{self.status}')
                except Exception as e:  # noqa: BLE001
                    print(f'checkpoint at stop failed: {e}', file=sys.stderr, flush=True)
            if self._pending_signal:
                self.log(f'signal while stopping, ignored: {self._pending_signal}')
            self.write_summary(stop_record)
            for s in self.sinks.values():
                s.close()
            for sig, old in prev.items():
                signal.signal(sig, old)
        return EXIT[self.status]

    def reads_from_csv(self) -> List[dict]:
        """Every closure read of this experiment (all invocations), parsed from closure.csv."""
        return [{k: _parse_cell(v) for k, v in r.items()} for r in P.read_csv(self.out / 'closure.csv')]

    def write_summary(self, stop_record):
        a = self.args
        target = int(a.updates)
        truncated = bool(self.state['truncated']) or self.status == 'truncated'
        reads = [r for r in self.reads_from_csv() if str(r.get('config', '')).startswith('healed_u')]
        final = next((r for r in reversed(reads) if r.get('final') == 1), None)
        if final is None and truncated:
            final = next((r for r in reversed(reads) if r.get('update') == self.state['update']), None)
        r6_in = None if final is None else dict(
            update=final['update'], closure=dict(point=final.get('closure'), ci=final.get('closure_ci')),
            gap=dict(point=final.get('gap'), ci=final.get('gap_ci'),
                     informative=None if final.get('informative') is None else bool(final['informative'])))
        r6 = rule6(r6_in, truncated, a.layout, target)
        if self.status not in ('complete', 'truncated') and final is None:
            r6['reason'] = f'run {self.status} at update {self.state["update"]}: {r6["reason"]}'
        tap4 = None if final is None else final.get('cos4')
        summary = dict(
            experiment=self.out.name, status=self.status, exit_code=EXIT[self.status], time=_now(),
            updates_done=self.state['update'], planned_updates=target, truncated=truncated,
            elapsed_s=self.elapsed(), wall_cap_hours=a.max_hours, projection=self.state['projection'],
            stops=self.state['stops'], spec=None if not hasattr(self, 'spec') else self.spec.label,
            layout=a.layout, rank=a.rank, init=a.init, model=getattr(self, 'model_info', {}) and
            {k: v for k, v in self.model_info.items() if k != 'trainable_names'},
            optimiser=dict(name='AdamW', lr=a.lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0, warmup=a.warmup,
                           schedule='linear warm-up then constant', accum=a.accum, batch=1,
                           grad_checkpointing=not a.no_grad_ckpt, grad_clip=None),
            loss=dict(tap_norm=a.tap_norm, pair_weight=a.pair_weight, pair_reduce='mean', loss_device=a.loss_device,
                      mps_ln_fix=a.mps_ln_fix),
            train_frames=getattr(self, 'train_info', None), memory_max=self.mem_max,
            p1d_ref={k: v for k, v in getattr(self, 'ref', {}).items() if k != 'per'},
            reads=reads, reads_this_invocation=self.result.get('reads', []),
            probe_table=self.result.get('closure_table'), zero_shot=self.result.get('zero_shot'),
            grad_check=self.result.get('grad_check'), final_read=final, rule6=r6,
            healed_tap4_cos=tap4,
            s0_gate_bar=None if tap4 is None else dict(
                value=min(S0_BAR_CAP, tap4 - 0.01), formula='min(0.95, healed tap-4 cosine - 0.01) (l.4440)',
                from_update=final.get('update'), truncated=truncated,
                note=('tap-4 cosine = mean patch-token cosine of the LN-normalised tap 4 vs untied L on the probe '
                      'images (p1.compare)')),
            checkpoints=P.read_csv(self.out / 'checkpoints.csv'),
            vodepth_sha256=self.code_digest, code_changed_on_resume=self.result.get('code_changed_on_resume'),
            error=self.result.get('error'), traceback=self.result.get('traceback'))
        P.atomic_json(self.out / 'summary.json', summary)
        self.progress(phase='done', final_status=self.status)
        self.log(f'heal {self.status}: update {self.state["update"]}/{target}; rule 6: {r6["decision"]} '
                 f'({r6.get("reason")})')


# --------------------------------------------------------------------------------------------------------------------
# closure subcommand
# --------------------------------------------------------------------------------------------------------------------
def cmd_closure(args, base_env: dict) -> int:
    """Re-run a closure read for a saved checkpoint, with the run's own configuration (config.json of --exp-dir)."""
    exp = Path(args.exp_dir)
    cfg = json.loads((exp / 'config.json').read_text())
    run_args = build_parser().parse_args(['run', '--exp-dir', str(exp), '--manifest', cfg['manifest']])
    for k, v in cfg.items():
        if hasattr(run_args, k):
            setattr(run_args, k, v)
    for k in ('device', 'p1d_ref', 'weights_l', 'weights_b'):
        v = getattr(args, k, None)
        if v is not None:
            setattr(run_args, k, v)
    run_args.resume = False
    h = Healer(run_args, exp, base_env, record_dir=Path(args.record_dir))
    h.status = 'running'
    ckpt = Path(args.ckpt)
    try:
        h.setup()
        meta = load_checkpoint(ckpt, h.student)
        if meta.get('spec_label') != h.spec.label:
            raise ValueError(f'checkpoint is {meta.get("spec_label")}, the run builds {h.spec.label}')
        check_weights_meta(meta, h.weights_sha.get('l'), ckpt)
        update = int(meta.get('update', 0))
        h.state.update(update=update, truncated=bool(meta.get('truncated')))
        sha = sha256_file(ckpt)
        row = dict(path=str(ckpt), sha256=sha)
        final = update >= int(run_args.updates) or bool(meta.get('truncated'))
        read = h.closure_read(update, final, row, source='closure_cli')
        truncated = update < int(run_args.updates)
        r6 = rule6(read if final else None, truncated, run_args.layout, int(run_args.updates))
        if not final:
            r6['reason'] = f'HL-1 diagnostic read at update {update}; only the {run_args.updates}-update read decides'
        P.atomic_json(Path(args.record_dir) / 'summary.json',
                      dict(status='complete', ckpt=str(ckpt), ckpt_sha256=sha, update=update, read=read, rule6=r6))
        rc = 0
    except Exception as e:      # noqa: BLE001
        traceback.print_exc()
        P.atomic_json(Path(args.record_dir) / 'summary.json',
                      dict(status='failed', ckpt=str(ckpt), error=f'{type(e).__name__}: {e}',
                           traceback=traceback.format_exc()))
        rc = 1
    finally:
        for s in h.sinks.values():
            s.close()
    return rc


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.heal', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='heal the tied trunk (VOD-E005 P1f) with closure reads')
    r.add_argument('--exp-dir', required=True, type=Path, help='experiments/VOD-E###_<name> folder')
    r.add_argument('--manifest', required=True, help='cohort frames.jsonl (train + dev_select records)')
    r.add_argument('--layout', default='F9', choices=LAYOUTS)
    r.add_argument('--rank', default='64', help='LoRA rank r (E004 rule 4; registered survivor F9-r64)')
    r.add_argument('--init', default='aligned+split', choices=sorted(INIT_MODES),
                   help='E004 survivor initialisation: vanilla | aligned (I3) | aligned+split (I3 + 2r split)')
    r.add_argument('--drops', default=None, help='T22 dropped blocks "k1,k2" (from E004 P1b)')
    r.add_argument('--f8-untie', default=None, help='F8 untied pair "a-b" (from E004 P1c)')
    r.add_argument('--updates', type=int, default=3000)
    r.add_argument('--max-hours', type=float, default=6.0, help='wall cap, accumulated over resumes')
    r.add_argument('--p1d-ref', default=None, help='E004 p1d run directory: G(L), G(B) reused if the protocol matches')
    r.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    r.add_argument('--resume', action='store_true')
    r.add_argument('--weights-l', default=None, help='DINOv2-L .pth (default: $VOD_DINOV2_L, then p1.DEFAULT_L)')
    r.add_argument('--weights-b', default=None, help='DINOv2-B .pth, only needed when G(B) must be recomputed')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--lr', type=float, default=2e-4)
    r.add_argument('--warmup', type=int, default=50)
    r.add_argument('--accum', type=int, default=4)
    r.add_argument('--pair-weight', type=float, default=1.0)
    r.add_argument('--loss-device', default='cpu', choices=('cpu', 'model'))
    r.add_argument('--mps-ln-fix', default='cpu', choices=('cpu', 'off'))
    r.add_argument('--no-grad-ckpt', action='store_true', help='disable per-application gradient checkpointing')
    r.add_argument('--no-grad-check', action='store_true', help='skip the one-pair device-vs-CPU gradient check')
    r.add_argument('--reads', default='750,1500,3000', help='closure reads and milestone checkpoints (updates)')
    r.add_argument('--ckpt-minutes', type=float, default=30.0)
    r.add_argument('--ckpt-dir', default=None, help=f'default {CKPT_ROOT}/<exp name> (campaign scratch)')
    r.add_argument('--project-updates', type=int, default=20)
    r.add_argument('--project-hours', type=float, default=5.5)
    r.add_argument('--read-reserve-min', type=float, default=15.0,
                   help='wall time kept for the final closure read (raised to 1.25 x the slowest read)')
    r.add_argument('--abort-gb', type=float, default=12.0, help='abort if the MPS driver exceeds this before update 10')
    r.add_argument('--abort-before', type=int, default=10)
    r.add_argument('--max-mem-gb', type=float, default=24.0, help='whole-run cap on max RSS and MPS driver (<0 off)')
    r.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
    r.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
    r.add_argument('--min-disk-free-gb', type=float, default=20.0)
    r.add_argument('--log-every', type=int, default=10)
    # augmentation (VOD-PREREG Amendment 2)
    r.add_argument('--aug-area-min', type=float, default=0.5)
    r.add_argument('--aug-area-max', type=float, default=1.0)
    r.add_argument('--aug-flip', type=float, default=0.5)
    r.add_argument('--aug-jitter', type=float, default=0.1, help='brightness/contrast/saturation factor half-range')
    r.add_argument('--no-augment', action='store_true')
    # probe (the VOD-E004 P1d protocol; p1d defaults)
    r.add_argument('--tokens', type=int, default=1200)
    r.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
    r.add_argument('--probe-n-images', type=int, default=240)
    r.add_argument('--probe-salt', default=P.P1D_SALT)
    r.add_argument('--folds', type=int, default=5)
    r.add_argument('--fold-salt', default=P.FOLD_SALT)
    r.add_argument('--lambdas', default=P.PROBE_LAMBDAS)
    r.add_argument('--ridge-penalty', default='plain', choices=('plain', 'scaled'))
    r.add_argument('--min-pixels', type=int, default=1)
    r.add_argument('--min-patches', type=int, default=8)
    r.add_argument('--draws', type=int, default=10000)
    r.add_argument('--boot-seed', type=int, default=P.BOOT_SEED)
    r.add_argument('--stop-after-updates', type=int, default=None, help=argparse.SUPPRESS)   # tests: interrupt
    r.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)    # JSON DinoVisionTransformer kwargs (tests)
    r.add_argument('--arch-b', default=None, help=argparse.SUPPRESS)
    c = sub.add_parser('closure', help='re-run a closure read for a saved checkpoint')
    c.add_argument('--exp-dir', required=True, type=Path)
    c.add_argument('--ckpt', required=True)
    c.add_argument('--p1d-ref', default=None)
    c.add_argument('--device', default=None, choices=('mps', 'cpu'))
    c.add_argument('--weights-l', default=None)
    c.add_argument('--weights-b', default=None)
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    from research_reset.vodepth import assets as A
    if USE_ASSETS:
        A.setup()                       # scratch folders, TMPDIR, HF/TORCH caches inside the campaign scratch
    exp = Path(args.exp_dir)
    invocation = ['-m', 'research_reset.vodepth.heal', *argv[1:]]
    if args.cmd == 'run':
        started = (exp / 'train_log.csv').exists() or (exp / 'checkpoints.csv').exists()
        if started and not args.resume:
            raise SystemExit(f'{exp} already holds a heal run; pass --resume to continue it (results are never '
                             'overwritten)')
        if args.resume:
            old = json.loads((exp / 'config.json').read_text())
            new = core_config(args)
            diff = sorted(k for k in set(old) | set(new) if k not in ('resume', 'stop_after_updates', 'registered')
                          and old.get(k) != new.get(k))
            if diff:
                raise SystemExit(f'--resume with a different configuration: {diff}')
            env_old = exp / 'environment.json'
            if env_old.exists():        # assets.Experiment and setup() rewrite it: keep the earlier invocation's copy
                shutil.copy2(env_old, exp / f'environment.before_resume_{time.strftime("%Y%m%dT%H%M%S")}.json')
        config = dict(core_config(args), resume=bool(args.resume),
                      registered=dict(prereg='VOD-PREREG VOD-E005 + Amendment 2', loss='REASONED_IDEAS l.4363-4364',
                                      rule6='l.4300-4303', s0_gate='l.4440'))
        with A.Experiment(exp, invocation, config) as rec:
            base_env = json.loads((exp / 'environment.json').read_text())
            rc = Healer(args, exp, base_env).run()
            rec.rc = rc
        return rc
    record = exp / 'closure_reads' / f'{Path(args.ckpt).stem}_{time.strftime("%Y%m%dT%H%M%S")}'
    args.record_dir = str(record)
    with A.Experiment(record, invocation, dict(vars(args), exp_dir=str(exp))) as rec:
        base_env = json.loads((record / 'environment.json').read_text())
        rc = cmd_closure(args, base_env)
        rec.rc = rc
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
