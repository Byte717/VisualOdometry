"""VOD-E021 (VOD-PREREG Amendment 19): re-fit the MoGe-2 neck and heads on a FROZEN trunk by distilling the frozen
unpruned teacher's raw head outputs on train-bucket frames, then read the result through the teacher harness.

Question. Every frozen-head harness read (VOD-E014 / E018 / E017) scores a trunk S inside the UNCHANGED MoGe-2 neck and
heads. E021 measures how much of S's gap to L a re-fit of the 26.5 M parameters outside the backbone closes.

Subjects (--subject, repeated; processed in the given order; tags make the read labels):
  vitl                                      tag SL: the unpruned teacher backbone (S_L, the procedure control).
  width:<harness plan dir>[:<plan name>]    tag SW-<plan name>: the zero-shot width trunk built exactly as `harness eval`
                                            builds it (harness.load_plan, compressed_blocks; parameter count, fc2 biases
                                            and, for a ridge plan, the compensated fc2 arrays checked against the plan).
                                            The plan must have been made for THIS teacher: its recorded teacher identity
                                            is the loaded one ('sha256:<weights>') or the same backbone injected
                                            ('injected:<backbone sha256>').
  tied:<harness plan dir>:<meanC|ps|psc>[:rank=<r>][:map=<rank map json>]
                                            tag ST-<tied label>: the zero-shot tied trunk, statistics collected as `harness
                                            eval --tied` collects them (harness.collect_tie_stats on the plan's recorded
                                            statistics frames, re-checked as train frames), built by harness.build_tied
                                            (registered F9 r101 aligned+split, ps eps 1e-4; rank / map are deviations
                                            unless they are the Amendment 17 T-ps+wf map).
  heal:<heal exp dir>[@u<update>]           tag SE-<exp name>-u<update>: a heal run (VOD-E017 arm) at one of its recorded
                                            checkpoints (default its final update). The student is rebuilt exactly as
                                            heal builds it, with heal.Healer's own methods (load_moge_base, build_width /
                                            the tied branch with whiten_stats reloading the run's recorded input_stats.pt)
                                            but never Healer.setup (which also prepares the dev_select probe); the
                                            checkpoint sha256 must equal checkpoints.csv's; it is loaded weight-only
                                            (heal.load_checkpoint) and checked (spec, weights, statistics, trunk, plan);
                                            LoRA is merged and the backbone exported by heal.export_backbone, the export of
                                            heal's own --harness-reads; that read's identity.json student_sha256 must equal
                                            the export's backbone sha256 when the read exists for the same checkpoint.

Procedure (identical for every subject; LOSS_VERSION):
  trunk     S frozen (eval, no gradient). Its outputs on each train frame are cached once per subject (below).
  heads     trainable: a deep copy of every teacher parameter outside teacher.m.encoder.backbone
            (encoder.output_projections, neck, points / normal / mask heads, scale head), counted from the module and
            asserted equal to harness.head_param_names(teacher.m) (ViT-L: 26,532,904). Mode eval throughout: MoGe-2's neck
            and heads hold no dropout and no running statistics (no buffers: asserted).
  data      every role-train frame of the manifest (registered: 132), RGB only (harness.rgb_input: heal.load_rgb reads only
            the 'rgb' array; area cap teacher_eval.MAX_AREA) at --tokens (1200) through moge_adapter.encode_layers, the
            encoder preprocessing (antialiased resize to 14 x the token grid, image mean / std). Firewall, before anything
            else: role train; group_bucket(dataset, group, 'vod1') recomputed inside the train buckets 0-79 and equal to
            the manifest bucket; no (dataset, group) and no frame id shared with any dev_select frame (manifest only).
            dev_select enters only through the registered harness reads; ground truth is never read here.
  targets   the frozen unpruned teacher's RAW head outputs on the same frame: its own encode_layers taps through its own
            neck and heads (head_forward), at the heads' native grid (2^(levels-1) = 16 x the token grid), before the
            bilinear resize to the image and before the output remap. Cached once per experiment.
  loss      per frame (head_forward of the re-fit heads on the cached trunk outputs vs the cached targets):
              points  mean over the 3 channels and every native-grid pixel of |p_S - p_T| on the RAW points output. MoGe-2
                      uses remap_output 'exp' (moge v2 _remap_points: points = (xy * e^z, e^z)), so the raw channels are
                      (x/z, y/z, log z): this IS L1 on log-depth plus the projective coordinates (moge_adapter.recover_depth
                      then only adds the recovered shift and the metric scale). Another remap is refused.
              mask    mean over pixels of BCE(z_S; p_T) - BCE(z_T; p_T), p_T = sigmoid(z_T) (torch
                      binary_cross_entropy_with_logits with the teacher's probability as the soft target, minus the target's
                      own entropy, a constant): the Bernoulli KL(p_T || p_S); gradient sigmoid(z_S) - p_T, as BCE's;
                      exactly 0 (value and gradient) at z_S = z_T.
              scale   |l_S - l_T| of the scale head's output l = log metric scale (moge_adapter.decode 'log_scale').
              normal  (only if the model has a normal head) mean over pixels of 1/2 ||n_S - n_T||^2, n = F.normalize(raw)
                      over channels: = 1 - cos(n_S, n_T) for unit vectors, and exactly 0 at equality.
            frame total = sum_k w_k loss_k; an update's loss is the mean over its --batch frames (single-frame forwards,
            gradients accumulated: frames differ in size).
  weights   --loss-weights auto (the rule, fixed before any data): w_k = 1 for every term unless the reference subject's
            u0 per-term losses (mean over the first training batch, heads = the teacher's) span more than R =
            WEIGHT_RATIO = 100 (max / min over the terms with a non-zero value); then w_k = clip(loss_points(u0) /
            loss_k(u0), 1/R, R): each term is brought to the points term's u0 magnitude, but no term is amplified or
            damped by more than R (a term the subject already matches has nothing to fit, and its noise must not steer
            the shared neck); a term exactly 0 keeps w = 1. Reference: --weight-ref <tag> (default the first non-vitl
            subject; only vitl -> unit). Computed once per experiment before the first update, written to weights.json,
            the same for every subject, part of every identity. --loss-weights unit: all 1.
            --mask-weight-max M (VOD-PREREG Amendment 26 section 5; default none = the rule above, bit for bit): after
            the rule (auto or unit), w_mask = min(w_mask, M), M finite and > 0. Only when given: config.json holds
            mask_weight_max, weights.json holds mask_weight_max and the rule text extended by the cap, and the run
            records '--mask-weight-max M' as a deviation (Amendment 20 section 1 has no cap). --resume refuses another
            value (config.json; weights.json).
  optimiser AdamW lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0; update u = 1..U uses lr_u = lr (1 + cos(pi
            (u - 1) / U)) / 2 (cosine decay to 0, no warm-up); --batch 4 frames per update; frame order heal.TrainStream
            (frames sorted by id; epoch e: np.random.default_rng([seed, 0x5EED, e]).permutation), sample s = (u-1)*batch+j;
            seed 0; no early stopping; fp32; --device mps|cpu (never cuda; MPS is never a silent fallback).
            Frames of a batch run forward + backward one at a time (gradient accumulation, loss / batch).
            --head-checkpoint off (default) | on: on runs the neck and the three conv heads under activation
            checkpointing in training (memory only, ~1/3 more head compute; same operations and values, gradients
            bit-identical on CPU). Estimate for one ViT-L frame at 1,200 tokens (storage-deduplicated tensors saved
            for backward, weights excluded, not memprofiled): ~2.0 GB off, ~0.7 GB on. Recorded in config.json.
  guards    heal.GuardLimits / memory_reading / guard_decision after every update (MPS driver > 12 GB up to update 10:
            abort; max RSS / driver > 24 GB: abort; free < 20 %, swap growth > 768 MiB: stop); a non-finite loss stops the
            run; the campaign disk cap (assets.footprint) before cache and checkpoint writes inside the campaign scratch.
  reads     at --reads (default 0,250,1000) the heads and the subject backbone are read by harness.read_model, label
            <exp name>-<tag>@u%04d (harness labels allow no colon); harness.controls (vitl / vitb) once per experiment;
            dump_root <teacher_eval DUMP_ROOT>/headfit/<exp name>. reads.csv; each row folder's identity.json (harness)
            carries this module's identity (code, subject identity incl. plan digest / statistics sha256 / checkpoint
            sha256, heads sha256, loss weights, schedule, config sha256), also written to subjects/<tag>/read_u%04d.json.
            The u0 read of every subject uses the teacher's own heads (the frozen-head read). At every read point the
            train-set loss (all train frames, forward only) is recorded in train_eval.csv.

Caches and checkpoints (<--cache-root>/<exp name>/, default <p1.SCRATCH>/headfit; i.e. the campaign scratch vod/headfit):
  targets/ and trunk/<tag>/: one .npz per frame (float32; trunk: 'taps' (n_taps, d, h, w) = the frozen trunk's tapped-layer
  maps before the output projections, 'cls' (d,) the last tapped layer's class token; targets: 'points', 'mask', 'normal',
  'log_scale'), sha256 per file in cache.json, every file verified on reuse. The bytes are estimated from the exact shapes
  and printed before writing; caches above --max-cache-gb (<= 6) at once are refused. A subject's trunk cache is deleted
  after its last read and the targets after the last subject (inside the cache root only, no symlink followed) unless
  --keep-caches. ckpt/<tag>/u%04d.pt (heads, every read point u > 0) and latest.pt (heads + AdamW state, the resume point;
  deleted when the subject completes); checkpoints.csv records sha256.
Resume: --resume continues each subject from its latest.pt (sha256 checked), skips complete reads and refuses any change of
  config.json (every knob), weights.json or a subject identity (subjects/<tag>/subject.json).

Analysis: `headfit analyze --exp-dir DIR` runs `harness analyze --rows DIR/reads --controls DIR/reads --h21 L=..,W=..`
  (VOD-E021 H21a-d, harness.hypotheses_h21; no statistics code here).

CLI (repository root, after `source /Users/Shared/Code/Globals/globalEnv/bin/activate`):
  python -m research_reset.vodepth.headfit run --exp-dir <experiments>/VOD-E021_headfit --manifest <frames.jsonl>
      --subject vitl --subject width:<plan dir> --subject tied:<plan dir>:ps --subject heal:<heal exp>@u0250 --device mps
  python -m research_reset.vodepth.headfit analyze --exp-dir <experiments>/VOD-E021_headfit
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
import re
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

EXPERIMENT = 'VOD-E021'
VERSION = 'headfit-1 (2026-12-25, track HF)'
REGISTRATION = 'VOD-PREREG Amendment 19 (VOD-E021 head re-fit by teacher-output distillation)'
USE_ASSETS = True               # assets.setup() / environment() (tests switch this off)
VITL_HEADS = 26_532_904         # MoGe-2 ViT-L parameters outside the backbone: 330,901,544 - 304,368,640 (VOD-E001)
HEAD_MODULES = ('neck', 'points_head', 'normal_head', 'mask_head', 'scale_head')
LOSS_TERMS = ('points', 'mask', 'scale', 'normal')
LOSS_VERSION = ('headfit-loss-1: points L1 on the raw (x/z, y/z, log z) output; mask BCE(z_S; p_T) - BCE(z_T; p_T); '
                'scale L1 on log scale; normal 1/2 ||n_S - n_T||^2; per-pixel means at the native head grid')
WEIGHT_RATIO = 100.0
# --mask-weight-max (VOD-PREREG Amendment 26 section 5): default None = no cap, the rule's dict unchanged bit for bit
MASK_WEIGHT_MAX_DEFAULT = None
MASK_CAP_RULE = '; then w_mask = min(w_mask, M), M = --mask-weight-max = {m!r} (VOD-PREREG Amendment 26 section 5)'
MAX_CACHE_GB = 6.0
REGISTERED = dict(updates=1000, reads='0,250,1000', batch=4, lr=1e-4, seed=0, tokens=HA.TOKENS, loss_weights='auto',
                  n_train=132)
BETAS, EPS, WEIGHT_DECAY = (0.9, 0.999), 1e-8, 0.0
CKPT_FORMAT = 'vod-headfit-ckpt-v1'
CACHE_FORMAT = 'vod-headfit-cache-v1'
RESUME_FREE = ('resume', 'stop_after_updates')
READ_FIELDS = ['time', 'subject', 'update', 'label', 'row_dir', 'n_ok', 'seconds', 'status', 'heads_sha256',
               'ckpt_sha256', 'error']
LOG_FIELDS = ['time', 'subject', 'update', 'lr', 'loss', *[f'loss_{k}' for k in LOSS_TERMS], 'frames', 'seconds',
              'mps_driver_bytes', 'rss_max_bytes', 'phys_footprint_bytes']
EVAL_FIELDS = ['time', 'subject', 'update', 'n_frames', 'loss', *[f'loss_{k}' for k in LOSS_TERMS], 'seconds']
CKPT_FIELDS = ['time', 'subject', 'kind', 'update', 'path', 'bytes', 'sha256', 'with_optimizer']
CLEAN_FIELDS = ['time', 'path', 'bytes', 'reason']


class Stop(Exception):
    """A registered stop (memory guard, disk cap, --stop-after-updates, non-finite loss): state saved, exit 3."""

    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind


class Refused(SystemExit):
    """A --resume or configuration that would mix two different experiments."""


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=P._jsonable).encode()).hexdigest()


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=P._jsonable))


def _parse_reads(text: str) -> List[int]:
    out = sorted({int(v) for v in str(text).split(',') if v.strip()})
    if not out:
        raise ValueError('--reads: at least one update')
    return out


# --------------------------------------------------------------------------------------------------------------------
# Heads: the trainable copy of everything outside the backbone, and its forward on cached trunk outputs
# --------------------------------------------------------------------------------------------------------------------
def tapped_layers(encoder) -> List[int]:
    il = encoder.intermediate_layers
    depth = len(encoder.backbone.blocks)
    return list(range(depth - il, depth)) if isinstance(il, int) else [int(v) for v in il]


def model_name(name: str) -> str:
    """Heads parameter name -> the MoGe model's own name (harness.head_param_names)."""
    return 'encoder.' + name if name.startswith('output_projections.') else name


class Heads(nn.Module):
    """encoder.output_projections + neck + points / normal / mask heads + scale head of a MoGe-2 model: deep copies
    (copy_modules=True, the trainable re-fit) or the model's own modules (False: the teacher's frozen targets)."""

    def __init__(self, model, copy_modules: bool = True):
        super().__init__()
        take = copy.deepcopy if copy_modules else (lambda m: m)
        enc = model.encoder
        self.output_projections = take(enc.output_projections)
        self.present = [n for n in HEAD_MODULES if hasattr(model, n)]
        for n in self.present:
            setattr(self, n, take(getattr(model, n)))
        if 'neck' not in self.present or 'points_head' not in self.present or 'scale_head' not in self.present:
            raise ValueError(f'a MoGe-2 model has a neck, a points head and a scale head; found {self.present}')
        self.remap_output = str(getattr(model, 'remap_output', ''))
        self.tapped = tapped_layers(enc)
        if len(self.output_projections) != len(self.tapped):
            raise ValueError(f'{len(self.output_projections)} output projections for taps {self.tapped}')
        if dict(self.named_buffers()):
            raise ValueError(f'buffers outside the backbone {sorted(dict(self.named_buffers()))[:5]}: the re-fit would '
                             'have to carry them')

    def state(self) -> Dict[str, torch.Tensor]:
        """{MoGe parameter name: CPU fp32 clone}: harness.read_model's heads_state."""
        return {model_name(n): p.detach().cpu().clone() for n, p in self.named_parameters()}

    def load_state(self, state: Dict[str, torch.Tensor]) -> None:
        params = {model_name(n): p for n, p in self.named_parameters()}
        if set(state) != set(params):
            raise ValueError(f'heads state names differ ({len(set(state) ^ set(params))} mismatches)')
        with torch.no_grad():
            for n, p in params.items():
                if tuple(state[n].shape) != tuple(p.shape):
                    raise ValueError(f'heads state {n}: shape {tuple(state[n].shape)} != {tuple(p.shape)}')
                p.copy_(state[n].to(device=p.device, dtype=p.dtype))


def heads_digest(heads: Heads) -> str:
    return HA.state_digest(heads.state())


def check_heads(heads: Heads, model) -> dict:
    """The trainable set is exactly the model's parameters outside the backbone (names, shapes, values); its count is
    derived from the module and, for the MoGe-2 ViT-L, equals VITL_HEADS."""
    names = HA.head_param_names(model)
    mine = {model_name(n): p for n, p in heads.named_parameters()}
    if set(mine) != set(names):
        raise AssertionError(f'heads parameters {sorted(set(mine) ^ set(names))[:5]} differ from the parameters outside '
                             'the backbone')
    own = dict(model.named_parameters())
    for n in names:
        if mine[n].shape != own[n].shape or not torch.equal(mine[n].detach().cpu(), own[n].detach().cpu()):
            raise AssertionError(f'heads parameter {n} differs from the teacher\'s')
    n_heads = sum(p.numel() for p in mine.values())
    bb = HA.backbone_of(model)
    derived = HA.count_params(model) - HA.count_params(bb)
    rep = HA.backbone_report(bb)
    if n_heads != derived:
        raise AssertionError(f'heads {n_heads:,} != model {HA.count_params(model):,} - backbone {HA.count_params(bb):,}')
    if rep['is_vitl'] and n_heads != VITL_HEADS:
        raise AssertionError(f'MoGe-2 ViT-L heads {n_heads:,} != {VITL_HEADS:,}')
    return dict(params=int(n_heads), tensors=len(names), modules=['encoder.output_projections'] + heads.present,
                is_vitl=bool(rep['is_vitl']), expected_vitl=VITL_HEADS, remap_output=heads.remap_output,
                tapped=heads.tapped)


def head_forward(heads: Heads, taps: Sequence[torch.Tensor], cls: torch.Tensor, image_hw: Tuple[int, int],
                 checkpoint: bool = False) -> dict:
    """moge_adapter.decode up to the RAW head outputs at the heads' native grid: the projections summed over the tapped
    maps (encode_layers / DINOv2Encoder), the uv planes of the image aspect per level, neck, heads[-1], scale head.
    Returns points (B, 3, h, w) raw, mask (B, 1, h, w) logits or None, normal (B, 3, h, w) raw or None, log_scale (B,).
    checkpoint=True (training, --head-checkpoint on): the neck and each conv head run under non-reentrant activation
    checkpointing, so only their inputs / outputs stay saved and one stack's activations are recomputed at a time in
    backward. Same operations, same values: outputs and gradients are bit-identical on CPU (tested)."""
    ma.add_pinned_moge()
    from moge.utils.geometry_torch import normalized_view_plane_uv
    feat = torch.stack([proj(t) for proj, t in zip(heads.output_projections, taps)], dim=1).sum(dim=1)
    bsz, _, bh, bw = feat.shape
    h, w = image_hw
    aspect = w / h
    levels = [feat, None, None, None, None]
    for level in range(5):
        uv = normalized_view_plane_uv(width=bw * 2 ** level, height=bh * 2 ** level, aspect_ratio=aspect,
                                      dtype=feat.dtype, device=feat.device)
        uv = uv.permute(2, 0, 1).unsqueeze(0).expand(bsz, -1, -1, -1)
        levels[level] = uv if levels[level] is None else torch.cat([levels[level], uv], dim=1)
    if checkpoint and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint as _ckpt

        def run(module, x):
            return _ckpt(module, x, use_reentrant=False)
    else:
        def run(module, x):
            return module(x)
    neck_feats = run(heads.neck, levels)
    out = dict(points=run(heads.points_head, neck_feats)[-1],
               mask=run(heads.mask_head, neck_feats)[-1] if 'mask_head' in heads.present else None,
               normal=run(heads.normal_head, neck_feats)[-1] if 'normal_head' in heads.present else None,
               log_scale=heads.scale_head(cls).squeeze(1))
    return out


def frame_losses(out: dict, tgt: dict) -> Dict[str, torch.Tensor]:
    """The registered per-frame terms (module docstring 'loss'); a term the model lacks is absent."""
    terms = {'points': (out['points'] - tgt['points']).abs().mean()}
    if out.get('mask') is not None:
        zt = tgt['mask']
        pt = torch.sigmoid(zt)
        terms['mask'] = (F.binary_cross_entropy_with_logits(out['mask'], pt) -
                         F.binary_cross_entropy_with_logits(zt, pt))
    terms['scale'] = (out['log_scale'] - tgt['log_scale']).abs().mean()
    if out.get('normal') is not None:
        ns, nt = F.normalize(out['normal'], dim=1), F.normalize(tgt['normal'], dim=1)
        terms['normal'] = 0.5 * (ns - nt).pow(2).sum(dim=1).mean()
    return terms


def weighted(terms: Dict[str, torch.Tensor], weights: Dict[str, float]) -> torch.Tensor:
    total = None
    for k in LOSS_TERMS:
        if k in terms:
            v = terms[k] * float(weights[k])
            total = v if total is None else total + v
    return total


def lr_at(u: int, lr: float, updates: int) -> float:
    """Cosine decay to 0 over `updates`, no warm-up: lr (1 + cos(pi (u - 1) / U)) / 2 for update u (1-based)."""
    return float(lr) * 0.5 * (1.0 + math.cos(math.pi * (int(u) - 1) / max(1, int(updates))))


def check_mask_weight_max(value) -> float:
    """--mask-weight-max: a finite number > 0 (VOD-PREREG Amendment 26 section 5). Returns it as a float."""
    try:
        m = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'--mask-weight-max must be a finite number > 0, got {value!r}') from None
    if not (math.isfinite(m) and m > 0):
        raise ValueError(f'--mask-weight-max must be a finite number > 0, got {value!r}')
    return m


def weights_rule(terms_u0: Optional[Dict[str, float]], mode: str,
                 mask_max: Optional[float] = MASK_WEIGHT_MAX_DEFAULT) -> dict:
    """--loss-weights auto / unit (module docstring 'weights'). terms_u0: the reference subject's u0 per-term means.
    mask_max (--mask-weight-max, VOD-PREREG Amendment 26 section 5): after the rule, w['mask'] = min(w['mask'],
    mask_max); then (only then) the dict also holds mask_weight_max and the rule text extended by the cap. None returns
    exactly the rule's dict."""
    out = _weights_rule(terms_u0, mode)
    if mask_max is None:
        return out
    m = check_mask_weight_max(mask_max)
    w = dict(out['weights'])
    w['mask'] = min(float(w['mask']), m)
    out.update(weights=w, rule=out['rule'] + MASK_CAP_RULE.format(m=m), mask_weight_max=m)
    return out


def _weights_rule(terms_u0: Optional[Dict[str, float]], mode: str) -> dict:
    """The Amendment 20 section 1 rule alone (weights_rule without a mask cap; unchanged since VOD-E021)."""
    present = sorted(terms_u0) if terms_u0 else list(LOSS_TERMS)
    unit = {k: 1.0 for k in LOSS_TERMS}
    rule = (f'auto: w_k = 1 unless the reference u0 terms span > R = {WEIGHT_RATIO:g}x (max / min over non-zero '
            'terms); then w_k = clip(loss_points(u0) / loss_k(u0), 1/R, R), a zero term keeps 1')
    if mode == 'unit' or not terms_u0:
        return dict(mode=mode, weights=unit, rule=rule if mode == 'auto' else 'unit: every w_k = 1', ratio=None,
                    applied='unit', terms_u0=terms_u0, present=present)
    pos = {k: float(v) for k, v in terms_u0.items() if float(v) > 0}
    ratio = max(pos.values()) / min(pos.values()) if pos else None
    if ratio is None or ratio <= WEIGHT_RATIO:
        return dict(mode=mode, weights=unit, rule=rule, ratio=ratio, applied='unit', terms_u0=terms_u0,
                    present=present)
    base = pos.get('points') or max(pos.values())
    w = dict(unit)
    for k, v in pos.items():
        w[k] = min(WEIGHT_RATIO, max(1.0 / WEIGHT_RATIO, base / v))
    return dict(mode=mode, weights=w, rule=rule, ratio=ratio, applied='scaled', terms_u0=terms_u0, present=present)


# --------------------------------------------------------------------------------------------------------------------
# Frames and the train / dev firewall
# --------------------------------------------------------------------------------------------------------------------
class FirewallError(ValueError):
    pass


def check_firewall(train: Sequence[P.Frame], dev: Sequence[P.Frame]) -> dict:
    """Every training frame: role train, recomputed group bucket inside the train buckets (salt 'vod1') and equal to the
    manifest bucket; no (dataset, group) or frame id shared with dev_select. Raises FirewallError."""
    if not train:
        raise FirewallError('no train frames')
    bad = []
    for f in train:
        b = group_bucket(f.dataset, f.group, P.SALT) if f.dataset and f.group else None
        if f.role != 'train' or b is None or not H.TRAIN_BUCKETS[0] <= b <= H.TRAIN_BUCKETS[1] or \
                (f.bucket is not None and int(f.bucket) != b):
            bad.append(f'{f.id} (role {f.role!r}, manifest bucket {f.bucket}, recomputed {b})')
    if bad:
        raise FirewallError(f'{len(bad)} frames are not train-bucket train frames (buckets {H.TRAIN_BUCKETS}): {bad[:5]}')
    tg = {(f.dataset, f.group) for f in train}
    dg = {(f.dataset, f.group) for f in dev}
    if tg & dg:
        raise FirewallError(f'train and dev_select frames share groups {sorted(tg & dg)[:5]}')
    ids = {f.id for f in train} & {f.id for f in dev}
    if ids:
        raise FirewallError(f'train and dev_select share frame ids {sorted(ids)[:5]}')
    return dict(n_train=len(train), n_dev_select=len(dev), train_groups=len(tg), dev_groups=len(dg),
                by_family=P.subset_counts(train), buckets=sorted({int(group_bucket(f.dataset, f.group, P.SALT))
                                                                  for f in train}),
                ids_sha256=hashlib.sha256('\n'.join(sorted(f.id for f in train)).encode()).hexdigest())


def load_train_frames(manifest: Path) -> Tuple[List[P.Frame], dict]:
    """Role-train frames of the manifest WITHOUT a bucket filter (the firewall checks the buckets instead of silently
    dropping a misfiled frame) and the dev_select frames (manifest records only), then check_firewall."""
    skipped: List[dict] = []
    train = P.load_frames(Path(manifest), None, None, ['train'], None, P.SALT, None, skipped)
    dev = P.load_frames(Path(manifest), None, None, ['dev_select'], None, P.SALT, None, [])
    info = check_firewall(train, dev)
    info['manifest_records_not_ok'] = skipped
    return sorted(train, key=lambda f: f.id), info


# --------------------------------------------------------------------------------------------------------------------
# Subjects
# --------------------------------------------------------------------------------------------------------------------
def parse_subject(text: str) -> dict:
    t = str(text).strip()
    if t == 'vitl':
        return dict(kind='vitl', spec=t, tag='SL')
    kind, sep, rest = t.partition(':')
    if not sep or not rest:
        raise ValueError(f'--subject {t!r}: vitl | width:<plan dir>[:<plan name>] | tied:<plan dir>:<metric>[:rank=<r>]'
                         '[:map=<file>] | heal:<exp dir>[@u<update>]')
    if kind == 'width':
        plan_dir, _, name = rest.partition(':')
        return dict(kind='width', spec=t, plan_dir=plan_dir, plan_name=name or 'selected')
    if kind == 'tied':
        parts = rest.split(':')
        if len(parts) < 2 or parts[1] not in T.TIE_METRICS:
            raise ValueError(f'--subject {t!r}: tied:<plan dir>:<{"|".join(T.TIE_METRICS)}>[:rank=<r>][:map=<file>]')
        out = dict(kind='tied', spec=t, plan_dir=parts[0], metric=parts[1], rank=None, rank_map=None)
        for p in parts[2:]:
            k, _, v = p.partition('=')
            if k == 'rank' and v.isdigit():
                out['rank'] = int(v)
            elif k == 'map' and v:
                out['rank_map'] = v
            else:
                raise ValueError(f'--subject {t!r}: unknown tied option {p!r} (rank=<int>, map=<file>)')
        return out
    if kind == 'heal':
        exp, _, upd = rest.partition('@')
        if upd and not re.fullmatch(r'u\d+', upd):
            raise ValueError(f'--subject {t!r}: heal:<exp dir>[@u<update>]')
        return dict(kind='heal', spec=t, exp_dir=exp, update=int(upd[1:]) if upd else None)
    raise ValueError(f'--subject {t!r}: unknown kind {kind!r}')


def backbone_with_blocks(bb: nn.Module, blocks: Sequence[nn.Module]) -> nn.Module:
    """A new backbone object of bb's class sharing every child, parameter and buffer of bb except .blocks (heal
    export_backbone's construction); harness.read_model refuses the teacher's own backbone object."""
    memo = {id(m): m for m in bb.children()}
    memo.update({id(p): p for p in bb._parameters.values() if p is not None})
    memo.update({id(b): b for b in bb._buffers.values() if b is not None})
    memo[id(bb.blocks)] = nn.ModuleList(list(blocks))
    return copy.deepcopy(bb, memo).eval()


def _plan_identity(teacher, plan_dir: Path) -> str:
    s = json.loads((Path(plan_dir) / 'summary.json').read_text())
    pid = ((s.get('result') or {}).get('teacher') or {}).get('identity')
    rec = getattr(teacher, 'harness_record', None) or {}
    digest = HA.backbone_digest(HA.teacher_backbone(teacher))
    ok = {str(rec.get('identity')), f'injected:{digest}'}
    if pid not in ok:
        raise ValueError(f'{plan_dir}: plan teacher {pid} is not this teacher ({sorted(ok)})')
    return str(pid)


def build_vitl(teacher) -> Tuple[nn.Module, dict]:
    bb = HA.teacher_backbone(teacher)
    sbb = backbone_with_blocks(bb, list(bb.blocks))
    rec = getattr(teacher, 'harness_record', None) or {}
    return sbb, dict(kind='vitl', teacher=rec.get('identity'), backbone_sha256=HA.backbone_digest(sbb),
                     backbone_params=HA.count_params(sbb), deviations=[])


def build_width(teacher, s: dict, tokens: int) -> Tuple[nn.Module, dict]:
    """harness run_eval's W build (load_plan, compressed_blocks and its checks) into a new backbone object."""
    plan_dir = Path(s['plan_dir'])
    bb = HA.teacher_backbone(teacher)
    rep = HA.backbone_report(bb)
    dm = WP.dims(bb)
    full = rep['params']['full']
    pid = _plan_identity(teacher, plan_dir)
    plans, means, pinfo, fc2 = HA.load_plan(plan_dir, bb, pid)
    name = pinfo['selected'] if s['plan_name'] == 'selected' else s['plan_name']
    if not name or name not in plans:
        raise ValueError(f'plan {s["plan_name"]!r} -> {name!r} not in {list(plans)}')
    plan = plans[name]
    if pinfo.get('tokens') is not None and int(pinfo['tokens']) != int(tokens):
        raise ValueError(f'plan statistics at {pinfo["tokens"]} tokens; head fit at {tokens}')
    keep_counts = plan.mlp_keep.sum(1)
    keep = int(pinfo['keep'] if pinfo.get('keep') is not None else keep_counts.max())
    expected = HA.expected_backbone(full, dm, keep)
    pred = WP.predicted_trunk(full, dm, plan)
    blocks = HA.compressed_blocks(bb, plan, means)
    sbb = backbone_with_blocks(bb, blocks)
    measured = HA.count_params(sbb)
    if not (measured == pred == expected):
        raise AssertionError(f'{name}: backbone params {measured:,} != predicted {pred:,} / expected {expected:,}')
    if rep['is_vitl'] and measured != full - 24 * 2049 * (4096 - keep):
        raise AssertionError(f'{name}: backbone params {measured:,} != 304,368,640 - 24*2049*(4096-{keep})')
    if not np.array_equal(HA.built_fc2_biases(blocks), fc2[pinfo['names'].index(name)]):
        raise AssertionError(f'{name}: compressed fc2 biases differ from plan.npz fc2_bias')
    if plan.comp and HA.built_comp_digest(blocks, plan) != plan.comp_digest:
        raise AssertionError(f'{name}: compressed fc2 arrays differ from the plan\'s compensated arrays')
    dev = ([f'plan {name} is not the plan run\'s selected plan {pinfo["selected"]}'] if name != pinfo['selected']
           else []) + ([f'plan run status {pinfo["summary_status"]}'] if pinfo['summary_status'] != 'complete' else [])
    ident = dict(kind='width', plan_dir=str(plan_dir), plan_name=name, plan_selected=pinfo['selected'],
                 plan_sha256=pinfo['sha256'], plan_digest=plan.digest(), plan_teacher_identity=pid, keep=keep,
                 allocation=plan.allocation, criterion=plan.criterion, bias_comp=plan.bias_comp, comp=plan.comp,
                 comp_digest=plan.comp_digest if plan.comp else None, compressed_backbone=measured,
                 harness_label=f'vitl-W{keep}' + (WP.RIDGE_SUFFIX[plan.comp] if plan.comp else ''),
                 backbone_sha256=HA.backbone_digest(sbb), backbone_params=measured, tokens=int(tokens),
                 deviations=dev)
    return sbb, ident


def build_tied(teacher, s: dict, tokens: int, manifest: Path, device: str) -> Tuple[nn.Module, dict]:
    """harness run_eval's tied build (tied_spec on the eval options, collect_tie_stats on the plan's statistics frames,
    build_tied) into a new backbone object."""
    plan_dir = Path(s['plan_dir'])
    ns = _tied_namespace(s, tokens, manifest, device)
    model = teacher.m
    bb = HA.teacher_backbone(teacher)
    rep = HA.backbone_report(bb)
    dm = WP.dims(bb)
    pid = _plan_identity(teacher, plan_dir)
    _, _, pinfo, _ = HA.load_plan(plan_dir, bb, pid)
    trm = HA.tied_rank_map(ns)
    spec = HA.tied_spec(ns, dm['depth'], s['metric'], trm)
    if spec.rank_map:
        T.check_rank_map_caps(spec, dm['d'], dm['hidden'])
    tlabel = HA.tied_label(spec, ns.tied_label)
    ids = pinfo.get('stats_frames') or []
    sframes = HA._plan_train_frames(ns, ids, 'tied statistics')
    check_firewall(sframes, P.load_frames(Path(manifest), None, None, ['dev_select'], None, P.SALT, None, []))
    sitems, sfail = HA.prepare_items(sframes, int(tokens), TE.MAX_AREA)
    if sfail:
        raise RuntimeError(f'tied statistics frames failed to load: {sfail}')
    need_means = spec.tie_metric == 'psc'
    t0 = time.time()
    got = HA.collect_tie_stats(model, (it.x.to(device) for it in sitems), int(tokens), H.tied_blocks(spec),
                               with_means=need_means)
    C, mu, cnt = got if need_means else (got, None, None)
    tstats = (C, mu, cnt, dict(n_stats_frames=len(sitems), stats_seconds=time.time() - t0))
    del sitems, got
    apps, tinfo = HA.build_tied(model, spec, None, int(tokens), device, stats=tstats)
    del tstats, C, mu, cnt
    sbb = backbone_with_blocks(bb, apps)
    measured = HA.count_params(sbb)
    pred = T.spec_trunk_params(spec, dm['d'], dm['hidden'], n_pos=int(bb.pos_embed.shape[1]),
                               patch=int(getattr(bb, 'patch_size', 14)))
    if not (measured == pred == tinfo['trunk_unique_params']):
        raise AssertionError(f'tied {spec.label}: backbone params {measured:,} != spec_trunk_params {pred:,} / trunk '
                             f'{tinfo["trunk_unique_params"]:,}')
    want = HA.expected_tied_vitl(spec)
    if rep['is_vitl'] and want is not None and measured != want:
        raise AssertionError(f'tied {spec.label}: backbone {measured:,} != {want:,}')
    dev = HA.tied_rank_map_deviations(trm, [(spec, tlabel)], ns)
    if int(ns.tied_rank) != HA.TIED_DEFAULT['rank'] and not dev:
        dev.append(f'tied rank {ns.tied_rank} (registered {HA.TIED_DEFAULT["rank"]})')
    if pinfo['summary_status'] != 'complete':
        dev.append(f'plan run status {pinfo["summary_status"]}')
    ident = dict(kind='tied', plan_dir=str(plan_dir), plan_sha256=pinfo['sha256'], plan_teacher_identity=pid,
                 spec=spec.label, harness_label=tlabel, layout=ns.tied_layout, rank=int(ns.tied_rank),
                 init=ns.tied_init, tie_metric=spec.tie_metric, ps_eps=spec.ps_eps,
                 rank_map=None if trm is None else {k: v for k, v in trm.items() if k != 'entries'},
                 stats_sha256=tinfo['stats_sha256'], means_sha256=tinfo.get('means_sha256'),
                 stats_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(), n_stats_frames=len(ids),
                 compressed_backbone=measured, backbone_sha256=HA.backbone_digest(sbb), backbone_params=measured,
                 tokens=int(tokens), deviations=dev)
    return sbb, ident


def _heal_run_args(exp: Path, device: str):
    """heal cmd_closure's reconstruction of the run's arguments from its config.json (device: this run's)."""
    cfg = json.loads((exp / 'config.json').read_text())
    a = H.build_parser().parse_args(['run', '--exp-dir', str(exp), '--manifest', cfg['manifest']])
    for k, v in cfg.items():
        if hasattr(a, k):
            setattr(a, k, v)
    a.device = str(device)
    a.resume = False
    return a, cfg


def build_heal(s: dict, device: str, record_dir: Path) -> Tuple[nn.Module, dict]:
    """The heal arm's student at a recorded checkpoint, built as heal.Healer.setup builds it (minus the dev_select
    probe), loaded weight-only, LoRA merged and exported by heal.export_backbone (module docstring)."""
    exp = Path(s['exp_dir'])
    a, cfg = _heal_run_args(exp, device)
    record_dir.mkdir(parents=True, exist_ok=True)
    h = H.Healer(a, exp, {}, record_dir=record_dir)
    if h.source != 'moge-vitl':
        raise ValueError(f'{exp}: trunk source {h.source!r}; a head re-fit subject must be a MoGe-trunk heal run')
    if a.layout == 'D':
        raise ValueError(f'{exp}: layout D has fewer applications than the teacher heads read')
    whiten = getattr(a, 'whiten', 'off')
    h.device = backend.select_device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    h.moge_record = {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in dict(TE.resolve_weights(H.MOGE_MODEL, None, 'pinned')).items()}
    h.weights_l = Path(h.moge_record['path'])
    h.weights_sha = {'l': h.moge_record.get('sha256'), 'b': None}
    train = P.load_frames(Path(a.manifest), None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])
    ok = []
    for f in train:         # setup's rule: every loadable train frame (RGB only)
        try:
            H.load_rgb(f.path)
            ok.append(f)
        except Exception:   # noqa: BLE001  (heal's run recorded the same failure)
            pass
    frames = sorted(ok, key=lambda f: f.id)
    h.stats_frames = (H.select_stats_frames(frames, getattr(a, 'stats_images', H.STATS_DEFAULT_IMAGES))
                      if whiten == 'on' else [])
    h.code_digest = str(TE.vodepth_digest()['combined'])
    arch = json.loads(a.arch_l) if a.arch_l else None
    h.base = h.load_moge_base(arch)
    depth = len(h.base.blocks)
    rank = 'full' if str(a.rank) == 'full' else int(a.rank)
    ln_fix = h.device.type == 'mps' and a.mps_ln_fix == 'cpu'
    tie_log: List[dict] = []
    if a.layout == 'W':
        rank = h.build_width(rank, ln_fix)
    else:
        drops = H._parse_ints(a.drops) if a.drops else None
        f8 = T.parse_pairs(a.f8_untie)[0] if a.f8_untie else None
        rank_map = ()
        if getattr(a, 'rank_map', None):
            default, rank_map, file_sha = T.load_rank_map(a.rank_map)
            if cfg.get('rank_map_sha256') and cfg['rank_map_sha256'] != file_sha:
                raise ValueError(f'{a.rank_map}: rank map changed since the heal run (sha256 {file_sha[:12]})')
            h.rank_map_info = dict(path=str(a.rank_map), file_sha256=file_sha, default_rank=rank,
                                   default_rank_in_file=default)
        h.spec = H.make_spec(a.layout, depth, rank, a.init, drops, f8, whiten=whiten == 'on',
                             tie_metric=getattr(a, 'tie_metric', 'meanC'), ps_eps=float(getattr(a, 'ps_eps', T.PS_EPS)),
                             rank_map=rank_map)
        T.check_rank_map_caps(h.spec, h.base.embed_dim, h.base.blocks[0].mlp.fc1.out_features)
        cache = H.spec_max_rank(h.spec) if h.spec.rank_map else (rank if isinstance(rank, int) else 0)
        if h.spec.whiten:
            stats = h.whiten_stats()        # reloads the run's recorded input_stats.pt (sha256 / meta checked)
            builder = T.TyingBuilder(h.base, stats=stats, max_cached=max(128, 2 * cache), means=h.whiten_means)
            h.student, h.teacher, h.model_info = H.build_models(h.base, h.spec, h.device, ln_fix, builder)
            tie_log = builder.tie_log
            del builder, stats
            h.whiten_means = None
            gc.collect()
        else:
            h.student, h.teacher, h.model_info = H.build_models(h.base, h.spec, h.device, ln_fix)
    d = h.base.embed_dim
    hidden = h.base.blocks[0].mlp.fc1.out_features
    if isinstance(rank, int):
        if a.layout == 'W':
            exp_n = H.width_trainable(d, h.model_info['width']['hidden_per_block'], rank)
        elif h.spec.rank_map:
            exp_n = H.expected_trainable_spec(h.spec, d, hidden)
        else:
            exp_n = H.expected_trainable(d, hidden, rank, len(H.tied_positions(h.student)))
        if h.model_info['trainable'] != exp_n:
            raise AssertionError(f'heal student trainable {h.model_info["trainable"]:,} != {exp_n:,}')
    if a.layout not in H.UNTIED_LAYOUTS:
        h.model_info['tie'] = h.tie_record(d, hidden, tie_log)
    if len(h.student.apps) != len(h.teacher.apps) or tuple(h.student.taps) != tuple(h.teacher.taps):
        raise ValueError('the heal student does not have the teacher\'s applications and taps')
    # the checkpoint: recorded path and sha256, weight-only load, heal's own checks
    upd = int(s['update_resolved']) if s.get('update_resolved') is not None else (
        int(s['update']) if s.get('update') is not None else int(a.updates))
    path = h.ckpt_dir / f'u{upd:04d}.pt'
    rows = [r for r in P.read_csv(exp / 'checkpoints.csv') if r['path'] == str(path)]
    if not rows:
        raise FileNotFoundError(f'{exp}: no checkpoints.csv row for {path}')
    sha = H.sha256_file(path)
    if sha != rows[-1]['sha256']:
        raise ValueError(f'{path}: sha256 {sha[:12]} != recorded {rows[-1]["sha256"][:12]}')
    meta = H.load_checkpoint(path, h.student)
    if meta.get('spec_label') != h.spec.label:
        raise ValueError(f'{path}: checkpoint is {meta.get("spec_label")}, the rebuilt student is {h.spec.label}')
    if int(meta.get('update', -1)) != upd:
        raise ValueError(f'{path}: checkpoint meta update {meta.get("update")} != {upd}')
    H.check_weights_meta(meta, h.weights_sha.get('l'), path)
    h.check_stats_meta(meta, path)
    h.check_source_meta(meta, path)
    h.student.eval()
    bb = H.export_backbone(h.student, h.teacher)
    n_params = HA.count_params(bb)
    if h.width_info is not None and n_params != h.model_info['width']['merged_backbone']:
        raise AssertionError(f'heal export {n_params:,} != merged backbone {h.model_info["width"]["merged_backbone"]:,}')
    digest = HA.backbone_digest(bb)
    heal_read = exp / H.HARNESS_DIR / f'{exp.name}@u{upd:04d}_dev' / 'identity.json'
    hr = None
    if heal_read.is_file():
        rid = json.loads(heal_read.read_text())
        same_ckpt = (rid.get('identity') or {}).get('ckpt_sha256') == sha
        hr = dict(path=str(heal_read), student_sha256=rid.get('student_sha256'), ckpt_sha256=(
            rid.get('identity') or {}).get('ckpt_sha256'), same_checkpoint=same_ckpt,
            match=bool(same_ckpt and rid.get('student_sha256') == digest))
        if same_ckpt and rid.get('student_sha256') != digest:
            raise AssertionError(f'{exp.name}@u{upd:04d}: the export sha256 {digest[:12]} differs from heal\'s own '
                                 f'harness-read export {str(rid.get("student_sha256"))[:12]}')
    ident = dict(kind='heal', exp_dir=str(exp), exp_name=exp.name, update=upd, ckpt=str(path), ckpt_sha256=sha,
                 heal_config_sha256=H.sha256_file(exp / 'config.json'), spec=h.spec.label, layout=a.layout,
                 trunk_sha256=getattr(h, 'trunk_sha', None), teacher_weights_sha256=h.weights_sha.get('l'),
                 width_plan_digest=(h.width_info or {}).get('digest'),
                 stats_sha256=(h.whiten_info or {}).get('stats_sha256'),
                 means_sha256=(h.whiten_info or {}).get('means_sha256'), heal_vodepth_sha256=meta.get('vodepth_sha256'),
                 export='heal.export_backbone (LoRA merged)', backbone_sha256=digest, backbone_params=n_params,
                 heal_read=hr, deviations=[] if upd == int(a.updates) else [f'update {upd} is not the run\'s final '
                                                                              f'update {a.updates}'])
    dev = h.device
    h.student = h.teacher = h.base = None
    del h
    gc.collect()
    P.free(dev)
    return bb, ident


def _tied_namespace(s: dict, tokens: int, manifest: Path, device: str):
    argv = ['eval', '--manifest', str(manifest), '--plan', str(s['plan_dir']), '--device', str(device), '--tokens',
            str(int(tokens)), '--tied', '--tied-metrics', s['metric']]
    if s.get('rank') is not None:
        argv += ['--tied-rank', str(int(s['rank']))]
    if s.get('rank_map'):
        argv += ['--tied-rank-map', str(s['rank_map'])]
    ns = HA.build_parser().parse_args(argv)
    HA.check_eval_tied_args(ns)
    return ns


def resolve_subject(s: dict, teacher, tokens: int, manifest: Path, device: str) -> dict:
    """The names a subject's tag is made of, without building it: the plan name ('selected' -> the plan run's
    selection), the harness tied label (harness.tied_spec / tied_label), the heal update (default: the run's final)."""
    s = dict(s)
    if s['kind'] == 'width':
        res = (json.loads((Path(s['plan_dir']) / 'summary.json').read_text()).get('result') or {})
        s['plan_name_resolved'] = res.get('selected') if s['plan_name'] == 'selected' else s['plan_name']
        if not s['plan_name_resolved']:
            raise ValueError(f'{s["plan_dir"]}: no selected plan')
    elif s['kind'] == 'tied':
        ns = _tied_namespace(s, tokens, manifest, device)
        depth = len(HA.teacher_backbone(teacher).blocks)
        s['tied_label'] = HA.tied_label(HA.tied_spec(ns, depth, s['metric'], HA.tied_rank_map(ns)), ns.tied_label)
    elif s['kind'] == 'heal':
        cfg = json.loads((Path(s['exp_dir']) / 'config.json').read_text())
        s['update_resolved'] = int(s['update']) if s.get('update') is not None else int(cfg['updates'])
    s['tag'] = subject_tag(s)
    return s


def subject_tag(s: dict) -> str:
    """SL | SW-<plan name> | ST-<harness tied label without 'vitl-'> | SE-<heal exp name>-u<update> (resolved names)."""
    if s['kind'] == 'vitl':
        return 'SL'
    if s['kind'] == 'width':
        return 'SW-' + HA._safe(s.get('plan_name_resolved') or s['plan_name'])
    if s['kind'] == 'tied':
        lab = s.get('tied_label') or s['metric']
        return 'ST-' + HA._safe(lab[5:] if lab.startswith('vitl-') else lab)
    upd = s.get('update_resolved', s.get('update'))
    return 'SE-' + HA._safe(Path(s['exp_dir']).name) + ('' if upd is None else f'-u{int(upd):04d}')


def check_resolved(s: dict, ident: dict) -> None:
    """The built subject is the one its tag names."""
    got = {'width': ident.get('plan_name'), 'tied': ident.get('harness_label'), 'heal': ident.get('update')}.get(s['kind'])
    want = {'width': s.get('plan_name_resolved'), 'tied': s.get('tied_label'), 'heal': s.get('update_resolved')}.get(
        s['kind'])
    if got != want:
        raise AssertionError(f'subject {s["spec"]}: built {got!r}, tag names {want!r}')


# --------------------------------------------------------------------------------------------------------------------
# Trunk outputs and the caches
# --------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def backbone_in(model, bb: nn.Module):
    enc = model.encoder
    orig = enc.backbone
    enc.backbone = bb
    try:
        yield
    finally:
        enc.backbone = orig


@torch.no_grad()
def trunk_outputs(model, bb: nn.Module, x: torch.Tensor, tokens: int) -> dict:
    """moge_adapter.encode_layers with `bb` as the encoder backbone: the tapped-layer maps (before the output
    projections) stacked (n_taps, d, h, w), the last tapped layer's class token (d,), the token grid and image size."""
    with backbone_in(model, bb):
        enc = ma.encode_layers(model, x, int(tokens))
    taps = torch.stack([enc['layers'][layer] for layer in enc['tapped']], dim=1)[0]
    return dict(taps=taps.float().cpu(), cls=enc['cls'][0].float().cpu(), grid=(enc['base_h'], enc['base_w']),
                image_hw=tuple(int(v) for v in enc['image_hw']))


def head_grid_factor(heads: Heads) -> int:
    return 2 ** (len(heads.neck.res_blocks) - 1)


def estimate_bytes(grids: Sequence[Tuple[int, int]], n_taps: int, d: int, factor: int, channels: int) -> dict:
    """Exact array bytes (float32) of the trunk cache of one subject and of the targets, from the token grids."""
    trunk = sum(4 * (n_taps * d * gh * gw + d + 2) for gh, gw in grids)
    tgt = sum(4 * (channels * (factor * gh) * (factor * gw) + 1 + 2) for gh, gw in grids)
    return dict(trunk_per_subject=int(trunk), targets=int(tgt), frames=len(grids))


class FrameCache:
    """<root>/: one .npz per frame and cache.json {format, kind, identity, files: {frame id: {file, sha256, bytes}},
    complete}. A file is written atomically, then recorded; reuse verifies every recorded sha256."""

    def __init__(self, root: Path, kind: str, identity: dict):
        self.root, self.kind, self.identity = Path(root), kind, _jsonable(identity)
        self.meta_path = self.root / 'cache.json'
        self.meta = dict(format=CACHE_FORMAT, kind=kind, identity=self.identity, files={}, complete=False,
                         created=_now(), writes=0)
        if self.meta_path.is_file():
            old = json.loads(self.meta_path.read_text())
            if old.get('format') != CACHE_FORMAT or old.get('kind') != kind or old.get('identity') != self.identity:
                raise Refused(f'{self.root}: cache of another identity ({old.get("kind")}); refusing to reuse or mix it')
            self.meta = old

    @property
    def complete(self) -> bool:
        return bool(self.meta.get('complete'))

    def verify(self, ids: Sequence[str]) -> int:
        """Every recorded file exists with its sha256; returns the verified bytes. Missing ids are not an error here."""
        n = 0
        for fid in ids:
            rec = self.meta['files'].get(fid)
            if rec is None:
                continue
            p = self.root / rec['file']
            if p.is_symlink() or not p.is_file() or H.sha256_file(p) != rec['sha256']:
                raise Refused(f'{p}: cache file missing or changed (sha256 {rec["sha256"][:12]} recorded)')
            n += int(rec['bytes'])
        return n

    def has(self, fid: str) -> bool:
        return fid in self.meta['files']

    def write(self, fid: str, arrays: Dict[str, np.ndarray]) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        name = HA._safe(fid) + '.npz'
        p = self.root / name
        tmp = self.root / (name + '.part.npz')
        np.savez(tmp, **arrays)
        with open(tmp, 'rb') as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, p)
        rec = dict(file=name, sha256=H.sha256_file(p), bytes=p.stat().st_size)
        self.meta['files'][fid] = rec
        self.meta['writes'] = int(self.meta.get('writes', 0)) + 1
        P.atomic_json(self.meta_path, self.meta)
        return rec

    def finish(self, ids: Sequence[str]) -> None:
        missing = [i for i in ids if i not in self.meta['files']]
        if missing:
            raise RuntimeError(f'{self.root}: {len(missing)} frames missing from the cache')
        self.meta['complete'] = True
        self.meta['combined_sha256'] = _sha_json({i: self.meta['files'][i]['sha256'] for i in sorted(ids)})
        self.meta['bytes'] = int(sum(self.meta['files'][i]['bytes'] for i in ids))
        P.atomic_json(self.meta_path, self.meta)

    def load(self, fid: str) -> Dict[str, np.ndarray]:
        with np.load(self.root / self.meta['files'][fid]['file'], allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def tree_bytes(root: Path) -> int:
    total = 0
    if Path(root).is_dir():
        for dirpath, _dirs, files in os.walk(root, followlinks=False):
            for n in files:
                st = os.lstat(os.path.join(dirpath, n))
                if not os.path.islink(os.path.join(dirpath, n)):
                    total += st.st_size
    return total


def safe_remove(path: Path, root: Path) -> int:
    """Delete a campaign-owned cache path verified to be inside `root` (no symlink followed); returns the bytes."""
    path, root = Path(path), Path(root)
    if path.is_symlink():
        raise ValueError(f'{path} is a symlink: not deleted')
    if not Path(os.path.realpath(path)).is_relative_to(Path(os.path.realpath(root))) or \
            os.path.realpath(path) == os.path.realpath(root):
        raise ValueError(f'{path} is not inside {root}: not deleted')
    n = tree_bytes(path) if path.is_dir() else (path.stat().st_size if path.exists() else 0)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()
    return n


# --------------------------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------------------------
def save_ckpt(path: Path, heads: Heads, opt, meta: dict) -> Tuple[int, str]:
    obj = dict(format=CKPT_FORMAT, heads=heads.state(), optimizer=None if opt is None else H._to_cpu(opt.state_dict()),
               meta=_jsonable(meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(obj, part)
    with open(part, 'rb') as fh:
        os.fsync(fh.fileno())
    os.replace(part, path)
    return path.stat().st_size, H.sha256_file(path)


def load_ckpt(path: Path, heads: Heads, opt=None) -> dict:
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if obj.get('format') != CKPT_FORMAT:
        raise ValueError(f'{path}: not a headfit checkpoint')
    heads.load_state(obj['heads'])
    if opt is not None:
        if obj.get('optimizer') is None:
            raise ValueError(f'{path}: no optimiser state')
        opt.load_state_dict(obj['optimizer'])
    return obj.get('meta') or {}


# --------------------------------------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------------------------------------
class Run(P.Run):
    """p1.Run with this module's name in command.txt (as harness.Run)."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.headfit', last, count=1)
        path.write_text(head + sep + last + '\n')


def core_config(args) -> dict:
    """Every knob of a run (config.json; --resume refuses any difference outside RESUME_FREE)."""
    cfg = {k: v for k, v in vars(args).items() if k not in ('cmd',)}
    if cfg.get('mask_weight_max', MASK_WEIGHT_MAX_DEFAULT) is MASK_WEIGHT_MAX_DEFAULT:
        cfg.pop('mask_weight_max', None)    # Amendment 26 section 5: in config.json only when given (default unchanged)
    cfg['subject'] = list(args.subject or [])
    cfg.update(experiment=EXPERIMENT, version=VERSION, loss=LOSS_VERSION, weight_ratio=WEIGHT_RATIO, betas=list(BETAS),
               eps=EPS, weight_decay=WEIGHT_DECAY, schedule='cosine to 0 over --updates, no warm-up',
               frame_order='heal.TrainStream (seed, 0x5EED, epoch) permutation of the id-sorted train frames',
               precision='fp32', manifest_sha256=T.sha256_file(Path(args.manifest)),
               # review fix (track HF): the code identity is part of the configuration, so --resume under another code
               # identity is refused up front (Amendment 18 section 2) even when the caches that also carry it are gone
               code=HA.code_identity())
    return _jsonable(cfg)


def deviations_of(args) -> List[str]:
    out = []
    for k in ('updates', 'batch', 'lr', 'seed', 'tokens', 'loss_weights'):
        if getattr(args, k) != REGISTERED[k]:
            out.append(f'--{k.replace("_", "-")} {getattr(args, k)} (registered {REGISTERED[k]})')
    if _parse_reads(args.reads) != _parse_reads(REGISTERED['reads']):
        out.append(f'--reads {args.reads} (registered {REGISTERED["reads"]})')
    mwm = getattr(args, 'mask_weight_max', MASK_WEIGHT_MAX_DEFAULT)
    if mwm is not MASK_WEIGHT_MAX_DEFAULT:  # Amendment 26 section 5 (the Amendment 20 section 1 rule has no cap)
        out.append(f'--mask-weight-max {mwm!r} (registered: no cap, Amendment 20 section 1)')
    return out


class HeadFit:
    def __init__(self, args, run: Run):
        self.a, self.run = args, run
        self.out = Path(args.exp_dir)
        self.name = self.out.name
        self.device = backend.select_device(args.device)       # raises if MPS is unavailable: never a fallback
        self.dev_str = self.device.type
        self.root = (Path(args.cache_root) if args.cache_root else Path(P.SCRATCH) / 'headfit') / self.name
        self.reads_dir = self.out / 'reads'
        self.subj_dir = self.out / 'subjects'
        self.reads = _parse_reads(args.reads)
        self.config = core_config(args)
        self.config_sha = _sha_json({k: v for k, v in self.config.items() if k not in RESUME_FREE})
        self.limits = H.GuardLimits(
            abort_driver_bytes=None if args.abort_gb is None or args.abort_gb < 0 else args.abort_gb * 1e9,
            abort_before_update=args.abort_before,
            max_mem_bytes=None if args.max_mem_gb is None or args.max_mem_gb < 0 else args.max_mem_gb * 1e9,
            min_free_pct=None if args.min_free_pct < 0 else args.min_free_pct,
            max_swap_growth_mib=None if args.max_swap_growth_mib < 0 else args.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        self.result: dict = dict(experiment=EXPERIMENT, registration=REGISTRATION, version=VERSION, subjects={},
                                 deviations=deviations_of(args), cleanup=[], stops=[])
        self.n_updates_process = 0
        self.teacher = None
        self.weights: Optional[dict] = None
        self.prebuilt: Dict[str, Tuple[nn.Module, dict]] = {}

    # -- small records ---------------------------------------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.run.log(msg)

    def row_opts(self) -> dict:
        return dict(dump_root=str(Path(TE.DUMP_ROOT) / 'headfit' / self.name))

    def disk_check(self, extra: int) -> None:
        if extra <= 0:
            return
        from research_reset.vodepth import assets as A
        if Path(os.path.realpath(self.root)).is_relative_to(Path(os.path.realpath(A.SCRATCH))):
            try:
                A.footprint(A.SCRATCH, A.DISK_CAP, extra=int(extra), min_free=A.MIN_FREE)
            except A.CapExceeded as e:
                raise Stop('stopped', f'disk cap: {e}')
        p = self.root
        while not p.exists() and p != p.parent:
            p = p.parent
        if shutil.disk_usage(p).free - extra < float(self.a.min_disk_free_gb) * 1e9:
            raise Stop('stopped', f'disk: keep >= {self.a.min_disk_free_gb} GB free')

    def cache_check(self, extra: int, what: str) -> None:
        cap = float(self.a.max_cache_gb) * 1e9
        held = tree_bytes(self.root / 'targets') + tree_bytes(self.root / 'trunk')
        self.log(f'cache estimate {what}: +{extra / 1e9:.3f} GB (held {held / 1e9:.3f} GB, cap {cap / 1e9:.1f} GB)')
        if held + extra > cap:
            raise Refused(f'caches would hold {(held + extra) / 1e9:.3f} GB > --max-cache-gb {self.a.max_cache_gb}')
        self.disk_check(extra)

    def clean(self, path: Path, reason: str) -> None:
        if self.a.keep_caches or not Path(path).exists():
            return
        n = safe_remove(path, self.root)
        row = dict(time=_now(), path=str(path), bytes=n, reason=reason)
        self.run.sink('cleanup.csv', CLEAN_FIELDS).write(row)
        self.result['cleanup'].append(row)
        self.log(f'deleted {path} ({n / 1e9:.3f} GB): {reason}')

    # -- setup -----------------------------------------------------------------------------------------------------
    def setup(self) -> None:
        a = self.a
        self.frames, self.frame_info = load_train_frames(Path(a.manifest))
        if len(self.frames) != REGISTERED['n_train']:
            self.result['deviations'].append(f'{len(self.frames)} train frames (registered {REGISTERED["n_train"]})')
        self.paths = {f.id: f.path for f in self.frames}
        self.shapes, fails = {}, []
        for f in self.frames:       # RGB only (heal.load_rgb); every frame must load; images are re-read on use
            try:
                self.shapes[f.id] = tuple(int(v) for v in HA.rgb_input(f.path, TE.MAX_AREA).shape[-2:])
            except Exception as e:  # noqa: BLE001
                fails.append(f'{f.id}: {type(e).__name__}: {e}')
        if fails:
            raise RuntimeError(f'train frames failed to load (none is skipped): {fails[:5]}')
        self.grids = {f.id: ma.token_grid(int(a.tokens), *self.shapes[f.id]) for f in self.frames}
        P._write_table(self.out / 'frames.csv', [dict(id=f.id, dataset=f.dataset, group=f.group, bucket=f.bucket,
                                                      role=f.role, path=str(f.path), grid=list(self.grids[f.id]),
                                                      image_hw=list(self.shapes[f.id])) for f in self.frames])
        self.stream = H.TrainStream(self.frames, int(a.tokens), int(a.seed))
        self.log(f'train frames {len(self.frames)} {self.frame_info["by_family"]} (firewall passed: '
                 f'{self.frame_info["train_groups"]} train groups, {self.frame_info["dev_groups"]} dev_select groups)')
        self.teacher = HA.load_teacher(a.device)
        m = self.teacher.m
        self.t_heads = Heads(m, copy_modules=False)
        self.heads_info = check_heads(Heads(m), m)
        if self.t_heads.remap_output != 'exp':
            raise ValueError(f'remap_output {self.t_heads.remap_output!r}: the loss is registered for MoGe-2\'s \'exp\'')
        self.teacher_heads_sha = heads_digest(self.t_heads)
        bb = HA.teacher_backbone(self.teacher)
        self.n_taps, self.d = len(self.t_heads.tapped), int(bb.embed_dim)
        self.channels = 3 + (1 if 'mask_head' in self.t_heads.present else 0) + \
            (3 if 'normal_head' in self.t_heads.present else 0)
        self.estimate = estimate_bytes([self.grids[f.id] for f in self.frames], self.n_taps, self.d,
                                       head_grid_factor(self.t_heads), self.channels)
        rec = self.teacher.harness_record
        self.teacher_id = dict(identity=rec.get('identity'), backbone_sha256=rec.get('backbone_sha256'),
                               heads_sha256=self.teacher_heads_sha)
        self.result.update(heads=self.heads_info, train_frames=self.frame_info, teacher=self.teacher_id,
                           cache_estimate=self.estimate, terms=[k for k in LOSS_TERMS if k == 'points' or k == 'scale'
                                                                or f'{k}_head' in self.t_heads.present])
        self.log(f'teacher {rec.get("identity")}: heads {self.heads_info["params"]:,} parameters '
                 f'({self.heads_info["modules"]}); terms {self.result["terms"]}; cache estimate per subject '
                 f'{self.estimate["trunk_per_subject"] / 1e9:.3f} GB, targets {self.estimate["targets"] / 1e9:.3f} GB')
        P.atomic_json(self.out / 'setup.json', dict(heads=self.heads_info, frames=self.frame_info,
                                                    teacher=self.teacher_id, estimate=self.estimate,
                                                    config_sha256=self.config_sha))

    # -- caches ----------------------------------------------------------------------------------------------------
    def image(self, fid: str) -> torch.Tensor:
        return HA.rgb_input(self.paths[fid], TE.MAX_AREA).to(self.device)

    def ids(self) -> List[str]:
        return [f.id for f in self.frames]

    def targets_cache(self) -> FrameCache:
        ident = dict(teacher=self.teacher_id, tokens=int(self.a.tokens), frames=self.frame_info['ids_sha256'],
                     max_area=TE.MAX_AREA, code=HA.code_identity())
        return FrameCache(self.root / 'targets', 'targets', ident)

    def trunk_cache(self, tag: str, ident: dict) -> FrameCache:
        return FrameCache(self.root / 'trunk' / tag, 'trunk', dict(subject=tag, subject_sha256=_sha_json(ident),
                                                                    tokens=int(self.a.tokens),
                                                                    frames=self.frame_info['ids_sha256'],
                                                                    max_area=TE.MAX_AREA, code=HA.code_identity()))

    def ensure_targets(self, vitl: Optional[Tuple[str, dict]]) -> FrameCache:
        """The teacher's raw head outputs on every train frame (and, when vitl is a subject, its trunk cache from the
        same encode pass, so S_L's u0 loss is exactly 0)."""
        tc = self.targets_cache()
        vc = self.trunk_cache(*vitl) if vitl else None
        ids = self.ids()
        if tc.complete and (vc is None or vc.complete):
            tc.verify(ids)
            if vc is not None:
                vc.verify(ids)
            self.log(f'targets cache reused ({tc.meta["bytes"] / 1e9:.3f} GB, sha256 verified)')
            return tc
        need = [i for i in ids if not tc.has(i) or (vc is not None and not vc.has(i))]
        frac_t = sum(not tc.has(i) for i in ids) / len(ids)
        frac_v = 0.0 if vc is None else sum(not vc.has(i) for i in ids) / len(ids)
        extra = int(self.estimate['targets'] * frac_t + self.estimate['trunk_per_subject'] * frac_v)
        self.cache_check(extra, 'targets' + (' + S_L trunk' if vc is not None else ''))
        tc.verify([i for i in ids if tc.has(i)])
        if vc is not None:
            vc.verify([i for i in ids if vc.has(i)])
        m = self.teacher.m
        bb = HA.teacher_backbone(self.teacher)
        t0 = time.time()
        for k, fid in enumerate(need):
            x = self.image(fid)
            tr = trunk_outputs(m, bb, x, int(self.a.tokens))
            if tuple(tr['grid']) != tuple(self.grids[fid]):
                raise AssertionError(f'{fid}: token grid {tr["grid"]} != {self.grids[fid]}')
            with torch.no_grad():
                out = head_forward(self.t_heads, [t[None].to(self.device) for t in tr['taps']],
                                   tr['cls'][None].to(self.device), tr['image_hw'])
            f = head_grid_factor(self.t_heads)
            if tuple(out['points'].shape[-2:]) != (f * tr['grid'][0], f * tr['grid'][1]):
                raise AssertionError(f'head grid {tuple(out["points"].shape[-2:])} != {f} x {tr["grid"]}: the cache '
                                     'estimate would be wrong')
            arr = dict(points=out['points'][0].float().cpu().numpy(),
                       log_scale=out['log_scale'][0].float().cpu().numpy(), image_hw=np.array(tr['image_hw']))
            for key in ('mask', 'normal'):
                if out[key] is not None:
                    arr[key] = out[key][0].float().cpu().numpy()
            if not tc.has(fid):
                tc.write(fid, arr)
            if vc is not None and not vc.has(fid):
                vc.write(fid, dict(taps=tr['taps'].numpy(), cls=tr['cls'].numpy(), image_hw=np.array(tr['image_hw'])))
            if (k + 1) % 20 == 0:
                self.log(f'targets {k + 1}/{len(need)} ({time.time() - t0:.0f}s)')
                self.guard(0, 'targets')
        tc.finish(ids)
        if vc is not None:
            vc.finish(ids)
        self.log(f'targets cache written: {tc.meta["bytes"] / 1e9:.3f} GB ({time.time() - t0:.0f}s)')
        return tc

    def ensure_trunk(self, tag: str, ident: dict, sbb: nn.Module) -> FrameCache:
        c = self.trunk_cache(tag, ident)
        ids = self.ids()
        if c.complete:
            c.verify(ids)
            self.log(f'{tag}: trunk cache reused ({c.meta["bytes"] / 1e9:.3f} GB, sha256 verified)')
            return c
        self.cache_check(int(self.estimate['trunk_per_subject'] * sum(not c.has(i) for i in ids) / len(ids)),
                         f'{tag} trunk')
        c.verify([i for i in ids if c.has(i)])
        t0 = time.time()
        for k, fid in enumerate(ids):
            if c.has(fid):
                continue
            tr = trunk_outputs(self.teacher.m, sbb, self.image(fid), int(self.a.tokens))
            c.write(fid, dict(taps=tr['taps'].numpy(), cls=tr['cls'].numpy(), image_hw=np.array(tr['image_hw'])))
            if (k + 1) % 20 == 0:
                self.guard(0, f'{tag} trunk cache')
        c.finish(ids)
        self.log(f'{tag}: trunk cache written {c.meta["bytes"] / 1e9:.3f} GB ({time.time() - t0:.0f}s)')
        return c

    # -- subjects --------------------------------------------------------------------------------------------------
    def build(self, s: dict) -> Tuple[nn.Module, dict]:
        t0 = time.time()
        if s['kind'] == 'vitl':
            sbb, ident = build_vitl(self.teacher)
        elif s['kind'] == 'width':
            sbb, ident = build_width(self.teacher, s, int(self.a.tokens))
        elif s['kind'] == 'tied':
            sbb, ident = build_tied(self.teacher, s, int(self.a.tokens), Path(self.a.manifest), self.dev_str)
        else:
            sbb, ident = build_heal(s, self.dev_str, self.subj_dir / '_heal_build' / Path(s['exp_dir']).name)
        ident = dict(ident, spec=s['spec'])
        check_resolved(s, ident)
        self.log(f'subject {s["tag"]} built in {time.time() - t0:.0f}s')
        sbb = sbb.to(self.device).eval().requires_grad_(False)
        return sbb, ident

    def check_subject(self, tag: str, ident: dict) -> None:
        path = self.subj_dir / tag / 'subject.json'
        stable = ident
        if path.is_file():
            old = json.loads(path.read_text())
            if old.get('identity') != _jsonable(stable):
                diff = sorted(k for k in set(old.get('identity') or {}) | set(stable)
                              if (old.get('identity') or {}).get(k) != _jsonable(stable).get(k))
                raise Refused(f'subject {tag}: identity differs from the recorded one in {diff}')
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        P.atomic_json(path, dict(tag=tag, identity=stable, identity_sha256=_sha_json(stable), time=_now()))

    def compute_weights(self, specs: List[dict], targets: FrameCache) -> dict:
        path = self.out / 'weights.json'
        a = self.a
        mwm = getattr(a, 'mask_weight_max', MASK_WEIGHT_MAX_DEFAULT)      # --mask-weight-max (Amendment 26 s. 5)
        if path.is_file():
            w = json.loads(path.read_text())
            if w.get('mode') != a.loss_weights or w.get('config_sha256') != self.config_sha:
                raise Refused(f'{path}: recorded for another configuration')
            if w.get('mask_weight_max') != mwm:
                raise Refused(f'{path}: recorded with --mask-weight-max {w.get("mask_weight_max")!r}, this run has '
                              f'{mwm!r}')
            return w
        ref = None
        if a.loss_weights == 'auto':
            cands = [s for s in specs if s['kind'] != 'vitl']
            if a.weight_ref:
                cands = [s for s in specs if s['tag'] == a.weight_ref]
                if not cands:
                    raise ValueError(f'--weight-ref {a.weight_ref}: not a subject tag ({[s["tag"] for s in specs]})')
            ref = cands[0] if cands else None
        terms0 = None
        if ref is not None:
            if ref['tag'] in self.prebuilt:
                sbb, ident = self.prebuilt[ref['tag']]
            else:
                sbb, ident = self.build(ref)
                self.prebuilt[ref['tag']] = (sbb, ident)
            heads = Heads(self.teacher.m).to(self.device).eval()
            acc: Dict[str, float] = {}
            frames = [self.stream.frame_at(j).id for j in range(int(a.batch))]
            with torch.no_grad():
                for fid in frames:
                    tr = trunk_outputs(self.teacher.m, sbb, self.image(fid), int(a.tokens))
                    out = head_forward(heads, [t[None].to(self.device) for t in tr['taps']],
                                       tr['cls'][None].to(self.device), tr['image_hw'])
                    terms = frame_losses(out, self.target(targets, fid))
                    for k, v in terms.items():
                        acc[k] = acc.get(k, 0.0) + float(v) / len(frames)
            terms0 = acc
            del heads
        w = weights_rule(terms0, a.loss_weights, mask_max=mwm)
        w.update(reference=None if ref is None else ref['tag'], reference_frames=None if ref is None else [
            self.stream.frame_at(j).id for j in range(int(a.batch))], config_sha256=self.config_sha, time=_now())
        P.atomic_json(path, w)
        self.log(f'loss weights ({w["applied"]}; reference {w["reference"]}, u0 terms {terms0}, ratio {w["ratio"]}): '
                 f'{w["weights"]}')
        return w

    def target(self, cache: FrameCache, fid: str) -> dict:
        z = cache.load(fid)
        out = {k: torch.from_numpy(z[k])[None].to(self.device) for k in ('points', 'mask', 'normal') if k in z}
        out['log_scale'] = torch.from_numpy(np.asarray(z['log_scale']).reshape(1)).to(self.device)
        return out

    def trunk_in(self, cache: FrameCache, fid: str) -> Tuple[List[torch.Tensor], torch.Tensor, Tuple[int, int]]:
        z = cache.load(fid)
        taps = [torch.from_numpy(t)[None].to(self.device) for t in z['taps']]
        return taps, torch.from_numpy(z['cls'])[None].to(self.device), tuple(int(v) for v in z['image_hw'])

    # -- training --------------------------------------------------------------------------------------------------
    def guard(self, u: int, where: str) -> dict:
        rd = H.memory_reading(self.device)
        dec = H.guard_decision(rd, self.limits, max(1, int(u)))
        if dec is not None:
            raise Stop(dec[0], f'{where}: {dec[1]}')
        return rd

    def train_eval(self, heads: Heads, trunk: FrameCache, targets: FrameCache) -> dict:
        t0 = time.time()
        acc: Dict[str, float] = {}
        tot = 0.0
        ids = self.ids()
        with torch.no_grad():
            for fid in ids:
                taps, cls, hw = self.trunk_in(trunk, fid)
                terms = frame_losses(head_forward(heads, taps, cls, hw), self.target(targets, fid))
                for k, v in terms.items():
                    acc[k] = acc.get(k, 0.0) + float(v) / len(ids)
                tot += float(weighted(terms, self.weights['weights'])) / len(ids)
        return dict(n_frames=len(ids), loss=tot, terms=acc, seconds=time.time() - t0)

    def checkpoint(self, tag: str, kind: str, path: Path, heads: Heads, opt, u: int, ident_sha: str) -> dict:
        n = sum(p.numel() for p in heads.parameters())
        self.disk_check(int(n * 4 * (3 if opt is not None else 1) * 1.05))
        meta = dict(update=int(u), subject=tag, subject_sha256=ident_sha, config_sha256=self.config_sha,
                    weights_sha256=_sha_json(self.weights), code=HA.code_identity(), heads_sha256=heads_digest(heads),
                    time=_now())
        nbytes, sha = save_ckpt(path, heads, opt, meta)
        row = dict(time=_now(), subject=tag, kind=kind, update=int(u), path=str(path), bytes=nbytes, sha256=sha,
                   with_optimizer=int(opt is not None))
        self.run.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        return row

    def recorded(self, path: Path) -> Optional[dict]:
        rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'] == str(path)]
        if rows and path.is_file() and H.sha256_file(path) == rows[-1]['sha256']:
            return rows[-1]
        return None

    def read_done(self, label: str, heads_sha: str) -> bool:
        return any(r['label'] == label and r['status'] == 'complete' and r['heads_sha256'] == heads_sha
                   for r in P.read_csv(self.out / 'reads.csv'))

    def read(self, s: dict, sbb: nn.Module, ident: dict, heads: Heads, u: int, ckpt_row: Optional[dict]) -> dict:
        label = f'{self.name}-{s["tag"]}@u{u:04d}'
        hs = heads.state()
        hsha = HA.state_digest(hs)
        if self.read_done(label, hsha):
            self.log(f'read {label}: complete (skipped)')
            return {}
        identity = dict(experiment=EXPERIMENT, exp=self.name, subject=s['tag'], subject_kind=s['kind'],
                        subject_spec=s['spec'], subject_identity=ident, subject_identity_sha256=_sha_json(ident),
                        update=int(u), heads_sha256=hsha, teacher_heads_sha256=self.teacher_heads_sha,
                        heads_are_teacher=hsha == self.teacher_heads_sha,
                        ckpt=None if ckpt_row is None else ckpt_row['path'],
                        ckpt_sha256=None if ckpt_row is None else ckpt_row['sha256'],
                        loss=LOSS_VERSION, loss_weights=self.weights['weights'], loss_weights_rule=self.weights['rule'],
                        schedule=dict(updates=int(self.a.updates), lr=float(self.a.lr), batch=int(self.a.batch),
                                      seed=int(self.a.seed), betas=list(BETAS), eps=EPS, weight_decay=WEIGHT_DECAY,
                                      cosine_to_zero=True), config_sha256=self.config_sha, code=HA.code_identity(),
                        deviations=list(self.result['deviations']) + list(ident.get('deviations') or []))
        t0 = time.time()
        row = dict(time=_now(), subject=s['tag'], update=int(u), label=label, heads_sha256=hsha,
                   ckpt_sha256='' if ckpt_row is None else ckpt_row['sha256'])
        try:
            res = dict(HA.read_model(sbb, teacher=self.teacher, label=label, out_dir=self.reads_dir,
                                     manifest=str(self.a.manifest), device=self.dev_str, tokens=int(self.a.tokens),
                                     identity=identity, heads_state=hs, **self.row_opts()) or {})
        except KeyboardInterrupt as e:
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='interrupted', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise
        except P.GuardError as e:
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='stopped', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise Stop('stopped', f'read {label}: {e}') from e
        except Exception as e:  # noqa: BLE001
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='failed', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise
        row.update(row_dir=res.get('row_dir'), n_ok=res.get('n_ok'), seconds=time.time() - t0,
                   status=res.get('status'), error=res.get('error') or res.get('detail'))
        drift = None
        if res.get('status') == 'complete' and res.get('student_sha256') != ident.get('backbone_sha256'):
            # review fix (track HF): the scored trunk must be the one whose features were cached and trained on; such a
            # read is recorded failed (never counted done by --resume) and fails the run
            drift = (f'read {label}: the read backbone sha256 {str(res.get("student_sha256"))[:12]} != the subject\'s '
                     f'recorded {str(ident.get("backbone_sha256"))[:12]} (the trunk changed since its features were '
                     'cached)')
            row.update(status='failed', error=drift)
        self.run.sink('reads.csv', READ_FIELDS).write(row)
        P.atomic_json(self.subj_dir / s['tag'] / f'read_u{u:04d}.json', dict(identity=identity, result=res, row=row))
        self.log(f'read {label}: {row.get("status")} (n_ok {res.get("n_ok")}, {time.time() - t0:.0f}s)')
        if drift is not None:
            raise AssertionError(drift)
        if res.get('status') != 'complete':
            raise RuntimeError(f'read {label}: status {res.get("status")} ({row.get("error")}); --resume repeats it')
        P.free(self.device)
        return res

    def subject_done(self, tag: str) -> bool:
        p = self.subj_dir / tag / 'status.json'
        return p.is_file() and json.loads(p.read_text()).get('status') == 'complete' and \
            json.loads(p.read_text()).get('config_sha256') == self.config_sha

    def fit(self, s: dict, sbb: nn.Module, ident: dict, targets: FrameCache) -> dict:
        a = self.a
        tag = s['tag']
        ident_sha = _sha_json(ident)
        if sbb.training or any(p.requires_grad for p in sbb.parameters()):     # review fix: frozen, checked
            raise AssertionError(f'{tag}: the subject trunk is not frozen (eval mode, no parameter requiring grad)')
        trunk = self.ensure_trunk(tag, ident, sbb)
        heads = Heads(self.teacher.m).to(self.device).eval().requires_grad_(True)
        opt = torch.optim.AdamW(heads.parameters(), lr=float(a.lr), betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
        ck = self.root / 'ckpt' / tag
        latest = ck / 'latest.pt'
        u = 0
        row = self.recorded(latest)
        if row is not None:
            meta = load_ckpt(latest, heads, opt)
            for k, want in (('subject_sha256', ident_sha), ('config_sha256', self.config_sha),
                            ('weights_sha256', _sha_json(self.weights))):
                if meta.get(k) != want:
                    raise Refused(f'{latest}: {k} {str(meta.get(k))[:12]} != this run {want[:12]}')
            u = int(meta['update'])
            if heads_digest(heads) != meta.get('heads_sha256'):
                raise Refused(f'{latest}: heads digest differs from its meta')
            self.log(f'{tag}: resumed from latest.pt at update {u}')
        elif latest.exists():
            raise Refused(f'{latest} exists but is not recorded in checkpoints.csv with its sha256')
        U = int(a.updates)
        evals = self.run.sink('train_eval.csv', EVAL_FIELDS)
        logs = self.run.sink('train_log.csv', LOG_FIELDS)
        while True:
            if u in self.reads:
                ckrow = None
                if u > 0:
                    p = ck / f'u{u:04d}.pt'
                    ckrow = self.recorded(p) or self.checkpoint(tag, 'read', p, heads, None, u, ident_sha)
                    self.checkpoint(tag, 'latest@read', latest, heads, opt, u, ident_sha)
                ev = self.train_eval(heads, trunk, targets)
                evals.write(dict(time=_now(), subject=tag, update=u, n_frames=ev['n_frames'], loss=ev['loss'],
                                 seconds=ev['seconds'], **{f'loss_{k}': v for k, v in ev['terms'].items()}))
                self.log(f'{tag} u{u}: train-set loss {ev["loss"]:.6g} {ev["terms"]}')
                self.read(s, sbb, ident, heads, u, ckrow)
            if u >= U:
                break
            if a.stop_after_updates is not None and self.n_updates_process >= int(a.stop_after_updates):
                self.checkpoint(tag, 'latest@stop', latest, heads, opt, u, ident_sha)
                raise Stop('stopped', f'--stop-after-updates {a.stop_after_updates} at {tag} update {u}')
            u += 1
            rd = self.update(heads, opt, trunk, targets, u, tag, logs)    # Stop('nonfinite') before any step
            self.n_updates_process += 1
            dec = H.guard_decision(rd, self.limits, u)
            if dec is not None:         # the update is applied: latest.pt holds it, --resume continues after it
                self.checkpoint(tag, 'latest@stop', latest, heads, opt, u, ident_sha)
                raise Stop(dec[0], f'{tag} update {u}: {dec[1]}')
        P.atomic_json(self.subj_dir / tag / 'status.json', dict(status='complete', update=u, time=_now(),
                                                               config_sha256=self.config_sha,
                                                               final_heads_sha256=heads_digest(heads)))
        if latest.exists() and not self.a.keep_caches:
            self.clean(latest, f'{tag} complete (final heads in u{U:04d}.pt)')
        self.clean(self.root / 'trunk' / tag, f'{tag} complete')
        res = dict(tag=tag, identity=ident, updates=u, final_heads_sha256=heads_digest(heads))
        del heads, opt
        P.free(self.device)
        return res

    def update(self, heads: Heads, opt, trunk: FrameCache, targets: FrameCache, u: int, tag: str, logs) -> dict:
        a = self.a
        t0 = time.time()
        lr = lr_at(u, float(a.lr), int(a.updates))
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        acc: Dict[str, float] = {}
        tot = 0.0
        ids = []
        B = int(a.batch)
        for j in range(B):
            fid = self.stream.frame_at((u - 1) * B + j).id
            ids.append(fid)
            taps, cls, hw = self.trunk_in(trunk, fid)
            terms = frame_losses(head_forward(heads, taps, cls, hw, checkpoint=a.head_checkpoint == 'on'),
                                 self.target(targets, fid))
            loss = weighted(terms, self.weights['weights']) / B
            loss.backward()
            tot += float(loss.detach())
            for k, v in terms.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach()) / B
        if not math.isfinite(tot) or any(not math.isfinite(v) for v in acc.values()):
            raise Stop('nonfinite', f'{tag} update {u}: non-finite loss {tot} {acc}')
        opt.step()
        opt.zero_grad(set_to_none=True)
        rd = H.memory_reading(self.device)
        logs.write(dict(time=_now(), subject=tag, update=u, lr=lr, loss=tot, frames=ids, seconds=time.time() - t0,
                        mps_driver_bytes=rd.get('mps_driver_allocated_bytes'),
                        rss_max_bytes=rd.get('process_max_rss_bytes'),
                        phys_footprint_bytes=rd.get('phys_footprint_bytes'),
                        **{f'loss_{k}': v for k, v in acc.items()}))
        if u == 1 or u % int(a.log_every) == 0:
            self.log(f'{tag} u{u}: loss {tot:.6g} {acc} lr {lr:.3g} ({time.time() - t0:.2f}s)')
        return rd

    # -- main ------------------------------------------------------------------------------------------------------
    def execute(self) -> dict:
        a = self.a
        self.setup()
        specs = [resolve_subject(parse_subject(t), self.teacher, int(a.tokens), Path(a.manifest), self.dev_str)
                 for t in a.subject]
        tags = [s['tag'] for s in specs]
        if len(set(tags)) != len(tags):
            raise ValueError(f'subject tags collide: {tags}')
        self.result['subject_tags'] = tags
        todo = [s for s in specs if not self.subject_done(s['tag'])]
        # controls once per experiment
        if not all(((self.reads_dir / HA.ROW_DIRS[k].format(tokens=int(a.tokens))) / 'per_image.csv').is_file() and
                   any(r['label'] == f'controls:{k}' and r['status'] == 'complete'
                       for r in P.read_csv(self.out / 'reads.csv')) for k in ('vitl', 'vitb')):
            t0 = time.time()
            res = HA.controls(self.teacher, self.reads_dir, str(a.manifest), self.dev_str, tokens=int(a.tokens),
                              **self.row_opts())
            for k in sorted(res):
                r = dict(res[k] or {})
                self.run.sink('reads.csv', READ_FIELDS).write(dict(
                    time=_now(), subject='controls', update='', label=f'controls:{k}', row_dir=r.get('row_dir'),
                    n_ok=r.get('n_ok'), seconds=r.get('seconds'), status=r.get('status'), heads_sha256='',
                    ckpt_sha256='', error=r.get('error') or r.get('detail')))
                if r.get('status') != 'complete':
                    raise RuntimeError(f'control {k}: {r.get("status")}')
            self.log(f'controls vitl / vitb ({time.time() - t0:.0f}s)')
        if todo:
            vitl = next((s for s in todo if s['kind'] == 'vitl'), None)
            vitl_arg = None
            if vitl is not None:
                sbb, ident = self.build(vitl)
                self.check_subject(vitl['tag'], ident)
                self.prebuilt[vitl['tag']] = (sbb, ident)
                vitl_arg = (vitl['tag'], ident)
            targets = self.ensure_targets(vitl_arg)
            self.weights = self.compute_weights(specs, targets)
            for s in todo:
                if s['tag'] in self.prebuilt:
                    sbb, ident = self.prebuilt.pop(s['tag'])
                else:
                    sbb, ident = self.build(s)
                self.check_subject(s['tag'], ident)
                self.log(f'subject {s["tag"]}: {s["spec"]} backbone {ident["backbone_params"]:,} params, sha256 '
                         f'{ident["backbone_sha256"][:12]}' + (f'; deviations {ident["deviations"]}'
                                                               if ident.get('deviations') else ''))
                self.result['subjects'][s['tag']] = self.fit(s, sbb, ident, targets)
                del sbb
                P.free(self.device)
            self.clean(self.root / 'targets', 'every subject complete')
        else:
            self.log('every subject is complete')
        self.result['subjects_done'] = [s['tag'] for s in specs if self.subject_done(s['tag'])]
        self.result['labels'] = {s['tag']: [f'{self.name}-{s["tag"]}@u{u:04d}' for u in self.reads] for s in specs}
        return self.result


def h21_spec(exp: Path) -> str:
    """--h21 roles of an experiment's subjects: vitl -> L, the first width subject -> W, tied -> T (T2, ...), heal ->
    E1, E2 (order of --subject), further width subjects W2, ...; label bases <exp name>-<tag>."""
    cfg = json.loads((exp / 'config.json').read_text())
    sj = exp / 'subjects'
    recorded = {}
    for p in (sorted(sj.iterdir()) if sj.is_dir() else []):
        if (p / 'subject.json').is_file():
            recorded[json.loads((p / 'subject.json').read_text())['identity'].get('spec')] = p.name
    roles, n = [], {}
    for text in cfg['subject']:
        s = parse_subject(text)
        if text not in recorded:
            raise SystemExit(f'{exp}: subject {text!r} has no recorded subject.json (never built)')
        tag = recorded[text]
        base = {'vitl': 'L', 'width': 'W', 'tied': 'T', 'heal': 'E'}[s['kind']]
        n[base] = n.get(base, 0) + 1
        role = base + ('' if base in ('L', 'W', 'T') and n[base] == 1 else str(n[base]))
        if base == 'E':
            role = f'E{n[base]}'
        roles.append(f'{role}={exp.name}-{tag}')
    return ','.join(roles)


def cmd_analyze(args) -> int:
    exp = Path(args.exp_dir)
    cfg = json.loads((exp / 'config.json').read_text())
    reads = _parse_reads(cfg['reads'])
    if len(reads) < 3:
        raise SystemExit(f'--h21 needs zero, mid and final reads; the run read {reads}')
    out = Path(args.out) if args.out else exp / 'analysis'
    argv = ['analyze', '--rows', str(exp / 'reads'), '--controls', str(exp / 'reads'), '--h21',
            args.h21 or h21_spec(exp), '--h21-zero', f'u{reads[0]:04d}', '--h21-mid', f'u{reads[1]:04d}',
            '--h21-final', f'u{reads[-1]:04d}', '--out', str(out), '--draws', str(args.draws)]
    if args.allow_mixed_code:
        argv.append('--allow-mixed-code')
    if args.e003:
        argv += ['--e003', str(args.e003)]
    print('harness ' + ' '.join(argv), flush=True)
    return HA.main(len(argv) + 1, 'harness', *argv)


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.headfit', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='re-fit the heads on each subject trunk and read them (VOD-E021)')
    r.add_argument('--exp-dir', required=True, type=str)
    r.add_argument('--manifest', required=True, type=str)
    r.add_argument('--subject', action='append', required=True,
                   help='vitl | width:<plan dir>[:<plan name>] | tied:<plan dir>:<meanC|ps|psc>[:rank=<r>][:map=<file>] '
                        '| heal:<heal exp dir>[@u<update>] (repeat; processed in order)')
    r.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    r.add_argument('--tokens', type=int, default=REGISTERED['tokens'])
    r.add_argument('--updates', type=int, default=REGISTERED['updates'])
    r.add_argument('--reads', default=REGISTERED['reads'])
    r.add_argument('--batch', type=int, default=REGISTERED['batch'])
    r.add_argument('--lr', type=float, default=REGISTERED['lr'])
    r.add_argument('--seed', type=int, default=REGISTERED['seed'])
    r.add_argument('--loss-weights', default=REGISTERED['loss_weights'], choices=('auto', 'unit'))
    r.add_argument('--head-checkpoint', default='off', choices=('on', 'off'),
                   help='activation checkpointing of the neck and conv heads in training (memory only; same values)')
    r.add_argument('--weight-ref', default=None, help='subject tag of the auto weights (default first non-vitl)')
    r.add_argument('--mask-weight-max', type=float, default=MASK_WEIGHT_MAX_DEFAULT,
                   help='cap of the mask loss weight after the rule: w_mask = min(w_mask, M), M > 0 (VOD-PREREG '
                        'Amendment 26 section 5; default: no cap, the rule unchanged)')
    r.add_argument('--cache-root', default=None, help='default <p1.SCRATCH>/headfit (campaign scratch vod/headfit)')
    r.add_argument('--max-cache-gb', type=float, default=MAX_CACHE_GB)
    r.add_argument('--keep-caches', action='store_true', help='keep trunk / target caches and latest.pt')
    r.add_argument('--abort-gb', type=float, default=12.0)
    r.add_argument('--abort-before', type=int, default=10)
    r.add_argument('--max-mem-gb', type=float, default=24.0)
    r.add_argument('--min-free-pct', type=float, default=20.0)
    r.add_argument('--max-swap-growth-mib', type=float, default=768.0)
    r.add_argument('--min-disk-free-gb', type=float, default=20.0)
    r.add_argument('--log-every', type=int, default=25)
    r.add_argument('--resume', action='store_true')
    r.add_argument('--stop-after-updates', type=int, default=None, help=argparse.SUPPRESS)
    n = sub.add_parser('analyze', help='harness analyze --h21 over an experiment\'s reads')
    n.add_argument('--exp-dir', required=True)
    n.add_argument('--out', default=None, help='default <exp-dir>/analysis')
    n.add_argument('--h21', default=None, help='override the derived ROLE=<label base> list')
    n.add_argument('--draws', type=int, default=10000)
    n.add_argument('--allow-mixed-code', action='store_true')
    n.add_argument('--e003', default=None, help='VOD-E003_teacher_baselines (harness control reproduction check)')
    return ap


def check_run_args(args) -> None:
    if args.device not in ('mps', 'cpu'):
        raise ValueError('--device mps or cpu (never cuda)')
    reads = _parse_reads(args.reads)
    if int(args.updates) < 1 or reads[0] != 0 or reads[-1] != int(args.updates) or any(r < 0 for r in reads):
        raise ValueError(f'--reads {args.reads}: must start at 0 and end at --updates {args.updates}')
    if int(args.batch) < 1 or not float(args.lr) > 0:
        raise ValueError('--batch >= 1 and --lr > 0')
    if not 0 < float(args.max_cache_gb) <= MAX_CACHE_GB:
        raise ValueError(f'--max-cache-gb must be in (0, {MAX_CACHE_GB:g}]')
    if getattr(args, 'mask_weight_max', MASK_WEIGHT_MAX_DEFAULT) is not MASK_WEIGHT_MAX_DEFAULT:
        check_mask_weight_max(args.mask_weight_max)
    if not re.fullmatch(r'[A-Za-z0-9._+=-]+', Path(args.exp_dir).name):
        raise ValueError(f'--exp-dir name {Path(args.exp_dir).name!r}: the read labels allow letters, digits and ._+=-')
    specs = [parse_subject(t) for t in args.subject]
    if len({s['spec'] for s in specs}) != len(specs):
        raise ValueError('a subject is listed twice')


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def cmd_run(args, argv: Sequence[str]) -> int:
    try:
        check_run_args(args)
    except ValueError as e:
        raise SystemExit(f'headfit run refused: {e}')
    out = Path(args.exp_dir)
    if (out / 'config.json').exists() and not args.resume:
        raise SystemExit(f'{out} already holds a head-fit run; pass --resume to continue it')
    if args.resume:
        if not (out / 'config.json').exists():
            raise SystemExit(f'--resume: {out} holds no run')
        old = json.loads((out / 'config.json').read_text())
        new = core_config(args)
        diff = sorted(k for k in set(old) | set(new) if k not in RESUME_FREE and old.get(k) != new.get(k))
        if diff:
            raise SystemExit(f'--resume with a different configuration: {diff}' + (
                ' (another code identity: --resume across code identities is not used, Amendment 18 section 2; '
                'start a new --exp-dir)' if 'code' in diff else ''))
    out.mkdir(parents=True, exist_ok=True)
    env = {}
    if USE_ASSETS:
        try:
            from research_reset.vodepth import assets as A
            A.setup()
            env = A.environment()
        except Exception as e:      # noqa: BLE001
            P.scratch_env()
            env = {'assets_error': f'{type(e).__name__}: {e}'}
    config = core_config(args)
    run = Run(out, list(argv), config, args.resume)
    if args.resume:                 # P.Run wrote config.resume<t>.json; config.json stays the original
        pass
    env.update(code=HA.code_identity(), torch=torch.__version__, device=args.device, time=_now(),
               mps_available=bool(torch.backends.mps.is_available()))
    P.atomic_json(out / f'environment{"" if not args.resume else "." + str(int(time.time()))}.json', env)
    hf = None
    status, rc, err = 'failed', 1, None
    try:
        hf = HeadFit(args, run)
        res = hf.execute()
        status, rc = 'complete', 0
    except Stop as e:
        status, rc, err = 'stopped', 3, f'{e.kind}: {e}'
        res = hf.result if hf else {}
        res.setdefault('stops', []).append(dict(kind=e.kind, message=str(e), time=_now()))
    except KeyboardInterrupt as e:
        status, rc, err = 'interrupted', 130, f'KeyboardInterrupt: {e}'
        res = hf.result if hf else {}
    except SystemExit as e:
        status, rc, err = 'refused', 2, str(e)
        res = hf.result if hf else {}
        traceback.print_exc()
    except Exception as e:      # noqa: BLE001
        status, rc, err = 'failed', 1, f'{type(e).__name__}: {e}'
        res = hf.result if hf else {}
        traceback.print_exc()
    finally:
        summary = dict(status=status, exit_code=rc, error=err, time=_now(), result=_jsonable(res if hf else {}),
                       config_sha256=None if hf is None else hf.config_sha)
        P.atomic_json(out / 'summary.json', summary)
        run.write_progress(status=status)
        print(f'headfit {status} (exit {rc})' + (f': {err}' if err else ''), flush=True)
        run.close()
    return rc


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    if args.cmd == 'analyze':
        return cmd_analyze(args)
    old = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return cmd_run(args, list(argv[1:]))
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
