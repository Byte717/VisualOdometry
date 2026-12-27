"""P2a memory profiler for a random-weight, VO-Depth-shaped model.

Plan of record: reasonedIdeas/REASONED_IDEAS.md, Round 15 sections 1.1-1.3 and P2a; Round 16 R3-6 (16.R3.2, 16.R3.5);
Round 17 section 17.5 row 1. Nothing here reads a checkpoint or downloads anything. All weights are random.

What is built (full preset, d = 1024)
- Trunk: DINOv2-L-shaped (d 1024, 16 heads, MLP 4096, patch 14, 37x37 position grid, LayerScale, final norm) with
  relaxed tying. A tied pair stores its four matrices once (SharedWeights); each application owns its biases, norms,
  LayerScale and a rank-r LoRA on qkv, proj, fc1 and fc2 (alpha = r). Layouts: untied24, T22, T24, F9 (R15 1.1/1.2).
- Tap fusion (per-tap LN + 1024->256, per-pixel softmax gate 1024->4, 1x1 1024->512), focal head 2048->256->2, the
  three camera scalars, the scale module (64 queries, cross-attention, 4 blocks at 512, two heads) and its closed-form
  solve, the ray code (35 Fourier/ray channels + sigma -> 1x1 36->64) with zero-init FiLM per stage, the RGB stem
  3->32->64 plus 1x1 64->32, a ConvNeXt decoder 4@512, 2@256, 2@128, 2@64, 2@32 with pixel-shuffle x2 upsamplers
  (1x1 conv Cin->4*Cout), and the shape/mask head (3x3 32->32, 1x1 32->2). At 1200 tokens (4:3) the stages run at
  40x30, 80x60, 160x120, 320x240 and 640x480.

Strip mode (R3-6)
- The two full-resolution stages (64-ch and 32-ch) and the shape head run in horizontal strips (default 8). Halos are
  derived from the layers: every 7x7 depthwise conv needs 3 px per side per block, the head's 3x3 conv 1 px, and each
  upsampler its kernel radius at the coarse level. Strip edges that are not image borders get wrong zero padding, but
  the halo rows absorbing that error are cropped before the next level. The final resize and the scale solve run after
  stitching. Strips must match dense to <= 1e-6 x RMS in float64 (tests/test_memprofile.py).

Memory logger
- Forward pre/post hooks on every submodule take a sample: torch.mps.current_allocated_memory and
  torch.mps.driver_allocated_memory (after torch.mps.synchronize), CUDA allocated/reserved when on CUDA (guarded),
  current RSS and physical footprint (macOS task_info; Linux /proc) and ru_maxrss. Phases are the top-level children
  (level 1) and their children (level 2). Each phase records before/after values, the maximum seen while it was open
  and its call count. MPS has no peak counter, so "peak" means the maximum over the samples; the driver pool keeps
  freed blocks, so driver growth inside a phase also captures transients between samples.
- attach_logger(module) works on any nn.Module (for the teacher run); profile_forward() runs repeats and writes JSON.

CLI (run from the repository root, one configuration per fresh process)
  python -m research_reset.vodepth.memprofile profile --config T22 --decoder strips --expansion 4 --tokens 1200 \
      --out DIR
  python -m research_reset.vodepth.memprofile sweep --out DIR            # each configuration in a fresh subprocess
  python -m research_reset.vodepth.memprofile teacher --model moge2_vitl --tokens 1200 --out DIR   # local weights only
  python -m research_reset.vodepth.memprofile params --flops             # counts and FLOPs on the meta device, 0 bytes
Results are never overwritten: profile/teacher refuse a run folder that holds a profile.json, sweep refuses an --out
with a summary.json or any planned run's profile.json, params refuses an existing --out file. On MPS the tool refuses
PYTORCH_ENABLE_MPS_FALLBACK=1 (CPU-fallback tensors are invisible to the MPS counters) unless --allow-mps-fallback.

Exact-fit-heap accounting (ALG-1; algorithms synthesis 2026-12-24, memory report section 3)
- --mps-low-watermark R / --mps-high-watermark R set PYTORCH_MPS_LOW_WATERMARK_RATIO / ..._HIGH_... . The MPS
  allocator reads both once, when libtorch first creates it, so a value set from Python after `import torch` is not
  guaranteed to apply. This module records the two variables before `import torch` (START_ENV). If a requested value
  is not in that snapshot, profile/teacher re-execute themselves (os.execve, same argv) with the value in the process
  environment, so it is present before the interpreter starts; sweep passes it in each child's environment. Low <= high
  is checked as torch 2.8.0 checks it; 0 for low (disables the pressure check) needs --allow-zero-low-watermark; high
  may only be lowered (0 < high <= 1.7: 0 or a raise would loosen the allocator's memory safety limit).
- Every profile records the effective policy (env values, ratios, torch.mps.recommended_max_memory(), limits in
  bytes, how it was applied) and, per row, the predicted attention-score bytes h*N^2*itemsize (h trunk heads, N = token
  grid + CLS), the residual driver peak - allocated peak, its ratio to the prediction and the +-20% / 50% flags.
  sweep --teacher adds a teacher row under the same policy and the student/teacher ratios on allocated and driver
  memory; `table` recomputes the same columns over any existing profile.json files (E001 included).
  python -m research_reset.vodepth.memprofile table --profiles DIR [DIR ...] --out FILE.csv   # reads only
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import ctypes.util
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

# ALG-1: the MPS allocator reads these once, when libtorch first creates it. Snapshot them before `import torch` below,
# so the record shows what the allocator can have seen (apply_mps_policy() re-executes when a requested value is
# absent).
MPS_LOW_ENV, MPS_HIGH_ENV = 'PYTORCH_MPS_LOW_WATERMARK_RATIO', 'PYTORCH_MPS_HIGH_WATERMARK_RATIO'
POLICY_EXEC_ENV = 'VOD_MEMPROFILE_POLICY_EXEC'          # set to '1' in the environment of a policy re-exec
START_ENV = {k: os.environ.get(k) for k in (MPS_LOW_ENV, MPS_HIGH_ENV, POLICY_EXEC_ENV)}
TORCH_IMPORTED_BEFORE_SNAPSHOT = 'torch' in sys.modules

import torch  # noqa: E402
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
VOD_DIR = Path(__file__).resolve().parent
SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216' / 'vod'
EXPERIMENTS = ROOT / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216' / 'experiments'
SCHEMA = 'vod.memprofile.v1'
METRICS = ('alloc', 'driver', 'rss', 'footprint')

TEACHER_PARAMS = 330_901_544            # MEASURED, MoGe-2 ViT-L (R15 repository facts)
SIZE_CAP = 248_176_158                  # DERIVED, 0.75 x teacher (R15 section 0)
VITL_BLOCK = 12_598_272                 # DERIVED, 12 d^2 + 15 d at d = 1024 (R15 1.2 heading)
STRIP_KILL_BYTES = 150_000_000          # R16 16.R3.2 / R17 17.5 row 1: kill strips if the driver peak drops < 150 MB

# MPS allocator policy (LITERATURE: torch v2.8.0 aten/src/ATen/mps/MPSAllocator.h/.mm; installed torch is recorded).
MPS_HIGH_DEFAULT = 1.7                  # default_high_watermark_ratio
MPS_HIGH_UPPER = 2.0                    # default_high_watermark_upper_bound (also the low bound when high == 0)
MPS_LOW_DEFAULT_UNIFIED = 1.4           # default_low_watermark_ratio_unified
MPS_LOW_DEFAULT_DISCRETE = 1.0          # default_low_watermark_ratio_discrete
MIB = 1024 ** 2
MPS_ROUND_LARGE = 2 * MIB               # kRoundLarge: exact-fit heaps are rounded up to 2 MiB
MPS_MIN_LARGE_ALLOC = 10 * MIB          # kMinLargeAlloc: below this, 8 / 32 MiB heaps whatever the pressure
MPS_XLARGE_HEAP_UNIFIED = 1024 ** 3     # kXLargeHeapU: 10 MiB <= size < 512 MiB without pressure -> one 1 GiB heap
# ALG-1 hypothesis: peak driver - peak allocated = h*N^2*4 B +- 20 % (keep); more than 50 % away -> kill.
RESIDUAL_TOL = 0.20
RESIDUAL_KILL = 0.50
# Teacher attention geometry (vendored DINOv2 vision_transformer.py: vit_large 16 heads, vit_base 12; MoGe-2 builds
# dinov2_vitl14 / vitb14 without registers, so N = token grid + 1 CLS). cmd_teacher cross-checks the loaded model.
TEACHER_ATTENTION = {'moge2_vitl': {'heads': 16, 'prefix_tokens': 1}, 'moge2_vitb': {'heads': 12, 'prefix_tokens': 1}}

# R15 1.2 rows (DERIVED there). Keys match count_parameters() components.
R15_COMPONENTS = {
    'embed_and_final_norm': 2_010_112,
    'tap_fusion': 1_586_692,
    'decoder_upsamplers': 698_240,
    'decoder_rgb_stem': 19_392,
    'decoder_stem_proj': 2_080,
    'ray_code_and_film': 131_328,
    'focal_head': 525_058,
    'camera_scalars': 3,
    'scale_module': 14_229_508,
    'shape_head': 9_314,
}
R15_DECODER_ROW_TOTAL = 10_672_416      # R15 row 6 total (used in the 190,983,055 grand total)
R15_DECODER_CONVNEXT_STATED = 10_500_704  # R15 row 6 sub-figure, flagged in R16 16.R3.2
R16_CONVNEXT_STANDARD = 9_955_712       # R16: standard ConvNeXt blocks (8C^2 + 58C)
R16_EXPANSION1_SAVING = 12_480          # R16 R3-6(b)
R15_TOTALS = {('T22', 32): 190_983_055, ('T22', 64): 201_468_815, ('T24', 32): 204_645_263,
              ('T24', 64): 216_179_599, ('F9', 32): 227_713_935,
              ('F9', 64): 237_151_119}  # last one: R17 17.2 (F9 at r=64 before the v3/C1-lite/GPA-K adjustments)
DEFAULT_TAPS = {'untied24': (6, 12, 18, 24), 'T24': (6, 12, 18, 24), 'F9': (6, 12, 18, 24), 'T22': (6, 11, 16, 22)}
TRUNKS = ('untied24', 'T22', 'T24', 'F9')


# --------------------------------------------------------------------------------------------------------------------
# Configuration


@dataclass(frozen=True)
class ModelConfig:
    trunk: str = 'T22'
    rank: int = 32
    depth: int = 24
    dim: int = 1024
    heads: int = 16
    mlp_ratio: int = 4
    patch: int = 14
    pos_grid: int = 37
    ls_init: float = 1.0
    tap_dim: int = 256
    channels: tuple = (512, 256, 128, 64, 32)
    blocks: tuple = (4, 2, 2, 2, 2)
    expansion: int = 4          # MLP expansion of the 32-ch stage only (R3-6 b); other stages use 4
    block_gamma: bool = True    # standard ConvNeXt LayerScale gamma (8C^2 + 58C); False gives 8C^2 + 57C
    dw_kernel: int = 7
    up_kernel: int = 1          # 1 reproduces R15's 698,240 upsampler parameters
    stem_mid: int = 32
    head_hidden: int = 32
    ray_freqs: int = 8          # 3 unit-ray + 4 * 8 Fourier = 35 channels, + sigma = 36 (R15 row 7)
    ray_dim: int = 64
    focal_hidden: int = 256
    scale_dim: int = 512
    scale_queries: int = 64
    scale_heads: int = 8        # SPEC: R15 does not fix the head count
    scale_blocks: int = 4
    antialias: bool = True      # trunk-input and stem resizes (MoGe-2's encoder uses antialiased bilinear)
    drop: tuple = None          # T22 dropped blocks; None -> placeholder (depth-3, depth-2); P1b chooses the real pair
    taps: tuple = None          # 1-based application indices; None -> DEFAULT_TAPS (depth 24) or quartiles


def full_config(trunk='T22', rank=32, expansion=4, **overrides):
    return ModelConfig(trunk=trunk, rank=rank, expansion=expansion, **overrides)


def tiny_config(trunk='T22', rank=4, expansion=4, **overrides):
    """Reduced shapes for CPU tests and CLI smoke runs; same code paths as the full model."""
    base = dict(trunk=trunk, rank=rank, depth=8, dim=32, heads=4, mlp_ratio=4, patch=14, pos_grid=4, ls_init=1.0,
                tap_dim=8, channels=(16, 12, 8, 8, 4), blocks=(1, 1, 1, 2, 2), expansion=expansion, stem_mid=4,
                head_hidden=4, ray_freqs=2, ray_dim=6, focal_hidden=8, scale_dim=16, scale_queries=4, scale_heads=2,
                scale_blocks=1)
    base.update(overrides)
    return ModelConfig(**base)


def is_full_shape(cfg):
    ref = ModelConfig()
    keys = ('depth', 'dim', 'heads', 'mlp_ratio', 'patch', 'pos_grid', 'tap_dim', 'channels', 'blocks', 'dw_kernel',
            'up_kernel', 'stem_mid', 'head_hidden', 'ray_freqs', 'ray_dim', 'focal_hidden', 'scale_dim',
            'scale_queries', 'scale_blocks')
    return all(getattr(cfg, k) == getattr(ref, k) for k in keys)


def token_grid(tokens, aspect):
    """(rows, cols) of the token grid, as MoGe-2 v2.py computes it: round(sqrt(T / aspect)), round(sqrt(T * aspect))."""
    return int(round((tokens / aspect) ** 0.5)), int(round((tokens * aspect) ** 0.5))


def trunk_schedule(name, depth=24, drop=None, taps=None):
    """Per application: ('u', block) or ('t', pair, block_a, block_b). Pairs are consecutive kept tied blocks."""
    last = depth - 1
    if name == 'untied24':
        untied, dropped = set(range(depth)), set()
    elif name == 'T24':
        untied, dropped = {0, last}, set()
    elif name == 'T22':
        untied, dropped = {0, last}, set(drop if drop is not None else (last - 2, last - 1))
    elif name == 'F9':
        untied, dropped = {0} | set(range(depth - 5, depth)), set()
    else:
        raise ValueError(f'unknown trunk {name!r}; choose from {TRUNKS}')
    if dropped & untied or not dropped <= set(range(depth)):
        raise ValueError(f'invalid dropped blocks {sorted(dropped)}')
    tied = [b for b in range(depth) if b not in untied and b not in dropped]
    if len(tied) % 2:
        raise ValueError(f'{name}: odd number of tied blocks ({len(tied)})')
    schedule = []
    for b in range(depth):
        if b in dropped:
            continue
        if b in untied:
            schedule.append(('u', b))
        else:
            p = tied.index(b) // 2
            schedule.append(('t', p, tied[2 * p], tied[2 * p + 1]))
    n = len(schedule)
    if taps is None:
        taps = DEFAULT_TAPS[name] if depth == 24 else tuple(sorted({max(1, round(n * k / 4)) for k in (1, 2, 3, 4)}))
    taps = tuple(int(t) for t in taps)
    if len(taps) != 4 or len(set(taps)) != 4 or min(taps) < 1 or max(taps) > n:
        raise ValueError(f'{name}: need 4 distinct taps in 1..{n}, got {taps}')
    return tuple(schedule), taps


# --------------------------------------------------------------------------------------------------------------------
# Trunk (DINOv2-L shaped)


class LayerScale(nn.Module):
    def __init__(self, dim, init=1.0):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init)))

    def forward(self, x):
        return x * self.gamma


def _attention(qkv, heads):
    B, N, three_c = qkv.shape
    C = three_c // 3
    q, k, v = qkv.reshape(B, N, 3, heads, C // heads).permute(2, 0, 3, 1, 4).unbind(0)
    x = F.scaled_dot_product_attention(q, k, v)       # as the vendored DINOv2 attention.py
    return x.transpose(1, 2).reshape(B, N, C)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(_attention(self.qkv(x), self.heads))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class ViTBlock(nn.Module):
    """DINOv2 block layout: 12 d^2 + 15 d parameters at MLP ratio 4 (qkv bias, LayerScale)."""

    def __init__(self, dim, heads, mlp_ratio=4, ls_init=1.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim, ls_init)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * mlp_ratio)
        self.ls2 = LayerScale(dim, ls_init)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class SharedWeights(nn.Module):
    """Matrices only (R15 P2a tied.py): qkv, proj, fc1, fc2 = 12 d^2 at MLP ratio 4. Never called directly."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.qkv = nn.Parameter(torch.empty(3 * dim, dim))
        self.proj = nn.Parameter(torch.empty(dim, dim))
        self.fc1 = nn.Parameter(torch.empty(hidden, dim))
        self.fc2 = nn.Parameter(torch.empty(dim, hidden))
        for p in self.parameters():
            nn.init.normal_(p, 0.0, 0.02)


class LoRA(nn.Module):
    """Rank-r correction (alpha / r)(x A^T) B^T with alpha = r, so the scale is 1. Never called directly."""

    def __init__(self, fin, fout, rank):
        super().__init__()
        self.rank = rank
        self.A = nn.Parameter(torch.empty(rank, fin))
        self.B = nn.Parameter(torch.zeros(fout, rank))
        nn.init.normal_(self.A, 0.0, 0.02)

    def delta(self, x):
        return F.linear(F.linear(x, self.A), self.B)


class TiedApplication(nn.Module):
    """One application of a tied pair: shared matrices + own biases, norms, LayerScale (15 d) and LoRA (16 d r)."""

    def __init__(self, dim, heads, hidden, rank, ls_init=1.0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ls1 = LayerScale(dim, ls_init)
        self.ls2 = LayerScale(dim, ls_init)
        self.qkv_bias = nn.Parameter(torch.zeros(3 * dim))
        self.proj_bias = nn.Parameter(torch.zeros(dim))
        self.fc1_bias = nn.Parameter(torch.zeros(hidden))
        self.fc2_bias = nn.Parameter(torch.zeros(dim))
        self.act = nn.GELU()
        self.lora = nn.ModuleDict({'qkv': LoRA(dim, 3 * dim, rank), 'proj': LoRA(dim, dim, rank),
                                   'fc1': LoRA(dim, hidden, rank), 'fc2': LoRA(hidden, dim, rank)}) if rank else None

    def _linear(self, x, weight, bias, key):
        y = F.linear(x, weight, bias)
        return y if self.lora is None else y + self.lora[key].delta(x)

    def forward(self, x, shared):
        h = self._linear(self.norm1(x), shared.qkv, self.qkv_bias, 'qkv')
        h = self._linear(_attention(h, self.heads), shared.proj, self.proj_bias, 'proj')
        x = x + self.ls1(h)
        h = self.act(self._linear(self.norm2(x), shared.fc1, self.fc1_bias, 'fc1'))
        h = self._linear(h, shared.fc2, self.fc2_bias, 'fc2')
        return x + self.ls2(h)


class Embed(nn.Module):
    """Resize to 14 x grid, patch-embed, add the bicubic-interpolated position grid and the CLS token."""

    def __init__(self, cfg):
        super().__init__()
        self.patch, self.grid, self.antialias = cfg.patch, cfg.pos_grid, cfg.antialias
        self.proj = nn.Conv2d(3, cfg.dim, cfg.patch, cfg.patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.mask_token = nn.Parameter(torch.zeros(1, cfg.dim))      # unused at inference; counted as in DINOv2
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + cfg.pos_grid ** 2, cfg.dim))

    def forward(self, image, h, w):
        x = F.interpolate(image, (h * self.patch, w * self.patch), mode='bilinear', align_corners=False,
                          antialias=self.antialias)
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        d, g = tokens.shape[-1], self.grid
        pos = self.pos_embed[:, 1:].reshape(1, g, g, d).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(h, w), mode='bicubic', align_corners=False)
        pos = pos.permute(0, 2, 3, 1).reshape(1, h * w, d)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(tokens.shape[0], -1, -1)
        return torch.cat([cls, tokens + pos], 1)


class Trunk(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.schedule, self.taps = trunk_schedule(cfg.trunk, cfg.depth, cfg.drop, cfg.taps)
        hidden = cfg.dim * cfg.mlp_ratio
        n_pairs = 1 + max((s[1] for s in self.schedule if s[0] == 't'), default=-1)
        self.shared = nn.ModuleList([SharedWeights(cfg.dim, hidden) for _ in range(n_pairs)])
        self.apps = nn.ModuleList([ViTBlock(cfg.dim, cfg.heads, cfg.mlp_ratio, cfg.ls_init) if s[0] == 'u'
                                   else TiedApplication(cfg.dim, cfg.heads, hidden, cfg.rank, cfg.ls_init)
                                   for s in self.schedule])
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)

    def forward(self, x):
        taps = []
        for i, (app, s) in enumerate(zip(self.apps, self.schedule)):
            x = app(x) if s[0] == 'u' else app(x, self.shared[s[1]])
            if i + 1 in self.taps:
                taps.append(self.norm(x))
        return taps


# --------------------------------------------------------------------------------------------------------------------
# Heads, scale module, ray code, decoder


class TapFusion(nn.Module):
    """Per-tap LN + d->tap_dim; per-pixel softmax gate over taps; 1x1 (4 tap_dim)->C0. Uniform gate = plain concat."""

    def __init__(self, dim, tap_dim, out_dim, n_taps=4):
        super().__init__()
        self.tap_dim = tap_dim
        self.norms = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for _ in range(n_taps)])
        self.projs = nn.ModuleList([nn.Linear(dim, tap_dim) for _ in range(n_taps)])
        self.gate = nn.Conv2d(n_taps * tap_dim, n_taps, 1)
        self.fuse = nn.Conv2d(n_taps * tap_dim, out_dim, 1)

    def forward(self, taps, h, w):
        cat_tokens = torch.cat([proj(norm(t)) for t, norm, proj in zip(taps, self.norms, self.projs)], -1)
        c = cat_tokens.transpose(1, 2).reshape(cat_tokens.shape[0], -1, h, w)
        g = self.gate(c).softmax(1) * len(taps)
        td = self.tap_dim
        gated = torch.cat([c[:, i * td:(i + 1) * td] * g[:, i:i + 1] for i in range(len(taps))], 1)
        return self.fuse(gated), cat_tokens


class FocalHead(nn.Module):
    def __init__(self, din, hidden):
        super().__init__()
        self.fc1 = nn.Linear(din, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, 2)

    def forward(self, cls, tap3_mean):
        y = self.fc2(self.act(self.fc1(torch.cat([cls, tap3_mean], -1))))
        return y[:, 0], y[:, 1]                         # mu_f, log sigma_f of log f_n


class CameraFusion(nn.Module):
    """tau_K, a, b' (R15 row 9). K mode: inverse-variance fusion with the observed log f_K. log f* is detached."""

    def __init__(self):
        super().__init__()
        self.log_tau_k = nn.Parameter(torch.zeros(()))
        self.a = nn.Parameter(torch.zeros(()))
        self.b_raw = nn.Parameter(torch.full((), -4.0))

    def forward(self, mu_f, log_sigma_f, log_f_obs=None):
        var_f = torch.exp(2 * log_sigma_f)
        if log_f_obs is None:
            log_f, var = mu_f, var_f
        else:
            tau = self.log_tau_k.exp()
            precision = 1 / var_f + tau
            log_f, var = (mu_f / var_f + tau * log_f_obs) / precision, 1 / precision
        sigma = var.sqrt()
        alpha = torch.sigmoid(self.a - F.softplus(self.b_raw) * sigma)
        return log_f.detach(), sigma, alpha


class ScaleModule(nn.Module):
    """64 learned queries cross-attend to the projected taps (A_k maps), 4 blocks over [anchors + SCALE], two heads."""

    def __init__(self, din, dim, queries, heads, n_blocks):
        super().__init__()
        self.norm = nn.LayerNorm(din, eps=1e-6)
        self.proj = nn.Linear(din, dim)
        self.queries = nn.Parameter(torch.zeros(queries, dim))
        self.q_norm = nn.LayerNorm(dim, eps=1e-6)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.scale_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([ViTBlock(dim, heads, 4) for _ in range(n_blocks)])
        self.anchor_head = nn.Linear(2 * dim, 2)        # input [anchor_k, SCALE] -> (a_k, log pi_k)
        self.global_head = nn.Linear(2 * dim, 2)        # input [SCALE, mean anchor] -> (mu_s, log var_s)

    def forward(self, cat_tokens, h, w):
        B = cat_tokens.shape[0]
        kv = self.proj(self.norm(cat_tokens))
        q = self.q_norm(self.queries).unsqueeze(0).expand(B, -1, -1)
        att, maps = self.cross(q, kv, kv, need_weights=True, average_attn_weights=True)
        tokens = torch.cat([q + att, self.scale_token.expand(B, -1, -1)], 1)
        for block in self.blocks:
            tokens = block(tokens)
        anchors, scale = tokens[:, :-1], tokens[:, -1]
        ah = self.anchor_head(torch.cat([anchors, scale[:, None].expand_as(anchors)], -1))
        gh = self.global_head(torch.cat([scale, anchors.mean(1)], -1))
        return {'A': maps.reshape(B, -1, h, w), 'a': ah[..., 0], 'log_pi': ah[..., 1], 'mu_s': gh[:, 0],
                'log_var_s': gh[:, 1]}


def interp_matrix(n_in, n_out, dtype, device):
    """(n_out, n_in) weights of 1-D bilinear resizing with align_corners=False, taken from F.interpolate itself."""
    eye = torch.eye(n_in, dtype=dtype, device=device).reshape(1, n_in, n_in, 1)
    return F.interpolate(eye, (n_out, 1), mode='bilinear', align_corners=False)[0, :, :, 0].t().contiguous()


def strip_bounds(n_rows, n_strips):
    n = max(1, min(int(n_strips), n_rows))
    edges = [round(i * n_rows / n) for i in range(n + 1)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


class ScaleSolve(nn.Module):
    """s* = [pi_0 mu_s + sum_k pi_k (a_k - ellbar_k)] / (pi_0 + sum_k pi_k); A_k upsampled, masked, renormalised.

    'dense' materialises all K upsampled maps (64 x 640 x 480 x 4 B = 78.6 MB at 1200 tokens); 'chunked' applies the
    same separable bilinear weights to row strips and accumulates the two pixel sums (exact up to rounding)."""

    def __init__(self):
        super().__init__()
        self.mode, self.n_chunks = 'dense', 8

    def forward(self, sm, ell, mask_logit):
        A = sm['A']
        B, K, h, w = A.shape
        H0, W0 = ell.shape[-2:]
        m = (mask_logit > 0).to(ell.dtype)[:, 0]                 # predicted mask (sigmoid > 0.5)
        me = m * ell[:, 0]
        if self.mode == 'dense':
            up = F.interpolate(A, (H0, W0), mode='bilinear', align_corners=False).flatten(2)
            num = torch.bmm(up, me.flatten(1).unsqueeze(-1)).squeeze(-1)
            den = torch.bmm(up, m.flatten(1).unsqueeze(-1)).squeeze(-1)
        else:
            rh = interp_matrix(h, H0, A.dtype, A.device)
            rw = interp_matrix(w, W0, A.dtype, A.device)
            t = torch.matmul(A, rw.t())                           # (B, K, h, W0)
            num = den = None
            for a, b in strip_bounds(H0, self.n_chunks):
                part = torch.matmul(rh[a:b], t).flatten(2)        # (B, K, (b-a) W0)
                n_ = torch.bmm(part, me[:, a:b].reshape(B, -1, 1)).squeeze(-1)
                d_ = torch.bmm(part, m[:, a:b].reshape(B, -1, 1)).squeeze(-1)
                num, den = (n_, d_) if num is None else (num + n_, den + d_)
        ell_bar = num / den.clamp_min(1e-12)
        pi = sm['log_pi'].exp().clamp(1e-3, 1e3)
        pi0 = (-sm['log_var_s']).exp().clamp(1e-3, 1e3)
        return (pi0 * sm['mu_s'] + (pi * (sm['a'] - ell_bar)).sum(1)) / (pi0 + pi.sum(1))


class RayCode(nn.Module):
    """Per-pixel ray code at any level: unit ray (3), sin/cos of 2^k pi x and y (4 F), sigma (1) -> 1x1 -> GELU."""

    def __init__(self, freqs, dim):
        super().__init__()
        self.freqs = freqs
        self.proj = nn.Conv2d(3 + 4 * freqs + 1, dim, 1)
        self.act = nn.GELU()

    def forward(self, cam, H, W, r0, r1):
        weight = self.proj.weight
        kw = dict(dtype=weight.dtype, device=weight.device)
        f, cx, cy, sigma = (cam[k].to(**kw) for k in ('f', 'cx', 'cy', 'sigma'))
        cols = (torch.arange(W, **kw) + 0.5) * (cam['W'] / W)
        rows = (torch.arange(r0, r1, **kw) + 0.5) * (cam['H'] / H)
        X = (cols[None, None, :] - cx[:, None, None]) / f[:, None, None]
        Y = (rows[None, :, None] - cy[:, None, None]) / f[:, None, None]
        X, Y = torch.broadcast_tensors(X, Y)
        inv = torch.rsqrt(X * X + Y * Y + 1)
        feats = [X * inv, Y * inv, inv]
        for k in range(self.freqs):
            s = math.pi * 2 ** k
            feats += [torch.sin(s * X), torch.cos(s * X), torch.sin(s * Y), torch.cos(s * Y)]
        feats.append(sigma[:, None, None].expand_as(X))
        return self.act(self.proj(torch.stack(feats, 1)))


class FiLM(nn.Module):
    def __init__(self, ray_dim, channels):
        super().__init__()
        self.proj = nn.Conv2d(ray_dim, 2 * channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, code):
        g, b = self.proj(code).chunk(2, 1)
        return torch.addcmul(b, x, g).add_(x)             # x (1 + g) + b


class ConvNeXtBlock(nn.Module):
    """dw kxk -> LN -> Linear(C, eC) -> GELU -> Linear(eC, C) -> gamma -> residual. 8C^2 + 58C at e = 4."""

    def __init__(self, channels, expansion=4, kernel=7, gamma=True):
        super().__init__()
        self.radius = kernel // 2
        self.dw = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pw1 = nn.Linear(channels, expansion * channels)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(expansion * channels, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6)) if gamma else None

    def forward(self, x):
        y = self.pw2(self.act(self.pw1(self.norm(self.dw(x).permute(0, 2, 3, 1)))))
        if self.gamma is not None:
            y = y * self.gamma
        return x + y.permute(0, 3, 1, 2)


class Stage(nn.Module):
    def __init__(self, channels, n_blocks, expansion, kernel, gamma):
        super().__init__()
        self.blocks = nn.ModuleList([ConvNeXtBlock(channels, expansion, kernel, gamma) for _ in range(n_blocks)])

    @property
    def radius(self):
        return sum(b.radius for b in self.blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class Upsampler(nn.Module):
    def __init__(self, cin, cout, kernel=1):
        super().__init__()
        self.radius = kernel // 2
        self.conv = nn.Conv2d(cin, 4 * cout, kernel, padding=kernel // 2)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        return self.shuffle(self.conv(x))


class ShapeHead(nn.Module):
    def __init__(self, channels, hidden, out=2):
        super().__init__()
        self.radius = 1
        self.conv1 = nn.Conv2d(channels, hidden, 3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(hidden, out, 1)

    def forward(self, x):
        return self.conv2(self.act(self.conv1(x)))


class RGBStem(nn.Module):
    """3->32->64 at input resolution; resized to the 64-ch stage, and 1x1 64->32 resized to the 32-ch stage."""

    def __init__(self, mid, c64, c32, antialias=True):
        super().__init__()
        self.antialias = antialias
        self.conv1 = nn.Conv2d(3, mid, 3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(mid, c64, 3, padding=1)
        self.proj = nn.Conv2d(c64, c32, 1)

    def _resize(self, x, size):
        if tuple(x.shape[-2:]) == tuple(size):
            return x
        return F.interpolate(x, size, mode='bilinear', align_corners=False, antialias=self.antialias)

    def forward(self, image, half_hw, full_hw):
        s = self.conv2(self.act(self.conv1(image)))
        full = self._resize(self.proj(s), full_hw)
        return self._resize(s, half_hw), full


def strip_plan(a, b, H0, r_head, r_s4, r_up3, r_s3, r_up2):
    """Half-open row ranges, clamped to the image, that make output rows [a, b) of level 0 exact.

    Level 0 = 32-ch stage (H0 rows), level 1 = 64-ch stage (H0/2), level 2 = 128-ch stage output (H0/4).
    l0_out: rows the head needs; l0_in: rows the 32-ch stage input needs (+3 per 7x7 block); l1_out: 64-ch output
    rows the 64->32 upsampler needs (pixel shuffle halves, + its radius); l1_in, l2_out likewise one level down."""
    H1, H2 = H0 // 2, H0 // 4

    def clamp(lo, hi, n):
        return max(lo, 0), min(hi, n)

    def coarse(lo, hi, r):
        return lo // 2 - r, -((-hi) // 2) + r

    o0 = (a - r_head, b + r_head)
    i0 = (o0[0] - r_s4, o0[1] + r_s4)
    o1 = coarse(*i0, r_up3)
    i1 = (o1[0] - r_s3, o1[1] + r_s3)
    o2 = coarse(*i1, r_up2)
    return {'l0_out': clamp(*o0, H0), 'l0_in': clamp(*i0, H0), 'l1_out': clamp(*o1, H1),
            'l1_in': clamp(*i1, H1), 'l2_out': clamp(*o2, H2)}


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C = tuple(cfg.channels)
        expansions = (4, 4, 4, 4, cfg.expansion)
        self.ray = RayCode(cfg.ray_freqs, cfg.ray_dim)
        self.film = nn.ModuleList([FiLM(cfg.ray_dim, c) for c in C])
        self.stages = nn.ModuleList([Stage(c, n, e, cfg.dw_kernel, cfg.block_gamma)
                                     for c, n, e in zip(C, cfg.blocks, expansions)])
        self.ups = nn.ModuleList([Upsampler(C[i], C[i + 1], cfg.up_kernel) for i in range(4)])
        self.head = ShapeHead(C[4], cfg.head_hidden)
        self.mode, self.n_strips, self.halo_slack = 'dense', 8, 0   # halo_slack > 0 only for negative-control tests

    def halos(self):
        """Halo rows per side, at each level's own resolution (independent of strip position)."""
        r_head, r_s4, r_s3 = self.head.radius, self.stages[4].radius - self.halo_slack, self.stages[3].radius
        h0 = r_head + r_s4
        h1 = -((-h0) // 2) + self.ups[3].radius + r_s3
        h2 = -((-h1) // 2) + self.ups[2].radius
        return {'level0_32ch_px': h0, 'level1_64ch_px': h1, 'level2_128ch_rows': h2,
                'level1_in_full_res_px': 2 * h1}

    def _film(self, i, x, cam, H, W, r0, r1):
        return self.film[i](x, self.ray(cam, H, W, r0, r1))

    def forward(self, x, stem_half, stem_full, cam):
        for i in range(3):
            if i:
                x = self.ups[i - 1](x)
            H, W = x.shape[-2:]
            x = self.stages[i](self._film(i, x, cam, H, W, 0, H))
        if self.mode == 'dense':
            return self._dense_tail(x, stem_half, stem_full, cam)
        if self.mode == 'strips':
            return self._strip_tail(x, stem_half, stem_full, cam)
        raise ValueError(f'unknown decoder mode {self.mode!r}')

    def _dense_tail(self, x, stem_half, stem_full, cam):
        x = self.ups[2](x) + stem_half
        H, W = x.shape[-2:]
        x = self.stages[3](self._film(3, x, cam, H, W, 0, H))
        x = self.ups[3](x) + stem_full
        H, W = x.shape[-2:]
        x = self.stages[4](self._film(4, x, cam, H, W, 0, H))
        return self.head(x)

    def _strip_tail(self, x2, stem_half, stem_full, cam):
        B, _, H2, W2 = x2.shape
        H1, W1, H0, W0 = 2 * H2, 2 * W2, 4 * H2, 4 * W2
        out = x2.new_empty(B, self.head.conv2.out_channels, H0, W0)
        radii = (self.head.radius, self.stages[4].radius - self.halo_slack, self.ups[3].radius,
                 self.stages[3].radius, self.ups[2].radius)
        for a, b in strip_bounds(H0, self.n_strips):
            p = strip_plan(a, b, H0, *radii)
            lo2, hi2 = p['l2_out']
            lo1, hi1 = p['l1_in']
            x1 = self.ups[2](x2[:, :, lo2:hi2])[:, :, lo1 - 2 * lo2:hi1 - 2 * lo2]
            x1 = self._film(3, x1 + stem_half[:, :, lo1:hi1], cam, H1, W1, lo1, hi1)
            x1 = self.stages[3](x1)
            lo1o, hi1o = p['l1_out']
            x1 = x1[:, :, lo1o - lo1:hi1o - lo1]
            lo0, hi0 = p['l0_in']
            x0 = self.ups[3](x1)[:, :, lo0 - 2 * lo1o:hi0 - 2 * lo1o]
            del x1
            x0 = self._film(4, x0 + stem_full[:, :, lo0:hi0], cam, H0, W0, lo0, hi0)
            x0 = self.stages[4](x0)
            lo0o, hi0o = p['l0_out']
            y = self.head(x0[:, :, lo0o - lo0:hi0o - lo0])
            del x0
            out[:, :, a:b] = y[:, :, a - lo0o:b - lo0o]
            del y
        return out


class OutputHead(nn.Module):
    """Resize ell and the mask logit to the input size, then log D = ell + s* + alpha log(sg(f*) / f_c); points."""

    def __init__(self):
        super().__init__()
        self.register_buffer('log_f_c', torch.zeros(()))   # train-bucket median f_n in the real model (P0)

    def forward(self, ell, mask_logit, s_star, log_f, alpha, cam):
        size = (cam['H'], cam['W'])
        if tuple(ell.shape[-2:]) != size:
            ell = F.interpolate(ell, size, mode='bilinear', align_corners=False)
            mask_logit = F.interpolate(mask_logit, size, mode='bilinear', align_corners=False)
        B = ell.shape[0]
        log_depth = ell + (s_star + alpha * (log_f - self.log_f_c)).view(B, 1, 1, 1)
        depth = log_depth.exp()
        kw = dict(dtype=ell.dtype, device=ell.device)
        u = (torch.arange(size[1], **kw) + 0.5)[None, None, None, :]
        v = (torch.arange(size[0], **kw) + 0.5)[None, None, :, None]
        f = cam['f'].to(**kw).view(B, 1, 1, 1)
        x = depth * (u - cam['cx'].to(**kw).view(B, 1, 1, 1)) / f
        y = depth * (v - cam['cy'].to(**kw).view(B, 1, 1, 1)) / f
        return {'depth': depth, 'points': torch.cat([x, y, depth], 1), 'mask_logit': mask_logit}


class VODepth(nn.Module):
    """Random-weight VO-Depth-shaped model. Children are registered in call order; they are the logger's phases.

    The RGB stem runs after the scale module, right before the decoder (review fix): run first, its two maps
    (64-ch half-res 19.7 MB + 32-ch full-res 39.3 MB at 1200 tokens, fp32) stayed resident through the trunk and
    inflated every trunk-phase sample by ~59 MB. That biases the whole-model peak, the peak phase and the strip
    saving toward KILL. The stem needs only the image, so the late order is exact and never raises the peak."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        C = tuple(cfg.channels)
        self.embed = Embed(cfg)
        self.trunk = Trunk(cfg)
        self.tap_fusion = TapFusion(cfg.dim, cfg.tap_dim, C[0])
        self.focal_head = FocalHead(2 * cfg.dim, cfg.focal_hidden)
        self.camera_fusion = CameraFusion()
        self.scale_module = ScaleModule(4 * cfg.tap_dim, cfg.scale_dim, cfg.scale_queries, cfg.scale_heads,
                                        cfg.scale_blocks)
        self.stem = RGBStem(cfg.stem_mid, C[3], C[4], cfg.antialias)
        self.decoder = Decoder(cfg)
        self.scale_solve = ScaleSolve()
        self.output_head = OutputHead()
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def set_modes(self, decoder='dense', n_strips=8, solve='dense'):
        if decoder not in ('dense', 'strips') or solve not in ('dense', 'chunked'):
            raise ValueError('decoder must be dense|strips and solve dense|chunked')
        self.decoder.mode, self.decoder.n_strips = decoder, int(n_strips)
        self.scale_solve.mode, self.scale_solve.n_chunks = solve, int(n_strips)
        return self

    def forward(self, image, tokens=1200, log_f_obs=None):
        B, _, H, W = image.shape
        h, w = token_grid(tokens, W / H)
        x = (image - self.img_mean) / self.img_std
        taps = self.trunk(self.embed(x, h, w))
        cls = taps[-1][:, 0]
        patches = [t[:, 1:] for t in taps]
        del taps
        fused, cat_tokens = self.tap_fusion(patches, h, w)
        mu_f, log_sigma_f = self.focal_head(cls, patches[2].mean(1))
        del patches, cls
        log_f, sigma_f, alpha = self.camera_fusion(mu_f, log_sigma_f, log_f_obs)
        sm = self.scale_module(cat_tokens, h, w)
        del cat_tokens
        stem_half, stem_full = self.stem(x, (8 * h, 8 * w), (16 * h, 16 * w))     # late: see the class docstring
        del x
        kw = dict(dtype=log_f.dtype, device=log_f.device)
        cam = {'f': log_f.exp() * (0.5 * math.sqrt(H * H + W * W)), 'cx': torch.full((B,), W / 2, **kw),
               'cy': torch.full((B,), H / 2, **kw), 'sigma': sigma_f, 'H': H, 'W': W}
        shape = self.decoder(fused, stem_half, stem_full, cam)
        del fused, stem_half, stem_full
        ell = shape[:, :1] - shape[:, :1].mean((2, 3), keepdim=True)
        mask_logit = shape[:, 1:]
        s_star = self.scale_solve(sm, ell, mask_logit)
        out = self.output_head(ell, mask_logit, s_star, log_f, alpha, cam)
        out.update({'shape': shape, 'log_f': log_f, 'sigma_f': sigma_f, 's_star': s_star})
        return out


def build_model(cfg, device='cpu', dtype=torch.float32, seed=0, randomize=True, std=0.02, gamma=0.1):
    """Build directly on `device` (no CPU copy) and give every parameter random values (zero-init parts included).
    Tests use larger std/gamma so that a wrong halo is not hidden by small residual branches."""
    device = torch.device(device)
    torch.manual_seed(seed)
    with torch.device(device):
        model = VODepth(cfg)
    if randomize:
        init_random_(model, seed, std, gamma)
    if dtype != torch.float32:
        model = model.to(dtype)
    return model.eval()


@torch.no_grad()
def init_random_(model, seed=0, std=0.02, gamma=0.1):
    if any(p.is_meta for p in model.parameters()):
        return model
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        leaf = name.rsplit('.', 1)[-1]
        if leaf == 'gamma':
            p.fill_(gamma)
        elif p.ndim == 1 and leaf == 'weight' and 'norm' in name:
            p.fill_(1.0)
        else:
            p.normal_(0.0, std)
    return model


# --------------------------------------------------------------------------------------------------------------------
# Parameter accounting


def _component(name, schedule):
    if name.startswith('embed.') or name.startswith('trunk.norm.'):
        return 'embed_and_final_norm'
    if name.startswith('trunk.shared.'):
        return 'tied_shared'
    if name.startswith('trunk.apps.'):
        index = int(name.split('.')[2])
        if schedule[index][0] == 'u':
            return 'untied_blocks'
        return 'tied_lora' if '.lora.' in name else 'tied_per_app'
    if name.startswith('stem.proj.'):
        return 'decoder_stem_proj'
    for prefix, key in (('stem.', 'decoder_rgb_stem'), ('decoder.stages.', 'decoder_convnext'),
                        ('decoder.ups.', 'decoder_upsamplers'), ('decoder.ray.', 'ray_code_and_film'),
                        ('decoder.film.', 'ray_code_and_film'), ('decoder.head.', 'shape_head'),
                        ('tap_fusion.', 'tap_fusion'), ('focal_head.', 'focal_head'),
                        ('camera_fusion.', 'camera_scalars'), ('scale_module.', 'scale_module')):
        if name.startswith(prefix):
            return key
    return 'other'


def count_parameters(model):
    """Unique parameters (shared tensors counted once) by component, plus weight bytes."""
    schedule = model.trunk.schedule
    groups, total, nbytes = {}, 0, 0
    for name, p in model.named_parameters():
        key = _component(name, schedule)
        groups[key] = groups.get(key, 0) + p.numel()
        total += p.numel()
        nbytes += p.numel() * p.element_size()
    groups['decoder_row6_total'] = sum(groups.get(k, 0) for k in ('decoder_convnext', 'decoder_upsamplers',
                                                                  'decoder_rgb_stem', 'decoder_stem_proj'))
    groups['tied_total'] = sum(groups.get(k, 0) for k in ('tied_shared', 'tied_per_app', 'tied_lora'))
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {'components': groups, 'unique_params': total, 'weight_bytes': nbytes, 'buffer_bytes': buffer_bytes,
            'size_cap': SIZE_CAP, 'size_gate_pass': total <= SIZE_CAP, 'ratio_vs_teacher': total / TEACHER_PARAMS}


def expected_trunk_counts(cfg):
    """Closed-form trunk counts for this config (R15 1.2 formulas, general d): block 12d^2+15d, shared 12d^2,
    per application 15d, LoRA 16 d r (MLP ratio 4)."""
    schedule, _ = trunk_schedule(cfg.trunk, cfg.depth, cfg.drop, cfg.taps)
    d, r = cfg.dim, cfg.rank
    hd = cfg.mlp_ratio * d
    n_untied = sum(1 for s in schedule if s[0] == 'u')
    n_tied_apps = len(schedule) - n_untied
    matrices = 3 * d * d + d * d + hd * d + d * hd          # qkv, proj, fc1, fc2 (12 d^2 at ratio 4)
    own = (3 * d + d + hd + d) + 2 * (2 * d) + 2 * d        # 4 biases, 2 LayerNorms, 2 LayerScales (15 d)
    lora = r * ((d + 3 * d) + (d + d) + (d + hd) + (hd + d))  # A (r x in) + B (out x r) per matrix (16 d r)
    return {'untied_blocks': n_untied * (matrices + own), 'tied_shared': (n_tied_apps // 2) * matrices,
            'tied_per_app': n_tied_apps * own, 'tied_lora': n_tied_apps * lora,
            'n_applications': len(schedule), 'n_untied': n_untied, 'n_pairs': n_tied_apps // 2}


def r15_check(cfg, counts):
    """Built vs Round 15/16/17 figures where comparable (full shapes only). Differences are reported, not hidden."""
    comp, rows = counts['components'], []
    if not is_full_shape(cfg):
        return [{'item': 'all', 'comparable': False, 'note': 'reduced-size preset; R15 figures are for d = 1024'}]

    def row(item, built, ref, source, note=''):
        rows.append({'item': item, 'built': built, 'reference': ref, 'diff': None if ref is None else built - ref,
                     'source': source, 'note': note})

    for key, ref in R15_COMPONENTS.items():
        row(key, comp.get(key, 0), ref, 'R15 1.2')
    exp = expected_trunk_counts(cfg)
    for key in ('untied_blocks', 'tied_shared', 'tied_per_app', 'tied_lora'):
        row(key, comp.get(key, 0), exp[key], 'R15 1.2 formulas (DERIVED here)')
    conv = comp.get('decoder_convnext', 0)
    standard = R16_CONVNEXT_STANDARD - (R16_EXPANSION1_SAVING if cfg.expansion == 1 else 0)
    note = 'standard ConvNeXt (8C^2+58C)' if cfg.block_gamma else 'blocks without gamma (8C^2+57C)'
    row('decoder_convnext_vs_R16_standard', conv, standard, 'R16 16.R3.2', note)
    row('decoder_convnext_vs_R15_stated', conv, R15_DECODER_CONVNEXT_STATED, 'R15 1.2 row 6',
        'R15 sub-figure is not reproducible: with the R15 upsampler/stem/proj figures it would make row 6 '
        '11,220,416, not the 10,672,416 R15 itself uses')
    row('decoder_row6_total', comp.get('decoder_row6_total', 0), R15_DECODER_ROW_TOTAL, 'R15 1.2 row 6',
        'R15 row total implies blocks of 8C^2+57C (no per-block gamma): sum of block widths = 3,008')
    ref_total = R15_TOTALS.get((cfg.trunk, cfg.rank))
    if ref_total is None:
        row('total', counts['unique_params'], None, '-', 'no R15 total for this trunk/rank (untied24 = G-L control)')
    else:
        explained = (3_008 if cfg.block_gamma else 0) - (R16_EXPANSION1_SAVING if cfg.expansion == 1 else 0)
        row('total', counts['unique_params'], ref_total, 'R15 1.2 / R17 17.2',
            f'explained diff {explained:+,} (ConvNeXt gamma +3,008; expansion 1 -12,480); '
            f'unexplained {counts["unique_params"] - ref_total - explained:+,}')
        rows[-1]['explained_diff'] = explained
        rows[-1]['unexplained_diff'] = counts['unique_params'] - ref_total - explained
    return rows


# --------------------------------------------------------------------------------------------------------------------
# Memory sampling and the per-module logger


class _TaskVMInfo(ctypes.Structure):       # <mach/task_info.h> task_vm_info, fields up to phys_footprint (rev 1)
    _pack_ = 4
    _fields_ = ([('virtual_size', ctypes.c_uint64), ('region_count', ctypes.c_int32), ('page_size', ctypes.c_int32),
                 ('resident_size', ctypes.c_uint64), ('resident_size_peak', ctypes.c_uint64)]
                + [(f'_r{i}', ctypes.c_uint64) for i in range(14)] + [('phys_footprint', ctypes.c_uint64)])


_MACH = {}


def _mach_vm():
    if 'fn' not in _MACH:
        try:
            libc = ctypes.CDLL(ctypes.util.find_library('c'))
            _MACH['task'] = ctypes.c_uint.in_dll(libc, 'mach_task_self_')
            _MACH['fn'] = libc.task_info
        except (OSError, ValueError, AttributeError):
            _MACH['fn'] = None
    if _MACH['fn'] is None:
        return None
    info, count = _TaskVMInfo(), ctypes.c_uint(ctypes.sizeof(_TaskVMInfo) // 4)
    if _MACH['fn'](_MACH['task'], 22, ctypes.byref(info), ctypes.byref(count)) != 0:   # TASK_VM_INFO = 22
        return None
    return info


def process_memory():
    """Bytes: current resident set, physical footprint (macOS; includes unified GPU memory), lifetime max RSS."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {'rss': None, 'footprint': None, 'rss_max': int(max_rss if sys.platform == 'darwin' else max_rss * 1024)}
    if sys.platform == 'darwin':
        info = _mach_vm()
        if info is not None:
            out['rss'], out['footprint'] = int(info.resident_size), int(info.phys_footprint)
    elif sys.platform.startswith('linux'):
        try:
            with open('/proc/self/statm') as fh:
                out['rss'] = int(fh.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        except OSError:
            pass
    return out


def device_memory(device):
    if device.type == 'mps':
        return {'alloc': int(torch.mps.current_allocated_memory()), 'driver': int(torch.mps.driver_allocated_memory())}
    if device.type == 'cuda':
        return {'alloc': int(torch.cuda.memory_allocated(device)), 'driver': int(torch.cuda.memory_reserved(device)),
                'cuda_peak': int(torch.cuda.max_memory_allocated(device))}
    return {'alloc': None, 'driver': None}


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def empty_cache(device):
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


def sample_memory(device, sync=True):
    if sync:
        synchronize(device)
    s = {'t': time.perf_counter()}
    s.update(device_memory(device))
    s.update(process_memory())
    return s


def _module_device(module):
    for t in itertools.chain(module.parameters(), module.buffers()):
        return t.device
    return torch.device('cpu')


def _phase_modules(root, depth):
    """(qualified name, module, level) for levels 1..depth. ModuleList/ModuleDict containers are never called, so
    their children take the container's level."""
    out = []

    def walk(module, prefix, level):
        for name, child in module.named_children():
            q = f'{prefix}.{name}' if prefix else name
            if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
                walk_container(child, q, level)
            else:
                out.append((q, child, level))
                if level < depth:
                    walk(child, q, level + 1)

    def walk_container(container, prefix, level):
        for name, child in container.named_children():
            q = f'{prefix}.{name}'
            if isinstance(child, (nn.ModuleList, nn.ModuleDict)):
                walk_container(child, q, level)
            else:
                out.append((q, child, level))
                if level < depth:
                    walk(child, q, level + 1)

    walk(root, '', 1)
    return out


class _Record:
    __slots__ = ('name', 'level', 'call', 'before', 'after', 'max', 'n', 'error', 'key', 'resid')

    def __init__(self, name, level, call, before, key):
        self.name, self.level, self.call, self.before, self.after, self.error, self.key = (
            name, level, call, before, None, None, key)
        self.max = {k: before.get(k) for k in METRICS}
        self.resid = _resid(before)          # ALG-1: max of (driver - alloc) over the same samples as self.max
        self.n = 1

    def update(self, s):
        self.n += 1
        for k in METRICS:
            v = s.get(k)
            if v is not None and (self.max[k] is None or v > self.max[k]):
                self.max[k] = v
        r = _resid(s)
        if r is not None and (self.resid is None or r > self.resid):
            self.resid = r

    def as_dict(self):
        return {'name': self.name, 'level': self.level, 'call': self.call, 'n_samples': self.n,
                'seconds': None if self.after is None else self.after['t'] - self.before['t'],
                'before': _mem(self.before), 'after': _mem(self.after), 'max': dict(self.max), 'error': self.error,
                'driver_minus_alloc_max': self.resid}


def _mem(s):
    return None if s is None else {k: s.get(k) for k in METRICS}


def _resid(s):
    """driver - alloc in one sample (bytes held by the device pool but not by live torch tensors), or None (CPU)."""
    a, d = s.get('alloc'), s.get('driver')
    return None if a is None or d is None else d - a


class MemoryLogger:
    """Forward pre/post hooks that sample device and process memory at every module boundary.

    Phases are the modules returned by _phase_modules(root, depth) (level 1 = top-level children). Every sample
    updates the running maximum of all open phases and of the global maximum. Use region() for code that is not a
    module call (the whole forward, input creation, ...). Call remove() to detach all hooks."""

    def __init__(self, root, device=None, depth=1, sample_all=True, sync=True, samples_path=None):
        self.device = torch.device(device) if device is not None else _module_device(root)
        self.sync, self.depth = sync, depth
        # Exclusive create, before any hook exists (review fix): the old append mode silently mixed the samples of two
        # processes that reused a run folder, and a failed open after registration left hooks on the model.
        self._fh = open(samples_path, 'x', buffering=1) if samples_path else None
        self.records, self.stack, self.calls = [], [], {}
        self.n_samples, self.t0 = 0, time.perf_counter()
        self.global_max = {k: None for k in METRICS}
        self.global_at = {k: None for k in METRICS}
        self.phases = {}
        for name, module, level in _phase_modules(root, depth):
            self.phases.setdefault(id(module), (name, level))
        modules, seen = [], set()
        for m in root.modules():
            if m is root or id(m) in seen or isinstance(m, (nn.ModuleList, nn.ModuleDict)):
                continue
            seen.add(id(m))
            if sample_all or id(m) in self.phases:
                modules.append(m)
        self.handles = []
        for m in modules:
            self.handles.append(m.register_forward_pre_hook(self._pre))
            self.handles.append(m.register_forward_hook(self._post))

    # hooks ------------------------------------------------------------------------------------------------------
    def _pre(self, module, args):
        info = self.phases.get(id(module))
        s = self.sample(('pre', info[0]) if info else None)
        if info:
            self._open(info[0], info[1], s, id(module))

    def _post(self, module, args, output):
        info = self.phases.get(id(module))
        s = self.sample(('post', info[0]) if info else None)
        if info:
            self._close(id(module), s)

    # records ----------------------------------------------------------------------------------------------------
    def _open(self, name, level, s, key):
        call = self.calls.get(name, 0)
        self.calls[name] = call + 1
        rec = _Record(name, level, call, s, key)
        self.stack.append(rec)
        return rec

    def _close(self, key, s, error=None):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i].key == key:
                rec = self.stack.pop(i)
                rec.after, rec.error = s, error
                rec.update(s)
                self.records.append(rec)
                return rec
        return None

    def sample(self, where=None):
        s = sample_memory(self.device, self.sync)
        self.n_samples += 1
        for rec in self.stack:
            rec.update(s)
        phase = next((r.name for r in self.stack if r.level == 1), None)
        for k in METRICS:
            v = s.get(k)
            if v is not None and (self.global_max[k] is None or v > self.global_max[k]):
                self.global_max[k], self.global_at[k] = v, phase
        if self._fh is not None:
            line = {'i': self.n_samples, 't': round(s['t'] - self.t0, 6),
                    'where': None if where is None else f'{where[0]}:{where[1]}',
                    'phase': [r.name for r in self.stack]}
            line.update({k: s.get(k) for k in METRICS})
            self._fh.write(json.dumps(line) + '\n')
        return s

    @contextlib.contextmanager
    def region(self, name, level=0):
        key = ('region', name, len(self.records))
        self._open(name, level, self.sample(('enter', name)), key)
        error = None
        try:
            yield self
        except BaseException as exc:          # record, then re-raise
            error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            self._close(key, self.sample(('exit', name)), error)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    # summaries --------------------------------------------------------------------------------------------------
    def summary(self):
        groups = {}
        for rec in sorted(self.records, key=lambda r: r.before['t']):
            groups.setdefault(rec.name, []).append(rec)
        phases = []
        for name, recs in groups.items():
            first, last = recs[0], recs[-1]
            row = {'name': name, 'level': first.level, 'n_calls': len(recs),
                   'seconds': sum((r.after['t'] - r.before['t']) for r in recs if r.after is not None),
                   'errors': [r.error for r in recs if r.error]}
            for k in METRICS:
                b, a = first.before.get(k), (last.after or {}).get(k)
                maxima = [r.max[k] for r in recs if r.max[k] is not None]
                excursions = [r.max[k] - r.before[k] for r in recs
                              if r.max[k] is not None and r.before.get(k) is not None]
                growth = [r.after[k] - r.before[k] for r in recs
                          if r.after is not None and r.after.get(k) is not None and r.before.get(k) is not None]
                row[f'{k}_before'] = b
                row[f'{k}_after'] = a
                row[f'{k}_delta'] = None if a is None or b is None else a - b
                row[f'{k}_max_in'] = max(maxima) if maxima else None
                row[f'{k}_excursion'] = max(excursions) if excursions else None
                row[f'{k}_growth_sum'] = sum(growth) if growth else None
            resid = [r.resid for r in recs if r.resid is not None]
            row['driver_minus_alloc_max_in'] = max(resid) if resid else None     # ALG-1; not a per_phase.csv column
            phases.append(row)
        return {'device': str(self.device), 'sync': self.sync, 'depth': self.depth, 'n_samples': self.n_samples,
                'phases': phases, 'peak': self.peak(phases), 'global_max': dict(self.global_max),
                'global_max_phase': dict(self.global_at)}

    @staticmethod
    def peak(phases, level=1):
        """Per metric: the phase holding the highest in-phase maximum (`<k>_phase`, first on ties) and the phase with
        the largest growth (`<k>_growth_phase`). `alloc` (live tensors) rises and falls, so its peak phase is the
        in-phase maximum. driver, rss and footprint behave like pools that rarely shrink inside a forward, so the
        phase that set them is the one that grew them most. Primary: alloc if available (MPS/CUDA), else footprint
        growth, else rss growth (CPU)."""
        out = {}
        rows = [p for p in phases if p['level'] == level]
        for k in METRICS:
            best = None
            for p in rows:
                v = p[f'{k}_max_in']
                if v is not None and (best is None or v > best[1]):
                    best = (p['name'], v)
            out[f'{k}_phase'], out[f'{k}_value'] = (best if best else (None, None))
            grow = None
            for p in rows:
                v = p[f'{k}_growth_sum']
                if v is not None and (grow is None or v > grow[1]):
                    grow = (p['name'], v)
            out[f'{k}_growth_phase'], out[f'{k}_growth_value'] = (grow if grow else (None, None))
        if out['alloc_phase'] is not None:
            out['primary_metric'], out['peak_phase'] = 'alloc', out['alloc_phase']
        elif out['footprint_growth_phase'] is not None:
            out['primary_metric'], out['peak_phase'] = 'footprint_growth', out['footprint_growth_phase']
        else:
            out['primary_metric'], out['peak_phase'] = 'rss_growth', out['rss_growth_phase']
        return out


def attach_logger(module, device=None, depth=1, sample_all=True, sync=True, samples_path=None):
    """Attach the per-module memory logger to any nn.Module (e.g. the frozen teacher). Remember logger.remove()."""
    return MemoryLogger(module, device, depth, sample_all, sync, samples_path)


def describe_outputs(out):
    if isinstance(out, torch.Tensor):
        out = {'output': out}
    if not isinstance(out, dict):
        return {'type': type(out).__name__}
    desc = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            finite = None if v.is_meta else bool(torch.isfinite(v).all().item())
            desc[k] = {'shape': list(v.shape), 'dtype': str(v.dtype), 'finite': finite}
    return desc


def profile_forward(model, fn, device=None, repeats=2, depth=2, sync=True, sample_all=True, out_dir=None,
                    on_run=None):
    """Run fn() `repeats` times under inference mode with a fresh logger each time. Run 0 is cold (as left by the
    caller); later runs follow gc + empty_cache. Returns one summary per run; on_run(runs) is called after each."""
    device = torch.device(device) if device is not None else _module_device(model)
    runs = []
    for r in range(repeats):
        if r:
            gc.collect()
            empty_cache(device)
        path = None if out_dir is None else Path(out_dir) / f'samples_run{r}.jsonl'
        logger = MemoryLogger(model, device, depth, sample_all, sync, path)
        try:
            with torch.inference_mode(), logger.region('forward'):
                out = fn()
            synchronize(device)
            outputs = describe_outputs(out)
            del out
            released = logger.sample(('after', 'release'))
        except Exception:
            # open_phases: the phases whose post-hook never ran, i.e. where the failure happened (an unsupported MPS
            # op, an out-of-memory). Their records never reach summary(), so they are listed here (review fix).
            runs.append(dict(logger.summary(), index=r, empty_cache_before=bool(r), error=traceback.format_exc(),
                             open_phases=[rec.name for rec in logger.stack]))
            if on_run:
                on_run(runs)                 # partial record first, then the failure propagates
            raise
        finally:
            logger.remove()
        summary = logger.summary()
        forward = next(p for p in summary['phases'] if p['name'] == 'forward')
        runs.append(dict(summary, index=r, empty_cache_before=bool(r), outputs=outputs, error=None,
                         forward=forward, after_release=_mem(released)))
        if on_run:
            on_run(runs)
    return runs


def count_flops(fn, model=None):
    """FLOPs of fn(). torch's ModuleTracker registers grad hooks on inputs that require grad, which fails under
    inference mode when a module receives a Parameter directly, so the model's requires_grad flags are switched off
    for the count and restored afterwards."""
    from torch.utils.flop_counter import FlopCounterMode
    flags = [(p, p.requires_grad) for p in model.parameters()] if model is not None else []
    try:
        for p, _ in flags:
            p.requires_grad_(False)
        with torch.inference_mode(), FlopCounterMode(display=False) as counter:
            fn()
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
    per = {}
    for name, ops in counter.get_flop_counts().items():
        per[name] = int(sum(ops.values()))
    return {'total_flops': int(counter.get_total_flops()), 'gflops': counter.get_total_flops() / 1e9,
            'per_module_gflops': {k: v / 1e9 for k, v in per.items() if k.count('.') <= 1},
            'note': 'torch.utils.flop_counter.FlopCounterMode (2 x MAC for matmul/conv/attention; elementwise ops '
                    'not counted)'}


# --------------------------------------------------------------------------------------------------------------------
# Records: environment, atomic writes


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def vodepth_digest():
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(VOD_DIR.glob('*.py'))}
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return files, combined


def environment_record(device=None):
    if str(ROOT) not in sys.path:                 # depthModelMax importable however the process was started
        sys.path.insert(0, str(ROOT))
    try:
        from depthModelMax.v5.config import code_identity
        identity = code_identity()
    except Exception as exc:                      # recorded, never fatal
        identity = f'unavailable: {type(exc).__name__}: {exc}'
    files, combined = vodepth_digest()
    env = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
           'machine': platform.machine(), 'torch': torch.__version__,
           'mps_available': torch.backends.mps.is_available(), 'mps_built': torch.backends.mps.is_built(),
           'cuda_available': torch.cuda.is_available(), 'torch_threads': torch.get_num_threads(),
           'ram_bytes': os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'),
           'env': {k: os.environ.get(k) for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'PYTORCH_ENABLE_MPS_FALLBACK',
                                                   'PYTORCH_MPS_HIGH_WATERMARK_RATIO',
                                                   'PYTORCH_MPS_LOW_WATERMARK_RATIO', 'OMP_NUM_THREADS')},
           'mps_fallback_enabled': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1',
           'code_identity_v5': identity, 'git_head': _git('rev-parse', 'HEAD'),
           'git_status_vodepth': _git('status', '--porcelain', '--', 'research_reset/vodepth'),
           'vodepth_sha256': files, 'vodepth_digest': combined}
    if device is not None and torch.device(device).type == 'mps':
        env['mps_recommended_max_memory'] = int(torch.mps.recommended_max_memory())
    return env


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as fh:
        json.dump(value, fh, indent=1, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_phase_csv(path, runs):
    cols = ['run', 'name', 'level', 'n_calls', 'seconds'] + [f'{k}_{f}' for k in METRICS for f in
                                                              ('before', 'after', 'delta', 'max_in', 'excursion',
                                                               'growth_sum')]
    tmp = Path(path).with_suffix('.csv.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for run in runs:
            for p in run.get('phases', []):
                w.writerow(dict(p, run=run['index']))
    os.replace(tmp, path)


def set_scratch_env(scratch):
    """HF_HOME, TORCH_HOME and TMPDIR inside the campaign scratch root (nothing here downloads; this is a guard)."""
    scratch = Path(scratch)
    paths = {'HF_HOME': scratch / 'cache' / 'hf', 'TORCH_HOME': scratch / 'cache' / 'torch',
             'TMPDIR': scratch / 'cache' / 'tmp'}
    # Same rule as assets.setup(): never create anything through a symlinked scratch path (it could point outside).
    for p in (scratch.parent, scratch, scratch / 'cache', *paths.values()):
        if p.is_symlink():
            raise RuntimeError(f'{p} is a symlink; refusing to use it as scratch')
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    import tempfile
    tempfile.tempdir = None
    return {k: str(v) for k, v in paths.items()}


# --------------------------------------------------------------------------------------------------------------------
# ALG-1: MPS allocator policy and exact-fit-heap memory accounting
#
# Allocator facts used (LITERATURE: torch v2.8.0 MPSAllocator.h/.mm; the constants, defaults and createHeapBlock rule
# below were re-read in the installed torch 2.8.0 header include/ATen/mps/MPSAllocator.h; the .mm is not shipped):
# - limits are ratios of recommendedMaxWorkingSetSize (= torch.mps.recommended_max_memory()), truncated to bytes;
# - has_memory_pressure = (pool is not SMALL) and getLowWatermarkValue() <= 0; the header describes the value as "how
#   far (in Megabytes) the current total allocations are from the low watermark limit", zero once it is reached, and
#   says a low ratio of 0 "disables adaptive commit and garbage collection". So pressure holds once the total is within
#   1 MiB of low_limit, and from the very first allocation when low_limit < 1 MiB;
# - a new heap for an allocation of 10 MiB <= size < 512 MiB is 1 GiB without pressure; with pressure (or >= 512 MiB)
#   it is the size rounded up to 2 MiB ("exact fit"). 1-10 MiB -> 32 MiB heaps, <= 1 MiB -> 8 MiB heaps, always.


def _parse_ratio(value):
    """float of an allocator env string; None when unset, unparsable or not finite (torch's strtod reads junk as 0)."""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ratio_str(v):
    return repr(float(v))


def unified_memory_assumed():
    """Apple silicon (darwin arm64) has unified memory; it selects torch's default low ratio (1.4, else 1.0)."""
    return sys.platform == 'darwin' and platform.machine() == 'arm64'


def effective_ratios(environ, unified=None):
    """(low, high, low_source, high_source) as the allocator sets them from `environ` (None = unparsable)."""
    unified = unified_memory_assumed() if unified is None else unified
    lv, hv = environ.get(MPS_LOW_ENV), environ.get(MPS_HIGH_ENV)
    low = (MPS_LOW_DEFAULT_UNIFIED if unified else MPS_LOW_DEFAULT_DISCRETE) if lv is None else _parse_ratio(lv)
    high = MPS_HIGH_DEFAULT if hv is None else _parse_ratio(hv)
    return low, high, ('default' if lv is None else 'env'), ('default' if hv is None else 'env')


def policy_key(env):
    """'low=<ratio>,high=<ratio>' from the two env values ('default' when unset; canonical float form)."""
    def norm(v):
        if v is None:
            return 'default'
        p = _parse_ratio(v)
        return repr(p) if p is not None else f'unparsable:{v}'
    return f'low={norm(env.get(MPS_LOW_ENV))},high={norm(env.get(MPS_HIGH_ENV))}'


def mps_policy_request(args, environ=None, unified=None):
    """{env var: value} requested by --mps-low-watermark / --mps-high-watermark; {} when neither is given (then
    nothing is changed and the inherited policy is only recorded). Validated before anything runs:
    - high: 0 < high <= 1.7 (torch's default). 0 removes the allocator's upper limit and a value above 1.7 raises it;
      both loosen a memory safety limit (AGENTS.md section 3), so only a stricter high watermark is accepted.
    - low: >= 0; 0 disables the low-watermark (memory-pressure) check, so 1 GiB heaps are never replaced by exact-fit
      heaps, the opposite of ALG-1: it needs --allow-zero-low-watermark.
    - the effective pair (requested, else inherited env, else torch's defaults) must pass torch's own check
      0 <= low <= (high, or 2.0 when high is 0) and high <= 2.0, so the allocator cannot fail at its first
      allocation."""
    environ = os.environ if environ is None else environ
    low, high = getattr(args, 'mps_low_watermark', None), getattr(args, 'mps_high_watermark', None)
    if low is None and high is None:
        return {}
    for flag, v in (('--mps-low-watermark', low), ('--mps-high-watermark', high)):
        if v is not None and not (math.isfinite(v) and v >= 0):
            raise SystemExit(f'{flag} must be a finite ratio >= 0 (got {v})')
    if high is not None and not 0 < high <= MPS_HIGH_DEFAULT:
        raise SystemExit(f'--mps-high-watermark {high}: only 0 < high <= {MPS_HIGH_DEFAULT} (torch default) is '
                         'accepted; '
                         '0 disables and a larger value raises the allocator memory limit (AGENTS.md section 3)')
    if low == 0 and not getattr(args, 'allow_zero_low_watermark', False):
        raise SystemExit('--mps-low-watermark 0 disables the memory-pressure check (1 GiB heaps stay, no exact fit); '
                         'pass --allow-zero-low-watermark to request that explicitly')
    want = {}
    if low is not None:
        want[MPS_LOW_ENV] = _ratio_str(low)
    if high is not None:
        want[MPS_HIGH_ENV] = _ratio_str(high)
    merged = dict(environ)
    merged.update(want)
    eff_low, eff_high, _, _ = effective_ratios(merged, unified)
    if eff_low is None or eff_high is None:
        raise SystemExit(f'the inherited {MPS_LOW_ENV}={environ.get(MPS_LOW_ENV)!r} / {MPS_HIGH_ENV}='
                         f'{environ.get(MPS_HIGH_ENV)!r} is not a number; set both ratios explicitly')
    bound = MPS_HIGH_UPPER if eff_high == 0 else eff_high
    if not 0 <= eff_high <= MPS_HIGH_UPPER or not 0 <= eff_low <= bound:
        raise SystemExit(f'allocator policy low={eff_low} high={eff_high} fails torch\'s check 0 <= low <= high '
                         f'(<= {MPS_HIGH_UPPER} when high is 0); the low watermark must not exceed the high watermark')
    return want


def apply_mps_policy(args, execve=None, environ=None, start_env=None):
    """Make the requested allocator policy reach the MPS allocator. Returns how it was applied, or re-executes.

    The allocator reads both variables once, when libtorch creates it, which can be any time after `import torch`;
    setting os.environ from Python afterwards is therefore not guaranteed to apply. The guarantee used here is the
    process environment at interpreter start: START_ENV is read before this module imports torch. If a requested
    value is not in START_ENV (or no longer in os.environ), this process re-executes itself with os.execve (same
    interpreter, `-m research_reset.vodepth.memprofile` and the same argv, this tree first on PYTHONPATH, marker
    VOD_MEMPROFILE_POLICY_EXEC=1) before anything is written or allocated; the new process finds the value in its
    START_ENV and continues. A re-executed process that still lacks the value stops instead of looping.

    Review fix: START_ENV is the interpreter-start environment only when torch was not imported before the snapshot
    (TORCH_IMPORTED_BEFORE_SNAPSHOT is False, as in every `python -m` run). An in-process main() after `import torch`
    (the allocator may already exist with another policy) is not trusted: it re-executes like a missing value.
    An explicit start_env (tests, callers holding their own snapshot) keeps the original contract."""
    environ = os.environ if environ is None else environ
    trusted = start_env is not None or not TORCH_IMPORTED_BEFORE_SNAPSHOT
    start_env = START_ENV if start_env is None else start_env
    want = mps_policy_request(args, environ)
    if not want:
        return 'not requested'
    if trusted and all(start_env.get(k) == v and environ.get(k) == v for k, v in want.items()):
        return 'exec' if start_env.get(POLICY_EXEC_ENV) == '1' else 'environment at interpreter start'
    if start_env.get(POLICY_EXEC_ENV) == '1':
        raise SystemExit(f'requested allocator environment {want} is missing after the re-exec (start environment '
                         f'{start_env}, torch imported before the snapshot: {not trusted}); refusing to measure '
                         'under an unknown allocator policy')
    env = dict(environ)
    env.update(want)
    env[POLICY_EXEC_ENV] = '1'
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + ([environ['PYTHONPATH']] if environ.get('PYTHONPATH') else []))
    argv = [sys.executable, '-m', 'research_reset.vodepth.memprofile', *args.argv]
    print(f'[memprofile] re-exec so that the MPS allocator reads {want} when it is created', flush=True)
    sys.stderr.flush()
    (execve or os.execve)(sys.executable, argv, env)
    raise SystemExit('execve returned')                       # reachable only with a test double


def allocator_policy(device, recommended_max=None, applied_via='not requested', environ=None, start_env=None,
                     unified=None, torch_version=None):
    """The MPS allocator policy of this process, recorded beside every memory number (ALG-1). recommended_max is
    torch.mps.recommended_max_memory() (environment_record reads it on MPS; None elsewhere). Limits are torch's:
    int(ratio x recommended_max), None when the ratio is 0 (check disabled) or the device is not MPS."""
    environ = os.environ if environ is None else environ
    start_env = START_ENV if start_env is None else start_env
    unified = unified_memory_assumed() if unified is None else unified
    env = {k: environ.get(k) for k in (MPS_LOW_ENV, MPS_HIGH_ENV)}
    start = {k: start_env.get(k) for k in (MPS_LOW_ENV, MPS_HIGH_ENV)}
    low, high, low_src, high_src = effective_ratios(env, unified)
    rmm = None if recommended_max is None else int(recommended_max)

    def limit(ratio):
        return None if rmm is None or not ratio else int(ratio * rmm)

    low_limit = limit(low)
    if applied_via == 'not requested' and any(v is not None for v in env.values()):
        applied_via = 'not requested (inherited from the environment)'
    return {
        'device': str(device), 'applies': torch.device(device).type == 'mps', 'env': env,
        'env_at_interpreter_start': start, 'env_changed_after_start': env != start,
        'torch_imported_before_env_snapshot': TORCH_IMPORTED_BEFORE_SNAPSHOT, 'applied_via': applied_via,
        'policy_key': policy_key(env), 'low_watermark_ratio': low, 'low_source': low_src,
        'high_watermark_ratio': high, 'high_source': high_src, 'unified_memory_assumed': unified,
        'recommended_max_memory': rmm, 'low_watermark_limit_bytes': low_limit,
        'high_watermark_limit_bytes': limit(high), 'low_watermark_check_disabled': low == 0,
        'high_watermark_disabled': high == 0,
        # pressure (exact-fit heaps for >= 10 MiB) once driver > low_limit - 1 MiB; from the first allocation if < 1 MiB
        'pressure_from_first_allocation': None if low_limit is None else low_limit < MIB,
        'low_ratio_below_which_pressure_from_start': None if not rmm else MIB / rmm,
        'torch': torch_version or torch.__version__,
        'defaults_source': 'torch v2.8.0 MPSAllocator.h (high 1.7, low 1.4 unified / 1.0 discrete; 0 disables)'}


POLICY_COLS = ('policy_key', 'mps_low_watermark_env', 'mps_high_watermark_env', 'low_watermark_ratio',
               'high_watermark_ratio', 'recommended_max_memory', 'low_watermark_limit_bytes',
               'high_watermark_limit_bytes', 'pressure_from_first_allocation', 'policy_applied_via')


def policy_columns(policy):
    """Flat per-row fields of allocator_policy()."""
    return {'policy_key': policy['policy_key'], 'mps_low_watermark_env': policy['env'].get(MPS_LOW_ENV),
            'mps_high_watermark_env': policy['env'].get(MPS_HIGH_ENV),
            'low_watermark_ratio': policy['low_watermark_ratio'],
            'high_watermark_ratio': policy['high_watermark_ratio'],
            'recommended_max_memory': policy['recommended_max_memory'],
            'low_watermark_limit_bytes': policy['low_watermark_limit_bytes'],
            'high_watermark_limit_bytes': policy['high_watermark_limit_bytes'],
            'pressure_from_first_allocation': policy['pressure_from_first_allocation'],
            'policy_applied_via': policy['applied_via']}


PROTOCOL_KEYS = ('device', 'dtype', 'tokens', 'input_hw', 'batch', 'repeats', 'logger_depth', 'sync', 'sample_all',
                 'mps_fallback_enabled')


def measurement_protocol(config, env):
    """Everything besides the model that changes a memory number. Rows are compared (student/teacher ratios, ALG-1
    vs E001) only when these are identical. Built from config.json fields and the allocator env values, so it works on
    profiles written before ALG-1 (E001) exactly as on new ones."""
    proto = {'schema': SCHEMA + '.protocol.v1'}
    for k in PROTOCOL_KEYS:
        v = config.get(k)
        proto[k] = list(v) if isinstance(v, tuple) else v
    if proto['device'] is not None:
        proto['device'] = torch.device(proto['device']).type
    proto['mps_fallback_enabled'] = bool(proto['mps_fallback_enabled'])
    proto['mps_policy'] = policy_key(env)
    return proto


def protocol_digest(proto):
    return hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()


def attention_score_bytes(heads, n_tokens, itemsize=4):
    """h * N^2 * itemsize: one attention-score tensor (batch 1, all heads). On MPS the no-grad SDPA keeps it inside
    MPSGraph, outside the torch allocator: counted by driver memory, invisible to current_allocated_memory."""
    return int(heads) * int(n_tokens) ** 2 * int(itemsize)


def heap_round(nbytes, quantum=MPS_ROUND_LARGE):
    """nbytes rounded up to the exact-fit heap quantum (2 MiB)."""
    return -(-int(nbytes) // quantum) * quantum


def attention_geometry(heads, grid, prefix_tokens=1, itemsize=4, source=''):
    rows, cols = (int(v) for v in grid)
    n = rows * cols + int(prefix_tokens)
    return {'heads': int(heads), 'grid': [rows, cols], 'prefix_tokens': int(prefix_tokens), 'tokens_N': n,
            'itemsize': int(itemsize), 'score_bytes': attention_score_bytes(heads, n, itemsize), 'source': source}


def attention_from_config(config):
    """Attention geometry of a profile from its config (also for pre-ALG-1 configs): student heads from the model
    config, teacher heads from TEACHER_ATTENTION; N = token grid + 1 CLS for both. None if not derivable."""
    grid, model = config.get('token_grid'), config.get('model')
    itemsize = DTYPES.get(config.get('dtype'), torch.float32).itemsize
    if not grid:
        return None
    if isinstance(model, dict) and model.get('heads'):
        return attention_geometry(model['heads'], grid, 1, itemsize, 'student config (trunk heads; CLS + token grid)')
    if isinstance(model, str) and model in TEACHER_ATTENTION:
        t = TEACHER_ATTENTION[model]
        return attention_geometry(t['heads'], grid, t['prefix_tokens'], itemsize,
                                  'TEACHER_ATTENTION (vendored DINOv2, no registers; CLS + token grid)')
    return None


def introspect_attention(model, grid, itemsize, expected):
    """(geometry or None, check) from a loaded ViT: heads = the num_heads of its attention modules, prefix = 1 CLS
    + num_register_tokens. None when the modules disagree (the caller keeps the static geometry)."""
    heads = sorted({int(m.num_heads) for m in model.modules() if isinstance(getattr(m, 'num_heads', None), int)})
    regs = sorted({int(m.num_register_tokens) for m in model.modules()
                   if isinstance(getattr(m, 'num_register_tokens', None), int)})
    check = {'heads_found': heads, 'register_tokens_found': regs,
             'expected': None if expected is None else {k: expected[k] for k in ('heads', 'prefix_tokens')}}
    if len(heads) != 1 or len(regs) > 1:
        check['matches_expected'] = None
        return None, check
    geom = attention_geometry(heads[0], grid, 1 + (regs[0] if regs else 0), itemsize,
                              'introspected (num_heads, 1 CLS + num_register_tokens)')
    check['matches_expected'] = (None if expected is None else (geom['heads'], geom['prefix_tokens'])
                                 == (expected['heads'], expected['prefix_tokens']))
    return geom, check


ACCOUNTING_COLS = ('attn_heads', 'attn_tokens_N', 'attn_score_itemsize', 'attn_score_bytes_pred',
                   'attn_score_heap_bytes_pred', 'residual_peak_bytes', 'residual_peak_over_pred',
                   'residual_within_20pct', 'residual_beyond_50pct', 'cold_residual_peak_bytes',
                   'cold_residual_peak_over_pred', 'residual_simultaneous_max_bytes',
                   'residual_simultaneous_over_pred', 'cold_residual_simultaneous_max_bytes',
                   'cold_residual_simultaneous_over_pred', 'driver_exact_fit_pred_bytes')


def memory_accounting(summary, attention):
    """ALG-1 columns of one profile (one row). summary: summarize_runs() output; attention: attention_geometry().

    pred = h N^2 itemsize. residual_peak = forward_driver_max - forward_alloc_max, the registered quantity (peak
    driver - peak allocated, each the maximum over every sample of every repeat; cold_ = run 0 only). Its ratio to
    pred decides the hypothesis: within_20pct = |ratio - 1| <= 0.20 (keep test), beyond_50pct = |ratio - 1| > 0.50
    (kill test). residual_simultaneous = max over forward samples of (driver - alloc) in the same sample, a
    supplementary read: the two peaks need not fall on one sample. driver_exact_fit_pred = forward_alloc_max + pred,
    the driver peak that ALG-1 predicts under an exact-fit policy (synthesis table row 1)."""
    attention = attention or {}
    pred = attention.get('score_bytes')
    out = {'attn_heads': attention.get('heads'), 'attn_tokens_N': attention.get('tokens_N'),
           'attn_score_itemsize': attention.get('itemsize'), 'attn_score_bytes_pred': pred,
           'attn_score_heap_bytes_pred': None if pred is None else heap_round(pred)}

    def ratio(x):
        return None if x is None or not pred else x / pred

    for scope, prefix in (('forward', ''), ('cold_forward', 'cold_')):
        a, d = summary.get(f'{scope}_alloc_max'), summary.get(f'{scope}_driver_max')
        r = None if a is None or d is None else d - a
        out[f'{prefix}residual_peak_bytes'] = r
        out[f'{prefix}residual_peak_over_pred'] = ratio(r)
        s = summary.get(f'{scope}_driver_minus_alloc_max')
        out[f'{prefix}residual_simultaneous_max_bytes'] = s
        out[f'{prefix}residual_simultaneous_over_pred'] = ratio(s)
    q = out['residual_peak_over_pred']
    out['residual_within_20pct'] = None if q is None else abs(q - 1) <= RESIDUAL_TOL
    out['residual_beyond_50pct'] = None if q is None else abs(q - 1) > RESIDUAL_KILL
    a = summary.get('forward_alloc_max')
    out['driver_exact_fit_pred_bytes'] = None if a is None or pred is None else a + pred
    return out


RATIO_FIELDS = (('alloc', 'forward_alloc_max'), ('driver', 'forward_driver_max'),
                ('footprint', 'forward_footprint_max'), ('cold_alloc', 'cold_forward_alloc_max'),
                ('cold_driver', 'cold_forward_driver_max'), ('driver_exact_fit_pred', 'driver_exact_fit_pred_bytes'),
                ('latency', 'latency_median_s'))
RATIO_COLS = (('vs_teacher_status', 'teacher_tag', 'teacher_n')
              + tuple(f'teacher_{key}' for _, key in RATIO_FIELDS)
              + tuple(f'{name}_ratio_vs_teacher' for name, _ in RATIO_FIELDS))


def teacher_ratios(student, teachers):
    """student / teacher on each RATIO_FIELDS value. student: one row's fields; teachers: the teacher rows measured
    under the same protocol (several processes -> the median of each field, n recorded). None where a value is
    missing (e.g. no driver counter on CPU)."""
    out = {'teacher_n': len(teachers)}
    for name, key in RATIO_FIELDS:
        vals = [t.get(key) for t in teachers if t.get(key) is not None]
        ref = statistics.median(vals) if vals else None
        s = student.get(key)
        out[f'teacher_{key}'] = ref
        out[f'{name}_ratio_vs_teacher'] = None if s is None or not ref else s / ref
    return out


def residual_from_samples(run_dir):
    """forward_/cold_forward_driver_minus_alloc_max from samples_run<i>.jsonl, for profiles written before ALG-1:
    max of (driver - alloc) over the samples from 'enter:forward' to 'exit:forward' inclusive, i.e. exactly the
    samples that the logger's forward record covers (the post-forward 'after:release' sample is excluded)."""
    per_run = {}
    for f in sorted(Path(run_dir).glob('samples_run*.jsonl')):
        try:
            idx = int(f.stem[len('samples_run'):])
        except ValueError:
            continue
        best, inside = None, False
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                s = json.loads(line)
                where = s.get('where')
                if where == 'enter:forward':
                    inside = True
                if inside:
                    r = _resid(s)
                    if r is not None and (best is None or r > best):
                        best = r
                if where == 'exit:forward':
                    inside = False
        per_run[idx] = best
    vals = [v for v in per_run.values() if v is not None]
    return {'forward_driver_minus_alloc_max': max(vals) if vals else None,
            'cold_forward_driver_minus_alloc_max': per_run.get(0)}


def time_forward(fn, device, repeats):
    """Latency without the logger: `repeats` forwards under inference mode, each bracketed by synchronize(). Runs
    after the memory runs and the FLOP count, so it cannot change the memory record. ALG-1 expects an exact-fit
    policy to cost time (early command-buffer commits and garbage collection under pressure)."""
    seconds = []
    with torch.inference_mode():
        for _ in range(int(repeats)):
            synchronize(device)
            t0 = time.perf_counter()
            out = fn()
            synchronize(device)
            seconds.append(time.perf_counter() - t0)
            del out
    return {'repeats': len(seconds), 'seconds': seconds,
            'median_s': statistics.median(seconds) if seconds else None, 'min_s': min(seconds) if seconds else None,
            'note': 'wall clock, no hooks, after the memory runs; same process and allocator policy'}


# --------------------------------------------------------------------------------------------------------------------
# CLI


DTYPES = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float64': torch.float64}


def make_config(args):
    maker = tiny_config if args.preset == 'tiny' else full_config
    kw = {'block_gamma': args.block_gamma, 'up_kernel': args.up_kernel, 'antialias': args.antialias}
    if args.drop:
        kw['drop'] = tuple(int(x) for x in args.drop.split(','))
    rank = args.rank if args.rank is not None else (4 if args.preset == 'tiny' else 32)
    return maker(trunk=args.config, rank=rank, expansion=args.expansion, **kw)


def run_tag(args, cfg):
    """Folder name. Every option that changes the model or the measurement is in it (review fix: options left out
    used to map different configurations to the same folder)."""
    tag = (f'{args.preset}_{cfg.trunk}_r{cfg.rank}_{args.decoder}{args.strips if args.decoder == "strips" else ""}'
           f'_e{cfg.expansion}_t{args.tokens}_solve-{args.solve}_{args.mode}_{args.dtype}')
    extras = []
    if not cfg.block_gamma:
        extras.append('nogamma')
    if cfg.up_kernel != 1:
        extras.append(f'upk{cfg.up_kernel}')
    if not cfg.antialias:
        extras.append('noaa')
    if cfg.drop is not None:
        extras.append('drop' + '-'.join(str(b) for b in cfg.drop))
    if getattr(args, 'aspect', 4 / 3) != 4 / 3:
        extras.append(f'a{args.aspect:.4g}')
    if getattr(args, 'input_hw', None):
        extras.append(f'hw{args.input_hw[0]}x{args.input_hw[1]}')
    if getattr(args, 'seed', 0):
        extras.append(f'seed{args.seed}')
    if getattr(args, 'depth', 2) != 2:
        extras.append(f'd{args.depth}')
    if not getattr(args, 'sync', True):
        extras.append('nosync')
    if not getattr(args, 'sample_all', True):
        extras.append('phaseonly')
    return '_'.join([tag] + extras + policy_tag_extras(args))


def policy_tag_extras(args):
    """ALG-1 options in the folder name, only when given (default tags are unchanged)."""
    extras = []
    if getattr(args, 'mps_low_watermark', None) is not None:
        extras.append(f'lw{args.mps_low_watermark:g}')
    if getattr(args, 'mps_high_watermark', None) is not None:
        extras.append(f'hw{args.mps_high_watermark:g}')
    if getattr(args, 'latency_repeats', 0):
        extras.append(f'lat{args.latency_repeats}')
    return extras


def policy_argv(args):
    """The ALG-1 options of a sweep, forwarded to each child (none when none were given)."""
    argv = []
    if getattr(args, 'mps_low_watermark', None) is not None:
        argv += ['--mps-low-watermark', _ratio_str(args.mps_low_watermark)]
    if getattr(args, 'mps_high_watermark', None) is not None:
        argv += ['--mps-high-watermark', _ratio_str(args.mps_high_watermark)]
    if getattr(args, 'allow_zero_low_watermark', False):
        argv.append('--allow-zero-low-watermark')
    if getattr(args, 'latency_repeats', 0):
        argv += ['--latency-repeats', str(args.latency_repeats)]
    return argv


def _device_and_dtype(args):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from depthModelMax.v5 import backend          # select_device: explicit unavailable backends raise
    device = backend.select_device(args.device)
    dtype = DTYPES[args.dtype]
    if dtype == torch.float64 and device.type != 'cpu':
        raise SystemExit('float64 is CPU-only')
    check_mps_fallback(device, getattr(args, 'allow_mps_fallback', False))
    return device, dtype


def check_mps_fallback(device, allow=False):
    """Refuse an MPS profile with PYTORCH_ENABLE_MPS_FALLBACK=1 (review fix): an op that falls back runs on the CPU,
    so its tensors are invisible to the MPS alloc/driver counters and the measured peak is silently too low."""
    if torch.device(device).type == 'mps' and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1' and not allow:
        raise SystemExit('PYTORCH_ENABLE_MPS_FALLBACK=1 hides CPU-fallback tensors from the MPS counters; unset it '
                         '(or pass --allow-mps-fallback and label the run as invalid for peak claims)')


def input_geometry(args):
    """(aspect, h, w, H, W). With --input-hw the aspect is the image's W / H, which is what forward() uses for the
    token grid (review fix: the recorded grid, decoder size and strips used --aspect even when it disagreed)."""
    if args.input_hw:
        H, W = (int(v) for v in args.input_hw)
        aspect = W / H
        h, w = token_grid(args.tokens, aspect)
    else:
        aspect = args.aspect
        h, w = token_grid(args.tokens, aspect)
        H, W = 16 * h, 16 * w
    return aspect, h, w, H, W


def run_session(args, tag, config, build):
    """Shared driver for one configuration in this process: records, build, repeated forwards, summary, FLOPs.

    build(device, dtype) -> (model, model_record, forward_fn). Writes <out>/<tag>/{command.txt, config.json,
    environment.json, profile.json (rewritten after every step), per_phase.csv, samples_run<i>.jsonl}.
    Refuses a folder that already holds a profile.json: results are never replaced (AGENTS.md section 7)."""
    run_dir = Path(args.out) / tag
    if (run_dir / 'profile.json').exists():
        raise SystemExit(f'{run_dir} already holds a profile.json; results are never overwritten. Use a new --out.')
    if args.scratch != 'none':
        set_scratch_env(args.scratch)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'command.txt').write_text(' '.join([sys.executable, '-m', 'research_reset.vodepth.memprofile',
                                                   *args.argv]) + '\n')
    device, dtype = _device_and_dtype(args)
    config = dict(config, schema=SCHEMA, tag=tag, device=str(device), dtype=args.dtype, repeats=args.repeats,
                  logger_depth=args.depth, sync=args.sync, sample_all=args.sample_all, batch=1,
                  allow_mps_fallback=bool(getattr(args, 'allow_mps_fallback', False)),
                  mps_fallback_enabled=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1',
                  # ALG-1 knobs (None / False / 0 = not given; the measurement is then unchanged)
                  mps_low_watermark=getattr(args, 'mps_low_watermark', None),
                  mps_high_watermark=getattr(args, 'mps_high_watermark', None),
                  allow_zero_low_watermark=bool(getattr(args, 'allow_zero_low_watermark', False)),
                  latency_repeats=int(getattr(args, 'latency_repeats', 0) or 0))
    config['measurement_protocol'] = measurement_protocol(config, os.environ)
    config['measurement_protocol_hash'] = protocol_digest(config['measurement_protocol'])
    write_json(run_dir / 'config.json', config)
    env = environment_record(device)
    write_json(run_dir / 'environment.json', env)
    policy = allocator_policy(device, env.get('mps_recommended_max_memory'),
                              getattr(args, 'policy_applied_via', 'not requested'))
    result = {'schema': SCHEMA, 'status': 'running', 'tag': tag, 'config': config, 'environment': env,
              'allocator_policy': policy, 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_json(run_dir / 'profile.json', result)
    print(f'[memprofile] {tag} on {device} ({args.dtype})', flush=True)
    print(f'[memprofile] MPS allocator policy {policy["policy_key"]} -> low {policy["low_watermark_ratio"]}, high '
          f'{policy["high_watermark_ratio"]}; recommended_max_memory {policy["recommended_max_memory"]}, low limit '
          f'{policy["low_watermark_limit_bytes"]} B; applied via {policy["applied_via"]}', flush=True)
    try:
        start = sample_memory(device)
        model, record, fn = build(device, dtype)
        built = sample_memory(device)
        result['build'] = {'before': _mem(start), 'after': _mem(built), 'seconds': built['t'] - start['t']}
        result['model'] = record
        write_json(run_dir / 'profile.json', result)
        print(f'[memprofile] unique params {record["unique_params"]:,}; weights {record["weight_bytes"] / 1e9:.3f} GB',
              flush=True)

        def write_runs(runs):
            result['runs'] = runs
            write_json(run_dir / 'profile.json', result)
            write_phase_csv(run_dir / 'per_phase.csv', runs)

        runs = profile_forward(model, fn, device, args.repeats, args.depth, args.sync, args.sample_all, run_dir,
                               write_runs)
        result['summary'] = summarize_runs(runs)
        # ALG-1 row fields: the build may report an introspected attention geometry (teacher), else the config's.
        attention = record.get('attention') or config.get('attention')
        result['summary'].update(memory_accounting(result['summary'], attention))
        result['summary'].update(policy_columns(policy))
        result['summary']['measurement_protocol_hash'] = config['measurement_protocol_hash']
        if getattr(args, 'flops', False):
            result['flops'] = count_flops(fn, model)
        if config['latency_repeats']:
            result['latency'] = time_forward(fn, device, config['latency_repeats'])
            result['summary']['latency_median_s'] = result['latency']['median_s']
        result['process_end'] = _mem(sample_memory(device))
        result['status'] = 'ok'
        result['notes'] = MEASUREMENT_NOTES
        write_json(run_dir / 'profile.json', result)
        s = result['summary']
        print(f'[memprofile] forward alloc max {_gb(s["forward_alloc_max"])}, '
              f'driver max {_gb(s["forward_driver_max"])},'
              f' footprint max {_gb(s["forward_footprint_max"])}; peak phase {s["peak_phase"]}', flush=True)
        print(f'[memprofile] residual driver - alloc {_gb(s["residual_peak_bytes"])} vs h*N^2*itemsize '
              f'{_gb(s["attn_score_bytes_pred"])} (ratio {s["residual_peak_over_pred"]})', flush=True)
        return result
    except BaseException:
        result['status'] = 'failed'
        result['error'] = traceback.format_exc()
        write_json(run_dir / 'profile.json', result)
        raise


def cmd_profile(args):
    cfg = make_config(args)
    aspect, h, w, H, W = input_geometry(args)
    config = {'model': asdict(cfg), 'decoder_mode': args.decoder, 'n_strips': args.strips, 'solve_mode': args.solve,
              'tokens': args.tokens, 'aspect': aspect, 'token_grid': [h, w], 'decoder_output_hw': [16 * h, 16 * w],
              'input_hw': [H, W], 'mode': args.mode, 'seed': args.seed, 'weights': 'random (init_random_, seed)',
              'preset': args.preset}
    config['attention'] = attention_from_config(dict(config, dtype=args.dtype))       # ALG-1: h = cfg.heads

    def build(device, dtype):
        model = build_model(cfg, device, dtype, args.seed).set_modes(args.decoder, args.strips, args.solve)
        counts = count_parameters(model)
        record = dict(counts, r15_check=r15_check(cfg, counts), schedule=[list(s) for s in model.trunk.schedule],
                      taps=list(model.trunk.taps), halos=model.decoder.halos(),
                      strips=strip_bounds(16 * h, args.strips) if args.decoder == 'strips' else None)
        torch.manual_seed(args.seed + 1)
        image = torch.rand(1, 3, H, W, device=device, dtype=dtype)
        log_f_obs = torch.zeros(1, device=device, dtype=dtype) if args.mode == 'K' else None
        return model, record, lambda: model(image, args.tokens, log_f_obs)

    run_session(args, args.tag or run_tag(args, cfg), config, build)
    return 0


def teacher_checkpoint(name):
    """The local teacher checkpoint, located and verified read-only by research_reset/vodepth/assets.py find_existing
    (RR_CKPT_* override, the build's scratch weights path, then the known read-only copies; size and sha256 must
    match the digest recorded in assets.ASSETS). Never downloads, never writes the ledger.

    Review fix: the old path imported moge_adapter directly, so without RR_CKPT_VITL it looked only at the historical
    v5_continuation path (absent on this machine) and ignored the P0.3 scratch copy; the hash was optional."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research_reset.vodepth import assets
    asset = assets.ASSETS[name]
    found = assets.find_existing(asset, verify=True)
    if found is None:
        raise FileNotFoundError(f'{name}: no local copy with size {asset.size} and sha256 {asset.sha256} '
                                f'(looked at ${asset.env}, {asset.path} and {len(asset.reuse)} read-only copies). '
                                'Fetch and verify it in P0.3 first; nothing is downloaded here.')
    return dict(found, expected_sha256=asset.sha256)


def cmd_teacher(args):
    """Same logger on the frozen teacher (MoGe-2 via research_reset/models/moge_adapter.py). Reads the real checkpoint
    only after teacher_checkpoint() has found a copy whose sha256 matches; nothing is downloaded here."""
    aspect, h, w, H, W = input_geometry(args)
    config = {'model': args.model, 'call': args.call, 'tokens': args.tokens, 'aspect': aspect,
              'token_grid': [h, w], 'input_hw': [H, W], 'seed': args.seed,
              'weights': 'assets.find_existing (sha256-verified) -> moge_adapter.load_moge2'}
    config['attention'] = attention_from_config(dict(config, dtype=args.dtype))       # ALG-1: TEACHER_ATTENTION

    def build(device, dtype):
        found = teacher_checkpoint(args.model)
        from research_reset.models import moge_adapter as ma
        ma.CHECKPOINTS[args.model] = Path(found['path'])          # in-process only; the adapter file is not edited
        model, info = ma.load_moge2(args.model, str(device), verify=False)   # already hashed by find_existing
        model = model.requires_grad_(False).eval().to(dtype)
        info = dict(info, sha256=found['sha256'], checkpoint=found)
        record = {'unique_params': sum(p.numel() for p in model.parameters()),
                  'weight_bytes': sum(p.numel() * p.element_size() for p in model.parameters()),
                  'buffer_bytes': sum(b.numel() * b.element_size() for b in model.buffers()),
                  'info': {k: v for k, v in info.items() if k != 'config'}, 'model_config': info.get('config')}
        # ALG-1: cross-check the static teacher attention geometry against the loaded modules (never fatal)
        geom, record['attention_check'] = introspect_attention(model, (h, w), DTYPES[args.dtype].itemsize,
                                                               config['attention'])
        record['attention'] = geom or config['attention']
        torch.manual_seed(args.seed + 1)
        image = torch.rand(1, 3, H, W, device=device, dtype=dtype)
        if args.call == 'infer':
            return model, record, lambda: model.infer(image, num_tokens=args.tokens, use_fp16=False)
        return model, record, lambda: model(image, num_tokens=args.tokens)

    run_session(args, args.tag or teacher_tag(args), config, build)
    return 0


def teacher_tag(args):
    """Folder name of a teacher profile (also planned by sweep --teacher)."""
    _, _, _, H, W = input_geometry(args)
    extras = ([f'seed{args.seed}'] if args.seed else []) + ([f'd{args.depth}'] if args.depth != 2 else []) + \
        ([] if args.sync else ['nosync']) + ([] if args.sample_all else ['phaseonly'])
    return '_'.join([f'teacher_{args.model}_{args.call}_t{args.tokens}_{H}x{W}_{args.dtype}'] + extras
                    + policy_tag_extras(args))


MEASUREMENT_NOTES = [
    'MPS exposes no peak counter: *_max values are maxima over samples taken at every module boundary after '
    'torch.mps.synchronize(). Transients inside a single op are visible only through driver growth.',
    'driver = torch.mps.driver_allocated_memory (pool incl. cached blocks, allocated in large heaps); alloc = '
    'torch.mps.current_allocated_memory (live tensors). R16/R17 kill rules use the whole-model driver peak.',
    'footprint = macOS phys_footprint (includes unified GPU memory, lags frees); rss = resident set; both CPU-side.',
    'Random weights; values do not affect memory. Hook sampling with synchronize slows the forward: '
    'seconds are not latency.',
    'Run 0 is cold (fresh process, after build); later runs follow gc.collect + empty_cache.',
    'Student phase order: embed, trunk, tap_fusion, focal_head, camera_fusion, scale_module, stem, decoder, '
    'scale_solve, output_head. The RGB stem runs right before the decoder so its maps are not resident in the trunk.',
    'Teacher vs student: compare driver and alloc. The teacher checkpoint is loaded on the CPU and then moved, so '
    'its rss/footprint can carry CPU-side residue that the student (built on the device) does not have.',
    'ALG-1: allocator_policy states the MPS policy of the run (low/high watermark env values, effective ratios, '
    'torch.mps.recommended_max_memory(), limits in bytes, how it was applied). Under the default policy (low 1.4 on '
    'unified memory) allocations of 10 MiB to 512 MiB get 1 GiB heaps, so driver moves in ~1 GiB steps; once driver '
    'exceeds the low limit - 1 MiB they get exact-fit heaps (2 MiB rounding). State the policy beside driver numbers.',
    'ALG-1: attn_score_bytes_pred = h*N^2*itemsize (h trunk heads, N = token grid + CLS, batch 1); residual_peak = '
    'forward_driver_max - forward_alloc_max; residual_simultaneous = max over forward samples of driver - alloc. '
    'Student/teacher ratios need an identical measurement_protocol (tokens, input size, device, dtype, repeats, '
    'logger settings, allocator env). latency (if requested) is timed without hooks after the memory runs.',
]


def _gb(v):
    return 'n/a' if v is None else f'{v / 1e9:.3f} GB'


def summarize_runs(runs):
    cold = runs[0]

    def fmax(k, rs):
        vals = [r['forward'][f'{k}_max_in'] for r in rs if r.get('forward') and r['forward'].get(f'{k}_max_in')
                is not None]
        return max(vals) if vals else None

    out = {f'forward_{k}_max': fmax(k, runs) for k in METRICS}
    out.update({f'cold_forward_{k}_max': fmax(k, [cold]) for k in METRICS})
    # ALG-1: max over forward samples of driver - alloc in one sample (None on CPU or for pre-ALG-1 run records)
    out['forward_driver_minus_alloc_max'] = fmax('driver_minus_alloc', runs)
    out['cold_forward_driver_minus_alloc_max'] = fmax('driver_minus_alloc', [cold])
    peak = cold['peak']
    out['peak_phase'] = peak['peak_phase']
    out['peak_metric'] = peak['primary_metric']
    out['driver_growth_phase'] = peak['driver_growth_phase']
    out['peak_by_metric'] = peak
    out['peak_subphase'] = MemoryLogger.peak(cold['phases'], level=2)['peak_phase']
    out['decoder_is_peak_phase'] = peak['peak_phase'] == 'decoder'                  # R17 17.5 row 1 (D2 kill)
    # The RGB stem is a decoder component in R15 row 6 but a separate phase here, run right before the decoder.
    out['decoder_or_stem_is_peak_phase'] = peak['peak_phase'] in ('decoder', 'stem')
    out['decoder_is_driver_growth_phase'] = (None if peak['driver_growth_phase'] is None
                                             else peak['driver_growth_phase'] == 'decoder')
    resid = [(p['name'], p['driver_minus_alloc_max_in']) for p in cold.get('phases', [])
             if p.get('level') == 1 and p.get('driver_minus_alloc_max_in') is not None]
    out['driver_minus_alloc_phase'] = max(resid, key=lambda t: t[1])[0] if resid else None   # first on ties
    return out


def cmd_params(args):
    if args.out and Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; results are never overwritten')
    rows = []
    for trunk in args.configs.split(','):
        cfg = full_config(trunk=trunk, rank=args.rank, expansion=args.expansion, block_gamma=args.block_gamma)
        model = build_model(cfg, 'meta', randomize=False)
        model.set_modes(args.decoder, 8, 'dense')
        counts = count_parameters(model)
        row = {'config': trunk, 'rank': args.rank, 'expansion': args.expansion, 'block_gamma': args.block_gamma,
               'counts': counts, 'r15_check': r15_check(cfg, counts)}
        if args.flops:
            h, w = token_grid(args.tokens, args.aspect)
            image = torch.empty(1, 3, 16 * h, 16 * w, device='meta')
            row['flops'] = dict(count_flops(lambda: model(image, args.tokens), model), tokens=args.tokens,
                                device='meta (shapes only; no weights, no compute)')
        rows.append(row)
    # Review fix: the code digest (code_identity, git HEAD, vodepth sha256) is recorded with every run, this one too.
    record = {'schema': SCHEMA + '.params', 'command': ' '.join([sys.executable, '-m',
                                                                 'research_reset.vodepth.memprofile', *args.argv]),
              'environment': environment_record(), 'rows': rows}
    text = json.dumps(record, indent=1, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, record)
    print(text)
    return 0


def sweep_plan(args):
    """[(config, decoder, expansion, argv, tag)] for every combination, in run order (dense then strips per pair)."""
    out = Path(args.out)
    plan = []
    for config in args.configs.split(','):
        for expansion in (int(e) for e in args.expansions.split(',')):
            for decoder in args.decoders.split(','):
                argv = ['profile', '--config', config, '--decoder', decoder, '--expansion', str(expansion),
                        '--tokens', str(args.tokens), '--out', str(out), '--device', args.device, '--repeats',
                        str(args.repeats), '--strips', str(args.strips), '--preset', args.preset, '--dtype',
                        args.dtype, '--solve', args.solve, '--mode', args.mode, '--scratch', args.scratch, '--depth',
                        str(args.depth)]
                if args.rank is not None:
                    argv += ['--rank', str(args.rank)]
                if args.flops:
                    argv.append('--flops')
                if not args.block_gamma:
                    argv.append('--no-block-gamma')
                if args.allow_mps_fallback:
                    argv.append('--allow-mps-fallback')
                argv += policy_argv(args)
                ns = build_parser().parse_args(argv)
                plan.append((config, decoder, expansion, argv, run_tag(ns, make_config(ns))))
    if getattr(args, 'teacher', None):
        # ALG-1: the teacher row of the student/teacher ratios, first, under the same tokens, device, repeats, logger
        # depth and allocator policy (decoder 'teacher', expansion None; dense/strips comparisons skip it).
        argv = ['teacher', '--model', args.teacher, '--tokens', str(args.tokens), '--out', str(out), '--device',
                args.device, '--repeats', str(args.repeats), '--dtype', args.dtype, '--scratch', args.scratch,
                '--depth', str(args.depth)]
        if args.flops:
            argv.append('--flops')
        if args.allow_mps_fallback:
            argv.append('--allow-mps-fallback')
        argv += policy_argv(args)
        plan.insert(0, (args.teacher, 'teacher', None, argv, teacher_tag(build_parser().parse_args(argv))))
    return plan


def attach_teacher_ratios(entries):
    """sweep --teacher: every student entry gets 'vs_teacher' = teacher_ratios() against the sweep's teacher entry,
    if both are ok and their measurement protocol hashes are equal (a failed arm is reported, not dropped)."""
    teachers = [e for e in entries if e.get('decoder') == 'teacher']
    if not teachers:
        return entries
    ok = [t for t in teachers if t.get('status') == 'ok']
    for e in entries:
        if e.get('decoder') == 'teacher':
            continue
        bad = [f'{name}: {x.get("status")}' for name, x in (('student', e),) if x.get('status') != 'ok']
        bad += [] if ok else [f'teacher: {teachers[0].get("status")}']
        if bad:
            e['vs_teacher'] = {'vs_teacher_status': f'not evaluable ({"; ".join(bad)})'}
            continue
        h = (e.get('summary') or {}).get('measurement_protocol_hash')
        match = [t for t in ok if (t.get('summary') or {}).get('measurement_protocol_hash') == h and h is not None]
        if not match:
            e['vs_teacher'] = {'vs_teacher_status': 'not evaluable (measurement protocol differs from the teacher)'}
            continue
        e['vs_teacher'] = dict(teacher_ratios(e['summary'], [t['summary'] for t in match]), vs_teacher_status='ok',
                               teacher_tag=';'.join(t['tag'] for t in match))
    return entries


def cmd_sweep(args):
    out = Path(args.out)
    summary_path = out / 'summary.json'
    plan = sweep_plan(args)
    # Review fix: refuse before anything is written if this sweep would replace earlier results (summary.json,
    # command.txt and environment.json at the top, or any run folder's profile.json / logs).
    clashes = [str(summary_path)] if summary_path.exists() else []
    clashes += [str(out / tag) for *_, tag in plan if (out / tag / 'profile.json').exists()]
    if clashes:
        raise SystemExit('results are never overwritten; these already exist (use a new --out): ' + ', '.join(clashes))
    # ALG-1: validate once; each child gets the values in its environment at interpreter start (no re-exec needed).
    want = mps_policy_request(args)
    if getattr(args, 'teacher', None) and (args.preset != 'full' or args.dtype != 'float32'):
        raise SystemExit('--teacher compares against the full-size fp32 teacher: use --preset full --dtype float32')
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from depthModelMax.v5 import backend
    check_mps_fallback(backend.select_device(args.device), args.allow_mps_fallback)    # fail once, not 16 times
    out.mkdir(parents=True, exist_ok=True)
    combos = [(c, d, e) for c, d, e, _, _ in plan]
    summary = {'schema': SCHEMA + '.sweep', 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'runs': [],
               'status': 'running', 'combos': combos}
    if want or getattr(args, 'teacher', None) or getattr(args, 'latency_repeats', 0):
        summary.update(allocator_policy_request=want, teacher=getattr(args, 'teacher', None),
                       latency_repeats=getattr(args, 'latency_repeats', 0))
    write_json(summary_path, summary)
    (out / 'command.txt').write_text(' '.join([sys.executable, '-m', 'research_reset.vodepth.memprofile',
                                               *args.argv]) + '\n')
    write_json(out / 'environment.json', environment_record())
    failures = 0
    for config, decoder, expansion, argv, tag in plan:
        run_dir = out / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-m', 'research_reset.vodepth.memprofile', *argv]
        print(f'[sweep] {tag}', flush=True)
        start = time.time()
        with open(run_dir / 'stdout.log', 'w') as so, open(run_dir / 'stderr.log', 'w') as se:
            try:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=so, stderr=se, timeout=args.timeout,
                                    env=dict(os.environ, PYTHONPATH=str(ROOT), **want)).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        entry = {'tag': tag, 'config': config, 'decoder': decoder, 'expansion': expansion, 'returncode': rc,
                 'seconds': time.time() - start}
        try:
            prof = json.loads((run_dir / 'profile.json').read_text())
            entry['status'] = prof.get('status')
            entry['unique_params'] = prof.get('model', {}).get('unique_params')
            entry['summary'] = {k: v for k, v in prof.get('summary', {}).items() if k != 'peak_by_metric'}
        except (OSError, ValueError) as exc:
            entry['status'] = f'no profile.json: {exc}'
        if rc != 0 or entry.get('status') != 'ok':
            failures += 1
        summary['runs'].append(entry)
        attach_teacher_ratios(summary['runs'])
        summary['comparisons'] = compare_runs(summary['runs'])
        summary['expansion_comparisons'] = compare_expansions(summary['runs'])
        write_json(summary_path, summary)
        write_sweep_csv(out / 'runs.csv', summary['runs'])
        print(f'[sweep]   rc={rc} status={entry.get("status")} '
              f'driver max={_gb(entry.get("summary", {}).get("forward_driver_max"))}', flush=True)
        if failures and args.stop_on_fail:
            break
    summary['status'] = 'ok' if not failures else f'{failures} failed'
    write_json(summary_path, summary)
    return 0 if not failures else 1


def _savings(base, variant, label):
    """Whole-forward savings base - variant (bytes) and the 150 MB rule on the cold driver peak. A failed arm makes
    the pair 'not evaluable' instead of disappearing from the comparison (review fix)."""
    row = {}
    bad = [f'{name}: {e.get("status")}' for name, e in (('base', base), ('variant', variant)) if e.get('status') != 'ok']
    for scope in ('cold_forward', 'forward'):
        for k in ('driver', 'alloc', 'footprint'):
            a = None if bad else base['summary'].get(f'{scope}_{k}_max')
            b = None if bad else variant['summary'].get(f'{scope}_{k}_max')
            row[f'{scope}_{k}_saving_bytes'] = None if a is None or b is None else a - b
    saving = row['cold_forward_driver_saving_bytes']
    row['kill_rule'] = (f'not evaluable ({"; ".join(bad)})' if bad else
                        'not evaluable (no driver metric)' if saving is None else
                        f'KILL {label} (driver peak drop < 150 MB)' if saving < STRIP_KILL_BYTES else
                        f'{label} pass (driver peak drop >= 150 MB)')
    return row


def compare_runs(entries):
    """Dense vs strips at matched (config, expansion): R16/R17 strip kill rule on the whole-forward driver peak."""
    by = {(e['config'], e['expansion'], e['decoder']): e for e in entries}
    rows = []
    for (config, expansion, decoder), dense in by.items():
        strips = by.get((config, expansion, 'strips'))
        if decoder != 'dense' or strips is None:
            continue
        row = {'config': config, 'expansion': expansion, 'dense_status': dense.get('status'),
               'strips_status': strips.get('status')}
        saved = _savings(dense, strips, 'strips')
        row['strip_kill_rule'] = saved.pop('kill_rule')
        row.update(saved)
        ds = (dense.get('summary') or {}) if dense.get('status') == 'ok' else {}
        ss = (strips.get('summary') or {}) if strips.get('status') == 'ok' else {}
        row['dense_peak_phase'] = ds.get('peak_phase')
        row['dense_driver_growth_phase'] = ds.get('driver_growth_phase')
        row['decoder_is_dense_peak_phase'] = ds.get('decoder_is_peak_phase')
        row['decoder_or_stem_is_dense_peak_phase'] = ds.get('decoder_or_stem_is_peak_phase')
        row['decoder_is_dense_driver_growth_phase'] = ds.get('decoder_is_driver_growth_phase')
        row['strips_peak_phase'] = ss.get('peak_phase')
        rows.append(row)
    return rows


def compare_expansions(entries):
    """R3-6 (b): expansion 4 vs expansion 1 of the 32-ch stage at matched (config, decoder), same 150 MB rule."""
    by = {(e['config'], e['decoder'], e['expansion']): e for e in entries}
    rows = []
    for (config, decoder, expansion), e4 in by.items():
        e1 = by.get((config, decoder, 1))
        if expansion != 4 or e1 is None:
            continue
        saved = _savings(e4, e1, 'expansion 1')
        rows.append(dict({'config': config, 'decoder': decoder, 'e4_status': e4.get('status'),
                          'e1_status': e1.get('status'), 'expansion1_kill_rule': saved.pop('kill_rule')}, **saved))
    return rows


def write_sweep_csv(path, entries):
    cols = ['tag', 'config', 'decoder', 'expansion', 'returncode', 'status', 'unique_params', 'seconds',
            'cold_forward_alloc_max', 'cold_forward_driver_max', 'cold_forward_footprint_max', 'forward_alloc_max',
            'forward_driver_max', 'forward_footprint_max', 'forward_rss_max', 'peak_phase', 'peak_metric',
            'driver_growth_phase', 'peak_subphase']
    # ALG-1 columns, appended after the original ones: allocator policy, h*N^2 prediction and residuals, ratios
    cols += [*POLICY_COLS, *ACCOUNTING_COLS, 'forward_driver_minus_alloc_max', 'driver_minus_alloc_phase',
             'latency_median_s', 'measurement_protocol_hash', *RATIO_COLS]
    tmp = Path(path).with_suffix('.csv.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for e in entries:
            row = dict(e)
            row.update(e.get('summary') or {})
            row.update(e.get('vs_teacher') or {})
            w.writerow(row)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------------
# ALG-1 table over existing profiles (reads only; E001 and new runs alike)


TABLE_COLS = (('path', 'tag', 'status', 'kind', 'model', 'call', 'decoder', 'expansion', 'rank', 'tokens', 'input_hw',
               'device', 'dtype', 'repeats', 'weight_bytes') + POLICY_COLS + ('protocol_hash',)
              + ('forward_alloc_max', 'forward_driver_max', 'forward_footprint_max', 'cold_forward_alloc_max',
                 'cold_forward_driver_max', 'forward_driver_minus_alloc_max', 'driver_minus_alloc_source')
              + ACCOUNTING_COLS + ('latency_median_s',) + RATIO_COLS)


def _env_unified(env_record):
    """Unified memory as recorded by the measuring process (environment_record: platform, machine)."""
    return 'macOS' in str(env_record.get('platform', '')) and env_record.get('machine') == 'arm64'


def table_row(path):
    """One ALG-1 row from a profile.json (any schema version): identity, allocator policy (recorded, or rebuilt from
    the recorded env values for profiles written before ALG-1), measurement protocol hash, peaks and the accounting
    columns. Failed or unfinished profiles keep their status and no numbers."""
    path = Path(path)
    prof = json.loads(path.read_text())
    cfg, env_rec = prof.get('config') or {}, prof.get('environment') or {}
    env = env_rec.get('env') or {}
    model = cfg.get('model')
    teacher = isinstance(model, str)
    mcfg = model if isinstance(model, dict) else {}
    row = dict.fromkeys(TABLE_COLS)                       # every column present; None = not measured / not derivable
    row.update({'path': str(path), 'tag': prof.get('tag'), 'status': prof.get('status'),
                'kind': 'teacher' if teacher else 'student', 'model': model if teacher else mcfg.get('trunk'),
                'call': cfg.get('call') if teacher else None,
                'decoder': None if teacher else cfg.get('decoder_mode'), 'expansion': mcfg.get('expansion'),
                'rank': mcfg.get('rank'), 'tokens': cfg.get('tokens'),
                'input_hw': 'x'.join(str(v) for v in cfg.get('input_hw') or []) or None, 'device': cfg.get('device'),
                'dtype': cfg.get('dtype'), 'repeats': cfg.get('repeats'),
                'weight_bytes': (prof.get('model') or {}).get('weight_bytes')})
    policy = prof.get('allocator_policy') or allocator_policy(
        cfg.get('device') or 'cpu', env_rec.get('mps_recommended_max_memory'),
        'not recorded (profile written before ALG-1; policy rebuilt from the recorded env values)',
        environ=env, start_env=env, unified=_env_unified(env_rec), torch_version=env_rec.get('torch'))
    row.update(policy_columns(policy))
    row['protocol_hash'] = protocol_digest(measurement_protocol(cfg, env))
    summary = dict(prof.get('summary') or {})
    if prof.get('status') == 'ok':
        if 'forward_driver_minus_alloc_max' in summary:
            row['driver_minus_alloc_source'] = 'logger'
        else:
            summary.update(residual_from_samples(path.parent))
            row['driver_minus_alloc_source'] = 'samples_run*.jsonl'
        for k in ('forward_alloc_max', 'forward_driver_max', 'forward_footprint_max', 'cold_forward_alloc_max',
                  'cold_forward_driver_max', 'forward_driver_minus_alloc_max', 'latency_median_s'):
            row[k] = summary.get(k)
        attention = (prof.get('model') or {}).get('attention') or cfg.get('attention') or attention_from_config(cfg)
        row.update(memory_accounting(summary, attention))
    return row


def build_table(paths, teacher='moge2_vitl'):
    """Rows for every profile.json under `paths` (files, or folders searched recursively), with student/teacher
    ratios against the `teacher` rows of the identical measurement protocol (median over matching processes).

    Review fix: only teacher rows measured with `--call forward` (MoGeModel.forward, the call that matches the student
    forward) are references; `--call infer` rows share the protocol hash and used to enter the median."""
    files = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob('profile.json')))
        else:
            raise SystemExit(f'{p}: no such file or folder')
    if not files:
        raise SystemExit('no profile.json found under ' + ', '.join(str(p) for p in paths))
    rows = [table_row(f) for f in files]
    refs = [r for r in rows if teacher and r['kind'] == 'teacher' and r['model'] == teacher and r['status'] == 'ok'
            and (r.get('call') or 'forward') == 'forward']
    for r in rows:
        if r['kind'] != 'student':
            continue
        if not teacher:
            r['vs_teacher_status'] = 'not requested'
        elif r['status'] != 'ok':
            r['vs_teacher_status'] = f'not evaluable (student: {r["status"]})'
        else:
            match = [t for t in refs if t['protocol_hash'] == r['protocol_hash']]
            if not match:
                r['vs_teacher_status'] = (f'not evaluable (no ok {teacher} row with the same measurement protocol '
                                          'and call forward)')
            else:
                r.update(teacher_ratios(r, match), vs_teacher_status='ok',
                         teacher_tag=';'.join(sorted({t['tag'] for t in match})))
    return rows


def hypothesis_tally(rows):
    """Per allocator policy: rows with a residual ratio, how many are within 20 % (ALG-1 keep test, >= 5 of 6
    registered rows) and how many are more than 50 % away (kill test). Counting only; the registered analysis
    decides. Review fix: MPS rows only. The hypothesis concerns the MPS allocator; a CUDA row (driver =
    memory_reserved, no MPS variables set, so policy key 'low=default,high=default') used to be counted with the MPS
    default-policy rows."""
    out = {}
    for r in rows:
        if r.get('status') != 'ok' or r.get('residual_peak_over_pred') is None:
            continue
        if str(r.get('device') or '').split(':')[0] != 'mps':
            continue
        t = out.setdefault(r['policy_key'], {'n': 0, 'within_20pct': 0, 'beyond_50pct': 0, 'tags': []})
        t['n'] += 1
        t['within_20pct'] += bool(r['residual_within_20pct'])
        t['beyond_50pct'] += bool(r['residual_beyond_50pct'])
        t['tags'].append(r['tag'])
    return out


def cmd_table(args):
    out = Path(args.out)
    if out.suffix != '.csv':
        raise SystemExit('--out must be a .csv path (the .json record is written beside it)')
    out_json = out.with_suffix('.json')
    clashes = [str(p) for p in (out, out_json) if p.exists()]
    if clashes:
        raise SystemExit('results are never overwritten; these already exist: ' + ', '.join(clashes))
    teacher = None if args.teacher == 'none' else args.teacher
    rows = build_table(args.profiles, teacher)
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {'schema': SCHEMA + '.table', 'command': ' '.join([sys.executable, '-m',
                                                                'research_reset.vodepth.memprofile', *args.argv]),
              'environment': environment_record(), 'teacher': teacher, 'n_rows': len(rows),
              'n_not_ok': sum(r['status'] != 'ok' for r in rows), 'hypothesis_by_policy': hypothesis_tally(rows),
              'rows': rows, 'notes': MEASUREMENT_NOTES[-2:]}
    write_json(out_json, record)
    tmp = out.with_suffix('.csv.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(TABLE_COLS), extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, out)
    for key, t in record['hypothesis_by_policy'].items():
        print(f'[table] {key}: {t["within_20pct"]}/{t["n"]} rows within 20 % of h*N^2*itemsize, '
              f'{t["beyond_50pct"]} beyond 50 %', flush=True)
    print(f'[table] {len(rows)} rows -> {out}', flush=True)
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog='memprofile', description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='command', required=True)

    def common(sp):
        sp.add_argument('--tokens', type=int, default=1200)
        sp.add_argument('--aspect', type=float, default=4 / 3, help='width / height')
        sp.add_argument('--rank', type=int, default=None, help='LoRA rank (default 32; tiny preset 4)')
        sp.add_argument('--expansion', type=int, choices=(4, 1), default=4)
        sp.add_argument('--no-block-gamma', dest='block_gamma', action='store_false',
                        help='ConvNeXt blocks without gamma (matches the R15 row-6 total exactly)')
        sp.add_argument('--decoder', choices=('dense', 'strips'), default='dense')

    def nonneg_int(text):
        v = int(text)
        if v < 0:
            raise argparse.ArgumentTypeError(f'must be >= 0 (got {v})')
        return v

    def policy(sp):
        """ALG-1 options; all default to 'not given', which leaves the measurement unchanged."""
        sp.add_argument('--mps-low-watermark', type=float, default=None, metavar='RATIO',
                        help='PYTORCH_MPS_LOW_WATERMARK_RATIO for the measuring process, applied before the MPS '
                             'allocator exists (re-exec if needed). A small positive ratio makes >= 10 MiB '
                             'allocations use exact-fit heaps once driver memory exceeds RATIO x '
                             'recommended_max_memory - 1 MiB (from the first allocation if that limit is < 1 MiB). '
                             '0 disables the check and needs --allow-zero-low-watermark. Must be <= the high ratio.')
        sp.add_argument('--mps-high-watermark', type=float, default=None, metavar='RATIO',
                        help=f'PYTORCH_MPS_HIGH_WATERMARK_RATIO; only 0 < RATIO <= {MPS_HIGH_DEFAULT} (stricter than '
                             'the default) is accepted')
        sp.add_argument('--allow-zero-low-watermark', action='store_true',
                        help='accept --mps-low-watermark 0 (disables the low-watermark pressure check)')
        sp.add_argument('--latency-repeats', type=nonneg_int, default=0, metavar='K',
                        help='after the memory runs, time K forwards without hooks (0 = off)')

    pr = sub.add_parser('profile', help='one configuration in this process')
    pr.add_argument('--config', choices=TRUNKS, default='T22')
    pr.add_argument('--out', required=True)
    common(pr)
    pr.add_argument('--strips', type=int, default=8)
    pr.add_argument('--solve', choices=('dense', 'chunked'), default='dense')
    pr.add_argument('--device', default='auto')
    pr.add_argument('--dtype', choices=tuple(DTYPES), default='float32')
    pr.add_argument('--repeats', type=int, default=2)
    pr.add_argument('--depth', type=int, default=2, help='logger phase depth (1 = top-level modules only)')
    pr.add_argument('--no-sync', dest='sync', action='store_false')
    pr.add_argument('--no-sample-all', dest='sample_all', action='store_false',
                    help='sample only at phase boundaries (fewer samples, coarser maxima)')
    pr.add_argument('--input-hw', type=int, nargs=2, default=None, help='image H W (default 16 x token grid)')
    pr.add_argument('--mode', choices=('U', 'K'), default='U')
    pr.add_argument('--preset', choices=('full', 'tiny'), default='full')
    pr.add_argument('--up-kernel', type=int, default=1)
    pr.add_argument('--no-antialias', dest='antialias', action='store_false')
    pr.add_argument('--drop', default=None, help='T22 dropped blocks, e.g. 21,22 (placeholder default)')
    pr.add_argument('--flops', action='store_true')
    pr.add_argument('--seed', type=int, default=0)
    pr.add_argument('--tag', default=None)
    pr.add_argument('--scratch', default=str(SCRATCH), help="scratch root for HF_HOME/TORCH_HOME/TMPDIR, or 'none'")
    pr.add_argument('--allow-mps-fallback', action='store_true',
                    help='run on MPS even with PYTORCH_ENABLE_MPS_FALLBACK=1 (peaks then miss CPU-fallback tensors)')
    policy(pr)

    sw = sub.add_parser('sweep', help='each configuration in a fresh subprocess, sequentially')
    sw.add_argument('--out', required=True)
    sw.add_argument('--configs', default='untied24,T22,T24,F9')
    sw.add_argument('--decoders', default='dense,strips')
    sw.add_argument('--expansions', default='4,1')
    sw.add_argument('--tokens', type=int, default=1200)
    sw.add_argument('--rank', type=int, default=None)
    sw.add_argument('--strips', type=int, default=8)
    sw.add_argument('--solve', choices=('dense', 'chunked'), default='dense')
    sw.add_argument('--device', default='auto')
    sw.add_argument('--dtype', choices=tuple(DTYPES), default='float32')
    sw.add_argument('--repeats', type=int, default=2)
    sw.add_argument('--depth', type=int, default=2)
    sw.add_argument('--mode', choices=('U', 'K'), default='U')
    sw.add_argument('--preset', choices=('full', 'tiny'), default='full')
    sw.add_argument('--no-block-gamma', dest='block_gamma', action='store_false')
    sw.add_argument('--flops', action='store_true')
    sw.add_argument('--timeout', type=float, default=1800)
    sw.add_argument('--stop-on-fail', action='store_true')
    sw.add_argument('--scratch', default=str(SCRATCH))
    sw.add_argument('--allow-mps-fallback', action='store_true',
                    help='run on MPS even with PYTORCH_ENABLE_MPS_FALLBACK=1 (peaks then miss CPU-fallback tensors)')
    policy(sw)
    sw.add_argument('--teacher', choices=tuple(TEACHER_ATTENTION), default=None,
                    help='also profile this teacher first, under the same tokens/device/repeats/allocator policy, and '
                         'add student/teacher ratios to every row (full preset, float32 only)')

    te = sub.add_parser('teacher', help='same logger on the frozen MoGe-2 teacher (reads the local checkpoint)')
    te.add_argument('--model', choices=('moge2_vitl', 'moge2_vitb'), default='moge2_vitl')
    te.add_argument('--call', choices=('forward', 'infer'), default='forward',
                    help="forward = MoGeModel.forward (matches the student forward); infer = infer(use_fp16=False)")
    te.add_argument('--out', required=True)
    te.add_argument('--tokens', type=int, default=1200)
    te.add_argument('--aspect', type=float, default=4 / 3)
    te.add_argument('--input-hw', type=int, nargs=2, default=None, help='image H W (default 16 x token grid)')
    te.add_argument('--device', default='auto')
    te.add_argument('--dtype', choices=('float32',), default='float32')
    te.add_argument('--repeats', type=int, default=2)
    te.add_argument('--depth', type=int, default=2)
    te.add_argument('--no-sync', dest='sync', action='store_false')
    te.add_argument('--no-sample-all', dest='sample_all', action='store_false')
    te.add_argument('--flops', action='store_true')
    te.add_argument('--seed', type=int, default=0)
    te.add_argument('--tag', default=None)
    te.add_argument('--scratch', default=str(SCRATCH))
    te.add_argument('--allow-mps-fallback', action='store_true',
                    help='run on MPS even with PYTORCH_ENABLE_MPS_FALLBACK=1 (peaks then miss CPU-fallback tensors)')
    policy(te)

    pa = sub.add_parser('params', help='parameter counts (and FLOPs) on the meta device; allocates nothing')
    pa.add_argument('--configs', default='untied24,T22,T24,F9')
    common(pa)
    pa.set_defaults(rank=32)
    pa.add_argument('--flops', action='store_true')
    pa.add_argument('--out', default=None)

    tb = sub.add_parser('table', help='ALG-1 accounting table over existing profile.json files (reads only)')
    tb.add_argument('--profiles', nargs='+', required=True, help='profile.json files, or folders searched recursively')
    tb.add_argument('--teacher', choices=tuple(TEACHER_ATTENTION) + ('none',), default='moge2_vitl',
                    help='teacher whose rows (same measurement protocol) give the student/teacher ratios')
    tb.add_argument('--out', required=True, help='CSV path; the full record goes to the same stem with .json')
    return p


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    args.argv = list(argv[1:])
    if args.command in ('profile', 'teacher'):
        # ALG-1: before anything touches MPS; re-executes this process if a requested allocator value is not yet in
        # its start environment (see apply_mps_policy). Without the options this returns 'not requested'.
        args.policy_applied_via = apply_mps_policy(args)
    if args.command == 'table':
        return cmd_table(args)
    if args.command == 'profile':
        return cmd_profile(args)
    if args.command == 'sweep':
        return cmd_sweep(args)
    if args.command == 'teacher':
        return cmd_teacher(args)
    return cmd_params(args)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
