"""NEXTGEN X38 student distillation trainer: a MoGe-2 (ViT-B or ViT-S) student on teacher pseudo-labels, single process or DDP (torchrun).

  python train_student.py --config configs/p3_consensus.json --workspace RUN_DIR [--set optim.lr_head=3e-5 ...] [--steps N] [--device auto|cpu|mps|cuda]
  python train_student.py --dry --workspace RUN_DIR             synthetic shards + tiny random MoGe-2, a few steps (no weights, no data)
  torchrun --standalone --nproc_per_node 4 train_student.py ...  DDP; one process per GPU (see train.sbatch)

Pipeline per photo: shard reader (`open_reader`, SHARD_FORMAT.md v1) -> targets.build_target (single/consensus/random/factorised, privileged
K labels, EXIF focal; validity gated by the teachers with their own mask) -> augment.apply (zoom view re-centred by a camera rotation as
MoGe's loader, aspect, flip, jitter; view depth and FOV exact) -> target points from depth and the view's pinhole intrinsics -> the ported
MoGe-2 objective (`moge_loss`, = research_reset/training/trainer.py::compute_loss: global, patch, edge, metric scale, mask, normal) +
w_focal * smooth|log tan(fov_pred/2) - log tan(fov_tgt/2)| (fov_pred from MoGe's focal/shift least squares, with the implicit-function
gradient through one exact Newton step).
Loss smoothing: `loss.beta` (default 0.03) is the Huber beta of the affine-invariant point terms (global, patch) and of the focal term
unless a term sets its own; MoGe's plain L1 is `--set loss.beta=0`. Reason: with L1 the gradient does not vanish when the student equals
its target (sign of rounding-level residuals), which Adam turns into full-size steps (X32b); smoothed, it vanishes (test_train.py).
Mask margin: `loss.mask_margin` (default 0) zeroes the mask BCE on pixels whose logit is already on the target's side by >= margin
(mask_bce_margin_loss): 0 = loss only on wrong-side pixels, 3 = until p >= .953 / <= .047, null = MoGe's plain BCE. The stored masks are
binary, so plain BCE has no fixed point at the teacher; margin 0 does (test_train.py). The probe logs probe/*/mask_band_share, the share
of probe pixels with |mask logit| < 3 (at step 0 = the initial model, i.e. the P2(a) teacher).
Pool: photos of the configured split with the required labels, minus the keys in each source's exclusion lists (default
<root>/manifests/excluded_after_shard.txt, written by acquire.py's late dedupe) and minus every family and site that the dev manifest
(`data.dev_manifest`, prep_dev.py) marks exclude_from_training; a configured list that is missing stops the run. Counts and sha256 of
every list go to run_info.json. Shard tar files are indexed in parallel by all ranks (shared cache in the workspace), so no rank waits in
an NCCL collective while another indexes.
Recipe: AdamW, layer-wise LR decay on the DINOv2 blocks, separate head (and optional scale-head) LR, linear warm-up then cosine,
decoupled weight decay toward the initial weights theta0 (optim.decay_to 'init': theta <- theta - lr wd (theta - theta0) before each
AdamW update, the L2-SP form of AdamW's decay; 'zero' = AdamW's own decay toward 0),
gradient clipping, skip on a non-finite gradient, EMA of all weights with a warm-up (decay_t = min(decay, (1 + t) / (10 + t)) at update t),
gradient accumulation to the effective batch, optional gradient checkpointing, bf16 autocast of the encoder on CUDA (MoGe's own
enable_mixed_precision; neck and heads fp32), fp32 elsewhere. CUDA allocator: expandable segments unless PYTORCH_CUDA_ALLOC_CONF is set
(view sizes change every step; with the default allocator a ViT-B at batch 2 ran out of memory on an 8 GB card at step 14 with 1.6 GB
reserved but unallocated, although batch 2 fits the largest view: TRAIN_SMOKE.md); the probe returns its cached memory.
Speed (TRAIN_SPEED.md, profile_step.py): loss.solver 'fast' replaces MoGe's alignment solvers and anchor weights inside its loss terms by
fastloss.py (loss values within 1e-3; 'exact' = MoGe's own); fused AdamW on CUDA; heads_precision and grad_checkpointing trade objective
fidelity or memory for speed and stay at MoGe's recipe by default; optim.freeze_blocks k freezes the encoder's input side and blocks
0..k-1 (no backward through them; off by default).
DDP: at every checkpoint the ranks compare weight checksums (event ddp_check; they must be identical).
Determinism: every random draw is a function of (seed, sample position) or (seed, step, micro-step), and global generators are re-seeded
per step and per sample; a resumed run therefore continues exactly (verified in test_train.py), and with the same effective batch the
sample order does not depend on the number of GPUs.
Checkpoints: every N steps and on stop (STOP file in the workspace, or SIGTERM): model, EMA, optimizer, scheduler, RNG, data position;
`ema_model.pt` (MoGe checkpoint format, loadable by MoGeModel.from_pretrained, marked 'ema': True) at the end. Logs: metrics.jsonl,
events.jsonl, run_info.json.
`init` may hold a glob (resolved like models.py snap(): first match in sorted order), e.g. the iLab MoGe-2 ViT-B:
$VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt; `init_sha256` (if set) must match the file.
Exit codes: 0 finished; 3 stopped early with a checkpoint (resume by rerunning the same command).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import glob
import hashlib
import io
import json
import math
import os
import random
import signal
import socket
import sys
import tarfile
import time
import warnings
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import augment  # noqa: E402
import fastloss  # noqa: E402
import targets  # noqa: E402

TEACHERS5 = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
LOSS_B = {'points': {'global': {'function': 'affine_invariant_global_loss', 'weight': 1.0, 'params': {'align_resolution': 48}},
                     'patch_4': {'function': 'affine_invariant_local_loss', 'weight': 1.0, 'params': {'level': 4, 'align_resolution': 24, 'num_patches': 16}},
                     'patch_16': {'function': 'affine_invariant_local_loss', 'weight': 1.0, 'params': {'level': 16, 'align_resolution': 12, 'num_patches': 256}},
                     'edge': {'function': 'edge_loss', 'weight': 1.0}},
          'metric_scale': {'metric_scale': {'function': 'metric_scale_loss', 'weight': 0.1}},
          'normal': {'normal_map': {'function': 'normal_map_loss', 'weight': 0.1}},
          'mask': {'mask': {'function': 'mask_bce_loss', 'weight': 0.1}}}
LOSS_C = {'points': {k: LOSS_B['points'][k] for k in ('global', 'patch_4')}, 'metric_scale': LOSS_B['metric_scale'], 'mask': LOSS_B['mask']}
DEFAULTS = {
    'init': None,                 # MoGe-2 checkpoint (model.pt with model_config; a glob is resolved); 'tiny' = random tiny MoGe-2 for tests
    'init_sha256': None,          # if set: the init file must have this sha256
    'third_party': None,          # dir holding moge_pinned/ and utils3d_moge_pinned/ (else $NG_THIRD_PARTY, $VO/code/third_party, research_reset/third_party)
    'seed': 0,
    'steps': 2000,
    'batch_per_gpu': 4,
    'effective_batch': 32,        # accumulation = ceil(effective_batch / (world * batch_per_gpu))
    'device': 'auto',
    'precision': 'bf16',          # CUDA only (encoder autocast); fp32 on CPU/MPS
    'heads_precision': 'fp32',    # CUDA + bf16 only: neck and heads in fp32 (MoGe-2's own recipe) or 'bf16' (faster; TRAIN_SPEED.md)
    'tf32_matmul': False,
    'grad_checkpointing': True,   # True = MoGe's (encoder, neck, heads); 'encoder' or 'heads' (= neck + heads) only; False = none
    # target: see targets.py. focal_from 'U' keeps the EXIF focal out of a privileged arm's focal target; mask_teachers = extra teachers
    # whose own masks gate validity (needed by single:<teacher without own mask>)
    # online_teacher: the frozen initial model's own outputs on each training view replace the stored targets (online_targets; P2(a))
    'target': {'mode': 'consensus', 'teachers': TEACHERS5, 'k': 2, 'privileged': False, 'use_exif': False, 'min_common': 64, 'focal_from': 'U',
               'mask_teachers': [], 'online_teacher': False},
    # data: sources [{name, root, kind pseudo|gt, weight, [teacher], [max_photos], [exclude_keys], [family, part], [shards [first, last]]}];
    # shards keeps only photos of image shards first..last (inclusive; e.g. the web shards, not X38a's C1 shards); exclude_keys defaults to
    # ['{root}/manifests/excluded_after_shard.txt'] for pseudo sources and [] for gt sources ({root} = the source root). dev_manifest is
    # required (prep_dev.py output). require_exif keeps photos with fov_x_exif only; pool_teachers_k = teachers whose K label is required.
    'data': {'sources': [], 'pool_teachers': TEACHERS5, 'pool_teachers_k': [], 'require_exif': False, 'max_photos': None, 'split': 'train',
             'dev_manifest': None, 'num_workers': 4, 'normals': True, 'block': 1000, 'index_wait_s': 21600},
    'augment': dict(augment.DEFAULTS),
    'loss': {'pseudo': LOSS_B, 'gt': LOSS_C, 'focal': {'weight': 0.1, 'beta': None}, 'beta': 0.03, 'mask_margin': 0.0, 'solver': 'fast'},
    'optim': {'lr_head': 5e-5, 'lr_encoder': 1e-5, 'layer_decay': 0.85, 'lr_scale_head': None, 'weight_decay': 0.01, 'betas': [0.9, 0.999],
              'eps': 1e-8, 'warmup': 200, 'min_lr_ratio': 0.1, 'clip': 1.0, 'freeze': ['encoder.backbone.mask_token'],
              'fused': None,              # fused AdamW kernel: None = on CUDA (same update; one kernel instead of foreach launches)
              'decay_to': 'init',         # decoupled weight decay toward the initial weights (L2-SP form) or 'zero' (plain AdamW)
              'init_dtype': 'fp32',       # dtype of the stored initial weights for decay_to 'init' (fp32 or bf16)
              'freeze_blocks': 0},        # k > 0: patch/position embeddings and DINOv2 blocks 0..k-1 frozen, no backward through them
    'ema': {'decay': 0.999, 'warmup': True},
    'checkpoint_every': 500,
    'keep_checkpoints': 2,
    'log_every': 1,
    'probe': {'n': 16, 'every': 100, 'tokens': 2500, 'area': 300000},
}
LOG = {'rank': 0}
SKIP = 'skip'                 # label type of a sample with weight 0 (online_targets)
SUMMED = ('substituted', 'skipped', 'n_views', 'n_fallback', 'n_mismatch', 'n_rejected_stretch')       # summed over ranks, else mean / max
# MoGe's fp32 output projection opens a float32 autocast region, which CPU autocast reports as unsupported on every call (harmless)
warnings.filterwarnings('ignore', message='In CPU autocast, but the target dtype is not supported')


def small_grids(loss_cfg: dict) -> dict:
    """A loss config with coarse alignment grids: same terms and weights, for CPU tests and --dry (MoGe's exact L1 alignment costs ~2 s
    per sample on one CPU thread at align_resolution 48)."""
    cfg = copy.deepcopy(loss_cfg)
    for t, sec in cfg.items():
        for spec in (sec.get('points', {}).values() if isinstance(sec, dict) else ()):
            p = spec.get('params', {})
            if spec['function'] == 'affine_invariant_global_loss':
                p['align_resolution'] = 16
            elif spec['function'] == 'affine_invariant_local_loss':
                p.update(align_resolution={4: 8, 16: 4}.get(p.get('level'), 4), num_patches={4: 4, 16: 16}.get(p.get('level'), 16))
    return cfg


def small_loss() -> dict:
    return small_grids(DEFAULTS['loss'])


SMOOTHED = ('affine_invariant_global_loss', 'affine_invariant_local_loss')


def resolve_loss(loss_cfg: dict) -> dict:
    """{label type: terms, 'focal': {weight, beta}} with the programme beta (loss.beta) filled into every affine-invariant point term and
    the focal term that does not set its own, and MoGe's mask BCE replaced by mask_bce_margin_loss unless loss.mask_margin is null."""
    beta = float(loss_cfg.get('beta') or 0.0)
    margin = loss_cfg.get('mask_margin')
    out = {}
    for k, sec in loss_cfg.items():
        if k in ('beta', 'mask_margin', 'solver'):
            continue
        sec = copy.deepcopy(sec)
        if k == 'focal':
            sec['beta'] = beta if sec.get('beta') is None else float(sec['beta'])
        else:
            for spec in sec.get('points', {}).values():
                if spec['function'] in SMOOTHED and spec.get('params', {}).get('beta') is None:
                    spec.setdefault('params', {})['beta'] = beta
            for spec in sec.get('mask', {}).values():
                if spec['function'] == 'mask_bce_loss' and margin is not None:
                    spec['function'], spec['params'] = 'mask_bce_margin_loss', {**spec.get('params', {}), 'margin': float(margin)}
        out[k] = sec
    return out


# ------------------------------------------------------------------------------------------------ config
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read_config(path: Path) -> dict:
    c = json.loads(Path(path).read_text())
    parent = c.pop('inherit', None)
    return deep_merge(_read_config(Path(path).parent / parent), c) if parent else c


def apply_set(cfg: dict, s: str) -> dict:
    """'a.b.c=<json or string>' -> cfg with that leaf replaced."""
    key, _, val = s.partition('=')
    try:
        val = json.loads(val)
    except json.JSONDecodeError:
        pass
    cfg = copy.deepcopy(cfg)
    node = cfg
    *head, last = key.split('.')
    for h in head:
        node = node.setdefault(h, {})
    node[last] = val
    return cfg


def load_config(path: Optional[str], sets=()) -> dict:
    cfg = deep_merge(DEFAULTS, _read_config(Path(path))) if path else copy.deepcopy(DEFAULTS)
    for s in sets:
        cfg = apply_set(cfg, s)
    return cfg


def config_hash(cfg: dict) -> str:
    keep = {k: v for k, v in cfg.items() if k not in ('device', 'checkpoint_every', 'keep_checkpoints', 'log_every') and not k.startswith('_')}
    keep['data'] = {k: v for k, v in cfg['data'].items() if k != 'num_workers'}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def code_digest() -> Dict[str, str]:
    out = {}
    for name in ('train_student.py', 'targets.py', 'augment.py', 'fastloss.py'):
        out[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()[:16]
    import moge.train.losses as L
    import moge.model.v2 as V
    for m in (L, V):
        out[m.__name__] = hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:16]
    return out


def expand(p) -> str:
    return os.path.expandvars(os.path.expanduser(str(p)))


# ------------------------------------------------------------------------------------------------ third-party MoGe
def add_third_party(path: Optional[str] = None) -> Path:
    """Put the pinned MoGe and utils3d sources on sys.path (Mac: research_reset/third_party; iLab: $VO/code/third_party)."""
    cands = [path, os.environ.get('NG_THIRD_PARTY'), HERE.parents[1] / 'third_party', HERE.parents[2] / 'research_reset' / 'third_party']
    if os.environ.get('VO'):
        cands.insert(2, Path(os.environ['VO']) / 'code' / 'third_party')
    for c in cands:
        if c and (Path(expand(c)) / 'moge_pinned' / 'moge').is_dir():
            root = Path(expand(c))
            for sub in ('utils3d_moge_pinned', 'moge_pinned'):
                if (root / sub).is_dir() and str(root / sub) not in sys.path:
                    sys.path.insert(0, str(root / sub))
            return root
    raise FileNotFoundError(f'no moge_pinned under any of {cands}')


def cuda_setup(cfg: dict) -> None:
    """As research_reset/training/trainer.py::cuda_setup (upstream train_moge12.py flags)."""
    torch._dynamo.config.disable = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('tf32_matmul', False))


# ------------------------------------------------------------------------------------------------ model
def set_checkpointing(model, which) -> None:
    """Gradient checkpointing: True / 'all' = MoGe's enable_gradient_checkpointing (encoder, neck, heads); 'encoder'; 'heads' (neck and
    heads); False / None = none. Values are unchanged either way; memory and recomputation differ."""
    if which in (True, 'all'):
        model.enable_gradient_checkpointing()
        return
    if not which:
        return
    if which == 'encoder':
        model.encoder.enable_gradient_checkpointing()
    elif which == 'heads':
        for name in ('neck', 'points_head', 'normal_head', 'mask_head'):
            if hasattr(model, name):
                getattr(model, name).enable_gradient_checkpointing()
    else:
        raise ValueError(f'grad_checkpointing {which!r}: true, false, encoder or heads')


def set_mixed_precision(model, heads: str = 'fp32') -> None:
    """MoGe's enable_mixed_precision (encoder bf16, neck and heads fp32); heads='bf16' also runs the neck and the three dense heads in bf16
    autocast (the scale head stays fp32, and MoGe's fp32 output projections of the points and normal heads stay fp32)."""
    model.enable_mixed_precision(torch.bfloat16)
    if heads == 'fp32':
        return
    if heads != 'bf16':
        raise ValueError(f'heads_precision {heads!r}: fp32 or bf16')
    from moge.model.utils import wrap_module_with_autocast
    for h in model._autocast_handles:
        h.remove()
    mods = [(model.encoder, torch.bfloat16)] + [(getattr(model, n), torch.bfloat16) for n in ('neck', 'points_head', 'normal_head', 'mask_head') if hasattr(model, n)]
    mods += [(model.scale_head, torch.float32)] if hasattr(model, 'scale_head') else []
    model._autocast_handles = [wrap_module_with_autocast(m, device_type='cuda', dtype=d) for m, d in mods]


TINY_CONFIG = {
    'encoder': {'backbone': 'dinov2_vittiny14', 'intermediate_layers': [0, 1, 2, 3], 'dim_out': 32},
    'neck': {'dim_in': [34, 2, 2, 2, 2], 'dim_out': None, 'dim_res_blocks': [32, 16, 16, 8, 8], 'num_res_blocks': [0, 1, 1, 1, 0],
             'res_block_in_norm': 'none', 'res_block_hidden_norm': 'none', 'resamplers': ['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear']},
    'scale_head': {'dims': [32, 32, 1]}, 'remap_output': 'exp', 'num_tokens_range': [1200, 3600]}
for _h, _c in (('points_head', 3), ('normal_head', 3), ('mask_head', 1)):
    TINY_CONFIG[_h] = {'dim_in': [32, 16, 16, 8, 8], 'dim_out': [None, None, None, None, _c], 'dim_res_blocks': [32, 16, 16, 8, 8], 'num_res_blocks': [0, 1, 1, 1, 0],
                       'res_block_in_norm': 'none', 'res_block_hidden_norm': 'none', 'resamplers': ['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear']}


def _register_tiny_backbone() -> None:
    import moge.model.modules.dinov2.hub.backbones as hb
    from moge.model.modules.dinov2.models import vision_transformer as vits

    def dinov2_vittiny14(pretrained: bool = False, **kw):
        return vits.DinoVisionTransformer(img_size=224, patch_size=14, embed_dim=32, depth=4, num_heads=2, mlp_ratio=2, init_values=1.0, block_chunks=0)
    hb.dinov2_vittiny14 = dinov2_vittiny14


def resolve_init(init, want_sha256: Optional[str] = None):
    """(path, sha256) of the init checkpoint; ('tiny', None) for the test model. Environment variables are expanded; a glob takes the
    first match in sorted order, as models.py snap() (iLab ViT-B: $VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt)."""
    if init == 'tiny':
        return 'tiny', None
    if not init:
        raise ValueError('init is not set (MoGe-2 student checkpoint)')
    p = expand(init)
    if any(c in p for c in '*?['):
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f'init {init} -> {p}: no match')
        p = hits[0]
    if not os.path.isfile(p):
        raise FileNotFoundError(f'init {init} -> {p}: no such file (is the variable set?)')
    sha = sha256_file(p)
    if want_sha256 and sha != want_sha256:
        raise RuntimeError(f'init {p}: sha256 {sha[:16]}... differs from init_sha256 {want_sha256[:16]}...')
    return p, sha


def load_student(init, seed: int = 0):
    """(MoGe-2 model on CPU, model_config). `init` = checkpoint path (strict, weights_only) or 'tiny'."""
    from moge.model.v2 import MoGeModel
    if init == 'tiny':
        # Test fixture: random tiny MoGe-2 (4 blocks, width 32). A random points head may map the uv input to x/z of either sign;
        # a negative recovered focal makes MoGe's scale alignment invalid (loss 0), so the x,y outputs are negated if needed.
        from moge.utils.geometry_torch import recover_focal_shift
        _register_tiny_backbone()
        torch.manual_seed(seed)
        model = MoGeModel(**copy.deepcopy(TINY_CONFIG))
        with torch.no_grad():
            out = model(torch.rand(1, 3, 48, 64, generator=torch.Generator().manual_seed(seed)), num_tokens=30)
            if float(recover_focal_shift(out['points'], out['mask'] > -1)[0]) < 0:
                last = model.points_head.output_blocks[-1]
                last.weight[:2].neg_(); last.bias[:2].neg_()
        return model, copy.deepcopy(TINY_CONFIG)
    blob = torch.load(expand(init), map_location='cpu', weights_only=True)
    if blob['model_config']['encoder']['backbone'] == 'dinov2_vittiny14':
        _register_tiny_backbone()
    model = MoGeModel(**blob['model_config'])
    model.load_state_dict(blob['model'], strict=True)
    if not hasattr(model, 'scale_head'):
        raise ValueError('student must be a MoGe-2 model with a metric scale head')
    return model, blob['model_config']


def param_groups(model, o: dict) -> List[dict]:
    """AdamW groups. DINOv2 block i (0-based, depth D) gets lr_encoder * layer_decay^(D-1-i); the final norm the top block's LR;
    patch/pos/cls embeddings lr_encoder * layer_decay^D. Everything else (output projections, neck, heads) lr_head; scale head
    lr_scale_head when set. No weight decay on 1-D tensors and embeddings."""
    bb = model.encoder.backbone
    D = int(getattr(bb, 'n_blocks', len(bb.blocks)))
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith('encoder.backbone.'):
            parts = n.split('.')[2:]
            if parts[0] == 'blocks':
                chunked = len(parts) > 2 and parts[2].isdigit()       # blocks.<chunk>.<i>. when block_chunks > 0
                lid = int(parts[2] if chunked else parts[1]) + 1
            elif parts[0] == 'norm':
                lid = D
            else:
                lid = 0
            lr, g = o['lr_encoder'] * o['layer_decay'] ** (D - lid), f'enc{lid:02d}'
        elif n.startswith('scale_head.') and o.get('lr_scale_head'):
            lr, g = o['lr_scale_head'], 'scale_head'
        else:
            lr, g = o['lr_head'], 'head'
        decay = p.ndim >= 2 and not any(s in n for s in ('pos_embed', 'cls_token', 'register_tokens', 'mask_token'))
        name = g if decay else g + '_nd'
        groups.setdefault(name, {'name': name, 'params': [], 'lr': lr, 'weight_decay': o['weight_decay'] if decay else 0.0})['params'].append(p)
    return [groups[k] for k in sorted(groups)]


def bottom_block_patterns(model, k: int) -> List[str]:
    """optim.freeze_blocks = k: name patterns of the DINOv2 input side (patch embedding, cls / register / mask tokens, position embedding)
    and blocks 0..k-1. With these frozen nothing before block k requires a gradient, so autograd records no graph there (no backward,
    no activations kept, no recomputation under checkpointing); their features still feed the neck when they are intermediate layers."""
    if k <= 0:
        return []
    bb = model.encoder.backbone
    D = int(getattr(bb, 'n_blocks', len(bb.blocks)))
    if k >= D:
        raise ValueError(f'optim.freeze_blocks {k} >= the encoder depth {D}')
    out = [f'encoder.backbone.{n}*' for n in ('patch_embed.', 'cls_token', 'register_tokens', 'mask_token', 'pos_embed')]
    for n, _ in bb.named_parameters():
        parts = n.split('.')
        if parts[0] == 'blocks':
            chunked = len(parts) > 2 and parts[2].isdigit()
            if int(parts[2] if chunked else parts[1]) < k:
                out.append(f'encoder.backbone.{n}')
    return out


class DecayToInit:
    """optim.decay_to 'init': decoupled weight decay toward the initial weights theta0, theta <- theta - lr wd (theta - theta0), applied to
    the groups that AdamW would decay (their weight_decay is moved here and set to 0 for AdamW), with the group's current lr, right
    before AdamW's update (where AdamW applies its own decay). theta0 is copied when the trainer is built, before any resume, so a
    resumed run decays toward the same weights. At theta = theta0 the step is exactly 0 (lerp), so a run whose gradients are 0 stays
    bit for bit at its start (the P2(a) fixed point; plain decay toward 0 moves it). init_dtype bf16 halves the memory: the pull is
    then toward theta0 rounded to bf16, a difference of lr wd 2^-8 |theta| per step, below fp32 resolution while lr wd < 2^-16."""

    def __init__(self, groups: List[dict], dtype: str = 'fp32'):
        dt = {'fp32': torch.float32, 'bf16': torch.bfloat16}[dtype]
        self.sets = []
        for i, g in enumerate(groups):
            wd = float(g.get('weight_decay', 0.0))
            g['weight_decay'], g['decay_to_init'] = 0.0, wd
            if wd:
                self.sets.append((i, list(g['params']), [p.detach().to(dt, copy=True) for p in g['params']]))

    @torch.no_grad()
    def step(self, groups: List[dict]) -> None:
        """groups = the optimizer's current param_groups (Optimizer.load_state_dict replaces the group dicts on resume; the scheduler
        sets the lr in the current ones)."""
        for i, ps, anchors in self.sets:
            g = groups[i]
            f = float(g['lr']) * float(g['decay_to_init'])
            if not f:
                continue
            if anchors[0].dtype == ps[0].dtype:
                torch._foreach_lerp_(ps, anchors, f)
            else:
                for p, a in zip(ps, anchors):
                    p.lerp_(a.to(p.dtype), f)

    def bytes(self) -> int:
        return sum(a.numel() * a.element_size() for _, _, aa in self.sets for a in aa)


def lr_factor(step: int, steps: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, steps - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))


class EMA:
    """fp32 exponential moving average of every floating tensor of the model (parameters and buffers).
    Update t (0-based) uses decay_t = min(decay, (1 + t) / (10 + t)) with warm-up (timm/MoGe style), else decay. The weight of the initial
    model in the average is init_share = prod_t decay_t (logged): with warm-up 1.1e-5 after 10 updates; without, 0.999^2000 = 0.135."""

    def __init__(self, model, decay: float, warmup: bool = True):
        self.decay, self.warmup, self.updates, self.init_share = float(decay), bool(warmup), 0, 1.0
        self.names = [n for n, t in model.state_dict().items() if t.dtype.is_floating_point]
        self.shadow = {n: t.detach().clone().float() for n, t in model.state_dict().items()}

    def rate(self) -> float:
        return min(self.decay, (1 + self.updates) / (10 + self.updates)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model) -> None:
        d = self.rate()
        sd = model.state_dict()
        torch._foreach_lerp_([self.shadow[n] for n in self.names], [sd[n].float() for n in self.names], 1 - d)
        self.updates += 1
        self.init_share *= d

    def state_dict(self) -> dict:
        return {'decay': self.decay, 'warmup': self.warmup, 'updates': self.updates, 'init_share': self.init_share, 'shadow': self.shadow}

    def load_state_dict(self, st: dict) -> None:
        for n, t in st['shadow'].items():
            self.shadow[n].copy_(t)
        self.updates, self.init_share = int(st['updates']), float(st['init_share'])


# ------------------------------------------------------------------------------------------------ objective
def moge_loss(output: Dict[str, torch.Tensor], batch: dict, loss_cfg: dict, device, seeds=None):
    """Port of research_reset/training/trainer.py::compute_loss (itself a faithful port of upstream train_moge12.py's loss dispatch),
    without its research hook. `seeds` (one per sample) re-seed torch before each sample's terms, so the random patch draws of the
    local loss depend on the sample, not on how samples are split over micro-batches and GPUs (None = upstream behaviour)."""
    import utils3d_moge as utils3d
    from moge.train.losses import (affine_invariant_global_loss, affine_invariant_local_loss, edge_loss, mask_bce_loss, mask_l2_loss,
                                   metric_scale_loss, normal_loss, normal_map_loss)
    from moge.utils.tools import flatten_nested_dict
    gt_depth, gt_normal, gt_intr = batch['depth'], batch['normal'], batch['intrinsics']
    gt_points_raw = batch['points'] if batch.get('points') is not None else utils3d.pt.depth_map_to_point_map(gt_depth, intrinsics=gt_intr)
    gt_points_mask = torch.isfinite(gt_points_raw).all(dim=-1)
    gt_points = torch.where(gt_points_mask[..., None], gt_points_raw, 1)
    gt_focal = 1 / (1 / gt_intr[..., 0, 0] ** 2 + 1 / gt_intr[..., 1, 1] ** 2) ** 0.5
    pred_points, pred_mask, pred_normal, pred_scale = (output.get(k) for k in ('points', 'mask', 'normal', 'metric_scale'))
    logs: Dict[str, float] = {}
    losses, terms = [], []
    for i in range(gt_depth.shape[0]):
        if seeds is not None:
            torch.manual_seed(int(seeds[i]))
        gt_metric_scale = None
        ld, wd = {}, {}
        if batch['label_type'][i] == SKIP:                       # weight 0 (online_targets: the teacher gave no usable target)
            losses.append(torch.zeros((), device=device))
            continue
        lc = loss_cfg[batch['label_type'][i]]
        for name, spec in lc.get('points', {}).items():
            wd[name] = spec['weight']; fn = spec['function']; params = spec.get('params', {})
            if fn == 'affine_invariant_global_loss':
                ld[name], _, gt_metric_scale, _ = affine_invariant_global_loss(pred_points[i], gt_points[i], gt_points_mask[i], **params)
                gt_metric_scale = gt_metric_scale.detach()
                if batch.get('metric_scale_factor') is not None:       # gt points in model units (online_targets): x metres per unit
                    gt_metric_scale = gt_metric_scale * batch['metric_scale_factor'][i]
            elif fn == 'affine_invariant_local_loss':
                ld[name], _ = affine_invariant_local_loss(pred_points[i], gt_points[i], gt_points_mask[i], gt_focal[i], gt_metric_scale, **params)
            elif fn == 'normal_loss':
                ld[name], _ = normal_loss(pred_points[i], gt_points_raw[i])
            elif fn == 'edge_loss':
                ld[name], _ = edge_loss(pred_points[i], gt_points[i], gt_points_mask[i])
            else:
                raise ValueError(fn)
        for name, spec in lc.get('normal', {}).items():
            wd[name] = spec['weight']
            ld[name], _ = normal_map_loss(pred_normal[i], gt_normal[i], **spec.get('params', {}))
        for name, spec in lc.get('mask', {}).items():
            wd[name] = spec['weight']
            fn = {'mask_bce_loss': mask_bce_loss, 'mask_l2_loss': mask_l2_loss, 'mask_bce_margin_loss': mask_bce_margin_loss}[spec['function']]
            ld[name], _ = fn(pred_mask[i], batch['depth_mask_fin'][i], batch['depth_mask_inf'][i], **spec.get('params', {}))
        for name, spec in lc.get('metric_scale', {}).items():
            wd[name] = spec['weight']
            if bool(batch['is_metric'][i]) and pred_scale is not None and gt_metric_scale is not None:
                ld[name], _ = metric_scale_loss(pred_scale[i], gt_metric_scale, **spec.get('params', {}))
        wd = {'.'.join(k): v for k, v in flatten_nested_dict(wd).items()}
        ld = {'.'.join(k): v for k, v in flatten_nested_dict(ld).items()}
        losses.append(sum([wd[k] * ld[k] for k in ld], start=torch.tensor(0.0, device=device)))
        terms += [(k, v.detach().float().mean()) for k, v in ld.items()]
    if terms:                                                   # one device-to-host copy for all logged values (was one per term)
        for (k, _), v in zip(terms, torch.stack([v for _, v in terms]).tolist()):
            logs[f'loss/{k}'] = logs.get(f'loss/{k}', 0.0) + v / gt_depth.shape[0]
    return sum(losses) / len(losses), logs


def mask_bce_margin_loss(pred_mask_prob: torch.Tensor, gt_mask_pos: torch.Tensor, gt_mask_neg: torch.Tensor, margin: float = 3.0):
    """MoGe's mask BCE (moge/train/losses.py mask_bce_loss) with a margin on the logit: a pixel adds nothing once its logit is on the
    target's side by >= margin (p >= sigmoid(margin) = .953 for positives, p <= .047 for negatives at margin 3), the usual BCE otherwise.
    The stored mask is binary, so plain BCE keeps pushing probabilities toward 0/1 and has no fixed point at a confident teacher."""
    hi = 1.0 / (1.0 + math.exp(-float(margin)))
    done = (gt_mask_pos & (pred_mask_prob >= hi)) | (gt_mask_neg & (pred_mask_prob <= 1.0 - hi))
    bce = F.binary_cross_entropy(pred_mask_prob, gt_mask_pos.float(), reduction='none')
    return (((gt_mask_pos | gt_mask_neg) & ~done) * bce).mean(dim=(-2, -1)), {}


def predicted_log_tan_half_fov(points: torch.Tensor, mask: torch.Tensor, size=(64, 64)):
    """log tan(fov_x/2) of MoGe point maps (B,H,W,3) and a validity flag (B,). MoGe's focal f (relative to the half diagonal) and
    shift t minimise E = sum_p |f xy_p/(z_p+t) - uv_p|^2 on a 64x64 nearest-downsampled map; MoGe's own solver gives (f0, t0)
    without gradient; one exact Newton step (f0, t0) - H^-1 g computed in torch keeps the value and carries the implicit-function
    gradient d(f*, t*)/d points = -H^-1 dg/d points. tan(fov_x/2) = span_x / f with span_x = a / sqrt(1 + a^2), a = W/H."""
    from moge.utils.geometry_torch import normalized_view_plane_uv, recover_focal_shift
    B, H, W, _ = points.shape
    p = points if points.dtype == torch.float64 else points.float()
    f0, t0 = recover_focal_shift(p.detach(), mask, downsample_size=size)
    uv = normalized_view_plane_uv(W, H, dtype=p.dtype, device=p.device)
    pl = F.interpolate(p.permute(0, 3, 1, 2), size, mode='nearest').permute(0, 2, 3, 1)
    uvl = F.interpolate(uv.permute(2, 0, 1)[None], size, mode='nearest')[0].permute(1, 2, 0)[None]
    ml = F.interpolate(mask.float()[:, None], size, mode='nearest')[:, 0] > 0
    ml = ml & torch.isfinite(pl).all(-1)
    xy0 = torch.where(ml[..., None], pl[..., :2], torch.zeros_like(pl[..., :2]))
    z0 = torch.where(ml, pl[..., 2], torch.ones_like(pl[..., 2]))
    s = lambda w, x: (w * x).sum(dim=(-2, -1))  # noqa: E731

    def newton(f, t, xy, z):
        """One Newton step on E(f, t) per sample; returns (f + df, t + dt, finite & positive-definite)."""
        d = z + t[:, None, None]
        ok = ml & (d > 1e-6)
        w = ok.to(p.dtype)
        d = torch.where(ok, d, torch.ones_like(d))
        q = xy / d[..., None]
        fe = f[:, None, None, None]
        r = fe * q - uvl
        pt = -q / d[..., None]
        g_f, g_t = s(w, (r * q).sum(-1)), s(w, (r * fe * pt).sum(-1))
        h_ff = s(w, (q * q).sum(-1))
        h_ft = s(w, (fe * pt * q).sum(-1) + (r * pt).sum(-1))
        h_tt = s(w, (fe ** 2 * pt * pt).sum(-1) + (r * fe * 2 * q / d[..., None] ** 2).sum(-1))
        det = h_ff * h_tt - h_ft ** 2
        good = (det > 1e-20) & (h_ff > 0) & (ok.sum(dim=(-2, -1)) >= 16)
        det = torch.where(good, det, torch.ones_like(det))
        df, dt = -(h_tt * g_f - h_ft * g_t) / det, -(h_ff * g_t - h_ft * g_f) / det
        good = good & torch.isfinite(df) & torch.isfinite(dt) & (df.abs() < 0.25 * f.abs())
        return torch.where(good, f + df, f), torch.where(good, t + dt, t), good, ok, q, w

    f, t = f0.to(p).detach(), t0.to(p).detach()
    with torch.no_grad():                                    # converge from MoGe's solve (ftol 1e-3) so that the gradient is the implicit one
        for _ in range(4):
            f, t, _, _, _, _ = newton(f, t, xy0.detach(), z0.detach())
    f_star, _, good, ok, q, w = newton(f, t, xy0, z0)
    f_vp = s(w, (q * uvl).sum(-1)) / s(w, (q * q).sum(-1)).clamp_min(1e-20)      # fallback: optimal f at fixed t (partial gradient)
    f_star = torch.where(good & (f_star > 0), f_star, f_vp)
    valid = (ok.sum(dim=(-2, -1)) >= 16) & (f_star > 0) & torch.isfinite(f_star)
    a = W / H
    span_x = a / math.sqrt(1 + a * a)
    return math.log(span_x) - torch.log(torch.where(valid, f_star, torch.ones_like(f_star))), valid


def objective(output: dict, batch: dict, loss_cfg: dict, device):
    """Total loss and logs: MoGe-2 terms per label type + focal term; plus a zero-weighted touch of every output so that every
    head receives a (zero) gradient on every micro-step whatever the label types (keeps DDP reductions complete). `loss_cfg` is the
    config's loss section (resolve_loss applies loss.beta)."""
    solver = loss_cfg.get('solver', 'exact')
    loss_cfg = resolve_loss(loss_cfg)
    with fastloss.solvers(solver):
        loss, logs = moge_loss(output, batch, {k: v for k, v in loss_cfg.items() if k != 'focal'}, device, seeds=batch.get('loss_seed'))
    w = float(loss_cfg.get('focal', {}).get('weight', 0.0))
    if w:
        from moge.train.losses import _smooth
        lt, ok = predicted_log_tan_half_fov(output['points'], batch['depth_mask_fin'])
        ok = ok & torch.tensor([x != SKIP for x in batch['label_type']], device=ok.device)
        tgt = batch['log_tan_half_fov'].to(lt) if batch.get('log_tan_half_fov') is not None else torch.log(torch.tan(torch.deg2rad(batch['fov_x'].to(lt)) / 2))
        err = torch.where(ok, _smooth((lt - tgt).abs(), float(loss_cfg['focal']['beta'])), torch.zeros_like(lt))
        loss = loss + w * err.mean()
        logs['loss/focal'], logs['focal/valid'] = torch.stack([err.detach().mean(), ok.float().mean()]).tolist()
    loss = loss + 0.0 * sum(v.float().mean() for v in output.values() if torch.is_tensor(v))
    return loss, logs


@torch.no_grad()
def online_targets(t: dict, batch: dict, min_valid: int = 64):
    """target.online_teacher: the targets of a micro-batch from the frozen initial model's outputs t (float32, loss device) on the same
    views, through the same forward as the student (tokens, precision). Ground-truth points = the teacher's own point map (MoGe's affine
    units) where its mask > 0.5, NaN elsewhere; metric_scale_factor = its metric scale (moge_loss multiplies the global alignment scale
    by it, so the scale target is the teacher's metric scale); mask positives = mask > 0.5, negatives = the rest; normals = its normal
    head (where unit length); focal target = predicted_log_tan_half_fov of its points (the student's own focal estimator); intrinsics from that focal (patch
    radii; the stored focal where the teacher's is not recoverable). At the start of training the student's outputs equal t bit for bit,
    so every alignment returns scale 1 and shift 0 exactly, every residual is 0 and the objective sits exactly at its minimum: P2(a)'s
    fixed point (TRAIN_SPEED.md). A sample that is not a pseudo-label sample (ground truth) keeps its stored target. A pseudo-label sample
    whose teacher mask has fewer than min_valid pixels gets weight 0 (label type SKIP: no loss term, no focal term), never its stored
    label: the stored label differs from the teacher's output on the view (0.05-0.14 in log depth), so it would move the student off the
    fixed point (lead, P2 review F1, 2026-12-29).
    Returns (batch with the targets replaced, number of samples that kept their stored target, number given weight 0)."""
    import utils3d_moge as utils3d
    pts = t['points'].float()
    B, H, W, _ = pts.shape
    fin = t['mask'].float() > 0.5
    lt, ok = predicted_log_tan_half_fov(pts, fin)
    pseudo = torch.tensor([k == 'pseudo' for k in batch['label_type']], device=pts.device)
    enough = fin.flatten(1).sum(1) >= min_valid
    use, skip = enough & pseudo, pseudo & ~enough
    u3, u4 = use[:, None, None], use[:, None, None, None]
    nan = torch.tensor(float('nan'), device=pts.device)
    out = dict(batch)
    out['points'] = torch.where(u4, torch.where(fin[..., None], pts, nan),
                                utils3d.pt.depth_map_to_point_map(batch['depth'], intrinsics=batch['intrinsics']))
    out['depth'] = torch.where(u3, torch.where(fin, pts[..., 2], nan), batch['depth'])
    if t.get('normal') is not None:                              # a degenerate (zero) normal has no direction to match
        nv = fin & (t['normal'].float().norm(dim=-1) > 0.5)
        out['normal'] = torch.where(u4, torch.where(nv[..., None], t['normal'].float(), nan), batch['normal'])
    out['depth_mask_fin'] = torch.where(u3, fin, batch['depth_mask_fin']) & ~skip[:, None, None]
    out['depth_mask_inf'] = torch.where(u3, ~fin, batch['depth_mask_inf']) & ~skip[:, None, None]
    out['label_type'] = [SKIP if z else k for k, z in zip(batch['label_type'], skip.tolist())]
    stored_lt = torch.log(torch.tan(torch.deg2rad(batch['fov_x'].to(pts)) / 2))
    lt = torch.where(use & ok, lt, stored_lt)        # focal not recoverable: the student's is not either (same points), its term is masked
    out['log_tan_half_fov'] = lt
    fx = 0.5 / torch.exp(lt)
    K = torch.zeros(B, 3, 3, device=pts.device)
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = fx, fx * W / H, 0.5, 0.5, 1.0
    out['intrinsics'] = torch.where(u3, K, batch['intrinsics'].to(K))
    ms = t.get('metric_scale')
    out['metric_scale_factor'] = torch.where(use, ms.float(), torch.ones_like(ms.float())) if ms is not None else None
    return out, int((~pseudo).sum()), int(skip.sum())


@torch.no_grad()
def metric_log_depth(out: dict):
    """(log metric depth (B,H,W), valid (B,H,W), log tan(fov_x/2) (B,)) as MoGe-2's infer: own focal/shift, mask > 0.5, metric scale."""
    from moge.utils.geometry_torch import recover_focal_shift
    pts = out['points'].float()
    mask = out['mask'].float() > 0.5
    focal, shift = recover_focal_shift(pts, mask)
    z = pts[..., 2] + shift[:, None, None]
    ok = mask & (z > 0)
    B, H, W, _ = pts.shape
    a = W / H
    return torch.log(out['metric_scale'].float()[:, None, None] * z.clamp_min(1e-6)), ok, math.log(a / math.sqrt(1 + a * a)) - torch.log(focal)


# ------------------------------------------------------------------------------------------------ shard reader (swappable: open_reader)
SLIM_META = ('split', 'fov_x_exif', 'source', 'family', 'part', 'scene', 'place', 'w', 'h')     # the photo fields kept in memory


def _read_done(ldir: Path) -> set:
    out = {}
    p = ldir / 'done.jsonl'
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[int(r['shard'])] = bool(r.get('complete', True))
    return {k for k, v in out.items() if v}


def list_tars(root: Path, teachers: List[str]) -> List[list]:
    """[[name, shard id, path, with_json]]: images/shard-*.tar (name 'images') and labels/<teacher>_<cam>/shard-*.tar listed complete in
    done.jsonl. Under DDP rank 0 lists and broadcasts, so every rank indexes the same files even while labelling jobs append."""
    out = [['images', int(p.stem.split('-')[1]), str(p), True] for p in sorted((root / 'images').glob('shard-*.tar'))]
    for t in teachers:
        for cam in ('U', 'K'):
            ldir = root / 'labels' / f'{t}_{cam}'
            if ldir.is_dir():
                out += [[f'{t}_{cam}', sid, str(ldir / f'shard-{sid:06d}.tar'), False] for sid in sorted(_read_done(ldir)) if (ldir / f'shard-{sid:06d}.tar').exists()]
    return out


def _cache_path(path: Path, cache: Optional[Path], with_json: bool) -> Optional[Path]:
    if cache is None:
        return None
    st = path.stat()
    return cache / (hashlib.sha1(f'{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{with_json}'.encode()).hexdigest() + '.json')


def _index_tar(path: Path, cache: Optional[Path], with_json: bool, wait_s: Optional[float] = None, run: str = '') -> dict:
    """{'members': {name: [offset, size]}, 'meta': {key: photo json}} of one tar, through the cache. wait_s: another rank builds this
    entry; poll for it (no collective is held meanwhile) and fail on that rank's error marker or after wait_s seconds."""
    cp = _cache_path(path, cache, with_json)
    if cp is not None and cp.exists():
        return json.loads(cp.read_text())
    if wait_s is not None and cp is not None:
        t0 = time.time()
        while not cp.exists():
            err = sorted(cache.glob(f'ERROR.{run}.rank*'))
            if err:
                raise RuntimeError(f'shard indexing failed on another rank: {err[0].read_text()[:500]}')
            if time.time() - t0 > wait_s:
                raise TimeoutError(f'{path}: no index from the rank that owns it after {wait_s} s')
            time.sleep(1.0)
        return json.loads(cp.read_text())
    members, meta = {}, {}
    with tarfile.open(path, 'r:') as tf:
        for m in tf:
            if not m.isfile():
                continue
            members[m.name] = [m.offset_data, m.size]
            if with_json and m.name.endswith('.json'):
                meta[m.name[:-5]] = json.loads(tf.extractfile(m).read())
    idx = {'members': members, 'meta': meta}
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(idx))
        os.replace(tmp, cp)
    return idx


class Members:
    """Members of one tar as sorted byte names and (offset, size) rows: compact, and cheap to copy into DataLoader workers."""
    __slots__ = ('names', 'offs')

    def __init__(self, members: dict):
        names = sorted(members)
        self.names = np.array([n.encode() for n in names], dtype=bytes) if names else np.zeros(0, 'S1')
        self.offs = np.array([members[n] for n in names], np.int64).reshape(-1, 2)

    def get(self, name: str):
        b = name.encode()
        i = int(np.searchsorted(self.names, b))
        if i < len(self.names) and self.names[i] == b:
            return int(self.offs[i, 0]), int(self.offs[i, 1])
        return None

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self.names)


class ShardReader:
    """Random access to one shard root ($NG layout of SHARD_FORMAT.md v1): images/shard-%06d.tar (<key>.jpg, <key>.json) and
    labels/<teacher>_<cam>/shard-%06d.tar (<key>.npz), label shards used only when listed complete in done.jsonl.
    Indexing: tar i is read by rank i % world (cached in `cache`); the others poll the cache for it. Label members are kept per shard."""

    def __init__(self, root, teachers: List[str], cache: Optional[Path] = None, rank: int = 0, world: int = 1, tars=None,
                 wait_s: float = 21600, run: str = 'local'):
        self.root = Path(expand(root))
        tars = list_tars(self.root, teachers) if tars is None else tars
        if world > 1 and cache is None:
            raise ValueError('several ranks need a shared index cache')
        self.shard, self.meta, self.img, self.lab = {}, {}, {}, {}
        try:
            for i in sorted(range(len(tars)), key=lambda i: (i % world != rank, i)):         # own share first, then the others' (cached)
                name, sid, path, with_json = tars[i]
                idx = _index_tar(Path(path), cache, with_json, None if i % world == rank else wait_s, run)
                if name == 'images':
                    self.img[sid] = Members(idx['members'])
                    for k, m in idx['meta'].items():
                        self.shard[k], self.meta[k] = sid, {f: m[f] for f in SLIM_META if f in m}
                else:
                    self.lab.setdefault(sid, {})[name] = Members(idx['members'])
        except Exception as e:
            if cache is not None and not isinstance(e, (TimeoutError,)) and 'another rank' not in str(e):
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f'ERROR.{run}.rank{rank}').write_text(f'{self.root}: {e!r}')     # run: this start's id (a stale marker is ignored)
            raise
        self._fh = {}
        self._pid = None

    def __getstate__(self):
        return {**self.__dict__, '_fh': {}, '_pid': None}      # open files stay with their process

    def labels_of(self, key: str) -> List[str]:
        return sorted(n for n, mem in self.lab.get(self.shard[key], {}).items() if f'{key}.npz' in mem)

    def _read(self, path: Path, off: int, size: int) -> bytes:
        if self._pid != os.getpid():
            self._fh, self._pid = {}, os.getpid()
        fh = self._fh.get(path)
        if fh is None:
            fh = self._fh[path] = open(path, 'rb')
        fh.seek(off)
        return fh.read(size)

    def load(self, key: str, names: List[str]) -> dict:
        from PIL import Image
        sid = self.shard[key]
        off, size = self.img[sid].get(f'{key}.jpg')
        image = np.asarray(Image.open(io.BytesIO(self._read(self.root / 'images' / f'shard-{sid:06d}.tar', off, size))).convert('RGB'))
        labels = {}
        for n in names:
            mem = self.lab.get(sid, {}).get(n)
            at = mem.get(f'{key}.npz') if mem is not None else None
            if at is None:
                continue
            with np.load(io.BytesIO(self._read(self.root / 'labels' / n / f'shard-{sid:06d}.tar', *at)), allow_pickle=False) as z:
                labels[n] = {'logd': z['logd'].astype(np.float32), 'valid': z['valid'].astype(bool), 'fov_x': float(z['fov_x'])}
                if 'own_mask' in z.files:
                    labels[n]['own_mask'] = int(z['own_mask'])
        return {'key': key, 'meta': self.meta[key], 'image': image, 'labels': labels}


def open_reader(source: dict, teachers: List[str], cache: Optional[Path], rank: int = 0, world: int = 1, share=None, wait_s: float = 21600):
    """The one place that knows the on-disk format; swap for nextgen/shards.py here if wanted. Must provide .meta {key: json},
    .labels_of(key) -> ['<teacher>_<cam>', ...] and .load(key, names) -> {'key', 'meta', 'image' HxWx3 uint8, 'labels'
    {name: {logd, valid, fov_x, own_mask}}}. `share(obj)` returns rank 0's obj on every rank (identity on one process)."""
    root = Path(expand(source['root']))
    got = (list_tars(root, teachers), f'{os.getpid()}-{time.time_ns()}') if rank == 0 else None
    tars, run = share(got) if share is not None else got
    return ShardReader(root, teachers, cache, rank, world, tars, wait_s, run)


# ------------------------------------------------------------------------------------------------ synthetic shards (--dry and tests)
def write_synthetic(root, n: int = 24, teachers=('t_a', 't_b', 't_c'), size=(96, 72), label_side: int = 64, seed: int = 0,
                    gt: bool = False, exif_every: int = 2, no_mask=(), excluded=(), dev_exclude=None) -> Path:
    """A ground plane, a back wall and sky, rendered through a pinhole of random FOV; photo colour follows log depth plus a ground
    texture. Teachers: true log depth + a per-teacher log-scale offset + noise, own FOV jittered, own_mask = 1; teachers in `no_mask`
    have own_mask = 0 and call the sky valid at 300 m (as UniDepthV2/UniK3D below 1000 m); K labels (true FOV) on EXIF photos.
    gt=True also writes labels/gt_K (exact depth). All photos in shard 0; the last two are split 'dev_holdout'. Photo i has family
    'SynFamily', part 'SynPart', scene 'scene_<i // 4>'. Also writes manifests/excluded_after_shard.txt (keys `excluded`) and
    manifests/dev_manifest.json (prep_dev.py format; exclude_from_training = dev_exclude or {families: ['ZEDD'], sites: {}})."""
    from PIL import Image
    root = Path(root)
    rng = np.random.default_rng(seed)
    W, H = size
    k = label_side / max(W, H)
    lh, lw = max(1, int(H * k + .5)), max(1, int(W * k + .5))
    img_buf, lab_bufs = [], {}

    def add(lst, name, data):
        lst.append((name, data))

    for i in range(n):
        key = f'syn_{i:05d}'
        fov = float(rng.uniform(45, 75))
        cam_h, wall, wall_top = float(rng.uniform(1.2, 2.0)), float(rng.uniform(6, 20)), float(rng.uniform(1, 4))

        def depth_at(hh, ww):
            fx = 1 / (2 * math.tan(math.radians(fov) / 2)); fy = fx * W / H
            v = ((np.arange(hh) + .5) / hh - .5) / fy
            u = ((np.arange(ww) + .5) / ww - .5) / fx
            vv, uu = np.meshgrid(v, u, indexing='ij')
            z = np.full(vv.shape, wall)
            ground = vv > 1e-6
            z = np.where(ground, np.minimum(cam_h / np.where(ground, vv, 1), wall), z)
            sky = (z >= wall) & (vv * wall < -wall_top)
            return np.where(sky, np.inf, z), np.where(sky, 0.0, uu * z)
        z, x = depth_at(H, W)
        fin = np.isfinite(z)
        ld = np.log(np.where(fin, z, 1e3))
        tex = 0.5 + 0.25 * np.sign(np.sin(3 * x) * np.sin(3 * np.where(fin, z, 0)))
        rgb = np.stack([0.2 + 0.6 * (ld - ld.min()) / (np.ptp(ld) + 1e-6), tex, 1 - 0.5 * ~fin], -1)
        img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        b = io.BytesIO(); Image.fromarray(img).save(b, format='JPEG', quality=95)
        exif = (i % exif_every == 0) if exif_every else False
        meta = {'key': key, 'source': 'syn', 'licence': 'synthetic', 'url': '', 'w0': W, 'h0': H, 'w': W, 'h': H,
                'exif': {'focal_mm': None, 'focal35_mm': None, 'make': 'syn', 'model': 'syn'} if exif else None,
                'fov_x_exif': fov if exif else None, 'phash': '0' * 16, 'split': 'dev_holdout' if i >= n - 2 else 'train',
                'family': 'SynFamily', 'part': 'SynPart', 'scene': f'scene_{i // 4}'}
        add(img_buf, f'{key}.jpg', b.getvalue()); add(img_buf, f'{key}.json', json.dumps(meta).encode())
        zl, _ = depth_at(lh, lw)
        valid = np.isfinite(zl)
        logd = np.log(np.where(valid, zl, 1.0))
        for j, t in enumerate(teachers):
            for cam in (('U', 'K') if exif else ('U',)):
                off = 0.0 if cam == 'K' else 0.15 * (j - (len(teachers) - 1) / 2)
                noise = rng.normal(0, 0.02, logd.shape)
                own = t not in no_mask
                tv = (valid if own else np.ones_like(valid)) & (rng.random(logd.shape) > 0.02)
                ld_t = logd if own else np.where(valid, logd, math.log(300.0))
                tf = fov if cam == 'K' else float(fov * math.exp(rng.normal(0, 0.05)))
                arr = dict(logd=np.where(tv, ld_t + off + noise, 0).astype(np.float16), valid=tv.astype(np.uint8), own_mask=np.array(own, np.uint8),
                           fov_x=np.array(tf, np.float32), teacher=np.array(t), cam=np.array(cam), tokens=np.array(-1, np.int32),
                           w=np.array(W, np.int32), h=np.array(H, np.int32))
                bb = io.BytesIO(); np.savez(bb, **arr)
                add(lab_bufs.setdefault(f'{t}_{cam}', []), f'{key}.npz', bb.getvalue())
        if gt:
            arr = dict(logd=np.where(valid, logd, 0).astype(np.float16), valid=valid.astype(np.uint8), own_mask=np.array(1, np.uint8), fov_x=np.array(fov, np.float32),
                       teacher=np.array('gt'), cam=np.array('K'), tokens=np.array(-1, np.int32), w=np.array(W, np.int32), h=np.array(H, np.int32))
            bb = io.BytesIO(); np.savez(bb, **arr)
            add(lab_bufs.setdefault('gt_K', []), f'{key}.npz', bb.getvalue())

    def write_tar(path: Path, members):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path, 'w') as tf:
            for name, data in members:
                ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0
                tf.addfile(ti, io.BytesIO(data))
    write_tar(root / 'images' / 'shard-000000.tar', img_buf)
    for name, members in lab_bufs.items():
        write_tar(root / 'labels' / name / 'shard-000000.tar', members)
        (root / 'labels' / name / 'done.jsonl').write_text(json.dumps({'shard': 0, 'complete': True, 'count': len(members)}) + '\n')
    (root / 'manifests').mkdir(parents=True, exist_ok=True)
    (root / 'manifests' / 'excluded_after_shard.txt').write_text(''.join(k + '\n' for k in excluded))
    (root / 'manifests' / 'dev_manifest.json').write_text(json.dumps(
        {'x38_dev_manifest': 1, 'sets': {}, 'exclude_from_training': dev_exclude or {'families': ['ZEDD'], 'sites': {}}}))
    return root


# ------------------------------------------------------------------------------------------------ data: pool, positions, samples
def _hash_order(keys: List[str], salt: str) -> List[str]:
    return sorted(keys, key=lambda k: hashlib.sha1(f'{salt}|{k}'.encode()).hexdigest())


class Mixture:
    """Sample position p -> (source, item index, epoch of that source). Positions come in blocks of `block`; each block holds a fixed
    count of each source (largest remainder of the weights) in a seeded order; within a source, items follow a fresh seeded
    permutation per epoch. Every mapping is a pure function of (seed, p): resumable at any position, independent of GPU count."""

    def __init__(self, sizes: List[int], weights: List[float], seed: int, block: int = 1000):
        self.sizes, self.seed, self.block = sizes, seed, block
        w = np.asarray(weights, float) / np.sum(weights)
        raw = w * block
        counts = np.floor(raw).astype(int)
        for j in np.argsort(-(raw - counts))[:block - counts.sum()]:
            counts[j] += 1
        self.counts = counts
        self.slots = np.repeat(np.arange(len(sizes)), counts)

    @functools.lru_cache(maxsize=8)
    def _block(self, b: int):
        order = np.random.default_rng([self.seed, 7, b]).permutation(self.slots)
        occ = np.zeros(len(order), int)
        seen = np.zeros(len(self.sizes), int)
        for r, s in enumerate(order):
            occ[r] = seen[s]; seen[s] += 1
        return order, occ

    @functools.lru_cache(maxsize=16)
    def _perm(self, s: int, epoch: int):
        return np.random.default_rng([self.seed, 11, s, epoch]).permutation(self.sizes[s])

    def locate(self, p: int):
        b, r = divmod(int(p), self.block)
        order, occ = self._block(b)
        s = int(order[r])
        g = b * int(self.counts[s]) + int(occ[r])
        epoch, j = divmod(g, self.sizes[s])
        return s, int(self._perm(s, epoch)[j]), int(epoch)


def to_sample(a: dict, tgt: dict, kind: str, key: str, normals: bool) -> dict:
    """Augmented view (augment.apply) -> one sample in the batch layout of MoGe's loader: depth in metres (NaN = no target),
    depth_mask_fin / depth_mask_inf (mask head positives / negatives), normals from the target depth (upstream rule), intrinsics."""
    depth = np.where(a['valid'], np.exp(a['logd']), np.nan).astype(np.float32)
    normal = np.full(depth.shape + (3,), np.nan, np.float32)
    if normals:
        import utils3d_moge as utils3d
        nrm, nmask = utils3d.np.depth_map_to_normal_map(depth, intrinsics=a['intrinsics'], mask=a['valid'], edge_threshold=88)
        normal = np.where(nmask[..., None], nrm, np.nan).astype(np.float32)
    return dict(image=torch.from_numpy(np.ascontiguousarray(a['image'])).permute(2, 0, 1).float() / 255, depth=torch.from_numpy(depth),
                depth_mask_fin=torch.from_numpy(a['valid']), depth_mask_inf=torch.from_numpy(a['neg']), normal=torch.from_numpy(normal),
                intrinsics=torch.from_numpy(a['intrinsics']), fov_x=float(a['fov_x']), label_type=kind, is_metric=True,
                key=key, focal_src=tgt['focal_src'], n_teachers=tgt['n_teachers'], clamped=bool(a['clamped']), pulls=int(a['pulls']),
                label_upsample=float(a['label_upsample']), fallback=bool(a['fallback']), rejected_stretch=int(a['rejected_stretch']))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def read_dev_manifest(path) -> dict:
    """prep_dev.py manifest -> {'path', 'sha256', 'families' set, 'sites' {(part, scene)}}. A missing or foreign file stops the run."""
    if not path:
        raise ValueError('data.dev_manifest is required (prep_dev.py manifest: its exclude_from_training lists are applied)')
    p = Path(expand(path))
    if not p.is_file():
        raise FileNotFoundError(f'data.dev_manifest {path} -> {p}: missing (the trainer will not start without the training exclusions)')
    M = json.loads(p.read_text())
    if M.get('x38_dev_manifest') != 1 or 'exclude_from_training' not in M:
        raise ValueError(f'{p}: not a prep_dev.py manifest (x38_dev_manifest = 1 with exclude_from_training)')
    X = M['exclude_from_training'] or {}
    return {'path': str(p), 'sha256': sha256_file(p), 'families': set(X.get('families') or []),
            'sites': {(part, s) for part, v in (X.get('sites') or {}).items() for s in v}}


def dev_excluded(meta: dict, src: dict, dev: dict) -> Optional[str]:
    """'dev_family' / 'dev_site' when the dev manifest forbids this photo (as x38a/train_tower.py excluded()), else None.
    family/part/scene come from the photo json, else from the source config; place 'a/b' counts as scene 'b'."""
    fam, part = meta.get('family', src.get('family')), meta.get('part', src.get('part'))
    part = part or fam
    scene = meta.get('scene') or (str(meta['place']).split('/', 1)[-1] if meta.get('place') else None)
    if {fam, part, src.get('name')} & dev['families'] or meta.get('source') in dev['families']:
        return 'dev_family'
    if part is not None and scene is not None and (part, scene) in dev['sites']:
        return 'dev_site'
    return None


def read_key_lists(src: dict, root: Path) -> tuple:
    """(excluded keys, [{'path', 'sha256', 'lines'}]) of the source's exclusion lists; a configured list that is missing stops the run."""
    lists = src.get('exclude_keys', ['{root}/manifests/excluded_after_shard.txt'] if src.get('kind', 'pseudo') == 'pseudo' else [])
    keys, info = set(), []
    for pat in lists:
        p = Path(expand(str(pat).replace('{root}', str(root))))
        if not p.is_file():
            raise FileNotFoundError(f'source {src.get("name")}: exclusion list {pat} -> {p} is missing (acquire.py dedupe writes it; '
                                    f'an empty file means nothing excluded)')
        ks = {x.strip() for x in p.read_text().splitlines() if x.strip()}
        keys |= ks
        info.append({'path': str(p), 'sha256': sha256_file(p), 'lines': len(ks)})
    return keys, info


class StudentData(torch.utils.data.Dataset):
    """Map-style dataset addressed by sample specs (position, height, width, tokens, step, i_acc) from MicroBatches.
    `report` (-> run_info.json 'pool') holds per source the photos kept and dropped by reason, and the exclusion lists used."""

    def __init__(self, cfg: dict, cache: Optional[Path], rank: int = 0, world: int = 1, share=None):
        self.cfg = cfg
        d, t = cfg['data'], cfg['target']
        dev = read_dev_manifest(d.get('dev_manifest'))
        self.sources, self.readers, self.items, self.report, self.aspects = [], [], [], [], []
        for src in d['sources']:
            kind = src.get('kind', 'pseudo')
            if kind == 'gt':
                need, need_k, names = [], [], [src.get('teacher', 'gt')]
            else:
                need, need_k = list(d.get('pool_teachers') or []), list(d.get('pool_teachers_k') or [])
                names = [t['mode'].split(':', 1)[1]] if t['mode'].startswith('single:') else list(t['teachers'])   # labels read per photo
                names = names + [x for x in t.get('mask_teachers') or [] if x not in names]
            reader = open_reader(src, sorted(set(need) | set(need_k) | set(names)), cache, rank, world, share, float(d.get('index_wait_s', 21600)))
            excl, lists = read_key_lists(src, reader.root)
            keys, drop = [], Counter()
            span = src.get('shards')
            for k, m in reader.meta.items():
                if m.get('split', 'train') != d.get('split', 'train'):
                    continue
                if span is not None and not int(span[0]) <= reader.shard[k] <= int(span[1]):
                    drop['outside_shards'] += 1
                    continue
                if k in excl:
                    drop['excluded_after_shard'] += 1
                    continue
                why = dev_excluded(m, src, dev)
                if why:
                    drop[why] += 1
                    continue
                if kind == 'gt' and (m.get('family', src.get('family')) is None or (m.get('scene') or m.get('place')) is None):
                    raise ValueError(f'source {src.get("name")}: photo {k} has no family/scene, so the dev-tier exclusions cannot be checked')
                if kind == 'pseudo' and d.get('require_exif') and m.get('fov_x_exif') is None:
                    drop['no_exif'] += 1
                    continue
                have = set(reader.labels_of(k))
                if kind == 'gt':
                    ok = any(f'{names[0]}_{c}' in have for c in ('K', 'U'))
                else:
                    ok = (all(f'{x}_U' in have for x in need) and all(f'{x}_K' in have for x in need_k)
                          and (not t['mode'].startswith('single:') or f"{t['mode'].split(':', 1)[1]}_U" in have))
                if not ok:
                    drop['missing_labels'] += 1
                    continue
                if not (m.get('w') and m.get('h')):
                    raise ValueError(f'source {src.get("name")}: photo {k} has no w/h in its json (the view aspect follows the photo)')
                keys.append(k)
            keys = _hash_order(keys, 'pool')
            eligible = len(keys)
            if src.get('max_photos', d.get('max_photos')):
                keys = keys[:int(src.get('max_photos', d.get('max_photos')))]
            if not keys:
                raise RuntimeError(f'source {src.get("name")}: no eligible photo under {src["root"]} (dropped: {dict(drop)})')
            self.sources.append({**src, 'kind': kind, 'names': names})
            self.readers.append(reader)
            self.items.append(keys)
            self.aspects.append(np.array([reader.meta[k]['w'] / reader.meta[k]['h'] for k in keys], np.float64))
            self.report.append({'name': src.get('name'), 'kind': kind, 'root': str(reader.root), 'photos': len(keys), 'eligible': eligible,
                                'dropped': dict(drop), 'exclusion_lists': lists, 'excluded_listed_not_in_shards': len(excl - set(reader.meta))})
        self.dev_manifest = {k: dev[k] for k in ('path', 'sha256')} | {'families': sorted(dev['families']), 'sites': len(dev['sites'])}
        self.mix = Mixture([len(k) for k in self.items], [s.get('weight', 1.0) for s in self.sources], int(cfg['seed']), int(d.get('block', 1000)))

    def photo_aspect(self, pos: int) -> float:
        s, idx, _ = self.mix.locate(pos)
        return float(self.aspects[s][idx])

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.items).encode()).hexdigest()

    def __len__(self):
        return sum(len(k) for k in self.items)

    def target_for(self, s: int, rec: dict, epoch: int) -> Optional[dict]:
        src, t = self.sources[s], self.cfg['target']
        if src['kind'] == 'gt':
            labels = {n: {'own_mask': 1, **r} for n, r in rec['labels'].items()}          # a measurement's valid set is its own mask
            tgt = targets.build_target(labels, f"single:{src['names'][0]}", [], privileged=True, key=rec['key'], epoch=epoch, seed=self.cfg['seed'])
            if tgt is not None and not src.get('neg_from_invalid', False):
                tgt['neg'] = np.zeros_like(tgt['neg'])        # sparse GT: a pixel without a measurement is not sky
            return tgt
        return targets.build_target(rec['labels'], t['mode'], t['teachers'], k=t['k'], privileged=t['privileged'],
                                    fov_x_exif=rec['meta'].get('fov_x_exif'), use_exif=t['use_exif'], epoch=epoch, key=rec['key'],
                                    seed=self.cfg['seed'], min_common=t.get('min_common', 64), focal_from=t.get('focal_from', 'U'),
                                    mask_teachers=t.get('mask_teachers') or ())

    def load(self, s: int, idx: int):
        key = self.items[s][idx]
        rec = self.readers[s].load(key, [f'{n}_{c}' for n in self.sources[s]['names'] for c in ('U', 'K')])
        return rec

    def view(self, s: int, idx: int, epoch: int, hw, aug: dict, rng: np.random.Generator) -> dict:
        """One view: augment.apply rejects views with label stretch > max_label_upsample or valid share < min_valid_frac (all sky, as
        MoGe's loader drops such crops), redraws up to `redraws` times, then takes the centred full-aspect fallback; a fallback still
        without enough geometry raises (the record is substituted, counted)."""
        rec = self.load(s, idx)
        tgt = self.target_for(s, rec, epoch)
        if tgt is None:
            raise ValueError(f'{rec["key"]}: no usable label')
        a = augment.apply(rec['image'], tgt, hw, rng, aug)
        if a['valid'].mean() < float(aug.get('min_valid_frac', augment.DEFAULTS['min_valid_frac'])):
            raise ValueError(f'{rec["key"]}: no view with the minimum valid share')
        return to_sample(a, tgt, self.sources[s]['kind'], rec['key'], bool(self.cfg['data'].get('normals', True)))

    def __getitem__(self, spec):
        pos, h, w, tokens, step, i_acc, matched = spec
        s, idx, epoch = self.mix.locate(pos)
        rng = np.random.default_rng([int(self.cfg['seed']) & 0xFFFFFFFF, 3, int(pos)])
        out, subs = None, 0
        for attempt in range(5):
            try:
                out = self.view(s, idx, epoch, (h, w), self.cfg['augment'], rng)
                break
            except AssertionError:
                raise                                      # a violated invariant (e.g. augment's label_upsample bound) is a bug, not a bad record
            except Exception as e:  # noqa: BLE001  a broken record is replaced deterministically and counted, never silently
                subs += 1
                print(json.dumps({'event': 'sample_error', 'pos': int(pos), 'key': self.items[s][idx], 'error': repr(e)[:300]}), file=sys.stderr, flush=True)
                idx = (idx + 7919 * (attempt + 1)) % len(self.items[s])
                rng = np.random.default_rng([int(self.cfg['seed']) & 0xFFFFFFFF, 3, int(pos), attempt + 1])
        if out is None:
            raise RuntimeError(f'5 consecutive unusable records at position {pos}')
        out.update(pos=int(pos), tokens=int(tokens), step=int(step), i_acc=int(i_acc), substituted=subs, aspect_matched=bool(matched),
                   loss_seed=(int(self.cfg['seed']) * 1_000_003 + int(pos)) % (2 ** 62))
        return out


def collate(samples: List[dict]) -> dict:
    out = {}
    for k in samples[0]:
        v = [s[k] for s in samples]
        if torch.is_tensor(v[0]):
            out[k] = torch.stack(v)
        elif k in ('fov_x',):
            out[k] = torch.tensor(v, dtype=torch.float32)
        else:
            out[k] = v
    out['tokens'], out['step'], out['i_acc'] = samples[0]['tokens'], samples[0]['step'], samples[0]['i_acc']
    return out


class MicroBatches(torch.utils.data.Sampler):
    """Specs of this rank's micro-batches from `start_step`. Step s covers positions P_s = samples0 + (s - start_step) E + [0, E),
    E = world * accum * B. They are sorted by photo aspect (ties by position) and cut into E / B chunks of B photos of similar aspect;
    chunk c = i world + r is micro-step i of rank r. Each chunk gets one view aspect within x/÷ aspect_spread of its photos' aspects
    (augment.view_aspect, seeded by (seed, s, c)); area and tokens are per step (augment.step_params), so every rank and micro-step of a
    step does equal work. The views of a step depend on (seed, E, B), not on how the chunks are spread over GPUs."""

    def __init__(self, start_step: int, steps: int, accum: int, world: int, rank: int, B: int, seed: int, aug: dict, samples0: int, aspect_of):
        self.a = (start_step, steps, accum, world, rank, B, seed, aug, samples0)
        self.aspect_of = aspect_of

    def __len__(self):
        start, steps, accum = self.a[:3]
        return max(0, steps - start) * accum

    def chunks(self, s: int) -> List[tuple]:
        """[(positions, height, width, tokens, matched)] for every chunk of step s."""
        start, steps, accum, world, rank, B, seed, aug, samples0 = self.a
        E = world * accum * B
        pos = samples0 + (s - start) * E + np.arange(E)
        asp = np.array([self.aspect_of(int(p)) for p in pos])
        order = np.lexsort((pos, asp))
        sp = augment.step_params(seed, s, aug)
        out = []
        for c in range(E // B):
            sel = order[c * B:(c + 1) * B]
            a, matched = augment.view_aspect(seed, s, c, asp[sel], aug)
            h, w = augment.view_shape(sp['area'], a, aug)
            out.append(([int(p) for p in pos[sel]], h, w, sp['tokens'], matched))
        return out

    def __iter__(self):
        start, steps, accum, world, rank = self.a[:5]
        for s in range(start, steps):
            ch = self.chunks(s)
            for i in range(accum):
                ps, h, w, tokens, matched = ch[i * world + rank]
                yield [(p, h, w, tokens, s, i, matched) for p in ps]


def _worker_init(_):
    torch.set_num_threads(1)


# ------------------------------------------------------------------------------------------------ trainer
class Trainer:
    def __init__(self, cfg: dict, workspace, device: Optional[str] = None):
        self.cfg, self.ws = cfg, Path(workspace)
        self.world, self.rank, self.local = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
        LOG['rank'] = self.rank
        self.device = self._device(device or cfg.get('device', 'auto'))
        if self.world > 1 and not torch.distributed.is_initialized():
            if self.device.type == 'cuda':
                torch.cuda.set_device(self.device)
            torch.distributed.init_process_group('nccl' if self.device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=30))
        self.ws.mkdir(parents=True, exist_ok=True)
        self.tp = add_third_party(cfg.get('third_party'))
        self.seed = int(cfg['seed'])
        self.init_path, self.init_sha256 = resolve_init(cfg['init'], cfg.get('init_sha256'))
        # data first: a missing exclusion list or manifest stops the run before the model is built. Every rank indexes its share
        # of the shard tars (shared cache) and builds the same pool; the pools are compared below.
        self.cache = self.ws / 'index_cache'
        self.data = StudentData(cfg, self.cache, self.rank, self.world, self._share)
        if self.world > 1:
            dig = [None] * self.world
            torch.distributed.all_gather_object(dig, self.data.digest())
            if len(set(dig)) > 1:
                raise RuntimeError(f'ranks built different photo pools: {dig}')
        self._seed_all(0)
        if self.device.type == 'cuda':
            cuda_setup(cfg)
        base, self.model_config = load_student(self.init_path, self.seed)
        if not hasattr(base, 'normal_head'):                    # checkpoints without a normal head: no normal-map term, no normals
            cfg = self.cfg = copy.deepcopy(cfg)
            for t in ('pseudo', 'gt'):
                cfg['loss'].get(t, {}).pop('normal', None)
            cfg['data']['normals'] = False
        self.frozen = self._freeze(base)
        self.eval_model = copy.deepcopy(base).eval() if self.rank == 0 else None
        self.teacher = copy.deepcopy(base).requires_grad_(False) if cfg['target'].get('online_teacher') else None
        o = cfg['optim']
        self.groups = param_groups(base, o)
        self.trainable = [p for g in self.groups for p in g['params']]
        self.B = int(cfg['batch_per_gpu'])
        self.accum = max(1, math.ceil(int(cfg['effective_batch']) / (self.world * self.B)))
        self.E = self.world * self.accum * self.B
        base.to(self.device)
        if self.teacher is not None:
            self.teacher.to(self.device)
        self.ema = EMA(base, float(cfg['ema']['decay']), bool(cfg['ema'].get('warmup', True))) if self.rank == 0 else None
        set_checkpointing(base, cfg.get('grad_checkpointing'))
        self.bf16 = self.device.type == 'cuda' and cfg.get('precision') == 'bf16'
        if self.bf16:
            set_mixed_precision(base, cfg.get('heads_precision', 'fp32'))
            if self.teacher is not None:
                set_mixed_precision(self.teacher, cfg.get('heads_precision', 'fp32'))
        self.base = base
        decay_to = o.get('decay_to', 'init')
        if decay_to not in ('init', 'zero'):
            raise ValueError(f"optim.decay_to {decay_to!r}: 'init' or 'zero'")
        self.decay = DecayToInit(self.groups, o.get('init_dtype', 'fp32')) if decay_to == 'init' else None
        fused = self.device.type == 'cuda' if o.get('fused') is None else bool(o['fused'])
        self.opt = torch.optim.AdamW(self.groups, lr=o['lr_head'], betas=tuple(o['betas']), eps=float(o['eps']), **({'fused': True} if fused else {}))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, functools.partial(lr_factor, steps=int(cfg['steps']), warmup=int(o['warmup']), min_ratio=float(o['min_lr_ratio'])))
        self.net = base
        if self.world > 1:
            self.net = torch.nn.parallel.DistributedDataParallel(base, device_ids=[self.device.index] if self.device.type == 'cuda' else None,
                                                                 find_unused_parameters=False)
        self.loss_device = torch.device('cpu') if self.device.type == 'mps' else self.device
        self.step, self.samples, self.saved_at = 0, 0, None
        self.epoch_stats = {'epoch': 0, 'views': 0, 'fallback': 0, 'mismatch': 0, 'rejected_stretch': 0}
        self.stop = False
        self.metrics = self.ws / 'metrics.jsonl'
        self.resumed = self.resume()
        self._loader()
        self.probe_set = self._probe_setup() if self.rank == 0 and cfg['probe'].get('n', 0) else None
        if self.rank == 0:
            self._run_info()

    # ---- setup helpers
    def _device(self, want: str) -> torch.device:
        if want == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda', self.local)
            if self.world == 1 and getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
                return torch.device('mps')
            return torch.device('cpu')
        d = torch.device(want)
        return torch.device('cuda', self.local) if d.type == 'cuda' and d.index is None else d

    def _seed_all(self, salt: int) -> None:
        s = (self.seed * 1_000_003 + salt * 101 + self.rank) % (2 ** 31)
        random.seed(s); np.random.seed(s); torch.manual_seed(s)

    def _freeze(self, base) -> List[str]:
        import fnmatch
        pats = list(self.cfg['optim'].get('freeze', [])) + bottom_block_patterns(base, int(self.cfg['optim'].get('freeze_blocks') or 0))
        types = {s.get('kind', 'pseudo') for s in self.cfg['data']['sources']} or {'pseudo'}
        for sec, head in (('normal', 'normal_head.*'), ('mask', 'mask_head.*'), ('metric_scale', 'scale_head.*')):
            if not any(self.cfg['loss'].get(t, {}).get(sec) for t in types):
                pats.append(head)                     # unsupervised head: frozen (weight decay would otherwise move it)
        for n, p in base.named_parameters():
            if any(fnmatch.fnmatch(n, pat) for pat in pats):
                p.requires_grad_(False)
        # parameters outside the graph of a forward pass (e.g. DINOv2's mask_token) would break DDP's reduction: freeze and report
        x = torch.rand(1, 3, 56, 70)
        out = base(x, num_tokens=20)
        sum(v.float().mean() for v in out.values()).backward()
        unused = [n for n, p in base.named_parameters() if p.requires_grad and p.grad is None]
        for n, p in base.named_parameters():
            if n in unused:
                p.requires_grad_(False)
            p.grad = None
        return sorted(n for n, p in base.named_parameters() if not p.requires_grad)

    def _barrier(self):
        if self.world > 1:
            torch.distributed.barrier()

    def _share(self, obj):
        """rank 0's obj on every rank."""
        if self.world == 1:
            return obj
        box = [obj if self.rank == 0 else None]
        torch.distributed.broadcast_object_list(box, src=0)
        return box[0]

    def _loader(self) -> None:
        nw = int(self.cfg['data'].get('num_workers', 0))
        aug = {**self.cfg['augment'], 'min_valid_frac': float(self.cfg['data'].get('min_valid_frac', augment.DEFAULTS['min_valid_frac']))}
        sampler = MicroBatches(self.step, int(self.cfg['steps']), self.accum, self.world, self.rank, self.B, self.seed, aug, self.samples,
                               self.data.photo_aspect)
        kw = dict(num_workers=nw, collate_fn=collate, batch_sampler=sampler, pin_memory=self.device.type == 'cuda')
        if nw:
            kw.update(persistent_workers=False, prefetch_factor=4, worker_init_fn=_worker_init)
        self.it = iter(torch.utils.data.DataLoader(self.data, **kw))

    def event(self, kind: str, **kw) -> None:
        if self.rank == 0:
            with open(self.ws / 'events.jsonl', 'a') as f:
                f.write(json.dumps({'event': kind, 'time': time.time(), 'step': self.step, **kw}) + '\n')

    def _run_info(self) -> None:
        nparam = sum(p.numel() for p in self.base.parameters())
        info = {'config': self.cfg, 'config_hash': config_hash(self.cfg), 'code': code_digest(), 'third_party': str(self.tp),
                'torch': torch.__version__, 'python': sys.version.split()[0], 'host': socket.gethostname(), 'device': str(self.device),
                'device_name': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else self.device.type,
                'world': self.world, 'batch_per_gpu': self.B, 'accum': self.accum, 'effective_batch': self.E, 'bf16': self.bf16,
                'params_total': nparam, 'params_trainable': sum(p.numel() for p in self.trainable), 'frozen': self.frozen,
                'groups': [{'name': g['name'], 'lr': g['lr'], 'wd': g['weight_decay'], 'numel': sum(p.numel() for p in g['params'])} for g in self.groups],
                'pool': self.data.report, 'pool_digest': self.data.digest(), 'dev_manifest': self.data.dev_manifest,
                'resumed_at': self.step if self.resumed else None, 'init_path': self.init_path, 'init_sha256': self.init_sha256,
                'cuda_alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}
        tmp = self.ws / 'run_info.json.tmp'
        tmp.write_text(json.dumps(info, indent=1, default=str))
        os.replace(tmp, self.ws / 'run_info.json')

    # ---- probe: drift from the initial model on fixed in-pool photos (the X32b/X34c "F probe" idea), rank 0 only
    def _probe_view(self, s: int, idx: int):
        rec = self.data.load(s, idx)
        tgt = self.data.target_for(s, rec, 0)
        H0, W0 = rec['image'].shape[:2]
        area, a = float(self.cfg['probe']['area']), W0 / H0
        hw = (max(14, int(round((area / a) ** 0.5))), max(14, int(round((area * a) ** 0.5))))
        v = augment.apply(rec['image'], tgt, hw, np.random.default_rng(0), {**self.cfg['augment'], 'area_frac': [1.0, 1.0], 'flip': 0.0, 'jitter': False})
        return torch.from_numpy(np.ascontiguousarray(v['image'])).permute(2, 0, 1).float()[None] / 255, torch.from_numpy(v['logd']), torch.from_numpy(v['valid'])

    @torch.no_grad()
    def _probe_predict(self, state: dict, views):
        self.eval_model.load_state_dict(state)
        self.eval_model.to(self.device)
        out = []
        for img, _, _ in views:
            o = self.eval_model(img.to(self.device), num_tokens=int(self.cfg['probe']['tokens']))
            ld, ok, lt = metric_log_depth(o)
            band = float(((o['mask'].float() > 1 / (1 + math.exp(3))) & (o['mask'].float() < 1 / (1 + math.exp(-3)))).float().mean())
            out.append((ld[0].cpu(), ok[0].cpu(), float(lt[0]), band))
        self.eval_model.to('cpu')
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return out

    def _probe_setup(self):
        n = int(self.cfg['probe']['n'])
        idxs = [(0, i) for i in range(min(n, len(self.data.items[0])))]
        views = [self._probe_view(s, i) for s, i in idxs]
        refp = self.ws / 'probe_ref.pt'
        if refp.exists():
            ref = torch.load(refp, map_location='cpu', weights_only=True)
        elif self.step == 0:
            pred = self._probe_predict({k: v.detach().cpu() for k, v in self.base.state_dict().items()}, views)
            ref = {'logd': [p[0] for p in pred], 'valid': [p[1] for p in pred], 'lt': torch.tensor([p[2] for p in pred]), 'keys': [self.data.items[s][i] for s, i in idxs]}
            torch.save(ref, refp)
        else:
            self.event('probe_disabled', reason='resumed without probe_ref.pt')
            return None
        return {'views': views, 'ref': ref}

    def probe(self) -> dict:
        logs = {}
        states = {'model': {k: v.detach().cpu() for k, v in self.base.state_dict().items()}, 'ema': {k: v.cpu() for k, v in self.ema.shadow.items()}}
        for tag, st in states.items():
            pred = self._probe_predict(st, self.probe_set['views'])
            drift, tgt, dfov = [], [], []
            for j, (ld, ok, lt, _) in enumerate(pred):
                r_ld, r_ok = self.probe_set['ref']['logd'][j], self.probe_set['ref']['valid'][j]
                both = ok & r_ok
                if both.any():
                    drift.append(float(((ld - r_ld)[both] ** 2).mean().sqrt()))
                _, t_ld, t_ok = self.probe_set['views'][j]
                m = ok & t_ok
                if m.any():
                    tgt.append(float((ld - t_ld)[m].abs().mean()))
                dfov.append(abs(lt - float(self.probe_set['ref']['lt'][j])))
            logs[f'probe/{tag}/drift_rms_log'] = float(np.mean(drift)) if drift else float('nan')
            logs[f'probe/{tag}/target_abs_log'] = float(np.mean(tgt)) if tgt else float('nan')
            logs[f'probe/{tag}/fov_drift_abs_log'] = float(np.nanmean(dfov)) if np.isfinite(dfov).any() else float('nan')
            logs[f'probe/{tag}/mask_band_share'] = float(np.mean([q[3] for q in pred]))        # |mask logit| < 3
        return logs

    # ---- checkpoints
    def state(self) -> dict:
        npst = np.random.get_state()
        st = {'step': self.step, 'samples': self.samples, 'config_hash': config_hash(self.cfg), 'world': self.world, 'effective_batch': self.E,
              'model': self.base.state_dict(), 'ema': self.ema.state_dict() if self.ema else None, 'optimizer': self.opt.state_dict(),
              'scheduler': self.sched.state_dict(), 'model_config': self.model_config, 'epoch_stats': dict(self.epoch_stats),
              'rng': {'python': random.getstate(), 'numpy': [npst[0], torch.from_numpy(npst[1].astype(np.int64)), int(npst[2]), int(npst[3]), float(npst[4])],
                      'torch': torch.get_rng_state()}}
        if self.device.type == 'cuda':
            st['rng']['cuda'] = torch.cuda.get_rng_state(self.device)
        return st

    def save(self) -> Optional[Path]:
        if self.rank != 0:
            return None
        d = self.ws / 'checkpoints'
        d.mkdir(parents=True, exist_ok=True)
        p = d / f'{self.step:08d}.pt'
        if self.saved_at == self.step and p.is_file():         # a stop right after a checkpoint: nothing changed since
            return p
        tmp = p.with_suffix('.tmp')
        try:
            torch.save(self.state(), tmp)
        except BaseException:
            tmp.unlink(missing_ok=True)                         # e.g. a full disk or quota: no partial file left behind
            raise
        os.replace(tmp, p)
        self.saved_at = self.step
        lt = d / 'latest.txt.tmp'
        lt.write_text(p.name)
        os.replace(lt, d / 'latest.txt')
        old = sorted(d.glob('[0-9]' * 8 + '.pt'))[:-int(self.cfg.get('keep_checkpoints', 2))]
        for q in old:
            if q.parent == d and q.name != p.name:
                q.unlink()
        self.event('checkpoint', path=p.name)
        return p

    def export_ema(self, name: str = 'ema_model.pt') -> Path:
        p = self.ws / name
        tmp = p.with_suffix('.tmp')
        torch.save({'model_config': self.model_config, 'model': {k: v.clone() for k, v in self.ema.shadow.items()}, 'ema': True,
                    'step': self.step, 'ema_updates': self.ema.updates, 'ema_init_share': self.ema.init_share}, tmp)
        os.replace(tmp, p)
        self.event('export', path=name)
        return p

    def resume(self) -> bool:
        lt = self.ws / 'checkpoints' / 'latest.txt'
        if not lt.exists():
            return False
        p = self.ws / 'checkpoints' / lt.read_text().strip()
        st = torch.load(p, map_location='cpu', weights_only=True)
        if st['config_hash'] != config_hash(self.cfg):
            raise RuntimeError(f'{p} was written with another configuration ({st["config_hash"]} != {config_hash(self.cfg)}); use a new workspace')
        self.base.load_state_dict(st['model'])
        self.opt.load_state_dict(st['optimizer'])
        self.sched.load_state_dict(st['scheduler'])
        if self.ema is not None:
            self.ema.load_state_dict(st['ema'])
        self.step, self.samples = int(st['step']), int(st['samples'])
        self.saved_at = self.step
        self.epoch_stats = {k: int(v) for k, v in st['epoch_stats'].items()}
        r = st['rng']
        random.setstate(r['python'])
        np.random.set_state((r['numpy'][0], r['numpy'][1].numpy().astype(np.uint32), r['numpy'][2], r['numpy'][3], r['numpy'][4]))
        torch.set_rng_state(r['torch'])
        if self.device.type == 'cuda' and 'cuda' in r:
            torch.cuda.set_rng_state(r['cuda'], self.device)
        self.event('resume', path=p.name, samples=self.samples, world_was=st['world'], effective_batch_was=st['effective_batch'])
        return True

    # ---- training
    def _to(self, batch: dict, device) -> dict:
        return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    def train_step(self) -> dict:
        self.net.train()
        self._seed_all(self.step + 1)
        t0 = time.time()
        logs: Dict[str, float] = {}
        data_s, tot, n_tch, exif, clamped, subs, ups, pulled, fb, mism, rej, kept, zero_w = 0.0, 0.0, [], 0, 0, 0, [], 0, 0, 0, 0, 0, 0
        for i in range(self.accum):
            td = time.time()
            batch = next(self.it)
            data_s += time.time() - td
            if batch['step'] != self.step or batch['i_acc'] != i:
                raise RuntimeError(f'data out of step: got {(batch["step"], batch["i_acc"])}, expected {(self.step, i)}')
            image = batch['image'].to(self.device, non_blocking=True)
            batch = self._to(batch, self.loss_device)
            if self.teacher is not None:
                with torch.no_grad():
                    self.teacher.train(self.net.training)
                    t = {k: v.float().to(self.loss_device) for k, v in self.teacher(image, num_tokens=batch['tokens']).items()}
                batch, k, z = online_targets(t, batch)
                kept, zero_w = kept + k, zero_w + z
                del t
            sync = contextlib.nullcontext() if (self.world == 1 or i == self.accum - 1) else self.net.no_sync()
            with sync:
                out = self.net(image, num_tokens=batch['tokens'])
                out = {k: v.float() for k, v in out.items()}             # bf16 heads: the mask leaves the network in bf16
                if self.loss_device != self.device:
                    out = self._to(out, self.loss_device)
                loss, ll = objective(out, batch, self.cfg['loss'], self.loss_device)
                (loss / self.accum).backward()
            for k, v in ll.items():
                logs[k] = logs.get(k, 0.0) + v / self.accum
            tot += float(loss.detach()) / self.accum
            n_tch += batch['n_teachers']; exif += sum(s == 'exif' for s in batch['focal_src'])
            clamped += sum(batch['clamped']); subs += sum(batch['substituted'])
            ups += batch['label_upsample']; pulled += sum(p > 0 for p in batch['pulls'])
            fb += sum(batch['fallback']); mism += sum(not m for m in batch['aspect_matched']); rej += sum(batch['rejected_stretch'])
        gn = torch.nn.utils.clip_grad_norm_(self.trainable, float(self.cfg['optim']['clip']))
        skipped = not bool(torch.isfinite(gn))
        if not skipped:
            if self.decay is not None:
                self.decay.step(self.opt.param_groups)
            self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        lrs = {g['name']: g['lr'] for g in self.opt.param_groups}
        self.sched.step()
        if self.ema is not None:
            self.ema.update(self.base)
        self.step += 1
        self.samples += self.E
        nb = self.accum * self.B
        logs.update({'loss': tot, 'grad_norm': float(gn), 'skipped': float(skipped), 'data_s': data_s, 'n_teachers': float(np.mean(n_tch)),
                     'exif_frac': exif / nb, 'clamped_frac': clamped / nb, 'substituted': float(subs), 'tokens': float(batch['tokens']),
                     'hw': float(batch['image'].shape[-2] * batch['image'].shape[-1]), 'label_upsample': float(np.mean(ups)),
                     'label_upsample_max': float(np.max(ups)), 'pulled_frac': pulled / nb, 'fallback_frac': fb / nb,
                     'aspect_mismatch_frac': mism / nb, 'n_views': float(nb), 'n_fallback': float(fb), 'n_mismatch': float(mism),
                     'n_rejected_stretch': float(rej)})
        if self.ema is not None:
            logs['ema/init_share'] = self.ema.init_share
        if self.teacher is not None:
            logs['online/stored_frac'] = kept / nb                # ground-truth samples (their own target)
            logs['online/zero_weight_frac'] = zero_w / nb         # pseudo-label samples without a usable teacher target
        if self.device.type == 'cuda':
            logs['mem_gb'] = torch.cuda.max_memory_allocated(self.device) / 2 ** 30
            torch.cuda.reset_peak_memory_stats(self.device)
        logs['step_s'] = time.time() - t0
        return logs, lrs

    def _gather(self, logs: dict) -> dict:
        if self.world == 1:
            return logs
        allv = [None] * self.world
        torch.distributed.all_gather_object(allv, logs)
        keys = set().union(*allv)
        out = {}
        for k in keys:
            vals = [d[k] for d in allv if k in d]
            out[k] = max(vals) if k in ('mem_gb', 'step_s', 'data_s', 'label_upsample_max') else (sum(vals) if k in SUMMED else float(np.mean(vals)))
        return out

    def _epoch_account(self, logs: dict, final: bool = False) -> None:
        """Per-epoch view statistics (rank 0): epoch e = the samples in [e N, (e + 1) N), N = pool size; a step counts in the epoch of its
        first sample. An 'epoch' event (views, fallback_frac, aspect_mismatch_frac, rejected_stretch per view) closes each epoch; the open
        epoch is written as 'epoch_partial' at the end of a run. The counters are part of the checkpoint (exact resume)."""
        N = max(1, len(self.data))
        st = self.epoch_stats
        if logs:
            for k, n in (('views', 'n_views'), ('fallback', 'n_fallback'), ('mismatch', 'n_mismatch'), ('rejected_stretch', 'n_rejected_stretch')):
                st[k] += int(logs.get(n, 0))
        nxt = self.samples // N
        if final or nxt > st['epoch']:
            v = max(1, st['views'])
            self.event('epoch_partial' if final and nxt == st['epoch'] else 'epoch', epoch=st['epoch'], views=st['views'], pool=N,
                       fallback_frac=st['fallback'] / v, aspect_mismatch_frac=st['mismatch'] / v, rejected_stretch_per_view=st['rejected_stretch'] / v)
            if nxt > st['epoch']:
                self.epoch_stats = {'epoch': nxt, 'views': 0, 'fallback': 0, 'mismatch': 0, 'rejected_stretch': 0}

    @torch.no_grad()
    def _replicas_agree(self) -> bool:
        """DDP: every rank must hold bit-identical weights (same all-reduced gradients, same optimizer). At every checkpoint and at the
        end, an event 'ddp_check' lists each rank's float64 (sum, sum of squares) over all parameters; a mismatch is also printed."""
        if self.world == 1:
            return True
        v = torch.zeros(2, dtype=torch.float64, device=self.device)
        for p in self.base.parameters():
            q = p.detach().double()
            v[0] += q.sum()
            v[1] += (q * q).sum()
        allv = [torch.zeros_like(v) for _ in range(self.world)]
        torch.distributed.all_gather(allv, v)
        sums = [x.tolist() for x in allv]
        equal = all(s == sums[0] for s in sums)
        self.event('ddp_check', equal=equal, checksums=sums)
        if not equal and self.rank == 0:
            print(f'WARNING step {self.step}: DDP replicas differ: {sums}', file=sys.stderr, flush=True)
        return equal

    def _should_stop(self) -> bool:
        flag = torch.tensor([1.0 if (self.stop or (self.ws / 'STOP').exists()) else 0.0], device=self.device if self.device.type == 'cuda' else 'cpu')
        if self.world > 1:
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag.item() > 0)

    def run(self, steps: Optional[int] = None) -> int:
        steps = int(steps or self.cfg['steps'])
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop', True))
        self.event('start', steps=steps, world=self.world, effective_batch=self.E, accum=self.accum)
        if self.probe_set is not None and self.step == 0:
            self._log({'step': 0, **self.probe()})
        last = time.time()
        while self.step < steps:
            logs, lrs = self.train_step()
            logs = self._gather(logs)
            self._epoch_account(logs)
            now = time.time()
            logs['imgs_per_s'] = self.E / max(now - last, 1e-9)
            last = now
            if self.rank == 0 and (self.step % int(self.cfg.get('log_every', 1)) == 0 or self.step == steps):
                enc = sorted(k for k in lrs if k.startswith('enc') and not k.endswith('_nd'))
                show = {'head', 'scale_head'} | ({enc[0], enc[-1]} if enc else set())
                rec = {'step': self.step, 'samples': self.samples, **{f'lr/{k}': v for k, v in lrs.items() if k in show}, **logs}
                if self.probe_set is not None and (self.step % int(self.cfg['probe']['every']) == 0 or self.step == steps):
                    rec.update(self.probe())
                self._log(rec)
            if not math.isfinite(logs['loss']):
                self.event('nonfinite_loss', loss=logs['loss'])
            if self.cfg.get('checkpoint_every') and self.step % int(self.cfg['checkpoint_every']) == 0 and self.step < steps:
                self._replicas_agree()
                self.save()
                self._barrier()
            if self._should_stop():
                self._replicas_agree()
                self.save(); self._barrier()
                self._epoch_account({}, final=True)
                self.event('stopped')
                return 3
        self._epoch_account({}, final=True)
        self._replicas_agree()
        self.save()
        if self.rank == 0:
            self.export_ema()
        self._barrier()
        self.event('done', samples=self.samples)
        return 0

    def _log(self, rec: dict) -> None:
        with open(self.metrics, 'a') as f:
            f.write(json.dumps(rec) + '\n')


# ------------------------------------------------------------------------------------------------ entry point
def dry_config(ws: Path, sets=(), shards: Optional[Path] = None) -> dict:
    root = Path(shards or ws / 'dry_shards')
    if not (root / 'images').exists():
        write_synthetic(root, n=24, gt=True)
    cfg = deep_merge(DEFAULTS, {'init': 'tiny', 'steps': 4, 'batch_per_gpu': 2, 'effective_batch': 4, 'checkpoint_every': 2, 'precision': 'fp32',
                           'grad_checkpointing': False, 'loss': small_loss(),
                           'target': {'mode': 'consensus', 'teachers': ['t_a', 't_b', 't_c']},
                           'data': {'sources': [{'name': 'syn', 'root': str(root), 'kind': 'pseudo', 'weight': 0.75},
                                                {'name': 'syn_gt', 'root': str(root), 'kind': 'gt', 'teacher': 'gt', 'weight': 0.25}],
                                    'pool_teachers': ['t_a', 't_b', 't_c'], 'num_workers': 0,
                                    'dev_manifest': str(root / 'manifests' / 'dev_manifest.json')},
                           'augment': {'image_area': [2400, 4800], 'tokens': [24, 48], 'label_long_side': 64},
                           'optim': {'warmup': 2, 'lr_head': 5e-4, 'lr_encoder': 1e-4},
                           'probe': {'n': 2, 'every': 2, 'tokens': 32, 'area': 3000}})
    for s in sets:
        cfg = apply_set(cfg, s)
    return cfg


def main(argc: int, *argv: str) -> int:
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')    # read at the first CUDA allocation (torch 2.11 checked)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config')
    ap.add_argument('--workspace', required=True)
    ap.add_argument('--set', action='append', default=[], help='dotted.key=json_value')
    ap.add_argument('--steps', type=int)
    ap.add_argument('--device')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args(argv[1:])
    ws = Path(expand(a.workspace))
    ws.mkdir(parents=True, exist_ok=True)
    if a.dry:
        add_third_party()
        cfg = dry_config(ws, a.set)
    else:
        if not a.config:
            ap.error('--config is required unless --dry')
        cfg = load_config(a.config, a.set)
    if a.steps:
        cfg['steps'] = a.steps
    tr = Trainer(cfg, ws, a.device)
    try:
        code = tr.run()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return code


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
