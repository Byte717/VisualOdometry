"""VO-Depth tying toolkit: relaxed-tied DINOv2 trunks for the P1 tests. Never downloads anything.

Plan of record: reasonedIdeas/REASONED_IDEAS.md, Round 15 (§1.1 trunk, §1.4 initialisation, P1 table and rules 1-4)
and Round 17 (17.2 "I3 alignment" and "2r split"; 17.5 rows 5-6). The P1 runners live in p1.py.

Notation, per tied pair of original blocks (a, b), a < b, and per weight matrix m in {qkv, proj, fc1, fc2}
(weights are out x in, as in nn.Linear):
  W_a, W_b            block weights. With I3 on, W_b is first re-parameterised to line up with W_a (see below).
  M = (W_a + W_b)/2   pair mean.   D = W_a - W_b   pair difference.   So W_a = M + D/2 and W_b = M - D/2.
  D = sum_i s_i u_i v_i^T  (SVD, s_1 >= s_2 >= ...).  trunc_r(X) = rank-r truncated SVD of X.
  LoRA factors of X_r = U_r diag(s_r) V_r^T:  B = U_r diag(sqrt s_r) (out x r),  A = diag(sqrt s_r) V_r^T (r x in);
  alpha = r, so the LoRA scale alpha/r is exactly 1 (Round 15 §1.4).
  Application forward: y = F.linear(x, W_s, b_u) + (alpha/r) * (x A_u^T) B_u^T. Biases b_u, norm1/norm2 and
  LayerScale ls1/ls2 are private to each application (copied from its own block); only the four matrices are shared.

  vanilla, rank r     W_s = M;  L_a = trunc_r(D/2),  L_b = -trunc_r(D/2).
                      Residual per application: +-(D - trunc_r(D))/2.
  2r split, rank r    D1 = components 1..r of D,  D2 = components r+1..2r of D.
  (Round 17 pst-4)    W_s = M + (D2 - D1)/2,  L_a = D1,  L_b = -D2.  Then
                        W_s + L_a = M + (D1 + D2)/2   and   W_s + L_b = M - (D1 + D2)/2,
                      so each residual is +-(D - trunc_2r(D))/2: the same LoRA bytes hold the pair difference at
                      rank 2r instead of r. If rank(D) <= 2r both applications are reproduced exactly.
                      Worked example (one matrix): singular values of D = (4, 2, 1), r = 1. Vanilla: each application
                      keeps s_1/2 = 2 and misses (2, 1)/2 -> squared residual (1 + 0.25) = 1.25 each. Split: app a keeps
                      component 1 (4) and app b component 2 (2); each misses (1)/2 -> squared residual 0.25 each.
  whitened (optional) C = E[x x^T], the uncentred second moment of the matrix input measured on untied activations,
                      S = C^(1/2) (eigen square root, ridge eps * mean eigenvalue). The SVD is taken of X S and mapped
                      back with S^-1, which minimises the expected output error E||(X - X_r) x||^2 = ||(X - X_r) S||_F^2
                      rather than the weight error. Vanilla uses each application's own C_u (target +-D/2); the split
                      uses C = (C_a + C_b)/2 for the shared basis of D. Measurement-only quantities (whitened residual,
                      whitened spectrum) use tr(E C E^T) and need no square root.

I3 alignment (Round 17): a function-preserving re-parameterisation of block b before averaging.
  Attention, H heads of size h. Per head j of block b: Wq_j, Wk_j, Wv_j are h x d row blocks of qkv; Wo_j is the d x h
  column block of proj.
    score(i, j) = ||[Wq_b,j Wk_b,j][Wq_a,i Wk_a,i]^T||_* + ||[Wv_b,j Wo_b,j^T][Wv_a,i Wo_a,i^T]^T||_*
    (nuclear norm = the largest inner product reachable by an orthogonal map: orthogonal Procrustes). Heads are
    matched by Hungarian assignment (scipy.optimize.linear_sum_assignment, maximise), giving i <- p(i). Per head:
      Q_i = argmin_{Q orthogonal} ||[Wq_a,i Wk_a,i] - Q [Wq_b,p(i) Wk_b,p(i)]||_F;  Wq', bq', Wk', bk' = Q_i (.)
      R_i = argmin_{R orthogonal} ||[Wv_a,i Wo_a,i^T] - R [Wv_b,p(i) Wo_b,p(i)^T]||_F; Wv', bv' = R_i (.),
            Wo'_i = Wo_b,p(i) R_i^T.
    q'.k' = q^T Q^T Q k = q.k and Wo' v' = Wo R^T R v = Wo v, so the block output is unchanged exactly.
  MLP: hidden units matched by Hungarian assignment maximising <W1_a,i:, W1_b,j:> + <W2_a,:i, W2_b,:j>; fc1 rows,
    fc1 bias and fc2 columns are permuted together (GELU is elementwise, so exact). Biases are private but are
    transformed with their weights so the aligned block computes the same function.
  Residual-stream coordinates are shared by every block and are never touched, so norms and LayerScale are unchanged.
  Weight similarity only (no activations), as registered in Round 17.

Taps are 1-based application indices (application 1 = block B0); a tap is the raw residual stream after that
application, CLS first. Variants (ViT-L, 24 blocks B0..B23; pairs are adjacent among the listed blocks, SPEC):
  L    untied, taps 6, 12, 18, 24
  T24  no drop; 11 pairs on B1..B22; taps 6, 12, 18, 24
  T22  drop 2 blocks of B1..B22 (chosen by P1b); 10 pairs on the remaining 20; taps 6, 11, 16, 22
  D22  the T22 drops without tying (diagnostic)
  F9   9 pairs on B1..B18; B0 and B19-B23 untied; taps 6, 12, 18, 24
  F8   F9 with one more pair untied (the Round 17 byte-matched control); which pair is a P1c output
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
MATRICES = ('qkv', 'proj', 'fc1', 'fc2')
DINO_DIRS = (REPO / 'research_reset' / 'vodepth' / 'third_party' / 'dinov2',
             REPO / 'research_reset' / 'third_party' / 'moge_pinned' / 'moge' / 'model' / 'modules' / 'dinov2')
# torch.hub dinov2_vit*14 constructor defaults (hub/backbones.py::_make_dinov2_model); the .pth strict-loads into these
HUB_KW = dict(img_size=518, patch_size=14, init_values=1.0, ffn_layer='mlp', block_chunks=0, num_register_tokens=0,
              interpolate_antialias=False, interpolate_offset=0.1)
ARCH_DEPTH = {'vit_small': 12, 'vit_base': 12, 'vit_large': 24}
PLAN_TAPS = {24: (6, 12, 18, 24), 22: (6, 11, 16, 22), 12: (3, 6, 9, 12)}

_PKG = '_vod_dinov2'


# --------------------------------------------------------------------------------------------------------------------
# DINOv2 code and weights
# --------------------------------------------------------------------------------------------------------------------
def dinov2_code_dir() -> Path:
    """The VO-Depth vendored copy if it exists (Round 15 §1.4), else the DINOv2 code vendored inside pinned MoGe."""
    for d in DINO_DIRS:
        if (d / 'models' / 'vision_transformer.py').is_file() and (d / 'layers' / 'block.py').is_file():
            return d
    raise FileNotFoundError(f'no vendored DINOv2 code under {[str(d) for d in DINO_DIRS]}')


def dinov2_vits():
    """Import the vendored dinov2 package under a private name, so nothing is imported through the `moge` package."""
    if _PKG + '.models.vision_transformer' in sys.modules:
        return sys.modules[_PKG + '.models.vision_transformer']
    root = dinov2_code_dir()
    spec = importlib.util.spec_from_file_location(_PKG, root / '__init__.py', submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PKG] = module
    spec.loader.exec_module(module)
    return importlib.import_module(_PKG + '.models.vision_transformer')


def dinov2_code_digest() -> Dict[str, str]:
    root = dinov2_code_dir()
    files = sorted(p for p in root.rglob('*.py'))
    return {'dir': str(root.relative_to(REPO)),
            'sha256': hashlib.sha256(''.join(f'{p.relative_to(root)}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n'
                                             for p in files).encode()).hexdigest()}


def build_vit(arch: str = 'vit_large', **overrides) -> nn.Module:
    """Hub-default DINOv2 architecture ('vit_small'|'vit_base'|'vit_large'), or arch='custom' for an arbitrary
    DinoVisionTransformer (embed_dim, depth, num_heads given in overrides; used by the tiny CPU tests)."""
    kw = dict(HUB_KW)
    kw.update(overrides)
    vits = dinov2_vits()
    return vits.DinoVisionTransformer(**kw) if arch == 'custom' else getattr(vits, arch)(**kw)


def load_dinov2(path, arch: str = 'vit_large', dtype=torch.float32, custom: Optional[dict] = None) -> nn.Module:
    """Strict, weights-only load of a hub-format DINOv2 .pth (e.g. dinov2_vitl14_pretrain.pth). Never downloads.
    `custom` (DinoVisionTransformer kwargs) replaces the hub architecture; only the tiny-model tests use it."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist; this toolkit never downloads weights (place the file first)')
    model = build_vit('custom', **custom) if custom else build_vit(arch)
    state = torch.load(str(path), map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(dtype).eval().requires_grad_(False)


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _blocks(base) -> nn.ModuleList:
    if getattr(base, 'chunked_blocks', False):
        raise ValueError('chunked DINOv2 blocks are not supported; build with block_chunks=0 (the hub default)')
    return base.blocks


def _linear(block, m: str) -> nn.Module:
    return {'qkv': block.attn.qkv, 'proj': block.attn.proj, 'fc1': block.mlp.fc1, 'fc2': block.mlp.fc2}[m]


def block_params64(block) -> Dict[str, Optional[torch.Tensor]]:
    """float64 CPU copies of the four matrices and their biases: keys '<m>.weight' and '<m>.bias'."""
    out = {}
    for m in MATRICES:
        lin = _linear(block, m)
        out[m + '.weight'] = lin.weight.detach().cpu().to(torch.float64).clone()
        out[m + '.bias'] = None if lin.bias is None else lin.bias.detach().cpu().to(torch.float64).clone()
    return out


# --------------------------------------------------------------------------------------------------------------------
# Tied modules
# --------------------------------------------------------------------------------------------------------------------
class SharedWeights(nn.Module):
    """The matrices of one tied pair (no biases, norms or LayerScale)."""

    def __init__(self, weights: Dict[str, torch.Tensor]):
        super().__init__()
        self.w = nn.ParameterDict({m: nn.Parameter(t) for m, t in weights.items()})


class TiedLinear(nn.Module):
    """y = F.linear(x, W_s, b_u) + (alpha/r) (x A_u^T) B_u^T. W_s is the pair's shared Parameter (same object in both
    applications, so parameters() counts it once); the bias and the LoRA factors belong to this application."""

    def __init__(self, shared_weight: nn.Parameter, bias: Optional[torch.Tensor], A: Optional[torch.Tensor] = None,
                 B: Optional[torch.Tensor] = None, alpha: Optional[float] = None):
        super().__init__()
        self.shared_weight = shared_weight
        self.bias = None if bias is None else nn.Parameter(bias)
        if A is None or A.shape[0] == 0:
            self.lora_A = self.lora_B = None
            self.rank, self.scale = 0, 0.0
        else:
            self.lora_A, self.lora_B = nn.Parameter(A), nn.Parameter(B)
            self.rank = int(A.shape[0])
            self.scale = float(alpha if alpha is not None else self.rank) / self.rank

    def forward(self, x):
        y = F.linear(x, self.shared_weight, self.bias)
        if self.lora_A is not None:
            y = y + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
        return y

    def effective_weight(self) -> torch.Tensor:
        w = self.shared_weight
        return w if self.lora_A is None else w + self.scale * (self.lora_B @ self.lora_A)


def tied_application(block, shared: SharedWeights, biases: Dict[str, Optional[torch.Tensor]],
                     lora: Dict[str, Optional[Tuple[torch.Tensor, torch.Tensor]]]) -> nn.Module:
    """A copy of `block` (own norm1/norm2/ls1/ls2 and the block's own forward code) whose four Linear layers are
    replaced by TiedLinear. The original Linear weights are not copied."""
    memo = {id(_linear(block, m)): nn.Identity() for m in MATRICES}
    app = copy.deepcopy(block, memo)
    for m in MATRICES:
        A, B = lora.get(m) or (None, None)
        mod = TiedLinear(shared.w[m], biases.get(m), A, B)
        parent = app.attn if m in ('qkv', 'proj') else app.mlp
        setattr(parent, m, mod)
    return app


class Trunk(nn.Module):
    """Patch embedding + a list of applications (untied blocks are the base model's own modules) + tap indices.

    forward(x) returns the raw residual stream (B, 1 + N, d) after each tap application, in tap order. Only the
    embedding, the final norm and the applications are registered, so unique_params() counts the real trunk."""

    def __init__(self, base, apps: Sequence[nn.Module], taps: Sequence[int], spec=None,
                 shared: Sequence[nn.Module] = ()):
        super().__init__()
        if not taps or min(taps) < 1 or max(taps) > len(apps):
            raise ValueError(f'taps {tuple(taps)} outside 1..{len(apps)}')
        object.__setattr__(self, '_base', base)
        self.patch_embed = base.patch_embed
        self.cls_token = base.cls_token
        self.pos_embed = base.pos_embed
        self.mask_token = base.mask_token
        self.norm = base.norm
        self.apps = nn.ModuleList(apps)
        self.shared = nn.ModuleList(shared)
        self.taps = tuple(int(t) for t in taps)
        self.spec = spec

    @property
    def base(self):
        return self._base

    def embed(self, x):
        return self._base.prepare_tokens_with_masks(x)

    def forward(self, x):
        return run_apps(self, self.embed(x), 0)

    def unique_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def run_apps(trunk: Trunk, h, start: int, known: Optional[Dict[int, torch.Tensor]] = None) -> List[torch.Tensor]:
    """Run applications start+1..max(taps) from the stream h after `start` applications. Taps <= start come from
    `known` (tap index -> tensor), which callers fill from an identical reference prefix."""
    out = dict(known or {})
    last = max(trunk.taps)
    if start == 0 and 0 in trunk.taps:
        raise ValueError('tap 0 is not an application output')
    for i in range(start, last):
        h = trunk.apps[i](h)
        if i + 1 in trunk.taps:
            out[i + 1] = h
    missing = [t for t in trunk.taps if t not in out]
    if missing:
        raise ValueError(f'taps {missing} are inside the shared prefix but were not supplied')
    return [out[t] for t in trunk.taps]


def common_prefix(trunk: Trunk, ref: Trunk) -> int:
    """Number of leading applications that are the same module objects (so their outputs are identical)."""
    if trunk.base is not ref.base:
        return 0
    c = 0
    while c < min(len(trunk.apps), len(ref.apps)) and trunk.apps[c] is ref.apps[c]:
        c += 1
    return c


def unique_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def tap_norm(h: torch.Tensor, kind: str = 'ln', final_norm: Optional[nn.Module] = None) -> torch.Tensor:
    """'none': raw stream; 'ln': parameter-free per-token LayerNorm (the student's per-tap LN at init, eps 1e-6);
    'final': DINOv2's own final norm (as in get_intermediate_layers(norm=True))."""
    if kind == 'none':
        return h
    if kind == 'ln':
        return F.layer_norm(h, (h.shape[-1],), eps=1e-6)
    if kind == 'final':
        return final_norm(h)
    raise ValueError(kind)


# --------------------------------------------------------------------------------------------------------------------
# Variant specifications
# --------------------------------------------------------------------------------------------------------------------
RankT = Union[int, str]
MODES = ('vanilla', 'i3', 'split', 'i3split')


@dataclass(frozen=True)
class TieSpec:
    name: str
    blocks: Tuple[int, ...]                       # original block indices in application order (drops removed)
    pairs: Tuple[Tuple[int, int], ...] = ()       # tied (a, b) original block indices; a precedes b
    taps: Tuple[int, ...] = (6, 12, 18, 24)       # 1-based application indices
    rank: RankT = 32                              # int, 'full' (exactness) or 0 (pure averaging)
    mode: str = 'vanilla'                         # vanilla | i3 | split | i3split
    whiten: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'mode {self.mode!r} not in {MODES}')
        seen = [k for p in self.pairs for k in p]
        if len(seen) != len(set(seen)) or not set(seen) <= set(self.blocks):
            raise ValueError(f'pairs {self.pairs} overlap or use blocks outside {self.blocks}')
        if any(a >= b for a, b in self.pairs):
            raise ValueError('each pair must be (earlier, later)')

    @property
    def aligned(self) -> bool:
        return self.mode in ('i3', 'i3split')

    @property
    def split(self) -> bool:
        return self.mode in ('split', 'i3split')

    @property
    def label(self) -> str:
        if not self.pairs:
            return self.name
        r = 'full' if self.rank == 'full' else f'svd{int(self.rank)}'
        return f'{self.name}|{r}|{self.mode}' + ('+w' if self.whiten else '')


def adjacent_pairs(blocks: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    blocks = list(blocks)
    if len(blocks) % 2:
        raise ValueError(f'odd number of blocks to pair: {blocks}')
    return tuple((blocks[i], blocks[i + 1]) for i in range(0, len(blocks), 2))


def default_taps(n_apps: int) -> Tuple[int, ...]:
    if n_apps in PLAN_TAPS:
        return PLAN_TAPS[n_apps]
    return tuple(sorted({max(1, int(math.floor(n_apps * k / 4 + 0.5))) for k in (1, 2, 3, 4)}))


def positional_taps(blocks: Sequence[int], positions: Sequence[int]) -> Tuple[int, ...]:
    """Taps at fixed original-depth positions: the stream after original block t (0-based) is the output of the last
    kept block with index <= t, i.e. application number count(kept <= t). Used for P1b skips."""
    return tuple(sum(1 for k in blocks if k <= t) for t in positions)


def parse_pairs(text: str) -> Tuple[Tuple[int, int], ...]:
    out = []
    for item in filter(None, (s.strip() for s in text.split(','))):
        a, b = (int(v) for v in item.split('-'))
        out.append((a, b))
    return tuple(out)


def f9_pairs(depth: int = 24) -> Tuple[Tuple[int, int], ...]:
    last = (3 * depth) // 4                     # 18 for ViT-L
    last -= last % 2
    return adjacent_pairs(range(1, last + 1))


def variant(name: str, depth: int = 24, drops: Sequence[int] = (), f8_untie: Optional[Tuple[int, int]] = None,
            rank: RankT = 32, mode: str = 'vanilla', whiten: bool = False) -> TieSpec:
    """Named variants of Round 15 §1.2 / Round 17 (see module docstring). 'P<a>-<b>' ties one pair on the full
    depth; 'S<k>[+<k2>]' skips blocks with positional taps (P1b)."""
    full = tuple(range(depth))
    mid = list(range(1, depth - 1))
    kw = dict(rank=rank, mode=mode, whiten=whiten)
    if name in ('L', 'B', 'untied'):
        return TieSpec(name, full, (), default_taps(depth))
    if name == f'T{depth}':
        return TieSpec(name, full, adjacent_pairs(mid), default_taps(depth), **kw)
    if name in (f'T{depth - 2}', f'D{depth - 2}'):
        drops = tuple(sorted(int(k) for k in drops))
        if len(drops) != 2 or not set(drops) <= set(mid):
            raise ValueError(f'{name} needs 2 drops among B1..B{depth - 2} (from P1b), got {drops}')
        kept_mid = [k for k in mid if k not in drops]
        blocks = (0,) + tuple(kept_mid) + (depth - 1,)
        pairs = adjacent_pairs(kept_mid) if name.startswith('T') else ()
        return TieSpec(name, blocks, pairs, default_taps(len(blocks)), **kw)
    if name == 'F9':
        return TieSpec(name, full, f9_pairs(depth), default_taps(depth), **kw)
    if name == 'F8':
        pairs = f9_pairs(depth)
        untie = tuple(f8_untie) if f8_untie is not None else pairs[-1]
        if untie not in pairs:
            raise ValueError(f'F8 untie pair {untie} is not an F9 pair')
        return TieSpec(name, full, tuple(p for p in pairs if p != untie), default_taps(depth), **kw)
    if name.startswith('P'):
        pair = parse_pairs(name[1:])
        return TieSpec(name, full, pair, default_taps(depth), **kw)
    if name.startswith('S'):
        skip = {int(v) for v in name[1:].split('+')}
        blocks = tuple(k for k in full if k not in skip)
        return TieSpec(name, blocks, (), positional_taps(blocks, [t - 1 for t in default_taps(depth)]))
    raise ValueError(f'unknown variant {name!r}')


def plan_trunk_params(d: int, n_untied: int, n_pairs: int, rank: int, n_pos: int = 1370, patch: int = 14,
                      hidden_ratio: int = 4) -> int:
    """Round 15 §1.2 arithmetic for the trunk only (patch embed, pos-emb, CLS, mask token, final norm, blocks, LoRA),
    as a cross-check of unique_params(). One block = 12 d^2 + 15 d at mlp ratio 4; LoRA r on qkv, proj, fc1, fc2 is
    r * 16 d per application. n_pos = 37 * 37 + 1 for the hub models (img_size 518, patch 14).
    Example: T22 at r = 32 -> 2,010,112 + 2 * 12,598,272 + 136,622,080 = 163,828,736 (rows 1-3 of the §1.2 table)."""
    h = hidden_ratio * d
    matrices = 3 * d * d + d * d + h * d + d * h
    private = 2 * d + 2 * d + d + d + 3 * d + d + h + d          # norm1, norm2, ls1, ls2, biases of the 4 matrices
    lora = rank * ((d + 3 * d) + (d + d) + (d + h) + (h + d))
    embed = 3 * patch * patch * d + d + n_pos * d + d + d + 2 * d
    return embed + n_untied * (matrices + private) + n_pairs * (matrices + 2 * private) + 2 * n_pairs * lora


# --------------------------------------------------------------------------------------------------------------------
# Linear algebra
# --------------------------------------------------------------------------------------------------------------------
def psd_sqrt(C: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """S = C^(1/2) and S^-1 for a symmetric PSD C, with eigenvalues floored at 0 and ridged by eps * mean eigenvalue."""
    C = C.to(torch.float64)
    e, Q = torch.linalg.eigh((C + C.T) / 2)
    e = e.clamp_min(0)
    e = e + eps * float(e.mean()) + 1e-300
    r = e.sqrt()
    return (Q * r) @ Q.T, (Q / r) @ Q.T


def truncated_svd(X: torch.Tensor, k: Optional[int] = None, C: Optional[torch.Tensor] = None,
                  eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k (U, s, Vt) of X (float64), or of the whitened X S mapped back (Vt <- Vt S^-1) when C is given, so that
    U diag(s) Vt is the best rank-k approximation of X in ||(.) S||_F."""
    X = X.to(torch.float64)
    if C is None:
        U, s, Vt = torch.linalg.svd(X, full_matrices=False)
    else:
        S, S_inv = psd_sqrt(C, eps)
        U, s, Vt = torch.linalg.svd(X @ S, full_matrices=False)
        Vt = Vt @ S_inv
    if k is not None:
        U, s, Vt = U[:, :k], s[:k], Vt[:k]
    return U, s, Vt


def lora_factors(U, s, Vt, lo: int, hi: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(A, B) with B @ A = U[:, lo:hi] diag(s[lo:hi]) Vt[lo:hi], sqrt(s) split across the two factors."""
    hi = min(hi, s.shape[0])
    lo = min(lo, hi)
    q = s[lo:hi].sqrt()
    return q[:, None] * Vt[lo:hi], U[:, lo:hi] * q[None, :]


def resolve_rank(rank: RankT, W: torch.Tensor) -> int:
    k = min(W.shape)
    if rank == 'full':
        return k
    r = int(rank)
    if r < 0:
        raise ValueError(rank)
    return min(r, k)


def tie_matrix(Wa: torch.Tensor, Wb: torch.Tensor, rank: RankT, split: bool = False,
               Ca: Optional[torch.Tensor] = None, Cb: Optional[torch.Tensor] = None, whiten: bool = False,
               svd=None, eps: float = 1e-6):
    """Shared weight and per-application LoRA for one matrix of one pair (float64). Returns
    (W_s, (A_a, B_a) or None, (A_b, B_b) or None). `svd(target, k, C)` may be a cached replacement for
    truncated_svd, called with target in {'D', 'a', 'b'} and the number of components needed."""
    Wa, Wb = Wa.to(torch.float64), Wb.to(torch.float64)
    M, D = (Wa + Wb) / 2, Wa - Wb
    r = resolve_rank(rank, D)
    if r == 0:
        return M, None, None
    k = min(D.shape)
    if whiten and (Ca is None or Cb is None):
        raise ValueError('whitened tying needs input statistics for both applications')
    get = svd or (lambda target, n, C: truncated_svd({'D': D, 'a': D / 2, 'b': -D / 2}[target], n, C, eps))
    if split:
        n = min(2 * r, k)
        C = (Ca.to(torch.float64) + Cb.to(torch.float64)) / 2 if whiten else None
        U, s, Vt = get('D', n, C)
        Aa, Ba = lora_factors(U, s, Vt, 0, r)
        Ab, Bb = lora_factors(U, s, Vt, r, n)
        D1, D2 = Ba @ Aa, Bb @ Ab
        return M + (D2 - D1) / 2, (Aa, Ba), (Ab, -Bb)
    if whiten:
        Aa, Ba = lora_factors(*get('a', r, Ca.to(torch.float64)), 0, r)
        Ab, Bb = lora_factors(*get('b', r, Cb.to(torch.float64)), 0, r)
        return M, (Aa, Ba), (Ab, Bb)
    U, s, Vt = get('D', r, None)                 # trunc_r(D/2) = U diag(s/2) Vt
    A, B = lora_factors(U, s / 2, Vt, 0, r)
    return M, (A, B), (A.clone(), -B)


def whitened_error(E: torch.Tensor, C: torch.Tensor) -> float:
    """tr(E C E^T) = ||E C^(1/2)||_F^2 = expected squared output error for inputs with second moment C."""
    E = E.to(torch.float64)
    return float(((E @ C.to(torch.float64)) * E).sum())


def energy_captured(s: torch.Tensor, ks: Sequence[int]) -> Dict[int, float]:
    e = s.to(torch.float64) ** 2
    total = float(e.sum())
    return {k: (float(e[:k].sum()) / total if total > 0 else 1.0) for k in ks}


# --------------------------------------------------------------------------------------------------------------------
# I3 alignment
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Alignment:
    head_perm: np.ndarray            # new head i of block b <- old head head_perm[i]
    q_rot: torch.Tensor              # (H, h, h) orthogonal Q_i for q/k
    v_rot: torch.Tensor              # (H, h, h) orthogonal R_i for v/o
    mlp_perm: np.ndarray             # new hidden unit i <- old unit mlp_perm[i]
    head_score: float = 0.0
    mlp_score: float = 0.0
    info: Dict[str, float] = field(default_factory=dict)


def _head_stacks(P: Dict[str, torch.Tensor], H: int):
    Wqkv = P['qkv.weight']
    d = Wqkv.shape[1]
    hd = d // H
    Wq, Wk, Wv = Wqkv.reshape(3, H, hd, d).unbind(0)
    WoT = P['proj.weight'].reshape(d, H, hd).permute(1, 2, 0)     # (H, hd, d_out): head j's proj columns, transposed
    return torch.cat([Wq, Wk], -1), torch.cat([Wv, WoT], -1)


def _procrustes(N: torch.Tensor) -> torch.Tensor:
    """argmax_Q tr(Q N) over orthogonal Q: N = U S V^T -> Q = V U^T (batched)."""
    U, _, Vh = torch.linalg.svd(N)
    return Vh.transpose(-1, -2) @ U.transpose(-1, -2)


def compute_alignment(ref, blk, num_heads: int) -> Alignment:
    """I3 alignment of block `blk` (b) to block `ref` (a); weight similarity only, float64."""
    Pa = ref if isinstance(ref, dict) else block_params64(ref)
    Pb = blk if isinstance(blk, dict) else block_params64(blk)
    H = num_heads
    QKa, VOa = _head_stacks(Pa, H)
    QKb, VOb = _head_stacks(Pb, H)
    Nqk = torch.einsum('jpd,iqd->ijpq', QKb, QKa)                 # N[i, j] = B_j A_i^T  (h x h)
    Nvo = torch.einsum('jpd,iqd->ijpq', VOb, VOa)
    score = torch.linalg.matrix_norm(Nqk, ord='nuc') + torch.linalg.matrix_norm(Nvo, ord='nuc')
    rows, cols = linear_sum_assignment(score.numpy(), maximize=True)
    perm = cols[np.argsort(rows)]
    idx = torch.as_tensor(perm)
    ar = torch.arange(H)
    Q = _procrustes(Nqk[ar, idx])
    R = _procrustes(Nvo[ar, idx])
    S = Pa['fc1.weight'] @ Pb['fc1.weight'].T + Pa['fc2.weight'].T @ Pb['fc2.weight']
    mrows, mcols = linear_sum_assignment(S.numpy(), maximize=True)
    mperm = mcols[np.argsort(mrows)]
    return Alignment(perm, Q, R, mperm, head_score=float(score[ar, idx].sum()),
                     mlp_score=float(S[torch.arange(S.shape[0]), torch.as_tensor(mperm)].sum()),
                     info={'heads_moved': int((perm != np.arange(H)).sum()),
                           'units_moved': int((mperm != np.arange(len(mperm))).sum())})


def aligned_params(blk, al: Alignment, num_heads: int) -> Dict[str, Optional[torch.Tensor]]:
    """float64 parameters of block b after the I3 re-parameterisation (function-preserving)."""
    P = blk if isinstance(blk, dict) else block_params64(blk)
    H = num_heads
    Wqkv, bqkv = P['qkv.weight'], P['qkv.bias']
    d = Wqkv.shape[1]
    hd = d // H
    p = torch.as_tensor(al.head_perm)
    Q, R = al.q_rot.to(torch.float64), al.v_rot.to(torch.float64)
    Wq, Wk, Wv = (w[p] for w in Wqkv.reshape(3, H, hd, d).unbind(0))
    rot = lambda M_, W_: torch.einsum('iab,ibd->iad', M_, W_)
    out = dict(P)
    out['qkv.weight'] = torch.cat([rot(Q, Wq), rot(Q, Wk), rot(R, Wv)], 0).reshape(3 * d, d)
    if bqkv is not None:
        bq, bk, bv = (b[p] for b in bqkv.reshape(3, H, hd).unbind(0))
        rb = lambda M_, b_: torch.einsum('iab,ib->ia', M_, b_)
        out['qkv.bias'] = torch.cat([rb(Q, bq), rb(Q, bk), rb(R, bv)], 0).reshape(3 * d)
    WoT = P['proj.weight'].reshape(d, H, hd).permute(1, 2, 0)[p]
    out['proj.weight'] = rot(R, WoT).permute(2, 0, 1).reshape(d, d)
    mp = torch.as_tensor(al.mlp_perm)
    out['fc1.weight'] = P['fc1.weight'][mp]
    if P['fc1.bias'] is not None:
        out['fc1.bias'] = P['fc1.bias'][mp]
    out['fc2.weight'] = P['fc2.weight'][:, mp]
    return out


@torch.no_grad()
def aligned_block(blk, al: Alignment, num_heads: int) -> nn.Module:
    """An untied copy of block b carrying the aligned parameters (for function-preservation checks)."""
    P = aligned_params(blk, al, num_heads)
    new = copy.deepcopy(blk)
    for m in MATRICES:
        lin = _linear(new, m)
        lin.weight.copy_(P[m + '.weight'].to(lin.weight.dtype))
        if lin.bias is not None:
            lin.bias.copy_(P[m + '.bias'].to(lin.bias.dtype))
    return new


def align_stats(stats: Dict[str, torch.Tensor], al: Alignment, num_heads: int) -> Dict[str, torch.Tensor]:
    """Input second moments of block b expressed in its aligned coordinates: proj input z'_i = R_i z_p(i)
    (C' = T C T^T), fc2 input permuted by the MLP permutation; qkv and fc1 inputs (residual stream) unchanged."""
    out = dict(stats)
    if 'proj' in stats:
        C = stats['proj'].to(torch.float64)
        d = C.shape[0]
        H = num_heads
        hd = d // H
        p = torch.as_tensor(al.head_perm)
        Cr = C.reshape(H, hd, H, hd)[p][:, :, p]
        R = al.v_rot.to(torch.float64)
        out['proj'] = torch.einsum('iab,ibjc,jdc->iajd', R, Cr, R).reshape(d, d)
    if 'fc2' in stats:
        mp = torch.as_tensor(al.mlp_perm)
        out['fc2'] = stats['fc2'].to(torch.float64)[mp][:, mp]
    return out


def relative_distance(Pa: Dict[str, torch.Tensor], Pb: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """||W_a - W_b||_F / sqrt((||W_a||^2 + ||W_b||^2)/2) per matrix."""
    out = {}
    for m in MATRICES:
        a, b = Pa[m + '.weight'], Pb[m + '.weight']
        out[m] = float((a - b).norm() / ((a.norm() ** 2 + b.norm() ** 2) / 2).sqrt())
    return out


# --------------------------------------------------------------------------------------------------------------------
# Input statistics (for whitening and the whitened residual)
# --------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def collect_input_stats(base, images: Iterable[torch.Tensor], blocks: Sequence[int],
                        acc_dtype=torch.float32) -> Dict[int, Dict[str, torch.Tensor]]:
    """Uncentred second moments E[x x^T] of the inputs of qkv, proj, fc1, fc2 for the listed blocks, over every token
    (CLS included) of every image, on the untied model. Per-image Gram matrices are formed on the model's device and
    accumulated on the CPU in `acc_dtype`."""
    blocks = sorted(set(int(k) for k in blocks))
    if not blocks:
        return {}
    acc: Dict[int, Dict[str, torch.Tensor]] = {}
    count: Dict[int, Dict[str, int]] = {}
    handles = []

    def hook(k, m):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            g = (x.T @ x).cpu().to(acc_dtype)
            if m not in acc[k]:
                acc[k][m] = torch.zeros_like(g)
                count[k][m] = 0
            acc[k][m] += g
            count[k][m] += x.shape[0]
        return fn

    all_blocks = _blocks(base)
    for k in blocks:
        acc[k], count[k] = {}, {}
        for m in MATRICES:
            handles.append(_linear(all_blocks[k], m).register_forward_pre_hook(hook(k, m)))
    try:
        for x in images:
            h = base.prepare_tokens_with_masks(x)
            for blk in all_blocks[:blocks[-1] + 1]:
                h = blk(h)
    finally:
        for hd in handles:
            hd.remove()
    return {k: {m: acc[k][m] / count[k][m] for m in acc[k]} for k in blocks}


# --------------------------------------------------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------------------------------------------------
class TyingBuilder:
    """Builds Trunks from TieSpecs over one base DINOv2 model, caching alignments and truncated SVD factors.

    stats: optional {block: {matrix: C}} from collect_input_stats, needed for whitened tying and whitened measures.
    max_cached: SVD components cached per matrix (2 x the largest planned rank); larger ranks are recomputed."""

    def __init__(self, base, num_heads: Optional[int] = None, stats: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
                 max_cached: int = 128, eps: float = 1e-6):
        self.base = base
        self.blocks = _blocks(base)
        self.H = int(num_heads or self.blocks[0].attn.num_heads)
        self.stats = stats or {}
        self.max_cached = max_cached
        self.eps = eps
        self._align: Dict[Tuple[int, int], Alignment] = {}
        self._svd: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.depth = len(self.blocks)
        self.dtype = self.blocks[0].attn.qkv.weight.dtype
        self.device = self.blocks[0].attn.qkv.weight.device

    # -- pieces ---------------------------------------------------------------------------------------------------
    def alignment(self, a: int, b: int) -> Alignment:
        if (a, b) not in self._align:
            self._align[(a, b)] = compute_alignment(self.blocks[a], self.blocks[b], self.H)
        return self._align[(a, b)]

    def params(self, a: int, b: int, aligned: bool):
        Pa = block_params64(self.blocks[a])
        Pb = block_params64(self.blocks[b])
        if aligned:
            Pb = aligned_params(Pb, self.alignment(a, b), self.H)
        return Pa, Pb

    def pair_stats(self, a: int, b: int, aligned: bool):
        if a not in self.stats or b not in self.stats:
            return None, None
        Ca = {m: c.to(torch.float64) for m, c in self.stats[a].items()}
        Cb = {m: c.to(torch.float64) for m, c in self.stats[b].items()}
        if aligned:
            Cb = align_stats(Cb, self.alignment(a, b), self.H)
        return Ca, Cb

    def _svd_fn(self, a, b, aligned, m, D):
        def get(target, n, C):
            key = (a, b, aligned, m, target, C is not None)
            hit = self._svd.get(key)
            if hit is not None and hit[1].shape[0] >= n:
                U, s, Vt = hit
                return U[:, :n], s[:n], Vt[:n]
            X = {'D': D, 'a': D / 2, 'b': -D / 2}[target]
            if n <= self.max_cached:
                U, s, Vt = truncated_svd(X, min(self.max_cached, min(X.shape)), C, self.eps)
                self._svd[key] = (U, s, Vt)
                return U[:, :n], s[:n], Vt[:n]
            return truncated_svd(X, n, C, self.eps)
        return get

    def tie_pair(self, a: int, b: int, rank: RankT, mode: str = 'vanilla', whiten: bool = False):
        """(application a, application b, SharedWeights). float64 arithmetic, cast to the base dtype and device."""
        aligned, split = mode in ('i3', 'i3split'), mode in ('split', 'i3split')
        Pa, Pb = self.params(a, b, aligned)
        Ca, Cb = self.pair_stats(a, b, aligned) if whiten else (None, None)
        if whiten and Ca is None:
            raise ValueError(f'whitened tying of ({a}, {b}) needs input statistics for both blocks')
        # cast on the CPU first: MPS has no float64
        cast = lambda t: None if t is None else t.to(self.dtype).to(self.device).contiguous()
        shared, la, lb = {}, {}, {}
        for m in MATRICES:
            Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
            Ws, LA, LB = tie_matrix(Wa, Wb, rank, split, None if Ca is None else Ca[m], None if Cb is None else Cb[m],
                                    whiten, svd=self._svd_fn(a, b, aligned, m, Wa - Wb), eps=self.eps)
            shared[m] = cast(Ws)
            la[m] = None if LA is None else (cast(LA[0]), cast(LA[1]))
            lb[m] = None if LB is None else (cast(LB[0]), cast(LB[1]))
        sw = SharedWeights(shared)
        app_a = tied_application(self.blocks[a], sw, {m: cast(Pa[m + '.bias']) for m in MATRICES}, la)
        app_b = tied_application(self.blocks[b], sw, {m: cast(Pb[m + '.bias']) for m in MATRICES}, lb)
        return app_a, app_b, sw

    def build(self, spec: TieSpec) -> Trunk:
        if max(spec.blocks) >= self.depth:
            raise ValueError(f'{spec.label}: block index beyond depth {self.depth}')
        tied, shared = {}, []
        for a, b in spec.pairs:
            app_a, app_b, sw = self.tie_pair(a, b, spec.rank, spec.mode, spec.whiten)
            tied[a], tied[b] = app_a, app_b
            shared.append(sw)
        apps = [tied.get(k, self.blocks[k]) for k in spec.blocks]
        return Trunk(self.base, apps, spec.taps, spec, shared).requires_grad_(False)

    # -- measurements ---------------------------------------------------------------------------------------------
    def residuals(self, a: int, b: int, ranks: Sequence[RankT], modes: Sequence[str] = MODES) -> List[dict]:
        """Per matrix, rank and mode: weight residual and (if stats exist) whitened residual of both applications,
        relative to the applications' own (whitened) weight norms. Rank 0 = plain averaging."""
        rows = []
        for aligned in (False, True):
            if not any((md in ('i3', 'i3split')) == aligned for md in modes):
                continue
            Pa, Pb = self.params(a, b, aligned)
            Ca, Cb = self.pair_stats(a, b, aligned)
            wden = {} if Ca is None else {m: whitened_error(Pa[m + '.weight'], Ca[m]) +
                                          whitened_error(Pb[m + '.weight'], Cb[m]) for m in MATRICES}
            for md in modes:
                if (md in ('i3', 'i3split')) != aligned:
                    continue
                split = md in ('split', 'i3split')
                for r in ranks:
                    for m in MATRICES:
                        Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
                        Ws, LA, LB = tie_matrix(Wa, Wb, r, split, svd=self._svd_fn(a, b, aligned, m, Wa - Wb),
                                                eps=self.eps)
                        Ea = Wa - Ws - (0 if LA is None else LA[1] @ LA[0])
                        Eb = Wb - Ws - (0 if LB is None else LB[1] @ LB[0])
                        row = dict(pair=f'{a}-{b}', a=a, b=b, matrix=m, mode=md, rank=str(r),
                                   weight_num=float(Ea.norm() ** 2 + Eb.norm() ** 2),
                                   weight_den=float(Wa.norm() ** 2 + Wb.norm() ** 2))
                        row['weight_rel'] = row['weight_num'] / row['weight_den']
                        if Ca is not None:
                            row['white_num'] = whitened_error(Ea, Ca[m]) + whitened_error(Eb, Cb[m])
                            row['white_den'] = wden[m]
                            row['white_rel'] = row['white_num'] / row['white_den']
                        rows.append(row)
        return rows

    def spectrum(self, a: int, b: int, ks: Sequence[int] = (32, 64, 128), whitened: bool = True) -> List[dict]:
        """Singular-value energy of the pair difference D captured by the top k components, per matrix, with and
        without I3; whitened by (C_a + C_b)/2 when stats exist. The vanilla per-application delta is +-D/2, so its
        rank-r energy equals D's; the 2r split holds D's top 2r."""
        rows = []
        for aligned in (False, True):
            Pa, Pb = self.params(a, b, aligned)
            Ca, Cb = self.pair_stats(a, b, aligned) if whitened else (None, None)
            dist = relative_distance(Pa, Pb)
            for m in MATRICES:
                D = Pa[m + '.weight'] - Pb[m + '.weight']
                for white in ((False, True) if Ca is not None else (False,)):
                    if white:
                        S, _ = psd_sqrt((Ca[m] + Cb[m]) / 2, self.eps)
                        s = torch.linalg.svdvals(D @ S)
                    else:
                        s = torch.linalg.svdvals(D)
                    e = energy_captured(s, ks)
                    p = (s ** 2) / (s ** 2).sum()
                    row = dict(pair=f'{a}-{b}', a=a, b=b, matrix=m, aligned=aligned, whitened=white,
                               rel_diff=dist[m], sigma1=float(s[0]), n_sv=int(s.shape[0]),
                               effective_rank=float(torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum())))
                    row.update({f'energy_{k}': v for k, v in e.items()})
                    rows.append(row)
        return rows

    @torch.no_grad()
    def alignment_exactness(self, a: int, b: int, tokens: torch.Tensor) -> float:
        """max |block_b(x) - aligned_b(x)| / RMS(block_b(x)) in float64 on CPU, for token streams x (B, N, d)."""
        blk = copy.deepcopy(self.blocks[b]).cpu().double()
        al = aligned_block(blk, self.alignment(a, b), self.H)
        x = tokens.detach().cpu().double()
        y0, y1 = blk(x), al(x)
        return float((y0 - y1).abs().max() / y0.pow(2).mean().sqrt())


def describe(trunk: Trunk) -> Dict[str, object]:
    spec = trunk.spec
    return dict(label=getattr(spec, 'label', 'untied'), blocks=list(getattr(spec, 'blocks', ())),
                pairs=[list(p) for p in getattr(spec, 'pairs', ())], taps=list(trunk.taps),
                unique_params=trunk.unique_params())
