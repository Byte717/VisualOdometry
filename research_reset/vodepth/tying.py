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

Tie metric (TieSpec.tie_metric; whitened 2r split only for 'ps' / 'psc'; ALG-2 of the 2026-12-24 algorithm synthesis):
  meanC (default)     the whitened split above: one basis for D from C = (C_a + C_b)/2 (unchanged behaviour).
  ps                  "parallel-sum" tie. Per (pair, matrix), with input second moments C_u (d_in x d_in, units of
                      activation^2) ridged as C_u' = C_u + eps tr(C_u)/d_in I (eps = TieSpec.ps_eps, default 1e-4), the
                      expected output error of both applications is
                        J = sum_{u in a,b} tr(E_u C_u' E_u^T),   E_u = W_u - (W_s + Delta_u)   (units of output^2).
                      For fixed Delta_u the optimal shared matrix is W_s = [(W_a - Delta_a) C_a' + (W_b - Delta_b) C_b']
                      (C_a' + C_b')^-1, and then J = tr(F P F^T) with F = D - (Delta_a - Delta_b) and
                        P = C_a' (C_a' + C_b')^-1 C_b' = (C_a'^-1 + C_b'^-1)^-1   (the parallel sum; P <= (C_a'+C_b')/4).
                      The optimal rank-2r difference is G = Delta_a - Delta_b = trunc_2r(D P^(1/2)) P^(-1/2) (Eckart-
                      Young in the P metric), so J_PS = sum_{i>2r} sigma_i^2(D P^(1/2)). G is split into the two rank-r
                      deltas exactly as the 2r split does (Delta_a = components 1..r, Delta_b = -(components r+1..2r)),
                      then W_s follows from the formula, computed as W_s = (W_a - Delta_a + W_b - Delta_b)/2
                      + F (C_a' - C_b') (C_a' + C_b')^-1 / 2 (Cholesky solve; the correction is exactly 0 when
                      C_a' = C_b'). P = L^-1 C_a' and L^-1 C_b' multiplied, L L^T = C_a' + C_b', then symmetrised.
                      With C_a = C_b = C: P = C'/2, so G and W_s are those of meanC with the same ridge (the meanC
                      ridge eps * mean eigenvalue of C-bar equals eps tr(C)/d) to floating-point rounding.
                      Worked example (d_in = 2, r = 0): C_a = diag(1, 0.01), C_b = diag(0.01, 1), D = I: P = diag(0.0099,
                      0.0099) (0.01/1.01), (C_a + C_b)/4 = diag(0.2525, 0.2525); J_PS = tr P = 0.0198 against
                      J_meanC = tr(D C_a D^T)/4 + tr(D C_b D^T)/4 = 0.505 (W_s = M).
  psc                 centred PS: Sigma_u = C_u - mu_u mu_u^T (mu_u = E[x], the per-block input mean) replaces C_u in
                      the construction, and each application's private bias is refit b_u' = b_u + E_u mu_u, so the mean
                      output is preserved exactly: E[(W_s + Delta_u) x + b_u'] = W_u mu_u + b_u. With a free private bias
                      the expected output error is tr(E_u Sigma_u E_u^T), so psc is the joint optimum over W_s, Delta_u
                      and b_u'. Needs per-block input means (collect_input_stats(..., with_means=True)).
  pair_objective(...) evaluates sum_u E||(W_u x + b_u) - (What_u x + b_u')||^2 = sum_u [tr(E_u C_u E_u^T)
                      - 2 delta_u^T E_u mu_u + ||delta_u||^2], delta_u = b_u' - b_u, for any construction on any
                      (C_u, mu_u), e.g. held-out statistics.

Per-matrix rank maps (TieSpec.rank_map): each (pair, matrix) may have its own LoRA rank r in 0..r*, r* = floor(out in /
  (2 (out + in))) (the break-even rank: 2 r* (in + out) <= in out), or be 'untie': that matrix stays private in both
  applications (frozen full copies W_a and W_b', no LoRA, UntiedWeights) while the other matrices of the pair stay tied.
  Parameters per (pair, matrix): tied at rank r -> out in + r_a (in + out) + r_b (in + out) (r_a = r_b = r unless
  2r > min(out, in)); untied -> 2 out in. spec_trunk_params() counts a TieSpec exactly (= Trunk.unique_params()).
  Rank-map file (JSON): {"default_rank": int (optional), "pairs": {"1-2": {"qkv": 64, "fc2": "untie"}, ...},
  "note": str (optional)}; parse_rank_map / load_rank_map. The label gets '|rm' + 10 hex of the canonical map digest.

Composed pair MLP (TieSpec.mlp_plan; VOD-E024, VOD-PREREG Amendment 23; design record experiments/VOD-ALG2_design:
  HYB_derive.md §2-§3, ALG2_synthesis.md §1.2 #2 and §4). Per tied pair (a, b) with a plan entry (kappa, r1, fc2, eps,
  damp, keep), block b I3-aligned to a when the mode aligns, m = MLP hidden width, d = model width:
    K, P      kept / pruned hidden units, |K| = kappa, as block a's unit indices (the common index after alignment):
              the entry's `keep`, or the joint (lockstep) OBS path of the two applications' fc2 (widthprune.
              obs_path_joint on Sigma_u, delta_u = damp x mean diag Sigma_u): every unit but its first m - kappa
              removals. kappa = m keeps every unit in order.
    mu_u, Sigma_u   fc2-input mean (m) and population covariance (m x m, activation^2) of application u: Sigma_u =
              C_u - mu_u mu_u^T from the builder's statistics and means, or TyingBuilder(mlp_moments=...).
    fc2       ridge / Schur targets (widthprune.ridge_targets_pair = ridge_solve + ridge_apply per application):
                What_u = W2_u[:, K] + A_u,   A_u = W2_u[:, P] Sigma_u,PK (Sigma_u,KK + lam_u I)^-1,
                lam_u = eps x mean diag Sigma_u,KK,   bhat_u = b2_u + W2_u[:, P] mu_u,P - A_u mu_u,K
              (eps: the entry's, or per application validated on a fit/val split, TyingBuilder(mlp_ridge=...)).
              fc2 'untie': application u computes What_u h_K + bhat_u (private d x kappa + d).
              fc2 rank r2: the PSc tie (2r split) of (What_a, What_b) in the metrics Sigma_u,KK (ps_tie on Sigma_u,KK,
              ridge ps_eps tr(Sigma_KK)/kappa), private refit bias bhat_u + E_u mu_u,K, E_u = What_u - (W_s + Delta_u),
              so the statistics' mean output is kept exactly when fc1 is untied.
    fc1       rows K: 'untie' -> private W1_u[K]; rank r1 -> ps_tie of (W1_a[K], W1_b[K]) at r1 in the spec's metric
              (ps: uncentred C1_u = E[x x^T] of the fc1 input; psc: centred with the bias refit); private b1_u[K].
    Theorem 1 (HYB §3, verified in HYB_verify §B): for fixed K and every W_eff (d x kappa), with lam -> 0,
                E||W2_u (h - mu_u) - W_eff (h_K - mu_u,K)||^2 = S_u(K) + tr((What_u - W_eff) Sigma_u,KK (What_u -
                W_eff)^T),   S_u(K) = tr(W2_u,P (Sigma_PP - Sigma_PK Sigma_KK^-1 Sigma_KP) W2_u,P^T),
              so ridge-then-PSc is the joint optimum over (W_s, Delta_u, b_u) for fixed K; the minimum adds the PSc tail.
              Theorem 2: rows removed from fc1 can only shrink its PS tail (singular-value interlacing).
    Parameters of the pair (composed_mlp_params; spec_trunk_params = Trunk.unique_params):
                N_pair = 2 (8 d + 3 H h + kappa) + sum_x [untie_x ? 2 o_x i_x : o_x i_x + (r_a + r_b)(o_x + i_x)],
              (o, i) = qkv (3d, d), proj (d, d), fc1 (kappa, d), fc2 (d, kappa); r_a, r_b = application_ranks.
              ViT-L: one shared kept unit with fc2 untied costs 3 d + 2 + (r_a + r_b) = 3,074 + 2 r1 (HYB §2).
              kappa = m with fc1 and fc2 untied reproduces both applications' MLPs exactly (block b's aligned copy).
  Plan document (JSON): {"pairs": {"a-b": {"kappa": int, "r1": int | "untie", "fc2": int | "untie", "eps": float
  (default 0.1), "damp": float (default 0.01), "keep": [int, ...] (optional; else the joint OBS path),
  "keep_sha256": str (record only, e.g. the allocation's keep set)}}, "note": str}; alloc composed's composed.json
  carries one under "mlp_plan" (parse_mlp_plan / load_mlp_plan read both). The label gets '|mp' + 10 hex of the digest.
  A pair with an entry needs tie_metric ps or psc (input statistics with the fc2 means) and no rank-map fc1 / fc2 entry.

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
import json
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
    """The matrices of one tied pair (no biases, norms or LayerScale). A rank map may untie some matrices of the pair:
    their private full copies are held in `untied` ('<m>_a', '<m>_b'), an attribute that exists only when the pair has
    an untied matrix (so a pair without one has exactly the module structure it had before rank maps existed)."""

    def __init__(self, weights: Dict[str, torch.Tensor], untied: Optional[Dict[str, torch.Tensor]] = None):
        super().__init__()
        self.w = nn.ParameterDict({m: nn.Parameter(t) for m, t in weights.items()})
        if untied:
            self.untied = nn.ParameterDict({k: nn.Parameter(t) for k, t in untied.items()})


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
                     lora: Dict[str, Optional[Tuple[torch.Tensor, torch.Tensor]]],
                     private: Optional[Dict[str, nn.Parameter]] = None) -> nn.Module:
    """A copy of `block` (own norm1/norm2/ls1/ls2 and the block's own forward code) whose four Linear layers are
    replaced by TiedLinear. The original Linear weights are not copied. `private` {matrix: Parameter}: matrices a rank
    map unties; their TiedLinear carries that application's own full matrix (no LoRA) instead of the shared one."""
    memo = {id(_linear(block, m)): nn.Identity() for m in MATRICES}
    app = copy.deepcopy(block, memo)
    for m in MATRICES:
        A, B = lora.get(m) or (None, None)
        if private and m in private:
            mod = TiedLinear(private[m], biases.get(m))
        else:
            mod = TiedLinear(shared.w[m], biases.get(m), A, B)
        parent = app.attn if m in ('qkv', 'proj') else app.mlp
        setattr(parent, m, mod)
    return app


class ComposedMLP(nn.Module):
    """A composed pair MLP application (module docstring "Composed pair MLP"): fc1 (kappa x d: TiedLinear on the
    pair's shared kept rows with this application's bias and LoRA, or its private rows), the block's own activation
    and dropout, fc2 (d x kappa: TiedLinear on the shared PSc matrix with this application's refit bias and LoRA, or
    its private ridge targets). forward is DINOv2's Mlp.forward (fc1, act, drop, fc2, drop) at width kappa."""

    def __init__(self, fc1: nn.Module, act: nn.Module, fc2: nn.Module, drop: nn.Module, kappa: int,
                 keep_sha256: str = ''):
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = fc1, act, fc2, drop
        self.kappa = int(kappa)
        self.keep_sha256 = keep_sha256

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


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
TIE_METRICS = ('meanC', 'ps', 'psc')              # module docstring "Tie metric"
PS_EPS = 1e-4                                     # default ridge of the PS / PSc statistics (eps tr(C)/d I)
UNTIE = 'untie'                                   # rank-map value: the matrix stays private in both applications
RankMapT = Tuple[Tuple[Tuple[int, int], str, Union[int, str]], ...]


def _rank_map_value(v, where: str) -> Union[int, str]:
    if v == UNTIE:
        return UNTIE
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f'rank map {where}: rank must be an integer >= 0 or {UNTIE!r}, got {v!r}')
    return int(v)


def _pair_key(p) -> Tuple[int, int]:
    if isinstance(p, str):
        parts = p.split('-')
        if len(parts) != 2 or not all(s.strip().isdigit() for s in parts):
            raise ValueError(f'rank map pair {p!r} is not "a-b"')
        return int(parts[0]), int(parts[1])
    a, b = p
    return int(a), int(b)


def normalise_rank_map(rank_map) -> RankMapT:
    """Canonical rank-map entries ((a, b), matrix, rank | 'untie'), sorted by pair then MATRICES order. Accepts the
    canonical tuple, or a mapping {(a, b) | 'a-b': {matrix: rank | 'untie'}}."""
    if not rank_map:
        return ()
    items = []
    if isinstance(rank_map, dict):
        for p, row in rank_map.items():
            if not isinstance(row, dict):
                raise ValueError(f'rank map pair {p!r}: expected {{matrix: rank}}, got {row!r}')
            for m, v in row.items():
                items.append((_pair_key(p), m, v))
    else:
        for e in rank_map:
            p, m, v = e
            items.append((_pair_key(p), m, v))
    out, seen = [], set()
    for p, m, v in items:
        if m not in MATRICES:
            raise ValueError(f'rank map pair {p[0]}-{p[1]}: unknown matrix {m!r} (one of {MATRICES})')
        if (p, m) in seen:
            raise ValueError(f'rank map lists pair {p[0]}-{p[1]} matrix {m} twice')
        seen.add((p, m))
        out.append((p, m, _rank_map_value(v, f'pair {p[0]}-{p[1]} matrix {m}')))
    return tuple(sorted(out, key=lambda e: (e[0], MATRICES.index(e[1]))))


def rank_map_digest(rank_map: RankMapT) -> str:
    """sha256 of the canonical entries (JSON): equal maps give equal digests whatever the file layout."""
    rows = [[f'{a}-{b}', m, v] for (a, b), m, v in normalise_rank_map(rank_map)]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def parse_rank_map(obj) -> Tuple[Optional[int], RankMapT]:
    """A rank-map document {"default_rank": int (optional), "pairs": {"a-b": {matrix: rank | "untie"}},
    "note": str (optional)} -> (default_rank or None, canonical entries). Unknown keys are refused."""
    if not isinstance(obj, dict):
        raise ValueError('rank map: expected a JSON object')
    extra = set(obj) - {'default_rank', 'pairs', 'note'}
    if extra:
        raise ValueError(f'rank map: unknown keys {sorted(extra)} (allowed: default_rank, pairs, note)')
    if 'pairs' not in obj or not isinstance(obj['pairs'], dict):
        raise ValueError('rank map: "pairs" must be an object {"a-b": {matrix: rank | "untie"}}')
    default = obj.get('default_rank')
    if default is not None:
        if isinstance(default, bool) or not isinstance(default, int) or default < 0:
            raise ValueError(f'rank map: default_rank must be an integer >= 0, got {default!r}')
        default = int(default)
    return default, normalise_rank_map(obj['pairs'])


def load_rank_map(path) -> Tuple[Optional[int], RankMapT, str]:
    """parse_rank_map of a JSON file; also returns the file's sha256 (bytes as stored)."""
    path = Path(path)
    data = path.read_bytes()
    try:
        obj = json.loads(data.decode())
    except ValueError as e:
        raise ValueError(f'{path}: not a JSON rank map ({e})') from None
    default, entries = parse_rank_map(obj)
    return default, entries, hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# Composed pair-MLP plans (module docstring "Composed pair MLP")
# --------------------------------------------------------------------------------------------------------------------
COMPOSED_RIDGE_EPS = 0.1                          # Amendment 23 (E024): fc2 ridge / Schur targets, lam = eps mean diag
COMPOSED_OBS_DAMP = 1e-2                          # joint OBS damping (= widthprune.OBS_DAMP)
MLP_PLAN_KEYS = ('kappa', 'r1', 'fc2', 'eps', 'damp', 'keep', 'keep_sha256')


@dataclass(frozen=True)
class MlpPlanEntry:
    """One composed pair MLP: kept width kappa, fc1 PS rank r1 or 'untie', fc2 PSc rank on the ridge targets or 'untie'
    (private targets), fc2 ridge eps, joint-OBS damping and (optional) the kept unit indices (sorted, block a's
    coordinates; None = the builder's joint OBS path)."""
    pair: Tuple[int, int]
    kappa: int
    r1: Union[int, str]
    fc2: Union[int, str]
    eps: float = COMPOSED_RIDGE_EPS
    damp: float = COMPOSED_OBS_DAMP
    keep: Optional[Tuple[int, ...]] = None

    def row(self) -> list:
        return [f'{self.pair[0]}-{self.pair[1]}', self.kappa, self.r1, self.fc2, float(self.eps), float(self.damp),
                None if self.keep is None else list(self.keep)]


def keep_sha256(keep) -> str:
    """sha256 of kept unit indices (sorted, int64 little-endian bytes); accepts indices or a boolean mask."""
    a = np.asarray(keep.cpu() if isinstance(keep, torch.Tensor) else keep)
    if a.dtype == bool:
        a = np.nonzero(a)[0]
    return hashlib.sha256(np.sort(a.astype('<i8')).tobytes()).hexdigest()


def _mlp_entry(p, row, where: str) -> MlpPlanEntry:
    if isinstance(row, MlpPlanEntry):
        row = dict(kappa=row.kappa, r1=row.r1, fc2=row.fc2, eps=row.eps, damp=row.damp, keep=row.keep)
    if not isinstance(row, dict):
        raise ValueError(f'mlp plan {where}: expected {{kappa, r1, fc2, ...}}, got {row!r}')
    extra = set(row) - set(MLP_PLAN_KEYS)
    if extra:
        raise ValueError(f'mlp plan {where}: unknown keys {sorted(extra)} (allowed: {list(MLP_PLAN_KEYS)})')
    missing = [k for k in ('kappa', 'r1', 'fc2') if k not in row]
    if missing:
        raise ValueError(f'mlp plan {where}: missing {missing}')
    kappa = row['kappa']
    if isinstance(kappa, bool) or not isinstance(kappa, int) or kappa < 1:
        raise ValueError(f'mlp plan {where}: kappa must be an integer >= 1, got {kappa!r}')
    r1 = _rank_map_value(row['r1'], f'{where} fc1')
    r2 = _rank_map_value(row['fc2'], f'{where} fc2')
    eps = row.get('eps', COMPOSED_RIDGE_EPS)
    damp = row.get('damp', COMPOSED_OBS_DAMP)
    for name, v, lo in (('eps', eps, 0.0), ('damp', damp, None)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or \
                (v < lo if lo is not None else v <= 0):
            raise ValueError(f'mlp plan {where}: {name} must be a finite number {">= 0" if lo is not None else "> 0"}'
                             f', got {v!r}')
    keep = row.get('keep')
    if keep is not None:
        ks = [int(k) for k in keep]
        if any(isinstance(k, bool) or int(k) != k for k in keep) or ks != sorted(set(ks)) or (ks and ks[0] < 0):
            raise ValueError(f'mlp plan {where}: keep must be sorted distinct unit indices >= 0')
        if len(ks) != kappa:
            raise ValueError(f'mlp plan {where}: keep lists {len(ks)} units, kappa is {kappa}')
        if row.get('keep_sha256') and row['keep_sha256'] != keep_sha256(ks):
            raise ValueError(f'mlp plan {where}: keep_sha256 does not match the listed keep set')
        keep = tuple(ks)
    return MlpPlanEntry(p, int(kappa), r1, r2, float(eps), float(damp), keep)


def normalise_mlp_plan(plan) -> Tuple[MlpPlanEntry, ...]:
    """Canonical composed-MLP plan entries sorted by pair. Accepts entries, or a mapping {(a, b) | 'a-b': {kappa, r1,
    fc2, eps, damp, keep, keep_sha256 (record only)}}."""
    if not plan:
        return ()
    items = []
    if isinstance(plan, dict):
        for p, row in plan.items():
            items.append((_pair_key(p), row))
    else:
        for e in plan:
            if not isinstance(e, MlpPlanEntry):
                raise ValueError(f'mlp plan: expected MlpPlanEntry entries or a mapping, got {e!r}')
            items.append((_pair_key(e.pair), e))
    out, seen = [], set()
    for p, row in items:
        if p in seen:
            raise ValueError(f'mlp plan lists pair {p[0]}-{p[1]} twice')
        seen.add(p)
        out.append(_mlp_entry(p, row, f'pair {p[0]}-{p[1]}'))
    return tuple(sorted(out, key=lambda e: e.pair))


def mlp_plan_digest(plan) -> str:
    """sha256 of the canonical entries (JSON rows [pair, kappa, r1, fc2, eps, damp, keep | null])."""
    rows = [e.row() for e in normalise_mlp_plan(plan)]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def mlp_plan_doc(plan, note: Optional[str] = None) -> dict:
    """The JSON document of a plan (parse_mlp_plan's schema)."""
    pairs = {}
    for e in normalise_mlp_plan(plan):
        row = dict(kappa=e.kappa, r1=e.r1, fc2=e.fc2, eps=e.eps, damp=e.damp)
        if e.keep is not None:
            row.update(keep=list(e.keep), keep_sha256=keep_sha256(e.keep))
        pairs[f'{e.pair[0]}-{e.pair[1]}'] = row
    return dict(pairs=pairs, **({'note': note} if note else {}))


def parse_mlp_plan(obj) -> Tuple[MlpPlanEntry, ...]:
    """A plan document {"pairs": {"a-b": {...}}, "note": str} or a composed.json carrying one under "mlp_plan" (its
    other keys are records) -> canonical entries. Unknown keys of the plan document are refused."""
    if not isinstance(obj, dict):
        raise ValueError('mlp plan: expected a JSON object')
    if 'mlp_plan' in obj:
        obj = obj['mlp_plan']
        if not isinstance(obj, dict):
            raise ValueError('mlp plan: "mlp_plan" must be an object')
    extra = set(obj) - {'pairs', 'note'}
    if extra:
        raise ValueError(f'mlp plan: unknown keys {sorted(extra)} (allowed: pairs, note)')
    if not isinstance(obj.get('pairs'), dict):
        raise ValueError('mlp plan: "pairs" must be an object {"a-b": {kappa, r1, fc2, ...}}')
    return normalise_mlp_plan(obj['pairs'])


def load_mlp_plan(path) -> Tuple[Tuple[MlpPlanEntry, ...], str]:
    """parse_mlp_plan of a JSON file; also returns the file's sha256 (bytes as stored)."""
    path = Path(path)
    data = path.read_bytes()
    try:
        obj = json.loads(data.decode())
    except ValueError as e:
        raise ValueError(f'{path}: not a JSON mlp plan ({e})') from None
    return parse_mlp_plan(obj), hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class TieSpec:
    name: str
    blocks: Tuple[int, ...]                       # original block indices in application order (drops removed)
    pairs: Tuple[Tuple[int, int], ...] = ()       # tied (a, b) original block indices; a precedes b
    taps: Tuple[int, ...] = (6, 12, 18, 24)       # 1-based application indices
    rank: RankT = 32                              # int, 'full' (exactness) or 0 (pure averaging)
    mode: str = 'vanilla'                         # vanilla | i3 | split | i3split
    whiten: bool = False
    tie_metric: str = 'meanC'                     # meanC | ps | psc (module docstring "Tie metric")
    ps_eps: float = PS_EPS                        # ps / psc ridge: C_u + ps_eps tr(C_u)/d I
    rank_map: RankMapT = ()                       # per-(pair, matrix) rank or 'untie'; others use `rank`
    mlp_plan: Tuple[MlpPlanEntry, ...] = ()       # composed pair MLPs (module docstring "Composed pair MLP")

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'mode {self.mode!r} not in {MODES}')
        seen = [k for p in self.pairs for k in p]
        if len(seen) != len(set(seen)) or not set(seen) <= set(self.blocks):
            raise ValueError(f'pairs {self.pairs} overlap or use blocks outside {self.blocks}')
        if any(a >= b for a, b in self.pairs):
            raise ValueError('each pair must be (earlier, later)')
        if self.tie_metric not in TIE_METRICS:
            raise ValueError(f'tie_metric {self.tie_metric!r} not in {TIE_METRICS}')
        if not (isinstance(self.ps_eps, (int, float)) and math.isfinite(self.ps_eps) and self.ps_eps > 0):
            raise ValueError(f'ps_eps must be a finite number > 0, got {self.ps_eps!r}')
        if self.tie_metric != 'meanC' and self.pairs:
            if not self.whiten:
                raise ValueError(f'tie_metric {self.tie_metric!r} needs input statistics: whiten=True')
            if not self.split:
                raise ValueError(f'tie_metric {self.tie_metric!r} is defined for the 2r split (mode split or '
                                 f'i3split), got mode {self.mode!r}')
        rm = normalise_rank_map(self.rank_map)
        object.__setattr__(self, 'rank_map', rm)
        bad = sorted({p for p, _, _ in rm if p not in set(self.pairs)})
        if bad:
            raise ValueError(f'rank map pairs {bad} are not tied pairs of {self.name} {self.pairs}')
        if self.mlp_plan:
            mp = normalise_mlp_plan(self.mlp_plan)
            object.__setattr__(self, 'mlp_plan', mp)
            bad = sorted({e.pair for e in mp if e.pair not in set(self.pairs)})
            if bad:
                raise ValueError(f'mlp plan pairs {bad} are not tied pairs of {self.name} {self.pairs}')
            if self.tie_metric not in ('ps', 'psc'):
                raise ValueError(f'a composed pair MLP (mlp plan) needs tie_metric ps or psc (input statistics with '
                                 f'the fc2 means), got {self.tie_metric!r}')
            clash = sorted({(p, m) for p, m, _ in rm if m in ('fc1', 'fc2') and p in {e.pair for e in mp}})
            if clash:
                raise ValueError(f'rank map entries {clash} name fc1 / fc2 of composed pairs; the mlp plan sets them')

    def mlp_entry(self, a: int, b: int) -> Optional[MlpPlanEntry]:
        """The composed-MLP plan entry of pair (a, b), or None (standard tied fc1 / fc2)."""
        for e in self.mlp_plan:
            if e.pair == (a, b):
                return e
        return None

    @property
    def mlp_plan_digest(self) -> Optional[str]:
        return mlp_plan_digest(self.mlp_plan) if self.mlp_plan else None

    @property
    def aligned(self) -> bool:
        return self.mode in ('i3', 'i3split')

    @property
    def split(self) -> bool:
        return self.mode in ('split', 'i3split')

    @property
    def rank_map_digest(self) -> Optional[str]:
        return rank_map_digest(self.rank_map) if self.rank_map else None

    def pair_ranks(self, a: int, b: int) -> Optional[Dict[str, RankT]]:
        """{matrix: rank | 'untie'} of pair (a, b) when the spec has a rank map, else None (uniform `rank`)."""
        if not self.rank_map:
            return None
        out: Dict[str, RankT] = {m: self.rank for m in MATRICES}
        out.update({m: v for p, m, v in self.rank_map if p == (a, b)})
        return out

    @property
    def label(self) -> str:
        if not self.pairs:
            return self.name
        r = 'full' if self.rank == 'full' else f'svd{int(self.rank)}'
        out = f'{self.name}|{r}|{self.mode}' + ('+w' if self.whiten else '')
        if self.tie_metric != 'meanC':
            out += f'+{self.tie_metric}@{self.ps_eps:g}'
        if self.rank_map:
            out += f'|rm{self.rank_map_digest[:10]}'
        if self.mlp_plan:
            out += f'|mp{self.mlp_plan_digest[:10]}'
        return out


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
            rank: RankT = 32, mode: str = 'vanilla', whiten: bool = False, tie_metric: str = 'meanC',
            ps_eps: float = PS_EPS, rank_map=(), mlp_plan=()) -> TieSpec:
    """Named variants of Round 15 §1.2 / Round 17 (see module docstring). 'P<a>-<b>' ties one pair on the full
    depth; 'S<k>[+<k2>]' skips blocks with positional taps (P1b). tie_metric / ps_eps / rank_map / mlp_plan apply to
    tied variants only (module docstring "Tie metric", "Per-matrix rank maps" and "Composed pair MLP")."""
    full = tuple(range(depth))
    mid = list(range(1, depth - 1))
    kw = dict(rank=rank, mode=mode, whiten=whiten, tie_metric=tie_metric, ps_eps=ps_eps, rank_map=rank_map)
    if mlp_plan:                                  # only when given: the TieSpec of every other call is unchanged
        kw['mlp_plan'] = mlp_plan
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


def matrix_shapes(d: int, hidden: Optional[int] = None) -> Dict[str, Tuple[int, int]]:
    """(out, in) of qkv, proj, fc1, fc2 for width d and MLP width `hidden` (default 4 d)."""
    h = 4 * d if hidden is None else int(hidden)
    return {'qkv': (3 * d, d), 'proj': (d, d), 'fc1': (h, d), 'fc2': (d, h)}


def break_even_rank(out: int, inp: int) -> int:
    """r* = floor(out in / (2 (out + in))): the largest LoRA rank whose two applications (2 r (in + out)) cost no more
    than untying the matrix (one more out x in). ViT-L: qkv 384, proj 256, fc1 and fc2 409."""
    return (out * inp) // (2 * (out + inp))


def application_ranks(rank: RankT, out: int, inp: int, split: bool) -> Tuple[int, int]:
    """LoRA ranks (r_a, r_b) that tie_matrix / ps_tie give the two applications for a requested rank: r is capped at
    k = min(out, in); the 2r split holds components 1..r (a) and r+1..min(2r, k) (b)."""
    k = min(out, inp)
    r = k if rank == 'full' else min(int(rank), k)
    if r == 0:
        return 0, 0
    if split:
        return r, min(2 * r, k) - r
    return r, r


def check_rank_map_caps(spec: TieSpec, d: int, hidden: Optional[int] = None) -> None:
    """Raise unless every (pair, matrix) rank of a rank-mapped spec (listed or the default `rank`) is an integer in
    0..r* or 'untie' (the rule TyingBuilder.tie_pair enforces, same message), from the matrix shapes alone, so a
    runner can refuse a bad map before any expensive work. No-op without a rank map. fc1 / fc2 of a composed pair are
    the mlp plan's (check_mlp_plan)."""
    if not spec.rank_map:
        return
    shapes = matrix_shapes(d, hidden)
    for a, b in spec.pairs:
        composed = spec.mlp_entry(a, b) is not None
        for m, rm in spec.pair_ranks(a, b).items():
            if rm == UNTIE or (composed and m in ('fc1', 'fc2')):
                continue
            cap = break_even_rank(*shapes[m])
            if isinstance(rm, bool) or not isinstance(rm, int) or not 0 <= rm <= cap:
                raise ValueError(f'rank map ({a}, {b}) {m}: rank {rm!r} outside 0..{cap} (r* = out in / (2 (out + '
                                 f'in)) for {shapes[m]}; use "untie" above it)')


def composed_mlp_params(d: int, kappa: int, r1: RankT, fc2: RankT, split: bool = True) -> Dict[str, int]:
    """Parameters of one composed pair MLP (module docstring "Composed pair MLP"): 'weights' (fc1 rows K shared or
    two private copies, fc2 shared or two private copies), 'biases' (both applications' private fc1 (kappa) and fc2
    (d) biases), 'lora_a' / 'lora_b' (each application's fc1 and fc2 LoRA: application_ranks of (kappa, d) and
    (d, kappa)) and 'total'. Worked example (ViT-L d 1024, kappa 3072, r1 250, fc2 untie): fc1 3,145,728 + 2 x 250 x
    4,096 = 2,048,000 LoRA; fc2 2 x 3,145,728; biases 2 (3,072 + 1,024): total 11,493,376 (HYB_verify §A)."""
    weights, la, lb = 0, 0, 0
    for r, (o, i) in ((r1, (kappa, d)), (fc2, (d, kappa))):
        if r == UNTIE:
            weights += 2 * o * i
            continue
        weights += o * i
        ra, rb = application_ranks(r, o, i, split)
        la += ra * (o + i)
        lb += rb * (o + i)
    biases = 2 * (kappa + d)
    return dict(weights=weights, biases=biases, lora_a=la, lora_b=lb, total=weights + biases + la + lb)


def check_mlp_plan(spec: TieSpec, d: int, hidden: Optional[int] = None) -> None:
    """Raise unless every composed-MLP entry fits the model: 1 <= kappa <= m, kept indices < m, fc1 rank in
    0..r*(kappa, d) and fc2 rank in 0..r*(d, kappa) or 'untie' (TyingBuilder.tie_pair applies the same rule and
    message). No-op without a plan."""
    h = matrix_shapes(d, hidden)['fc1'][0]
    for e in spec.mlp_plan:
        a, b = e.pair
        if not 1 <= e.kappa <= h:
            raise ValueError(f'mlp plan ({a}, {b}): kappa {e.kappa} outside 1..{h}')
        if e.keep is not None and (len(e.keep) != e.kappa or max(e.keep) >= h):
            raise ValueError(f'mlp plan ({a}, {b}): keep set does not fit kappa {e.kappa} / MLP width {h}')
        for m, r, (o, i) in (('fc1', e.r1, (e.kappa, d)), ('fc2', e.fc2, (d, e.kappa))):
            if r == UNTIE:
                continue
            cap = break_even_rank(o, i)
            if not 0 <= r <= cap:
                raise ValueError(f'mlp plan ({a}, {b}) {m}: rank {r!r} outside 0..{cap} (r* = out in / (2 (out + in)) '
                                 f'for {(o, i)}; use "untie" above it)')


def spec_lora_params(spec: TieSpec, d: int, hidden: Optional[int] = None) -> Dict[int, int]:
    """LoRA parameters of each tied application {original block: count} for a TieSpec (rank map and composed pair
    MLPs included)."""
    shapes = matrix_shapes(d, hidden)
    out: Dict[int, int] = {}
    for a, b in spec.pairs:
        ranks = spec.pair_ranks(a, b) or {m: spec.rank for m in MATRICES}
        e = spec.mlp_entry(a, b)
        na = nb = 0
        for m, (o, i) in shapes.items():
            if ranks[m] == UNTIE or (e is not None and m in ('fc1', 'fc2')):
                continue
            ra, rb = application_ranks(ranks[m], o, i, spec.split)
            na += ra * (o + i)
            nb += rb * (o + i)
        if e is not None:
            c = composed_mlp_params(d, e.kappa, e.r1, e.fc2, spec.split)
            na += c['lora_a']
            nb += c['lora_b']
        out[a], out[b] = na, nb
    return out


def spec_trunk_params(spec: TieSpec, d: int, hidden: Optional[int] = None, n_pos: int = 1370,
                      patch: int = 14) -> int:
    """Exact unique trunk parameters of a TieSpec (= TyingBuilder(base).build(spec).unique_params()): embedding as in
    plan_trunk_params; every untied application of spec.blocks a full block; per tied pair the two applications'
    private norms / LayerScale / biases, and per matrix either the shared out x in plus both LoRAs, or (rank map
    'untie') two private out x in. Equals plan_trunk_params for a uniform rank r <= min(out, in)/2. A composed pair
    MLP (mlp plan) replaces the pair's fc1 / fc2 terms and its fc1 biases (N_pair, module docstring)."""
    shapes = matrix_shapes(d, hidden)
    h = shapes['fc1'][0]
    matrices = sum(o * i for o, i in shapes.values())
    private = 2 * d + 2 * d + d + d + 3 * d + d + h + d
    embed = 3 * patch * patch * d + d + n_pos * d + d + d + 2 * d
    tied = {k for p in spec.pairs for k in p}
    total = embed + sum(matrices + private for k in spec.blocks if k not in tied)
    for a, b in spec.pairs:
        ranks = spec.pair_ranks(a, b) or {m: spec.rank for m in MATRICES}
        e = spec.mlp_entry(a, b)
        if e is not None:
            # norms, LayerScale, qkv / proj biases of both applications, then the composed MLP without its LoRA
            c = composed_mlp_params(d, e.kappa, e.r1, e.fc2, spec.split)
            total += 2 * (private - h - d) + c['weights'] + c['biases']
            for m in ('qkv', 'proj'):
                o, i = shapes[m]
                total += 2 * o * i if ranks[m] == UNTIE else o * i
            continue
        total += 2 * private
        for m, (o, i) in shapes.items():
            total += 2 * o * i if ranks[m] == UNTIE else o * i
    return total + sum(spec_lora_params(spec, d, hidden).values())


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
# PS / PSc tie of one (pair, matrix) and the pair objective (module docstring "Tie metric"); pure functions, float64
# --------------------------------------------------------------------------------------------------------------------
def ridge_moment(C: torch.Tensor, eps: float) -> Tuple[torch.Tensor, float]:
    """(C + lam I, lam) with lam = eps tr(C)/d on the symmetrised float64 C (eps * the mean eigenvalue)."""
    C = C.to(torch.float64)
    C = (C + C.T) / 2
    d = C.shape[0]
    tr = float(torch.trace(C))
    if not math.isfinite(tr) or tr <= 0:
        raise ValueError(f'input second moment has trace {tr}: cannot ridge it (no input energy?)')
    lam = float(eps) * tr / d
    return C + lam * torch.eye(d, dtype=torch.float64), lam


def ridge_spd(C: torch.Tensor, eps: float) -> Tuple[torch.Tensor, float, bool]:
    """ridge_moment, checked to be numerically positive definite (Cholesky). Statistics accumulated in fp32, or centred
    as C - mu mu^T, can carry negative eigenvalues of rounding size that a small ridge does not cover; then C is first
    projected onto the PSD cone (eigenvalues clamped at 0, as psd_sqrt does for meanC) and ridged again.
    Returns (C', lam, projected)."""
    Cr, lam = ridge_moment(C, eps)
    if int(torch.linalg.cholesky_ex(Cr)[1]) == 0:
        return Cr, lam, False
    C = C.to(torch.float64)
    e, Q = torch.linalg.eigh((C + C.T) / 2)
    Cr, lam = ridge_moment((Q * e.clamp_min(0)) @ Q.T, eps)
    return Cr, lam, True


def parallel_sum(Ca: torch.Tensor, Cb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(P, L): P = C_a (C_a + C_b)^-1 C_b = (C_a^-1 + C_b^-1)^-1 for SPD C_a, C_b, computed as (L^-1 C_a)^T (L^-1 C_b)
    with L L^T = C_a + C_b (Cholesky; no subtraction of large terms) and symmetrised. L is returned for later solves."""
    Ca, Cb = Ca.to(torch.float64), Cb.to(torch.float64)
    L = torch.linalg.cholesky(Ca + Cb)
    Y = torch.linalg.solve_triangular(L, Ca, upper=False)
    Z = torch.linalg.solve_triangular(L, Cb, upper=False)
    P = Y.T @ Z
    return (P + P.T) / 2, L


def _spd_sqrt_pair(P: torch.Tensor, floor: float = 1e-15) -> Tuple[torch.Tensor, torch.Tensor]:
    """P^(1/2), P^(-1/2) of an SPD P (eigenvalues floored at `floor` x the largest, against rounding only)."""
    e, Q = torch.linalg.eigh(P)
    top = float(e.max())
    if not math.isfinite(top) or top <= 0:
        raise ValueError('parallel sum is not positive definite')
    r = e.clamp_min(floor * top).sqrt()
    return (Q * r) @ Q.T, (Q / r) @ Q.T


@dataclass
class PairTie:
    """One (pair, matrix) construction: application u computes (W_s + B_u A_u) x + b_u + bias_shift_u.
    lora_u = (A_u, B_u) (r_u x in, out x r_u) or None; bias_shift_u = b_u' - b_u (psc) or None (bias unchanged)."""
    Ws: torch.Tensor
    lora_a: Optional[Tuple[torch.Tensor, torch.Tensor]]
    lora_b: Optional[Tuple[torch.Tensor, torch.Tensor]]
    bias_shift_a: Optional[torch.Tensor] = None
    bias_shift_b: Optional[torch.Tensor] = None
    info: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_tie_matrix(cls, out, info: Optional[dict] = None) -> 'PairTie':
        """Wrap tie_matrix's (W_s, (A_a, B_a) | None, (A_b, B_b) | None)."""
        Ws, la, lb = out
        return cls(Ws, la, lb, None, None, dict(info or {}))

    def delta(self, u: str) -> torch.Tensor:
        lora = {'a': self.lora_a, 'b': self.lora_b}[u]
        if lora is None or lora[0].shape[0] == 0:
            return torch.zeros_like(self.Ws, dtype=torch.float64)
        return lora[1].to(torch.float64) @ lora[0].to(torch.float64)

    def effective(self, u: str) -> torch.Tensor:
        return self.Ws.to(torch.float64) + self.delta(u)

    def bias_shift(self, u: str) -> Optional[torch.Tensor]:
        return {'a': self.bias_shift_a, 'b': self.bias_shift_b}[u]


def ps_tie(Wa: torch.Tensor, Wb: torch.Tensor, rank: RankT, Ca: torch.Tensor, Cb: torch.Tensor,
           eps: float = PS_EPS, mu_a: Optional[torch.Tensor] = None, mu_b: Optional[torch.Tensor] = None,
           centred: bool = False) -> PairTie:
    """The PS (centred=False) or PSc (centred=True) tie of one (pair, matrix) with the 2r split (module docstring).
    Wa, Wb: out x in (block b already I3-aligned if alignment is used); Ca, Cb: uncentred input second moments E[x x^T]
    (in x in) of the two applications; mu_a, mu_b: input means E[x] (needed for psc). float64 throughout.
    info: metric, eps, ridges, psd_projected_a/b (ridge_spd fell back to the PSD projection), rank, components,
    J = the objective on the ridged construction statistics (sum_{i>2r} sigma_i^2(D P^(1/2)); centred for psc),
    J_total = sum_i sigma_i^2(D P^(1/2)) (the objective of the difference with no LoRA, i.e. rank 0)."""
    Wa, Wb = Wa.to(torch.float64), Wb.to(torch.float64)
    D = Wa - Wb
    n_out, n_in = D.shape
    for C, u in ((Ca, 'a'), (Cb, 'b')):
        if C is None or tuple(C.shape) != (n_in, n_in):
            raise ValueError(f'ps_tie: C_{u} must be {n_in} x {n_in}, got {None if C is None else tuple(C.shape)}')
    Ca, Cb = Ca.to(torch.float64), Cb.to(torch.float64)
    if centred:
        if mu_a is None or mu_b is None:
            raise ValueError('psc (centred PS) needs the input means mu_a and mu_b of both applications')
        mu_a, mu_b = mu_a.to(torch.float64).reshape(-1), mu_b.to(torch.float64).reshape(-1)
        if mu_a.shape[0] != n_in or mu_b.shape[0] != n_in:
            raise ValueError(f'ps_tie: input means must have {n_in} entries')
        Ca, Cb = Ca - torch.outer(mu_a, mu_a), Cb - torch.outer(mu_b, mu_b)
    Ca, lam_a, proj_a = ridge_spd(Ca, eps)
    Cb, lam_b, proj_b = ridge_spd(Cb, eps)
    P, L = parallel_sum(Ca, Cb)
    Cdiff = Ca - Cb                               # kept for the W_s solve; the d_in^2 inputs are freed early
    del Ca, Cb
    r = resolve_rank(rank, D)
    n = min(2 * r, min(D.shape))
    Ph, Pih = _spd_sqrt_pair(P)
    del P
    U, s, Vt = torch.linalg.svd(D @ Ph, full_matrices=False)
    del Ph
    la = lb = None
    Da = Db = torch.zeros_like(D)
    if n > 0:
        Vt = Vt[:n] @ Pih                         # G = U_n diag(s_n) Vt_n P^-1/2 = trunc_2r(D P^1/2) P^-1/2
        Aa, Ba = lora_factors(U, s, Vt, 0, r)
        Ab, Bb = lora_factors(U, s, Vt, r, n)
        Da, Db = Ba @ Aa, -(Bb @ Ab)
        la, lb = (Aa, Ba), (Ab, -Bb)
    del Pih
    F = D - (Da - Db)
    # W_s = [(W_a - Da) C_a + (W_b - Db) C_b] (C_a + C_b)^-1 = mid + F (C_a - C_b) (C_a + C_b)^-1 / 2
    corr = torch.cholesky_solve(Cdiff @ F.T, L).T / 2
    del Cdiff, L
    Ws = ((Wa - Da) + (Wb - Db)) / 2 + corr
    shift_a = shift_b = None
    if centred:
        shift_a = (Wa - Ws - Da) @ mu_a           # b_a' = b_a + E_a mu_a
        shift_b = (Wb - Ws - Db) @ mu_b
    info = dict(metric='psc' if centred else 'ps', eps=float(eps), ridge_a=lam_a, ridge_b=lam_b,
                psd_projected_a=proj_a, psd_projected_b=proj_b, rank=r, components=n,
                J=float((s[n:] ** 2).sum()), J_total=float((s ** 2).sum()))
    return PairTie(Ws, la, lb, shift_a, shift_b, info)


def build_tie(Wa: torch.Tensor, Wb: torch.Tensor, rank: RankT, metric: str = 'meanC',
              Ca: Optional[torch.Tensor] = None, Cb: Optional[torch.Tensor] = None,
              mu_a: Optional[torch.Tensor] = None, mu_b: Optional[torch.Tensor] = None,
              eps: Optional[float] = None, split: bool = True, whiten: bool = True) -> PairTie:
    """One (pair, matrix) tie for any metric, as a PairTie (for gate tools comparing constructions):
    meanC -> tie_matrix(Wa, Wb, rank, split, Ca, Cb, whiten, eps=eps or 1e-6) (the builder's construction);
    ps / psc -> ps_tie(..., eps=eps or PS_EPS)."""
    if metric == 'meanC':
        out = tie_matrix(Wa, Wb, rank, split, Ca, Cb, whiten, eps=1e-6 if eps is None else eps)
        return PairTie.from_tie_matrix(out, dict(metric='meanC', eps=1e-6 if eps is None else eps, split=split,
                                                 whiten=whiten))
    if metric not in TIE_METRICS:
        raise ValueError(f'metric {metric!r} not in {TIE_METRICS}')
    if not split:
        raise ValueError(f'{metric} is defined for the 2r split only')
    return ps_tie(Wa, Wb, rank, Ca, Cb, PS_EPS if eps is None else eps, mu_a, mu_b, centred=metric == 'psc')


def pair_objective(Wa: torch.Tensor, Wb: torch.Tensor, tie, Ca: torch.Tensor, Cb: torch.Tensor,
                   mu_a: Optional[torch.Tensor] = None, mu_b: Optional[torch.Tensor] = None,
                   per_application: bool = False):
    """Expected squared output error of a construction on input statistics (C_u = E[x x^T], mu_u = E[x]) that need
    not be the ones it was built on (e.g. held-out frames):
      J = sum_u E||(W_u x + b_u) - (What_u x + b_u')||^2 = sum_u tr(E_u C_u E_u^T) - 2 delta_u^T E_u mu_u + ||delta_u||^2
    with E_u = W_u - What_u and delta_u = b_u' - b_u (the construction's bias shift; 0 when it has none, and then mu_u
    is not needed). `tie`: a PairTie or tie_matrix's (W_s, lora_a, lora_b). No ridge is applied here.
    Returns J, or {'a': J_a, 'b': J_b, 'J': J} with per_application."""
    if not isinstance(tie, PairTie):
        tie = PairTie.from_tie_matrix(tie)
    parts = {}
    for u, W, C, mu in (('a', Wa, Ca, mu_a), ('b', Wb, Cb, mu_b)):
        E = W.to(torch.float64) - tie.effective(u)
        j = whitened_error(E, C)
        dlt = tie.bias_shift(u)
        if dlt is not None:
            if mu is None:
                raise ValueError(f'pair_objective: the construction shifts bias {u}; the input mean mu_{u} is needed')
            dlt = dlt.to(torch.float64)
            j += -2.0 * float(dlt @ (E @ mu.to(torch.float64).reshape(-1))) + float(dlt @ dlt)
        parts[u] = j
    total = parts['a'] + parts['b']
    return dict(parts, J=total) if per_application else total


def ps_tie_ranks(Wa: torch.Tensor, Wb: torch.Tensor, ranks: Sequence[RankT], Ca: torch.Tensor, Cb: torch.Tensor,
                 eps: float = PS_EPS, mu_a: Optional[torch.Tensor] = None, mu_b: Optional[torch.Tensor] = None,
                 centred: bool = False) -> List[PairTie]:
    """ps_tie at several ranks, the rank-independent work (ridges, parallel sum, P^(1/2), the SVD of D P^(1/2)) done
    once: entry i is ps_tie(Wa, Wb, ranks[i], Ca, Cb, eps, mu_a, mu_b, centred) with the same operations in the same
    order (alloc's composed option grids; the builder calls ps_tie itself)."""
    Wa, Wb = Wa.to(torch.float64), Wb.to(torch.float64)
    D = Wa - Wb
    n_in = D.shape[1]
    for C, u in ((Ca, 'a'), (Cb, 'b')):
        if C is None or tuple(C.shape) != (n_in, n_in):
            raise ValueError(f'ps_tie: C_{u} must be {n_in} x {n_in}, got {None if C is None else tuple(C.shape)}')
    Ca, Cb = Ca.to(torch.float64), Cb.to(torch.float64)
    if centred:
        if mu_a is None or mu_b is None:
            raise ValueError('psc (centred PS) needs the input means mu_a and mu_b of both applications')
        mu_a, mu_b = mu_a.to(torch.float64).reshape(-1), mu_b.to(torch.float64).reshape(-1)
        if mu_a.shape[0] != n_in or mu_b.shape[0] != n_in:
            raise ValueError(f'ps_tie: input means must have {n_in} entries')
        Ca, Cb = Ca - torch.outer(mu_a, mu_a), Cb - torch.outer(mu_b, mu_b)
    Ca, lam_a, proj_a = ridge_spd(Ca, eps)
    Cb, lam_b, proj_b = ridge_spd(Cb, eps)
    P, L = parallel_sum(Ca, Cb)
    Cdiff = Ca - Cb
    del Ca, Cb
    Ph, Pih = _spd_sqrt_pair(P)
    del P
    U, s, Vt0 = torch.linalg.svd(D @ Ph, full_matrices=False)
    del Ph
    out = []
    for rank in ranks:
        r = resolve_rank(rank, D)
        n = min(2 * r, min(D.shape))
        la = lb = None
        Da = Db = torch.zeros_like(D)
        if n > 0:
            Vt = Vt0[:n] @ Pih
            Aa, Ba = lora_factors(U, s, Vt, 0, r)
            Ab, Bb = lora_factors(U, s, Vt, r, n)
            Da, Db = Ba @ Aa, -(Bb @ Ab)
            la, lb = (Aa, Ba), (Ab, -Bb)
        F = D - (Da - Db)
        corr = torch.cholesky_solve(Cdiff @ F.T, L).T / 2
        Ws = ((Wa - Da) + (Wb - Db)) / 2 + corr
        shift_a = shift_b = None
        if centred:
            shift_a = (Wa - Ws - Da) @ mu_a
            shift_b = (Wb - Ws - Db) @ mu_b
        info = dict(metric='psc' if centred else 'ps', eps=float(eps), ridge_a=lam_a, ridge_b=lam_b,
                    psd_projected_a=proj_a, psd_projected_b=proj_b, rank=r, components=n,
                    J=float((s[n:] ** 2).sum()), J_total=float((s ** 2).sum()))
        out.append(PairTie(Ws, la, lb, shift_a, shift_b, info))
    return out


# --------------------------------------------------------------------------------------------------------------------
# Composed pair MLP (module docstring "Composed pair MLP"); pure functions, float64
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class ComposedTie:
    """One composed pair MLP. Application u computes fc2_u(GELU(fc1_u x)) with
      fc1_u = (fc1.effective(u) | w1[u]) x + b1[u]            (kappa outputs)
      fc2_u = (fc2.effective(u) | w2[u]) h_K + b2[u]          (d outputs)
    fc1 / fc2: PairTie of the shared matrices (None when untied, then w1 / w2 hold the private matrices); b1 / b2 the
    private biases (refits included); keep the kept units (ascending, block a's coordinates)."""
    keep: torch.Tensor
    fc1: Optional[PairTie]
    fc2: Optional[PairTie]
    w1: Dict[str, Optional[torch.Tensor]]
    w2: Dict[str, Optional[torch.Tensor]]
    b1: Dict[str, Optional[torch.Tensor]]
    b2: Dict[str, Optional[torch.Tensor]]
    info: Dict[str, object] = field(default_factory=dict)

    def fc1_weight(self, u: str) -> torch.Tensor:
        return self.w1[u] if self.fc1 is None else self.fc1.effective(u)

    def fc2_weight(self, u: str) -> torch.Tensor:
        return self.w2[u] if self.fc2 is None else self.fc2.effective(u)


def compose_pair_mlp(Pa: Dict[str, torch.Tensor], Pb: Dict[str, torch.Tensor], keep, r1: RankT, fc2: RankT,
                     C1: Tuple[torch.Tensor, torch.Tensor], targets: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
                     S2: Tuple[torch.Tensor, torch.Tensor], mu2: Tuple[torch.Tensor, torch.Tensor],
                     metric: str = 'ps', ps_eps: float = PS_EPS,
                     mu1: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> ComposedTie:
    """The composed pair MLP for a fixed keep set (module docstring "Composed pair MLP"), float64.
    Pa, Pb: block parameters ('<m>.weight' / '<m>.bias'; block b I3-aligned if used). keep: kept unit indices
    (ascending) or a boolean mask over the m units. C1 = (C1_a, C1_b): uncentred fc1-input second moments (d x d);
    mu1: fc1-input means (metric psc only). targets {u: (What_u (d x kappa), bhat_u (d))}: the fc2 ridge / Schur
    targets of the kept units (widthprune.ridge_targets_pair). S2 = (Sigma_a,KK, Sigma_b,KK) and mu2 = (mu_a,K, mu_b,K):
    the fc2-input covariance and mean restricted to K. fc2 rank r2: ps_tie of the targets on Sigma_KK (the PSc
    construction; computed on the covariances, so no mu mu^T is subtracted from a second moment) with the bias refit
    b2_u = bhat_u + (What_u - W_s - Delta_u) mu_u,K; fc2 'untie': (What_u, bhat_u). fc1: ps_tie of the kept rows at r1
    in `metric` (ps | psc) with private biases b1_u[K] (+ the psc refit), or 'untie' (private W1_u[K])."""
    if metric not in ('ps', 'psc'):
        raise ValueError(f'composed pair MLP: metric {metric!r} not ps / psc')
    k = torch.as_tensor(np.nonzero(np.asarray(keep))[0] if np.asarray(keep).dtype == bool else np.asarray(keep),
                        dtype=torch.long)
    if len(k) == 0 or bool((k[1:] <= k[:-1]).any()):
        raise ValueError('composed pair MLP: keep must be ascending distinct unit indices (at least one)')
    kappa = len(k)
    P = {'a': Pa, 'b': Pb}
    w1, w2, b1, b2 = {}, {}, {}, {}
    info: Dict[str, object] = dict(kappa=kappa, keep_sha256=keep_sha256(k), r1=r1, fc2=fc2, fc1_metric=metric,
                                   fc2_metric='psc (ps_tie on Sigma_KK, bias refit)', ps_eps=float(ps_eps))
    for u in 'ab':
        bias = P[u]['fc1.bias']
        b1[u] = None if bias is None else bias.to(torch.float64)[k].clone()
    t1 = None
    if r1 == UNTIE:
        for u in 'ab':
            w1[u] = P[u]['fc1.weight'].to(torch.float64)[k].clone()
    else:
        cen = metric == 'psc'
        if cen and (mu1 is None or b1['a'] is None or b1['b'] is None):
            raise ValueError('composed pair MLP: psc fc1 needs the fc1-input means and fc1 biases')
        t1 = ps_tie(Pa['fc1.weight'][k], Pb['fc1.weight'][k], r1, C1[0], C1[1], ps_eps,
                    None if mu1 is None else mu1[0], None if mu1 is None else mu1[1], centred=cen)
        w1 = {'a': None, 'b': None}
        for u in 'ab':
            if t1.bias_shift(u) is not None:
                b1[u] = b1[u] + t1.bias_shift(u)
        info['fc1_tie'] = dict(t1.info)
    for u, (W, bh) in targets.items():
        if tuple(W.shape) != (Pa['fc2.weight'].shape[0], kappa):
            raise ValueError(f'composed pair MLP: fc2 target {u} is {tuple(W.shape)}, expected '
                             f'{(Pa["fc2.weight"].shape[0], kappa)}')
    t2 = None
    if fc2 == UNTIE:
        for u in 'ab':
            w2[u] = targets[u][0].to(torch.float64)
            b2[u] = None if targets[u][1] is None else targets[u][1].to(torch.float64)
    else:
        Wh = {u: targets[u][0].to(torch.float64) for u in 'ab'}
        t2 = ps_tie(Wh['a'], Wh['b'], fc2, S2[0], S2[1], ps_eps)
        mus = {'a': mu2[0].to(torch.float64), 'b': mu2[1].to(torch.float64)}
        shift = {u: (Wh[u] - t2.effective(u)) @ mus[u] for u in 'ab'}
        t2.bias_shift_a, t2.bias_shift_b = shift['a'], shift['b']
        t2.info['metric'] = 'psc'
        t2.info['statistics'] = 'Sigma_KK (centred) with the bias refit bhat_u + E_u mu_u,K'
        w2 = {'a': None, 'b': None}
        for u in 'ab':
            if targets[u][1] is None:
                raise ValueError('composed pair MLP: the PSc fc2 refits the private bias; the fc2 has no bias')
            b2[u] = targets[u][1].to(torch.float64) + shift[u]
        info['fc2_tie'] = dict(t2.info)
    return ComposedTie(k, t1, t2, w1, w2, b1, b2, info)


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


def align_means(means: Dict[str, torch.Tensor], al: Alignment, num_heads: int) -> Dict[str, torch.Tensor]:
    """Input means of block b in its aligned coordinates (as align_stats): proj input mu'_i = R_i mu_p(i) per head, fc2
    input permuted by the MLP permutation; qkv and fc1 inputs (residual stream) unchanged."""
    out = dict(means)
    if 'proj' in means:
        mu = means['proj'].to(torch.float64)
        H = num_heads
        hd = mu.shape[0] // H
        p = torch.as_tensor(al.head_perm)
        out['proj'] = torch.einsum('iab,ib->ia', al.v_rot.to(torch.float64), mu.reshape(H, hd)[p]).reshape(-1)
    if 'fc2' in means:
        out['fc2'] = means['fc2'].to(torch.float64)[torch.as_tensor(al.mlp_perm)]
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
                        acc_dtype=torch.float32, with_means: bool = False):
    """Uncentred second moments E[x x^T] of the inputs of qkv, proj, fc1, fc2 for the listed blocks, over every token
    (CLS included) of every image, on the untied model. Per-image Gram matrices are formed on the model's device and
    accumulated on the CPU in `acc_dtype`. Returns {block: {matrix: C}}.
    with_means=True (needed by the centred PS tie) returns (C, mu, n): also the input means mu = E[x] (per-image token
    sums formed on the device, accumulated on the CPU in float64) and the token counts n; C is computed exactly as
    without means."""
    blocks = sorted(set(int(k) for k in blocks))
    if not blocks:
        return ({}, {}, {}) if with_means else {}
    acc: Dict[int, Dict[str, torch.Tensor]] = {}
    sums: Dict[int, Dict[str, torch.Tensor]] = {}
    count: Dict[int, Dict[str, int]] = {}
    handles = []

    def hook(k, m):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            g = (x.T @ x).cpu().to(acc_dtype)
            if m not in acc[k]:
                acc[k][m] = torch.zeros_like(g)
                count[k][m] = 0
                if with_means:
                    sums[k][m] = torch.zeros(g.shape[0], dtype=torch.float64)
            acc[k][m] += g
            count[k][m] += x.shape[0]
            if with_means:
                sums[k][m] += x.sum(0).cpu().to(torch.float64)
        return fn

    all_blocks = _blocks(base)
    for k in blocks:
        acc[k], count[k], sums[k] = {}, {}, {}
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
    stats = {k: {m: acc[k][m] / count[k][m] for m in acc[k]} for k in blocks}
    if not with_means:
        return stats
    return (stats, {k: {m: sums[k][m] / count[k][m] for m in sums[k]} for k in blocks},
            {k: dict(count[k]) for k in blocks})


# --------------------------------------------------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------------------------------------------------
class TyingBuilder:
    """Builds Trunks from TieSpecs over one base DINOv2 model, caching alignments and truncated SVD factors.

    stats: optional {block: {matrix: C}} from collect_input_stats, needed for whitened tying and whitened measures.
    means: optional {block: {matrix: mu}} (collect_input_stats(..., with_means=True)), needed by tie_metric 'psc' only.
    max_cached: SVD components cached per matrix (2 x the largest planned rank); larger ranks are recomputed.
    tie_log: one row per PS / PSc (pair, matrix) construction (PairTie.info plus pair, matrix), for the run record;
    a composed pair MLP adds one row with matrix 'mlp' (ComposedTie.info, keep source and joint OBS record).
    mlp_moments: optional {block: (mu, Sigma)} fc2-input mean and population covariance in the block's own unit order
    (e.g. widthprune.block_moments of Chan-merged moments), used by composed pair MLPs instead of C - mu mu^T from
    stats / means; nothing else reads them.
    mlp_ridge: optional dict(grid=(eps, ...), fit={block: (mu, Sigma)}, val={block: (mu, Sigma)}) (VOD-E024 build,
    harness eval --tied-mlp-plan): the fc2 ridge eps of every composed application is chosen from `grid` on a fit/val
    split of the statistics frames exactly as widthprune.compensate_ridge chooses it per block (ridge_targets_pair
    with grid / fit / val: A on the fit moments, error on the val moments, lowest wins, ties to the larger eps), then
    refitted on the full moments; the plan entry's eps is then not used. None (default): the entry's eps."""

    def __init__(self, base, num_heads: Optional[int] = None, stats: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
                 max_cached: int = 128, eps: float = 1e-6, means: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
                 mlp_moments: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
                 mlp_ridge: Optional[dict] = None):
        self.base = base
        self.blocks = _blocks(base)
        self.H = int(num_heads or self.blocks[0].attn.num_heads)
        self.stats = stats or {}
        self.means = means or {}
        self.mlp_moments = mlp_moments or {}
        self.mlp_ridge = mlp_ridge or None
        self.tie_log: List[dict] = []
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

    def pair_means(self, a: int, b: int, aligned: bool):
        """Input means of both blocks (block b in its aligned coordinates), or (None, None) without means."""
        if a not in self.means or b not in self.means:
            return None, None
        mua = {m: v.to(torch.float64) for m, v in self.means[a].items()}
        mub = {m: v.to(torch.float64) for m, v in self.means[b].items()}
        if aligned:
            mub = align_means(mub, self.alignment(a, b), self.H)
        return mua, mub

    def pair_inputs(self, a: int, b: int, aligned: bool) -> dict:
        """Everything a (pair, matrix) construction needs, in block a's coordinates (block b I3-aligned if `aligned`):
        dict(Pa, Pb, Ca, Cb, mu_a, mu_b) (statistics / means None when absent). For gate tools: e.g.
        pair_objective(Pa['qkv.weight'], Pb['qkv.weight'], build_tie(...), Ca_heldout['qkv'], ...)."""
        Pa, Pb = self.params(a, b, aligned)
        Ca, Cb = self.pair_stats(a, b, aligned)
        mua, mub = self.pair_means(a, b, aligned)
        return dict(Pa=Pa, Pb=Pb, Ca=Ca, Cb=Cb, mu_a=mua, mu_b=mub)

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

    def fc2_moments(self, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(mu, Sigma) of block k's fc2 input (float64, the block's own unit order): mlp_moments[k], else C - mu mu^T
        from the statistics and means."""
        if k in self.mlp_moments:
            mu, S = self.mlp_moments[k]
            return mu.to(torch.float64).reshape(-1), S.to(torch.float64)
        if k not in self.stats or 'fc2' not in self.stats[k] or k not in self.means or 'fc2' not in self.means[k]:
            raise ValueError(f'a composed pair MLP needs the fc2-input statistics and means of block {k} '
                             f'(collect_input_stats(..., with_means=True)) or TyingBuilder(mlp_moments=...)')
        mu = self.means[k]['fc2'].to(torch.float64).reshape(-1)
        return mu, self.stats[k]['fc2'].to(torch.float64) - torch.outer(mu, mu)

    def composed_pair(self, a: int, b: int, e: MlpPlanEntry, aligned: bool, metric: str = 'ps',
                      ps_eps: float = PS_EPS) -> ComposedTie:
        """The composed pair MLP of plan entry e (module docstring "Composed pair MLP"), float64 on the CPU: keep set
        (the entry's, else the joint OBS path of the two applications' fc2 on their covariances), ridge targets
        (widthprune.ridge_targets_pair at the entry's eps), then compose_pair_mlp."""
        from research_reset.vodepth import widthprune as WP        # lazy: widthprune imports this module
        Pa, Pb = self.params(a, b, aligned)
        d, m = Pa['fc2.weight'].shape
        if not 1 <= e.kappa <= m:
            raise ValueError(f'mlp plan ({a}, {b}): kappa {e.kappa} outside 1..{m}')
        mua, Sa = self.fc2_moments(a)
        mub, Sb = self.fc2_moments(b)
        if aligned:
            al = self.alignment(a, b)
            Sb = align_stats({'fc2': Sb}, al, self.H)['fc2']
            mub = align_means({'fc2': mub}, al, self.H)['fc2']
        rec: Dict[str, object] = {}
        if e.keep is not None:
            if max(e.keep) >= m:
                raise ValueError(f'mlp plan ({a}, {b}): keep set does not fit kappa {e.kappa} / MLP width {m}')
            keep = np.zeros(m, bool)
            keep[list(e.keep)] = True
            rec.update(keep_source='plan')
        elif e.kappa == m:
            keep = np.ones(m, bool)
            rec.update(keep_source='all units (kappa = m)')
        else:
            order, incr, deltas = WP.obs_path_joint([Pa['fc2.weight'], Pb['fc2.weight']], [Sa, Sb], m - e.kappa,
                                                    e.damp)
            keep = WP.keep_from_path(order, m, e.kappa)
            rec.update(keep_source='joint OBS', obs_steps=int(len(order)), obs_deltas=[float(x) for x in deltas],
                       obs_residual=float(np.sum(incr)))
        rid = self.mlp_ridge
        if rid is None:
            tg = WP.ridge_targets_pair([Pa['fc2.weight'], Pb['fc2.weight']], [Pa['fc2.bias'], Pb['fc2.bias']], keep,
                                       [(mua, Sa), (mub, Sb)], eps=e.eps)
            rec.update(ridge=[dict(eps=t['eps'], lam=t['lam'], solver=t['solver']) for t in tg])
        else:                       # VOD-E024 build: eps validated on the fit/val split (mlp_ridge, class docstring)
            grid = tuple(float(g) for g in rid['grid'])
            fv = {}
            for name in ('fit', 'val'):
                if len(grid) < 2:
                    break
                if a not in rid[name] or b not in rid[name]:
                    raise ValueError(f'mlp_ridge: no {name} moments for blocks {a} and {b}')
                (mfa, sfa), (mfb, sfb) = rid[name][a], rid[name][b]
                mfa, sfa = mfa.to(torch.float64).reshape(-1), sfa.to(torch.float64)
                mfb, sfb = mfb.to(torch.float64).reshape(-1), sfb.to(torch.float64)
                if aligned:
                    sfb = align_stats({'fc2': sfb}, al, self.H)['fc2']
                    mfb = align_means({'fc2': mfb}, al, self.H)['fc2']
                fv[name] = [(mfa, sfa), (mfb, sfb)]
            tg = WP.ridge_targets_pair([Pa['fc2.weight'], Pb['fc2.weight']], [Pa['fc2.bias'], Pb['fc2.bias']], keep,
                                       [(mua, Sa), (mub, Sb)], grid=grid, fit=fv.get('fit'), val=fv.get('val'))
            del fv
            rec.update(ridge=[dict(eps=t['eps'], lam=t['lam'], solver=t['solver'], val=t['val']) for t in tg],
                       eps_rule=('validated: grid ' + ','.join(f'{g:g}' for g in grid) + ' on the fit/val split '
                                 '(ridge_targets_pair; the plan entry eps is not used)'),
                       eps_plan=float(e.eps), eps_chosen=[float(t['eps']) for t in tg])
        K = torch.as_tensor(np.nonzero(keep)[0])
        C1a = self.stats.get(a, {}).get('fc1')
        C1b = self.stats.get(b, {}).get('fc1')
        if e.r1 != UNTIE and (C1a is None or C1b is None):
            raise ValueError(f'a composed pair MLP with a tied fc1 needs the fc1-input statistics of blocks {a} and {b}')
        mu1 = None
        if metric == 'psc' and e.r1 != UNTIE:
            mua1, mub1 = self.pair_means(a, b, aligned)
            if mua1 is None or 'fc1' not in mua1 or 'fc1' not in mub1:
                raise ValueError(f'psc fc1 of the composed pair ({a}, {b}) needs the fc1-input means')
            mu1 = (mua1['fc1'], mub1['fc1'])
        S2 = (Sa[K][:, K], Sb[K][:, K])
        del Sa, Sb
        out = compose_pair_mlp(Pa, Pb, keep, e.r1, e.fc2, (C1a, C1b),
                               {'a': (tg[0]['W'], tg[0]['b']), 'b': (tg[1]['W'], tg[1]['b'])}, S2, (mua[K], mub[K]),
                               metric, ps_eps, mu1)
        out.info.update(rec, eps=float(e.eps) if rid is None else None, damp=float(e.damp))
        return out

    def tie_pair(self, a: int, b: int, rank: RankT, mode: str = 'vanilla', whiten: bool = False,
                 metric: str = 'meanC', ps_eps: float = PS_EPS, ranks: Optional[Dict[str, RankT]] = None,
                 mlp: Optional[MlpPlanEntry] = None):
        """(application a, application b, SharedWeights). float64 arithmetic, cast to the base dtype and device.
        metric: meanC (tie_matrix) | ps | psc (ps_tie; whitened 2r split only; psc also refits the private biases).
        ranks: per-matrix rank or 'untie' (a rank map; None = `rank` for every matrix). An untied matrix keeps both
        applications' own full matrices (block b's I3-aligned one when aligned), held in SharedWeights.untied.
        mlp: a composed-MLP plan entry (module docstring "Composed pair MLP"): fc1 / fc2 then come from composed_pair
        (shared kept rows / PSc fc2 in SharedWeights.w, private copies in .untied) and each application's MLP is a
        ComposedMLP of width kappa; None (default) leaves everything as without plans."""
        aligned, split = mode in ('i3', 'i3split'), mode in ('split', 'i3split')
        if metric not in TIE_METRICS:
            raise ValueError(f'tie metric {metric!r} not in {TIE_METRICS}')
        if metric != 'meanC' and not (whiten and split):
            raise ValueError(f'tie metric {metric!r} needs whitening statistics and the 2r split (whiten=True, mode '
                             f'split or i3split); got whiten={whiten}, mode={mode!r}')
        Pa, Pb = self.params(a, b, aligned)
        Ca, Cb = self.pair_stats(a, b, aligned) if whiten else (None, None)
        if whiten and Ca is None:
            raise ValueError(f'whitened tying of ({a}, {b}) needs input statistics for both blocks')
        mua = mub = None
        if metric == 'psc':
            mua, mub = self.pair_means(a, b, aligned)
            if mua is None or any(m not in mua or m not in mub for m in MATRICES):
                raise ValueError(f'tie metric psc of ({a}, {b}) needs per-block input means (collect_input_stats('
                                 f'..., with_means=True); a statistics file without means, e.g. format v1, cannot '
                                 f'build psc: recollect the statistics with means, or use meanC / ps)')
        # cast on the CPU first: MPS has no float64
        cast = lambda t: None if t is None else t.to(self.dtype).to(self.device).contiguous()
        biases = {u: {m: P[m + '.bias'] for m in MATRICES} for u, P in (('a', Pa), ('b', Pb))}
        shared, untied, la, lb = {}, {}, {}, {}
        for m in MATRICES:
            if mlp is not None and m in ('fc1', 'fc2'):
                continue                    # the composed pair MLP (below)
            Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
            rm = rank if ranks is None else ranks.get(m, rank)
            if rm == UNTIE:
                untied[m + '_a'], untied[m + '_b'] = cast(Wa), cast(Wb)
                la[m] = lb[m] = None
                continue
            if ranks is not None:           # rank-map entries: 0..r* (beyond r*, untying the matrix is cheaper)
                cap = break_even_rank(*Wa.shape)
                if isinstance(rm, bool) or not isinstance(rm, int) or not 0 <= rm <= cap:
                    raise ValueError(f'rank map ({a}, {b}) {m}: rank {rm!r} outside 0..{cap} (r* = out in / (2 (out + '
                                     f'in)) for {tuple(Wa.shape)}; use "untie" above it)')
            if metric == 'meanC':
                Ws, LA, LB = tie_matrix(Wa, Wb, rm, split, None if Ca is None else Ca[m],
                                        None if Cb is None else Cb[m], whiten,
                                        svd=self._svd_fn(a, b, aligned, m, Wa - Wb), eps=self.eps)
            else:
                t = ps_tie(Wa, Wb, rm, Ca[m], Cb[m], ps_eps, None if mua is None else mua[m],
                           None if mub is None else mub[m], centred=metric == 'psc')
                Ws, LA, LB = t.Ws, t.lora_a, t.lora_b
                for u, dlt in (('a', t.bias_shift_a), ('b', t.bias_shift_b)):
                    if dlt is not None:
                        if biases[u][m] is None:
                            raise ValueError(f'psc refits the private bias of {m}, but block {a if u == "a" else b} '
                                             f'has no {m} bias')
                        biases[u][m] = biases[u][m] + dlt
                self.tie_log.append(dict(pair=f'{a}-{b}', a=a, b=b, matrix=m, **t.info))
            shared[m] = cast(Ws)
            la[m] = None if LA is None else (cast(LA[0]), cast(LA[1]))
            lb[m] = None if LB is None else (cast(LB[0]), cast(LB[1]))
        comp = None
        if mlp is not None:
            if metric not in ('ps', 'psc'):
                raise ValueError(f'a composed pair MLP ({a}, {b}) needs tie metric ps or psc, got {metric!r}')
            comp = self.composed_pair(a, b, mlp, aligned, metric, ps_eps)
            for m, t, w in (('fc1', comp.fc1, comp.w1), ('fc2', comp.fc2, comp.w2)):
                if t is None:
                    untied[m + '_a'], untied[m + '_b'] = cast(w['a']), cast(w['b'])
                    la[m] = lb[m] = None
                else:
                    shared[m] = cast(t.Ws)
                    la[m] = None if t.lora_a is None else (cast(t.lora_a[0]), cast(t.lora_a[1]))
                    lb[m] = None if t.lora_b is None else (cast(t.lora_b[0]), cast(t.lora_b[1]))
            for u in 'ab':
                biases[u]['fc1'], biases[u]['fc2'] = comp.b1[u], comp.b2[u]
            self.tie_log.append(dict(pair=f'{a}-{b}', a=a, b=b, matrix='mlp', **comp.info))
        sw = SharedWeights(shared, untied)
        priv = (lambda u: {m: sw.untied[m + '_' + u] for m in MATRICES if m + '_' + u in sw.untied}) if untied else \
            (lambda u: None)
        app_a = tied_application(self.blocks[a], sw, {m: cast(biases['a'][m]) for m in MATRICES}, la, priv('a'))
        app_b = tied_application(self.blocks[b], sw, {m: cast(biases['b'][m]) for m in MATRICES}, lb, priv('b'))
        if comp is not None:
            for app in (app_a, app_b):
                app.mlp = ComposedMLP(app.mlp.fc1, app.mlp.act, app.mlp.fc2, app.mlp.drop, mlp.kappa,
                                      comp.info['keep_sha256'])
        return app_a, app_b, sw

    def build(self, spec: TieSpec) -> Trunk:
        if max(spec.blocks) >= self.depth:
            raise ValueError(f'{spec.label}: block index beyond depth {self.depth}')
        if spec.mlp_plan:
            check_mlp_plan(spec, int(self.blocks[0].mlp.fc2.out_features), int(self.blocks[0].mlp.fc1.out_features))
        tied, shared = {}, []
        for a, b in spec.pairs:
            app_a, app_b, sw = self.tie_pair(a, b, spec.rank, spec.mode, spec.whiten, spec.tie_metric, spec.ps_eps,
                                             spec.pair_ranks(a, b), **({'mlp': spec.mlp_entry(a, b)} if
                                                                      spec.mlp_plan else {}))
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
