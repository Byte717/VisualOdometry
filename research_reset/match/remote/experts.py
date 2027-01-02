"""Mixture-of-experts arms on detail12_moge5_blur (brief D, direction 2; design notes in overnight_20261229/LIT_MOE.md).

NAMES: the model of arm key K is `detail12_moge5_blur_xK` (ViT-B: `detail12_moge5_blur_vitb_xK`), e.g. xa1, xc2; the x keeps them apart from stage 21/22's
arms a1, a2, ... p1 ...  The descriptions below use the short keys (a1, c2, ...) as SPECS does not prefix them... see SPECS.

Every arm starts as the baseline: at step 0 it outputs what detail12_moge5_blur outputs (tests/test_experts.py), so that a
difference after training is caused by training.  Experts are copies of the part they replace; soft routers start at zero
(uniform weights); a top-k router may start anywhere, because identical experts under renormalised weights give the same
output whichever expert is chosen.

  A  scale experts: K copies of the scene MLP's scale path (Linear 768->128, ReLU, Linear 128->1, copied from the scene MLP's
     first layer and its first output row); trunk, decoder and the camera outputs of the scene MLP unchanged.  s0 = sum_k w_k s0_k
     in log space.  The router reads the pooled features after the scene MLP's own LayerNorm.
       a1     soft, K = 4, router zero-initialised (uniform)
       a1f    a1 mixing s0 and the two log focals (outputs 0..2 of the scene MLP; the principal point stays unmixed)
       a2     top-1, K = 4, straight-through weight w = 1 + p - stopgrad(p) (value 1, gradient of p), Switch balance 1e-2,
              router z-loss 1e-3
       a3     soft, K = 2, the router's logits also trained by a cross-entropy to the photo's source (weight 0.1).  The source is
              batch['sharp'], which data.py sets True exactly for Hypersim rows (data.rows: sharp = source == 'hypersim'); no
              label is used at inference.  K = 2 because there are two sources (ZoeDepth R.2).
       a_ens  uniform average of K = 4 heads, no router;  a_wide  one scale path with hidden 512 = 4 x 128 (the hidden units
              of the copied path repeated 4 times, the output row divided by 4: function-preserving; parameters of a1 less the
              router);  a_rand  soft over K = 4 with a frozen random router (buffers, not parameters)
  B  geometry decoder experts: K copies of the final head's depth branch (conv3x3 64->32 + GN + SiLU, conv1x1 32->1, copied
     from head[0] and row 0 of head[1]); the head itself still computes the shared 144-channel convex-upsampling mask.  The
     depth logit before upsampling is sum_k w_k z_k.
       b1     image-level soft routing, K = 4, from the pooled LayerNorm features (zero init)
       b2     per-pixel soft routing, K = 4: softmax_k(conv1x1(features) / tau), zero init, tau = 1 (TAU in Spec)
       b_ens  uniform average;  b_wide  one branch with 32 x 4 = 128 hidden channels (channels repeated, GroupNorm(1, .) keeps
              the statistics, output conv divided by 4: function-preserving);  b_randgate  b2 with a frozen random gate
       b3 / b3-dense (copies of decoder.fusions.0) are NOT implemented: fusions.0 is inside MultiresConvDecoder.forward, and
       copying it needs a re-implementation of the decoder's forward, which is not the "cheap" case the brief allows.
  C  FFN experts upcycled from DINOv2 in blocks 11 and 12 (one-based; `blocks` = (10, 11) zero-based).  The router is a linear
     layer on the block's own LayerNorm-ed token norm2(x) (token routing) or on that of the class token (image routing), in
     float32, started N(0, 0.01^2) (upcycling: random small router).  Experts are exact copies of the pretrained FFN.
       c1     top-1 token routing over E = 4 experts; expert 0 IS the pretrained FFN module, experts 1..3 copies.  Balance 1e-2
              (Switch, over the tokens of the micro-batch), z-loss 1e-3
       c2     1/2 shared + 1/2 routed: y = 0.5 FFN_shared(x) + 0.5 sum_sel w_e FFN_e(x); the shared expert is the pretrained
              FFN, the E = 4 routed experts are copies (LIT_MOE.md section 2, function-preserving)
       c3     c2 with top-2 (weights renormalised over the two)
       c4     Soft MoE residual next to the kept FFN: y = FFN(x) + tanh(4 g) SoftMoE(x), g = 0; E = 4 copies, S = 256 slots
              (64 per expert), X and Phi L2-normalised with a learned scale started at sqrt(D) (unit-variance logits at init,
              the regime of the unnormalised paper model); dispatch softmax over the tokens of ONE image, never the batch
       c5     c2 with the copied experts at the NEW-part learning rate (2e-4)
       c2e2 / c2e8   c2 with E = 2 / 8;   c2img  c2 with image-level routing from the class token
       c_widen   the FFN widened 4x: hidden units repeated, fc2 divided by 4 (Net2Net, function-preserving; total parameters of
                 c1, compute of dense-masked c1);  c_widen2  widened 2x (the active FFN compute of c2)
       c_hash    c2 with the router replaced by a fixed random table of token positions (balanced, content-independent,
                 identical for every image; the same experts, parameters and active compute);  c1hash  the same for c1
     Top-1 weights (a2, c1, c2, c5, c2e*, c2img) use the straight-through form w = 1 + p - stopgrad(p).  Plain renormalised
     top-1 has w = 1 exactly and gives the router no task gradient (LIT_MOE.md section 2 caveat); un-normalised w = p scales
     the FFN by about 1/E at step 0.  The straight-through form keeps the value 1 (function-preserving) and gives the router
     Switch's gradient <dL/dy, FFN_e(x)>.  Top-2 renormalised weights are differentiable as they are.
     Expert computation: gather/scatter loop over experts (index_select -> FFN -> index_add), no capacity, no dropped tokens.
     `set_impl('masked')` computes every expert on every token and multiplies by the (zero for unselected) gate instead: the
     same output, for the profile's comparison.  MoE blocks are never recomputed by activation checkpointing (ViT-B checkpoints
     its other blocks as before): recomputation would repeat the aux-loss side effects.

Auxiliary losses (balance, z-loss, source cross-entropy) are computed during the forward, summed over routed modules and added
to the training loss in `loss`; logged unweighted as `balance` (sum over layers; 1 per layer is perfect balance), `zloss`,
`source_ce`, plus `aux` (the weighted sum added), `max_share` (the largest expert share in the micro-batch, mean over routed
modules) and `moe_gate` (c4).  train.py splits a batch of 8 into micro-batches (default --micro 2): balance is measured over
the 2 images (2,402 tokens) of one micro-batch, and image-level balance (a2, c2img) over 2 images is noisy (LIT_MOE.md
section 2); pass --micro 8 where memory allows.

Learning rates (train.py has two groups): pretrained backbone + copied FFN experts + the widened FFN's new hidden units ->
encoder rate; routers, gates, slots, A and B experts (copies of new parts) -> new-part rate; c5 moves the copied FFN experts to
the new-part rate.  LIT_MOE.md section 4 C5 asks for 1e-4; train.py has no third group, so c5 uses 2e-4 (deviation).

Symmetry breaking.  Identical copies behind a UNIFORM mixture (the zero-initialised soft routers of a1, a1f, a3, b1, b2; the
ensembles a_ens, b_ens) and the duplicated hidden units of the widened controls (a_wide, b_wide, c_widen, c_widen2) would get
identical gradients at every step: they would stay copies forever and a soft router would never get a gradient.  So sync adds
to the copies' OUTPUT weights a perturbation with zero mean across the copies (std SPREAD = 0.1 x the std of the copied
weights).  The mixture is linear in those weights, so the output at step 0 is still exactly the baseline's, while the copies'
outputs (and from then on all their gradients) differ.  Arms whose routing is not uniform at step 0 (top-k, hash, frozen random,
Soft MoE slots) break the symmetry by routing and are left as exact copies.

Routing statistics: `model.record_routing(True)` makes every routed module keep `last_routing` (detached CPU tensors: `probs`
(B, ..., E), `ids` (B, ..., k), `level`; with probe=True also `expert_cosine` for C token routing, `gate` for c4) after each
forward; off by default (nothing kept).

Accounting (`accounting(model)`): total parameters; active parameters = total - sum over routed layers of
routed_expert_params * (1 - k/E) (top-k and hash routing; soft, ensemble, widened and masked computation count everything);
approximate GFLOP per 640 x 480 photo = the baseline's measured count (ARCHITECTURE.md: 88.85 ViT-S, 269.46 ViT-B, torch
FlopCounter protocol) + an analytic delta (2 FLOP per multiply-add, N = 1,201 tokens, 120 x 160 head grid); see gflop_delta.

    python -m research_reset.match.remote.experts --run NAME --model detail12_moge5_blur_c2 ...        # train.py's arguments
"""
from __future__ import annotations

import math
import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from research_reset.match import candidates as c
from research_reset.match import variants, variants_moge
from research_reset.match.remote import train_tilt, vitb

BASE = 'detail12_moge5_blur'
TAPS = (2, 4, 6, 12)              # one-based block counts read by the decoder
GAIN = 4.0                        # c4's gate: tanh(GAIN * g), as loops.py
ROUTER_STD = 0.01                 # initial std of top-k routers (small random, as upcycling)
SPREAD = 0.1                      # zero-sum symmetry-breaking perturbation of copies' output weights, relative std
HASH_LEN, HASH_SEED = 4096, 20270102
BASE_GFLOP = {384: 88.85, 768: 269.46}      # ARCHITECTURE.md sections 1 and 2, per 640 x 480 photo
TOKENS, HEAD_PIXELS = 1201, 120 * 160       # at 640 x 480: 30 x 40 patches + class token; the head's grid


@dataclass(frozen=True)
class Spec:
    part: str = 'scale'           # scale (A) | head (B) | ffn (C)
    route: str = 'soft'           # soft | top1 | top2 | ens | rand | wide | hash | softmoe | widen
    k: int = 4                    # experts (K or E); for wide / widen the widening factor
    level: str = 'image'          # image | pixel | token
    shared: bool = False          # C: 1/2 shared (the pretrained FFN) + 1/2 routed
    outputs: int = 1              # A: scene outputs mixed (1: s0; 3: s0 and the two log focals)
    balance: float = 0.0          # Switch balance-loss weight
    zloss: float = 0.0            # router z-loss weight
    source: float = 0.0           # A3: weight of the cross-entropy of the router logits to batch['sharp']
    tau: float = 1.0              # B2 temperature
    slots: int = 256              # C4
    expert_rate: str = 'encoder'  # C: copied experts at the encoder ('encoder') or new-part ('new') learning rate
    blocks: Tuple[int, ...] = (10, 11)   # C: zero-based blocks whose FFN gets experts

    @property
    def chosen(self) -> int:
        """Routed experts computed per token / image (k of top-k)."""
        return {'top1': 1, 'hash': 1, 'top2': 2}.get(self.route, self.k)


_FFN = dict(part='ffn', level='token', balance=1e-2, zloss=1e-3)
SPECS: Dict[str, Spec] = {
    'xa1': Spec('scale', 'soft'), 'xa1f': Spec('scale', 'soft', outputs=3),
    'xa2': Spec('scale', 'top1', balance=1e-2, zloss=1e-3), 'xa3': Spec('scale', 'soft', k=2, source=0.1),
    'xa_ens': Spec('scale', 'ens'), 'xa_wide': Spec('scale', 'wide'), 'xa_rand': Spec('scale', 'rand'),
    'xb1': Spec('head', 'soft', level='image'), 'xb2': Spec('head', 'soft', level='pixel'), 'xb_ens': Spec('head', 'ens'),
    'xb_wide': Spec('head', 'wide'), 'xb_randgate': Spec('head', 'rand', level='pixel'),
    'xc1': Spec(route='top1', **_FFN), 'xc2': Spec(route='top1', shared=True, **_FFN), 'xc3': Spec(route='top2', shared=True, **_FFN),
    'xc4': Spec(part='ffn', route='softmoe', level='token'), 'xc5': Spec(route='top1', shared=True, expert_rate='new', **_FFN),
    'xc2e2': Spec(route='top1', shared=True, k=2, **_FFN), 'xc2e8': Spec(route='top1', shared=True, k=8, **_FFN),
    'xc2img': Spec(route='top1', shared=True, **{**_FFN, 'level': 'image'}),
    'xc_widen': Spec(part='ffn', route='widen', k=4), 'xc_widen2': Spec(part='ffn', route='widen', k=2),
    'xc_hash': Spec(part='ffn', route='hash', level='token', shared=True), 'xc1hash': Spec(part='ffn', route='hash', level='token'),
}


# ---------------------------------------------------------------------------------------------------------------- routing
class Router(nn.Module):
    """Linear router over the last axis, computed in float32.  init: 'zero' (uniform softmax), 'small' (N(0, ROUTER_STD^2)),
    'frozen' (random, std 1/sqrt(cin): logits of about unit variance; buffers kept in the state dict, never trained)."""

    def __init__(self, cin: int, k: int, init: str):
        super().__init__()
        self.frozen = init == 'frozen'
        weight = torch.randn(k, cin) / math.sqrt(cin) if self.frozen else torch.randn(k, cin) * ROUTER_STD if init == 'small' \
            else torch.zeros(k, cin)
        if self.frozen:
            self.register_buffer('weight', weight)
            self.register_buffer('bias', torch.zeros(k))
        else:
            self.weight, self.bias = nn.Parameter(weight), nn.Parameter(torch.zeros(k))

    def forward(self, x):
        return F.linear(x.float(), self.weight.float(), self.bias.float())


def switch_balance(probs, ids, n: int):
    """Switch Transformer's n * sum_e f_e P_e over the rows of probs (R, n), ids (R, k): f_e the share of the k * R
    assignments, P_e the mean router probability.  1 when routing is uniform; n when every row goes to one expert."""
    f = F.one_hot(ids, n).float().sum(1).mean(0) / ids.shape[1]
    return n * (f * probs.mean(0)).sum()


def z_loss(logits):
    """ST-MoE's router z-loss: mean squared log-sum-exp of the logits."""
    return torch.logsumexp(logits.float(), -1).square().mean()


def top_weights(probs, k: int):
    """(ids (.., k), weights (.., k)): top-1 straight-through (value 1, gradient of p), top-k renormalised."""
    top = probs.topk(k, -1)
    if k == 1:
        return top.indices, 1 + top.values - top.values.detach()
    return top.indices, top.values / top.values.sum(-1, keepdim=True)


@torch.no_grad()
def spread_(chunks: List[torch.Tensor], reference: torch.Tensor):
    """Add to the same-shaped tensors (views allowed) noise of std SPREAD * std(reference) whose mean across them is zero, so
    that any uniform average of linear maps by them is unchanged."""
    noise = torch.randn(len(chunks), *chunks[0].shape) * SPREAD * float(reference.float().std())
    noise -= noise.mean(0, keepdim=True)
    for t, n in zip(chunks, noise):
        t.add_(n.to(t))


class _Routed(nn.Module):
    """Aux losses of the last forward (`aux`), and its routing statistics when `record` is set (`last_routing`)."""

    def __init__(self):
        super().__init__()
        self.record, self.last_routing, self.last_logits = False, None, None
        self.aux: Dict[str, torch.Tensor] = {}

    def _keep(self, level, probs, ids, **extra):
        if self.record:
            self.last_routing = {'level': level, 'probs': probs.detach().float().cpu(), 'ids': ids.detach().cpu(),
                                 **{k: (v.detach().float().cpu() if torch.is_tensor(v) else v) for k, v in extra.items()}}

    def _losses(self, spec, logits, probs, ids):
        self.aux = {}
        if logits is None:
            return
        if spec.balance:
            self.aux['balance'] = switch_balance(probs, ids, probs.shape[-1])
        if spec.zloss:
            self.aux['z'] = z_loss(logits)
        self.aux['max_share'] = F.one_hot(ids, probs.shape[-1]).float().sum(1).mean(0).max().detach() / ids.shape[1]


# ---------------------------------------------------------------------------------------------------------------- A: scale
class ScaleExperts(_Routed):
    """K copies of the scene MLP's scale path (or a widened one); returns the mixed first `outputs` scene outputs."""

    def __init__(self, width: int, spec: Spec):
        super().__init__()
        self.spec, n = spec, spec.outputs
        if spec.route == 'wide':
            self.wide = c.MLP([width, 128 * spec.k, n])
            self.experts, self.router = nn.ModuleList(), None
        else:
            self.wide = None
            self.experts = nn.ModuleList(c.MLP([width, 128, n]) for _ in range(spec.k))
            init = {'soft': 'zero', 'top1': 'small', 'rand': 'frozen'}.get(spec.route)
            self.router = Router(width, spec.k, init) if init else None

    @torch.no_grad()
    def sync(self, scene):
        first, last, n, k = scene[-1][0], scene[-1][-1], self.spec.outputs, self.spec.k
        if self.wide is not None:
            self.wide[0].weight.copy_(first.weight.repeat(k, 1))
            self.wide[0].bias.copy_(first.bias.repeat(k))
            self.wide[-1].weight.copy_(last.weight[:n].repeat(1, k) / k)
            self.wide[-1].bias.copy_(last.bias[:n])
            out = self.wide[-1].weight.view(n, k, -1)
            spread_([out[:, i] for i in range(k)], last.weight[:n] / k)
        for e in self.experts:
            e[0].load_state_dict(first.state_dict())
            e[-1].weight.copy_(last.weight[:n])
            e[-1].bias.copy_(last.bias[:n])
        if self.spec.route in ('soft', 'ens'):                         # uniform at step 0 (zero router or none)
            spread_([e[-1].weight for e in self.experts], last.weight[:n])

    def forward(self, normed):
        s = self.spec
        if self.wide is not None:
            self.aux = {}
            return self.wide(normed).float()
        values = torch.stack([e(normed) for e in self.experts], -1).float()          # B x outputs x K
        b = normed.shape[0]
        logits = self.router(normed) if self.router is not None else None
        if s.route == 'ens':
            probs = values.new_full((b, s.k), 1 / s.k)
            weights = probs
            ids = probs.argmax(-1, keepdim=True)
        elif s.route == 'top1':
            probs = logits.softmax(-1)
            ids, w = top_weights(probs, 1)
            weights = torch.zeros_like(probs).scatter(-1, ids, w)
        else:
            probs = weights = logits.softmax(-1)
            ids = probs.argmax(-1, keepdim=True)
        self.last_logits = logits
        self._losses(s, logits if s.route == 'top1' else None, probs, ids)
        self._keep('image', probs, ids)
        return (values * weights[:, None]).sum(-1)


# ---------------------------------------------------------------------------------------------------------------- B: head
def _branch(hidden: int):
    return nn.Sequential(c._conv(64, hidden), nn.Conv2d(hidden, 1, 1))


class HeadExperts(_Routed):
    """K copies of the head's depth branch (or a widened one); returns the mixed depth logit B x 1 x rows x cols."""

    def __init__(self, width: int, spec: Spec):
        super().__init__()
        self.spec = spec
        if spec.route == 'wide':
            self.wide, self.experts, self.router = _branch(32 * spec.k), nn.ModuleList(), None
        else:
            self.wide = None
            self.experts = nn.ModuleList(_branch(32) for _ in range(spec.k))
            init = {'soft': 'zero', 'rand': 'frozen'}.get(spec.route)
            self.router = None if init is None else Router(64 if spec.level == 'pixel' else width, spec.k, init)

    @torch.no_grad()
    def sync(self, head):
        conv, norm, out, k = head[0][0], head[0][1], head[1], self.spec.k
        if self.wide is not None:
            self.wide[0][0].weight.copy_(conv.weight.repeat(k, 1, 1, 1))
            self.wide[0][1].weight.copy_(norm.weight.repeat(k))
            self.wide[0][1].bias.copy_(norm.bias.repeat(k))
            self.wide[1].weight.copy_(out.weight[:1].repeat(1, k, 1, 1) / k)
            self.wide[1].bias.copy_(out.bias[:1])
            view = self.wide[1].weight.view(1, k, -1)
            spread_([view[:, i] for i in range(k)], out.weight[:1] / k)
        for e in self.experts:
            e[0].load_state_dict(head[0].state_dict())
            e[1].weight.copy_(out.weight[:1])
            e[1].bias.copy_(out.bias[:1])
        if self.spec.route in ('soft', 'ens'):
            spread_([e[1].weight for e in self.experts], out.weight[:1])

    def forward(self, features, normed):
        s = self.spec
        self.aux = {}
        if self.wide is not None:
            return self.wide(features)
        values = torch.cat([e(features) for e in self.experts], 1)                    # B x K x rows x cols
        b = values.shape[0]
        if s.route == 'ens':
            probs = values.new_full((b, s.k), 1 / s.k).float()
            weights, level = probs[:, :, None, None], 'image'
        elif s.level == 'pixel':
            logits = self.router(features.permute(0, 2, 3, 1)) / s.tau                  # B x rows x cols x K
            probs = logits.softmax(-1)
            weights, level = probs.permute(0, 3, 1, 2), 'pixel'
        else:
            probs = self.router(normed).softmax(-1)
            weights, level = probs[:, :, None, None], 'image'
        self._keep(level, probs, probs.argmax(-1, keepdim=True))
        return (values * weights.to(values.dtype)).sum(1, keepdim=True)


# ---------------------------------------------------------------------------------------------------------------- C: FFN
class _Extra(nn.Module):
    """The added hidden units of a widened FFN (fc2 without bias: the pretrained FFN keeps the only output bias)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class ExpertFFN(_Routed):
    """Experts for one block's FFN.  forward(h, dense): h = the block's norm2(x) (B x N x D), dense = its pretrained Mlp (not a
    submodule here, so that the backbone's state dict keys and strict pretrained loading are unchanged)."""

    def __init__(self, dense: nn.Module, spec: Spec):
        super().__init__()
        self.spec, self.impl, self.probe = spec, 'gather', False
        dim, hidden = dense.fc1.in_features, dense.fc1.out_features
        self.copies, self.extra, self.router, self.phi = nn.ModuleList(), None, None, None
        self._divided = None
        if spec.route == 'widen':
            self.extra = _Extra(dim, hidden * (spec.k - 1))
        elif spec.route == 'softmoe':
            assert spec.slots % spec.k == 0
            self.copies = nn.ModuleList(deepcopy(dense) for _ in range(spec.k))
            self.phi = nn.Parameter(torch.randn(dim, spec.slots) / math.sqrt(dim))
            self.scale = nn.Parameter(torch.tensor(math.sqrt(dim)))
            self.gate = nn.Parameter(torch.zeros(()))
        else:
            self.copies = nn.ModuleList(deepcopy(dense) for _ in range(spec.k if spec.shared else spec.k - 1))
            if spec.route == 'hash':
                table = torch.arange(HASH_LEN) % spec.k
                table = table[torch.randperm(HASH_LEN, generator=torch.Generator().manual_seed(HASH_SEED))]
                self.register_buffer('table', table, persistent=False)
            else:
                self.router = Router(dim, spec.k, 'small')

    def experts(self, dense) -> List[nn.Module]:
        if self.spec.route in ('widen',):
            return []
        if self.spec.route == 'softmoe' or self.spec.shared:
            return list(self.copies)
        return [dense] + list(self.copies)

    @torch.no_grad()
    def sync(self, dense):
        for e in self.copies:
            e.load_state_dict(dense.state_dict())
        if self.extra is not None:
            f, w2 = self.spec.k, dense.fc2.weight
            if self._divided is not None and self._divided == (id(w2), w2._version):
                return                                               # already widened since the last load of the FFN
            self.extra.fc1.weight.copy_(dense.fc1.weight.repeat(f - 1, 1))
            self.extra.fc1.bias.copy_(dense.fc1.bias.repeat(f - 1))
            self.extra.fc2.weight.copy_(w2.repeat(1, f - 1) / f)
            w2.div_(f)
            added = self.extra.fc2.weight.view(w2.shape[0], f - 1, w2.shape[1])
            spread_([w2] + [added[:, i] for i in range(f - 1)], w2)
            self._divided = (id(w2), w2._version)

    # ---------------------------------------------------------------- forward
    def _dispatch(self, flat, ids, weights, experts):
        out = flat.new_zeros(flat.shape)
        for e, expert in enumerate(experts):
            if self.impl == 'masked':
                gate = (weights * (ids == e)).sum(-1)
                out = out + expert(flat) * gate[:, None].to(flat.dtype)
                continue
            token, slot = (ids == e).nonzero(as_tuple=True)
            if token.numel():
                y = expert(flat.index_select(0, token))
                out = out.index_add(0, token, y * weights[token, slot, None].to(y.dtype))
        return out

    def _soft(self, h, experts):
        b, n, d = h.shape
        s = self.spec
        logits = F.normalize(h.float(), dim=-1) @ (F.normalize(self.phi.float(), dim=0) * self.scale.float())   # B x N x S
        dispatch, combine = logits.softmax(1), logits.softmax(2)
        slots = (dispatch.transpose(1, 2) @ h.float()).to(h.dtype)                      # B x S x D
        per = s.slots // s.k
        ys = torch.cat([expert(slots[:, i * per:(i + 1) * per]) for i, expert in enumerate(experts)], 1)
        if self.record:
            mass = combine.reshape(b, n, s.k, per).sum(-1)
            self._keep('token', mass, mass.argmax(-1, keepdim=True), gate=(self.gate * GAIN).tanh())
        return combine.to(ys.dtype) @ ys

    def forward(self, h, dense):
        s = self.spec
        b, n, d = h.shape
        self.aux = {}
        if s.route == 'widen':
            return dense(h) + self.extra(h)
        experts = self.experts(dense)
        if s.route == 'softmoe':
            self.aux['gate'] = (self.gate * GAIN).tanh().detach()
            return dense(h) + (self.gate * GAIN).tanh() * self._soft(h, experts)
        flat = h.reshape(b * n, d)
        logits = None
        if s.route == 'hash':
            ids = self.table[:n].repeat(b)[:, None]
            weights = torch.ones(ids.shape, device=h.device)
            probs = F.one_hot(ids[:, 0], s.k).float()
        elif s.level == 'image':
            logits = self.router(h[:, 0])                                               # B x E, from the class token
            probs = logits.softmax(-1)
            img_ids, img_w = top_weights(probs, s.chosen)
            ids, weights = img_ids.repeat_interleave(n, 0), img_w.repeat_interleave(n, 0)
        else:
            logits = self.router(flat)                                                  # (B N) x E
            probs = logits.softmax(-1)
            ids, weights = top_weights(probs, s.chosen)
        routed = self._dispatch(flat, ids, weights, experts).reshape(b, n, d)
        out = 0.5 * dense(h) + 0.5 * routed if s.shared else routed
        if s.level == 'image' and logits is not None:
            self._losses(s, logits, probs, img_ids)
        else:
            self._losses(s, logits, probs, ids)
        if self.record:
            extra = {}
            if self.probe:
                extra['expert_cosine'] = self._cosine(flat, experts)
            if s.level == 'image' and logits is not None:
                self._keep('image', probs, img_ids, **extra)
            else:
                self._keep('token', probs.reshape(b, n, -1), ids.reshape(b, n, -1), **extra)
        return out

    @torch.no_grad()
    def _cosine(self, flat, experts, count: int = 256):
        """Mean pairwise cosine of the experts' outputs on the same `count` tokens (evenly spaced), E x E."""
        pick = flat[torch.linspace(0, flat.shape[0] - 1, min(count, flat.shape[0]), device=flat.device).long()]
        ys = torch.stack([F.normalize(e(pick).float(), dim=-1) for e in experts])       # E x T x D
        return torch.einsum('itd,jtd->ij', ys, ys) / pick.shape[0]


class ExpertEncoder(nn.Module):
    """The ViT with the FFNs of spec.blocks replaced by ExpertFFN (taps and pooled output as the baseline's)."""

    def __init__(self, backbone, spec: Spec):
        super().__init__()
        assert len(backbone.blocks) == 12
        self.backbone, self.spec = backbone, spec
        self.width = backbone.embed_dim
        self.layers = nn.ModuleList(ExpertFFN(backbone.blocks[i].mlp, spec) for i in spec.blocks)

    @staticmethod
    def _block(block, layer, x):
        x = x + block.ls1(block.attn(block.norm1(x)))
        return x + block.ls2(layer(block.norm2(x), block.mlp))

    def forward(self, image, size):
        net = self.backbone
        h, w = size
        x = net.prepare_tokens_with_masks((c._resize(image, (14 * h, 14 * w)) - net.mean) / net.std)
        recompute = getattr(net, 'checkpoint_blocks', False) and self.training and torch.is_grad_enabled()
        where = dict(zip(self.spec.blocks, self.layers))
        maps = []
        for i, block in enumerate(net.blocks):
            if i in where:
                x = self._block(block, where[i], x)
            else:
                x = checkpoint(block, x, use_reentrant=False) if recompute else block(x)
            if i + 1 in TAPS:
                tokens = net.norm(x)
                maps.append(tokens[:, 1:].transpose(1, 2).reshape(-1, self.width, h, w))
        return torch.cat(maps, 1), torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)


# ---------------------------------------------------------------------------------------------------------------- model
class ExpertDepth(variants_moge.Detail12Moge5Blur):
    """detail12_moge5_blur with the experts of `spec`."""
    spec = Spec()
    wide = False                                  # True: DINOv2-B, whose encoder is the network itself

    def __init__(self):
        super().__init__()
        s, pooled = self.spec, self.scene[0].normalized_shape[0]
        if s.part == 'ffn':
            self.encoder = ExpertEncoder(getattr(self.encoder, 'backbone', self.encoder), s)
        elif s.part == 'scale':
            self.scale_experts = ScaleExperts(pooled, s)
        else:
            self.head_experts = HeadExperts(pooled, s)
        self.sync_experts()

    # ------------------------------------------------------------------ parameters
    def backbone(self):
        return getattr(self.encoder, 'backbone', self.encoder)

    def load_encoder(self, state_dict):
        if self.wide and self.spec.part == 'ffn':
            self.backbone().load_state_dict(state_dict, strict=True)
        else:
            super().load_encoder(state_dict)
        self.sync_experts()

    def sync_experts(self):
        """Experts start as copies of the part they replace.  Called by __init__ and load_encoder (after the pretrained
        weights are in): never after training, which would overwrite trained experts."""
        s = self.spec
        if s.part == 'ffn':
            for i, layer in zip(s.blocks, self.encoder.layers):
                layer.sync(self.backbone().blocks[i].mlp)
        elif s.part == 'scale':
            self.scale_experts.sync(self.scene)
        else:
            self.head_experts.sync(self.head)

    def expert_modules(self) -> List[nn.Module]:
        """The copied FFN experts and widened hidden units (C), which start from pretrained weights."""
        if self.spec.part != 'ffn':
            return []
        out = []
        for layer in self.encoder.layers:
            out += list(layer.copies) + ([layer.extra] if layer.extra is not None else [])
        return out

    def param_groups(self):
        old = list(self.backbone().parameters())
        if self.spec.expert_rate == 'encoder':
            old += [p for m in self.expert_modules() for p in m.parameters()]
        ids = {id(p) for p in old}
        return old, [p for p in self.parameters() if id(p) not in ids]

    def routed_modules(self) -> List[Tuple[str, _Routed]]:
        s = self.spec
        if s.part == 'ffn':
            return [('block%d' % (i + 1), layer) for i, layer in zip(s.blocks, self.encoder.layers)]
        return [('scale', self.scale_experts)] if s.part == 'scale' else [('head', self.head_experts)]

    def record_routing(self, on: bool = True, probe: bool = False):
        for _, m in self.routed_modules():
            m.record, m.last_routing = on, None
            if isinstance(m, ExpertFFN):
                m.probe = probe

    def set_impl(self, impl: str):
        assert impl in ('gather', 'masked')
        for _, m in self.routed_modules():
            if isinstance(m, ExpertFFN):
                m.impl = impl

    # ------------------------------------------------------------------ forward
    def _field(self, image, raw, pooled):
        """_MetricMixin._field with the first `outputs` scene outputs mixed by the scale experts."""
        out = self.scene(pooled).float()
        if self.spec.part == 'scale':
            n = self.spec.outputs
            out = torch.cat((self.scale_experts(self.scene[0](pooled)), out[:, n:]), 1)
        shape = c._resize(raw.float(), image.shape[-2:])[:, 0]
        shape = shape - shape.mean((-2, -1), keepdim=True)
        return shape + math.log(3.) + out[:, :1, None], out[:, 1:]

    def forward(self, image):
        if self.spec.part != 'head':
            return super().forward(image)
        h, w = c._grid(image, 1200)                    # DetailDepth.forward, with the depth row of the head from the experts
        maps, pooled = self.encoder(image, (h, w))
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        z = self.head_experts(features, self.scene[0](pooled))
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(z, (1, 1, 1, 1), mode='replicate')
        neighbours = torch.cat([z[:, :, y:y + rows, x:x + cols] for y in range(3) for x in range(3)], 1)
        raw = F.pixel_shuffle((weights * neighbours[:, :, None]).sum(1), 4)
        return self._canonical(image, raw, pooled)

    # ------------------------------------------------------------------ loss
    def aux_terms(self, batch) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        s = self.spec
        total, logs, shares = None, {}, []
        for _, m in self.routed_modules():
            for key, weight, log in (('balance', s.balance, 'balance'), ('z', s.zloss, 'zloss')):
                if key in m.aux:
                    total = weight * m.aux[key] if total is None else total + weight * m.aux[key]
                    logs[log] = logs.get(log, 0.) + float(m.aux[key].detach())
            if 'max_share' in m.aux:
                shares.append(float(m.aux['max_share']))
            if 'gate' in m.aux:
                logs['moe_gate'] = logs.get('moe_gate', 0.) + float(m.aux['gate']) / len(s.blocks)
        if s.source and s.part == 'scale':
            ce = F.cross_entropy(self.scale_experts.last_logits, batch['sharp'].long())
            total = s.source * ce if total is None else total + s.source * ce
            logs['source_ce'] = float(ce.detach())
        if shares:
            logs['max_share'] = sum(shares) / len(shares)
        if total is not None:
            logs['aux'] = float(total.detach())
        return total, logs

    def loss(self, batch, step):
        total, logs = super().loss(batch, step)
        aux, parts = self.aux_terms(batch)
        logs.update(parts)
        if aux is not None:
            total = total + aux
            logs['loss'] = logs.get('loss', 0.) + float(aux.detach())
        return total, logs


class ExpertDepthB(ExpertDepth, vitb.Detail12Moge5BlurViTB):
    """The same on DINOv2-B (768 wide; blocks other than the MoE blocks recomputed in the backward pass as in the ViT-B baseline)."""
    wide = True


# ---------------------------------------------------------------------------------------------------------------- accounting
def _numel(modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def gflop_delta(spec: Optional[Spec], width: int, pooled: int, impl: str = 'gather') -> float:
    """Approximate extra GFLOP per 640 x 480 photo over the dense baseline (2 FLOP per multiply-add; element-wise operations,
    softmax and normalisation not counted, as in the baseline's protocol).  ffn = 2 N (D H + H D), N = 1,201, H = 4 D."""
    if spec is None:
        return 0.0
    k, n = spec.k, TOKENS
    if spec.part == 'scale':
        per = 2 * (pooled * 128 + 128 * spec.outputs)
        flops = per * k + (2 * pooled * k if spec.route in ('soft', 'top1', 'rand') else 0)
        return flops / 1e9
    if spec.part == 'head':
        branch = 2 * HEAD_PIXELS * (9 * 64 * 32 + 32)
        router = 2 * HEAD_PIXELS * 64 * k if spec.level == 'pixel' and spec.route != 'ens' else 2 * pooled * k
        return (k * branch + (router if spec.route != 'ens' else 0)) / 1e9       # wide: the same multiply count as K branches
    d = width
    ffn = 2 * n * 2 * d * 4 * d
    if spec.route == 'widen':
        per = (k - 1) * ffn
    elif spec.route == 'softmoe':
        per = spec.slots * 2 * 2 * d * 4 * d + 3 * 2 * n * spec.slots * d
    else:
        router = 0 if spec.route == 'hash' else 2 * (n if spec.level == 'token' else 1) * d * k
        computed = k if impl == 'masked' else spec.chosen
        per = router + (computed + (1 if spec.shared else 0) - 1) * ffn
    return per * len(spec.blocks) / 1e9


def accounting(model, impl: str = 'gather') -> Dict[str, float]:
    """Total and active parameters and approximate GFLOP of a model of this module (or of a dense baseline, spec None).
    active = total - sum over routed layers of (routed expert parameters) * (1 - k / E) for top-k and hash routing; soft
    mixtures, ensembles, widened layers and masked computation use every parameter.  Frozen random routers are buffers."""
    spec = getattr(model, 'spec', None) if isinstance(model, ExpertDepth) else None
    total = sum(p.numel() for p in model.parameters())
    backbone = getattr(model.encoder, 'backbone', model.encoder)
    width = backbone.embed_dim
    pooled = model.scene[0].normalized_shape[0]
    inactive = 0.0
    if spec is not None and spec.route in ('top1', 'top2', 'hash') and impl == 'gather':
        for i, (_, m) in zip(spec.blocks, model.routed_modules()):
            if isinstance(m, ExpertFFN):
                inactive += _numel(m.experts(backbone.blocks[i].mlp)) * (1 - spec.chosen / spec.k)
            elif isinstance(m, ScaleExperts):
                inactive += _numel(m.experts) * (1 - spec.chosen / spec.k)
    base = BASE_GFLOP[width]
    delta = gflop_delta(spec, width, pooled, impl)
    return {'params': total, 'active_params': int(round(total - inactive)), 'gflop': round(base + delta, 3),
            'gflop_delta': round(delta, 6), 'gflop_rel': round((base + delta) / base, 5), 'impl': impl,
            'gflop_note': 'baseline measured (ARCHITECTURE.md) + analytic delta; not measured for this arm'}


# ---------------------------------------------------------------------------------------------------------------- registry
def builders():
    out = {}
    for key, spec in SPECS.items():
        name = '%s_%s' % (BASE, key)
        out[name] = type('Experts_' + key, (ExpertDepth,), {'name': name, 'spec': spec})
        name = '%s_vitb_%s' % (BASE, key)
        out[name] = type('ExpertsB_' + key, (ExpertDepthB,), {'name': name, 'spec': spec})
    return out


BUILDERS = builders()


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
