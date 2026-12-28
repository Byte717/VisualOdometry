"""Arms that add a pose-pair signal to the plain supervised control.  The labelled part and predict() are DenseDepth's, untouched.

Shortcuts a JEPA loss can take without learning metres, and what is done here about each:
  predictor ignores the motion   -> action_gap() measures it; 'jepa_which_motion' punishes it directly
  predictor assumes one depth    -> passes a true-vs-wrong-motion test with no scene depth at all.  action_gap() therefore also
                                    looks for the best |t| multiple of near and far patches separately (near_best, far_best).
                                    In 'latent_warp', 'jepa_render', 'photo_warp' the motion can act only through the decoder depth
  patches photo 1 never saw, or that do not move (rotation only, around the epipole)
                                 -> loss weighted by `useful`, from rays, rotation and the direction of t, never its length
                                    (so 'jepa_dir' cannot read the length off the loss weights)
  blurry average prediction      -> targets are centred per patch position, so the average scores like predicting zero, and a
                                    within-photo term asks each prediction to match its own patch better than the other patches
  DINO's position code           -> the same centring removes it; otherwise "nothing moved" looks right to a feature warp
  target collapse                -> EMA target + labelled anchor; tgt_std, tgt_std_ratio (now / first step), tgt_rank are logged
  |t| guessable from direction   -> makes 'jepa_dir' an unfair control; check real pairs with motion_spread()
Too little camera motion cannot be repaired here (the sampler must filter by |t|): `shift_2p5m` logs the mean patch shift."""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.jepa_r2 import config
from research_reset.jepa_r2.arms.base import DenseDepth
from research_reset.jepa_r2.geometry import rays, reproject

EMA, STAT_EMA = 0.996, 0.98
NCE_WEIGHT, NCE_TEMPERATURE = 0.1, 0.1


# ------------------------------------------------ helpers
def _floats(**values) -> Dict[str, float]:
    """Tensors -> floats with one device sync."""
    return dict(zip(values, torch.stack([v.detach().float().reshape(()) for v in values.values()]).tolist()))


def _mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def _unit(t: torch.Tensor) -> torch.Tensor:
    return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _map(tokens: torch.Tensor, grid) -> torch.Tensor:
    return tokens.transpose(1, 2).contiguous().reshape(tokens.shape[0], -1, *grid)


def _corners(at: torch.Tensor, h: int, w: int):
    """grid_sample coordinates (B, ..., 2) -> flat index and bilinear weight (B, ..., 4) of the four neighbours on an h x w map."""
    x, y = (((at[..., i] + 1) * n - 1) / 2 for i, n in ((0, w), (1, h)))
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    x0, y0 = x.detach().floor().clamp(max=w - 2), y.detach().floor().clamp(max=h - 2)
    a, b, i = x - x0, y - y0, (y0 * w + x0).long()
    return torch.stack([i, i + 1, i + w, i + w + 1], -1), torch.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1)


def _sample(source: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """F.grid_sample(source, at, padding_mode='border', align_corners=False).  On MPS (torch 2.8) that padding does not exist and
    grid_sample has no backward pass at all."""
    index, weight = _corners(at, *source.shape[-2:])
    flat = source.flatten(2)
    out = sum(flat.gather(2, index[..., k].flatten(1)[:, None].expand(-1, flat.shape[1], -1)) * weight[..., k].flatten(1)[:, None]
              for k in range(4))
    return out.reshape(*source.shape[:2], *at.shape[1:-1])


def _warp(source2, depth1, K1, K2, R, t, size):
    """geometry.warp, but able to run on MPS."""
    at, valid, _ = reproject(depth1, K1, K2, R, t, size)
    return _sample(source2, at), valid


def _land(pairs, grid, size, t_over_z: torch.Tensor):
    """Where patches of photo 2 (at depth Z in camera 2) lie in photo 1.  t_over_z (B, 3) -> pixels (B, N, 2), inside (B, N)."""
    x = pairs['R'].transpose(1, 2) @ (rays(pairs['K2'], *grid, size).flatten(2) - t_over_z[:, :, None])
    z, K1 = x[:, 2].clamp_min(1e-3), pairs['K1']
    u = K1[:, 0, 0, None] * x[:, 0] / z + K1[:, 0, 2, None]
    v = K1[:, 1, 1, None] * x[:, 1] / z + K1[:, 1, 2, None]
    return torch.stack([u, v], -1), (x[:, 2] > 1e-3) & (u >= 0) & (u <= size[1]) & (v >= 0) & (v <= size[0])


def shift(pairs, grid, size, t_over_z: torch.Tensor) -> torch.Tensor:
    """(B, N): how far the translation alone moves each patch, rotation removed, in patches."""
    a, b = _land(pairs, grid, size, 0 * t_over_z)[0], _land(pairs, grid, size, t_over_z)[0]
    return (a - b).norm(dim=-1) * grid[1] / size[1]


def useful(pairs, grid, size) -> torch.Tensor:
    """(B, N) in [0, 1] for patches of photo 2: how surely photo 1 saw it (|t| / Z of 0, 0.1, 0.25), times how much depth matters
    there (shift at |t| / Z = 0.1, full weight from one patch).  Needs no depth and does not depend on |t|."""
    way = _unit(pairs['t'])
    seen = sum(_land(pairs, grid, size, s * way)[1].float() for s in (0.0, 0.1, 0.25)) / 3
    return seen * shift(pairs, grid, size, 0.1 * way).clamp(max=1)


def motion_spread(t: torch.Tensor, R: torch.Tensor, k: int = 8) -> Dict[str, float]:
    """For a whole set of pairs, best one or two per place: does |t| vary, and can it be guessed from what 'jepa_dir' is told?
    length_r2 = share of the variance of ln |t| that the k nearest other pairs in (direction, rotation) explain; near 0 is good."""
    t, R = t.detach().cpu().double(), R.detach().cpu().double()
    ln = t.norm(dim=-1).clamp_min(1e-6).log()
    turn = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1) / 2
    x = torch.cat([_unit(t), turn / turn.std().clamp_min(1e-6)], -1)
    q = torch.quantile(ln, torch.tensor([0.1, 0.5, 0.9], dtype=ln.dtype))
    out = {'t_median': float(q[1].exp()), 't_p90_over_p10': float((q[2] - q[0]).exp()), 'ln_t_std': float(ln.std(unbiased=False))}
    if len(t) > 4 * k:
        d = torch.cdist(x, x).fill_diagonal_(float('inf'))
        guess = ln[d.topk(k, largest=False).indices].mean(1)
        out['length_r2'] = float(1 - (ln - guess).square().mean() / ln.var(unbiased=False).clamp_min(1e-12))
    return out


def latent_loss(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor):
    """pred, target (B, N, C), w (B, N) -> (loss, L1 part, matching part).  Matching: each prediction must pick its own patch out
    of all patches of the same photo."""
    l1 = _mean((pred - target).abs().mean(-1), w)
    sim = F.normalize(pred, dim=-1, eps=1e-3) @ F.normalize(target, dim=-1, eps=1e-3).transpose(1, 2) / NCE_TEMPERATURE
    nce = _mean(-F.log_softmax(sim, -1).diagonal(dim1=1, dim2=2), w)
    return l1 + NCE_WEIGHT * nce, l1, nce


class Target(nn.Module):
    """Slow copy of the encoder, plus running statistics (mean per patch position and channel, spread per channel).
    Order in a pair_loss: prime(raw), normalise everything, form the loss, observe(raw).  So a batch is never normalised with its
    own statistics (they would carry target values into the source features); only the very first batch has to be."""

    def __init__(self, encoder):
        super().__init__()
        self.net = copy.deepcopy(encoder).requires_grad_(False)
        n = (config.H // encoder.patch) * (config.W // encoder.patch)
        self.register_buffer('mean', torch.zeros(n, encoder.dim))
        self.register_buffer('var', torch.ones(encoder.dim))
        self.register_buffer('first_std', torch.zeros(()))
        self.register_buffer('started', torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)['layers'][-1]

    @torch.no_grad()
    def prime(self, raw: torch.Tensor) -> None:
        """First batch ever: start the statistics from it.  Later: nothing."""
        if not bool(self.started):
            var = raw.var((0, 1), unbiased=False)
            self.mean.copy_(raw.mean((0, 1)).expand_as(self.mean))
            self.var.copy_(var)
            self.first_std.copy_(var.sqrt().mean())
            self.started.fill_(True)

    @torch.no_grad()
    def observe(self, raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """After the loss: update the statistics with raw target features; returns the collapse monitors."""
        x = (raw - raw.mean((0, 1))).flatten(0, 1)
        cov = x.T @ x / x.shape[0]
        std = cov.diagonal().clamp_min(0).sqrt().mean()
        self.mean.lerp_(raw.mean(0), 1 - STAT_EMA)
        self.var.lerp_((raw - self.mean).square().mean((0, 1)), 1 - STAT_EMA)
        rank = cov.diagonal().sum().square() / cov.square().sum().clamp_min(1e-12)     # participation ratio, no eigen-solver
        return {'tgt_std': std, 'tgt_std_ratio': std / self.first_std.clamp_min(1e-6), 'tgt_rank': rank}

    def normalise(self, features: torch.Tensor) -> torch.Tensor:
        # clones: a later observe() must not change tensors saved for backward
        return (features - self.mean.clone()) / self.var.clamp_min(1e-6).sqrt()

    @torch.no_grad()
    def follow(self, encoder) -> None:
        for slow, fast in zip(self.net.parameters(), encoder.parameters()):
            slow.lerp_(fast.detach(), 1 - EMA)


def _fourier(d: torch.Tensor, bands: int = 5) -> torch.Tensor:
    x = d[..., None] * (math.pi * 2.0 ** torch.arange(bands, device=d.device, dtype=d.dtype))
    return torch.cat([d, x.sin().flatten(-2), x.cos().flatten(-2)], -1)


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class _Block(nn.Module):
    """Attention of q to ctx (q itself if ctx is None), then an MLP."""

    def __init__(self, w: int, heads: int = 6):
        super().__init__()
        self.heads = heads
        self.nq, self.nc, self.nm = nn.LayerNorm(w), nn.LayerNorm(w), nn.LayerNorm(w)
        self.q, self.kv, self.o = nn.Linear(w, w), nn.Linear(w, 2 * w), nn.Linear(w, w)
        self.mlp = _mlp(w, 2 * w, w)

    def forward(self, q, ctx=None, mask=None):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        k, v = self.kv(self.nc(q if ctx is None else ctx)).chunk(2, -1)
        y = F.scaled_dot_product_attention(split(self.q(self.nq(q))), split(k), split(v), attn_mask=mask)
        q = q + self.o(y.transpose(1, 2).flatten(2))
        return q + self.mlp(self.nm(q))


class Predictor(nn.Module):
    """Photo 1 tokens + rays + motion -> features of photo 2.  Rays of photo 2 are turned into camera 1's axes, so rotation is
    already solved and what is left to learn is the shift t / Z, where Z has to come from the tokens."""

    def __init__(self, dim: int, width: int = 192, depth: int = 2):
        super().__init__()
        self.token, self.place = nn.Linear(dim, width), nn.Linear(33, width)
        self.action = _mlp(16, width, 3 * width)
        self.norm, self.move = nn.LayerNorm(width), _mlp(width, 2 * width, width)
        self.blocks = nn.ModuleList([_Block(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, tokens1, K1, K2, R, t, grid, size, hidden: Optional[torch.Tensor] = None):
        d1 = _unit(rays(K1, *grid, size).flatten(2).transpose(1, 2))
        d2 = _unit(rays(K2, *grid, size).flatten(2).transpose(1, 2) @ R)              # row vectors: R^T d
        c = -(t[:, None] @ R)[:, 0]                                                  # centre of camera 2 in camera 1
        length = c.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        eye = torch.eye(3, device=R.device, dtype=R.dtype)
        a = torch.cat([c, c / length, length.log(), (R - eye).flatten(1)], -1)
        scale, move, query = self.action(a)[:, None].chunk(3, -1)
        ctx = self.token(tokens1) + self.place(_fourier(d1))
        ctx = ctx + self.move(self.norm(ctx) * (1 + scale) + move)
        q = self.place(_fourier(d2)) + query
        mask = None if hidden is None else ~hidden[:, None, None, :]
        for block in self.blocks:
            q = block(q, ctx, mask)
        return self.out(q)


# ------------------------------------------------ arms
class PairArm(DenseDepth):
    needs_pairs = True
    default_weight = 0.5

    def __init__(self, encoder, weight: Optional[float] = None):
        super().__init__(encoder)
        self.weight = self.default_weight if weight is None else float(weight)


class _EmaArm(PairArm):
    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.target = Target(encoder)

    def after_step(self, step):
        self.target.follow(self.encoder)


class JepaMotion(_EmaArm):
    name = 'jepa_motion'
    notes = 'plain + predict EMA features of photo 2 from photo 1, rays and the motion in metres'

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.build(encoder.dim)

    def build(self, dim):
        self.predictor = Predictor(dim)

    def motion(self, t: torch.Tensor) -> torch.Tensor:
        """What the predictor is told about the translation."""
        return t

    def imagine(self, enc: dict, pairs, R, t) -> torch.Tensor:
        return self.predictor(enc['layers'][-1], pairs['K1'], pairs['K2'], R, self.motion(t), enc['grid'], pairs['image1'].shape[-2:])

    def look(self, enc, pairs, R, t):
        """-> (imagine(...), (B, N) 1 where that prediction rests on something photo 1 shows).  Subclasses may override."""
        p = self.imagine(enc, pairs, R, t)
        return p, torch.ones_like(p[..., 0])

    def extra(self, enc, pairs, target, w):
        """Hook for a subclass: (added loss, added logs)."""
        return 0.0, {}

    def pair_loss(self, pairs, step):
        raw, size = self.target(pairs['image2']), pairs['image1'].shape[-2:]
        self.target.prime(raw)
        y = self.target.normalise(raw)
        enc = self.encoder(pairs['image1'])
        p, seen = self.look(enc, pairs, pairs['R'], pairs['t'])
        w = useful(pairs, enc['grid'], size) * seen
        loss, l1, nce = latent_loss(p, y, w)
        added, logs = self.extra(enc, pairs, y, w)
        monitors = self.target.observe(raw)
        zero = _mean(y.abs().mean(-1), w)
        return self.weight * (loss + added), _floats(
            pair=loss, latent_l1=l1, latent_nce=nce, skill=(zero - l1) / zero.clamp_min(1e-6), useful=w.mean(),
            shift_2p5m=shift(pairs, enc['grid'], size, pairs['t'] / 2.5).mean(), **monitors, **logs)

    @torch.no_grad()
    def action_gap(self, pairs) -> Dict[str, float]:
        """Latent L1 (matching loss: *_nce) on the same patches of photo 2 under different motions and trivial predictions.  Does
        not update the running statistics.  All rows of one comparison use the same patches: those every motion in it can predict.
        `support` is their weight share (nan errors if none); near, far and *_best share the patches of the nine |t| multiples.

        `true` below shuffled, shuffled_t, double_t, copy, copy_rotated, mean: the motion is used.  Necessary only: a predictor that
        puts the whole room at 2.5 m passes.  near_best, far_best: the multiple of t (0.4 to 2.5) that predicts the nearest and
        farthest third of patches best.  Scene depth used: both about 1.  One assumed depth Z0: Z0 / Z, so near_best > 1 > far_best,
        and near_over_far_best is about far_over_near_depth.  Near and far come from the model's OWN depth of photo 2, so this is
        blurred while that depth is poor; a floor-is-near habit can pass it too; and it never shows that the decoder profits.
        best = nan: the prediction does not react to |t| at all (always so for 'jepa_dir')."""
        size, R, t = pairs['image1'].shape[-2:], pairs['R'], pairs['t']
        y, y1 = (self.target.normalise(self.target(pairs[k])) for k in ('image2', 'image1'))
        enc = self.encoder(pairs['image1'])
        w = useful(pairs, enc['grid'], size)
        far = torch.ones(len(t), *enc['grid'], device=t.device, dtype=t.dtype)       # t = 0: any depth gives the same place
        turned, _ = _warp(_map(y1, enc['grid']), far, pairs['K2'], pairs['K1'], R.transpose(1, 2), torch.zeros_like(t), size)
        moved = {'true': self.look(enc, pairs, R, t), 'shuffled': self.look(enc, pairs, R.roll(1, 0), t.roll(1, 0)),
                 'shuffled_t': self.look(enc, pairs, R, t.roll(1, 0)), 'double_t': self.look(enc, pairs, R, 2 * t)}
        guesses = {**{k: p for k, (p, _) in moved.items()},
                   'copy': y1, 'copy_rotated': turned.flatten(2).transpose(1, 2), 'mean': torch.zeros_like(y)}
        shared = w * torch.stack([seen for _, seen in moved.values()]).amin(0)
        out, nan = {'support': shared.sum() / w.sum().clamp_min(1e-6)}, w.new_tensor(float('nan'))
        for name, p in guesses.items():
            _, l1, nce = latent_loss(p, y, shared)
            out[name], out[name + '_nce'] = (torch.where(shared.sum() > 0, v, nan) for v in (l1, nce))

        z2 = self.depth_from(self.encoder(pairs['image2']), size).log()
        z2 = F.avg_pool2d(z2[:, None], self.encoder.patch).flatten(1)
        rank = z2.argsort(1).argsort(1).float() / z2.shape[1]
        steps = torch.linspace(-math.log(2.5), math.log(2.5), 9, device=t.device)
        tried = [self.look(enc, pairs, R, t * s) for s in steps.exp()]
        errors, w = [(p - y).abs().mean(-1) for p, _ in tried], w * torch.stack([seen for _, seen in tried]).amin(0)
        depth = {}
        for name, part in (('near', rank < 1 / 3), ('far', rank >= 2 / 3)):
            wp = w * part.float()
            out[name] = torch.where(wp.sum() > 0, _mean((guesses['true'] - y).abs().mean(-1), wp), nan)
            depth[name] = _mean(z2, wp)
            curve = torch.stack([_mean(e, wp) for e in errors])
            i = int(curve.argmin())
            best = steps[i]
            if 0 < i < len(steps) - 1:                                               # vertex of the parabola through three points
                a, b, c = curve[i - 1], curve[i], curve[i + 1]
                best = best + 0.5 * (a - c) / (a - 2 * b + c).clamp_min(1e-9) * (steps[1] - steps[0])
            out[name + '_best'] = best.exp() if curve.max() - curve.min() > 1e-5 else best * float('nan')
        out['near_over_far_best'] = out['near_best'] / out['far_best']
        out['far_over_near_depth'] = (depth['far'] - depth['near']).exp()
        out['shift_2p5m'] = shift(pairs, enc['grid'], size, t / 2.5).mean()
        return {**_floats(**out), **motion_spread(t, R)}


class JepaDir(JepaMotion):
    name = 'jepa_dir'
    notes = 'jepa_motion with the translation reduced to its unit direction; control for what metres add'

    def motion(self, t):
        return _unit(t)


class JepaWhichMotion(JepaMotion):
    """jepa_motion + "which of these translations really happened?".  The wrong ones keep the direction and rotation and take their
    length from other pairs of the batch, so true and wrong lengths have the same spread and cannot be told apart without the scene:
    ignoring the length costs ln(number of candidates).  Assuming one depth for all scenes still earns part of it."""

    name = 'jepa_which_motion'
    notes = 'own idea: jepa_motion + classify the true |t| among lengths borrowed from other pairs by prediction error'
    swaps, temperature, gamma = 3, 0.03, 0.2

    def extra(self, enc, pairs, target, w):
        t = pairs['t']
        length = t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scores, usable = [], []
        for k in range(min(self.swaps, len(t) - 1) + 1):
            other = length.roll(k, 0)
            p = self.imagine(enc, pairs, pairs['R'], t / length * other)
            scores.append(-((p - target).abs().mean(-1) * w).sum(1) / w.sum(1).clamp_min(1e-6) / self.temperature)
            usable.append((other / length).log().abs()[:, 0] > 0.3 if k else torch.ones_like(length[:, 0], dtype=torch.bool))
        usable = torch.stack(usable, 1)
        logits = torch.stack(scores, 1).masked_fill(~usable, -1e4)
        ce = F.cross_entropy(logits, torch.zeros(len(t), dtype=torch.long, device=t.device))
        return self.gamma * ce, {'which_ce': ce, 'which_chance': usable.float().sum(1).log().mean(),
                                 'which_acc': (logits.argmax(1) == 0).float().mean()}


class JepaRender(JepaMotion):
    """The motion can act only through the model's own depth map.  Along the ray of each patch of photo 2, 32 depths are tried; a
    try counts if photo 1's predicted depth agrees that a surface is there; the features found are averaged by that agreement and
    must match photo 2.  Tries outside photo 1 are left out, and so is a patch with no try inside (decided by the pose alone).  Every try on the ray competes, so a wrong depth gets a gradient from several patches away, where
    'latent_warp' only sees its neighbours.  Unlike gpt.py's arms it uses no DINO matches: the target is the feature itself."""

    name = 'jepa_render'
    notes = 'own idea: photo 2 features rendered from photo 1 features through the decoder depth and the metric pose'
    tries, sigma = 32, 0.2

    def build(self, dim):
        self.refine = _mlp(dim, 192, dim)
        nn.init.normal_(self.refine[-1].weight, std=1e-3)

    def imagine(self, enc, pairs, R, t):
        return self.look(enc, pairs, R, t)[0]

    def look(self, enc, pairs, R, t):
        size, (h, w) = pairs['image1'].shape[-2:], enc['grid']
        B, D, K1 = len(t), self.tries, pairs['K1']
        ln1 = F.avg_pool2d(self.depth_from(enc, size).log()[:, None], self.encoder.patch // 2)
        f1 = self.target.normalise(enc['layers'][-1])
        bins = torch.linspace(math.log(0.3), math.log(12.0), D, device=t.device).exp()
        X2 = rays(pairs['K2'], h, w, size).flatten(2)[:, :, None] * bins[None, None, :, None]      # (B, 3, D, N)
        x = (X2.flatten(2).transpose(1, 2) - t[:, None]) @ R                                       # rows of R^T (X2 - t)
        z = x[..., 2]
        safe = z.clamp_min(1e-2)
        u = (K1[:, 0, 0, None] * x[..., 0] / safe + K1[:, 0, 2, None]) * 2 / size[1] - 1
        v = (K1[:, 1, 1, None] * x[..., 1] / safe + K1[:, 1, 2, None]) * 2 / size[0] - 1
        outside = ((z <= 1e-2) | (u.abs() > 1) | (v.abs() > 1)).reshape(B, D, h * w)
        at = torch.stack([u, v], -1).reshape(B, D, h * w, 2).clamp(-2, 2)
        off = safe.log().reshape(B, D, h * w) - _sample(ln1, at)[:, 0]
        # squared near the surface, linear far away: keeps a gradient without a runaway score
        score = -2 * (torch.sqrt(1 + (off / self.sigma) ** 2) - 1)
        # a finite fill keeps a ray with no try inside free of nan; the product then empties it
        share = score.masked_fill(outside, -1e9).softmax(1) * (~outside).float()
        index, weight = _corners(at, h, w)                                                         # (B, D, N, 4)
        mix = (share[..., None] * weight).transpose(1, 2).flatten(2)
        p = mix.new_zeros(B, h * w, h * w).scatter_add(2, index.transpose(1, 2).flatten(2), mix) @ f1
        return p + self.refine(p), (~outside).any(1).float()


class JepaMask(_EmaArm):
    name = 'jepa_mask'
    notes = 'plain + I-JEPA-style masked-block feature prediction within photo 1, no motion; control for any JEPA term'

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.predictor = Predictor(encoder.dim)                                      # same size as jepa_motion's

    @staticmethod
    def blocks(B: int, grid, device) -> torch.Tensor:
        """(B, N) bool, True = hidden: four blocks per photo, each 15-20 % of the patches, aspect 0.75-1.5."""
        h, w = grid
        r = torch.rand(B, 4, 4)
        area, aspect = (0.15 + 0.05 * r[..., 0]) * h * w, 0.75 * 2 ** r[..., 1]
        bh, bw = (area * aspect).sqrt().round().clamp(1, h - 1), (area / aspect).sqrt().round().clamp(1, w - 1)
        top, left = (r[..., 2] * (h - bh + 1)).floor(), (r[..., 3] * (w - bw + 1)).floor()
        y, x = torch.arange(h)[None, None, :, None], torch.arange(w)[None, None, None, :]
        e = (..., None, None)
        hit = (y >= top[e]) & (y < (top + bh)[e]) & (x >= left[e]) & (x < (left + bw)[e])
        return hit.any(1).flatten(1).to(device)

    def pair_loss(self, pairs, step):
        image, K = pairs['image1'], pairs['K1']
        raw = self.target(image)
        self.target.prime(raw)
        y = self.target.normalise(raw)
        grid = (image.shape[-2] // self.encoder.patch, image.shape[-1] // self.encoder.patch)
        hidden = self.blocks(len(image), grid, image.device)
        enc = self.encoder(image, patch_mask=hidden)
        still = torch.eye(3, device=K.device, dtype=K.dtype).expand(len(K), 3, 3)
        p = self.predictor(enc['layers'][-1], K, K, still, torch.zeros_like(K[:, 0]), grid, image.shape[-2:], hidden=hidden)
        w = hidden.float()
        loss, l1, nce = latent_loss(p, y, w)
        monitors = self.target.observe(raw)
        zero = _mean(y.abs().mean(-1), w)
        return self.weight * loss, _floats(pair=loss, latent_l1=l1, latent_nce=nce, skill=1 - l1 / zero.clamp_min(1e-6),
                                           hidden=w.mean(), **monitors)


class LatentWarp(_EmaArm):
    """Cosine distance, so a sample taken between patches (shorter vector) is not favoured or punished.  The predictor starts as
    the identity: pretrained features already correspond across views, so the depth gets a meaningful gradient from step 1.
    The loss is a mean over all points.  One that leaves the frame is charged a constant: its error at the frame's edge or without
    parallax, whichever is larger.  So leaving never pays, and a photo with no point inside does not look perfect."""

    name = 'latent_warp'
    notes = 'plain + feature reprojection: photo 1 features vs EMA features of photo 2 where the predicted depth puts them'

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.refine = _mlp(encoder.dim, 192, encoder.dim)
        nn.init.normal_(self.refine[-1].weight, std=1e-3)

    def compare(self, f1: torch.Tensor, y2: torch.Tensor, depth: torch.Tensor, pairs, t):
        """f1, y2 normalised tokens; depth full size -> (cosine distance, valid), on a grid of half patches."""
        size, half = depth.shape[-2:], self.encoder.patch // 2
        grid = (size[0] // self.encoder.patch, size[1] // self.encoder.patch)
        z = F.avg_pool2d(depth.log()[:, None], half)[:, 0].exp()
        p = F.interpolate(_map(f1 + self.refine(f1), grid), size=z.shape[-2:], mode='bilinear', align_corners=False)
        found, valid = _warp(_map(y2, grid), z, pairs['K1'], pairs['K2'], pairs['R'], t, size)
        return 1 - F.cosine_similarity(p, found, dim=1, eps=1e-3), valid.float()

    def pair_loss(self, pairs, step):
        raw = self.target(pairs['image2'])
        self.target.prime(raw)
        y2 = self.target.normalise(raw)
        enc = self.encoder(pairs['image1'])
        depth = self.depth_from(enc, pairs['image1'].shape[-2:])
        f1 = self.target.normalise(enc['layers'][-1])
        err, valid = self.compare(f1, y2, depth, pairs, pairs['t'])
        with torch.no_grad():
            still, inside = self.compare(f1, y2, depth, pairs, torch.zeros_like(pairs['t']))
            both, nan = valid * inside, err.new_tensor(float('nan'))
            # the depth helps only if no_parallax is above warp_err; same points, nan if there are none
            seen_err, seen_still = (torch.where(both.sum() > 0, _mean(e, both), nan) for e in (err, still))
        loss = torch.where(valid > 0, err, torch.maximum(err.detach(), still)).mean()
        monitors = self.target.observe(raw)
        return self.weight * loss, _floats(pair=loss, warp_err=seen_err, no_parallax=seen_still, warp_valid=valid.mean(), **monitors)


class PhotoWarp(PairArm):
    """Monodepth2-style.  Averages over 2 x 2 and 5 x 5 pixels widen the reach of the gradient.  A pixel whose 3 x 3 window leaves the
    frame, or that the un-warped photo 2 explains better, is charged the un-warped error, so pushing pixels out of view gains nothing.
    Colours are compared on the photos without colour jitter (clean1, clean2); the encoder still sees the jittered photo 1."""

    name = 'photo_warp'
    notes = 'plain + photometric reprojection (SSIM + L1, auto-masking) with the metric pose; the classical rival (Monodepth2)'
    default_weight = 1.0
    pools, smooth = (1, 2, 5), 1e-3

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.register_buffer('mean', torch.tensor(config.MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(config.STD).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def window(x: torch.Tensor) -> torch.Tensor:
        """Mean over the 3 x 3 window of SSIM."""
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), 3, 1)

    @classmethod
    def difference(cls, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """(B, h, w): 0.85 (1 - SSIM) / 2 + 0.15 L1, images in [0, 1]."""
        m = cls.window
        ma, mb = m(a), m(b)
        va, vb, cab = m(a * a) - ma * ma, m(b * b) - mb * mb, m(a * b) - ma * mb
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim = (2 * ma * mb + c1) * (2 * cab + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        return 0.85 * ((1 - ssim) / 2).clamp(0, 1).mean(1) + 0.15 * (a - b).abs().mean(1)

    def photometric(self, depth: torch.Tensor, pairs):
        """depth (B, H, W) of photo 1 -> (loss, share of pixels where the warp is in use)."""
        one, two = (pairs[k] * self.std + self.mean for k in ('clean1', 'clean2'))
        size, total, used = depth.shape[-2:], 0.0, 0.0
        for k in self.pools:
            a, b, z = one, two, depth
            if k > 1:
                a, b = F.avg_pool2d(one, k), F.avg_pool2d(two, k)
                z = F.avg_pool2d(depth.log()[:, None], k)[:, 0].exp()
            moved, valid = _warp(b, z, pairs['K1'], pairs['K2'], pairs['R'], pairs['t'], size)
            err, still = self.difference(moved, a), self.difference(b, a)
            whole = self.window(valid[:, None].float())[:, 0] > 0.99                 # one bad pixel of nine gives 0.89
            use = whole & (err < still)
            total = total + torch.where(use, err, still).mean() / len(self.pools)
            used = used + use.float().mean() / len(self.pools)
        inv = 1 / depth
        inv = inv / inv.mean((1, 2), keepdim=True)
        gx = (inv[:, :, 1:] - inv[:, :, :-1]).abs() * torch.exp(-(one[..., 1:] - one[..., :-1]).abs().mean(1))
        gy = (inv[:, 1:] - inv[:, :-1]).abs() * torch.exp(-(one[..., 1:, :] - one[..., :-1, :]).abs().mean(1))
        return total + self.smooth * (gx.mean() + gy.mean()), used

    def pair_loss(self, pairs, step):
        depth = self.depth_from(self.encoder(pairs['image1']), pairs['image1'].shape[-2:])
        loss, used = self.photometric(depth, pairs)
        return self.weight * loss, _floats(pair=loss, warp_used=used)


class InverseMotion(PairArm):
    """Rotation and the direction of t can be read off without depth; only the length needs metres, so it has its own term."""

    name = 'inverse_motion'
    notes = 'plain + predict translation (metres) and rotation between two photos from their features'

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        w = 192
        self.token, self.place = nn.Linear(encoder.dim, w), nn.Linear(33, w)
        self.photo, self.ask = nn.Parameter(torch.randn(2, w) * 0.02), nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.blocks = nn.ModuleList([_Block(w) for _ in range(2)])
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 10))                  # direction 3, ln length 1, rotation 6
        nn.init.normal_(self.out[-1].weight, std=1e-3)
        with torch.no_grad():
            self.out[-1].bias.copy_(torch.tensor([0, 0, 0.1, math.log(0.3), 1, 0, 0, 0, 1, 0]))

    def estimate(self, pairs):
        """-> t (B, 3) metres, ln |t| (B,), R (B, 3, 3)"""
        size, tokens = pairs['image1'].shape[-2:], []
        B = len(pairs['t'])
        enc = self.encoder(torch.cat([pairs['image1'], pairs['image2']]))
        for i, f in enumerate(enc['layers'][-1].split(B)):
            d = _unit(rays(pairs[f'K{i + 1}'], *enc['grid'], size).flatten(2).transpose(1, 2))
            tokens.append(self.token(f) + self.place(_fourier(d)) + self.photo[i])
        x = torch.cat([self.ask.expand(B, -1, -1), *tokens], 1)
        for block in self.blocks:
            x = block(x)
        o = self.out(x[:, 0])
        ln = o[:, 3].clamp(-6, 3)
        a = F.normalize(o[:, 4:7], dim=-1, eps=1e-3)
        b = F.normalize(o[:, 7:10] - (a * o[:, 7:10]).sum(-1, keepdim=True) * a, dim=-1, eps=1e-3)
        c = torch.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                         a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], -1)
        return F.normalize(o[:, :3], dim=-1, eps=1e-3) * ln.exp()[:, None], ln, torch.stack([a, b, c], 1)

    def pair_loss(self, pairs, step):
        t, ln, R = self.estimate(pairs)
        true_ln = pairs['t'].norm(dim=-1).clamp_min(1e-2).log()
        move = (t - pairs['t']).abs().sum(-1).mean()
        length, turn = (ln - true_ln).abs().mean(), (R - pairs['R']).abs().sum((1, 2)).mean()
        base = (true_ln - true_ln.median()).abs().mean()                             # always answering the batch's median length
        loss = move + 0.5 * length + turn
        return self.weight * loss, _floats(pair=loss, t_l1=move, ln_length=length, ln_length_median=base, rot_l1=turn)


ARMS = {c.name: c for c in (JepaMotion, JepaDir, JepaMask, LatentWarp, PhotoWarp, InverseMotion, JepaWhichMotion, JepaRender)}
