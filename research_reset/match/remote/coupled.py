"""Coupled, iterated estimation of geometry, scale and camera on the baseline's decoder (PREREG stage 28).

    python -m research_reset.match.remote.coupled --run NAME --model detail12_moge5_blur_cp3 ...        # train.py's arguments

The baseline (detail12_moge5_blur) gives, in one pass, three things from the same features F (the decoder's 64-channel map at 4 x the
token grid, and the pooled [CLS, mean] tokens): the geometry G (the log-depth logits z before convex upsampling, spatial mean removed
at read-out), the log scale s (one number per photo) and the camera c (log focal x, y and the principal point offsets, four numbers).
Here the three are refined for k = 1 .. K steps, each step reading the others:

    G_(k+1) = G_k + dG(F, G_k, s_k, rays(c_k))                                (conv net on F, z, the camera's rays, s; residual)
    s_(k+1) = s_k + ds(pooled tokens, summary(F, G_(k+1)), s_k, c_k)          (MLP, residual in log scale)
    c_(k+1) = c_k + dc(pooled tokens, summary(F, G_(k+1)), s_(k+1), c_k)      (MLP, residual in the raw camera numbers)

(`order='seq'`; with `order='sim'` all three read the state k instead.)  summary = a 2-head attention pooling of [F, z].  Every step is
bounded (0.5 tanh for z and s, 0.25 tanh for the camera numbers), and the last layer of each update starts at zero, so at step 0 every
arm gives exactly the baseline's output, whatever K is.  Iteration 0 is the baseline's own read-out; the loss is the baseline's loss
on every iteration 0..K, weighted gamma^(K - k), gamma = 0.8, the weights normalised to sum to 1 (so the gradient scale is the
baseline's, and a difference is not a learning-rate difference).

Known and unknown cameras: the rays and the scale update read the camera `cond`.  In training, for a random half of the photos `cond`
is the true camera (teacher forcing), otherwise the current estimate; at prediction with a given K (protocol K) it is the given camera,
without one (protocol U) the estimate.  The camera update never reads the true camera (it could copy it).  The camera and scale
remain supervised as in the baseline: estimated camera, known camera and the camera error on every iteration.

Arms (`detail12_moge5_blur_<key>`):
  cp1   K = 1, everything coupled       : the same modules run once, against cp3 (iteration) and the baseline (the modules)
  cp3   K = 3, tied weights, seq order  : the owner's hypothesis
  cp3u  K = 3, untied (own modules per step): sharing against capacity
  cp3s  K = 3, simultaneous update      : order
  cp3x  K = 3, links cut (control X1)   : the same iteration with nominal rays, no s input to the geometry, no geometry summary, no camera
                                          input to the scale and no scale input to the camera: iteration without coupling
  cp3v  K = 3 with k drawn from 1..3 in training : inference-time scaling
  cpg   K = 1, geometry update only (rays and s as inputs) : camera and scale into geometry
  cpsc  K = 1, scale and camera update only (geometry summary as input) : geometry into scale and camera
Every key also exists on DINOv2-B as `detail12_moge5_blur_vitb_<key>`.  Lives in remote/ so that it does not change the code fingerprint of other runs.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from research_reset.match import candidates as c
from research_reset.match import variants, variants_loss, variants_moge
from research_reset.match.remote import train_tilt, vitb

GAMMA = 0.8
S_STEP, Z_STEP, CAM_STEP = 0.5, 0.5, 0.25
NOMINAL = 0.9                                     # the baseline's centre of focal lengths: f / W = 0.9 at a zero output


@dataclass(frozen=True)
class Spec:
    k: int = 3
    g: bool = True            # refine the geometry
    sc: bool = True           # refine scale and camera
    order: str = 'seq'        # 'seq' or 'sim'
    tied: bool = True
    cut: bool = False         # control: cross inputs replaced by constants
    vary: bool = False
    teacher: float = 0.5


SPECS = {
    'cp1': Spec(k=1), 'cp3': Spec(k=3), 'cp3u': Spec(k=3, tied=False), 'cp3s': Spec(k=3, order='sim'), 'cp3x': Spec(k=3, cut=True),
    'cp3v': Spec(k=3, vary=True), 'cpg': Spec(k=1, sc=False), 'cpsc': Spec(k=1, g=False),
}


def grid_rays(K, rows: int, cols: int, height: int, width: int):
    """(B, 2, rows, cols): the angles atan((x - cx) / fx), atan((y - cy) / fy) at the centres of the cells of a rows x cols grid over the photo."""
    xs = (torch.arange(cols, device=K.device, dtype=torch.float32) + .5) / cols * width - .5
    ys = (torch.arange(rows, device=K.device, dtype=torch.float32) + .5) / rows * height - .5
    K = K.float()
    rx = (xs[None, None, :] - K[:, 0, 2][:, None, None]) / K[:, 0, 0].clamp_min(1e-4)[:, None, None]
    ry = (ys[None, :, None] - K[:, 1, 2][:, None, None]) / K[:, 1, 1].clamp_min(1e-4)[:, None, None]
    return torch.stack((rx.expand(-1, rows, cols), ry.expand(-1, rows, cols)), 1).atan()


def raw_camera(K, height: int, width: int):
    """The baseline's four raw camera numbers that give K back (clamped where the baseline's read-out clamps)."""
    K = K.float()
    fx, fy = (K[:, 0, 0] / width / NOMINAL).clamp_min(1e-4).log(), (K[:, 1, 1] / width / NOMINAL).clamp_min(1e-4).log()
    ox = ((K[:, 0, 2] - (width - 1) / 2) / width / .4).clamp(-.999, .999)
    oy = ((K[:, 1, 2] - (height - 1) / 2) / width / .4).clamp(-.999, .999)
    return torch.stack((fx.clamp(-2., 2.), fy.clamp(-2., 2.), torch.atanh(ox), torch.atanh(oy)), 1)


def estimate_camera(image, cam):
    return c._camera(image, NOMINAL * cam[:, :2].clamp(-2., 2.).exp(), .4 * cam[:, 2:].tanh())


def _zero_last(mlp):
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)


class Pool(nn.Module):
    """A 2-head attention pooling of the decoder features and the geometry into one vector."""

    def __init__(self, channels: int = 64, heads: int = 2, width: int = 32):
        super().__init__()
        self.heads, self.width = heads, width
        self.attend = nn.Conv2d(channels + 1, heads, 1)
        self.value = nn.Conv2d(channels + 1, width, 1)
        self.out_dim = heads * width

    def forward(self, features, z):
        x = torch.cat((features, z.to(features.dtype)), 1)
        a = self.attend(x).flatten(2).softmax(-1)                          # (B, heads, P)
        v = self.value(x).flatten(2)                                       # (B, width, P)
        return torch.einsum('bhp,bwp->bhw', a, v).flatten(1)


class Step(nn.Module):
    """One iteration's three updates."""

    def __init__(self, spec: Spec, pooled_dim: int, channels: int = 64):
        super().__init__()
        self.spec = spec
        if spec.g:
            self.geometry = nn.Sequential(c._conv(channels + 1 + 3, 64), c._conv(64, 32), nn.Conv2d(32, 1, 1))
            nn.init.zeros_(self.geometry[-1].weight)
            nn.init.zeros_(self.geometry[-1].bias)
        if spec.sc:
            self.pool = None if spec.cut else Pool(channels)
            summary = 0 if spec.cut else self.pool.out_dim
            d = pooled_dim + summary + 1 + 4
            self.scale = nn.Sequential(nn.LayerNorm(d), c.MLP([d, 128, 1]))
            self.camera = nn.Sequential(nn.LayerNorm(d), c.MLP([d, 128, 4]))
            _zero_last(self.scale[-1])
            _zero_last(self.camera[-1])


class CoupledDepth(variants_moge.Detail12Moge5Blur):
    """detail12_moge5_blur whose geometry, scale and camera are iterated against each other."""
    spec = Spec()

    def __init__(self):
        super().__init__()
        pooled_dim = self.scene[0].normalized_shape[0]
        n = 1 if self.spec.tied else self.spec.k
        self.steps = nn.ModuleList(Step(self.spec, pooled_dim) for _ in range(n))
        self.rollout: Optional[int] = None
        self.train_k: Optional[int] = None
        self._given = None
        self._given_mask = None
        self._replay = None
        self._outs: List = []
        self._gen = torch.Generator().manual_seed(1234)     # the teacher mask has its own stream: the global one is the baseline's
        self._stats = {}

    # ------------------------------------------------------------------ parameters
    def new_parameter_names(self):
        return [n for n, _ in self.named_parameters() if n.startswith('steps.')]

    def set_rollout(self, k):
        self.rollout = k

    def can_run(self, k) -> bool:
        return self.spec.tied or k <= self.spec.k

    def trained_passes(self) -> int:
        return self.spec.k

    def loop_report(self) -> List[float]:
        """The size of each update's last layer (all zero at the start): a loop that never left zero was not used."""
        out = []
        for step in self.steps:
            if self.spec.g:
                out.append(float(step.geometry[-1].weight.abs().max()))
            if self.spec.sc:
                out += [float(step.scale[-1][-1].weight.abs().max()), float(step.camera[-1][-1].weight.abs().max())]
        return out

    # ------------------------------------------------------------------ forward
    def passes(self) -> int:
        if self.rollout is not None:
            return self.rollout
        if self.spec.vary and self.training and self.train_k is not None:
            return self.train_k
        return self.spec.k

    def _front(self, image):
        """DetailDepth.forward up to the head: decoder features, the logits, the convex weights, the pooled tokens, the scene output."""
        h, w = c._grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        return features, out[:, :1], weights, pooled, self.scene(pooled).float()

    @staticmethod
    def _convex(z, weights):
        b, _, rows, cols = z.shape
        padded = F.pad(z, (1, 1, 1, 1), mode='replicate')
        neighbours = torch.cat([padded[:, :, y:y + rows, x:x + cols] for y in range(3) for x in range(3)], 1)
        return F.pixel_shuffle((weights * neighbours[:, :, None]).sum(1), 4)

    def _readout(self, image, weights, z, s, cam):
        """c._MetricMixin._field and _canonical with the state given: (field, estimated K)."""
        shape = c._resize(self._convex(z, weights).float(), image.shape[-2:])[:, 0]
        shape = shape - shape.mean((-2, -1), keepdim=True)
        return shape + math.log(3.) + s[:, :, None], estimate_camera(image, cam)

    def forward(self, image):
        if self._replay is not None:
            return self._replay
        spec = self.spec
        features, z, weights, pooled, scene = self._front(image)
        s, cam = scene[:, :1], scene[:, 1:]
        b, _, rows, cols = z.shape
        height, width = image.shape[-2:]
        teacher = None
        if self._given is not None and self._given_mask is not None:
            teacher = (self._given.float(), self._given_mask.to(image.device))
        nominal = c._camera(image, image.new_full((b, 2), NOMINAL).float(), image.new_zeros((b, 2)).float())
        outs = [self._readout(image, weights, z, s, cam)]
        stats = {}
        for k in range(1, self.passes() + 1):
            assert spec.tied or k <= spec.k, 'untied steps exist for %d iterations' % spec.k
            step = self.steps[0] if spec.tied else self.steps[k - 1]
            estimate = estimate_camera(image, cam)
            if teacher is not None:
                mask = teacher[1][:, None, None]
                cond = torch.where(mask, teacher[0], estimate)
                cond_raw = torch.where(teacher[1][:, None], raw_camera(teacher[0], height, width), cam)
            else:
                cond, cond_raw = estimate, cam
            z_new = z
            if spec.g:
                rays = grid_rays(nominal if spec.cut else cond, rows, cols, height, width)
                s_map = (torch.zeros_like(s) if spec.cut else s)[:, :, None, None].expand(-1, 1, rows, cols)
                z_new = z + Z_STEP * torch.tanh(step.geometry(torch.cat((features, z, rays.to(z.dtype), s_map.to(z.dtype)), 1)))
            zs = z_new if spec.order == 'seq' else z
            s_new, cam_new = s, cam
            if spec.sc:
                summary = [] if spec.cut else [step.pool(features, zs)]
                ds = step.scale(torch.cat([pooled.float()] + [x.float() for x in summary] + [s, torch.zeros_like(cam) if spec.cut else cond_raw], 1))
                s_new = s + S_STEP * torch.tanh(ds)
                ss = s_new if spec.order == 'seq' else s
                dc = step.camera(torch.cat([pooled.float()] + [x.float() for x in summary] + [torch.zeros_like(s) if spec.cut else ss, cam], 1))
                cam_new = cam + CAM_STEP * torch.tanh(dc)
                stats = {'ds': float((s_new - s).abs().mean()), 'dc': float((cam_new - cam).abs().mean())}
            z, s, cam = z_new, s_new, cam_new
            outs.append(self._readout(image, weights, z, s, cam))
        self._outs, self._stats = outs, stats
        field, estimate = outs[-1]
        return field, estimate, None

    @torch.no_grad()
    def predict(self, image, K=None):
        self._given = None if K is None else K
        self._given_mask = None if K is None else torch.ones(len(image), dtype=torch.bool, device=image.device)
        try:
            return super().predict(image, K)
        finally:
            self._given = self._given_mask = None

    # ------------------------------------------------------------------ loss
    def _ours(self, batch, field, estimate):
        """The baseline's own terms (Detail12Moge.parts, unsplit and absolute): cheap enough to score every iteration."""
        image, K = batch['image'], batch['K']
        depth, valid = variants_loss._labels(batch)
        ours = variants_loss._simple(batch, depth, valid, estimate, self._log_z(image, field, estimate), self._log_z(image, field, K))
        return {'camera': .4 * ours['camera'], 'edge': .5 * ours['edge'], 'metric': ours['metric'], 'calibrated': .5 * ours['calibrated']}

    def parts(self, batch):
        """The baseline's terms on the last iteration; its own terms (not MoGe-2's shape terms, which are costly) also on every earlier
        one.  The own terms are weighted gamma^(K - k) and normalised to sum to 1, the shape terms keep weight 1: the gradient scale of the baseline."""
        assert not (self.split or self.relative), 'the cheap per-iteration terms are the unsplit absolute ones'
        image = batch['image']
        self._given = batch['K']
        self._given_mask = (torch.rand(len(image), generator=self._gen) < self.spec.teacher).to(image.device) if self.training else None
        self._replay = None
        try:
            self(image)
            outs = list(self._outs)
            weights = [GAMMA ** (len(outs) - 1 - k) for k in range(len(outs))]
            total = sum(weights)
            ours_sum = {}
            for w, (f, e) in zip(weights[:-1], outs[:-1]):
                for key, value in self._ours(batch, f, e).items():
                    ours_sum[key] = ours_sum.get(key, 0.) + (w / total) * value
            self._replay = outs[-1] + (None,)
            ours, moge, field = super().parts(batch)                        # the baseline's own call, on the last iteration
            for key, value in ours.items():
                ours_sum[key] = ours_sum.get(key, 0.) + (weights[-1] / total) * value
            return ours_sum, moge, field
        finally:
            self._replay = None
            self._given = self._given_mask = None

    def loss(self, batch, step):
        spec = self.spec
        if spec.vary and self.training:
            self.train_k = int(torch.randint(1, spec.k + 1, ()))
        used = float(spec.k if self.train_k is None else self.train_k)
        try:
            total, logs = super().loss(batch, step)
        finally:
            self.train_k = None
        logs['passes'] = used
        logs.update({k: v for k, v in self._stats.items()})
        return total, logs


class CoupledDepthB(CoupledDepth, vitb.Detail12Moge5BlurViTB):
    """The same on DINOv2-B (blocks recomputed in the backward pass as in the ViT-B baseline)."""


def builders():
    out = {}
    for key, spec in SPECS.items():
        out['detail12_moge5_blur_' + key] = type('Coupled_' + key, (CoupledDepth,), {'name': 'detail12_moge5_blur_' + key, 'spec': spec})
        out['detail12_moge5_blur_vitb_' + key] = type('CoupledB_' + key, (CoupledDepthB,), {'name': 'detail12_moge5_blur_vitb_' + key, 'spec': spec})
    return out


BUILDERS = builders()


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
