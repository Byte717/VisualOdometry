"""One-change variants of detail_depth (campaign recurrent_depth_20261228).  Each differs from the reference in one thing.

    detail_loop    blocks 5-8 run a second time through the same weights, behind a gate that starts at 0 (= the reference)
    detail12       control for the loop: the same twelve block passes with the real, separate blocks 9-12
    detail_metric  no camera model: the network's log field is metric log depth, the focal length is not used
    detail_ray     the decoder also sees per-pixel camera rays (given focal for half the training photos, else estimated)
    detail_focal   Depth Pro's idea: a separate small ViT for the focal length, trained by the focal label only
    detail_once    a two-block core (width 256, 15 x 20 tokens) between encoder and decoder, run once
    detail_shared  the same core, the same weights, run four times, carrying log depth q and log scale s
    detail_untied  four separate copies of the core: the compute of detail_shared with four times its weights
    detail_local   the reference's weights, plus a loss on depth shape inside tiles (scale of each tile ignored)

The loop, twelve-block, focal and core drafts came from outside jobs (GPT-6.2-astra-pro, GPT-6.3-astra) and were reviewed
here; all start bit-identical to the reference except detail_focal (its focal head is new) and detail_metric.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_reset.match import candidates as c

__all__ = ['BUILD']


class _LoopEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, image, size):
        net = self.backbone
        h, w = size
        x = net.prepare_tokens_with_masks((c._resize(image, (14 * h, 14 * w)) - net.mean) / net.std)
        maps = []
        for i, block in enumerate(net.blocks, 1):
            x = block(x)
            if i in (2, 4, 6):
                maps.append(net.norm(x)[:, 1:].transpose(1, 2).reshape(-1, 384, h, w))
        first = x
        for block in list(net.blocks)[4:]:
            x = block(x)
        tokens = net.norm(first + self.gate.tanh() * (x - first))
        maps.append(tokens[:, 1:].transpose(1, 2).reshape(-1, 384, h, w))
        return torch.cat(maps, 1), torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)


class _FullEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        for i in range(4, 8):                                    # places for blocks 9-12; strict loading fills them
            backbone.blocks.append(deepcopy(backbone.blocks[i]))

    def forward(self, image, size):
        return self.backbone(image, size, taps=(2, 4, 6, 12))


class _Wrapped(c.DetailDepth):
    """detail_depth whose pretrained weights live in encoder.backbone."""

    def load_encoder(self, state_dict: Dict[str, Tensor]) -> None:
        backbone = self.encoder.backbone
        omitted = tuple(f'blocks.{i}.' for i in range(len(backbone.blocks), 12))
        backbone.load_state_dict({k: v for k, v in state_dict.items() if not k.startswith(omitted)}, strict=True)

    def param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        pretrained = list(self.encoder.backbone.parameters())
        ids = {id(p) for p in pretrained}
        return pretrained, [p for p in self.parameters() if id(p) not in ids]


class DetailLoop(_Wrapped):
    name = 'detail_loop'

    def __init__(self):
        super().__init__()
        self.encoder = _LoopEncoder(self.encoder)

    def loss(self, batch, step):
        total, stats = super().loss(batch, step)
        return total, {**stats, 'gate': float(self.encoder.gate.detach().tanh())}


class Detail12(_Wrapped):
    name = 'detail12'

    def __init__(self):
        super().__init__()
        self.encoder = _FullEncoder(self.encoder)


class DetailMetric(c.DetailDepth):
    name = 'detail_metric'

    def _log_z(self, image, field, K):
        return field


class DetailRay(c.DetailDepth):
    name = 'detail_ray'

    def __init__(self):
        super().__init__()
        self.ray_fine, self.ray_mid = nn.Conv2d(2, 48, 1), nn.Conv2d(2, 48, 1)
        for layer in (self.ray_fine, self.ray_mid):              # zero: starts as the reference
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self._known: Optional[Tuple[Tensor, Tensor]] = None      # (K, which photos get it)

    def forward(self, image):
        h, w = c._grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        camera = self.scene(pooled).float()[:, 1:]
        used = c._camera(image, .9 * camera[:, :2].clamp(-2., 2.).exp(), .4 * camera[:, 2:].tanh()).detach()
        if self._known is not None:
            K, given = self._known
            used = torch.where(given[:, None, None], K.float(), used)
        rays = c._rays(image, used)
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        fine = fine + self.ray_fine(c._resize(rays, fine.shape[-2:]))
        mid = mid + self.ray_mid(c._resize(rays, mid.shape[-2:]))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode='replicate')
        near = torch.cat([z[:, :, y:y + rows, x:x + cols] for y in range(3) for x in range(3)], 1)
        return self._canonical(image, F.pixel_shuffle((weights * near[:, :, None]).sum(1), 4), pooled)

    def loss(self, batch, step):
        given = (torch.arange(len(batch['K']), device=batch['K'].device) + step) % 2 == 0
        self._known = (batch['K'], given)
        try:
            return super().loss(batch, step)
        finally:
            self._known = None

    @torch.no_grad()
    def predict(self, image: Tensor, K: Optional[Tensor] = None) -> Dict[str, Tensor]:
        self._known = None if K is None else (K, torch.ones(len(K), dtype=torch.bool, device=K.device))
        try:
            return super().predict(image, K)
        finally:
            self._known = None


class DetailFocal(c.DetailDepth):
    name = 'detail_focal'

    def __init__(self):
        super().__init__()
        self.scene[-1][-1] = nn.Linear(128, 3)                   # the depth stream keeps log scale and the centre
        self.focal_encoder = c._Prefix()
        self.focal_encoder.blocks = self.focal_encoder.blocks[:4]
        self.reduce_focal = c._conv(384, 32, 1)
        self.spatial_focal = nn.Sequential(c._conv(32 + 1 + 2, 32), nn.AvgPool2d(2), c._conv(32, 32))
        self.focal_head = nn.Sequential(nn.LayerNorm(1568), nn.Linear(1568, 48), nn.SiLU(), nn.Linear(48, 2))
        for layer in (self.scene[-1][-1], self.focal_head[-1]):
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)

    def load_encoder(self, state_dict):
        super().load_encoder(state_dict)
        omitted = tuple(f'blocks.{i}.' for i in range(4, 12))
        self.focal_encoder.load_state_dict({k: v for k, v in state_dict.items() if not k.startswith(omitted)}, strict=True)

    def param_groups(self):
        pretrained = list(self.encoder.parameters()) + list(self.focal_encoder.parameters())
        ids = {id(p) for p in pretrained}
        return pretrained, [p for p in self.parameters() if id(p) not in ids]

    def _canonical(self, image, raw, pooled):
        field, centre = self._field(image, raw, pooled)
        size = c._grid(image, 432)
        patches, summary = self.focal_encoder(image, size, taps=(4,))
        shape = c._resize(raw.detach().float(), size)
        shape = shape - shape.mean((-2, -1), keepdim=True)
        uv = c._uv(image, size).expand(image.shape[0], -1, -1, -1)
        spatial = self.spatial_focal(torch.cat((self.reduce_focal(patches), shape, uv), 1)).mean((-2, -1))
        log_f = self.focal_head(torch.cat((summary, pooled.detach(), spatial), 1)).float()
        return field, c._camera(image, .9 * log_f.clamp(-2., 2.).exp(), .4 * centre.tanh()), None

    def loss(self, batch, step):
        """The reference's terms, except that depth errors cannot move the estimated camera (Depth Pro trains it apart)."""
        image, K = batch['image'], batch['K']
        target = batch['depth'].float()
        valid = batch['valid'].bool() & torch.isfinite(target) & (target > 0)
        log_z = torch.where(valid, target, 1.).log()
        field, estimate, _ = self(image)
        error = self._log_z(image, field, estimate.detach()) - log_z
        metric = c._masked(c._robust(error), valid)
        calibrated = c._masked(c._robust(self._log_z(image, field, K) - log_z), valid)
        edge = c._edges(error, valid & batch['sharp'].bool()[:, None, None])
        f, centre = c._intrinsics(estimate)
        ft, ct = c._intrinsics(K)
        focal = c._robust((f / ft).log()).mean()
        camera = focal + 2 * c._robust((centre - ct) / image.shape[-1]).mean()
        total = metric + .5 * calibrated + .4 * camera + .5 * edge
        stats = dict(loss=total, metric=metric, calibrated=calibrated, camera=camera, focal=focal, edge=edge)
        return total, {k: v.detach().item() for k, v in stats.items()}


WIDTH, HEADS = 256, 8


class _Block(nn.Module):
    """Pre-norm self-attention and MLP written with plain matmuls (the same on MPS in training and evaluation)."""

    def __init__(self):
        super().__init__()
        self.norm, self.qkv, self.out = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        attention = ((q * (WIDTH // HEADS) ** -.5) @ k.transpose(-1, -2)).softmax(-1)
        x = x + self.out((attention @ v).transpose(1, 2).reshape(b, n, WIDTH))
        return x + self.ff(x)


class _Step(nn.Module):
    """One update of the hidden state, the relative log depth q and the log scale s from the fixed evidence."""

    def __init__(self):
        super().__init__()
        self.enter = nn.Linear(128 + 128 + 2, WIDTH)
        self.blocks = nn.Sequential(_Block(), _Block())
        self.norm = nn.LayerNorm(WIDTH)
        nn.init.zeros_(self.norm.weight)                          # the update starts at zero: the model starts as the reference
        self.leave = nn.Linear(WIDTH, 128)
        self.dq, self.ds = nn.Linear(128, 1, bias=False), nn.Linear(128, 1)
        nn.init.normal_(self.dq.weight, std=.001)
        nn.init.normal_(self.ds.weight, std=.001)
        nn.init.zeros_(self.ds.bias)
        nn.init.zeros_(self.leave.bias)

    def forward(self, evidence, hidden, q, s):
        state = torch.cat((q, s.expand_as(q)), -1).to(hidden.dtype)
        update = self.leave(self.norm(self.blocks(self.enter(torch.cat((hidden, evidence, state), -1)))))
        q = q + self.dq(update).float()
        return hidden + update, q - q.mean(1, keepdim=True), s + self.ds(update.mean(1, keepdim=True)).float()


class _Core(c.DetailDepth):
    share, iterations = True, 1

    def __init__(self):
        super().__init__()
        self.steps = nn.ModuleList(_Step() for _ in range(1 if self.share else self.iterations))
        self.rollout: Optional[int] = None                        # evaluation only: another number of passes

    def forward(self, image):
        h, w = c._grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        projected = self.project(maps)
        coarse = F.avg_pool2d(projected, 2)
        b, _, rows, cols = coarse.shape
        evidence = coarse.flatten(2).transpose(1, 2)
        hidden, scene = evidence, self.scene(pooled).float()
        q = scene.new_zeros((b, rows * cols, 1))
        s = scene[:, :1, None]                                    # canonical log scale minus log 3, as in the reference
        for i in range(self.iterations if self.rollout is None else self.rollout):
            hidden, q, s = self.steps[0 if self.share else i](evidence, hidden, q, s)
        refined = projected + c._resize((hidden - evidence).transpose(1, 2).reshape(b, 128, rows, cols), (h, w))
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, refined])
        out = self.head(features)
        _, _, height, width = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, height, width).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode='replicate')
        near = torch.cat([z[:, :, y:y + height, x:x + width] for y in range(3) for x in range(3)], 1)
        size = image.shape[-2:]
        shape = c._resize(F.pixel_shuffle((weights * near[:, :, None]).sum(1), 4).float(), size)
        shape = shape + c._resize(q.transpose(1, 2).reshape(b, 1, rows, cols), size)
        field = shape[:, 0] - shape[:, 0].mean((-2, -1), keepdim=True) + math.log(3.) + s
        focal = .9 * scene[:, 1:3].clamp(-2., 2.).exp()
        return field, c._camera(image, focal, .4 * scene[:, 3:].tanh()), None


class DetailOnce(_Core):
    name, share, iterations = 'detail_once', True, 1


class DetailShared(_Core):
    name, share, iterations = 'detail_shared', True, 4


class DetailUntied(_Core):
    name, share, iterations = 'detail_untied', False, 4


def tiled_shape(error: Tensor, valid: Tensor, size: Optional[int], shift: Tuple[int, int] = (0, 0)) -> Tensor:
    """Robust error left after removing each tile's own mean log-depth error (= its own scale); size None = whole photo.

    error, valid: BxHxW.  Tiles without two valid pixels do not count.
    """
    b, h, w = error.shape
    weight = valid.to(error.dtype)
    error = torch.where(valid, error, torch.zeros_like(error))
    rows, cols = (h, w) if size is None else (size, size)
    top, left = (0, 0) if size is None else (shift[0] % size, shift[1] % size)
    pad = (left, -(left + w) % cols, top, -(top + h) % rows)

    def tiles(x):
        x = F.pad(x, pad)
        return x.reshape(b, x.shape[1] // rows, rows, x.shape[2] // cols, cols)

    e, v = tiles(error), tiles(weight)
    count = v.sum((2, 4), keepdim=True)
    mean = (e * v).sum((2, 4), keepdim=True) / count.clamp_min(1)
    keep = v * (count >= 2)
    return (c._robust(e - mean) * keep).sum() / keep.sum().clamp_min(1)


class DetailLocal(c.DetailDepth):
    """MoGe-2 supervises depth shape in whole photos and in patches, each free to choose its scale; the reference does
    not.  Same network; the loss gains the same idea in log depth.  LiDAR frames skip the finest tiles, as MoGe does."""
    name = 'detail_local'
    SIZES_SHARP, SIZES_LIDAR = (None, 120, 40), (None, 120)

    def forward(self, image):
        out = super().forward(image)
        self._field_out = out[0]
        return out

    def loss(self, batch, step):
        total, logs = super().loss(batch, step)
        target = batch['depth'].float()
        valid = batch['valid'].bool() & torch.isfinite(target) & (target > 0)
        # log depth = field + a constant per photo, which every tile mean removes
        error = self._field_out - torch.where(valid, target, 1.).log()
        self._field_out = None
        shift = (step * 37, step * 53)
        terms = []
        for i, sharp in enumerate(batch['sharp'].tolist()):
            if not valid[i].any():
                continue
            sizes = self.SIZES_SHARP if sharp else self.SIZES_LIDAR
            terms.append(sum(tiled_shape(error[i:i + 1], valid[i:i + 1], s, shift) for s in sizes) / len(sizes))
        shape = sum(terms) / len(terms) if terms else error.sum() * 0.
        total = total + shape
        logs['shape'] = shape.detach().item()
        logs['loss'] = total.detach().item()
        return total, logs


BUILD = {m.name: m for m in (DetailLoop, Detail12, DetailMetric, DetailRay, DetailFocal, DetailOnce, DetailShared, DetailUntied, DetailLocal)}
