"""Loss and output experiments (MoGe-like supervision on our network; our loss on the MoGe-2 copy).

Drafted by an outside job (GPT-6.3-astra) on 2026-12-28, reviewed and checked.  Run with train.py's arguments:
python -m research_reset.match.variants_loss --model detail_patches --run ...
"""
from __future__ import annotations

import math
import sys
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from research_reset.match import candidates as c
from research_reset.match.moge_s import MoGeS


def _labels(batch):
    z = batch['depth'].float()
    valid = batch['valid'].bool() & torch.isfinite(z) & (z > 0)
    return torch.where(valid, z, 1.), valid


def _simple(batch, depth, valid, estimate, log_u, log_k):
    """As in candidates._MetricMixin.loss. Omit both pixel terms for split scale."""
    log_gt = depth.log()
    error = log_u - log_gt
    f, centre = c._intrinsics(estimate)
    ft, ct = c._intrinsics(batch['K'])
    camera = c._robust((f / ft).log()).mean() + 2 * c._robust((centre - ct) / depth.shape[-1]).mean()
    terms = dict(camera=camera, edge=c._edges(error, valid & batch['sharp'].bool()[:, None, None]))
    if log_k is not None:
        terms['metric'] = c._masked(c._robust(error), valid)
        terms['calibrated'] = c._masked(c._robust(log_k - log_gt), valid)
    return terms


def _finish(terms):
    loss = .4 * terms['camera'] + .5 * terms['edge']
    if 'metric' in terms:
        loss = loss + terms['metric'] + .5 * terms['calibrated']
    for key in ('global', 'local', 'scale'):
        if key in terms:
            loss = loss + terms[key]
    return loss, {k: float(v.detach()) for k, v in dict(terms, loss=loss).items()}


def _mean(x, valid, dim):
    return torch.where(valid, x, 0.).sum(dim) / valid.sum(dim).clamp_min(1)


def _align(p, g, valid, axes):
    """B x regions x pixels x 3. Match weighted centres on selected axes and
    weighted RMS radii with a single positive scale. No rotations or axis scaling.
    Both moments stay in the graph: the *gradient* must also ignore map size.
    """
    inv = g[..., 2].clamp_min(.01).reciprocal()
    cap = 10 * _mean(inv, valid, -1)
    inv = torch.where(valid, torch.minimum(inv, cap[..., None]), 0.)
    w = inv.square()
    w = (w / w.sum(-1, keepdim=True).clamp_min(1e-12))[..., None]
    shift_axes = p.new_tensor(axes)

    def centre(x):
        return (w * x).sum(-2, keepdim=True) * shift_axes

    x, y = p - centre(p), g - centre(g)
    pp = (w * x.square()).sum((-2, -1))
    gg = (w * y.square()).sum((-2, -1))
    good = (valid.sum(-1) >= 8) & (pp > 1e-10) & (gg > 1e-10)
    scale = (gg.clamp_min(1e-10) / pp.clamp_min(1e-10)).sqrt()
    scale = torch.where(good, scale, 1.)
    residual = (scale[..., None, None] * x - y) * inv[..., None]
    error = _mean(c._robust(residual).sum(-1), valid, -1)
    return error, scale, good


def _sample(points, valid):
    """One real pixel per occupied 2x2 cell, with its original ray, even at holes."""
    mask, index = F.max_pool2d(valid.float()[:, None], 2, 2, ceil_mode=True, return_indices=True)
    flat = points.flatten(2)
    sample = flat.gather(2, index.flatten(2).expand(-1, flat.shape[1], -1))
    return sample.reshape(*flat.shape[:2], *mask.shape[-2:]), mask[:, 0].bool()


def _tiles(x, side, step):
    """NCHW -> B x tiles x pixels x C, moving the seams between steps."""
    b, channels, h, w = x.shape
    top, left = (37 * step) % side, (53 * step) % side
    x = F.pad(x, (left, -(w + left) % side, top, -(h + top) % side))
    x = x.reshape(b, channels, x.shape[-2] // side, side, x.shape[-1] // side, side)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(b, -1, side * side, channels)


def _local(points, valid, sharp, focal, global_scale, global_good, step):
    """Fit each neighbourhood separately. Use GT balls to avoid fitting through walls.
    The coarsest level sees both sources; only rendered labels enter finer fits.
    """
    levels, available = [], []
    for side in (80, 24, 8):  # half-resolution cells; 160, 48, 16 input pixels
        tiles = _tiles(points, side, step)
        p, g = tiles.split(3, -1)
        keep = _tiles(valid[:, None].float(), side, step)[..., 0].bool()
        if side != 80:
            keep = keep & sharp[:, None, None]
        # Nearest valid sample to the tile centre. Radius = half its physical width.
        d = torch.arange(side, device=g.device).float() - (side - 1) / 2
        distance = (d[:, None].square() + d.square()).flatten()
        idx = torch.where(keep, distance, float('inf')).argmin(-1)
        anchor = g.gather(2, idx[..., None, None].expand(-1, -1, 1, 3))
        radius = side * anchor[..., 2] / focal[:, None, None]
        keep = keep & ((g - anchor).square().sum(-1) <= radius.square())
        err, scale, good = _align(p, g, keep, (1, 1, 1))
        ratio = scale / global_scale
        good = good & global_good & (ratio > .1) & (ratio < 10)
        levels.append(_mean(err, good, 1))
        available.append(good.any(1))
    has = torch.stack(available, 1)
    per_image = _mean(torch.stack(levels, 1), has, 1)
    return _mean(per_image, has.any(1), 0)


def _positive(x, floor):
    """Identity above floor, positive C1 continuation below it (also for negative shifts)."""
    return torch.where(x >= floor, x, floor / (1 + (1 - x / floor).clamp_min(0)))


class DetailGlobal(c.DetailDepth):
    """Unchanged network. Lift the centred log field along *estimated* rays."""
    name = 'detail_global'
    axes = (0, 0, 1)
    local = False
    split_scale = False

    def _geometry(self, image):
        field, estimate, delta = self(image)
        scene = field.mean((-2, -1), keepdim=True)
        q = (field - scene).clamp(-7, 7).exp()
        rays = c._rays(image, estimate)
        xy = rays * q[:, None]
        if delta is not None:
            # Free transverse coordinates permit an axial shift. Project onto
            # the camera rays in least squares: argmin_t ||XY - r (q + t)||².
            extra = delta * q[:, None]
            xy = xy + extra
            shift = (extra * rays).sum((1, 2, 3)) / rays.square().sum((1, 2, 3)).clamp_min(1e-6)
            field = scene + _positive(q + shift[:, None, None], .01).log()
        points = torch.cat((xy, q[:, None]), 1)
        return field, estimate, scene, points

    def loss(self, batch, step):
        image, K = batch['image'], batch['K']
        depth, valid = _labels(batch)
        field, estimate, scene, pred = self._geometry(image)
        log_u = self._log_z(image, field, estimate)
        log_k = None if self.split_scale else self._log_z(image, field, K)
        terms = _simple(batch, depth, valid, estimate, log_u, log_k)

        gt = torch.cat((c._rays(image, K) * depth[:, None], depth[:, None]), 1)
        points, mask = _sample(torch.cat((pred, gt), 1), valid)
        p, g = points.flatten(2).transpose(1, 2)[:, None].split(3, -1)
        err, scale, good = _align(p, g, mask.flatten(1)[:, None], self.axes)
        terms['global'] = _mean(err[:, 0], good[:, 0], 0)
        if self.local:
            focal = c._intrinsics(K)[0].mean(1)
            terms['local'] = _local(points, mask, batch['sharp'].bool(), focal, scale, good, step)
        if self.split_scale:
            # The first scene output already controls log scale. Supervise it
            # directly in metres, in the same gauge as the map used for the fit.
            target = scale[:, 0].detach().log()
            u = self._log_z(image, scene, estimate)[:, 0, 0]
            k = self._log_z(image, scene, K)[:, 0, 0]
            terms['scale'] = _mean(c._robust(u - target) + .5 * c._robust(k - target), good[:, 0], 0)
        return _finish(terms)


class DetailOrigin(DetailGlobal):
    """Scale-only global fit, to isolate the effect of allowing Z translation."""
    name = 'detail_origin'
    axes = (0, 0, 0)


class DetailPatches(DetailGlobal):
    name = 'detail_patches'
    local = True


class DetailSplit(DetailPatches):
    name = 'detail_split'
    split_scale = True


class DetailBranch(DetailSplit):
    """Only untie the scene MLP. Preserve the initial function and camera convention."""
    name = 'detail_branch'

    def __init__(self):
        super().__init__()
        self.scale_head = deepcopy(self.scene)
        original = self.scene[-1][-1]
        for head, rows in ((self.scale_head, slice(0, 1)), (self.scene, slice(1, 5))):
            weight = original.weight[rows]
            last = nn.Linear(original.in_features, len(weight))
            with torch.no_grad():
                last.weight.copy_(weight)
                last.bias.copy_(original.bias[rows])
            head[-1][-1] = last

    def _field(self, image, raw, pooled):
        shape = c._resize(raw.float(), image.shape[-2:])[:, 0]
        shape = shape - shape.mean((-2, -1), keepdim=True)
        scene = math.log(3.) + self.scale_head(pooled).float()[:, :, None]
        return shape + scene, self.scene(pooled).float()


class DetailXYZ(DetailSplit):
    """Add two transverse slope residuals to the same convex depth decoder."""
    name = 'detail_xyz'

    def __init__(self):
        super().__init__()
        self.offset = nn.Conv2d(32, 2, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, image):
        # Same path as DetailDepth through the penultimate head features.
        h, w = c._grid(image, 1200)
        maps, pooled = self.encoder(image, (h, w))
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        hidden = self.head[0](features)
        out = self.head[1](hidden)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode='replicate')
        neighbours = F.unfold(z, 3).reshape(b, 9, 1, rows, cols)
        raw = F.pixel_shuffle((weights * neighbours).sum(1), 4)
        field, estimate, _ = self._canonical(image, raw, pooled)
        delta = c._resize(self.offset(hidden).float(), image.shape[-2:])
        return field, estimate, delta

    @torch.no_grad()
    def predict(self, image, K=None):
        field, estimate, _, _ = self._geometry(image)
        used = estimate if K is None else K
        return {'depth': self._log_z(image, field, used).clamp(-9, 9).exp(), 'K': used}


class ReferenceFit(MoGeS):
    """Experimental control only: native weights/loss, differentiable camera readout.
    Can also load the original checkpoint strictly and score without retraining.
    """
    name = 'reference_fit'

    @staticmethod
    def _readout(image, output, K=None):
        # Fit XY = uv * (a Z + b), with a = W/f, b = a * shift.
        # Work in mean-Z units. Penalize b² weakly so flat maps prefer zero
        # shift. The native NumPy optimizer cuts all paths to XY in training.
        points = output['points'].float()
        z = points[..., 2]
        h, w = z.shape[-2:]
        stride = max(1, min(h, w) // 64)
        sample = points[:, ::stride, ::stride]
        unit = sample[..., 2].mean((1, 2)).clamp_min(1e-6)
        sample = sample / unit[:, None, None, None]
        uv = c._uv(image, (h, w))[:, :, ::stride, ::stride].permute(0, 2, 3, 1)
        r2 = uv.square().sum(-1)
        mass = r2.sum().clamp_min(1e-6)
        dot = (uv * sample[..., :2]).sum(-1)
        d = sample[..., 2]
        rz = (r2 * d).sum((1, 2)) / mass
        rx = dot.sum((1, 2)) / mass
        ridge = 1.02
        if K is None:
            zz = (r2 * d.square()).sum((1, 2)) / mass
            zx = (dot * d).sum((1, 2)) / mass
            a = _positive((zx - rz * rx / ridge) / (zz - rz.square() / ridge).clamp_min(1e-6), .25)
            f = a.reciprocal()[:, None].expand(-1, 2)
            K = c._camera(image, f, torch.zeros_like(f))
        else:
            a = w / K[:, 0, 0].float().clamp_min(1e-4)
        shift = (rx / a - rz) / ridge
        corrected = _positive(z / unit[:, None, None] + shift[:, None, None], .05)
        log_scale = output['metric_scale'].float().clamp_min(1e-8).log() + unit.log()
        return corrected.log() + log_scale[:, None, None], K

    @torch.no_grad()
    def predict(self, image, K=None):
        log_z, used = self._readout(image, self(image), K)
        return {'depth': log_z.clamp(-9, 9).exp(), 'K': used}


class ReferenceSimple(ReferenceFit):
    """Reverse swap. Keep the entire reference forward, train only from simple terms."""
    name = 'reference_simple'

    def __init__(self):
        super().__init__()
        # Neither head is used in the shared readout. No random validity mask,
        # pseudo-labels, or auxiliary gradients to the trunk in this arm.
        self.model.normal_head.requires_grad_(False)
        self.model.mask_head.requires_grad_(False)

    def loss(self, batch, step):
        image = batch['image']
        output = self(image)
        log_u, estimate = self._readout(image, output)
        log_k, _ = self._readout(image, output, batch['K'])
        depth, valid = _labels(batch)
        return _finish(_simple(batch, depth, valid, estimate, log_u, log_k))


BUILDERS = {cls.name: cls for cls in (
    DetailOrigin, DetailGlobal, DetailPatches, DetailSplit, DetailBranch, DetailXYZ,
    ReferenceFit, ReferenceSimple,
)}


if __name__ == '__main__':
    # check.build looks up variants.BUILD at call time. Register in this process
    # only; queue.py can select "module": "variants_next" with its normal args.
    from research_reset.match import check, train, variants

    variants.BUILD.update(BUILDERS)
    if sys.argv[1:2] == ['--check']:
        raise SystemExit(check.main(sys.argv[2:]))
    raise SystemExit(train.main(sys.argv[1:]))
