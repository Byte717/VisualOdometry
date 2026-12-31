"""Self-training and classical two-view targets, written by GPT-6.2 Sol Pro (OpenCode, 2026-12-27), reviewed before use.
Rationale: campaigns/jepa_mac_20261227/external_practical_gpt62sol.md."""

import torch
from torch.nn import functional as F

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.base import DenseDepth


def _project(xyz, K):
    """B x N x 3 camera points -> continuous pixels and planar Z."""
    z = xyz[..., 2]
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), -1)[:, None]
    xy = focal * xyz[..., :2] / z.clamp_min(1e-3)[..., None] + K[:, None, :2, 2]
    return xy, z


def _rays_at(xy, K):
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), -1)[:, None]
    plane = (xy - K[:, None, :2, 2]) / focal
    return torch.cat((plane, torch.ones_like(plane[..., :1])), -1)


def _pixels(grid, size, like):
    h, w = grid
    height, width = size
    y = (torch.arange(h, device=like.device, dtype=like.dtype) + 0.5) * (height / h)
    x = (torch.arange(w, device=like.device, dtype=like.dtype) + 0.5) * (width / w)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), -1).reshape(1, -1, 2).expand(like.shape[0], -1, -1)


def _inside(xy, size, margin):
    extent = xy.new_tensor((size[1], size[0]))
    return ((xy >= margin) & (xy <= extent - margin)).all(-1)


def _sample(field, xy, size):
    """Detached forward sampling; xy has shape B x rows x columns x 2."""
    extent = xy.new_tensor((size[1], size[0]))
    grid = (2 * xy / extent - 1).clamp(-2, 2)
    return F.grid_sample(field.contiguous(), grid.contiguous(), padding_mode='zeros',
                         align_corners=False)


def _reverse(R, t):
    inverse = R.transpose(1, 2).contiguous()
    return inverse, -inverse.bmm(t[..., None]).squeeze(-1)


def _sensitivity(rotated_rays, t, K, z1, z2):
    """Magnitude of d(target pixels)/d(log source Z), in pixels."""
    a = rotated_rays
    t = t[:, None]
    focal = torch.stack((K[:, 0, 0], K[:, 1, 1]), -1)[:, None]
    slope = focal * (a[..., :2] * t[..., 2:] - t[..., :2] * a[..., 2:])
    return slope.norm(dim=-1) * z1 / z2.clamp_min(0.05).square()


def _gray(image):
    luma = image.new_tensor((0.299, 0.587, 0.114))
    std = image.new_tensor(config.STD)
    mean = image.new_tensor(config.MEAN)
    return (image.float() * (luma * std)[None, :, None, None]).sum(1, keepdim=True) + (luma * mean).sum()


def _metric(z):
    return (z >= config.MIN_DEPTH) & (z <= config.MAX_DEPTH)


def _pseudo_loss(log_pred, target, keep, min_count):
    # Count every source image, including empty ones; a handful of points is not a dense label.
    target = torch.where(keep, target, torch.zeros_like(target))
    error = F.smooth_l1_loss(log_pred, target, beta=0.05, reduction='none')
    error = torch.where(keep, error, torch.zeros_like(error)).flatten(1)
    return (error.sum(1) / keep.flatten(1).sum(1).clamp_min(min_count)).mean()


def _logs(loss, keep, **extra):
    values = {'pair': loss.detach(), 'pseudo_coverage': keep.float().mean(), **extra}
    return dict(zip(values, torch.stack(tuple(values.values())).float().tolist()))


class _PseudoDepth(DenseDepth):
    needs_pairs = True
    protocol = 'U'

    def __init__(self, encoder, weight=None):
        super().__init__(encoder)
        self.weight = self.default_weight if weight is None else float(weight)

    def forward(self, image):
        return self.depth_from(self.encoder(image), image.shape[-2:])


class EMAViewDepth(_PseudoDepth):
    name = 'ema_view_depth'
    notes = 'Dense EMA pseudo-depth selected by metric two-view agreement; stronger RGB augmentation for the student.'
    default_weight = 0.25
    warmup = 400
    ramp_end = 900

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        # A stateless teacher uses the same architecture with independent, checkpointed
        # tensors. This neither constructs another pretrained encoder nor adds optimizer state.
        self._ema_names = tuple(
            (name, f'_ema_{index}', isinstance(tensor, torch.nn.Parameter))
            for index, (name, tensor) in enumerate((*self.named_parameters(), *self.named_buffers()))
        )
        for name, shadow, is_parameter in self._ema_names:
            current = self.get_parameter(name) if is_parameter else self.get_buffer(name)
            self.register_buffer(shadow, current.detach().clone())

    @torch.no_grad()
    def after_step(self, step):
        rate = max(0.01, 1.0 / (step + 1))
        for name, shadow, is_parameter in self._ema_names:
            average = self.get_buffer(shadow)
            if is_parameter:
                average.lerp_(self.get_parameter(name).detach(), rate)
            else:
                average.copy_(self.get_buffer(name))

    @torch.no_grad()
    def _teacher(self, image):
        state = {name: self.get_buffer(shadow) for name, shadow, _ in self._ema_names}
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            return torch.func.functional_call(self, state, (image,))
        finally:
            for module, training in modes:
                module.training = training

    @torch.no_grad()
    def _targets(self, pairs):
        image1, image2 = pairs['image1'], pairs['image2']
        size = image1.shape[-2:]
        K1, K2, R, t = (pairs[k].float() for k in ('K1', 'K2', 'R', 't'))
        log1 = F.avg_pool2d(self._teacher(image1).float().log()[:, None], 2)
        log2 = F.avg_pool2d(self._teacher(image2).float().log()[:, None], 2)
        h, w = log1.shape[-2:]
        pixels = _pixels((h, w), size, K1)
        a = R.bmm(geometry.rays(K1, h, w, size).flatten(2)).transpose(1, 2)
        z1 = log1.flatten(1).exp()
        xy2, z_projected = _project(a * z1[..., None] + t[:, None], K2)

        # Do not interpolate through depth discontinuities or rely on zero padding.
        span1 = F.max_pool2d(log1, 3, stride=1, padding=1) + F.max_pool2d(-log1, 3, stride=1, padding=1)
        span2 = F.max_pool2d(log2, 3, stride=1, padding=1) + F.max_pool2d(-log2, 3, stride=1, padding=1)
        gray1, gray2 = (F.avg_pool2d(_gray(image), 2) for image in (image1, image2))

        def standardize(gray):
            centered = gray - gray.mean((2, 3), keepdim=True)
            return centered / centered.square().mean((2, 3), keepdim=True).sqrt().clamp_min(0.05)

        field = torch.cat((log2, span2, standardize(gray2)), 1)
        sampled_log2, sampled_span2, sampled_gray2 = _sample(field, xy2.reshape(-1, h, w, 2), size).flatten(2).unbind(1)
        z2 = sampled_log2.exp()
        R_back, t_back = _reverse(R, t)
        point2 = _rays_at(xy2, K2) * z2[..., None]
        xy_back, z_back = _project(point2.bmm(R_back.transpose(1, 2)) + t_back[:, None], K1)
        keep = (_metric(z1) & _metric(z2) & _metric(z_back) & (z_projected > 0.05)
                & _inside(pixels, size, 3) & _inside(xy2, size, 3)
                & (span1.flatten(1) < 0.15) & (sampled_span2 < 0.15)
                & ((sampled_log2 - z_projected.clamp_min(0.05).log()).abs() < 0.10)
                & ((xy_back - pixels).norm(dim=-1) < 1.5)
                & (_sensitivity(a, t, K2, z1, z_projected) > 8)
                & ((standardize(gray1).flatten(1) - sampled_gray2).abs() < 0.6))
        target = 0.5 * (log1.flatten(1) + z_back.clamp_min(config.MIN_DEPTH).log())
        return target.reshape(-1, h, w), keep.reshape(-1, h, w)

    def pair_loss(self, pairs, step):
        ramp = min(1.0, max(0.0, (step - self.warmup) / (self.ramp_end - self.warmup)))
        if ramp == 0:
            return self.head.bias.sum() * 0, {'pair': 0.0, 'pseudo_coverage': 0.0, 'pseudo_ramp': 0.0}
        target, keep = self._targets(pairs)
        image = pairs['image1']
        # Stronger photometric jitter plus mirroring; undo the mirror on the student
        # prediction so that every pose and pseudo-label stays in its original frame.
        shape = (image.shape[0], 1, 1, 1)
        flip = torch.rand(shape, device=image.device) < 0.5
        gain = 0.8 + 0.4 * torch.rand(shape, device=image.device, dtype=image.dtype)
        offset = 0.4 * (torch.rand(shape, device=image.device, dtype=image.dtype) - 0.5)
        view = torch.where(flip, image.flip((-1,)), image) * gain + offset
        pred = self(view).float().log()
        pred = torch.where(flip[:, 0], pred.flip((-1,)), pred)
        log_pred = F.avg_pool2d(pred[:, None], 2)[:, 0]
        loss = _pseudo_loss(log_pred, target, keep, min_count=256)
        return self.weight * ramp * loss, _logs(loss, keep, pseudo_ramp=loss.new_tensor(ramp))


class StereoPseudoDepth(_PseudoDepth):
    name = 'stereo_pseudo_depth'
    notes = 'Direct sparse metric pseudo-labels from reciprocal epipolar patch matching; no learned teacher.'
    default_weight = 0.15
    bins = 64
    radius = 4

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.register_buffer('planes', torch.linspace(0., 1., self.bins))

    @classmethod
    def _patches(cls, image):
        gray = _gray(image)
        h, w = gray.shape[-2:]
        r = cls.radius
        padded = F.pad(gray, (r, r, r, r))
        # A dilated 3x3 luma stencil; only centres with full support are scored.
        return torch.cat([padded[..., y:y + h, x:x + w]
                          for y in (0, r, 2 * r) for x in (0, r, 2 * r)], 1)

    def _search(self, source, destination, pixels, K1, K2, R, t, size):
        """Evaluate log-spaced source Z hypotheses on each ray, then refine the peak."""
        batch, n, _ = pixels.shape
        a = _rays_at(pixels, K1).bmm(R.transpose(1, 2))
        limits = pixels.new_tensor((config.MIN_DEPTH, config.MAX_DEPTH)).log()
        step = (limits[1] - limits[0]) / (self.bins - 1)
        logs = torch.lerp(limits[0], limits[1], self.planes.float())
        xyz = a[:, :, None] * logs.exp()[None, None, :, None] + t[:, None, None]
        xy, z2 = _project(xyz.reshape(batch, -1, 3), K2)
        xy, z2 = xy.reshape(batch, n, self.bins, 2), z2.reshape(batch, n, self.bins)
        usable = _inside(xy, size, self.radius + 0.5) & _metric(z2)

        query = _sample(source, pixels[:, :, None], size)
        candidate = _sample(destination, xy, size)
        query = query - query.mean(1, keepdim=True)
        candidate = candidate - candidate.mean(1, keepdim=True)
        query_norm = query.norm(dim=1)
        candidate_norm = candidate.norm(dim=1)
        score = (query * candidate).sum(1) / (query_norm * candidate_norm).clamp_min(1e-6)
        usable = usable & (query_norm > 0.06) & (candidate_norm > 0.06)
        score = score.masked_fill(~usable, -2.0)

        peak, best = score.max(-1, keepdim=True)
        index = torch.arange(self.bins, device=pixels.device)
        distinct = (index - best).abs() * step >= 0.24
        alternative = score.masked_fill(~distinct, -2.0).amax(-1)
        left = score.gather(-1, (best - 1).clamp_min(0))
        right = score.gather(-1, (best + 1).clamp_max(self.bins - 1))
        # Sub-bin quadratic interpolation only between real samples at an interior peak.
        interior = (best > 0) & (best < self.bins - 1) & (left > -2.0) & (right > -2.0)
        curvature = (2 * peak - left - right).clamp_min(1e-6)
        refine = (0.5 * (right - left) / curvature).clamp(-0.5, 0.5)
        log_z = limits[0] + step * (best + torch.where(interior, refine, 0.0)).squeeze(-1)
        z = log_z.exp()
        match, match_z = _project(a * z[..., None] + t[:, None], K2)
        keep = (_inside(pixels, size, self.radius + 0.5)
                & _inside(match, size, self.radius + 0.5) & _metric(match_z)
                & interior.squeeze(-1) & (peak.squeeze(-1) > 0.85)
                & (alternative > -2.0) & (peak.squeeze(-1) - alternative > 0.05)
                & (_sensitivity(a, t, K2, z, match_z) > 12))
        return log_z, match, match_z, keep

    @torch.no_grad()
    def _targets(self, pairs, grid, size):
        K1, K2, R, t = (pairs[k].float() for k in ('K1', 'K2', 'R', 't'))
        pixels = _pixels(grid, size, K1)
        source, destination = (self._patches(pairs[k]) for k in ('image1', 'image2'))
        log_z, match, z_projected, keep = self._search(source, destination, pixels, K1, K2, R, t, size)
        R_back, t_back = _reverse(R, t)
        log_back, back, _, reciprocal = self._search(destination, source, match, K2, K1, R_back, t_back, size)
        keep = (keep & reciprocal & ((back - pixels).norm(dim=-1) < 1.5)
                & ((log_back - z_projected.clamp_min(0.05).log()).abs() < 0.12))
        return log_z.reshape(-1, *grid), keep.reshape(-1, *grid)

    def pair_loss(self, pairs, step):
        image = pairs['image1']
        size = image.shape[-2:]
        grid = (size[0] // config.PATCH, size[1] // config.PATCH)
        target, keep = self._targets(pairs, grid, size)
        log_pred = F.interpolate(self(image).float().log()[:, None], size=grid,
                                 mode='bilinear', align_corners=False)[:, 0]
        loss = _pseudo_loss(log_pred, target, keep, min_count=8)
        return self.weight * loss, _logs(loss, keep)


ARMS = {arm.name: arm for arm in (EMAViewDepth, StereoPseudoDepth)}
