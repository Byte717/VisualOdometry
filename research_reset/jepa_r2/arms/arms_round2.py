"""Exploratory round 2, written by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed; PhotoWarp12 added here.  All arms keep DenseDepth's labelled loss and RGB-only prediction."""

import torch

from research_reset.jepa_r2 import config, geometry
from research_reset.jepa_r2.arms.jepa import PairArm, PhotoWarp, _floats, _sample


F = torch.nn.functional


def perturb_motion(pairs, mode):
    """Change only the poses, before any visibility, matching or weighting decisions."""
    p = dict(pairs)
    edges = [('R', 't')]
    if 'R13' in p:
        edges.append(('R13', 't13'))
    for r, s in edges:
        R, t = pairs[r], pairs[s]
        if mode == 'shuffle':
            # One permutation of complete camera rigs. No fixed row for B > 1.
            if len(t) > 1:
                p[r], p[s] = R.roll(1, 0), t.roll(1, 0)
            else:
                p[s] = -t
        elif mode in ('dir', 'length'):
            length = t.norm(dim=-1, keepdim=True)
            direction = t / length.clamp_min(1e-6)
            if mode == 'dir':
                p[s] = 0.30 * direction
            else:
                p[s] = direction * (length.roll(1, 0) if len(t) > 1 else 2 * length)
        elif mode != 'true':
            raise ValueError(mode)
    return p


def _clean(pairs, i):
    # PairSampler provides clean, ImageNet-normalised images. Also accept base.py's minimal batch.
    key = f'clean{i}'
    return pairs[key] if key in pairs else pairs[f'image{i}']


class _PhotoControl(PhotoWarp):
    """Delegate the entire original loss, including its masks and smoothness, to PhotoWarp."""

    def pair_loss(self, pairs, step):
        p = perturb_motion(pairs, self.motion)
        p['clean1'], p['clean2'] = _clean(pairs, 1), _clean(pairs, 2)
        return super().pair_loss(p, step)


class PhotoShuffle(_PhotoControl):
    name, motion = 'photo_warp_shuffle', 'shuffle'
    notes = 'photo_warp with complete relative poses borrowed from other batch rows'


class PhotoDir(_PhotoControl):
    name, motion = 'photo_warp_dir', 'dir'
    notes = 'photo_warp with correct rotation and translation direction at a fixed 0.30 m'


class PhotoLength(_PhotoControl):
    name, motion = 'photo_warp_length', 'length'
    notes = 'photo_warp with correct rotation and direction, and permuted baseline lengths'


def _has_third(p):
    third = 'clean3' in p or 'image3' in p
    if (third or any(k in p for k in ('K3', 'R13', 't13'))) and not (
            third and all(k in p for k in ('K3', 'R13', 't13'))):
        raise ValueError('Third view requires clean3 or image3, K3, R13 and t13')
    return third


class RGBConsistency(PairArm):
    name = 'rgb_consistency'
    notes = 'Pose-free log-depth consistency under reflection and colour transfer from neighbouring RGB'

    def pair_loss(self, pairs, step):
        image = pairs['image1']
        size = image.shape[-2:]
        live = self.depth_from(self.encoder(image), size).log()
        with torch.no_grad():
            # Use the neighbours only as colour donors; no camera or correspondence information.
            a = _clean(pairs, 1)
            donors = [_clean(pairs, 2)]
            if 'clean3' in pairs or 'image3' in pairs:
                donors.append(_clean(pairs, 3))
            offset = sum(b.mean((2, 3), keepdim=True) for b in donors) / len(donors)
            shifted = a + 0.5 * (offset - a.mean((2, 3), keepdim=True)).clamp(-1, 1)
            target = self.depth_from(self.encoder(shifted.flip(-1)), size).log().flip(-1)
        loss = F.smooth_l1_loss(live, target, beta=0.05)
        return self.weight * loss, _floats(pair=loss)


def _project(z, K1, K2, R, t, size):
    """Require a complete bilinear footprint at every site of the SSIM window."""
    at, valid, z2 = geometry.reproject(z, K1, K2, R, t, size)
    h, w = z.shape[-2:]
    inside = valid & (z2 > 0.05) & (at[..., 0].abs() <= 1 - 1 / w) & (at[..., 1].abs() <= 1 - 1 / h)
    whole = F.avg_pool2d(inside[:, None].float(), 3, 1, 1)[:, 0] > 0.99
    return at, whole


@torch.no_grad()
def _reference(a, b, K1, K2, R, t, size):
    """Depth-independent error cap and parallax at a fixed reference depth."""
    h, w = a.shape[-2:]
    z = a.new_full((len(a), h, w), 2.5)
    rot, whole = _project(z, K1, K2, R, torch.zeros_like(t), size)
    still = PhotoWarp.difference(b, a)
    turned = PhotoWarp.difference(_sample(b, rot), a)
    cap = torch.where(whole, torch.minimum(still, turned), still)
    ref, _, z2 = geometry.reproject(z, K1, K2, R, t, size)
    delta = (ref - rot) * ref.new_tensor([w / 2, h / 2])
    quality = (delta.norm(dim=-1) / 2).clamp(max=1) * (z2 > 0.05).float()
    return cap, quality


def _smooth(depth, rgb):
    inv = depth.reciprocal()
    inv = inv / inv.mean((1, 2), keepdim=True)
    dx = (inv[:, :, 1:] - inv[:, :, :-1]).abs()
    dy = (inv[:, 1:] - inv[:, :-1]).abs()
    wx = (rgb[..., 1:] - rgb[..., :-1]).abs().mean(1).neg().exp()
    wy = (rgb[..., 1:, :] - rgb[..., :-1, :]).abs().mean(1).neg().exp()
    return (wx * dx).mean() + (wy * dy).mean()


def _luma(rgb):
    coeff = rgb.new_tensor([0.299, 0.587, 0.114])
    return F.avg_pool2d((rgb * coeff[None, :, None, None]).sum(1, keepdim=True), 3, 1, 1)


def _stencil(gray, xy, extent):
    """Forward only. xy: B x N x [planes x] 9 x 2 in full-resolution pixels."""
    grid = (2 * xy / extent - 1).clamp(-2, 2).reshape(len(gray), xy.shape[1], -1, 2)
    values = F.grid_sample(gray.contiguous(), grid.contiguous(), align_corners=False,
                           padding_mode='zeros').reshape(xy.shape[:-1])
    return values - values.mean(-1, keepdim=True)


def _focal(K):
    return torch.stack((K[:, 0, 0], K[:, 1, 1]), -1)[:, None]


@torch.no_grad()
def _match(a, b, centres, K1, K2, R, t, bins):
    """Plane sweep with full stencil reprojection. Return log Z, landing pixel, Z2, confidence."""
    B, N = centres.shape[:2]
    extent = a.new_tensor([a.shape[-1], a.shape[-2]])
    offsets = a.new_tensor([(x, y) for y in (-4, 0, 4) for x in (-4, 0, 4)])
    src = centres[:, :, None] + offsets
    xy = (src - K1[:, None, None, :2, 2]) / _focal(K1)[:, :, None]
    rays = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    rotated = rays.reshape(B, N * 9, 3).bmm(R.transpose(1, 2)).reshape(B, N, 9, 3)
    z = bins.exp()[None, None, :, None, None]
    xyz = rotated[:, :, None] * z + t[:, None, None, None, :]
    z2 = xyz[..., 2]
    f = _focal(K2)
    dst = (xyz[..., :2] / z2.clamp_min(0.05)[..., None] * f[:, :, None, None]
           + K2[:, None, None, None, :2, 2])

    # 1.5 px includes the box filter as well as the bilinear footprint.
    def inside(p):
        return ((p >= 1.5) & (p <= extent - 1.5)).all(-1).all(-1)

    query, candidates = _stencil(a, src, extent), _stencil(b, dst, extent)
    qa, qb = query.norm(dim=-1, keepdim=True), candidates.norm(dim=-1)
    valid = inside(src)[..., None] & inside(dst) & (z2.amin(-1) > 0.05) & (qa > 0.05) & (qb > 0.05)
    corr = (query[:, :, None] * candidates).sum(-1) / (qa * qb).clamp_min(1e-6)
    score = corr.masked_fill(~valid, -2.0)
    peak, best = score.max(-1, keepdim=True)
    left = score.gather(-1, (best - 1).clamp_min(0))
    right = score.gather(-1, (best + 1).clamp_max(len(bins) - 1))
    interior = (best > 0) & (best < len(bins) - 1) & (left > -2) & (right > -2)
    distant = (torch.arange(len(bins), device=a.device) - best).abs() >= 4
    rival = score.masked_fill(~distant, -2.0).amax(-1, keepdim=True)
    shift = (0.5 * (right - left) / (2 * peak - left - right).clamp_min(1e-6)).clamp(-0.5, 0.5)
    log_z = bins[0] + (bins[1] - bins[0]) * (best.float() + shift).squeeze(-1)
    centre_ray = rotated[:, :, 4]
    hit = centre_ray * log_z.exp()[..., None] + t[:, None]
    depth2 = hit[..., 2].clamp_min(0.05)
    landing = f * hit[..., :2] / depth2[..., None] + K2[:, None, :2, 2]
    slope = f * (centre_ray[..., :2] * t[:, None, 2:] - centre_ray[..., 2:] * t[:, None, :2])
    speed = slope.norm(dim=-1) * log_z.exp() / depth2.square()
    strength = ((peak - 0.70) / 0.20).clamp(0, 1)
    uniqueness = ((peak - rival - 0.02) / 0.15).clamp(0, 1)
    confidence = (strength * uniqueness * (interior & (rival > -2)).float()).squeeze(-1)
    return log_z, landing, depth2, confidence * ((speed - 4) / 12).clamp(0, 1)


@torch.no_grad()
def _reciprocal(a, b, centres, K1, K2, R, t, bins):
    log_z, q, depth2, forward = _match(a, b, centres, K1, K2, R, t, bins)
    inv = R.transpose(1, 2)
    back_z, back, _, reverse = _match(b, a, q, K2, K1, inv, -inv.bmm(t[..., None])[..., 0], bins)
    pixel_error = (back - centres).norm(dim=-1)
    depth_error = (back_z - depth2.log()).abs()
    cycle = (1 - (pixel_error / 2).square()).clamp_min(0) * (1 - (depth_error / 0.14).square()).clamp_min(0)
    return log_z, (forward * reverse).sqrt() * cycle


def _anchors(depth, one, K1, views, bins):
    size = depth.shape[-2:]
    grid = (size[0] // config.PATCH, size[1] // config.PATCH)
    rays = geometry.rays(K1, *grid, size).flatten(2).transpose(1, 2)
    centres = rays[..., :2] * _focal(K1) + K1[:, None, :2, 2]
    gray = _luma(one)
    matches = [_reciprocal(gray, _luma(b), centres, K1, K, R, t, bins) for b, K, R, t in views]
    if len(matches) == 2:
        (u, a), (v, b) = matches
        conflict = 1 - 1 / (1 + ((u - v) / 0.12).square())
        matches = [(u, a * (1 - b * conflict)), (v, b * (1 - a * conflict))]
    pred = F.interpolate(depth.log()[:, None], size=grid, mode='bilinear', align_corners=False).flatten(1)
    mass = sum(w for _, w in matches)
    cost = sum(w * F.smooth_l1_loss(pred, target, beta=0.05, reduction='none') for target, w in matches)
    loss = (cost.sum(1) / mass.sum(1).clamp_min(8)).mean()
    return loss, (mass > 0).float().mean(), mass.sum(1).mean()


class PhotoMin(PhotoWarp):
    name = 'photo_min'
    notes = 'Minimum photometric reprojection with identity and rotation competitors, weighted by parallax'
    motion = 'true'
    average_views = False
    anchor_scale = 0.0

    def _photo(self, depth, one, K1, views):
        size = depth.shape[-2:]
        total, used, second = 0.0, 0.0, 0.0
        for k in self.pools:
            a = F.avg_pool2d(one, k) if k > 1 else one
            z = F.avg_pool2d(depth.log()[:, None], k)[:, 0].exp() if k > 1 else depth
            candidates, cap = [], None
            for rgb, K, R, t in views:
                b = F.avg_pool2d(rgb, k) if k > 1 else rgb
                base, quality = _reference(a, b, K1, K, R, t, size)
                cap = base if cap is None else torch.minimum(cap, base)
                at, whole = _project(z, K1, K, R, t, size)
                error = self.difference(_sample(b, at), a)
                candidates.append((error, quality * whole.float()))
            # A missing warp earns zero improvement; never minimise a zero-filled error.
            gains = [q * (cap - e).relu() for e, q in candidates]
            best = gains[0]
            if len(gains) == 2:
                second = second + (gains[1] > best).float().mean()
                best = (best + gains[1]) / 2 if self.average_views else torch.maximum(best, gains[1])
            total = total + (cap - best).mean()
            used = used + (best > 0).float().mean()
        n = len(self.pools)
        loss = total / n + self.smooth * _smooth(depth, one)
        return loss, used / n, depth.new_zeros(()) + second / n

    def pair_loss(self, pairs, step):
        third = _has_third(pairs)
        p = perturb_motion(pairs, self.motion)
        image, K1 = p['image1'], p['K1']
        depth = self.depth_from(self.encoder(image), image.shape[-2:])
        one = _clean(p, 1) * self.std + self.mean
        views = [(_clean(p, 2) * self.std + self.mean, p['K2'], p['R'], p['t'])]
        if third:
            views.append((_clean(p, 3) * self.std + self.mean, p['K3'], p['R13'], p['t13']))
        photo, used, second = self._photo(depth, one, K1, views)
        loss, logs = photo, {}
        if self.anchor_scale:
            anchor, coverage, mass = _anchors(depth, one, K1, views, self.bins)
            loss = photo + self.anchor_scale * anchor
            logs.update(anchor=anchor, anchor_coverage=coverage, anchor_mass=mass)
        return self.weight * loss, _floats(pair=loss, photo=photo, warp_used=used, third_wins=second, **logs)


class PhotoMean(PhotoMin):
    name = 'photo_min_mean'
    notes = 'Triplet control: average the two capped reprojection costs with identical masks and photos'
    average_views = True


class PhotoAnchor(PhotoMin):
    name = 'photo_anchor'
    notes = 'photo_min plus confidence-weighted reciprocal plane-sweep targets for log depth'
    anchor_scale = 0.10

    def __init__(self, encoder, weight=None):
        super().__init__(encoder, weight)
        self.register_buffer('bins', (0.25 * 2 ** (torch.arange(73).float() / 12)).log(), persistent=False)


class MinShuffle(PhotoMin):
    name, motion = 'photo_min_shuffle', 'shuffle'
    notes = 'photo_min with jointly permuted poses'


class MinDir(PhotoMin):
    name, motion = 'photo_min_dir', 'dir'
    notes = 'photo_min with translation direction only, fixed 0.30 m'


class MinLength(PhotoMin):
    name, motion = 'photo_min_length', 'length'
    notes = 'photo_min with permuted translation lengths'


class AnchorShuffle(PhotoAnchor):
    name, motion = 'photo_anchor_shuffle', 'shuffle'
    notes = 'photo_anchor with jointly permuted poses throughout reprojection and matching'


class AnchorDir(PhotoAnchor):
    name, motion = 'photo_anchor_dir', 'dir'
    notes = 'photo_anchor with translation direction only, fixed 0.30 m throughout'


class AnchorLength(PhotoAnchor):
    name, motion = 'photo_anchor_length', 'length'
    notes = 'photo_anchor with permuted translation lengths throughout'


class PhotoWarp12(PhotoWarp):
    name = 'photo_warp_12'
    notes = 'photo_warp with pose pairs only from the 12 labelled visits: separates "more places seen" from camera motion'
    pair_split = 'train_scarce'


ARMS = {arm.name: arm for arm in (
    PhotoWarp12,
    PhotoMin, PhotoAnchor, RGBConsistency, PhotoMean,
    PhotoShuffle, PhotoDir, PhotoLength,
    MinShuffle, MinDir, MinLength,
    AnchorShuffle, AnchorDir, AnchorLength,
)}
