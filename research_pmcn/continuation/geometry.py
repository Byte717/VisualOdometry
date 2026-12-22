"""Scale-free inverse-depth fitting and relative gauge alignment."""

import cv2
import numpy as np


def sample(image, x, y):
    maps = [np.asarray(a, dtype=np.float32).reshape(-1, 1) for a in (x, y)]
    return cv2.remap(image.astype(np.float32), *maps, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape((len(x),) + image.shape[2:])


def positive(a):
    return np.isfinite(a) & (a > .001)


def solve_plane(values, design, weights):
    """Fit one affine function per row, with a weak slope-only regularizer."""
    weighted = design[None] * weights[..., None]
    normal = np.einsum('nij,ik->njk', weighted, design)
    rhs = np.einsum('nij,ni->nj', weighted, values)
    normal[:, 0, 0] += 1e-7
    normal[:, 1, 1] += .025
    normal[:, 2, 2] += .025
    return np.linalg.solve(normal, rhs[..., None])[..., 0]


def guided_patch(depth, image, native_x, native_y, radius, mode):
    """Estimate dense values at arbitrary pixel centres from a coarse map."""
    h, w = depth.shape
    H, W = image.shape[:2]
    x = (native_x + .5) * w / W - .5
    y = (native_y + .5) * h / H - .5
    centre_x = np.round(x)
    centre_y = np.round(y)
    offs = np.linspace(-radius, radius, 5).round().astype(int)
    ox, oy = np.meshgrid(offs, offs)
    ox, oy = ox.ravel(), oy.ravel()
    ix = (centre_x[:, None] + ox).astype(int)
    iy = (centre_y[:, None] + oy).astype(int)
    guide = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    fine_colour = sample(image.astype(np.float32) / 255., native_x, native_y)
    pixels = guide[iy.clip(0, h - 1), ix.clip(0, w - 1)]
    context = depth[iy.clip(0, h - 1), ix.clip(0, w - 1)].astype(np.float64)
    ref = sample(depth, x, y).astype(np.float64)
    valid = positive(context) & positive(ref[:, None]) & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    inv = np.divide(ref[:, None], context, where=valid, out=np.ones_like(context))
    weights = np.exp(-.5 * ((ix - x[:, None]) ** 2 + (iy - y[:, None]) ** 2) / (.65 * radius) ** 2)
    if mode != 'plane_no_rgb':
        colour_metric = np.mean((pixels - fine_colour[:, None]) ** 2, axis=-1)
        weights *= np.exp(-.5 * colour_metric / .11 ** 2)
    # A heavy-tailed depth kernel keeps the current surface as a prior and
    # allows closer RGB matches to relocate an edge within the coarse cell.
    weights *= valid / (1 + (np.log(inv).clip(-4, 4) / .17) ** 2)
    support = weights.sum(axis=1)
    if mode == 'rgb_constant':
        estimate = (1e-7 + (weights * inv).sum(axis=1)) / (1e-7 + support)
        blend = np.minimum(1., support / 4.) * .65
    else:
        design = np.c_[np.ones(len(ox)), ox / radius, oy / radius]
        plane = solve_plane(inv, design, weights)
        residual = inv - np.einsum('ni,ki->nk', plane, design)
        soft = 1 / (1 + (residual / .04) ** 2)
        adjusted = weights * soft
        plane = solve_plane(inv, design, adjusted)
        estimate = plane[:, 0] + plane[:, 1] * (x - centre_x) / radius + plane[:, 2] * (y - centre_y) / radius
        if mode == 'plane_unchecked':
            blend = np.minimum(1., support / 4.) * .65
        else:
            retained = adjusted.sum(1) / (support + 1e-7)
            blend = np.minimum(1., support / 4.) * retained ** 2 * .65
    # Correction relative to cached coarse interpolation. Keep the native
    # model readout as the metric anchor in the matched archive.
    return -blend * np.log(estimate.clip(.67, 1.5))


def align_gauge(primary, other, kind):
    """Estimate the donor's image-wide shape gauge without labels."""
    valid = positive(primary) & positive(other)
    if valid.sum() < 30:
        return None
    logp = np.log(primary[valid].astype(float))
    logo = np.log(other[valid].astype(float))
    if kind == 'log':
        return (float(np.median(logp - logo)), 1., 0.)
    x = np.exp(-logo)
    y = np.exp(-logp)
    low, high = np.quantile(x, [.1, .9])
    mdl = (x >= low) & (x <= high)
    A = np.c_[x[mdl], np.ones(mdl.sum())]
    t = y[mdl]
    coeff = np.linalg.lstsq(A, t, rcond=None)[0]
    for _ in range(4):
        residual = np.abs(t - np.einsum('ni,i->n', A, coeff))
        weight = np.sqrt(1 / (1 + (residual / max(1e-6, 1.7 * np.median(residual))) ** 2))
        coeff = np.linalg.lstsq(A * weight[:, None], t * weight, rcond=None)[0]
    a, b = map(float, coeff)
    if a <= 0 or abs(b) > .6 * np.median(y):
        return None
    b = max(b, -0.8 * a * np.min(x))
    logscale = float(np.median(logp + np.log(a * x + b)))
    return logscale, a, b


def aligned_log(donor, gauge):
    if gauge is None:
        return None
    offset, a, b = gauge
    inv = a / np.maximum(donor, .001) + b
    return offset - np.log(np.maximum(inv, 1e-7))


def edge_strength(logz):
    smooth = cv2.GaussianBlur(logz, (0, 0), 1.1)
    return np.abs(logz - smooth)


def floor_plane(depth, camera):
    """Bottom-image RANSAC constrained to plausible near-horizontal normals."""
    h, w = depth.shape
    v, u = np.mgrid[:h, :w]
    valid = positive(depth) & (v > .55 * h) & (u >= .1 * w) & (u < .9 * w)
    indices = np.flatnonzero(valid)[::3]
    if len(indices) < 100:
        return None
    pixels = np.c_[u.ravel()[indices], v.ravel()[indices], np.ones(len(indices))]
    ray = np.einsum('nj,ij->ni', pixels, np.linalg.inv(camera))
    xyz = ray * depth.ravel()[indices, None]
    candidates = np.random.default_rng(1541).integers(len(xyz), size=(192, 3))
    p, q, r = (xyz[candidates[:, i]] for i in range(3))
    normal = np.cross(q - p, r - p)
    size = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(size[:, None], 1e-10)
    normal *= np.where(normal[:, 1] >= 0, 1, -1)[:, None]
    offset = np.sum(normal * p, axis=1)
    valid = (size > 1e-7) & (normal[:, 1] > .85) & (offset > .05)
    if not valid.any():
        return None
    normal, offset = normal[valid], offset[valid]
    residual = np.abs(np.einsum('ij,kj->ik', xyz, normal) - offset)
    support = residual < .045 * (offset + 1.)
    precision = support.mean(axis=0)
    choice = np.argmax(precision)
    inliers = support[:, choice]
    if precision[choice] < .40:
        return None
    u_share = (np.max(u.ravel()[indices][inliers]) - np.min(u.ravel()[indices][inliers])) / w
    if u_share < .42:
        return None
    spread = np.quantile(v.ravel()[indices][inliers], .90) - np.quantile(v.ravel()[indices][inliers], .1)
    if spread < .07 * h:
        return None
    x = xyz[inliers]
    _, _, r = np.linalg.svd(x - x.mean(0), full_matrices=False)
    n = r[-1] * np.sign(r[-1, 1])
    height = float(np.median(np.einsum('ni,i->n', x, n)))
    if not 0.1 < height < 6.0 or n[1] < .85:
        return None
    return height, float(precision[choice]), float(u_share)
