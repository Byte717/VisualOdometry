"""Fixed native-pixel observations, scale-free plane fitting and rectification."""

from functools import lru_cache

import cv2
import numpy as np

from .geometry import frequency, metric_factors, plane_metric

PATCH_SIZES = (32, 64, 128)
N_RADIAL = 10
N_DIRECTION = 4


def patch_locations(shape):
    height, width = shape
    for size in PATCH_SIZES:
        half = size // 2
        for y in np.linspace(half, height - half, 3).round().astype(int):
            for x in np.linspace(half, width - half, 3).round().astype(int):
                yield x, y, size


@lru_cache(maxsize=3)
def spectrum_grid(size):
    # Every column is a fixed observed image-space band. Candidate scale
    # changes its units and never changes how many columns are used.
    radial = np.geomspace(1.7 / size, .39, N_RADIAL)
    angle = np.arange(N_DIRECTION) * np.pi / N_DIRECTION
    r, theta = np.meshgrid(radial, angle)
    vectors = np.stack((r * np.cos(theta), r * np.sin(theta)), axis=-1)
    angles = theta[..., None] + np.linspace(-.28, .28, 7)
    samples = r[..., None] * np.stack((np.cos(angles), np.sin(angles)), axis=0)
    col, row = (samples * (2 * size) + size).reshape(2, N_DIRECTION * N_RADIAL, -1)
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    return vectors.reshape(-1, 2), col.astype(np.float32), row.astype(np.float32), window


def spectrum(rgb):
    size = rgb.shape[0]
    vectors, col, row, window = spectrum_grid(size)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    signal = (grey - (grey * window).sum() / window.sum()) * window
    power = np.abs(np.fft.fftshift(np.fft.fft2(signal, s=(2 * size, 2 * size), axes=(-2, -1)))) ** 2
    samples = cv2.remap(power.astype(np.float32), col, row, cv2.INTER_LINEAR).mean(1)
    # Bounded contrast reduces overconfidence on nearly uniform patches.
    contrast = min(1.0, grey.std() / 12.0)
    mass = samples / max(1e-8, float(samples.sum()))
    # Zero energy for uniform evidence, including a featureless patch.
    weight = contrast * (mass - mass.mean())
    return vectors, mass, weight


def native_rgb(patch):
    """Deterministic features from original pixel values, without an image resize."""
    # Four native pixels per stratum preserve local high-frequency RGB changes.
    w = patch.shape[0]
    base = (np.arange(4) * w // 4 + w // 8)
    offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y, x = np.meshgrid(base, base, indexing='ij')
    tiles = patch[y[..., None] + offsets[:, 0], x[..., None] + offsets[:, 1]]
    return np.concatenate((tiles.mean(axis=2).ravel(), patch.mean(axis=(0, 1)),
                           patch.std(axis=(0, 1)))) / 255.


def fit_plane(normalized, x, y, size):
    # Fit 1/q on a fixed 9x9 grid. Robust residual weights suppress isolated
    # depth edges. When the support is sparse, use a deterministic fallback.
    radius = size // 2
    xcoord = x + np.linspace(-radius, radius - 1, 9).round().astype(int)
    ycoord = y + np.linspace(-radius, radius - 1, 9).round().astype(int)
    dy, dx = np.meshgrid(ycoord - y, xcoord - x, indexing='ij')
    z = normalized[ycoord[:, None], xcoord].ravel()
    observed = np.isfinite(z) & (z > 0)
    inverse = 1 / z[observed]
    if observed.sum() < 12:
        return np.array([1., 0., 0.]), observed.mean(), True
    design = np.stack((np.ones(dx.size), dx.ravel() / radius, dy.ravel() / radius), axis=-1)[observed]
    coeff, _, rank, _ = np.linalg.lstsq(design, inverse, rcond=None)
    for _ in range(2):
        residual = np.abs(inverse - design @ coeff)
        weight = np.sqrt(np.minimum(1., max(1e-5, 1.5 * np.median(residual)) / (residual + 1e-10)))
        coeff = np.linalg.lstsq(design * weight[:, None], inverse * weight, rcond=None)[0]
    centre = np.median(inverse)
    # Slope limit is scale-free and keeps rectification stable near grazing
    # views and sets that are a poor approximation to a single plane.
    if rank < 3 or not 0.35 * centre < coeff[0] < 2.8 * centre:
        return np.array([centre, 0., 0.]), observed.mean(), True
    return coeff / np.array([1., radius, radius]), observed.mean(), False


def rectify(rgb, tensor):
    """Affine area-preserving rectification of a native image patch."""
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    # dx_image = (G / m^2)^(-1/2) dx_rectified.
    invsqrt = (eigenvectors * (np.prod(eigenvalues) ** .25 / np.sqrt(eigenvalues))) @ eigenvectors.T
    size = rgb.shape[0]
    bias = (size // 2) * (np.ones(2) - invsqrt.sum(axis=1))
    return cv2.warpAffine(rgb, np.c_[invsqrt, bias], (size, size),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)


def extract(rgb, normalized, camera, diagnostics=True, condition_limit=25.):
    """Extract identical patch/band counts for every image and scale hypothesis."""
    out = {key: [] for key in ('rgb', 'rect', 'power', 'weight', 'freq', 'scalar', 'image_freq', 'geom')}
    support = []
    fallbacks = 0
    for x, y, size in patch_locations(rgb.shape[:2]):
        half = size // 2
        patch = rgb[y-half:y+half, x-half:x+half]
        fit, valid_fraction, fallback = fit_plane(normalized, x, y, size)
        tensor = plane_metric([x, y], fit, camera)
        m, shape, condition = metric_factors(tensor)
        if condition > condition_limit:
            # Clamp the shape distortion at fixed area. Avoid hiding difficult
            # patches from some candidates and exposing them to others.
            eig, frame = np.linalg.eigh(shape)
            eig = np.clip(eig, condition_limit ** -.5, condition_limit ** .5)
            tensor = m * m * (frame * eig) @ frame.T
            condition = condition_limit
        k, power, weight = spectrum(patch)
        image_freq = np.log(np.linalg.norm(k, axis=-1))
        rect = rectify(patch, tensor)
        _, rect_power, _ = spectrum(rect)
        out['rgb'].append(native_rgb(patch))
        out['rect'].append(np.r_[native_rgb(rect), rect_power])
        out['power'].append(power)
        out['weight'].append(weight)
        out['freq'].append(np.log(frequency(k, tensor)))
        out['scalar'].append(image_freq - np.log(m))
        out['image_freq'].append(image_freq)
        out['geom'].append([np.log(m), np.log(condition), -np.log(fit[0])])
        if diagnostics:
            support.append(valid_fraction)
            fallbacks += int(fallback)
    result = {key: np.asarray(value, dtype=np.float32) for key, value in out.items()}
    global_view = cv2.resize(rgb, (4, 4), interpolation=cv2.INTER_AREA).reshape(-1) / 255.
    result['global_rgb'] = global_view.astype(np.float32)
    if diagnostics:
        result['support'] = np.asarray(support + [fallbacks / len(support)], dtype=np.float32)
    return result


def normalize(depth):
    """Return dimensionless shape and natural-log scale. Preserve invalids as zero."""
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError('Depth contains no positive finite observations')
    scale = float(np.log(depth[valid]).mean(dtype=np.float64))
    return np.where(valid, depth * np.exp(-scale), 0).astype(np.float32), scale
