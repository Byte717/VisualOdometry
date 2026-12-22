"""Pinhole and first-fundamental-form operators (pixel centres, axial z)."""

import numpy as np


def rays(pixels, intrinsics):
    """Return rays with third component one, including affine pixel transforms."""
    pixels = np.asarray(pixels, dtype=np.float64)
    homogeneous = np.concatenate((pixels, np.ones(pixels.shape[:-1] + (1,))), axis=-1)
    values = homogeneous @ np.linalg.inv(intrinsics).T
    return values / values[..., 2:]


def unproject(pixels, depth, intrinsics):
    return rays(pixels, intrinsics) * np.asarray(depth)[..., None]


def jacobian(pixels, depth, depth_gradient, intrinsics):
    """Analytic local d(z K^-1 p)/dp from z and its two pixel derivatives."""
    return (np.asarray(depth)[..., None, None] * np.linalg.inv(intrinsics)[:, :2]
            + rays(pixels, intrinsics)[..., :, None] * np.asarray(depth_gradient)[..., None, :])


def metric(derivative):
    return np.swapaxes(derivative, -2, -1) @ derivative


def metric_factors(tensor):
    """Return area-derived length per pixel, unit-determinant metric and condition."""
    eigenvalues = np.linalg.eigvalsh(tensor)
    if not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues[..., 0] <= 0):
        raise ValueError('The surface metric must be finite and positive definite')
    length = np.prod(eigenvalues, axis=-1) ** 0.25
    return length, tensor / length[..., None, None] ** 2, eigenvalues[..., 1] / eigenvalues[..., 0]


def frequency(vectors, tensor):
    """Pull back image covectors, returning cycles per surface length unit."""
    solution = np.linalg.solve(tensor, np.asarray(vectors)[..., None])[..., 0]
    return np.sqrt(np.sum(vectors * solution, axis=-1))


def resize_camera(intrinsics, factors, offset=(0, 0)):
    """Crop at offset, then resize by x and y pixel-centre factors."""
    sx, sy = factors
    x, y = offset
    transform = np.array([[sx, 0, sx * (0.5 - x) - 0.5],
                          [0, sy, sy * (0.5 - y) - 0.5], [0, 0, 1]])
    return transform @ intrinsics


def plane_depth(pixels, intrinsics, normal, offset):
    return offset / (rays(pixels, intrinsics) @ normal)


def inverse_depth_plane(pixels, intrinsics, normal, offset):
    """Return coefficients of 1/z = a*u + b*v + c."""
    return normal @ np.linalg.inv(intrinsics) / offset


def plane_metric(centre, q_and_gradient, intrinsics):
    """Use a locally fitted inverse relative depth and its gradient."""
    inverse = q_and_gradient[0]
    q = 1.0 / inverse
    gradient = -q_and_gradient[1:] * q ** 2
    return metric(jacobian(centre, q, gradient, intrinsics))
