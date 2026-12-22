"""Fixed RGB-only reconstruction from two model-predicted axial depth maps."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


JUMP = .1


def positive(depth):
    return np.isfinite(depth) & (depth > 0)


def adjacent(values, support):
    """Signed adjacent differences and pair-valid masks for x and y."""
    return (
        (np.diff(values, axis=1), support[:, 1:] & support[:, :-1]),
        (np.diff(values, axis=0), support[1:, :] & support[:-1, :]),
    )


def protected_residual(residual, teacher_log, support):
    """Orthogonally project the residual onto the teacher edge equalities."""
    ((dx, valid_x), (dy, valid_y)) = adjacent(teacher_log, support)
    h, w = residual.shape
    x1 = np.flatnonzero((valid_x & (abs(dx) > JUMP)).ravel())
    x1 += x1 // (w - 1)
    y1 = np.flatnonzero((valid_y & (abs(dy) > JUMP)).ravel())
    starts = np.concatenate((x1, y1))
    ends = np.concatenate((x1 + 1, y1 + w))
    if not starts.size:
        return residual, 0, 0
    pixels, indices = np.unique(np.concatenate((starts, ends)), return_inverse=True)
    left, right = np.split(indices, 2)
    links = coo_matrix((np.ones(left.size, np.uint8), (left, right)), shape=(pixels.size, pixels.size))
    _, components = connected_components(links.tocsr(), directed=False)
    averages = np.bincount(components, weights=residual.ravel()[pixels]) / np.bincount(components)
    result = residual.copy()
    result.flat[pixels] = averages[components]
    return result, starts.size, pixels.size


def reconstructions(teacher, student):
    """Run fixed reconstruction controls without labels, supplied K or a fitted offset."""
    if teacher.shape != student.shape or teacher.ndim != 2:
        raise ValueError('Teacher and student must share a two-dimensional depth grid')
    support = positive(teacher) & positive(student)
    if not support.any():
        return {name: student.copy() for name in ('global', 'gaussian', 'protected')}, {
            'protected_edges': 0, 'protected_pixels': 0, 'overlap_pixels': 0,
        }

    t = np.log(np.where(support, teacher, 1.))
    residual = np.log(np.where(support, student, 1.)) - t
    projected, edges, pixels = protected_residual(residual, t, support)
    mass = cv2.GaussianBlur(support.astype(np.float32), (0, 0), 3)
    average = cv2.GaussianBlur(residual, (0, 0), 3)[support] / mass[support]
    bias = float(residual[support].mean(dtype=np.float64))
    average += bias - average.mean(dtype=np.float64)
    results = {}
    for name, update in (('global', bias), ('gaussian', average), ('protected', projected[support])):
        prediction = student.copy()
        prediction[support] = np.exp(t[support] + update)
        results[name] = prediction
    return results, dict(protected_edges=edges, protected_pixels=pixels, overlap_pixels=int(support.sum()))
