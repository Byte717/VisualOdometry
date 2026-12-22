"""Transfer signed log-depth jumps across nearby locations on valid RGB support."""

import cv2
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .reconstruct import JUMP, adjacent, positive


RADIUS = 3
SCREEN = 1 / 9


def nearest_matches(source, target, valid, radius):
    """Nearest unique compatible link on each row; return -1 for an unmatched link."""
    width = source.shape[1]
    nearest = np.full(source.shape, -1, dtype=np.int32)
    distance = np.full(source.shape, radius + 1, dtype=np.int32)
    gaps = np.pad(np.cumsum(~valid, axis=1), ((0, 0), (1, 0)))
    for off in range(-radius, radius + 1):
        lower, upper = max(0, -off), min(width, width - off)
        if lower >= upper:
            continue
        p = np.arange(lower, upper)
        q = p + off
        view = slice(lower, upper)
        a, b = source[:, view], target[:, q]
        connected = (gaps[:, np.maximum(p, q) + 1] == gaps[:, np.minimum(p, q)])
        good = connected & (abs(a) > JUMP) & (abs(b) > JUMP) & ((a > 0) == (b > 0))
        d = distance[:, view]
        better = good & (abs(off) < d)
        tie = good & (abs(off) == d)
        nearest[:, view] = np.where(better, q, np.where(tie, -1, nearest[:, view]))
        distance[:, view] = np.where(better, abs(off), d)
    return nearest


def relocate(source, teacher, valid, radius=RADIUS):
    """Return corrections for location transfer and the corresponding amplitude-only control."""
    match = nearest_matches(source, teacher, valid, radius)
    inverse = nearest_matches(teacher, source, valid, radius)
    y, x = np.nonzero(match >= 0)
    partner = match[y, x]
    reciprocal = inverse[y, partner] == x
    y, x, partner = y[reciprocal], x[reciprocal], partner[reciprocal]
    phase, amplitude = np.zeros_like(source), np.zeros_like(source)
    jump = source[y, x]
    phase[y, x] -= jump
    np.add.at(phase, (y, partner), jump)
    amplitude[y, x] = teacher[y, partner] - jump
    return phase, amplitude, int(x.size), np.abs(partner - x)


def divergence(dx, dy):
    """Adjoint of signed forward differences on a 2D rectangular grid."""
    out = np.zeros((dx.shape[0], dy.shape[1]), dtype=dx.dtype)
    out[:, :-1] -= dx
    out[:, 1:] += dx
    out[:-1, :] -= dy
    out[1:, :] += dy
    return out


def screen(dx, dy, support):
    """Reconcile directional shifts while retaining the scene's log-depth gauge."""
    right = divergence(dx, dy)
    if not np.any(right):
        return np.zeros_like(right)
    valid_x = support[:, :-1] & support[:, 1:]
    valid_y = support[:-1, :] & support[1:, :]
    shape = support.shape

    def apply(vector):
        x = vector.reshape(shape)
        return (divergence(np.diff(x, axis=1) * valid_x,
                           np.diff(x, axis=0) * valid_y) + SCREEN*x).ravel()

    system = LinearOperator((right.size, right.size), matvec=apply, dtype=right.dtype)
    sol, status = cg(system, right.ravel(), rtol=2e-6, maxiter=100)
    if status != 0:
        raise ArithmeticError(f'Screened depth transport did not converge: {status}')
    sol = sol.reshape(shape)
    sol[~support] = 0
    _, components = cv2.connectedComponents(support.astype(np.uint8), connectivity=4)
    kept = components[support]
    means = np.bincount(kept, weights=sol[support]) / np.bincount(kept).clip(min=1)
    sol[support] -= means[kept].astype(sol.dtype)
    return sol


def render(student, support, dx, dy):
    residual = screen(dx, dy, support)
    depth = student.copy()
    changed = support & (residual != 0)
    depth[changed] *= np.exp(residual[changed])
    if not support.any():
        return depth, 0., 0.
    return depth, float(residual[support].mean(dtype=np.float64)), float(np.sqrt(np.mean(residual[support]**2)))


def transfer(teacher, student):
    if teacher.shape != student.shape or teacher.ndim != 2:
        raise ValueError('Edge transfer expects a common two-dimensional prediction grid')
    common = positive(teacher) & positive(student)
    a, b = (np.log(np.where(common, v, 1.)).astype(np.float32) for v in (student, teacher))
    ((sx, vx), (sy, vy)) = adjacent(a, common)
    ((tx, _), (ty, _)) = adjacent(b, common)
    hx, ax, nx, shifts_x = relocate(sx, tx, vx)
    hy, ay, ny, shifts_y = relocate(sy.T, ty.T, vy.T)
    moves = np.concatenate((shifts_x, shifts_y))
    outputs = {}
    record = dict(pair_count=nx+ny, moved_pairs=int((moves > 0).sum()),
                  mean_moved_px=float(moves[moves > 0].mean()) if (moves > 0).any() else 0.)
    for name, dx, dy in (('relocate', hx, hy.T), ('amplitude', ax, ay.T)):
        outputs[name], record[f'{name}_log_gauge_change'], record[f'{name}_residual_rms'] = render(student, common, dx, dy)
    return outputs, record


def concentrate(source, teacher, valid):
    """Concentrate weak same-sign edges, once at the teacher and once at the student maximum."""
    teacher_strength = np.where(valid, abs(teacher), 0.)
    windows = np.lib.stride_tricks.sliding_window_view
    maxima = windows(np.pad(teacher_strength, ((0, 0), (4, 4))), 9, axis=1)
    strongest = maxima.max(axis=-1)
    anchor = (teacher_strength > JUMP) & (teacher_strength == strongest)
    anchor &= (maxima == teacher_strength[..., None]).sum(axis=-1) == 1
    anchor[:, :2] = False
    anchor[:, -2:] = False
    y, x = np.nonzero(anchor)
    links = x[:, None] + np.arange(-2, 3)
    signed = source[y[:, None], links] * np.sign(teacher[y, x])[:, None]
    same = signed.clip(min=0).sum(axis=1)
    oppose = (-signed).clip(min=0).sum(axis=1)
    accept = valid[y[:, None], links].all(axis=1) & (same > JUMP) & (oppose <= .25 * same)
    accept &= (abs(signed) < JUMP).all(axis=1)
    y, x, links, signed = (v[accept] for v in (y, x, links, signed))
    values = np.where(signed > 0., source[y[:, None], links], 0.)
    strongest_student = links[np.arange(len(y)), signed.argmax(axis=1)]
    moved_to_teacher = np.zeros_like(source)
    moved_to_teacher[y[:, None], links] -= values
    moved_to_student = moved_to_teacher.copy()
    mass = np.sum(values, axis=1)
    moved_to_teacher[y, x] += mass
    moved_to_student[y, strongest_student] += mass
    return moved_to_teacher, moved_to_student, int(x.size), int((x != strongest_student).sum())


def sharpen(teacher, student):
    if teacher.shape != student.shape or teacher.ndim != 2:
        raise ValueError('Edge sharpening expects a common two-dimensional prediction grid')
    common = positive(teacher) & positive(student)
    a, b = (np.log(np.where(common, v, 1.)).astype(np.float32) for v in (student, teacher))
    ((sx, vx), (sy, vy)) = adjacent(a, common)
    ((tx, _), (ty, _)) = adjacent(b, common)
    teacher_dx, student_dx, nx, nxd = concentrate(sx, tx, vx)
    teacher_dy, student_dy, ny, nyd = concentrate(sy.T, ty.T, vy.T)
    outputs = {}
    record = dict(eligible_windows=nx+ny, different_position_windows=nxd+nyd)
    for name, dx, dy in (('teacher_sharpen', teacher_dx, teacher_dy.T),
                         ('self_sharpen', student_dx, student_dy.T)):
        outputs[name], record[f'{name}_log_gauge_change'], record[f'{name}_residual_rms'] = render(student, common, dx, dy)
    return outputs, record
