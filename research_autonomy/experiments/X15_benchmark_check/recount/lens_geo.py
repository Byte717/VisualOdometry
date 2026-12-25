"""Geometry of part A. Camera axes: x right, y down, z forward. Degrees outside, radians inside."""
import numpy as np
from scipy.optimize import least_squares

CX, CY = 512.0, 384.0
EVEN_PX = 17.067
CANDS = {'L887': (886.81, 927.06), 'L1321': (1321.38, 1321.74), 'EVEN': None}
S_LO, S_HI = 0.4, 2.5
LEVELS = (0, 10, 20, 30, 40, 50)


def rot_up(deg):
    """looking up by deg: forward (0,0,1) goes to (0,-sin,cos)"""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_right(deg):
    """turning to the right by deg: forward (0,0,1) goes to (sin,0,cos)"""
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def relative(turn_right, el1, el2):
    """rays of camera 1 -> rays of camera 2; camera 2 stands turn_right degrees further to the right"""
    w1 = rot_up(el1)                      # camera 1 -> world (azimuth 0)
    w2 = rot_right(turn_right) @ rot_up(el2)
    return w2.T @ w1


def lens_px(p1, R, fx, fy, s):
    """s: array (S,) -> predicted pixels (S,N,2); behind the camera -> inf"""
    s = np.atleast_1d(np.asarray(s, float))[:, None]
    X = (p1[:, 0] - CX)[None] / (s * fx)
    Y = (p1[:, 1] - CY)[None] / (s * fy)
    a = R[0, 0] * X + R[0, 1] * Y + R[0, 2]
    b = R[1, 0] * X + R[1, 1] * Y + R[1, 2]
    c = R[2, 0] * X + R[2, 1] * Y + R[2, 2]
    bad = c <= 1e-9
    c = np.where(bad, 1.0, c)
    u = a / c * (s * fx) + CX
    v = b / c * (s * fy) + CY
    u[bad] = np.inf; v[bad] = np.inf
    return np.stack([u, v], -1)


def miss(cand, p1, p2, turn_right, el1, el2, s):
    """median distance for every s"""
    s = np.atleast_1d(np.asarray(s, float))
    if CANDS[cand] is None:
        # turning right moves the picture to the left, looking up moves it down
        dx = -s * EVEN_PX * turn_right
        dy = s * EVEN_PX * (el2 - el1)
        d = np.hypot((p1[:, 0] - p2[:, 0])[None] + dx[:, None], (p1[:, 1] - p2[:, 1])[None] + dy[:, None])
    else:
        fx, fy = CANDS[cand]
        q = lens_px(p1, relative(turn_right, el1, el2), fx, fy, s)
        d = np.hypot(q[..., 0] - p2[None, :, 0], q[..., 1] - p2[None, :, 1])
    return np.median(d, axis=1)


_n = int(np.ceil(np.log(S_HI / S_LO) / np.log(1.005))) + 1
S_GRID = np.exp(np.linspace(np.log(S_LO), np.log(S_HI), _n))


def best_s(cand, p1, p2, turn_right, el1, el2):
    m = miss(cand, p1, p2, turn_right, el1, el2, S_GRID)
    i = int(np.argmin(m)); bs, bm = S_GRID[i], m[i]
    half = 0.006
    for _ in range(3):
        g = np.clip(bs * np.exp(np.linspace(-half, half, 61)), S_LO, S_HI)
        m = miss(cand, p1, p2, turn_right, el1, el2, g)
        j = int(np.argmin(m))
        if m[j] < bm:
            bs, bm = g[j], m[j]
        half /= 20
    return float(bs), float(bm)


def rodrigues(v):
    t = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if t < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t ** 2 * (K @ K)


def rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def nearest_turn(H, f):
    K = np.array([[f, 0, CX], [0, f, CY], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ H @ K
    M = M / np.cbrt(np.linalg.det(M))
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def free_fit(p1, p2, H):
    """f and any turn, soft_l1 with scale 1 px on every x and y residual. returns f, turn in degrees, cost"""
    x, y = p1[:, 0] - CX, p1[:, 1] - CY

    def res(q):
        f = np.exp(q[0]); R = rodrigues(q[1:])
        X, Y = x / f, y / f
        c = R[2, 0] * X + R[2, 1] * Y + R[2, 2]
        c = np.where(c > 1e-3, c, 1e-3)
        u = (R[0, 0] * X + R[0, 1] * Y + R[0, 2]) / c * f + CX
        v = (R[1, 0] * X + R[1, 1] * Y + R[1, 2]) / c * f + CY
        return np.concatenate([u - p2[:, 0], v - p2[:, 1]])

    best = None
    for f0 in (700., 900., 1100., 1300., 1600.):
        try:
            q0 = np.concatenate([[np.log(f0)], rotvec(nearest_turn(H, f0))])
            r = least_squares(res, q0, loss='soft_l1', f_scale=1.0, xtol=1e-11, ftol=1e-11, gtol=1e-11, max_nfev=300)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return float('nan'), float('nan'), float('nan')
    t = np.degrees(np.linalg.norm(best.x[1:])) % 360
    return float(np.exp(best.x[0])), float(min(t, 360 - t)), float(best.cost)
