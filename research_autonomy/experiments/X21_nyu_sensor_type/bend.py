"""X21: how far is a depth camera of the PrimeSense type off, as a function of distance? (rules: SPEC.md)

Each depth picture is laid onto the laser scan of the room. Per picture six numbers are free (place and turn
of the camera). Three are shared by all pictures of a room:
  b0, b1: ln(true depth / camera depth) = b0 + b1 * (depth - 2 m)
  g:      ln(true focal length / 525), so that a wrong lens is not taken for a wrong depth.
"""
import numpy as np
from scipy.spatial import cKDTree

F, CX, CY = 525., 319.5, 239.5
Z_MIN, Z_MAX = .6, 8.
STEP = 10                  # every 10th pixel in both directions


def pixels(depth_m):
    """Every STEP-th pixel with a depth, not next to a jump in depth."""
    d = depth_m
    v, u = np.mgrid[STEP // 2:d.shape[0] - 3:STEP, STEP // 2:d.shape[1] - 3:STEP]
    v, u = v.ravel(), u.ravel()
    z = d[v, u]
    ok = (z > Z_MIN) & (z < Z_MAX)
    for dv, du in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        w = d[np.clip(v + dv, 0, d.shape[0] - 1), np.clip(u + du, 0, d.shape[1] - 1)]
        ok &= (w > 0) & (np.abs(w - z) < .03 * z)
    return np.c_[(u[ok] - CX) / F, (v[ok] - CY) / F, np.ones(ok.sum())], z[ok]


def expmap(w):
    a = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if a < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / a ** 2 * k @ k


def normals_of(points, tree, k=20):
    n = np.empty_like(points)
    flat = np.empty(len(points))
    for s in range(0, len(points), 50000):
        q = points[tree.query(points[s:s + 50000], k)[1]]
        q = q - q.mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))
        n[s:s + 50000] = v[:, :, 0]
        flat[s:s + 50000] = w[:, 0] / np.maximum(w.sum(1), 1e-12)
    return n, flat


class Room:
    def __init__(s, cloud, voxel=.02):
        key = np.unique(np.floor(cloud / voxel).astype(np.int64), axis=0, return_index=True)[1]
        s.p = cloud[key]
        s.t = cKDTree(s.p)
        s.n, s.flat = normals_of(s.p, s.t)


def corrected(b, z):
    return z * np.exp(b[0] + b[1] * (z - 2.))


def fit(room, frames, poses, shared=True, rounds=40, start=(0., 0., 0.), gate=(.30, .04)):
    """frames: list of (rays, z). poses: list of (R, t), camera to room. Returns b, its formal spread, poses, records."""
    b = np.array(start, float)
    poses = [(R.copy(), t.copy()) for R, t in poses]
    cols = 3 if shared else 0
    for it in range(rounds):
        far = max(gate[1], gate[0] * .8 ** it)            # the catching distance shrinks from 30 to 4 cm
        H, h = np.zeros((3, 3)), np.zeros(3)
        blocks, rec = [], []
        for (ray, z), (R, t) in zip(frames, poses):
            zc = corrected(b, z)
            loc = ray * np.array([np.exp(-b[2]), np.exp(-b[2]), 1.]) * zc[:, None]
            x = loc @ R.T + t
            d, i = room.t.query(x, distance_upper_bound=far)
            ok = np.isfinite(d)
            ok[ok] &= room.flat[i[ok]] < .02
            if ok.sum() < 200:
                blocks.append(None)
                rec.append((int(ok.sum()), len(z), np.nan))
                continue
            n = room.n[i[ok]]
            r = ((x[ok] - room.p[i[ok]]) * n).sum(1)
            s = max(1.4826 * np.median(np.abs(r)), .002)
            w = np.clip(1 - (r / (4.685 * s)) ** 2, 0, None) ** 2          # far-off points lose their weight
            nl = n @ R                                     # normal seen from the camera
            Jp = np.c_[np.cross(loc[ok], nl), nl]          # turn and shift, in the camera's frame
            jz = (loc[ok] * nl).sum(1)
            jg = -(loc[ok, 0] * nl[:, 0] + loc[ok, 1] * nl[:, 1])
            Js = np.c_[jz, jz * (z[ok] - 2.), jg]
            A = (Jp * w[:, None]).T @ Jp + 1e-9 * np.eye(6)
            B = (Jp * w[:, None]).T @ Js
            C = (Js * w[:, None]).T @ Js
            a, c = -(Jp * w[:, None]).T @ r, -(Js * w[:, None]).T @ r
            Ai = np.linalg.inv(A)
            v = 1. / s ** 2
            H += v * (C - B.T @ Ai @ B)
            h += v * (c - B.T @ Ai @ a)
            blocks.append((Ai, B, a))
            rec.append((int(ok.sum()), len(z), float(np.sqrt((w * r ** 2).sum() / w.sum()))))
        db = np.linalg.solve(H + 1e-9 * np.eye(3), h) if cols else np.zeros(3)
        b = b + db
        new, move = [], 0.
        for q, (R, t) in zip(blocks, poses):
            if q is None:
                new.append((R, t))
                continue
            x = q[0] @ (q[2] - q[1] @ db)
            new.append((R @ expmap(x[:3]), t + R @ x[3:]))
            move = max(move, np.abs(x).max())
        poses = new
        if far == gate[1] and np.abs(db).max() < 1e-6 and move < 1e-5:
            break
    return b, np.sqrt(np.diag(np.linalg.inv(H + 1e-9 * np.eye(3)))), poses, rec, it + 1


def main(argc: int, *argv: str) -> int:
    print(__doc__)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
