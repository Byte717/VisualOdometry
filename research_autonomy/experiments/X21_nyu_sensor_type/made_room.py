"""X21: made-up rooms with a known error of the depth camera, sent through bend.py. No real data.

python made_room.py OUT.json FIRST LAST
"""
import json
import sys

import numpy as np

import bend as B
import run_room as RR


def rectangles(g):
    """Room walls and furniture as rectangles (corner, two edges)."""
    L, W, H = g.uniform(4, 9), g.uniform(3.5, 6), 2.6
    q = [((0, 0, 0), (L, 0, 0), (0, W, 0)), ((0, 0, H), (L, 0, 0), (0, W, 0)), ((0, 0, 0), (L, 0, 0), (0, 0, H)), ((0, W, 0), (L, 0, 0), (0, 0, H)), ((0, 0, 0), (0, W, 0), (0, 0, H)), ((L, 0, 0), (0, W, 0), (0, 0, H))]
    for _ in range(9):
        a, b, c = g.uniform(.4, 2), g.uniform(.4, .9), g.uniform(.4, 2)
        x, y = g.uniform(0, L - a), g.choice([0., W - b])
        q += [((x, y, c), (a, 0, 0), (0, b, 0)), ((x, y, 0), (a, 0, 0), (0, 0, c)), ((x, y + b, 0), (a, 0, 0), (0, 0, c)), ((x, y, 0), (0, b, 0), (0, 0, c)), ((x + a, y, 0), (0, b, 0), (0, 0, c))]
    return (L, W, H), [tuple(np.array(v, float) for v in r) for r in q]


def scan(q, g, step=.01):
    p = []
    for o, a, b in q:
        n = int(np.linalg.norm(a) * np.linalg.norm(b) / step ** 2)
        p.append(o + g.random((n, 1)) * a + g.random((n, 1)) * b)
    p = np.concatenate(p)
    return p + g.normal(0, .001, p.shape)


def cast(q, R, t, f):
    v, u = np.mgrid[0:480, 0:640]
    d = np.stack([(u - B.CX) / f, (v - B.CY) / f, np.ones(u.shape)], -1) @ R.T
    Z = np.full(u.shape, 1e9)
    for o, a, b in q:
        n = np.cross(a, b)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = ((o - t) @ n) / (d @ n)
        x = t + d * np.where(np.isfinite(z), z, 0)[..., None] - o
        i, j = x @ a / (a @ a), x @ b / (b @ b)
        Z = np.where(np.isfinite(z) & (z > .05) & (i >= 0) & (i <= 1) & (j >= 0) & (j <= 1) & (z < Z), z, Z)
    return Z


def one(seed, frames=160, moved=0.):
    g = np.random.default_rng(seed)
    size, q = rectangles(g)
    now = q if not moved else q[:6] + [(o + d, a, b) for k in range(6, len(q), 5) for d in [np.r_[g.normal(0, moved, 2), 0.]] for o, a, b in q[k:k + 5]]
    room = B.Room(scan(now, g))
    b = np.array([g.uniform(-.04, .04), g.uniform(-.012, .012), g.uniform(-.02, .02)])
    fr, start, raw = [], [], []
    for _ in range(frames):
        t = np.array([g.uniform(.3, .7) * size[0], g.uniform(.35, .65) * size[1], g.uniform(1.2, 1.7)])
        yaw, pitch = g.uniform(0, 2 * np.pi), g.uniform(-.5, .25)
        fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        right = np.cross(fwd, [0, 0, 1.])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd], 1)
        true = cast(q, R, t, B.F * np.exp(b[2]))
        z = true.copy()
        for _ in range(30):
            z = true * np.exp(-(b[0] + b[1] * (z - 2.)))
        z = z + g.normal(0, 1, z.shape) * .0014 * z ** 2
        z = np.where(true > 20, 0, np.round(z * 1000) / 1000)
        raw.append(z)
        start.append((R @ B.expmap(g.normal(0, .02, 3)), t + g.normal(0, .04, 3)))
    T = []
    for R, t in start:
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = R, t
        T.append(P)
    o = RR.measure(room, raw, T, np.eye(4))
    return dict(seed=seed, moved=moved, size=[round(x, 1) for x in size], truth=[float(RR.at(b, z)) for z in RR.AT], found=[float(RR.at(o['as_is']['b'], z)) for z in RR.AT] if 'as_is' in o else None, **o)


def main(argc: int, *argv: str) -> int:
    rows = []
    for s in range(int(argv[2]), int(argv[3])):
        rows.append(one(s, moved=.02 * (s % 2)))
        print(json.dumps(rows[-1]), flush=True)
        json.dump(rows, open(argv[1], 'w'))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
