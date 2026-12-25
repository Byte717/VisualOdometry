"""X20: a made-up street with known depth, sent through motion.py (no real photo, no laser).

python made_up.py OUT.json CASE FIRST LAST     cases: plain, cars, noisy
"""
import json
import sys

import cv2
import numpy as np

import motion as M

W, H = 1936, 1216


class World:
    """Ground, two house fronts, an end wall and boxes; every plane carries noise of many sizes."""

    def __init__(s, seed, cars):
        g = np.random.default_rng(seed)
        s.noise = [cv2.GaussianBlur(g.normal(size=(512, 512)).astype(np.float32), (0, 0), 1., borderType=cv2.BORDER_REFLECT101) * 3 for _ in range(4)]
        s.q = [dict(o=np.array([0, 1.6, 0.]), a=np.array([1., 0, 0]), b=np.array([0, 0, 1.]), lim=(-60, 60, -60, 200), base=90, amp=16)]
        for x in (-g.uniform(8, 25), g.uniform(8, 25)):
            for k in range(-6, 20):               # house fronts, each standing a little further in or out
                dx = g.uniform(-1.5, 1.5)
                s.q.append(dict(o=np.array([x + dx, 1.6, 10. * k]), a=np.array([0, 0, 1.]), b=np.array([0, -1., 0]), lim=(0, 10, 0, g.uniform(6, 15)), base=g.uniform(80, 170), amp=28))
        s.q.append(dict(o=np.array([-60, 1.6, 180.]), a=np.array([1., 0, 0]), b=np.array([0, -1., 0]), lim=(0, 120, 0, 30), base=130, amp=25))
        for _ in range(14):                       # parked boxes
            x, z, w = g.choice([-1, 1]) * g.uniform(3, 7), g.uniform(-20, 80), g.uniform(1.5, 2.2)
            for o, a in ((np.array([x, 1.6, z]), np.array([1., 0, 0])), (np.array([x, 1.6, z]), np.array([0, 0, 1.])), (np.array([x + w, 1.6, z]), np.array([0, 0, 1.])), (np.array([x, 1.6, z + 4]), np.array([1., 0, 0]))):
                s.q.append(dict(o=o, a=a, b=np.array([0, -1., 0]), lim=(0, w if a[0] else 4., 0, 1.6), base=g.uniform(50, 200), amp=22))
        s.moving = []
        if cars:                                  # three cars driving along the street
            for _ in range(3):
                x, z, v = g.choice([-2.5, 2.5]), g.uniform(8, 40), g.uniform(-12, 12)
                for o, a, w in ((np.array([x, 1.6, z]), np.array([1., 0, 0]), 1.9), (np.array([x + (1.9 if x < 0 else 0), 1.6, z]), np.array([0, 0, 1.]), 4.4)):
                    s.moving.append((dict(o=o, a=a, b=np.array([0, -1., 0]), lim=(0, w, 0, 1.6), base=g.uniform(50, 200), amp=22), np.array([0, 0, v])))
        for q in s.q + [m for m, _ in s.moving]:   # no two planes look alike
            q['at'] = g.uniform(0, 511, 2)
        s.g = g

    def see(s, K, R, c, time, grain=2.):
        """Photo and depth from position c, world to camera turn R."""
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        d = (np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R).astype(np.float32)   # world direction, z along the axis = 1
        Z, img = np.full((H, W), 1e9, np.float32), np.full((H, W), 215., np.float32)
        for q in s.q + [dict(m, o=m['o'] + mv * time) for m, mv in s.moving]:
            n = np.cross(q['a'], q['b'])
            den = d @ n.astype(np.float32)
            with np.errstate(divide='ignore', invalid='ignore'):
                z = float((q['o'] - c) @ n) / den
            z = np.where(np.isfinite(z) & (z > .3) & (z < Z), z, 0)
            y, x = np.nonzero(z)
            if not len(y):
                continue
            zz = z[y, x]
            p = c + d[y, x] * zz[:, None] - q['o']
            a, b = p @ q['a'], p @ q['b']
            l = q['lim']
            k = (a >= l[0]) & (a <= l[1]) & (b >= l[2]) & (b <= l[3])
            y, x, zz, a, b = y[k], x[k], zz[k], a[k], b[k]
            if not len(y):
                continue
            foot = zz / K[0, 0] / np.maximum(np.abs(den[y, x]) / np.linalg.norm(d[y, x], axis=1), .03)   # metres per pixel
            t = np.full(len(y), float(q['base']), np.float32)
            for i, size in enumerate((2.4, .9, .35, .13, .05, .02)):      # metres per noise blob
                fade = np.clip(size / foot / 2. - .5, 0, 1)
                if fade.max() == 0:
                    continue
                f = s.noise[i % 4]
                mx, my = np.mod(a / size * 3.1 + 77. * i + q['at'][0], 511.).astype(np.float32), np.mod(b / size * 3.1 + 31. * i + q['at'][1], 511.).astype(np.float32)
                val = np.concatenate([cv2.remap(f, mx[j:j + 30000][None], my[j:j + 30000][None], cv2.INTER_LINEAR)[0] for j in range(0, len(mx), 30000)])
                t += q['amp'] * val * fade * .6
            Z[y, x], img[y, x] = zz, t
        img = cv2.GaussianBlur(img, (0, 0), .6) + s.g.normal(0, grain, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), Z


def one(case, seed):
    w = World(seed, case == 'cars')
    g = np.random.default_rng(1000 + seed)
    front = seed % 4 == 0
    f = 2175. if front else 1058.
    K = np.array([[f, 0, 940. + g.uniform(-20, 20)], [0, f, 610. + g.uniform(-20, 20)], [0, 0, 1.]])
    yaw0 = 0. if front else np.radians([60, -60, 180][seed % 4 - 1])
    speed, bend = g.uniform(4, 14), g.uniform(-.04, .04)
    ts = np.arange(-20, 21) * .1
    head = bend * ts
    pos = np.stack([np.cumsum(np.sin(head)) * speed * .1, 0 * ts, np.cumsum(np.cos(head)) * speed * .1], 1)
    pos -= pos[20]
    pos[:, 1] = .01 * np.sin(ts * 7)

    def turn(i):
        r = cv2.Rodrigues(np.array([.003 * np.sin(5 * ts[i]), 0, .002 * np.cos(4 * ts[i])]))[0] @ cv2.Rodrigues(np.array([0, -(yaw0 + head[i]), 0.]))[0]
        return r
    said = pos + (g.normal(0, .03, pos.shape) if case == 'noisy' else 0)
    dist = np.linalg.norm(said - said[20], axis=1)
    use = M.pick(dist, np.sign(np.arange(41) - 20))
    ref, Z = w.see(K, turn(20), pos[20], 0.)
    near = [(w.see(K, turn(i), pos[i], ts[i])[0], dist[i], s) for i, s in use]
    mask = np.zeros((H, W), bool)
    mask[330:1130:5, ::9] = True                  # a sparse laser with rows
    mask &= (Z < 200)
    up = 5.5 * g.choice([-1, 1])
    uv, b = M.draw(mask, seed)
    laser = np.log(Z[uv[:, 1].astype(int), uv[:, 0].astype(int)])
    out, poses = M.measure(ref, K, near, [uv, uv + [0, up]])
    side = np.array([s for *_, s in near])
    r = dict(seed=seed, case=case, front=front, speed=speed, near=[(float(a), int(s)) for _, a, s in near], inliers=[p and p['inliers'] for p in poses])
    for name, o in zip(('as_is', 'shifted'), out):
        r[name] = {k: M.half(o[side == s], laser, b, np.array([a for _, a, _ in near])[side == s]) for k, s in (('before', -1), ('after', 1))}
    dirs = []
    for (i, s), p in zip(use, poses):
        if p:
            c = turn(20) @ (pos[i] - pos[20])
            c2 = -np.array(p['R']).T @ np.array(p['t'])
            dirs.append(float(np.degrees(np.arccos(np.clip(c @ c2 / np.linalg.norm(c), -1, 1)))))
    r['direction_miss_deg'] = dirs
    vv, uu = np.nonzero(mask)
    z1 = Z[np.clip(np.round(vv + up).astype(int), 0, H - 1), uu]
    r['up'], r['expected'] = float(up), float(np.median(np.log(Z[vv, uu] / z1)))
    e = np.concatenate([(laser - o)[np.isfinite(o)] for o in out[0]]) if len(near) else np.array([])
    r['points'] = [float(np.mean(np.isfinite(out[0]).any(0))) if len(near) else 0, float(np.median(np.abs(e))) if len(e) else None, float(np.mean(np.abs(e) > .1)) if len(e) else None]
    return r


def main(argc: int, *argv: str) -> int:
    out, case, a, b = argv[1], argv[2], int(argv[3]), int(argv[4])
    rows = []
    for s in range(a, b):
        rows.append(one(case, s))
        print(json.dumps(rows[-1]), flush=True)
        json.dump(rows, open(out, 'w'))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
