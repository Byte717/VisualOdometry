"""X21: one room of Redwood against its laser scan (rules: SPEC.md). Runs on the cluster.

python run_room.py DEPTH_DIR POSES.log CLOUD.ply ALIGN.txt OUT.json
ALIGN.txt: 4 x 4, camera world to laser frame (may hold a scale: it is only a start).
"""
import json
import os
import sys

import cv2
import numpy as np

import bend as B

FRAMES, STRETCH = 200, 1.035
AT = (1.5, 3., 4.5)


def poses(path):
    t = open(path).read().split('\n')
    blocks = [t[i:i + 5] for i in range(0, len(t) - 4, 5)]
    out = {int(b[0].split()[2]): np.array([[float(x) for x in l.split()] for l in b[1:]]) for b in blocks}
    assert len(out) == len(blocks), 'files not understood: pose numbers repeat'
    return out


def turn_only(A):
    """Split a 4 x 4 with scale into scale and turn."""
    s = np.cbrt(np.linalg.det(A[:3, :3]))
    u, _, v = np.linalg.svd(A[:3, :3] / s)
    return s, u @ v


def good(rec):
    return [bool(r[1] >= 500 and r[0] / max(r[1], 1) >= .6 and r[2] <= .015) for r in rec]


def at(b, z):
    return b[0] + b[1] * (np.asarray(z) - 2.)


def wild(b):
    return bool(max(abs(at(b, z)) for z in AT) > .15)


def solve(room, pix, start, least=30):
    """Two rounds: all pictures, then only those that lie on the scan."""
    b, sd, p, rec, n = B.fit(room, pix, start)
    k = [i for i, g in enumerate(good(rec)) if g]
    if wild(b) or len(k) < least:
        return dict(b=b.tolist(), kept=len(k), of=len(pix), fails='b runs away: this room does not fix it' if wild(b) else 'too few pictures on the scan'), p, k
    b, sd, p2, rec, n = B.fit(room, [pix[i] for i in k], [p[i] for i in k], start=b, gate=(.06, .04))
    z = np.concatenate([pix[i][1] for i in k])
    d = dict(b=b.tolist(), sd=sd.tolist(), kept=len(k), of=len(pix), rounds=n, seen=float(np.mean([r[0] / r[1] for r in rec])), miss=float(np.nanmedian([r[2] for r in rec])), distance_1_50_99=np.percentile(z, [1, 50, 99]).tolist(), fails='')
    return d, p2, k


def without_quarters(room, pix, start, b):
    """The fit again without one quarter of the scan's floor plan, four times."""
    lo, hi = np.percentile(room.p, [1, 99], axis=0)
    x, y = np.argsort(hi - lo)[1:]                # the two long sides of the room
    mid = np.median(room.p, axis=0)
    keep, out = room.flat.copy(), []
    for q in range(4):
        gone = ((room.p[:, x] > mid[x]) == bool(q & 1)) & ((room.p[:, y] > mid[y]) == bool(q & 2))
        room.flat = np.where(gone, 1., keep)
        out.append(B.fit(room, pix, start, start=b, gate=(.06, .04))[0].tolist())
    room.flat = keep
    return out


def verdict(o):
    for k in ('as_is', 'stretched'):
        if o[k]['fails']:
            return f'method does not work: {o[k]["fails"]}'
    if any(h['fails'] for h in o['halves']):
        return 'method does not work: too few pictures on the scan in one half of the walk'
    a, s = o['as_is']['b'], o['stretched']['b']
    o['came_back'] = [float((at(a, z) - at(s, z * STRETCH)) / np.log(STRETCH)) for z in AT]
    o['halves_apart'] = [float(at(o['halves'][0]['b'], z) - at(o['halves'][1]['b'], z)) for z in AT]
    o['quarters_range'] = [float(np.ptp([at(q, z) for q in o['quarters']])) for z in AT]
    bad = []
    if not all(.8 <= x <= 1.2 for x in o['came_back']):
        bad.append('the stretch does not come back')
    if max(map(abs, o['halves_apart'])) > .01:
        bad.append('the halves of the walk disagree')
    if max(o['quarters_range']) > .01:
        bad.append('the answer hangs on one part of the room')
    return 'method does not work: ' + ', '.join(bad) if bad else 'method works; one room, no verdict on the type of sensor'


def measure(room, depth, T, A):
    """depth: list of depth pictures in metres; T: their camera places; A: camera world to scan, with scale."""
    scale, R0 = turn_only(A)
    start = [(R0 @ P[:3, :3], (A @ np.r_[P[:3, 3], 1.])[:3]) for P in T]
    pix = [B.pixels(d) for d in depth]
    k = [i for i in range(len(pix)) if len(pix[i][1]) >= 500]
    o = dict(pictures=len(pix), enough_pixels=len(k), makers_scale=float(scale))
    pix, start = [pix[i] for i in k], [start[i] for i in k]
    near = [np.isfinite(room.t.query((x[0] * x[1][:, None]) @ R.T + t, distance_upper_bound=.3)[0]).mean() for x, (R, t) in zip(pix, start)]
    o['near_at_start'] = float(np.mean(near)) if near else 0.
    if len(pix) < 150 or o['near_at_start'] < .5:
        o['word'] = 'files not understood; nothing measured'
        return o
    o['as_is'], p, kept = solve(room, pix, start)
    if not o['as_is']['fails']:
        o['stretched'] = solve(room, [B.pixels(depth[i] * STRETCH) for i in k], start)[0]
        half = len(pix) // 2
        o['halves'] = [solve(room, pix[:half], start[:half], 15)[0], solve(room, pix[half:], start[half:], 15)[0]]
        o['quarters'] = without_quarters(room, [pix[i] for i in kept], p, o['as_is']['b'])
    else:
        o.update(stretched=o['as_is'], halves=[], quarters=[])
    o['word'] = verdict(o)
    return o


def main(argc: int, *argv: str) -> int:
    import open3d as o3d
    folder, log, ply, align, dst = argv[1:6]
    names = sorted(f for f in os.listdir(folder) if f.endswith('.png'))
    T = poses(log)
    assert len({len(n) for n in names}) == 1 and max(T) <= len(names), 'files not understood: names or pose numbers'
    room = B.Room(np.asarray(o3d.io.read_point_cloud(ply).points))
    pick = [int(i) for i in np.linspace(0, len(names) - 1, FRAMES + 2)[1:-1] if int(i) + 1 in T]
    depth = [cv2.imread(f'{folder}/{names[i]}', cv2.IMREAD_UNCHANGED).astype(float) / 1000. for i in pick]
    A = np.loadtxt(align)
    both = []
    for way, X in (('as filed', A), ('inverse', np.linalg.inv(A))):       # which way the makers' matrix points
        s, R0 = turn_only(X)
        q = [((B.pixels(depth[j])[0] * B.pixels(depth[j])[1][:, None]) @ (R0 @ T[pick[j] + 1][:3, :3]).T + (X @ np.r_[T[pick[j] + 1][:3, 3], 1.])[:3]) for j in range(0, len(pick), 10)]
        both.append((float(np.mean([np.isfinite(room.t.query(x, distance_upper_bound=.3)[0]).mean() for x in q if len(x)])), way, X))
    share, way, X = max(both, key=lambda t: t[0])
    o = measure(room, depth, [T[i + 1] for i in pick], X)
    o.update(frames=pick, matrix=way, matrix_shares=[t[0] for t in both], without_pose=FRAMES - len(pick))
    json.dump(o, open(dst, 'w'), indent=1)
    print(json.dumps(o, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
