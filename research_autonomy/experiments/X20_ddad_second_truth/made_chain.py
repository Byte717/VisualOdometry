"""X20: the whole chain on made-up photos on disk: picture files, depth file, lens file, run.py, count.py.
Written by reader a of the review, joined into scenes here. Among the photos: moving cars, a truck driving
alongside, a patch fixed to the car, laser rows 9 and 17 pixels apart, lens files with a half-pixel shift.

python made_chain.py BASE PART PARTS [NOISE]    makes the photos and measures them; then count.py as in the real run
NOISE: error of every laser point in metres (scatter, default 0)
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import made_up as U
import motion as M
import run as R

W, H = 1936, 1216
KINDS = ['plain', 'cars', 'plain', 'egoS', 'plain', 'truck.7', 'cars', 'ego']


def add_truck(w, g, yaw, speed, rel):
    sgn = 1 if yaw > 0 else -1
    x = sgn * 3.0
    for o, a, wd in ((np.array([x, 1.2, -9.]), np.array([0, 0, 1.]), 18.), (np.array([x, 1.2, -9.]), np.array([1., 0, 0]), 2.5), (np.array([x, 1.2, 9.]), np.array([1., 0, 0]), 2.5)):
        q = dict(o=o, a=a, b=np.array([0, -1., 0]), lim=(0, wd, 0, 3.6), base=140, amp=25)
        q['at'] = g.uniform(0, 511, 2)
        w.moving.append((q, np.array([0, 0, speed * rel])))

def make(case, seed, base, rows, scene, cam, noise=0.):
    w = U.World(seed, case == 'cars')
    g = np.random.default_rng(1000 + seed)
    front = seed % 4 == 0
    f = 2175. if front else 1058.
    K = np.array([[f, 0, 940. + g.uniform(-20, 20)], [0, f * 1.003, 610. + g.uniform(-20, 20)], [0, 0, 1.]])
    yaw0 = 0. if front else np.radians([60, -60, 180][seed % 4 - 1])
    speed, bend = g.uniform(4, 14), g.uniform(-.04, .04)
    ts = np.arange(-25, 26) * .1
    n0 = 25
    head = bend * ts
    pos = np.stack([np.cumsum(np.sin(head)) * speed * .1, 0 * ts, np.cumsum(np.cos(head)) * speed * .1], 1)
    pos -= pos[n0]
    pos[:, 1] = .01 * np.sin(ts * 7)
    if case.startswith('truck'):
        add_truck(w, g, yaw0, speed, float(case[5:]))
    turn = lambda i: cv2.Rodrigues(np.array([.003 * np.sin(5 * ts[i]), 0, .002 * np.cos(4 * ts[i])]))[0] @ cv2.Rodrigues(np.array([0, -(yaw0 + head[i]), 0.]))[0]
    d = f'{base}/clips/{scene}/{cam}'; os.makedirs(d, exist_ok=True)
    world_turn, shift = cv2.Rodrigues(np.array([.3, 1.1, -.4]))[0], np.array([310., -45., 12.])
    fr = [dict(file=f'{cam}/{i:03d}.png', stamp=i, place=(world_turn @ pos[i] + shift).tolist(), turn=(world_turn @ turn(i).T).tolist()) for i in range(len(ts))]
    dist = np.linalg.norm(pos - pos[n0], axis=1)
    Z = None
    for i in [n0] + [k for k, _ in M.pick(dist, np.sign(np.arange(len(ts)) - n0))]:
        im, z = w.see(K, turn(i), pos[i], ts[i])
        if case.startswith('ego'):
            e = np.random.default_rng(77).normal(size=(H, W)).astype(np.float32)
            e = np.clip(110 + 150 * cv2.GaussianBlur(e, (0, 0), 2.) , 0, 255) + g.normal(0, 2, (H, W))
            y0, xa, xb = (1050, 500, 1500) if case == 'egoS' else (850, 300, 1700)
            im[y0:, xa:xb] = np.clip(e[y0:, xa:xb], 0, 255).astype(np.uint8)
            z = z.copy(); z[y0:, xa:xb] = 1e9
        if i == n0: Z = z; ref = im
        cv2.imwrite(f'{d}/{i:03d}.png', im)
    top, hh = (0, H) if front else (170 + seed, 800)
    t = f'{base}/truth/val/{seed:06d}/{cam}'; os.makedirs(t, exist_ok=True)
    cutZ = Z[top:top + hh]
    sp = rows * (2 if front else 1)
    m = np.zeros(cutZ.shape, bool); m[5::sp, ::7] = True; m &= cutZ < 200
    cutZ = cutZ + g.normal(0, noise, cutZ.shape)
    near, far = float(cutZ[m].min()), float(cutZ[m].max())
    a = np.zeros(cutZ.shape, np.uint16); a[m] = np.round(1 + 65533 * np.log(cutZ[m] / near) / np.log(far / near)).astype(np.uint16)
    info = PngInfo(); info.add_text('near', str(near)); info.add_text('far', str(far))
    Image.fromarray(a).save(f'{t}/depth.png', pnginfo=info)
    Image.fromarray(np.repeat(ref[top:top + hh, :, None], 3, 2)).save(f'{t}/image.jpg', quality=95)
    half = .5 * (seed % 2)                        # a lens file with or without the half-pixel shift
    json.dump(dict(intrinsics=[[K[0, 0] / W, 0, (K[0, 2] + half) / W], [0, K[1, 1] / hh, (K[1, 2] - top + half) / hh], [0, 0, 1]]), open(f'{t}/meta.json', 'w'))
    return dict(id=f'val/{seed:06d}/{cam}', camera=cam, frame=n0), dict(K=K.tolist(), frames=fr)


def main(argc: int, *argv: str) -> int:
    base, part, parts = argv[1], int(argv[2]), int(argv[3])
    os.makedirs(base, exist_ok=True)
    with open(f'{base}/rows{part}.jsonl', 'w') as f:
        for seed in range(32)[part::parts]:       # 8 scenes of 4 photos
            scene, cam = f'made{seed % 8}', f'C{seed // 8}'
            case = KINDS[(seed * 5 + seed // 8) % 8]
            if case.startswith('truck') and seed % 4 not in (1, 2):
                case = 'plain'
            p, c = make(case, seed, base, 9 if seed % 3 else 17, scene, cam, float(argv[4]) if argc > 4 else 0.)
            r = R.photo(dict(cameras={cam: c}), f'{base}/clips', scene, p, f'{base}/truth')
            f.write(json.dumps(dict(r, case=case)) + '\n')
            f.flush()
            print(seed, case, r['as_is'], r['shift'], r['picture_miss'], flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
