"""What the evaluation loader of MoGe does to a photo before a model sees it, read from the camera files. Runs on the cluster; no model, no depth is scored. The locked ETH3D scenes are left out by name.
usage: python cutouts.py <vo folder>        prints one line per set
offset: angle between the photo's centre ray and the optical axis, which the loader turns away with the TRUE camera, also when the model is told no camera. kept: share of the photo's area that is left."""
import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

LOCKED = ('delivery_area', 'pipes', 'terrace')
SIZE = dict(NYUv2=(640, 480), KITTI=(750, 375), ETH3D=(2048, 1365), DDAD=(1400, 700), DIODE=(1024, 768), HAMMER=(1664, 832)) | {'iBims-1': (640, 480)}


def view(K, aspect):
    """The loader's own steps, K for a photo of width and height 1: returns offset in degrees, target field (width, height at depth 1), share of the area kept."""
    H, V = 1/K[0, 0], 1/K[1, 1]; w = min(H, V*aspect); h = w/aspect; Ki = np.linalg.inv(K); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d)
    v = np.cross(d, [0, 0, 1]); c = d[2]; S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); R = np.eye(3)+S+S @ S/(1+c)
    q = np.c_[[[0, 0], [0, 1], [1, 1], [1, 0]], np.ones(4)] @ Ki.T @ R.T; q = q[:, :2]/q[:, 2:]
    for i in range(4):
        a, e = q[i-1], q[i]-q[i-1]
        for s in (np.array([aspect, 1.]), np.array([aspect, -1.])):        # where the diagonals of the target meet the edge of the turned photo
            M = np.array([s, -e]).T
            if abs(np.linalg.det(M)) > 1e-12: x = s*np.linalg.solve(M, a)[0]; w, h = min(w, 2*abs(x[0])), min(h, 2*abs(x[1]))
    return np.degrees(np.arccos(np.clip(c, -1, 1))), w, h, w*h/(H*V)


def line(name, rows):
    a = np.array([r[:4] for r in rows]); n = Counter(r[4] for r in rows)
    print(f'{name}: {len(rows)} photos, {len(n)} cameras; offset in degrees, middle {np.median(a[:, 0]):.2f}, largest {a[:, 0].max():.2f}; share of the photo kept, middle {np.median(a[:, 3]):.2f}, smallest {a[:, 3].min():.2f}; most common camera (width, height, fx, fy, axis right of and below the centre, px): {n.most_common(1)[0][0]}', flush=True)


def main(argc: int, *argv: str) -> int:
    os.chdir(argv[1])
    for s, (w, h) in SIZE.items():
        b = f'data/moge_eval/{s}'; rows = []; size = {}
        for i in open(f'{b}/.index.txt').read().split():
            if s == 'ETH3D' and any(x in i for x in LOCKED): continue
            K = np.array(json.load(open(f'{b}/{i}/meta.json'))['intrinsics']); f = next(p for p in ('image.jpg', 'image.png') if os.path.exists(f'{b}/{i}/{p}')); W, H = Image.open(f'{b}/{i}/{f}').size
            rows.append((*view(K, w/h), (W, H, *(round(float(x), 1) for x in (K[0, 0]*W, K[1, 1]*H, (K[0, 2]-.5)*W, (K[1, 2]-.5)*H)))))
        line(s, rows)
    for s in ('zedd', 'rellis', 'fiord'):
        rows = []
        for r in map(json.loads, open(f'data/{s}/panel/index.jsonl')):
            z = np.load(f'data/{s}/panel/{r["npz"]}'); H, W = z['depth'].shape; K = z['K'].astype(float).copy(); px = (W, H, *(round(float(x), 1) for x in (K[0, 0], K[1, 1], K[0, 2]-W/2, K[1, 2]-H/2))); K[0] /= W; K[1] /= H; rows.append((*view(K, W/H), px))
        line(s, rows)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
