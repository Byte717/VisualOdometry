"""Does training with untouched photos cost the reading of the lens?  Guessed focal length when a development photo is cropped (a longer
lens), sharpness matched as in remote/camera.py, and the 3-pixel grey frame of gate_still.py.  Then NYU and iBims as they are.

    python b4_lens.py --models s0,s1,t0,t1 --every 3 --out lens.npz"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from b1_fields import RUNS, log_depth, scores  # noqa: E402

GREY = C.E.data.MEAN


def cropped(image, depth, K, z):
    """Centre 1/z of the photo at full size; every version passes through the same 384 x 288, so all are equally soft."""
    h, w = depth.shape
    cw, ch = round(w / z), round(h / z)
    x, y = (w - cw) // 2, (h - ch) // 2
    small = cv2.resize(image[y:y + ch, x:x + cw], (384, 288), interpolation=cv2.INTER_AREA)
    image = np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    depth = cv2.resize(depth[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_NEAREST)
    return image, depth, K[0, 0] * w / cw


def framed(image, depth, K, n):
    image = image.copy()
    image[:n], image[-n:], image[:, :n], image[:, -n:] = GREY, GREY, GREY, GREY
    return image, depth, K[0, 0]


CONDITIONS = {'plain': lambda i, d, K: (i, d, K[0, 0]), 'frame3': lambda i, d, K: framed(i, d, K, 3),
              **{'crop%.1f' % z: (lambda i, d, K, z=z: cropped(i, d, K, z)) for z in (1.0, 1.1, 1.3, 1.6)}}


def measure(m, net, photos, condition):
    rows = []
    for i in range(0, len(photos), 8):
        part = [CONDITIONS[condition](p[3], p[4], p[5]) for p in photos[i:i + 8]]
        z, f = log_depth(m, net, C.tensor([p[0] for p in part]))
        rows += [(*scores(z[j], p[1]), np.log(f[j] / p[2]), np.log(f[j])) for j, p in enumerate(part)]
    return np.array(rows)


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    clock, out = C.Clock(), {}
    enough = lambda p: ((p[4] >= .1) & (p[4] <= 20)).sum() >= 100
    dev = {s: [p for p in ((s, *x) for i, x in enumerate(C.dev(s)) if i % a.every == 0) if enough(p)] for s in ('arkit_dev', 'hypersim_dev')}
    outside = {s: [p for p in ((s, *x) for x in C.dev(s)) if enough(p)] for s in ('nyu', 'ibims')}
    for m in a.models.split(','):
        net = C.E.model(RUNS[m])
        for s, photos in dev.items():
            for c in CONDITIONS:
                r = out['%s/%s/%s' % (m, s, c)] = measure(m, net, photos, c)
                base = out['%s/%s/%s' % (m, s, 'crop1.0' if c.startswith('crop') else 'plain')]
                clock(m, s, c, 'raw %.4f shape %.4f size %+.3f | change: guessed focal %+.3f size %+.3f' % (r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), (r[:, 4] - base[:, 4]).mean(), (r[:, 2] - base[:, 2]).mean()))
        for s, photos in outside.items():
            r = out['%s/%s/plain' % (m, s)] = measure(m, net, photos, 'plain')
            clock(m, s, 'raw %.4f shape %.4f size %+.3f (camera given %+.3f, focal %+.3f) |size| %.3f / given %.3f' % (
                r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), (r[:, 2] - r[:, 3]).mean(), r[:, 3].mean(), np.abs(r[:, 2]).mean(), np.abs(r[:, 2] - r[:, 3]).mean()))
    np.savez(HERE / a.out, **{k.replace('/', '|'): v for k, v in out.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
