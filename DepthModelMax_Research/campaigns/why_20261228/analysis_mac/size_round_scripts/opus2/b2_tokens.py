"""Does more input resolution at test time lower the shape error of models trained at 1,200 tokens?  Inference only.

    python b2_tokens.py --models s0,t0,c0 --tokens 1200,1600,2400,3600 --every 2 --out tokens.npz
The photos are 640 x 480 (1,568 patches at their own size); 3,600 is what the released models were scored with."""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from b1_fields import RUNS, log_depth, scores  # noqa: E402

from research_reset.match import candidates  # noqa: E402

grid = candidates._grid


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    clock, out = C.Clock(), {}
    photos = [(s, *p) for s in ('arkit_dev', 'hypersim_dev') for i, p in enumerate(C.dev(s)) if i % a.every == 0]
    photos = [p for p in photos if ((p[4] >= .1) & (p[4] <= 20)).sum() >= 100]
    src = np.array([p[0] for p in photos])
    for m in a.models.split(','):
        net = C.E.model(RUNS[m])
        for t in map(int, a.tokens.split(',')):
            if m[0] == 'c':
                net.num_tokens = t
            else:
                candidates._grid = lambda image, budget, t=t: grid(image, t)
            step = 8 if t <= 1600 else 4
            rows = []
            for i in range(0, len(photos), step):
                z, f = log_depth(m, net, C.tensor([p[3] for p in photos[i:i + step]]))
                rows += [(*scores(z[j], p[4]), np.log(f[j] / p[5][0, 0])) for j, p in enumerate(photos[i:i + step])]
            candidates._grid = grid
            out['%s_%d' % (m, t)] = np.array(rows)
            clock(m, t, ' | '.join('%s raw %.4f shape %.4f lean %+.3f focal %+.3f' % (s, *(np.array(rows)[src == s][:, k].mean() for k in (0, 1, 2, 3))) for s in ('arkit_dev', 'hypersim_dev')))
        del net
    np.savez(HERE / a.out, source=src, group=np.array([p[2] for p in photos]), **out)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
