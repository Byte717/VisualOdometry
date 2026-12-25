"""How far inside the things do the outlines lie on all sides? That is no move, but the readers must be told how much of it is no fault. Left-out photos of the seven dense sets; no reader, no model.
usage: python inside.py <data dir> <out json>
For each of the four sides alone: the move along its own direction that lays the outlines of that side best on the photo's edges, + = outward. Opposite sides that both need + : the outline lies inside. inside = half their sum, net = half their difference (what is left as a true move)."""
import json
import sys
from multiprocessing import Pool

import numpy as np

import geo
import sample
import shift
import size


def one(a):
    data, s, r = a; z = np.load(f"{data}/{sample.DIRS[s]}/{r['npz']}"); h, w = z['depth'].shape; q, n, _, _ = geo.outline(z['depth'], False); G = shift.field(z['rgb']); R = int(shift.REACH*w); x, y = np.rint(q).astype(int).T; ok = (x >= R) & (x < w-R) & (y >= R) & (y < h-R); t = np.arange(-R, R+1); o = []
    for ax in (0, 1):
        for sg in (1, -1):                                        # right, left, down, up side of the things
            k = np.flatnonzero(ok & (sg*n[:, ax] > .7)); S = np.convolve([G[ax][y[k]+(ax == 1)*sg*j, x[k]+(ax == 0)*sg*j].mean() for j in t], [.25, .5, .25], 'same') if len(k) >= 40 else None; o.append(np.nan if S is None else float(t[S.argmax()]))
    return o+[w]


def main(argc, *argv):
    O = []
    with Pool(8) as P:
        for s in [s for s in sample.DIRS if s not in geo.SPARSE]:
            A = np.array(P.map(one, [(argv[1], s, r) for r in size.left(argv[1], s)], 1)); f = 392*9/A[:, 4]; i = np.r_[(A[:, 0]+A[:, 1])/2*f, (A[:, 2]+A[:, 3])/2*f]; i = i[np.isfinite(i)]; m = np.nanmedian(A[:, :4], 0).tolist(); O.append(dict(set=s, photos=len(A), needed_outward_px=dict(zip(('right', 'left', 'down', 'up'), m)), net_px=[(m[0]-m[1])/2, (m[2]-m[3])/2], pairs=len(i), inside_drawn_px=dict(median=float(np.median(i)), nine_in_ten_below=float(np.quantile(i, .9))))); print(O[-1], flush=True); json.dump(O, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
