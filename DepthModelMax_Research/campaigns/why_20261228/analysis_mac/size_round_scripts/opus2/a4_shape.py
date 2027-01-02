"""Reads fields_main.npz (no model runs).  Where the shape error sits by scale, what averaging models removes, and what raw would be
if shape or size alone improved.  Error e = log(predicted / true) on a 120 x 160 grid."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim')
OURS, STILL, COPY = ('s0', 's1', 's2'), ('t0', 't1'), ('c0', 'c1')


def blocks(e, rows, cols):
    """e with each block's own mean removed (NaN = no label)."""
    n, h, w = e.shape
    x = e.reshape(n, rows, h // rows, cols, w // cols)
    ok = np.isfinite(x)
    mean = np.where(ok, x, 0).sum((2, 4), keepdims=True) / np.maximum(ok.sum((2, 4), keepdims=True), 1)
    return (x - mean).reshape(n, h, w)


def plane(e):
    """e minus its least-squares plane a + b u + c v."""
    n, h, w = e.shape
    v, u = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing='ij')
    A = np.stack([np.ones_like(u), u, v], -1).reshape(-1, 3)
    out = np.empty_like(e)
    for i in range(n):
        y = e[i].ravel()
        ok = np.isfinite(y)
        coef = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
        out[i] = (y - A @ coef).reshape(h, w)
    return out


def rel(e, recentre=True):
    """Per-photo mean |exp(e - median e) - 1|: the scorer's shape error for the residual e."""
    f = e.reshape(len(e), -1)
    if recentre:
        f = f - np.nanmedian(f, 1, keepdims=True)
    return np.nanmean(np.abs(np.exp(f) - 1), 1)


def main(argc, *argv):
    d = np.load(HERE / 'fields_main.npz')
    src, gt = d['source'], d['gt'].astype(np.float32)
    e = {m: d[m + '_z'].astype(np.float32) - gt for m in OURS + STILL + COPY}
    at = {s: src == s for s in SETS}

    print('grid against all pixels (shape), s0:', ' '.join('%s %.4f / %.4f' % (s, rel(e['s0'][at[s]]).mean(), d['s0_full'][at[s], 1].mean()) for s in SETS))

    print('\n1. shape error left after giving each block of the picture its true mean log depth')
    print('%-6s %-13s' % ('model', 'set'), ' '.join('%8s' % x for x in ('photo', 'plane', '3x4', '6x8', '15x20', '30x40', '60x80')))
    for group, name in ((OURS, 'ours'), (STILL, 'still'), (COPY, 'copy')):
        for s in SETS:
            row = []
            for f in (lambda x: x, plane, lambda x: blocks(x, 3, 4), lambda x: blocks(x, 6, 8), lambda x: blocks(x, 15, 20), lambda x: blocks(x, 30, 40), lambda x: blocks(x, 60, 80)):
                row.append(np.mean([rel(f(e[m][at[s]])).mean() for m in group]))
            print('%-6s %-13s' % (name, s), ' '.join('%8.4f' % r for r in row))

    print('\n2. averaging models (log depth; each photo\'s size removed first for shape)')
    centre = {m: e[m] - np.nanmedian(e[m].reshape(len(e[m]), -1), 1)[:, None, None] for m in e}
    size = {m: np.nanmedian(e[m].reshape(len(e[m]), -1), 1) for m in e}
    combos = {'one of ours': [(m,) for m in OURS], 'ours x2': [('s0', 's1'), ('s0', 's2'), ('s1', 's2')], 'ours x3': [OURS], 'ours x5 (3 + 2 still)': [OURS + STILL],
              'one copy': [(m,) for m in COPY], 'copy x2': [COPY], 'one of ours + one copy': [(a, b) for a in OURS for b in COPY], 'all 7': [OURS + STILL + COPY]}
    for name, sets in combos.items():
        out = []
        for s in SETS:
            i = at[s]
            sh = np.mean([rel(np.mean([centre[m][i] for m in c], 0)).mean() for c in sets])
            sz = np.mean([np.abs(np.mean([size[m][i] for m in c], 0)).mean() for c in sets])
            rw = np.mean([rel(np.mean([e[m][i] for m in c], 0), False).mean() for c in sets])
            out.append('%s shape %.4f size %.3f raw %.4f' % (s, sh, sz, rw))
        print('%-24s' % name, ' | '.join(out))

    print('\n3. raw error on development if shape residuals or per-photo sizes shrink by a factor (still seeds, mean of the two sets)')
    for a, b in ((1, 1), (.8, 1), (.6, 1), (0, 1), (1, .8), (1, .6), (1, 0), (.8, .8), (.6, .6)):
        r = np.mean([np.mean([rel(a * centre[m][at[s]] + b * size[m][at[s]][:, None, None], False).mean() for s in SETS[:2]]) for m in STILL])
        print('   shape x %.1f, size x %.1f: raw %.4f' % (a, b, r))

    print('\n4. depth contrast: slope of predicted on true log depth inside a photo (1 = right), and shape error with the photo\'s own best slope')
    for group, name in ((OURS, 'ours'), (STILL, 'still'), (COPY, 'copy')):
        for s in SETS:
            sl, fix = [], []
            for m in group:
                g = gt[at[s]].reshape(at[s].sum(), -1)
                p = g + e[m][at[s]].reshape(at[s].sum(), -1)
                gc, pc = g - np.nanmean(g, 1, keepdims=True), p - np.nanmean(p, 1, keepdims=True)
                b = np.nansum(gc * pc, 1) / np.nansum(gc * gc, 1)
                back = np.nansum(gc * pc, 1) / np.nansum(pc * pc, 1)              # what the prediction should be multiplied by
                sl.append(b)
                fix.append(rel((back[:, None] * pc - gc)[:, None]).mean())
            print('   %-6s %-13s slope mean %.3f median %.3f | shape with oracle contrast %.4f' % (name, s, np.mean(sl), np.median(sl), np.mean(fix)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
