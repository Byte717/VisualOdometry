"""Reads fields_main.npz.  What could perfect fine detail buy?  Oracle diagnostic: replace everything finer than a block by the
truth and keep our errors in the block means (the opposite of table 1 of a4_shape.py).  Also: shape error near depth edges and
away from them, and the share of pixels that carry the error."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a4_shape import rel  # noqa: E402


def blocks(e, r, c):
    n, h, w = e.shape
    b = e.reshape(n, r, h // r, c, w // c)
    m = np.nanmean(b, axis=(2, 4), keepdims=True)
    return np.broadcast_to(m, b.shape).reshape(n, h, w)


def main(argc, *argv):
    d = np.load(HERE / 'fields_main.npz')
    src, gt = d['source'], d['gt'].astype(np.float32)
    n, h, w = gt.shape
    sizes = ((3, 4), (6, 8), (15, 20), (30, 40), (60, 80))
    gx = np.abs(np.diff(gt, axis=2, append=np.nan))
    gy = np.abs(np.diff(gt, axis=1, append=np.nan))
    jump = np.fmax(np.nan_to_num(gx), np.nan_to_num(gy)) > .1
    near = jump.copy()
    for k in (1, 2):
        near[:, k:] |= jump[:, :-k]
        near[:, :-k] |= jump[:, k:]
        near[:, :, k:] |= jump[:, :, :-k]
        near[:, :, :-k] |= jump[:, :, k:]
    print('shape error if everything FINER than the block were perfect (oracle)')
    print('%-6s %-13s %7s ' % ('model', 'set', 'now'), ' '.join('%8s' % ('%dx%d' % s) for s in sizes), '| near depth edges: share of pixels, of error')
    for m, names in (('ours', ('s0', 's1', 's2')), ('still', ('t0', 't1')), ('copy', ('c0', 'c1'))):
        for s in ('arkit_dev', 'hypersim_dev', 'arkit', 'hypersim'):
            i = src == s
            out, share = [], []
            for k in names:
                e = d[k + '_z'][i].astype(np.float32) - gt[i]
                e = e - np.nanmedian(e.reshape(i.sum(), -1), 1)[:, None, None]
                out.append([rel(e).mean()] + [rel(blocks(e, *z)).mean() for z in sizes])
                a = np.abs(np.exp(e) - 1)
                ok = np.isfinite(a)
                share.append(((near[i] & ok).sum() / ok.sum(), a[near[i] & ok].sum() / a[ok].sum()))
            o, q = np.mean(out, 0), np.mean(share, 0)
            print('%-6s %-13s %7.4f ' % (m, s, o[0]), ' '.join('%8.4f' % v for v in o[1:]), '| %.3f %.3f' % tuple(q), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
