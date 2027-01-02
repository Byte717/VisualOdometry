"""The MoGe-2 copy under the same zooms, read both ways from one pass: its own readout and the fitted camera readout.

    python copy_sweep.py --set train --zooms 0.9,0.99,1.0,1.25 --out copy_train.npz        one photo per training room
    python copy_sweep.py --set dev --zooms 1.0 --out copy_dev.npz
Saved: {model}_{own|fit}_q (quantiles of log(pred / true), camera guessed), _df (log guessed / true fx).
"""
import argparse

import common as C
import numpy as np
import torch
from sweep import zoomed

from research_reset.match.variants_loss import ReferenceFit


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--zooms', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv[1:])
    clock, zooms = C.Clock(), [float(z) for z in a.zooms.split(',')]
    if a.set == 'train':
        photos = [('arkit', *p) for p in C.train('arkit', 1, seed=1)] + [('hypersim', *p) for p in C.train('hypersim', 1, seed=1)]
    else:
        photos = [(s, *p) for s in ('arkit_dev', 'hypersim_dev') for p in C.dev(s)]
    out = {'zooms': np.array(zooms), 'source': np.array([p[0] for p in photos]), 'id': np.array([p[1] for p in photos]), 'group': np.array([p[2] for p in photos]),
           'fx': np.array([p[5][0, 0] / C.W for p in photos])}
    nets = {m: C.E.model(r) for m, r in C.COPY.items()}
    for m in nets:
        for r in ('own', 'fit'):
            out['%s_%s_q' % (m, r)] = np.full((len(photos), len(zooms), C.Q), np.nan, np.float32)
            out['%s_%s_df' % (m, r)] = np.full((len(photos), len(zooms)), np.nan, np.float32)
    for zi, z in enumerate(zooms):
        for i in range(0, len(photos), 8):
            part = [zoomed(p[3], p[4], p[5], z) for p in photos[i:i + 8]]
            x = C.tensor([p[0] for p in part])
            for m, net in nets.items():
                with torch.no_grad():
                    raw = net(x)
                    net.forward = lambda image, raw=raw: raw                     # the own readout, from the same pass
                    own = type(net).predict(net, x, None)
                    del net.forward
                    logz, K = ReferenceFit._readout(x, raw)
                res = {'own': (own['depth'].float().cpu().numpy(), own['K'][:, 0, 0].cpu().numpy()),
                       'fit': (logz.clamp(-9, 9).exp().float().cpu().numpy(), K[:, 0, 0].float().cpu().numpy())}
                for r, (depth, f) in res.items():
                    for j, (_, true, Kj) in enumerate(part):
                        q = C.quant(depth[j], true)
                        if q is not None:
                            out['%s_%s_q' % (m, r)][i + j, zi] = q
                            out['%s_%s_df' % (m, r)][i + j, zi] = np.log(f[j] / Kj[0, 0])
        np.savez_compressed(C.HERE / a.out, **out)
        for m in nets:
            for r in ('own', 'fit'):
                q = out['%s_%s_q' % (m, r)][:, zi].astype(np.float64)
                s = np.median(q, 1)
                clock('zoom', z, m, r, ' | '.join('%s lean %+.3f focal %+.3f |s| %.3f raw %.4f' % (
                    n, np.nanmean(s[i]), np.nanmean(out['%s_%s_df' % (m, r)][i, zi]), np.nanmean(np.abs(s[i])), np.nanmean(C.absrel(q[i]))) for n in sorted(set(out['source'])) for i in [out['source'] == n]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
