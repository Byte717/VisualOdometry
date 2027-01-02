"""The two constants written into the weights themselves (biases of the scene head's last layer), scored by the project's own scorer.

Constants come from clean.npz: mean focal error and mean camera-given size error on un-zoomed training photos (rooms equal, sources equal).
"""
import json

import numpy as np
import torch

import common as C


def constants(m):
    d = np.load(C.HERE / 'clean.npz')
    src, grp, df = d['source'], d['group'], d[m + '_df'].astype(float)
    k = np.median(d[m + '_q'].astype(float), 1) - df
    mean = lambda v: np.mean([np.mean([v[(src == n) & (grp == g)].mean() for g in np.unique(grp[src == n])]) for n in ('arkit', 'hypersim')])
    return float(mean(k)), float(mean(df))


def main(argc, *argv):
    out = {}
    for m, run in C.OURS.items():
        size, focal = constants(m)
        net = C.E.model(run)
        with torch.no_grad():
            net.scene[-1][-1].bias[0] -= size
            net.scene[-1][-1].bias[1:3] -= focal
        f = C.E.predict(net, 'mps')
        for split in ('arkit_dev', 'hypersim_dev'):
            for protocol in 'UK':
                s, _ = C.E.bench.score(f, split, protocol, csv_path=C.HERE / 'verify' / ('%s_%s_%s.csv' % (m, split, protocol)))
                out['%s/%s/%s' % (m, split, protocol)] = {k: s[k] for k in ('absrel', 'absrel_si', 'size', 'd1')}
                print(m, 'size %+.3f focal %+.3f' % (-size, -focal), split, protocol, {k: round(s[k], 4) for k in ('absrel', 'absrel_si', 'size', 'd1')}, flush=True)
        (C.HERE / 'verify.json').write_text(json.dumps(out, indent=1))
    for p in 'UK':
        v = [np.mean([out['%s/%s/%s' % (m, s, p)]['absrel'] for s in ('arkit_dev', 'hypersim_dev')]) for m in C.OURS]
        print(p, 'dev raw per seed', np.round(v, 4), 'mean %.4f' % np.mean(v))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
