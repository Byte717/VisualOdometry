"""heads.py again with one more arm and the outside sets: `nomargin` = the training draws with zoom of 1 or more only, i.e. what
--zoom-min 1.0 would show the head (no grey border anywhere, but no un-zoomed photo either).  NYU and iBims are diagnostic only."""
import numpy as np
import torch

import common as C
from heads import S, fit, score, table


def only(t, keep):
    i = np.flatnonzero(keep)
    return {k: (v[i] if isinstance(v, np.ndarray) else v[torch.from_numpy(i)]) for k, v in t.items()}


def outside(head, t):
    with torch.no_grad():
        out = head(t['x'])
    shift = ((out[:, 0] - t['old'][:, 0]) + (out[:, 1] - t['old'][:, 1])).numpy()
    return C.absrel(t['q'].numpy().astype(np.float64), shift).mean()


def main(argc, *argv):
    torch.set_num_threads(6)
    total = {}
    for m in S:
        head = C.E.model(C.OURS[m], 'cpu').scene.train()
        dev, aug, keep = table('clean.npz', m), table('aug.npz', m), table('keep.npz', m)
        nyu, ibims = table('nyu_clean.npz', m), table('ibims_clean.npz', m)
        arms = {'as is': None, 'now': [(1., aug)], 'nomargin': [(1., only(aug, aug['zoom'] >= 1))], 'half': [(.5, keep), (.5, aug)], 'half_rel': [(.5, keep), (.5, aug)]}
        for arm, parts in arms.items():
            heads = [head] if parts is None else [fit(head, parts, arm.endswith('rel'), seed) for seed in range(3)]
            r = [score(h, dev, m) for h in heads]
            row = [np.mean([x['raw'][2] for x in r]), np.mean([(x['lean'][0] + x['lean'][1]) / 2 for x in r]), np.mean([(x['focal'][0] + x['focal'][1]) / 2 for x in r]),
                   np.mean([x['rawK'][2] for x in r]), np.mean([outside(h, nyu) for h in heads]), np.mean([outside(h, ibims) for h in heads])]
            total.setdefault(arm, []).append(row)
            print(m, '%-9s dev raw %.4f lean %+.3f focal %+.3f | camera given %.4f | NYU %.4f iBims %.4f' % (arm, *row), flush=True)
    for arm, v in total.items():
        print('MEAN %-9s dev raw %.4f lean %+.3f focal %+.3f | camera given %.4f | NYU %.4f iBims %.4f' % (arm, *np.mean(v, 0)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
