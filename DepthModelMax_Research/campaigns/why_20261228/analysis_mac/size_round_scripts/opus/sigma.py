"""Can the network tell which photos it will mis-size, and does shrinking those pay?  AbsRel charges "too big" more than "too small", so
the best guess under doubt is smaller.  A small head on the pooled vector learns the spread b of the size error (Laplace likelihood)
on training photos; development is then scored with (i) the lean constant, (ii) one more constant, (iii) a shift that grows with b.
Everything is fitted on training photos; `alpha` is the only number of (iii) and is chosen on training photos too.
"""
import numpy as np
import torch
from torch import nn

import common as C

d = np.load(C.HERE / 'clean.npz')
src, grp = d['source'], d['group']
SHIFTS = np.arange(-.2, .0501, .01)


def rooms(v, i):
    return np.mean([v[i & (grp == g)].mean() for g in np.unique(grp[i])])


def main(argc, *argv):
    torch.set_num_threads(6)
    total = {}
    for m in ('s0', 's1', 's2'):
        q = d[m + '_q'].astype(np.float64)
        s = np.median(q, 1)
        a, h = src == 'arkit', src == 'hypersim'
        lean = (rooms(s, a) + rooms(s, h)) / 2
        x = torch.from_numpy(d[m + '_pooled']).float()
        fitset = np.flatnonzero(a | h)
        e = torch.from_numpy(np.abs(s - np.where(h | (src == 'hypersim_dev'), rooms(s, h), rooms(s, a)))).float()
        answers = []
        for seed in range(3):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.LayerNorm(768), nn.Dropout(.2), nn.Linear(768, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.05)
            rng = np.random.default_rng(seed)
            for step in range(1200):
                i = np.concatenate([rng.choice(np.flatnonzero(a), 48), rng.choice(np.flatnonzero(h), 16)])
                logb = net(x[i])[:, 0] - 2.3
                loss = (e[i] * (-logb).exp() + logb).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                answers.append((net(x)[:, 0] - 2.3).numpy())
        b = np.exp(np.mean(answers, 0))
        line = []
        for n in ('arkit', 'hypersim', 'arkit_dev', 'hypersim_dev'):
            i = src == n
            r = np.corrcoef(np.argsort(np.argsort(b[i])), np.argsort(np.argsort(np.abs(s[i] - s[i].mean()))))[0, 1]
            line.append('%s b %.3f rank corr with |error| %.2f' % (n, b[i].mean(), r))
        print(m, '; '.join(line))

        def dev(shift):
            shift = np.broadcast_to(shift, s.shape)
            return np.mean([C.absrel(q[src == n], shift[src == n]).mean() for n in ('arkit_dev', 'hypersim_dev')])

        def training(shift):
            v = C.absrel(q, np.broadcast_to(shift, s.shape))
            return (rooms(v, a) + rooms(v, h)) / 2

        extra = SHIFTS[int(np.argmin([training(-lean + c) for c in SHIFTS]))]
        alphas = np.arange(0, 12.01, .5)
        alpha = alphas[int(np.argmin([training(-lean - k * b ** 2) for k in alphas]))]
        oracle = min((dev(-lean + c), c) for c in SHIFTS)
        best = min((dev(-lean - k * b ** 2), k) for k in alphas)
        res = {'as is': dev(0.), 'lean': dev(-lean), 'lean + training constant': dev(-lean + extra), 'lean - .045 (from the unseen rooms of Test A)': dev(-lean - .045),
               'lean - alpha b^2': dev(-lean - alpha * b ** 2), 'oracle constant (dev)': oracle[0], 'oracle alpha (dev)': best[0]}
        print('   extra constant %+.2f, alpha %.1f; oracle extra %+.2f, oracle alpha %.1f' % (extra, alpha, oracle[1], best[1]))
        for k, v in res.items():
            total.setdefault(k, []).append(v)
    for k, v in total.items():
        print('%-48s %s mean %.4f' % (k, np.round(v, 4), np.mean(v)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
