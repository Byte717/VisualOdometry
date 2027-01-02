"""Would the scene head size new rooms better if it read every block instead of the last one?  Camera-given size, fitted on training
photos, |s| with each readout's own mean removed (only the spread is compared).  Two head seeds."""
import sys

import numpy as np
import torch
from torch import nn

import common as C
from probes import fit


class Head(nn.Module):
    def __init__(self, blocks, stats, hidden=128, drop=0.):
        super().__init__()
        self.pick = [3 * b + s for b in blocks for s in stats]
        self.norm = nn.LayerNorm(384)
        n = 384 * len(self.pick)
        self.net = nn.Sequential(nn.Dropout(drop), nn.Linear(n, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, x, grid):
        return self.net(self.norm(x[:, self.pick]).flatten(1))[:, 0]


def main(argc, *argv):
    d = np.load(C.HERE / 'clean.npz')
    src = d['source']
    for m in argv[1:] or ('s0',):
        e = np.load(C.HERE / ('layers_%s.npz' % m))
        at = {i: j for j, i in enumerate(e['id'])}
        x = torch.from_numpy(e['feat'][[at[i] for i in d['id']]].astype(np.float32)).to('mps')
        old = d[m + '_scene'][:, 0]
        want = (old - (np.median(d[m + '_q'], 1) - d[m + '_df'])).astype(np.float32)
        y, dummy = torch.from_numpy(want).to('mps'), torch.zeros(len(want), 1, device='mps')
        i = np.flatnonzero((src == 'arkit') | (src == 'hypersim'))

        def report(tag, answers):
            err = [np.concatenate([(a - want)[src == n] - (a - want)[src == n].mean() for n in (n,)]) for a in answers for n in ()]
            print(m, '%-34s' % tag, ' '.join('%s %.3f' % (n, np.mean([np.abs((a - want)[src == n] - (a - want)[src == n].mean()).mean() for a in answers])) for n in ('arkit', 'hypersim', 'arkit_dev', 'hypersim_dev')), flush=True)

        report('trained head', [old])
        for tag, blocks, stats, drop in (('last block, class + mean', [11], (0, 1), 0.), ('last block, + spread', [11], (0, 1, 2), 0.), ('blocks 3 6 9 12, class + mean', [2, 5, 8, 11], (0, 1), 0.),
                                         ('blocks 2 4 6 12 + spread', [1, 3, 5, 11], (0, 1, 2), 0.), ('all blocks, class + mean, drop .5', list(range(12)), (0, 1), .5), ('blocks 5-8 only', [4, 5, 6, 7], (0, 1), 0.)):
            answers = []
            for seed in range(2):
                torch.manual_seed(seed)
                net = fit(Head(blocks, stats, drop=drop).to('mps'), x[i], dummy[i], y[i], src[i], seed)
                with torch.no_grad():
                    answers.append(net(x, dummy).cpu().numpy())
            report(tag, answers)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
