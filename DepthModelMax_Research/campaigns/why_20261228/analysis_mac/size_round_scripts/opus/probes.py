"""Is the scene head (mean token + class token -> MLP) what limits the per-photo size?  Fit other readouts of the same frozen trunk on
training photos (camera-given size, clean photos) and compare |s| on development after removing each readout's own mean (oracle, a
diagnostic: only the spread is compared).  The trunk has seen the training photos, so training numbers are optimistic; development is not.
"""
import sys

import numpy as np
import torch
from torch import nn

import common as C

S = ('s0', 's1', 's2')


class Attention(nn.Module):
    """Learned queries over the 6 x 8 grid of last-layer tokens, beside the pooled vector."""

    def __init__(self, queries=4, use_pooled=True):
        super().__init__()
        self.norm, self.key, self.value = nn.LayerNorm(384), nn.Linear(384, 64 * queries), nn.Linear(384, 64)
        self.query = nn.Parameter(torch.randn(queries, 64) * .02)
        self.queries, self.use_pooled = queries, use_pooled
        self.pooled = nn.LayerNorm(768)
        self.out = nn.Sequential(nn.Linear(64 * queries + (768 if use_pooled else 0), 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x, grid):
        t = self.norm(grid)
        a = (self.key(t).reshape(len(t), 48, self.queries, 64) * self.query).sum(-1) / 8
        v = torch.einsum('bnq,bnd->bqd', a.softmax(1), self.value(t)).flatten(1)
        return self.out(torch.cat((v, self.pooled(x)), 1) if self.use_pooled else v)[:, 0]


class Votes(nn.Module):
    """Every grid cell votes for the size with a confidence; the answer is their weighted mean plus the pooled head."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 128), nn.ReLU(), nn.Linear(128, 2))
        self.pooled = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x, grid):
        v, c = self.net(grid).unbind(-1)
        return (v * c.softmax(1)).sum(1) + self.pooled(x)[:, 0]


class Pooled(nn.Module):
    def __init__(self, hidden=128, drop=0.):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(768), nn.Dropout(drop), nn.Linear(768, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, x, grid):
        return self.net(x)[:, 0]


def fit(net, x, grid, y, source, seed, steps=1500, batch=64, lr=3e-4, decay=.05):
    rng = np.random.default_rng(seed)
    a, h = np.flatnonzero(source == 'arkit'), np.flatnonzero(source == 'hypersim')
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    mean, seen = None, 0
    net.train()
    for step in range(steps):
        for g in opt.param_groups:
            g['lr'] = lr * (.1 + .9 * .5 * (1 + np.cos(np.pi * step / steps)))
        i = np.concatenate([rng.choice(a, 48), rng.choice(h, 16)])
        e = net(x[i], grid[i]) - y[i]
        loss = ((e.square() + 1e-4).sqrt() - .01).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step >= .75 * steps:
            now = {k: v.detach().clone() for k, v in net.state_dict().items()}
            mean = now if mean is None else {k: mean[k] + (now[k] - mean[k]) / (seen + 1) for k in now}
            seen += 1
    net.load_state_dict(mean)
    return net.eval()


def main(argc, *argv):
    d = np.load(C.HERE / 'clean.npz')
    src, grp = d['source'], d['group']
    device = 'mps'
    for m in S:
        sk = np.median(d[m + '_q'], 1) - d[m + '_df']
        old = d[m + '_scene'][:, 0]
        want = torch.from_numpy((old - sk).astype(np.float32)).to(device)                  # the size output that would be right
        x = torch.from_numpy(d[m + '_pooled']).float().to(device)
        grid = torch.from_numpy(d[m + '_grid'].astype(np.float32)).flatten(2).transpose(1, 2).contiguous().to(device)
        fitset = np.flatnonzero((src == 'arkit') | (src == 'hypersim'))
        tests = {n: src == n for n in ('arkit', 'hypersim', 'arkit_dev', 'hypersim_dev')}

        def report(tag, answers):
            line = []
            for n, i in tests.items():
                e = [(a - want.cpu().numpy())[i] for a in answers]
                line.append('%s %.3f' % (n, np.mean([np.abs(v - v.mean()).mean() for v in e])))
            print(m, '%-22s' % tag, '|s| own mean removed:', ' '.join(line), flush=True)

        report('trained head', [old])
        arms = {'pooled mlp, refit': Pooled, 'pooled mlp, dropout .3': lambda: Pooled(drop=.3), 'attention + pooled': Attention,
                'attention only': lambda: Attention(use_pooled=False), 'votes + pooled': Votes}
        for tag, make in arms.items():
            answers = []
            for seed in range(2):
                torch.manual_seed(seed)
                net = fit(make().to(device), x[fitset], grid[fitset], want[fitset], src[fitset], seed)
                with torch.no_grad():
                    answers.append(net(x, grid).cpu().numpy())
            report(tag, answers)
        # ridge on the pooled vector, strength chosen on held-out training rooms
        X = x.cpu().numpy().astype(np.float64)
        X = np.concatenate(((X - X[fitset].mean(0)) / X[fitset].std(0), np.ones((len(X), 1))), 1)
        y, w = want.cpu().numpy().astype(np.float64), np.where(src == 'hypersim', 3212 / 1130 / 3, 1.)
        rooms = np.unique(grp[fitset])
        fold = {g: j % 5 for j, g in enumerate(np.random.default_rng(0).permutation(rooms))}
        f = np.array([fold.get(g, -1) for g in grp])
        def ridge(tr, lam):
            A = X[tr] * w[tr, None]
            return np.linalg.solve(X[tr].T @ A + lam * np.eye(X.shape[1]), A.T @ y[tr])
        lams = (30, 300, 3000, 30000)
        cv = [np.mean([np.abs(X[f == j] @ ridge((f >= 0) & (f != j), lam) - y[f == j]).mean() for j in range(5)]) for lam in lams]
        lam = lams[int(np.argmin(cv))]
        report('ridge (%d)' % lam, [X @ ridge(fitset, lam)])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
