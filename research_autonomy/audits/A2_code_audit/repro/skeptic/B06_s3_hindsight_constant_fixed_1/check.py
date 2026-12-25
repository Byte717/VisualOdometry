"""Skeptic check of B06 (S3, N230: 'The best constant in hindsight would bring 8.5% [4.6, 12.5]').
Own parser (no import of c1_score). Places as in c1_score.site; photos equal in a place, places equal in a set, sets equal.
(a) constant fitted once on all seven sets and held fixed in the draws (what c1_score does);
(b) constant fitted again in every draw (the finder's correction);
both on rng(0) draws built the way compare() draws them, and on 5 other seeds to show Monte Carlo noise of the ends.
usage: py.sh check.py"""
import json
import re

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
N = 10000


def place(s, r):
    if s == 'HAMMER':
        return re.match(r'scene\d+', r['id']).group(0)
    if s == 'DIODE':
        return '/'.join(r['id'].split('/')[1:4])
    if s == 'NYUv2':
        return str(int(r['id'])//8)
    if s == 'DDAD':
        return str(int(r['id'].split('/')[1])//80)
    return r['scene']


def load():
    out = {}
    for s in SETS:
        R = [r for r in map(json.loads, open(f'{RA}/results/r4_C1/runs/b0/panel/{s}.jsonl')) if r['v'] == 0]
        out[s] = (np.array([r['e_old'] for r in R]), [place(s, r) for r in R])
    return out


def weights(data, seed):
    g = np.random.default_rng(seed); E, W = [], []
    for s in SETS:
        e, pl = data[s]; P = sorted(set(pl)); n = len(P); j = np.array([P.index(p) for p in pl]); c = np.bincount(j, minlength=n)
        idx = g.integers(n, size=(N, n)); cnt = np.zeros((N, n)); np.add.at(cnt, (np.repeat(np.arange(N), n), idx.ravel()), 1)
        W.append((np.vstack([np.ones(n), cnt])/n)[:, j]/c[j]/len(SETS)); E.append(e)
    return np.concatenate(E), np.hstack(W)


def wmedian_neg(e, W):
    o = np.argsort(-e); cs = np.cumsum(W[:, o], 1); return -e[o][(cs >= cs[:, -1:]/2).argmax(1)]


def main(argc: int, *argv: str) -> int:
    data = load(); v = json.load(open(f'{RA}/results/r4_C1/verdict.json'))
    for seed in (0, 1, 2, 3, 4, 5):
        e, W = weights(data, seed); k = wmedian_neg(e, W); q = k[0]; base = (W*np.abs(e)).sum(1)
        fixed = 100*(1-(W*np.abs(e+q)).sum(1)/base); refit = 100*(1-(W*np.abs(e[None]+k[:, None])).sum(1)/base)
        pf, pr = np.percentile(fixed[1:], [2.5, 97.5]), np.percentile(refit[1:], [2.5, 97.5])
        print(f'seed {seed}: constant {q:.6f} (stored {v["best_constant"]:.6f}); fixed {fixed[0]:.2f} [{pf[0]:.2f}, {pf[1]:.2f}] | refit {refit[0]:.2f} [{pr[0]:.2f}, {pr[1]:.2f}] | refit constants {k[1:].min():.4f} to {k[1:].max():.4f}; share of draws where refit > fixed by >0: {(refit[1:] > fixed[1:]+1e-12).mean():.3f}')
    print('stored best_constant_alone:', [round(x, 2) for x in v['best_constant_alone']['gain']])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
