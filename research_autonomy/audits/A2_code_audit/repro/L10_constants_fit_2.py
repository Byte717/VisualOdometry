"""A2 / L10_constants_fit, candidate 2: N230 "The best constant in hindsight would bring 8.5% [4.6, 12.5]" (S3; results/r4_C1/verdict.json best_constant_alone).
c1_score.score() fits q = shift(B) on all benchmark photos of our own run and calls compare(B, old, old+q): q is held fixed in every draw.
(a) original: c1_score.rows/shift/compare on results/r4_C1/runs/b*/panel -> must give 8.5 [4.6, 12.5];
(b) the SAME site draws as compare() (default_rng(0), N = 10,000, sets in the same order), q fitted again in every draw (weighted median of -e_old,
    sites equal within a set, photos equal within a site, sets equal = the estimator of shift()); also q fixed on these draws, which must equal (a).
Read-only. usage: python L10_constants_fit_2.py"""
import collections
import json
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import c1_score as c  # noqa: E402


def main(argc: int, *argv: str) -> int:
    runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}     # as in c1_score.score()
    q = c.shift(B); o = c.compare(B, lambda r: r['old'], lambda r: r['old']+q); V = json.load(open(f'{RA}/results/r4_C1/verdict.json'))
    show = lambda g: f'{g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}]'
    print('(a) ORIGINAL: c1_score.compare(B, old, old+q), q = shift(B) fixed in every draw')
    print(f'  q = {q:.6f} (verdict.json best_constant {V["best_constant"]:.6f}); gain {show(o["gain"])}; verdict.json best_constant_alone {show(V["best_constant_alone"]["gain"])}; printed N230: 8.5 [4.6, 12.5]')
    # ---- the same draws as compare(): one generator, sets in the order of B, sites sorted as in c1_score.sites()
    N = c.N; g = np.random.default_rng(0); e, Wcols, lab = [], [], []
    for t, (s, R) in enumerate(B.items()):
        S = collections.defaultdict(list); [S[r['site']].append(r['old']) for r in R]; keys = sorted(S); n = len(keys)
        i = g.integers(n, size=(N, n)); cnt = np.vstack([np.ones(n), np.stack([np.bincount(row, minlength=n) for row in i])])/n
        for j, k in enumerate(keys):
            for v in S[k]: e.append(v); Wcols.append((cnt[:, j]/len(S[k])).astype(np.float64)); lab.append(t)
    e = np.array(e); lab = np.array(lab); W = np.stack(Wcols, 1); del Wcols      # (N+1) x photos; each set's columns sum to 1 in every row
    nset = len(B); o_ = np.argsort(-e, kind='stable'); es = e[o_]
    num_r = np.zeros(N+1); num_f = np.zeros(N+1); den = np.zeros(N+1); kk = np.zeros(N+1)
    for a in range(0, N+1, 1000):
        w = W[a:a+1000]; ws = w[:, o_]; C = np.cumsum(ws, 1); k = -es[(C >= C[:, -1:]/2).argmax(1)]; kk[a:a+1000] = k
        num_r[a:a+1000] = (w*np.abs(e[None]+k[:, None])).sum(1)/nset; num_f[a:a+1000] = (w*np.abs(e[None]+q)).sum(1)/nset; den[a:a+1000] = (w*np.abs(e[None])).sum(1)/nset
    ends = lambda x: (x[0], *np.percentile(x[1:], [2.5, 97.5]))
    gf, gr = 100*(1-num_f/den), 100*(1-num_r/den)
    print(f'\ncheck: row-0 refitted q {kk[0]:.6f} == shift(B): {abs(kk[0]-q) < 1e-12}; q fixed on these draws: {show(ends(gf))} (must equal (a)); max |diff| of the interval ends against compare(): {np.abs(np.array(ends(gf))-np.array(o["gain"])).max():.2e}')
    print(f'\n(b) q FITTED AGAIN IN EVERY DRAW (same draws): {show(ends(gr))}; q over the draws: middle 95% [{np.percentile(kk[1:], 2.5):.4f}, {np.percentile(kk[1:], 97.5):.4f}]')
    print(f'    to two decimals: fixed {ends(gf)[1]:.2f}, {ends(gf)[2]:.2f}; refitted {ends(gr)[1]:.2f}, {ends(gr)[2]:.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
