"""Diagnosis of M639.8 (paper line 639, N940): 'the interval lies below 0 in 6 of 20 seeds' for
NYUv2, 40 uncut photos (E020), true camera, MoGe-2 plus the constant, gain over MoGe-2.
Rebuilds the per-place means exactly as audits/A2_code_audit/repro/L08_intervals_seeds_1.py does (same files, same
places, same draws: rng([20261224+sd, index of NYUv2]) multinomial, 10,000 draws), then
(1) the source's own 20 seeds, with the constant the source used (P.D.CONST = .040744) and with .0407 as printed;
(2) 2,000 further seeds of 10,000 draws each, to estimate the chance p that one seed's 97.5% end lies below 0,
    and the binomial chance of 6 or more of 20 under that p.
Reads only stored files; writes nothing but stdout.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B m639_seeds.py"""
import json
import os
import sys
from math import comb

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x16')
import same_photos as P  # noqa: E402


def main(argc: int, *argv: str) -> int:
    os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = np.array([rec['moge2_vitl'][k]['full_K']['log_scale'] for k in keys])
    q = 'NYUv2'; k = s == q; u = np.unique(p[k]); n = len(u)
    print(f'NYUv2: {n} places, {int(k.sum())} photos; P.D.CONST = {P.D.CONST!r}')
    for c in (P.D.CONST, .0407):
        A = np.array([[np.abs(e[k & (p == v)]+c).mean(), np.abs(e[k & (p == v)]).mean()] for v in u])
        g0 = 100*(1-A[:, 0].mean()/A[:, 1].mean())
        hi = []
        for sd in range(1, 21):
            W = np.random.default_rng([20261224+sd, P.S4.index(q)]).multinomial(n, np.full(n, 1/n), P.DRAWS); x = 100*(1-(W@A[:, 0])/(W@A[:, 1])); hi.append(np.percentile(x, 97.5))
        hi = np.array(hi)
        many = []
        for sd in range(5000, 7000):
            W = np.random.default_rng([sd, 7]).multinomial(n, np.full(n, 1/n), P.DRAWS); x = 100*(1-(W@A[:, 0])/(W@A[:, 1])); many.append(np.percentile(x, 97.5))
        many = np.array(many); pr = float(np.mean(many < 0)); tail = sum(comb(20, j)*pr**j*(1-pr)**(20-j) for j in range(6, 21))
        print(f'constant {c:.6f}: point {g0:.2f}; source seeds 20261224+1..20: upper end {hi.min():.2f} to {hi.max():.2f}, median {np.median(hi):.2f}, sd {hi.std(ddof=1):.2f}; below 0 in {int((hi < 0).sum())} of 20')
        print(f'   2,000 further seeds of 10,000 draws: upper end mean {many.mean():.3f}, sd {many.std(ddof=1):.3f}; share below 0 p = {pr:.4f} (s.e. {np.sqrt(pr*(1-pr)/len(many)):.4f}); expected of 20 = {20*pr:.2f}; P(at least 6 of 20) = {tail:.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
