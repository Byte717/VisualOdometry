"""Skeptic B04 part 1: original logic (multinomial draws, default_rng([seed, index in SEVEN]), 10,000 draws, row 0 = data) at the stored seed,
then 40 seeds (20261223 .. +39) one by one and pooled. Prints the gain of the average of five over depthpro2_h without ETH3D.
usage: k1_seeds.py [nseeds]"""
import time

import numpy as np

from k_common import SEVEN, SIX, load

SEED, DRAWS = 20261223, 10000


def run(per, seed):
    r = {}
    for i, s in enumerate(SEVEN):
        a, b, c = per[s]; n = len(c); W = np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1/n), DRAWS)]); den = W@c; r[s] = (W@a/den, W@b/den)
    mn = np.mean([r[s][0] for s in SIX], 0); mo = np.mean([r[s][1] for s in SIX], 0); return 100*(1-mn/mo)


def main(argc: int, *argv: str) -> int:
    per = load(); ns = int(argv[1]) if argc > 1 else 40; t0 = time.time(); g0 = run(per, SEED); lo, hi = np.percentile(g0[1:], [2.5, 97.5])
    print(f'stored seed {SEED}: {g0[0]:.2f} [{lo:.2f}, {hi:.2f}]  share g<=0 {100*np.mean(g0[1:] <= 0):.3f}%  (stored text: without ETH3D 11.9 [0.2, 22.8])')
    G, lows = [], []
    for q in range(ns): g = run(per, SEED+q)[1:]; G.append(g); lows.append(np.percentile(g, 2.5))
    G = np.concatenate(G); p = np.mean(G <= 0); se = np.sqrt(p*(1-p)/len(G)); lows = np.array(lows)
    print(f'{ns} seeds: lower end > 0 in {int((lows > 0).sum())}; lower ends {lows.min():.2f} to {lows.max():.2f}, mean {lows.mean():.3f}, sd {lows.std(ddof=1):.3f}')
    print(f'pooled {len(G):,} draws: [{np.percentile(G, 2.5):.3f}, {np.percentile(G, 97.5):.2f}]; share g<=0 {100*p:.4f}% +- {100*se:.4f}% (z vs 2.5%: {(p-.025)/se:+.2f}); seconds {time.time()-t0:.0f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
