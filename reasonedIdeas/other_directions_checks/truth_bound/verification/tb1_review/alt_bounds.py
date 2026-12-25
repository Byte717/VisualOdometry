"""Item 2/4: how much does the PASS hang on the percentile bootstrap?
(a) normal-theory chi-square upper end for each eligible run at the same Bonferroni level, min over runs;
(b) coverage of the percentile-bootstrap upper end of one SD at level 1-.05/R for a population SD (normal and t5 place means), n as in the set."""
import sys; sys.path.insert(0, '/private/tmp/claude-501/s/183973490038/scratchpad/tb1_review')
import numpy as np
from common import *
D, X = data()
rng = np.random.default_rng(3)
def chi2_lower_q(df, p, m=400000):
    return np.quantile(rng.chisquare(df, m), p)
res = {}
for s in ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'ZEDD']:
    P, place = D[s]; names, M = place_means(P, place); S, V, cp = S_V(names, M)
    sel = eligible(s, names, 'U'); R = len(sel); n = M.shape[1]; sd = M[sel].std(axis=1)
    q = chi2_lower_q(n - 1, .05 / R)
    Un = np.sqrt(n * sd ** 2 / q)
    i = int(Un.argmin())
    # excess kurtosis of best run's place means
    x = M[sel[int(sd.argmin())]]; k = np.mean((x - x.mean()) ** 4) / x.var() ** 2 - 3
    print(f'{s}: n={n}, R={R}, S {S:.4f}; normal-theory U {Un.min():.4f} ({names[sel[i]]}) -> {"PASS" if Un.min() < S else "no pass"}; best run excess kurtosis {k:.2f}')
    res[s] = (n, R)
print()
# (b) single-run coverage of the percentile bootstrap upper end, population SD = 1
for s, (n, R) in res.items():
    lvl = 1 - .05 / R
    for dist in ('normal', 't5'):
        miss = 0; T = 2000
        for _ in range(T):
            x = rng.normal(0, 1, n) if dist == 'normal' else rng.standard_t(5, n) / np.sqrt(5 / 3)
            idx = rng.integers(n, size=(4000, n))
            qq = np.quantile(x[idx].std(axis=1), lvl)
            miss += qq < 1
        print(f'{s} n={n} level {lvl:.5f}: {dist:6s} P(upper end < population SD) = {miss / T:.4f} (nominal {.05 / R:.4f})')
