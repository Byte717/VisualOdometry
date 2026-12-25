"""Skeptic B04 part 3: checks of the k2 machinery.
(a) ratio_pmf (2-D FFT) on HAMMER against exact enumeration of its 1,716 outcomes.
(b) linear_pmf (1-D FFT) on 7 one-photo places against exact enumeration.
(c) per-set CDFs of KITTI and DIODE against 2,000,000 fresh multinomial draws (Kolmogorov distance; noise level about 1/sqrt(N)).
(d) the full limit P(gain <= x) at x = 0, 5, 12 against 1,000,000 fresh joint draws (z-scores)."""
import math
import time

import numpy as np

from k2_exact import hammer_exact, limit, linear_pmf, ratio_pmf
from k_common import SEVEN, SIX, load


def cdf_at(k0, p, g, t):
    c = np.concatenate([[0.], np.cumsum(p)])/p.sum(); return np.interp(t/g-k0+.5, np.arange(len(c)), c)


def main(argc: int, *argv: str) -> int:
    per = load(); g, LU = 1e-6, 16384; t0 = time.time()
    a, b, c = per['HAMMER']; dl = a-b; hv, hp = hammer_exact(dl, c); k0, p, _ = ratio_pmf(dl, c, g, LU); o = np.argsort(hv); ex = np.cumsum(hp[o])
    mid = (hv[o][:-1]+hv[o][1:])/2; ap = cdf_at(k0, p, g, mid); print(f'(a) HAMMER, FFT vs exact: max |CDF diff| between atoms {np.max(np.abs(ap-ex[:-1])):.2e}; mean {np.sum(hp*hv):.6f} vs {np.sum(p*(k0+np.arange(len(p)))*g)/p.sum():.6f}')
    a, b, c = per['iBims-1']; dl = (a-b)[:7]; v, q = hammer_exact(dl, np.ones(7)); k0, p = linear_pmf(dl, g, 1 << 16); o = np.argsort(v); ex = np.cumsum(q[o]); mid = (v[o][:-1]+v[o][1:])/2; gap = np.min(np.diff(v[o])[np.diff(v[o]) > 1e-12])
    print(f'(b) 7 one-photo places, FFT vs exact: max |CDF diff| between atoms {np.max(np.abs(cdf_at(k0, p, g, mid)-ex[:-1])):.2e} (smallest gap between atoms {gap:.1e}, step {g:.0e})')
    rng = np.random.default_rng(97531); N = 2_000_000
    for s in ('KITTI', 'DIODE'):
        a, b, c = per[s]; dl = a-b; n = len(c); W = rng.multinomial(n, np.full(n, 1/n), N); d = (W@dl)/(W@c); k0, p, _ = ratio_pmf(dl, c, g, LU); ts = np.quantile(d, np.linspace(.001, .999, 999)); emp = np.searchsorted(np.sort(d), ts, side='right')/N
        print(f'(c) {s}: max |FFT CDF - empirical CDF| over 999 quantiles {np.max(np.abs(cdf_at(k0, p, g, ts)-emp)):.2e} (1.36/sqrt(N) = {1.36/math.sqrt(N):.1e}); mean {d.mean():.6f} vs {np.sum(p*(k0+np.arange(len(p)))*g)/p.sum():.6f}')
    N = 1_000_000; R = {}
    for s in SIX: a, b, c = per[s]; n = len(c); W = rng.multinomial(n, np.full(n, 1/n), N).astype(np.float32); den = W@c; R[s] = (W@a/den, W@b/den); del W
    mn = np.mean([R[s][0] for s in SIX], 0); mo = np.mean([R[s][1] for s in SIX], 0); G = 100*(1-mn/mo)
    for x in (0., 5., 12.): P = limit(per, x, g, LU); e = np.mean(G <= x); se = math.sqrt(P*(1-P)/N); print(f'(d) x={x:>4}: limit {100*P:.4f}%  MC {100*e:.4f}%  z {(e-P)/se:+.2f}')
    print(f'seconds {time.time()-t0:.0f}'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
