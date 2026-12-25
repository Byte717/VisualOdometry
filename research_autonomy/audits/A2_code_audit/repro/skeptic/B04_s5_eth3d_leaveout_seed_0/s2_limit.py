"""Skeptic check of B04, part 3: the many-draw limit of the verdict, by convolution instead of joint draws.
Same quantity as s1_seeds.py (average of five over depthpro2_h, camera unknown, counting F, ETH3D left out).
g = 100 (1 - A/B), A = mean over sets of new_s, B = mean over sets of old_s, so g <= 0  <=>  D = sum_s (new_s - old_s) >= 0,
and new_s - old_s = W_s.(Sn_s - So_s) / W_s.c_s depends only on the draw of set s; the sets are drawn independently.
So P(g <= 0) under the bootstrap = P(sum of six independent terms >= 0). The lower end of the 95% interval lies above 0 in the
limit of many draws iff this probability is below 2.5%.
HAMMER (7 places) is enumerated exactly (1,716 outcomes with multinomial weights); the other five sets are sampled (R independent
replicates), binned on a grid of step H (nearest centre) and convolved by FFT. The spread over replicates gives the Monte Carlo s.e.
usage: python s2_limit.py <errors_44runs.npz> [M_small M_large R]"""
import itertools
import math
import time

import numpy as np

from s1_seeds import SEVEN, load

H = 1e-5


def hammer_exact(Sn, So, c):
    n = len(c); vals, w = [], []
    for combo in itertools.combinations_with_replacement(range(n), n):
        k = np.bincount(combo, minlength=n); vals.append((k @ (Sn - So)) / (k @ c))
        w.append(math.factorial(n) / np.prod([math.factorial(x) for x in k]) / n**n)
    return np.array(vals), np.array(w)


def sample(Sn, So, c, M, rng, chunk):
    n = len(c); out = []
    for a in range(0, M, chunk):
        idx = rng.integers(0, n, size=(min(chunk, M - a), n), dtype=np.int32); out.append((Sn - So)[idx].sum(1) / c[idx].sum(1))
    return np.concatenate(out)


def pmf(vals, w=None):
    i = np.rint(vals / H).astype(np.int64); lo = i.min(); p = np.bincount(i - lo, weights=w, minlength=1).astype(float); return lo, p / p.sum()


def conv(parts):
    lo = sum(p[0] for p in parts); L = sum(len(p[1]) for p in parts); N = 1 << int(np.ceil(np.log2(L)))
    F = np.ones(N // 2 + 1, complex)
    for _, p in parts: F *= np.fft.rfft(p, N)
    q = np.fft.irfft(F, N)[:L]; return lo, np.clip(q, 0, None) / np.clip(q, 0, None).sum()


def tail(lo, q):
    """P(D >= 0) with half the mass of the bin at 0."""
    k = -lo; return q[k + 1:].sum() + .5 * q[k] if 0 <= k < len(q) else float(k < 0)


def main(argc: int, *argv: str) -> int:
    per = load(argv[1]); six = [s for s in SEVEN if s != 'ETH3D']; Ms, Ml, R = (int(x) for x in argv[2:5]) if argc > 2 else (2_000_000, 500_000, 4)
    t0 = time.time(); hv, hw = hammer_exact(*per['HAMMER']); print(f'HAMMER exact: {len(hv)} outcomes, weights sum {hw.sum():.12f}; mean {hw @ hv:.6f}, sd {np.sqrt(hw @ hv**2 - (hw @ hv)**2):.6f}')
    ham = pmf(hv, hw); rng = np.random.default_rng(np.random.SeedSequence(424242)); reps = []; pooled = {s: [] for s in six if s != 'HAMMER'}
    for r in range(R):
        parts = [ham]
        for s in six:
            if s == 'HAMMER': continue
            n = len(per[s][2]); v = sample(*per[s], Ml if n > 200 else Ms, rng, max(1, 4_000_000 // n)); pooled[s].append(v); parts.append(pmf(v))
            if r == 0: print(f'   {s}: {n} places, {len(v):,} draws per replicate, mean {v.mean():.6f}, sd {v.std():.6f}')
        reps.append(tail(*conv(parts))); print(f'replicate {r}: P(g <= 0) = {100*reps[-1]:.4f}%   ({time.time()-t0:.0f} s)', flush=True)
    full = tail(*conv([ham] + [pmf(np.concatenate(pooled[s])) for s in six if s != 'HAMMER'])); reps = np.array(reps); se = reps.std(ddof=1) / np.sqrt(R)
    print(f'all replicates together: P(g <= 0) = {100*full:.4f}%; s.e. from the spread of replicates about {100*se:.4f}%; distance from 2.5%: {(full-.025)/se:+.1f} s.e.')
    print(f'limit verdict: lower end {"below 0 -> not shown" if full > .025 else "above 0 -> shown"}')
    # control: the same convolution against plain joint draws, same samples paired by index (one replicate)
    k = min(len(pooled[s][0]) for s in pooled); jd = sum(pooled[s][0][:k] for s in pooled) + rng.choice(hv, size=k, p=hw)
    print(f'control, {k:,} joint draws built from replicate 0: share D >= 0 {100*np.mean(jd >= 0):.4f}% (s.e. {100*np.sqrt(.025*.975/k):.4f}%)')
    print(f'seconds {time.time()-t0:.0f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
