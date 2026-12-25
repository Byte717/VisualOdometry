"""Skeptic check of B04 (S5, N517): average of five over the largest Depth Pro 2, camera unknown, counting F, without ETH3D.
Question: in the many-draw limit of the bootstrap of e28_without_diode.means (photos=True, places = `own`, every set redrawn on its own,
multinomial(n, 1/n)), is the 2.5% end of the gain above 0 (stored verdict "shown") or not?

Exact decomposition (own derivation, not the finder's code):
  per set s and draw w: A_s = (w.a)/(w.c), B_s = (w.b)/(w.c), with a, b = per-place sums of |e| of the average of five / of depthpro2_h,
  c = photos per place. gain g = 100 (1 - mean_s A_s / mean_s B_s).  g <= q  <=>  sum_s D_s(k) >= 0, D_s(k) = (w.(a - k b))/(w.c), k = 1 - q/100.
  The sets are drawn independently, so P(g <= q) = P(sum of six independent D_s >= 0): the distribution of the sum is the convolution of the
  six per-set distributions, done on one fine grid by FFT.
  - NYUv2, iBims-1, DDAD: one photo per place (c = 1), so D_s is the mean of n independent picks; its law is the n-fold convolution of the
    picks' law: exact up to binning (FFT power).
  - HAMMER (7 places): all 1,716 outcomes of multinomial(7, 1/7) enumerated with their probabilities: exact.
  - KITTI (28) and DIODE (20): Monte Carlo with M draws each; the convolution then uses all M x M pairs (with the exact rest), so the noise
    is far smaller than in plain draws. The script repeats this with R independent seeds to measure that noise.
usage: py.sh limit.py [M_millions=4] [R=3]     writes nothing; prints to screen."""
import itertools
import math
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402

N = 2**24; L = 2.0; H = L/N          # grid: x = i*H for i < N/2, (i-N)*H otherwise; window [-1, 1)


def lin_bin(x, p):
    """Linear binning of points x with masses p onto the circular grid (keeps each mass's mean)."""
    u = x/H; i0 = np.floor(u); f = u-i0; i0 = i0.astype(np.int64) % N
    out = np.bincount(i0, p*(1-f), N)+np.bincount((i0+1) % N, p*f, N); return out


def places(E, ds, own, s, new, old):
    k = ds == s; _, j = np.unique(own[k], return_inverse=True); n = j.max()+1
    a = np.bincount(j, new[k], n); b = np.bincount(j, old[k], n); c = np.bincount(j, None, n).astype(float); return a, b, c


def cf_iid_mean(d):
    """rfft of the law of mean of n picks of d (n = len(d)), c = 1."""
    n = len(d); z = np.fft.rfft(lin_bin(d/n, np.full(n, 1/n))); return z**n


def compositions(n):
    for cut in itertools.combinations(range(n+n-1), n-1):
        prev = -1; out = []
        for x in cut: out.append(x-prev-1); prev = x
        out.append(n+n-1-prev-1); yield out


def cf_exact_small(a, b, c, k):
    n = len(a); W = np.array(list(compositions(n)), float); lf = math.lgamma(n+1)
    p = np.exp(lf-np.sum([[math.lgamma(x+1) for x in w] for w in W], 1)-n*math.log(n)); assert abs(p.sum()-1) < 1e-12
    x = (W@(a-k*b))/(W@c); return np.fft.rfft(lin_bin(x, p))


def cf_mc(a, b, c, k, M, rng):
    n = len(a); acc = np.zeros(N); step = 1_000_000
    for i in range(0, M, step):
        W = rng.multinomial(n, np.full(n, 1/n), min(step, M-i)).astype(float); x = (W@(a-k*b))/(W@c); acc += lin_bin(x, np.full(len(x), 1/M))
    return np.fft.rfft(acc)


def p_le(q, parts, mc_seed, M):
    """P(g <= q) in the limit, with the MC sets drawn from mc_seed."""
    k = 1-q/100; rng = np.random.default_rng(mc_seed); Z = None
    for s, (a, b, c) in parts.items():
        if s in ('NYUv2', 'iBims-1', 'DDAD'): assert (c == 1).all(); z = cf_iid_mean(a-k*b)
        elif s == 'HAMMER': z = cf_exact_small(a, b, c, k)
        else: z = cf_mc(a, b, c, k, M, rng)
        Z = z if Z is None else Z*z
    pm = np.fft.irfft(Z, N); pos = pm[1:N//2].sum()+0.5*pm[0]; return pos, pm.sum(), pm[N//2-1000:N//2+1000].sum()


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); M = int(float(argv[1])*1e6) if argc > 1 else 4_000_000; R = int(argv[2]) if argc > 2 else 3
    E, ds, pl, own, bad = D.read_public(); A = np.abs; five = np.mean([E[m] for m in D.FIVE], 0)
    new, old = A(five), A(E[D.DPH]); S = [s for s in D.SEVEN if s != 'ETH3D']
    parts = {s: places(E, ds, own, s, new, old) for s in S}
    print('sets', {s: len(v[0]) for s, v in parts.items()}, 'grid step', H)
    # (1) the stored single seed, original function, as a check of the inputs
    F = D.means(np.stack([A(E[D.M2]), new, A(E[D.M2+'_withK']), A(np.mean([E[m+'_withK'] for m in D.FIVE], 0)), A(E[D.MA]), old], 1), ds, own, True)
    g0 = D.gain(F, 1, 5, S); print(f'stored seed {D.SEED}: {g0[0]:.2f} [{g0[1]:.2f}, {g0[2]:.2f}]')
    m = D.mean(F, S); g = 100*(1-m[1:, 1]/m[1:, 5]); print(f'   share of the 10,000 stored draws <= 0: {100*np.mean(g <= 0):.3f}%')
    # point value from the place sums (check of the decomposition)
    pt = 100*(1-np.mean([v[0].sum()/v[2].sum() for v in parts.values()])/np.mean([v[1].sum()/v[2].sum() for v in parts.values()])); print(f'   point value from place sums {pt:.4f}')
    # (2) the limit: P(g <= 0), R independent MC seeds for KITTI and DIODE
    res = []
    for r in range(R):
        pos, tot, mid = p_le(0.0, parts, 1000+r, M); res.append(pos); print(f'limit run {r}: P(g <= 0) = {100*pos:.5f}%  (total mass {tot:.12f}; mass within 1000 cells of the wrap point {mid:.2e})  {time.time()-t0:.0f}s', flush=True)
    x = np.array(res); se = x.std(ddof=1)/np.sqrt(R) if R > 1 else float('nan')
    print(f'P(g <= 0) limit: {100*x.mean():.5f}% +- {100*se:.5f}% (s.e. over {R} seeds of {M:,} MC draws for KITTI and DIODE); border 2.5%: {(x.mean()-0.025)/se:+.1f} s.e.')
    print('   -> lower end of the limit interval is ' + ('ABOVE 0 (shown)' if x.mean() < 0.025 else 'AT OR BELOW 0 (not shown)'))
    # (3) the limit 2.5% end itself, by interpolation of P(g <= q) over q
    qs = [-0.10, -0.05, 0.0, 0.05]; ps = [p_le(q, parts, 1000, M)[0] if q != 0.0 else res[0] for q in qs]
    for q, p in zip(qs, ps): print(f'   P(g <= {q:+.2f}) = {100*p:.4f}%')
    lo = float(np.interp(0.025, ps, qs)); print(f'limit lower end (seed 1000 for the MC sets): {lo:+.4f}   -> printed at one decimal: {lo:.1f}')
    print(f'done in {time.time()-t0:.0f} s'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
