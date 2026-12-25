"""Skeptic check of B04 (S5, average of five over the largest Depth Pro 2, camera unknown, counting F, without ETH3D).
Own code, not D.means: per-photo e from errors_44runs.npz (via e28_without_diode.read_public, loader only), places = `own`
(npz place: every photo of NYUv2, DDAD and iBims-1 is its own place, as S5 'Intervals' discloses).
gain <= t  <=>  sum_s [a_s - (1 - t/100) b_s] >= 0, a_s/b_s = per-set mean |e| of five / DPH in a draw (sets equal).
Big sets (one photo per place): the per-set term is a mean of n iid draws -> exact pmf by FFT on a fine grid.
Small sets (KITTI, DIODE, HAMMER: ratio of place sums) by Monte Carlo; P = E_small[ P_big(sum >= -small) ] (conditional MC).
(1) reproduce the stored seed with own code; (2) P(gain <= 0) in the many-draw limit with its s.e.; (3) lower end by root finding.
usage: py.sh exact_limit.py [millions of small-set draws, default 10] [seed; if given, t = 0 only]"""
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402

SETS = ['NYUv2', 'KITTI', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']   # without ETH3D
BIG, SMALL = ['NYUv2', 'iBims-1', 'DDAD'], ['KITTI', 'DIODE', 'HAMMER']
L = 2**21


def setup(E, ds, own):
    five = np.abs(np.mean([E[m] for m in D.FIVE], 0)); dph = np.abs(E[D.DPH]); out = {}
    for s in SETS:
        k = ds == s; _, j = np.unique(own[k], return_inverse=True); n = j.max()+1
        out[s] = dict(n=n, A=np.bincount(j, five[k], n), B=np.bincount(j, dph[k], n), c=np.bincount(j, minlength=n).astype(float))
    return out


def stored_seed(S):
    """own reimplementation of D.means(photos=True) at the stored seed: should give 11.86 [0.24, 22.79]."""
    a, b = [], []
    for s in SETS:
        i = D.SEVEN.index(s); x = S[s]; W = np.vstack([np.ones(x['n']), np.random.default_rng([D.SEED, i]).multinomial(x['n'], np.full(x['n'], 1/x['n']), D.DRAWS)])
        a.append(W@x['A']/(W@x['c'])); b.append(W@x['B']/(W@x['c']))
    g = 100*(1-np.mean(a, 0)/np.mean(b, 0)); return g[0], np.percentile(g[1:], 2.5), np.percentile(g[1:], 97.5), np.mean(g[1:] <= 0)


def big_survival(S, r):
    """pmf of sum over big sets of d_s = mean over n draws of (A - r B), centered; returns grid x and P(sum >= x)."""
    terms = {s: (S[s]['A']-r*S[s]['B'])/S[s]['n'] for s in BIG}     # c = 1 for these sets
    mu = sum(v.sum() for v in terms.values()); sd = np.sqrt(sum(S[s]['n']*v.var() for s, v in terms.items())); h = 40*sd/L; F = np.ones(L, complex)
    for s, v in terms.items():
        u = (v-v.mean())/h; f = np.floor(u); w = u-f; p = np.zeros(L); np.add.at(p, f.astype(np.int64) % L, (1-w)/len(v)); np.add.at(p, (f.astype(np.int64)+1) % L, w/len(v))
        F *= np.fft.fft(p)**S[s]['n']
    q = np.real(np.fft.ifft(F)); q = np.roll(q, L//2); x = (np.arange(L)-L//2)*h+mu    # value of the big sum on the grid
    surv = np.cumsum(q[::-1])[::-1]; return x, surv, h, q.sum(), q.min()


def p_le(S, t, m, seed, chunk=500_000):
    """chunked: sum and sum of squares of P_big(sum >= -small) over m small-set draws."""
    r = 1-t/100; x, surv, h, mass, qmin = big_survival(S, r); rng = np.random.default_rng(seed); s1 = s2 = 0.0
    for _ in range(m//chunk):
        tot = np.zeros(chunk)
        for s in SMALL:
            z = S[s]; idx = rng.integers(0, z['n'], (chunk, z['n'])); tot += (z['A']-r*z['B'])[idx].sum(1)/z['c'][idx].sum(1)
        v = np.interp(-tot, x, surv, left=1.0, right=0.0); s1 += v.sum(); s2 += (v*v).sum()
    n = (m//chunk)*chunk; p = s1/n; return p, np.sqrt((s2/n-p*p)/n), h, mass, qmin


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); m = int(float(argv[1])*1e6) if argc > 1 else 10_000_000
    E, ds, blk, own, bad = D.read_public(); S = setup(E, ds, own)
    g0, lo, hi, sh = stored_seed(S); print(f'(1) own code, stored seed {D.SEED}, 10,000 draws: {g0:.2f} [{lo:.2f}, {hi:.2f}]; share <= 0 {100*sh:.3f}%   (stored line: 11.9 [0.2, 22.8])')
    p, se, h, mass, qmin = p_le(S, 0.0, m, int(argv[2]) if argc > 2 else 7); print(f'(2) many-draw limit, P(gain <= 0) = {100*p:.4f}% (MC s.e. {100*se:.4f}%; {m:,} small-set draws; grid {h:.2e}, pmf mass {mass:.12f}, min {qmin:.1e}); (p-2.5%)/s.e. = {(p-.025)/se:+.1f}')
    for t in ((-0.03, 0.03) if argc < 3 else ()): pt, st, *_ = p_le(S, t, m//4, 11); print(f'    P(gain <= {t:+.2f}) = {100*pt:.4f}% (s.e. {100*st:.4f}%)')
    print(f'done in {time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
