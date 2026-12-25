"""Skeptic B04 part 2: the infinite-draw limit without Monte Carlo noise.
g <= x  <=>  D(x) = sum over the six sets of (w.a - (1 - x/100) w.b)/(w.c) >= 0, the sets drawn independently, w ~ Multinomial(n, 1/n).
HAMMER (7 places): exact, 1,716 outcomes. NYUv2, iBims-1, DDAD (one photo per place): d = mean of n iid draws, exact pmf by FFT power on a lattice.
KITTI, DIODE (ratio of sums): exact joint pmf of (sum w*delta on a lattice, sum w*c exactly) by 2-D FFT power, then mapped to d = U/V.
Lattice rounding is mean-preserving (linear split); its only effect is a tiny added variance, checked by halving the lattice steps.
usage: k2_exact.py x [g_step] [LU]     -> prints P(g <= x) in the limit"""
import itertools
import math
import sys
import time

import numpy as np

from k_common import SIX, load


def split(pos, mass, L):
    """Linear split of masses at real lattice positions onto L cells (circular)."""
    lo = np.floor(pos); f = pos-lo; lo = lo.astype(np.int64); out = np.zeros(L); np.add.at(out, lo % L, mass*(1-f)); np.add.at(out, (lo+1) % L, mass*f); return out


def hammer_exact(delta, c):
    n = len(c); atoms, prob = [], []
    for comb in itertools.combinations_with_replacement(range(n), n):
        w = np.bincount(comb, minlength=n); prob.append(math.factorial(n)/np.prod([math.factorial(int(k)) for k in w])/n**n); atoms.append(w@delta/(w@c))
    return np.array(atoms), np.array(prob)


def linear_pmf(delta, g, L):
    """pmf of mean of n iid draws of delta on the global grid: returns (k0, p) with value (k0 + i)*g."""
    n = len(delta); mu = delta.mean(); P1 = split((delta-mu)/(n*g), np.full(n, 1/n), L); Pn = np.fft.ifft(np.fft.fft(P1)**n).real; Pn = np.fft.fftshift(Pn)   # index i -> (i - L/2)
    sh = mu/g; k = math.floor(sh); f = sh-k; q = np.concatenate([Pn, [0.]]); q = q*(1-f)+np.concatenate([[0.], Pn])*f   # shift by fractional f
    return k-L//2, np.clip(q, 0, None)


def ratio_pmf(delta, c, g, LU):
    n = len(c); m = delta.mean(); dt = delta-m; cm = int(c.min()); cp = (c-cm).astype(np.int64); span = n*int(cp.max())+1; LV = 1 << int(math.ceil(math.log2(span)))
    if LV*LU > 2**24: LV = 1 << int(math.floor(math.log2(span)))   # fold the far V tail (checked below)
    hU = 40*math.sqrt(n)*dt.std()/LU; pos = dt/hU; lo = np.floor(pos); f = pos-lo; lo = lo.astype(np.int64)
    P1 = np.zeros((LU, LV)); np.add.at(P1, (lo % LU, cp % LV), (1-f)/n); np.add.at(P1, ((lo+1) % LU, cp % LV), f/n)
    F = np.fft.fft2(P1); del P1; F **= n; P = np.fft.ifft2(F).real; del F
    iu, iv = np.nonzero(P > 1e-20); w = P[iu, iv]; lost = 1-w.sum(); del P
    iu = np.where(iu >= LU//2, iu-LU, iu); U = iu*hU+n*m; V = iv+n*cm; d = U/V
    vmean = n*c.mean(); vsd = math.sqrt(n)*c.std(); fold_z = (n*cm+LV-vmean)/vsd if LV < span else float('inf')
    k0 = math.floor(d.min()/g)-1; L = math.floor(d.max()/g)-k0+3; p = split(d/g-k0, w, L)
    return k0, p, dict(hU=hU, LV=LV, lost=lost, fold_z=fold_z, noise_sd=math.sqrt(n)*hU/2/(n*cm))


def conv(A, B):
    (ka, a), (kb, b) = A, B; L = len(a)+len(b)-1; N = 1 << int(math.ceil(math.log2(L))); r = np.fft.irfft(np.fft.rfft(a, N)*np.fft.rfft(b, N), N)[:L]; return ka+kb, np.clip(r, 0, None)


def limit(per, x, g, LU, info=False):
    k = 1-x/100; parts = []; notes = []
    for s in SIX:
        a, b, c = per[s]; delta = a-k*b
        if s == 'HAMMER': hv, hp = hammer_exact(delta, c); continue
        if (c == 1).all(): n = len(c); L = 1 << int(math.ceil(math.log2(80*math.sqrt(n)*delta.std()/(n*g)/math.sqrt(n)*math.sqrt(n)+4*np.abs(delta-delta.mean()).max()/(n*g)+16))); parts.append(linear_pmf(delta, g, L)); notes.append(f'{s} L={L}')
        else: k0, p, d = ratio_pmf(delta, c, g, LU); parts.append((k0, p)); notes.append(f"{s} hU={d['hU']:.2e} LV={d['LV']} lost={d['lost']:.1e} fold_z={d['fold_z']:.1f} roundsd<={d['noise_sd']:.1e}")
    R = parts[0]
    for q in parts[1:]: R = conv(R, q)
    k0, p = R; tot = p.sum(); cdf = np.concatenate([[0.], np.cumsum(p)])/tot   # cell i covers [(k0+i-.5)g, (k0+i+.5)g]
    t = -hv/g-k0+.5; F = np.interp(t, np.arange(len(cdf)), cdf)        # P(Rest < -h), mass uniform within cells
    P = float(hp@(1-F)); return (P, notes, tot, hp.sum()) if info else P


def main(argc: int, *argv: str) -> int:
    per = load(); x = float(argv[1]) if argc > 1 else 0.; g = float(argv[2]) if argc > 2 else 2e-6; LU = int(argv[3]) if argc > 3 else 8192; t0 = time.time()
    P, notes, tot, hs = limit(per, x, g, LU, True)
    print(f'x={x:+.3f} g={g:.0e} LU={LU}: limit P(gain <= x) = {100*P:.6f}%   [rest mass {tot:.12f}, HAMMER mass {hs:.12f}; {time.time()-t0:.0f} s]'); print('   '+'; '.join(notes)); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
