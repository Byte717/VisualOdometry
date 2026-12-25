"""Skeptic B04 part 4: precision of the k2 limit at the 1e-6 level.
ratio_pmf2: as k2.ratio_pmf but real FFT (half the memory), U window = cover x sd of U_c (never below the exact support if that is smaller), per-set lattice LU.
Runs: (1) lattice refinement per set (KITTI, DIODE) and Richardson extrapolation; (2) HAMMER through the FFT route instead of exact enumeration;
(3) linear_pmf against exact enumeration on 7 one-photo places, smoothed with a normal of sd .002 (the role the other sets play).
usage: k4_precision.py"""
import math
import time

import numpy as np

from k2_exact import conv, hammer_exact, linear_pmf, split
from k_common import SIX, load

G = 1e-6


def ratio_pmf2(delta, c, LU, cover=24.):
    n = len(c); m = delta.mean(); dt = delta-m; cm = int(c.min()); cp = (c-cm).astype(np.int64); span = n*int(cp.max())+1; LV = 1 << int(math.ceil(math.log2(span)))
    width = min(cover*math.sqrt(n)*dt.std(), 2*n*np.abs(dt).max()*1.01); hU = width/LU
    if LV*LU > 2**25: LV //= 2
    pos = dt/hU; lo = np.floor(pos); f = pos-lo; lo = lo.astype(np.int64); P1 = np.zeros((LU, LV)); np.add.at(P1, (lo % LU, cp % LV), (1-f)/n); np.add.at(P1, ((lo+1) % LU, cp % LV), f/n)
    F = np.fft.rfft2(P1); del P1; F **= n; P = np.fft.irfft2(F, s=(LU, LV)); del F
    iu, iv = np.nonzero(P > 1e-20); w = P[iu, iv]; del P
    iu = np.where(iu >= LU//2, iu-LU, iu); d = (iu*hU+n*m)/(iv+n*cm); fz = (n*cm+LV-n*c.mean())/(math.sqrt(n)*c.std()) if LV < span else float('inf')
    k0 = math.floor(d.min()/G)-1; L = math.floor(d.max()/G)-k0+3; return (k0, split(d/G-k0, w, L)), dict(hU=hU, LV=LV, fold_z=fz)


def lin(delta):
    n = len(delta); L = 1 << int(math.ceil(math.log2(48*math.sqrt(n)*delta.std()/(n*G)+4*np.abs(delta-delta.mean()).max()/(n*G)+16))); return linear_pmf(delta, G, L)


def tail(R, hv, hp):
    k0, p = R; cdf = np.concatenate([[0.], np.cumsum(p)])/p.sum(); return float(hp@(1-np.interp(-hv/G-k0+.5, np.arange(len(cdf)), cdf)))


def main(argc: int, *argv: str) -> int:
    per = load(); t0 = time.time(); D = {s: per[s][0]-per[s][1] for s in SIX}; C = {s: per[s][2] for s in SIX}
    base = None
    for s in ('NYUv2', 'iBims-1', 'DDAD'): q = lin(D[s]); base = q if base is None else conv(base, q)
    hv, hp = hammer_exact(D['HAMMER'], C['HAMMER']); cache = {}
    def ratio(s, LU):
        if (s, LU) not in cache: cache[s, LU] = ratio_pmf2(D[s], C[s], LU)
        return cache[s, LU]
    def P(LK, LD, hammer_fft=False):
        (K, ik), (Dd, idd) = ratio('KITTI', LK), ratio('DIODE', LD); R = conv(conv(base, K), Dd)
        if not hammer_fft: return tail(R, hv, hp), ik, idd
        H, _ = ratio_pmf2(D['HAMMER'], C['HAMMER'], 16384); T = conv(R, H); return tail(T, np.zeros(1), np.ones(1)), ik, idd
    rows = [(8192, 8192), (16384, 16384), (32768, 16384), (65536, 16384), (16384, 32768), (32768, 32768)]
    for LK, LD in rows:
        p, ik, idd = P(LK, LD); print(f'(1) KITTI LU {LK:>6} (hU {ik["hU"]:.1e}), DIODE LU {LD:>6} (hU {idd["hU"]:.1e}, LV {idd["LV"]}, fold z {idd["fold_z"]:.1f}): limit P(gain<=0) = {100*p:.6f}%')
    p, _, _ = P(32768, 32768, True); print(f'(2) HAMMER by FFT (LU 16384) instead of exact enumeration, KITTI/DIODE LU 32768: {100*p:.6f}%')
    dl = D['iBims-1'][:7]; v, q = hammer_exact(dl, np.ones(7)); k0, pm = lin(dl); x = (k0+np.arange(len(pm)))*G; from math import erf
    Phi = lambda z: 0.5*(1+np.vectorize(erf)(z/math.sqrt(2))); ts = np.quantile(v, [.025, .25, .5, .75, .975])
    print('(3) 7 one-photo places, smoothed CDF (sd .002), exact vs FFT: '+', '.join(f'{float(q@Phi((t-v)/.002)):.7f}/{float(pm@Phi((t-x)/.002))/pm.sum():.7f}' for t in ts))
    print(f'seconds {time.time()-t0:.0f}'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
