"""Like limit.py, but the exact parts (NYUv2, iBims-1, DDAD by FFT power, HAMMER by enumeration) are computed once and only the
Monte Carlo parts (KITTI, DIODE) are redrawn, R times with independent seeds, to measure the remaining noise of P(g <= 0) in the limit.
Optional third argument: log2 of the grid size (default 24) to check that the binning does not matter.
usage: py.sh limit2.py [M_millions=2] [R=8] [log2N=24]     writes nothing."""
import sys
import time

import numpy as np

import limit as LM


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); M = int(float(argv[1])*1e6) if argc > 1 else 2_000_000; R = int(argv[2]) if argc > 2 else 8
    if argc > 3: LM.N = 2**int(argv[3]); LM.H = LM.L/LM.N
    D = LM.D; E, ds, pl, own, bad = D.read_public(); A = np.abs; new, old = A(np.mean([E[m] for m in D.FIVE], 0)), A(E[D.DPH]); S = [s for s in D.SEVEN if s != 'ETH3D']
    parts = {s: LM.places(E, ds, own, s, new, old) for s in S}; k = 1.0
    X = None
    for s in ('NYUv2', 'iBims-1', 'DDAD'): a, b, c = parts[s]; z = LM.cf_iid_mean(a-k*b); X = z if X is None else X*z
    a, b, c = parts['HAMMER']; X = X*LM.cf_exact_small(a, b, c, k)
    res = []
    for r in range(R):
        rng = np.random.default_rng(5000+r); Z = X.copy()
        for s in ('KITTI', 'DIODE'): a, b, c = parts[s]; Z *= LM.cf_mc(a, b, c, k, M, rng)
        pm = np.fft.irfft(Z, LM.N); p = pm[1:LM.N//2].sum()+0.5*pm[0]; res.append(p); print(f'run {r}: P(g <= 0) = {100*p:.5f}%  {time.time()-t0:.0f}s', flush=True)
    x = np.array(res); se = x.std(ddof=1)/np.sqrt(R)
    print(f'grid 2^{int(np.log2(LM.N))}, step {LM.H:.2e}; M = {M:,} per MC set; R = {R}: P(g <= 0) = {100*x.mean():.5f}% +- {100*se:.5f}%; (P - 2.5%)/s.e. = {(x.mean()-0.025)/se:+.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
