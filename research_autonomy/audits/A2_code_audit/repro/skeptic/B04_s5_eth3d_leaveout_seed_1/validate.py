"""Check of the FFT decomposition in limit.py against plain draws of the original e28_without_diode.means (10 seeds x 10,000, pooled):
P(g <= q) for q where plain draws can tell differences (s.e. about .15 points), and the grid 2^23 instead of 2^24 at q = 0.
usage: py.sh validate.py     writes nothing."""
import time

import numpy as np

import limit as LM


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); D = LM.D; E, ds, pl, own, bad = D.read_public(); A = np.abs; new, old = A(np.mean([E[m] for m in D.FIVE], 0)), A(E[D.DPH]); S = [s for s in D.SEVEN if s != 'ETH3D']
    X = np.stack([new, old], 1); g = []
    for sd in range(20261223, 20261233):
        D.SEED = sd; m = D.mean(D.means(X, ds, own, True), S); g.append(100*(1-m[1:, 0]/m[1:, 1]))
    D.SEED = 20261223; g = np.concatenate(g); parts = {s: LM.places(E, ds, own, s, new, old) for s in S}
    for q in (2.0, 6.0, 11.86, 18.0, 22.8):
        p = LM.p_le(q, parts, 77, 1_000_000)[0]; e = np.mean(g <= q); se = np.sqrt(e*(1-e)/len(g)); print(f'q {q:6.2f}: FFT limit {100*p:7.3f}% | plain 100,000 draws {100*e:7.3f}% (s.e. {100*se:.3f}) | diff {(p-e)/se:+.1f} s.e.', flush=True)
    LM.N = 2**23; LM.H = LM.L/LM.N; p = LM.p_le(0.0, parts, 5000, 2_000_000)[0]; print(f'grid 2^23, MC seed 5000 (as run 0 of limit2.py on 2^24): P(g <= 0) = {100*p:.5f}%')
    print(f'done in {time.time()-t0:.0f} s'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
