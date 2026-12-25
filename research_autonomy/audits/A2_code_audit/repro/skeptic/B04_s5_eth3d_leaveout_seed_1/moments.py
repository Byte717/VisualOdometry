"""Moments check of limit.py at q = 0: mean and variance of the sum of the six D_s from the FFT pmf against direct values
(exact for NYUv2, iBims-1, DDAD and HAMMER; from the same MC draws for KITTI and DIODE).
usage: py.sh moments.py     writes nothing."""
import math

import numpy as np

import limit as LM


def main(argc: int, *argv: str) -> int:
    D = LM.D; E, ds, pl, own, bad = D.read_public(); A = np.abs; new, old = A(np.mean([E[m] for m in D.FIVE], 0)), A(E[D.DPH]); S = [s for s in D.SEVEN if s != 'ETH3D']
    parts = {s: LM.places(E, ds, own, s, new, old) for s in S}; mu = var = 0.0; Z = None; rng = np.random.default_rng(9); M = 2_000_000
    for s, (a, b, c) in parts.items():
        d = a-b
        if s in ('NYUv2', 'iBims-1', 'DDAD'): m, v = d.mean(), d.var()/len(d); z = LM.cf_iid_mean(d)
        elif s == 'HAMMER':
            n = len(a); W = np.array(list(LM.compositions(n)), float); p = np.exp(math.lgamma(n+1)-np.sum([[math.lgamma(x+1) for x in w] for w in W], 1)-n*math.log(n)); x = (W@d)/(W@c); m = p@x; v = p@(x-m)**2; z = np.fft.rfft(LM.lin_bin(x, p))
        else:
            W = rng.multinomial(len(a), np.full(len(a), 1/len(a)), M).astype(float); x = (W@d)/(W@c); m, v = x.mean(), x.var(); z = np.fft.rfft(LM.lin_bin(x, np.full(M, 1/M)))
        mu += m; var += v; Z = z if Z is None else Z*z; print(f'{s:8s} mean {m:+.6f} sd {np.sqrt(v):.6f}')
    pm = np.fft.irfft(Z, LM.N); i = np.arange(LM.N); x = np.where(i < LM.N//2, i, i-LM.N)*LM.H; fm = pm@x; fv = pm@(x-fm)**2
    print(f'sum: direct mean {mu:+.7f} sd {np.sqrt(var):.7f} | FFT pmf mean {fm:+.7f} sd {np.sqrt(fv):.7f}; P(sum >= 0) {100*(pm[1:LM.N//2].sum()+.5*pm[0]):.5f}%; normal approx {100*0.5*math.erfc(-mu/np.sqrt(var)/math.sqrt(2)):.4f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
