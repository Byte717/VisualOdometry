"""Skeptic check of B04, part 4: the same limit without any grid. Conditional (Rao-Blackwell) estimator:
P(D >= 0) = E[ P_HAMMER(d_H >= -(sum of the other five d_s)) ], with the HAMMER law exact (1,716 outcomes) and the other five sets
drawn jointly (fresh seed). Unbiased, no binning; s.e. = sd of the conditional probability / sqrt(N).
Also prints the plain joint-draw share and the 2.5% point of g from the same draws (HAMMER drawn from its exact law).
usage: python s3_rb.py <errors_44runs.npz> [N] [seed]"""
import time

import numpy as np

from s1_seeds import SEVEN, load
from s2_limit import hammer_exact, sample


def main(argc: int, *argv: str) -> int:
    per = load(argv[1]); N = int(argv[2]) if argc > 2 else 2_000_000; seed = int(argv[3]) if argc > 3 else 1357; six = [s for s in SEVEN if s != 'ETH3D']; t0 = time.time()
    hv, hw = hammer_exact(*per['HAMMER']); o = np.argsort(hv); hv, hw = hv[o], hw[o]; tail_ge = np.concatenate([np.cumsum(hw[::-1])[::-1], [0.0]])   # P(d_H >= hv[i])
    rng = np.random.default_rng(np.random.SeedSequence(seed)); B = 100_000; cond, joint, gl = [], [], []
    Hn, Ho, Hc = per['HAMMER']
    for a in range(0, N, B):
        b = min(B, N - a); rest = np.zeros(b); A = np.zeros(b); Bo = np.zeros(b)
        for s in six:
            if s == 'HAMMER': continue
            Sn, So, c = per[s]; n = len(c); idx = rng.integers(0, n, size=(b, n), dtype=np.int32) if n <= 200 else None
            if idx is None:
                tn, to, tc = [], [], []
                for q in range(0, b, 4000):
                    j = rng.integers(0, n, size=(min(4000, b - q), n), dtype=np.int32); tn.append(Sn[j].sum(1)); to.append(So[j].sum(1)); tc.append(c[j].sum(1))
                tn, to, tc = map(np.concatenate, (tn, to, tc))
            else:
                tn, to, tc = Sn[idx].sum(1), So[idx].sum(1), c[idx].sum(1)
            rest += (tn - to) / tc; A += tn / tc; Bo += to / tc
        cond.append(tail_ge[np.searchsorted(hv, -rest, side='left')])
        jh = rng.integers(0, len(Hc), size=(b, len(Hc)), dtype=np.int32); hn, ho, hc = Hn[jh].sum(1) / Hc[jh].sum(1), Ho[jh].sum(1) / Hc[jh].sum(1), None
        joint.append(rest + hn - ho >= 0); gl.append(100 * (1 - (A + hn) / (Bo + ho)))
        print(f'{a+b:,} draws, {time.time()-t0:.0f} s', flush=True)
    cond, joint, gl = map(np.concatenate, (cond, joint, gl)); se = cond.std(ddof=1) / np.sqrt(len(cond))
    print(f'conditional estimator, {len(cond):,} draws: P(g <= 0) = {100*cond.mean():.4f}% (s.e. {100*se:.4f}%); distance from 2.5%: {(cond.mean()-.025)/se:+.1f} s.e.')
    print(f'plain joint draws (same draws, HAMMER drawn too): share g <= 0 {100*joint.mean():.4f}% (s.e. {100*np.sqrt(.025*.975/len(joint)):.4f}%); 2.5% point of g {np.percentile(gl, 2.5):.4f}; check: share g<=0 again {100*np.mean(gl <= 0):.4f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
