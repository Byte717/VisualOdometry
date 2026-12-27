"""S6: PS spectra (sigma_i^2 of D P^1/2, N) for arbitrary block pairs (e.g. period-3 cycles (1,4),(2,5),(3,6)), in48,
I3-aligned b -> a, eps 1e-4: the same item maths as alloc.item_spectrum(metric='ps'). Usage: s6_pairspec.py a b"""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403


def main(argc, *argv):
    a, b = int(argv[1]), int(argv[2])
    t0 = time.time()
    sd = load_sd()
    Pa, Pb = bparams(sd, a), bparams(sd, b)
    del sd
    al = T.compute_alignment(Pa, Pb, H)
    Pb = T.aligned_params(Pb, al, H)
    res = dict(pair=f'{a}-{b}', items={})
    for m in MATS:
        st = load_stats('in')
        Ca, _ = block_C(st, a, None, (m,))
        Cb, _ = block_C(st, b, al, (m,))
        del st
        Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
        N = 0.5 * (jerr(Wa, Ca[m]) + jerr(Wb, Cb[m]))
        P, Ph = ps_metric_lean(Ca[m], Cb[m])
        del Ca, Cb, P
        s2 = (torch.linalg.svdvals((Wa - Wb) @ Ph) ** 2).numpy()
        o, i = SHAPES[m]
        res['items'][m] = dict(out=o, inp=i, N=N, sigma2=np.sort(s2)[::-1].tolist())
        print(f'{a}-{b} {m}: rho0 {s2.sum() / N:.5f}  {time.time() - t0:.1f}s rss {rss_gb():.2f}', flush=True)
    dump(f'{OUT}/s6_spec_{a}-{b}.json', res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
