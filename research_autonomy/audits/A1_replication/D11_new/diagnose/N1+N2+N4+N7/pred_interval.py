"""Diagnose M40.4 / M251.6 / M251.7: 95% prediction interval for c_place of one further benchmark.
Inputs: the replicator's seven per-set c_place (cut, unknown camera, Table 4 places) from
recompute/N2_51_53_S1_S2/lines_out.json, and the seven printed by the source run (S1/run.out.txt)."""
import json, sys
import numpy as np
from scipy import stats


def pi(x):
    x = np.asarray(x, float); k = len(x); t = stats.t.ppf(.975, k - 1)
    raw = (x.mean() - t * x.std(ddof=1) * np.sqrt(1 + 1 / k), x.mean() + t * x.std(ddof=1) * np.sqrt(1 + 1 / k))
    z = np.arctanh(x); h = t * z.std(ddof=1) * np.sqrt(1 + 1 / k)
    return dict(mean=x.mean(), raw_t=raw, fisher_z=(np.tanh(z.mean() - h), np.tanh(z.mean() + h)))


def main(argc: int, *argv: str) -> int:
    sets = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
    d = json.load(open(argv[1]))
    out = {}
    for cond in ('cutU/t4', 'wholeU/t4'):
        x = [d[cond][s]['point']['c_place'] for s in sets]
        out[cond] = dict(values=x, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in pi(x).items()})
    src_cut = [.772, .686, .198, .730, .495, .141, .767]   # S1/run.out.txt line 11
    out['source_printed_cut'] = dict(values=src_cut, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in pi(src_cut).items()})
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
