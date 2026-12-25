"""Reviewer E7a_r1: summarise the weight-decay probe (decay on weights only, biases not decayed) next to the
builder's records (decay on all parameters). Adv = seed+kfac-dW greedy - kfac-W greedy at rho 0.1, test, points.

Usage: probe_summary.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def summarise(rows, t, cfg):
    net = {r['seed']: r for r in rows if r['kind'] == 'net' and r['task'] == t and r['cfg'] == cfg}
    g = {(r['seed'], r['arm']): r['test'] for r in rows if r['kind'] == 'comp' and r['task'] == t and r['cfg'] == cfg
         and r['rho'] == 0.1 and r['alloc'] == 'greedy'}
    ok = [s for s in sorted(net) if not net[s]['diverged']]
    d = [100 * (g[(s, 'seed+kfac-dW')] - g[(s, 'kfac-W')]) for s in ok]
    ci = C.paired_ci(d)
    thr = (0.1 if t == 'digits10' else 0.5) + 0.1
    col = sum(1 for s in ok if net[s]['test'] < thr)
    return (f"full {np.mean([net[s]['test'] for s in ok]):.3f}, R {np.mean([net[s]['R'] for s in ok]):.3g}, "
            f"kfac-W {np.mean([g[(s, 'kfac-W')] for s in ok]):.3f}, seed+kfac-dW {np.mean([g[(s, 'seed+kfac-dW')] for s in ok]):.3f}, "
            f"Adv {ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']} {mark(ci)}, "
            f"diverged {len(net) - len(ok)}, collapsed {col}")


def main(argc: int, *argv: str) -> int:
    orig = []
    for p in sorted(glob.glob(os.path.join(PG, 'results', 'e7a_runs_*.jsonl'))):
        orig += [json.loads(l) for l in open(p) if l.strip()]
    probe = [json.loads(l) for l in open(os.path.join(HERE, 'results', 'probe_wdweights.jsonl')) if l.strip()]
    for t in ('digits10', 'planted', 'global'):
        for wd in ('0.01', '0.03'):
            print(f'{t} wd {wd}')
            print(f'  records (decay on all parameters): {summarise(orig, t, "wd" + wd)}')
            print(f'  probe (decay on weights only):     {summarise(probe, t, "wd" + wd + "_weightsonly")}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
