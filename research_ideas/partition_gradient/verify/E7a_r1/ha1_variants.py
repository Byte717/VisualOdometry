"""Reviewer E7a_r1: HA1 Spearman(Adv, R) with the weight-decay sweep replaced by the weights-only decay probe
(biases not decayed; probe_wdweights*.jsonl), all other configurations from the builder's records. Also checks that
the probe-free rows of diag_outfull_digits10.jsonl (comp rows, rho 0.1 greedy) equal the records bit for bit.

Usage: ha1_variants.py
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


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def points(rows, t, cfgs):
    out = {}
    for c in cfgs:
        net = {r['seed']: r for r in rows if r['kind'] == 'net' and r['task'] == t and r['cfg'] == c}
        g = {(r['seed'], r['arm']): r['test'] for r in rows if r['kind'] == 'comp' and r['task'] == t and r['cfg'] == c
             and r['rho'] == 0.1 and r['alloc'] == 'greedy'}
        ok = [s for s in net if not net[s]['diverged']]
        out[c] = (float(np.mean([100 * (g[(s, 'seed+kfac-dW')] - g[(s, 'kfac-W')]) for s in ok])),
                  float(np.mean([net[s]['R'] for s in ok])))
    return out


def main(argc: int, *argv: str) -> int:
    orig = []
    for p in sorted(glob.glob(os.path.join(PG, 'results', 'e7a_runs_*.jsonl'))):
        orig += load(p)
    probe = load(os.path.join(HERE, 'results', 'probe_wdweights.jsonl')) + \
        load(os.path.join(HERE, 'results', 'probe_wdweights_001.jsonl'))
    for r in probe:
        r['cfg'] = r['cfg'].replace('_weightsonly', '')
    n_sup = n_con = 0
    for t in ('digits10', 'planted', 'global'):
        cf = sorted({r['cfg'] for r in orig if r['task'] == t and r['kind'] == 'net'})
        P = points(orig, t, cf)
        Q = dict(P)
        Q.update(points(probe, t, ['wd0.001', 'wd0.01', 'wd0.03']))
        a = C.spearman([P[c][0] for c in cf], [P[c][1] for c in cf])
        b = C.spearman([Q[c][0] for c in cf], [Q[c][1] for c in cf])
        n_sup += b <= -0.5
        n_con += b > 0
        print(f'{t}: records {a:+.3f}; with weights-only decay sweep {b:+.3f}  (wd points: ' +
              ', '.join(f'{c} Adv {Q[c][0]:+.1f} R {Q[c][1]:.3f}' for c in ('wd0.001', 'wd0.01', 'wd0.03')) + ')')
    print('HA1 under weights-only decay:', 'supported' if n_sup >= 2 else ('contradicted' if n_con >= 2 else 'unclear'))
    # diag_outfull_digits10 comp rows vs records
    O = {(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc']): r for r in orig if r['kind'] == 'comp'}
    ON = {(r['task'], r['cfg'], r['seed']): r for r in orig if r['kind'] == 'net'}
    dh = load(os.path.join(HERE, 'results', 'diag_outfull_digits10.jsonl'))
    eq = tot = 0
    for r in dh:
        if r['kind'] == 'comp':
            o = O[(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc'])]
            tot += 1
            eq += (r['test'] == o['test'] and r['val'] == o['val'] and r['ranks'] == o['ranks'])
        elif r['kind'] == 'net':
            o = ON[(r['task'], r['cfg'], r['seed'])]
            tot += 1
            eq += (r['test'] == o['test'] and r['val'] == o['val'] and r['diverged'] == o['diverged'])
    print(f'diag_outfull_digits10: {eq}/{tot} net and greedy rho 0.1 rows identical to the records')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
