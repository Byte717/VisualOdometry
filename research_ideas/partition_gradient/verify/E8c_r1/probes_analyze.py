"""Reviewer E8c round 1: summarise the confound probes of rerun.py (exploratory, not in the SPEC).

Per net: mean over hidden layers 1-4 of c(V) for each probe metric and reference; then per (task, decay) the mean
over non-collapsed nets, and for the W0 vs W0null difference a paired CI (common.paired_ci) with the SPEC's marks.

Usage (from verify/E8c_r1/): probes_analyze.py <rerun file> [...]
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

HID = (1, 2, 3, 4)


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    rows = []
    for p in argv[1:]:
        with open(os.path.join(HERE, p)) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net' and 'error' not in r}
    val = {}
    for r in rows:
        if r['kind'] in ('c', 'probe'):
            val[(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                 r['window'])] = r
    cells = sorted({k[:2] for k in nets}, key=lambda x: (x[0], ['wd0', 'wd0.001', 'wd0.01', 'wd0.03'].index(x[1])))
    specs = [('kfac', 0.01, 'traj30', 'K-FAC (HE12 metric)'),
             ('kfac_centH', 0.01, 'traj30', 'K-FAC, S_h centred'),
             ('kfac_centHG', 0.01, 'traj30', 'K-FAC, S_h and S_g centred'),
             ('kfac_meanH', 0.01, 'traj30', 'K-FAC, S_h = mu mu^T only'),
             ('kfac', 0.01, 'final', 'K-FAC final'),
             ('kfac_centH', 0.01, 'final', 'K-FAC final, S_h centred'),
             ('ef', None, 'final', 'EF'),
             ('ef_centH', None, 'final', 'EF, h centred')]
    refs = ['W0', 'W0null', 'W0_permrows', 'W0_permcols', 'W0_permboth', 'W0_signrows', 'W0_signcols', 'W_trainedother']

    def per_net(t, d, s, met, dl, w, ref):
        v = []
        for l in HID:
            r = val.get((t, d, s, l, met, ref, dl, w))
            if r is None or r['value'] is None:
                return None
            v.append(r['value'])
        return float(np.mean(v))

    out = {}
    for t, d in cells:
        seeds = sorted(s for (tt, dd, s), n in nets.items() if tt == t and dd == d and not n['collapsed'])
        if not seeds:
            continue
        print(f'\n{t} {d}: non-collapsed nets {seeds}')
        print('  ' + 'metric'.ljust(30) + ''.join(r[:14].rjust(15) for r in refs) + '   d(W0-W0null) paired')
        for met, dl, w, lab in specs:
            line = '  ' + lab.ljust(30)
            for ref in refs:
                v = [per_net(t, d, s, met, dl, w, ref) for s in seeds]
                v = [x for x in v if x is not None]
                line += (f'{np.mean(v):+.3f} (n{len(v)})' if v else 'n/a').rjust(15)
                out[(t, d, met, dl, w, ref)] = v
            a = [per_net(t, d, s, met, dl, w, 'W0') for s in seeds]
            b = [per_net(t, d, s, met, dl, w, 'W0null') for s in seeds]
            dd_ = [x - y for x, y in zip(a, b) if x is not None and y is not None]
            if len(dd_) >= 2:
                ci = C.paired_ci(dd_)
                line += f"   {ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] {ci['wins']}/{ci['n']} {mark(ci)}"
            print(line)
        # share of the metric norm of W0 / W0null carried by the mean direction, and mean energy of h
        for ref in ('W0', 'W0null'):
            sh = [val[(t, d, s, l, 'meanshare', ref, 0.01, w)]['value'] for s in seeds for l in HID
                  for w in ('traj30',)]
            print(f'  share of |{ref}|_M^2 (0.01, traj30) carried by mu_h mu_h^T: median {np.median(sh):.3f} '
                  f'[{min(sh):.3f}, {max(sh):.3f}]')
        he = [val[(t, d, s, l, 'h_mean_energy', 'W0', None, 'traj30')]['value'] for s in seeds for l in HID]
        print(f'  |mu_h|^2 / tr S_h (traj30): median {np.median(he):.3f} [{min(he):.3f}, {max(he):.3f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
