"""Reviewer E7a_r1 diagnostic (not pre-registered): digits10, is the large Adv driven by the 10 x 64 output layer?

For every final seed 0-9 of the given digits10 configurations, retrain with my reimplementation (bit-identical to the
records, see compare.py) and add rows where the output layer is kept in full in both greedy arms at rho 0.1 and the
hidden layers share the rest of the same budget. Writes results/diag_outfull_digits10.jsonl, prints paired CIs.

Usage: diag_head.py <configs comma list>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rerun import C, Writer, my_configs, my_measure, my_train  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cids = argv[1].split(',')
    w = Writer('diag_outfull_digits10')
    for c in cids:
        cfg = my_configs('digits10')[c]
        for s in range(10):
            D = C.TASKS['digits10'](s)
            m, W0, Sh, Sg = my_train(D, cfg['width'], cfg['lr'], cfg['steps'], s, cfg['wd'])
            rows = my_measure('digits10', c, cfg, s, D, m, W0, Sh, Sg, diag=True)
            for r in rows:
                if r['kind'] == 'net' or r['kind'] == 'diag_outfull' or (r['kind'] == 'comp' and r['rho'] == 0.1
                                                                         and r['alloc'] == 'greedy'):
                    w.write(**r)
            print(c, s, flush=True)
    rows = [json.loads(l) for l in open(w.path) if l.strip()]
    for c in cids:
        dn, do = [], []
        for s in range(10):
            g = {(r['kind'], r['arm']): r['test'] for r in rows if r['cfg'] == c and r['seed'] == s and r['kind'] != 'net'}
            dn.append(100 * (g[('comp', 'seed+kfac-dW')] - g[('comp', 'kfac-W')]))
            do.append(100 * (g[('diag_outfull', 'seed+kfac-dW')] - g[('diag_outfull', 'kfac-W')]))
        a, b = C.paired_ci(dn), C.paired_ci(do)
        print(f"{c}: Adv normal {a['mean']:+.1f} [{a['lo']:+.1f}, {a['hi']:+.1f}] {a['wins']}/{a['n']}; "
              f"output layer full {b['mean']:+.1f} [{b['lo']:+.1f}, {b['hi']:+.1f}] {b['wins']}/{b['n']}")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
