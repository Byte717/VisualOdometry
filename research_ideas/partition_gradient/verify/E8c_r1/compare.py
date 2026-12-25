"""Reviewer E8c round 1: compare my rerun records with the builder's (bit for bit or relative difference).

Usage (from verify/E8c_r1/): compare.py <rerun file> [<rerun file> ...]
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def rd(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argc: int, *argv: str) -> int:
    b_nets, b_c = {}, {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for r in rd(os.path.join(ROOT, 'results', name + '.jsonl')):
            if r['kind'] == 'net':
                b_nets[(r['task'], r['decay_id'], r['seed'])] = r
            else:
                b_c[(r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'],
                     r['window'])] = r
    e8a = {}
    for name in ('e8a_sgd_a', 'e8a_sgd_b'):
        for r in rd(os.path.join(ROOT, 'results', name + '.jsonl')):
            if r['kind'] == 'net' and 'error' not in r:
                e8a[(r['task'], r['decay_id'], r['seed'])] = r
    mine = []
    for p in argv[1:]:
        mine += rd(os.path.join(HERE, p))
    nets = [r for r in mine if r['kind'] == 'net']
    errs = [r for r in nets if 'error' in r]
    print('my nets', len(nets), 'errors', len(errs))
    eq_net = 0
    for r in nets:
        if 'error' in r:
            continue
        b = b_nets[(r['task'], r['decay_id'], r['seed'])]
        same = all(r[f] == b[f] for f in ('val', 'test', 'train_acc', 'train_loss')) and r['collapsed'] == b['collapsed']
        same &= r['a_T'] == b['a_T']
        eq_net += same
        if not same:
            print('  net differs', r['task'], r['decay_id'], r['seed'])
    print(f'nets equal to the builder (val, test, train acc, train loss, collapsed, a_T): {eq_net}/{len(nets) - len(errs)}')
    cells = sorted({(r['task'], r['decay_id']) for r in nets})
    print('cells', cells, 'seeds per cell', {c: sorted(r['seed'] for r in nets if (r['task'], r['decay_id']) == c)
                                             for c in cells})
    stats = defaultdict(lambda: [0, 0, 0, 0.0, 0])  # n, bit-equal, both None, max rel, mismatch(None vs value)
    for r in mine:
        if r['kind'] != 'c':
            continue
        k = (r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'], r['window'])
        b = b_c[k]
        coll = b_nets[k[:3]]['collapsed']
        key = (r['metric'], r['window'], 'collapsed' if coll else 'ok')
        st = stats[key]
        st[0] += 1
        if r['value'] is None and b['value'] is None:
            st[2] += 1
            continue
        if (r['value'] is None) != (b['value'] is None):
            st[4] += 1
            continue
        if r['value'] == b['value']:
            st[1] += 1
        rel = abs(r['value'] - b['value']) / max(abs(b['value']), 1e-300)
        st[3] = max(st[3], rel)
        if r['metric'] == 'kfac_e8apath' and r['reference'] == 'W0':
            st.append(r['value'] == e8a[k[:3]]['c'][k[3]])
    print('\nper (metric, window, collapsed): n, bit-equal, both undefined, max relative difference, '
          'defined/undefined disagreements')
    for k in sorted(stats, key=str):
        st = stats[k]
        extra = f', equal to E8a c_l {sum(st[5:])}/{len(st[5:])}' if len(st) > 5 else ''
        print(f'  {k}: n {st[0]}, bit-equal {st[1]}, both undefined {st[2]}, max rel {st[3]:.2e}, '
              f'disagree {st[4]}{extra}')
    # value differences for the defined non-collapsed hidden rows, by metric: worst absolute difference in c
    worst = defaultdict(float)
    for r in mine:
        if r['kind'] != 'c' or r['value'] is None:
            continue
        k = (r['task'], r['decay_id'], r['seed'], r['layer'], r['metric'], r['reference'], r['delta'], r['window'])
        b = b_c[k]
        if b['value'] is None or b_nets[k[:3]]['collapsed']:
            continue
        worst[r['metric']] = max(worst[r['metric']], abs(r['value'] - b['value']))
    print('worst absolute difference in c, non-collapsed nets:', {k: f'{v:.2e}' for k, v in worst.items()})
    gc = [r for r in mine if r['kind'] == 'gradcheck']
    fdv = [r['worst_rel_fd'] for r in gc if r.get('worst_rel_fd') is not None]
    print('gradcheck nets', len(gc), 'worst rel autograd', max(r['worst_rel_autograd'] for r in gc),
          'finite difference: done', sum(r.get('fd_done', 0) for r in gc), 'skipped', sum(r.get('fd_skipped', 0) for r in gc),
          'worst rel', max(fdv) if fdv else None)
    td = [r for r in mine if r['kind'] == 'tf_draws']
    for r in td:
        print('  tf draws', r['task'], r['decay_id'], r['seed'], 'share of drawn labels equal to the true label per draw',
              [round(x, 4) for x in r['share_equal_true']], 'mean p(true)', round(r['mean_p_true'], 6))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
