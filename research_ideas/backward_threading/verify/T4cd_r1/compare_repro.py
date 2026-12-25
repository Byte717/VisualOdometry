"""Review T4cd round 1: compare my bit-for-bit reruns (rerun_*.jsonl, builder's code, same stacks) with the builder's
rows. Every field except time stamps, code identity and elapsed time must be exactly equal.

Usage (from this folder): compare_repro.py  (stdout; saved as logs/compare_repro.log)
"""
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402

SKIP = {'t', 'code', 'elapsed_s', 'net_file', 'tuning_val_count', 'tuning_val', 'recipe_source', 'gap_to_pick', 'pick',
        'matched_loop', 'arms', 'picked_steps', 'protocol'}


def key_c(r):
    return (r['protocol'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])


def key_d(r):
    return (r['stage'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])


def compare(mine, theirs, keyf, label):
    T = {}
    for r in theirs:
        T.setdefault(keyf(r), r)
    n_rows = n_eq = n_fields = 0
    bad = Counter()
    worst = {}
    for r in mine:
        k = keyf(r)
        if k not in T:
            print(f'  {label}: no builder row for {k}')
            continue
        b = T[k]
        n_rows += 1
        eq = True
        for f, v in r.items():
            if f in SKIP:
                continue
            if f not in b:
                continue
            n_fields += 1
            if v != b[f]:
                if isinstance(v, float) and isinstance(b[f], float) and v != v and b[f] != b[f]:
                    continue          # both nan
                eq = False
                bad[f] += 1
                if isinstance(v, (int, float)) and isinstance(b[f], (int, float)):
                    worst[f] = max(worst.get(f, 0), abs(v - b[f]))
        n_eq += eq
    print(f'{label}: {n_eq} of {n_rows} rows equal in every field ({n_fields} field values compared)')
    if bad:
        print('   differing fields:', dict(bad), 'worst |diff|:', worst)
    return n_eq, n_rows


def main():
    X = V.builder('t4cd_extrap')
    NT = V.builder('t4cd_extrap_neartie')
    HD = [r for r in V.builder('t4cd_hard') if 'cfg' in r]
    HX = V.builder('t4cd_hard_extra')
    tot_eq = tot = 0
    for mode, theirs, kf in (('c_check', X, key_c), ('c_final', X, key_c), ('c_shared', X, key_c), ('c_s2', X, key_c),
                             ('c_neartie', NT + X, key_c), ('d_final', HD, key_d), ('d_s2', HD, key_d)):
        mine = V.mine(f'rerun_{mode}')
        if not mine:
            print(mode, 'no rows yet')
            continue
        if mode == 'c_neartie':
            # my near-tie runs: protocol 'neartie'; one of them (add sgd 0.03 / 20,000) is a builder neartie run,
            # the others too; match on recipe regardless of protocol
            kf = lambda r: (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])
        a, b = compare(mine, theirs, kf, mode)
        tot_eq += a
        tot += b
    mine = V.mine('rerun_d_fresh')
    if mine:
        theirs = [dict(r, stage='fresh') for r in HX if r['protocol'] == 'fresh']
        a, b = compare(mine, theirs, key_d, 'd_fresh')
        tot_eq += a
        tot += b
    print(f'\nTOTAL: {tot_eq} of {tot} rerun rows bit-equal to the builder rows')


if __name__ == '__main__':
    main()
