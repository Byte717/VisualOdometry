"""verify_E34_r1: compare reproduced E4 arm rows (results/verify_E34_r1.jsonl) with the builder's e4_allocate rows."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'code'))
import common as C  # noqa: E402

FIELDS = ('val0', 'test0', 'val_ft', 'test_ft', 'kept', 'budget')


def key(r):
    return (r['net'], r['seed'], r['method'], r['frac'], r['arm'], r['k'])


def main(argc: int, *argv: str) -> int:
    mine = {key(r): r for r in C.read_jsonl('verify_E34_r1') if r.get('kind') == 'arm'}
    theirs = {key(r): r for r in C.read_jsonl('e4_allocate') if r.get('kind') == 'arm' and r.get('split') == 'final'}
    per_net = {}
    n_spec_mismatch = 0
    for k, r in mine.items():
        t = theirs[k]
        if r['specs'] != t['specs']:
            n_spec_mismatch += 1
        d = max(abs(r[f] - t[f]) for f in FIELDS)
        a = per_net.setdefault(k[0], [0, 0.0, set()])
        a[0] += 1
        a[1] = max(a[1], d)
        a[2].add((r['code'], t['code']))
    for net, (n, d, codes) in per_net.items():
        print(f'{net}: {n} arm rows compared, max |difference| over {FIELDS} = {d:.3e}; codes (mine, builder) {codes}')
    print('rows with different allocation specs:', n_spec_mismatch)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
