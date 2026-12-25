"""Compare the verify_E6_r1_* reproduction records with the lead's records, field by field.

Usage: compare.py <verify_name> <original_name>
Ignores fields that legitimately differ: t (timestamp), code (the copies differ in 2 lines), train_s (wall clock).
"""
import json
import os
import sys

V = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(V))
IGN = {'t', 'code', 'train_s'}


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def key(r):
    return tuple((k, json.dumps(r[k])) for k in sorted(r) if k in ('part', 'kind', 'task', 'seed', 'rho', 'arm', 'lr', 'steps'))


def main(argc: int, *argv: str) -> int:
    ver = load(os.path.join(V, 'results', argv[1] + '.jsonl'))
    org = load(os.path.join(BASE, 'results', argv[2] + '.jsonl'))
    idx = {}
    for r in org:
        k = key(r)
        assert k not in idx, ('duplicate key in original', k)
        idx[k] = r
    n_same = n_diff = n_missing = 0
    for r in ver:
        o = idx.get(key(r))
        if o is None:
            n_missing += 1
            print('MISSING in original:', key(r))
            continue
        a = {k: v for k, v in r.items() if k not in IGN}
        b = {k: v for k, v in o.items() if k not in IGN}
        if a == b:
            n_same += 1
        else:
            n_diff += 1
            ks = sorted(set(a) | set(b))
            print('DIFF', key(r), {k: (a.get(k), b.get(k)) for k in ks if a.get(k) != b.get(k)})
    print(f'{argv[1]} vs {argv[2]}: {len(ver)} rows, identical {n_same}, different {n_diff}, missing {n_missing}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
