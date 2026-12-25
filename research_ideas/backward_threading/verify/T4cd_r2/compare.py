"""Review T4cd round 2: compare my rerun rows (verify/T4cd_r2/rerun_*.jsonl) with the builder's rows, field by field,
exact equality (NaN equals NaN). Every field present in both rows is compared except bookkeeping fields
(time stamp, code identity, elapsed time, net file name, free-text 'why').

Usage (from this folder): compare.py   -> logs/compare.log
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402

SKIP = {'t', 'code', 'elapsed_s', 'net_file', 'why'}


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def compare(label, mine, ref, key):
    idx = {}
    for r in ref:
        idx.setdefault(key(r), r)
    n_rows = n_eq = n_fields = 0
    worst = []
    for r in mine:
        k = key(r)
        if k not in idx:
            print(f'  {label}: no builder row for {k}')
            continue
        b = idx[k]
        fields = [f for f in r if f in b and f not in SKIP]
        bad = [f for f in fields if not same(r[f], b[f])]
        n_rows += 1
        n_fields += len(fields)
        n_eq += not bad
        if bad:
            worst.append((k, bad[:6]))
    print(f'{label}: {n_eq} of {n_rows} rows equal in every compared field ({n_fields} fields compared)')
    for k, bad in worst[:10]:
        print(f'   differs {k}: {bad}')
    return n_eq, n_rows


def main(argc: int, *argv: str) -> int:
    ext, nt, hard = V.builder('t4cd_extrap'), V.builder('t4cd_extrap_neartie'), V.builder('t4cd_hard')
    rc, rd = V.builder('t4cd_r1_c'), V.builder('t4cd_r1_d')
    tot_eq = tot = 0
    kc = lambda r: (r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])
    jobs = [
        ('T4c finals (B15, 10-net stacks)', V.mine('rerun_c_final'), [r for r in ext if r['protocol'] == 'final'], kc),
        ('T4c stage 2 add, mlp (B15, 15-net stacks)', V.mine('rerun_c_s2'), [r for r in ext if r['protocol'] == 's2'], kc),
        ('T4c stacked finals at U picks (near-tie / final rows)', V.mine('rerun_c_nt'),
         nt + [r for r in ext if r['protocol'] in ('final', 'shared')], kc),
        ('T4c U finals (repair)', [r for r in V.mine('rerun_c_u') if r['stage'] == 'final'],
         [r for r in rc if r['impl'] == 'U' and r['stage'] == 'final'], kc),
        ('T4c U stage 2 (repair)', [r for r in V.mine('rerun_c_u') if r['stage'] == 's2'],
         [r for r in rc if r['impl'] == 'U' and r['stage'] == 's2'], kc),
        ('T4c S1 stage 2 (repair)', V.mine('rerun_c_s1'), [r for r in rc if r['impl'] == 'S1'], kc),
        ('T4d finals (B15, 10-net stacks)', V.mine('rerun_d_final'), [r for r in hard if r.get('stage') == 'final'],
         lambda r: (r['cfg'], r['seed'])),
        ('T4d S15 plain_d6 stage 2 and finals (repair)', V.mine('rerun_d_plain6'), [r for r in rd if r['impl'] == 'S15'],
         lambda r: (r['stage'], r['opt'], r['lr'], r['steps'], r['seed'])),
        ('T4d U finals (repair)', [r for r in V.mine('rerun_d_u') if r['stage'] == 'final'],
         [r for r in rd if r['impl'] == 'U' and r['stage'] == 'final'], lambda r: (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])),
        ('T4d U stage 2 (repair)', [r for r in V.mine('rerun_d_u') if r['stage'] == 's2'],
         [r for r in rd if r['impl'] == 'U' and r['stage'] == 's2'], lambda r: (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])),
        ('T4d S1 stage 2 (repair)', V.mine('rerun_d_s1'), [r for r in rd if r['impl'] == 'S1'],
         lambda r: (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])),
    ]
    for label, mine, ref, key in jobs:
        if not mine:
            print(f'{label}: no rerun rows')
            continue
        e, n = compare(label, mine, ref, key)
        tot_eq += e
        tot += n
    print(f'TOTAL: {tot_eq} of {tot} rerun rows equal to the builder rows in every compared field')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
