"""Compare the reviewer's bit-for-bit reruns (rerun_A.jsonl, rerun_B.jsonl) with the builder's rows, and summarise the
independent (unstacked, torch.optim) runs in indep.jsonl.

Run (from this folder): PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python summarize.py
"""
from collections import Counter, defaultdict

import numpy as np

import vrec
from vrec import C

FIELDS = ['val', 'val_loss', 'test', 'test_loss', 'check_maxdiff', 'params', 'macs', 'train_macs', 'diverged',
          'val_majority', 'test_majority']


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def key(r):
    if r['item'] == 'extrap':
        return ('extrap', r['stage'], r['seed'])
    if r['stage'] == 's1':
        return ('s1', r['K'], r['cfg'], r['seed'], r['steps'])
    return (r.get('protocol'), r['stage'], r['width'], r['arm'], r['K'], r['cfg'], r['opt'], r['lr'], r['steps'],
            r['seed'])


def main(argc: int, *argv: str) -> int:
    builder = {}
    for name in ('t3_pointer_r1_s1', 't3_pointer_r1', 't3_pointer_r1_w128', 't3_extrap_r1'):
        for r in vrec.builder(name):
            builder.setdefault(key(r), r)
    print('A. bit-for-bit reruns with the builder code and the builder stacks')
    tot = Counter()
    groups = defaultdict(lambda: [0, 0])
    diffs = []
    for g in ('A', 'B'):
        for r in vrec.mine(f'rerun_{g}'):
            k = key(r)
            b = builder.get(k)
            if b is None:
                print('  NO BUILDER TWIN', k)
                tot['missing'] += 1
                continue
            flds = [f for f in FIELDS if f in r or f in b]
            if r['item'] == 'extrap':
                flds += [f for f in r if f.startswith(('val_K', 'test_K', 'test_fixT', 'test_majority_K', 'macs'))]
            bad = [f for f in flds if not same(r.get(f), b.get(f))]
            grp = (r.get('protocol') or r['stage'], r['stage'], r.get('arm'), r.get('K'), r.get('cfg'))
            groups[grp][0] += 1
            if bad:
                tot['diff'] += 1
                diffs.append((k, bad, [(r.get(f), b.get(f)) for f in bad]))
            else:
                tot['equal'] += 1
                groups[grp][1] += 1
    for grp, (n, e) in sorted(groups.items(), key=str):
        print(f'  {str(grp):75s} {e:3d} of {n:3d} rows bit-equal')
    print(f'  TOTAL: {tot["equal"]} of {tot["equal"] + tot["diff"]} rows bit-equal; missing twins {tot["missing"]}')
    for d in diffs[:20]:
        print('  DIFF', d)

    ind = vrec.mine('indep')
    if ind:
        print('\nB. independent reimplementation (one net at a time, torch.optim, frozen modules), test %')
        by = defaultdict(dict)
        for r in ind:
            by[(r['part'], r['K'], r['cfg'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
        for k, d in sorted(by.items(), key=str):
            if k[0] == 'final':
                xs = [100 * d[s]['test'] for s in sorted(d)]
                print(f'  {str(k):60s} n {len(xs):2d} test {np.mean(xs):6.2f} +- {np.std(xs, ddof=1):4.2f}  '
                      f'min {min(xs):6.2f} max {max(xs):6.2f}')
            else:
                tot = sum(int(round(d[s]['val'] * 5000)) for s in sorted(d))
                print(f'  {str(k):60s} n {len(d)} correct val {tot} of {5000 * len(d)}')
        builder_r1 = vrec.builder('t3_pointer_r1')
        for K, loop, plain in ((4, 'lin_23_T2', 'plain_d6'), (3, 'mlp_12_T4', 'plain_d7'), (2, 'rep_45_T2', 'plain_d5')):
            L = {r['seed']: r for r in ind if r['part'] == 'final' and r['K'] == K and r['cfg'] == loop}
            Pp = {r['seed']: r for r in ind if r['part'] == 'final' and r['K'] == K and r['cfg'] == plain}
            seeds = sorted(set(L) & set(Pp))
            if len(seeds) < 2:
                continue
            c = C.paired_ci([100 * (L[s]['test'] - Pp[s]['test']) for s in seeds])
            mk = 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')
            print(f'  HT8 K = {K} independent ({loop} - {plain}), seeds {seeds[0]}-{seeds[-1]}: '
                  f'{c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["n"]} {mk}')
            # per-seed gap to the builder's stacked runs
            for cfg, D in ((loop, L), (plain, Pp)):
                br = {r['seed']: r for r in builder_r1 if r.get('protocol') == 's1-20k' and r['stage'] == 'final'
                      and r['K'] == K and r['cfg'] == cfg and r['arm'] in ('sc-loop', 'sc-plain-param')}
                gaps = [100 * abs(D[s]['test'] - br[s]['test']) for s in seeds if s in br]
                print(f'     {cfg}: mean |independent - builder| {np.mean(gaps):.2f} points (max {max(gaps):.2f}); '
                      f'builder mean {100 * np.mean([br[s]["test"] for s in seeds]):.2f}, '
                      f'independent {100 * np.mean([D[s]["test"] for s in seeds]):.2f}')
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
