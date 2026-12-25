"""Review T4ab round 1 (extra check, not in the SPEC): HT9, HT10 and HT11 on fresh seeds 10-19 (bases trained by
fresh_bases.py, cells by rerun_zs.py -> fresh_zs.jsonl). The HT9 picks are the builder's (made on the tuning seeds;
recompute.py reproduced them); nothing is re-selected. Same marks and counting rules as the RESULT.
Usage: fresh_analyze.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code'))
import common as C  # noqa: E402

ARCHS = ['mlp64', 'res64']
TASKS = ['planted', 'global', 'digits2', 'digits10']
VARS = ['rep', 'add']
TS = [2, 3, 4, 8]
PAIRS = [(i, j) for i in range(2, 6) for j in range(i + 1, 6)]
SEEDS = list(range(10, 20))
PICKS = {('mlp64', 'planted'): ('rep', (3, 4), 4, 'damped', 0.1), ('mlp64', 'global'): ('rep', (2, 5), 2, 'damped', 0.25),
         ('mlp64', 'digits2'): ('add', (3, 4), 2, 'damped', 0.25), ('mlp64', 'digits10'): ('rep', (2, 5), 2, 'damped', 0.1),
         ('res64', 'planted'): ('add', (4, 5), 2, 'damped', 0.1), ('res64', 'global'): ('add', (3, 4), 2, 'damped', 0.1),
         ('res64', 'digits2'): ('add', (2, 3), 2, 'damped', 1.0), ('res64', 'digits10'): ('rep', (3, 4), 2, 'damped', 0.1)}


def mk(c):
    return 'WORKS' if (c['mean'] >= 0.5 and c['lo'] > 0) else ('FAILS' if c['hi'] < 0.5 else 'UNCLEAR')


def hurts(c):
    return c['mean'] >= 0.5 and c['lo'] > 0


def f(c):
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['n']}"


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(l) for l in open(os.path.join(HERE, 'fresh_zs.jsonl'))]
    base = {(r['arch'], r['task'], r['seed']): r for r in rows if r['kind'] == 'base'}
    cells = {(r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'], r['method'], r['eta']): r
             for r in rows if r['kind'] == 'cell'}
    print(f'fresh seeds 10-19: base rows {len(base)}, cell rows {len(cells)}, non-finite '
          f'{sum(not r["finite_val"] for r in cells.values())}')
    print('base test accuracy (mean over seeds 10-19):',
          {f'{a} {t}': round(float(np.mean([base[(a, t, s)]['base_test'] for s in SEEDS])), 4) for a in ARCHS for t in TASKS})
    print('\nHT9 on fresh seeds (picks from the tuning seeds, unchanged): picked - base test, points')
    for (a, t), (v, p, T, m, e) in PICKS.items():
        d = [100 * (cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] - base[(a, t, s)]['base_test']) for s in SEEDS]
        c = C.paired_ci(d)
        print(f'| {a} | {t} | {v} {p} T={T} eta={e:g} | {f(c)} | {mk(c)} |')
    METHODS = [('damped', x) for x in (1.0, 0.5, 0.25, 0.1)] + [('avg', None), ('noise', None)]
    pc = {}
    for a in ARCHS:
        for t in TASKS:
            for v in VARS:
                for p in PAIRS:
                    for T in TS:
                        rec = {}
                        for m, e in METHODS:
                            acc = [cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] for s in SEEDS]
                            drop = C.paired_ci([100 * (base[(a, t, s)]['base_test'] - x) for s, x in zip(SEEDS, acc)])
                            rec[(m, e)] = dict(acc=acc, h=hurts(drop), drop=drop)
                        rec['ht10'] = C.paired_ci([100 * (x - y) for x, y in zip(rec[('damped', 0.25)]['acc'], rec[('damped', 1.0)]['acc'])])
                        rec['ht11'] = C.paired_ci([100 * (x - y) for x, y in zip(rec[('damped', 1.0)]['acc'], rec[('noise', None)]['acc'])])
                        pc[(a, t, v, p, T)] = rec
    print('\nHT10 on fresh seeds: cells where eta=1 HURTS; d = test(0.25) - test(1) marked WORKS')
    for a in ARCHS:
        tot_h = tot_w = 0
        for t in TASKS:
            h = [k for k in pc if k[0] == a and k[1] == t and pc[k][('damped', 1.0)]['h']]
            w = sum(mk(pc[k]['ht10']) == 'WORKS' for k in h)
            tot_h += len(h)
            tot_w += w
            print(f'  {a} {t}: {w}/{len(h)}')
        print(f'  HT10 {a} all: {tot_w}/{tot_h} = {100 * tot_w / tot_h:.1f}% -> {"holds" if tot_w / tot_h >= 0.75 else "does not hold"}')
    print('\nHT11 on fresh seeds: cells where eta=1 or noise HURTS; d = test(eta=1) - test(noise) marked WORKS')
    for a in ARCHS:
        tot_e = tot_w = tot_neg = 0
        for t in TASKS:
            e = [k for k in pc if k[0] == a and k[1] == t and (pc[k][('damped', 1.0)]['h'] or pc[k][('noise', None)]['h'])]
            w = sum(mk(pc[k]['ht11']) == 'WORKS' for k in e)
            neg = sum(pc[k]['ht11']['hi'] < 0 for k in e)
            byv = {v: f"{sum(mk(pc[k]['ht11']) == 'WORKS' for k in e if k[2] == v)}/{sum(1 for k in e if k[2] == v)}" for v in VARS}
            tot_e += len(e)
            tot_w += w
            tot_neg += neg
            print(f'  {a} {t}: {w}/{len(e)} (by variant {byv}); noise hurts less (CI upper < 0) in {neg}')
        print(f'  HT11 {a} all: {tot_w}/{tot_e} = {100 * tot_w / tot_e:.1f}% -> {"holds" if tot_w / tot_e > 0.5 else "does not hold"};'
              f' noise hurts less in {tot_neg}')
    npos = 0
    best = None
    for k, rec in pc.items():
        for m, e in METHODS[:-1]:
            d = rec[(m, e)]['drop']
            g = dict(mean=-d['mean'], lo=-d['hi'], hi=-d['lo'])
            npos += int(g['mean'] >= 0.5 and g['lo'] > 0)
            if best is None or g['mean'] > best[0]['mean']:
                best = (g, k, m, e)
    print(f'\ndamped/avg cells with a test gain over the base (mean >= 0.5, CI lower > 0) on fresh seeds: {npos}/1920; '
          f'largest mean gain {best[0]["mean"]:+.2f} [{best[0]["lo"]:+.2f}, {best[0]["hi"]:+.2f}] {best[1:]}')
    print('EXIT fresh_analyze 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
