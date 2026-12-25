"""Review T4cd round 1: the stage-2 picks under three faithful implementations (builder: one 15-net stack per variant;
alt: one 5-net stack per tuning seed, builder code; indep: unstacked, my own code), and the pre-registered marks that
follow, using the builder's stacked finals / near-tie runs at the picked recipes (T4c) and the T4d best-loop choice.

Usage (from this folder): analyze_alt.py  (stdout; saved as logs/analyze_alt.log)
"""
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402

VARS = ['rep', 'add', 'lin', 'mlp']
FINAL = list(range(10))
TUNE = [100, 101, 102]
OPTS = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
STEPS = [5000, 20000]


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']} {mark(ci)}"


def pci(a, b):
    s = sorted(set(a) & set(b))
    return C.paired_ci([100 * (a[k] - b[k]) for k in s])


def P_of(r):
    return float(np.mean([r[f'test_K{K}'] for K in (4, 5, 6)]))


def order(tot, literal=True):
    if literal:     # SPEC_T4 as implemented: fewer steps, smaller lr (across optimisers), SGD before Adam
        return sorted(tot, key=lambda k: (-tot[k], k[2], k[1], 0 if k[0] == 'sgd' else 1))
    # alternative reading: fewer steps, SGD before Adam, then the smaller lr
    return sorted(tot, key=lambda k: (-tot[k], k[2], 0 if k[0] == 'sgd' else 1, k[1]))


def totals_c(rows, v, count):
    tot = {}
    for o, lr in OPTS:
        for st in STEPS:
            a = [r for r in rows if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
            assert sorted(r['seed'] for r in a) == TUNE, (v, o, lr, st, len(a))
            tot[(o, lr, st)] = sum(count(r) for r in a)
    return tot


def main():
    cb = lambda r: sum(int(round(r[f'val_K{K}'] * 2000)) for K in (1, 2, 3))
    ci_ = lambda r: r['val_count']
    impl = {'builder (15-net stacks)': ([r for r in V.builder('t4cd_extrap') if r['protocol'] == 's2'], cb),
            'alt (5-net stacks, builder code)': (V.mine('alt_stack_c'), cb),
            'indep (unstacked)': (V.mine('indep_c_s2'), ci_)}
    pool = defaultdict(dict)
    X = V.builder('t4cd_extrap')
    for r in [x for x in X if x['protocol'] in ('final', 'shared')] + V.builder('t4cd_extrap_neartie'):
        pool[(r['variant'], (r['opt'], r['lr'], r['steps']))].setdefault(r['seed'], r)
    print('T4c: stage-2 picks and the resulting marks (builder stacked finals / near-tie runs at the picks)')
    for literal in (True, False):
        print(f'\n-- tie rule: {"literal (as implemented: steps, lr, then SGD before Adam)" if literal else "alternative reading (steps, SGD before Adam, lr)"}')
        for name, (rows, cnt) in impl.items():
            if not rows:
                continue
            try:
                picks = {}
                for v in VARS:
                    tot = totals_c(rows, v, cnt)
                    o = order(tot, literal)
                    picks[v] = o[0]
                    tied = [k for k in o if tot[k] == tot[o[0]]]
                    if literal:
                        print(f'  {name} {v}: top {[(k, tot[k]) for k in o[:4]]}; tied at top {len(tied)}')
            except AssertionError as e:
                print(f'  {name}: incomplete {e}')
                continue
            print(f'  {name}: picks {picks}')
            if all(sorted(pool[(v, picks[v])]) == FINAL for v in VARS):
                P = {v: {s: P_of(pool[(v, picks[v])][s]) for s in FINAL} for v in VARS}
                print(f'    P: ' + ', '.join(f'{v} {100 * np.mean(list(P[v].values())):.2f}' for v in VARS))
                print(f'    HT14 add - rep {fmt(pci(P["add"], P["rep"]))}; HT15 mlp - add {fmt(pci(P["mlp"], P["add"]))}; '
                      f'lin - add {fmt(pci(P["lin"], P["add"]))}')
            else:
                print('    no stacked finals for some pick:', {v: picks[v] for v in VARS if sorted(pool[(v, picks[v])]) != FINAL})

    print('\nT4d: stage-2 totals of the two near-tied loops at their own picks, per implementation')
    HD = V.builder('t4cd_hard')
    implD = {'builder (15-net stacks)': ([r for r in HD if r['stage'] == 's2'], lambda r: int(round(r['val'] * 5000))),
             'alt (5-net stacks, builder code)': (V.mine('alt_stack_d'), lambda r: int(round(r['val'] * 5000))),
             'indep (unstacked)': (V.mine('indep_d_s2'), lambda r: r['val_count'])}
    for name, (rows, cnt) in implD.items():
        out = {}
        for cfg in ('mlp_23_T6', 'lin_23_T6'):
            tot = {}
            for o, lr in OPTS:
                for st in STEPS:
                    a = [r for r in rows if r['cfg'] == cfg and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                    if sorted(r['seed'] for r in a) == TUNE:
                        tot[(o, lr, st)] = sum(cnt(r) for r in a)
            if len(tot) == 10:
                k = order(tot)[0]
                out[cfg] = (k, tot[k])
        if len(out) == 2:
            best = max(out, key=lambda c: out[c][1])
            print(f'  {name}: mlp {out["mlp_23_T6"]}, lin {out["lin_23_T6"]} -> best loop {best} '
                  f'(margin {abs(out["mlp_23_T6"][1] - out["lin_23_T6"][1])})')
        else:
            print(f'  {name}: incomplete {list(out)}')


if __name__ == '__main__':
    main()
