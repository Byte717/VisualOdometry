"""Review T4cd round 1: the pre-registered T4c and T4d marks under my equally faithful UNSTACKED implementation of the
same protocol (indep.py), and the builder's stacked runs at the recipes that implementation picks.

Usage (from this folder): analyze_protocol.py  (stdout; saved as logs/analyze_protocol.log)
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
    assert len(s) == 10, s
    return C.paired_ci([100 * (a[k] - b[k]) for k in s])


def P_of(r):
    return float(np.mean([r[f'test_K{K}'] for K in (4, 5, 6)]))


def pick(tot):
    """SPEC_T4 rule: most val answers; ties -> fewer steps, smaller lr, SGD before Adam (literal reading)."""
    order = sorted(tot, key=lambda k: (-tot[k], k[2], k[1], 0 if k[0] == 'sgd' else 1))
    return order[0], [k for k in order if tot[k] == tot[order[0]]]


def sec(t):
    print('\n' + '=' * 90 + '\n' + t + '\n' + '=' * 90)


def report_c(label, F):
    P = {v: {s: P_of(F[v][s]) for s in FINAL} for v in VARS}
    print(f'{label}: P % ' + ', '.join(f'{v} {100 * np.mean(list(P[v].values())):.2f}' for v in VARS))
    print(f'  HT14 add - rep: {fmt(pci(P["add"], P["rep"]))}')
    print(f'  HT15 mlp - add: {fmt(pci(P["mlp"], P["add"]))}')
    print(f'  HT15 lin - add: {fmt(pci(P["lin"], P["add"]))}')
    print(f'  (descr.) mlp - lin: {fmt(pci(P["mlp"], P["lin"]))}')
    for v in VARS:
        d = [100 * np.mean([F[v][s][f'test_K{K}_T{K + 2}'] - F[v][s][f'test_K{K}'] for K in (1, 2, 3)]) for s in FINAL]
        print(f'  HT16 {v}: {fmt(C.paired_ci(d))}')


def main():
    sec('T4c: picks of my unstacked stage 2 (val K 1-3, tuning seeds; exact counts)')
    S2 = V.mine('indep_c_s2')
    ipick = {}
    for v in VARS:
        tot = {}
        for o, lr in OPTS:
            for st in STEPS:
                a = [r for r in S2 if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                assert sorted(r['seed'] for r in a) == TUNE
                tot[(o, lr, st)] = sum(r['val_count'] for r in a)
        p, tied = pick(tot)
        ipick[v] = p
        print(f'{v}: pick {p} ({tot[p]}); tied at the top: {tied}')

    sec("T4c: builder's STACKED runs at the recipes my unstacked stage 2 picks (rows from final/shared/near-tie files)")
    X = V.builder('t4cd_extrap')
    pool = defaultdict(dict)
    for r in [x for x in X if x['protocol'] in ('final', 'shared')] + V.builder('t4cd_extrap_neartie'):
        pool[(r['variant'], (r['opt'], r['lr'], r['steps']))].setdefault(r['seed'], r)
    if all(sorted(pool[(v, ipick[v])]) == FINAL for v in VARS):
        report_c('stacked runs, unstacked picks', {v: pool[(v, ipick[v])] for v in VARS})
    else:
        print('missing stacked runs:', {v: sorted(pool[(v, ipick[v])]) for v in VARS})

    sec('T4c: FULLY UNSTACKED protocol (my stage 2 picks, my unstacked finals)')
    IF = defaultdict(dict)
    for r in V.mine('indep_c_final'):
        IF[(r['variant'], (r['opt'], r['lr'], r['steps']))][r['seed']] = r
    if all(sorted(IF[(v, ipick[v])]) == FINAL for v in VARS):
        report_c('unstacked', {v: IF[(v, ipick[v])] for v in VARS})
    else:
        print('incomplete:', {v: sorted(IF[(v, ipick[v])]) for v in VARS})
    print('For reference, unstacked finals at the BUILDER picks:')
    bpick = {'rep': ('adam', 0.001, 20000), 'add': ('sgd', 0.01, 20000), 'lin': ('sgd', 0.03, 5000), 'mlp': ('sgd', 0.01, 5000)}
    if all(sorted(IF[(v, bpick[v])]) == FINAL for v in VARS):
        report_c('unstacked, builder picks', {v: IF[(v, bpick[v])] for v in VARS})
    print('Unstacked vs stacked P at the same recipe (mean over seeds 0-9):')
    for (v, rc), d in sorted(IF.items()):
        if sorted(d) == FINAL and sorted(pool.get((v, rc), {})) == FINAL:
            print(f'  {v} {rc}: unstacked {100 * np.mean([P_of(d[s]) for s in FINAL]):.2f} +- '
                  f'{100 * np.std([P_of(d[s]) for s in FINAL]):.2f}; stacked '
                  f'{100 * np.mean([P_of(pool[(v, rc)][s]) for s in FINAL]):.2f}')

    sec('T4d: FULLY UNSTACKED protocol')
    D2 = V.mine('indep_d_s2')
    dpick = {}
    for cfg in ('rep_23_T6', 'add_23_T6', 'lin_23_T6', 'mlp_23_T6', 'plain_d6'):
        tot = {}
        for o, lr in OPTS:
            for st in STEPS:
                a = [r for r in D2 if r['cfg'] == cfg and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                if sorted(r['seed'] for r in a) == TUNE:
                    tot[(o, lr, st)] = sum(r['val_count'] for r in a)
        if len(tot) < 10:
            print(f'{cfg}: stage 2 incomplete ({len(tot)})')
            continue
        p, tied = pick(tot)
        dpick[cfg] = (p, tot[p])
        srt = sorted(tot.values(), reverse=True)
        print(f'{cfg}: pick {p} ({tot[p]}); runner-up gap {srt[0] - srt[1]}; '
              f'diverged runs {len({(r["opt"], r["lr"], r["seed"]) for r in D2 if r["cfg"] == cfg and r["diverged"]})}')
    loops = [c for c in ('rep_23_T6', 'add_23_T6', 'lin_23_T6', 'mlp_23_T6') if c in dpick]
    if len(loops) == 4:
        best = max(loops, key=lambda c: dpick[c][1])
        print('best loop on val (unstacked):', best, {c: dpick[c][1] for c in loops})
    ID = defaultdict(dict)
    for r in V.mine('indep_d_final'):
        ID[(r['cfg'], (r['opt'], r['lr'], r['steps']))][r['seed']] = r['test']
    lin = ID[('lin_23_T6', ('adam', 0.003, 20000))]
    if 'plain_d6' in dpick:
        p6 = ID[('plain_d6', dpick['plain_d6'][0])]
        print(f'lin finals seeds {sorted(lin)}; plain_d6 finals at {dpick["plain_d6"][0]} seeds {sorted(p6)}')
        if sorted(lin) == FINAL and sorted(p6) == FINAL:
            print(f'  lin {100 * np.mean(list(lin.values())):.2f}, plain_d6 {100 * np.mean(list(p6.values())):.2f}')
            print('  T4d mark under the unstacked protocol, lin - plain_d6:', fmt(pci(lin, p6)))
    mlp = ID[('mlp_23_T6', ('adam', 0.003, 20000))]
    d7 = ID[('plain_d7', ('adam', 0.003, 20000))]
    if sorted(mlp) == FINAL and sorted(d7) == FINAL:
        print('  (descriptive) unstacked mlp - plain_d7 at the builder recipes:', fmt(pci(mlp, d7)))


if __name__ == '__main__':
    main()
