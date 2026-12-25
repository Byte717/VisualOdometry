"""Review T4cd round 2: picks and marks under two further faithful implementations of T4c stage 2 (S3, Ug; rerun.py),
next to the builder's B15, S1, U and the round-1 reviewer's S5, Ur. Tie rule: the recorded literal reading (fewer
steps, smaller lr, SGD before Adam) and the other reading (fewer steps, SGD before Adam, smaller lr).
Marks at a set of picks use (a) the stacked 10-net finals at those recipes (builder records: final, shared,
near-tie), (b) for U the builder's U finals, and (c) for Ug, Um, Uo their own finals where run (impl_c_*.jsonl).
Um and Uo come from impl2.py.

Usage (from this folder): impl_analyze.py   -> logs/impl_analyze.log
"""
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402
import recompute as RC  # noqa: E402  (my own helpers: totals, pick, P_of, ht16, mark, pci)

VARS = RC.VARS


def rk(k):
    return RC.rec_name(*k)


def main(argc: int, *argv: str) -> int:
    ext, nt, rc = V.builder('t4cd_extrap'), V.builder('t4cd_extrap_neartie'), V.builder('t4cd_r1_c')
    imps = {
        'B15': RC.totals([r for r in ext if r['protocol'] == 's2'], 'variant', RC.cnt_c),
        'S5': RC.totals(V.r1('alt_stack_c'), 'variant', RC.cnt_c),
        'S1': RC.totals([r for r in rc if r['impl'] == 'S1' and r['stage'] == 's2'], 'variant', RC.cnt_c),
        'U': RC.totals([r for r in rc if r['impl'] == 'U' and r['stage'] == 's2'], 'variant', RC.cnt_c),
        'S3': RC.totals([r for r in V.mine('impl_c_s3') if r['stage'] == 's2'], 'variant', RC.cnt_c),
        'Ug': RC.totals([r for r in V.mine('impl_c_ug') if r['stage'] == 's2'], 'variant', RC.cnt_c),
        'Um': RC.totals([r for r in V.mine('impl_c_um') if r['stage'] == 's2'], 'variant', RC.cnt_c),
        'Uo': RC.totals([r for r in V.mine('impl_c_uo') if r['stage'] == 's2'], 'variant', RC.cnt_c),
    }
    OWN = {'Um': 'impl_c_um', 'Uo': 'impl_c_uo', 'Ug': 'impl_c_ug'}
    stacked = defaultdict(dict)
    for r in ext:
        if r['protocol'] in ('final', 'shared'):
            stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    for r in nt:
        stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    UF = defaultdict(dict)
    for r in rc:
        if r['impl'] == 'U' and r['stage'] == 'final':
            UF[(r['variant'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    B = imps['B15']
    for tag, tot in imps.items():
        if sorted(tot) != sorted(VARS):
            print(f'\n== {tag}: stage 2 only for {sorted(tot)} (partial protocol: HT15 lin - add needs only lin and add)')
            for v in sorted(tot):
                k, t, tab = RC.pick(tot[v])
                top = [rk(x) for x, y in tab if y == t]
                print(f'  {v}: pick {rk(k)} ({t}); other reading {rk(RC.pick(tot[v], "alt")[0])}; at the top ({len(top)}): '
                      f'{", ".join(top)}')
                print('     totals: ' + ', '.join(f'{rk(x)} {tot[v][x]}' for x in sorted(tot[v], key=lambda z: (z[2], z[0], z[1]))))
            if 'lin' in tot and 'add' in tot:
                own = defaultdict(dict)
                for r in V.mine(OWN.get(tag, '-')):
                    if r['stage'] == 'final' and 'error' not in r:
                        own[(r['variant'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
                for reading in ('literal', 'alt'):
                    kl, ka = RC.pick(tot['lin'], reading)[0], RC.pick(tot['add'], reading)[0]
                    for flab, src in (('stacked finals', stacked), (f'{tag} finals', own)):
                        A, Bb = src.get(('lin',) + kl, {}), src.get(('add',) + ka, {})
                        if len(A) != 10 or len(Bb) != 10:
                            print(f'  [{reading}] {flab}: missing finals (lin {rk(kl)} {len(A)}, add {rk(ka)} {len(Bb)})')
                            continue
                        ci = RC.pci({s_: RC.P_of(A[s_]) for s_ in RC.SEEDS}, {s_: RC.P_of(Bb[s_]) for s_ in RC.SEEDS})
                        print(f'  [{reading}] {flab}: lin {rk(kl)} - add {rk(ka)}: {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, '
                              f'{ci["hi"]:+.2f}] {ci["wins"]}/10 {RC.mark(ci)}; P lin '
                              f'{100 * np.mean([RC.P_of(A[s_]) for s_ in RC.SEEDS]):.2f}, add '
                              f'{100 * np.mean([RC.P_of(Bb[s_]) for s_ in RC.SEEDS]):.2f}')
            continue
        print(f'\n== {tag}')
        for v in VARS:
            k, t, tab = RC.pick(tot[v])
            ka = RC.pick(tot[v], 'alt')[0]
            top = [rk(x) for x, y in tab if y == t]
            dev = [abs(tot[v][x] - B[v][x]) for x in B[v]]
            print(f'  {v}: pick {rk(k)} ({t}); other reading {rk(ka)}; at the top ({len(top)}): {", ".join(top)}; '
                  f'|{tag} - B15| median {np.median(dev):.0f} max {max(dev)}')
            print('     totals: ' + ', '.join(f'{rk(x)} {tot[v][x]}' for x in sorted(tot[v], key=lambda z: (z[2], z[0], z[1]))))
        for reading in ('literal', 'alt'):
            pk = {v: RC.pick(tot[v], reading)[0] for v in VARS}
            own = defaultdict(dict)
            for r in V.mine(OWN.get(tag, '-')):
                if r['stage'] == 'final' and 'error' not in r:
                    own[(r['variant'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
            srcs = [('stacked finals', stacked)] + ([('U finals', UF)] if tag == 'U' else []) + \
                ([(f'{tag} finals', own)] if tag in OWN else [])
            for flab, src in srcs:
                miss = [v for v in VARS if len(src.get((v,) + pk[v], {})) != 10]
                if miss:
                    print(f'  [{reading}] {flab}: missing finals for ' + ', '.join(f'{v} {rk(pk[v])}' for v in miss))
                    continue
                F = {v: src[(v,) + pk[v]] for v in VARS}
                P = {v: {s: RC.P_of(F[v][s]) for s in RC.SEEDS} for v in VARS}
                res = []
                for name, a, b in (('HT14 add-rep', 'add', 'rep'), ('HT15 mlp-add', 'mlp', 'add'),
                                   ('HT15 lin-add', 'lin', 'add'), ('(descr.) mlp-lin', 'mlp', 'lin')):
                    ci = RC.pci(P[a], P[b])
                    res.append(f'{name} {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/10 {RC.mark(ci)}')
                h16 = [(round(c['mean'], 2), RC.mark(c)) for c in
                       (C.paired_ci([100 * RC.ht16(F[v][s]) for s in RC.SEEDS]) for v in VARS)]
                print(f'  [{reading}] {flab} at ' + ', '.join(f'{v} {rk(pk[v])}' for v in VARS))
                print('     P % ' + ', '.join(f'{v} {100 * np.mean(list(P[v].values())):.2f}' for v in VARS))
                print('     ' + '; '.join(res) + f'; HT16 marks {h16}')
    # lin: how close are the lin recipes that the tie rule prefers to SGD 0.03 / 5,000?
    print('\n== lin recipes that would win a tie against SGD 0.03 / 5,000 (fewer steps or same steps and smaller lr)')
    for tag, tot in imps.items():
        if 'lin' in tot:
            print(f'  {tag}: ' + ', '.join(f'{rk(k)} {tot["lin"][k]}' for k in (('adam', 0.001, 5000), ('adam', 0.003, 5000),
                                                                              ('sgd', 0.01, 5000), ('sgd', 0.03, 5000))))
    # what lin - add would be at each combination of lin and add picks that are reachable by a single tie flip
    print('\n== lin - add (stacked finals, P) for lin at its 5,000-step near-tied recipes and add at its 18,000 recipes')
    Pn = lambda v, k: {s: RC.P_of(stacked[(v,) + k][s]) for s in RC.SEEDS}
    for kl in (('sgd', 0.03, 5000), ('sgd', 0.01, 5000), ('adam', 0.001, 5000)):
        for ka in (('sgd', 0.01, 20000), ('adam', 0.003, 20000), ('sgd', 0.03, 20000)):
            ci = RC.pci(Pn('lin', kl), Pn('add', ka))
            print(f'  lin {rk(kl)} - add {rk(ka)}: {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/10 {RC.mark(ci)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
