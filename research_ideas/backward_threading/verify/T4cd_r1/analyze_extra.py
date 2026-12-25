"""Review T4cd round 1: summaries of my independent (unstacked) reruns and extra checks.

Usage (from this folder): analyze_extra.py  (stdout; saved as logs/analyze_extra.log)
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


def pick(tot):
    return sorted(tot, key=lambda k: (-tot[k], k[2], k[1], 0 if k[0] == 'sgd' else 1))


def sec(t):
    print('\n' + '=' * 90 + '\n' + t + '\n' + '=' * 90)


def main():
    X = V.builder('t4cd_extrap')
    BF = {v: {r['seed']: r for r in X if r['protocol'] == 'final' and r['variant'] == v} for v in VARS}

    sec('T4c independent unstacked finals at the builder picks (seeds 0-9)')
    IF = defaultdict(dict)
    for r in V.mine('indep_c_final'):
        IF[r['variant']][r['seed']] = r
    have = [v for v in VARS if sorted(IF[v]) == FINAL]
    print('complete variants:', have, {v: sorted(IF[v]) for v in VARS})
    for v in have:
        Pi = {s: P_of(IF[v][s]) for s in FINAL}
        Pb = {s: P_of(BF[v][s]) for s in FINAL}
        neq = sum(all(IF[v][s][f'test_K{K}'] == BF[v][s][f'test_K{K}'] for K in range(1, 9)) for s in FINAL)
        print(f'{v}: P indep {100 * np.mean(list(Pi.values())):.2f} +- {100 * np.std(list(Pi.values())):.2f}; builder '
              f'{100 * np.mean(list(Pb.values())):.2f}; indep - builder per seed: '
              + ' '.join(f'{100 * (Pi[s] - Pb[s]):+.1f}' for s in FINAL) + f'; seeds bit-equal {neq}/10; '
              f'val K1-3 indep {[round(100 * np.mean([IF[v][s][f"val_K{K}"] for s in FINAL]), 2) for K in (1, 2, 3)]}')
        print('    per K test % (indep): ' + ' '.join(f'K{K} {100 * np.mean([IF[v][s][f"test_K{K}"] for s in FINAL]):.2f}'
                                               for K in range(1, 9)))
    if all(v in have for v in VARS):
        P = {v: {s: P_of(IF[v][s]) for s in FINAL} for v in VARS}
        print('HT14 add - rep (indep):', fmt(pci(P['add'], P['rep'])))
        print('HT15 mlp - add (indep):', fmt(pci(P['mlp'], P['add'])))
        print('HT15 lin - add (indep):', fmt(pci(P['lin'], P['add'])))
        print('mlp - lin (indep, descriptive):', fmt(pci(P['mlp'], P['lin'])))
        for v in VARS:
            d = [100 * np.mean([IF[v][s][f'test_K{K}_T{K + 2}'] - IF[v][s][f'test_K{K}'] for K in (1, 2, 3)]) for s in FINAL]
            print(f'HT16 {v} (indep): {fmt(C.paired_ci(d))}')

    sec('T4c independent unstacked stage 2 (tuning seeds, val K1-3): picks under a different float rounding')
    S2 = V.mine('indep_c_s2')
    B2 = [r for r in X if r['protocol'] == 's2']
    for v in VARS:
        rr = [r for r in S2 if r['variant'] == v]
        tot, totb = {}, {}
        for o, lr in OPTS:
            for st in STEPS:
                a = [r for r in rr if (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                b = [r for r in B2 if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                if len(a) == 3:
                    tot[(o, lr, st)] = sum(r['val_count'] for r in a)
                totb[(o, lr, st)] = sum(int(round(r[f'val_K{K}'] * 2000)) for r in b for K in (1, 2, 3))
        if len(tot) < 10:
            print(f'{v}: incomplete ({len(tot)} of 10 recipes)')
            continue
        oi, ob = pick(tot), pick(totb)
        print(f'{v}: indep pick {oi[0]} ({tot[oi[0]]}); builder pick {ob[0]} ({totb[ob[0]]}); same: {oi[0] == ob[0]}')
        print('    indep totals : ' + ', '.join(f'{k[0]} {k[1]}/{k[2]}: {tot[k]}' for k in oi))
        print('    builder      : ' + ', '.join(f'{k[0]} {k[1]}/{k[2]}: {totb[k]}' for k in oi))
        dv = sum(r['diverged'] for r in rr)
        print(f'    indep diverged rows {dv}; |indep - builder| per recipe total: median '
              f'{np.median([abs(tot[k] - totb[k]) for k in tot]):.0f}, max {max(abs(tot[k] - totb[k]) for k in tot)}')

    sec('T4d independent unstacked finals (builder recipes)')
    HD = V.builder('t4cd_hard')
    BD = defaultdict(dict)
    for r in HD:
        if r['stage'] == 'final':
            BD[r['cfg']][r['seed']] = r['test']
    for r in V.mine('plain6'):          # my stacked plain_d6 finals (builder code), for the same comparison
        if r['stage'] == 'final':
            BD['plain_d6'][r['seed']] = r['test']
    ID = defaultdict(dict)
    for r in V.mine('indep_d_final'):
        ID[r['cfg']][r['seed']] = r['test']
    for cfg in sorted(ID):
        s = sorted(ID[cfg])
        print(f'{cfg}: seeds {s}; indep test {100 * np.mean([ID[cfg][k] for k in s]):.2f} vs builder same seeds '
              f'{100 * np.mean([BD[cfg][k] for k in s]):.2f}; per seed indep - builder ' +
              ' '.join(f'{100 * (ID[cfg][k] - BD[cfg][k]):+.2f}' for k in s))
    if len(ID['mlp_23_T6']) == 10 and len(ID['plain_d7']) == 10:
        print('T4d mlp - plain_d7 (indep):', fmt(pci(ID['mlp_23_T6'], ID['plain_d7'])))
    if len(ID['mlp_23_T6']) == 10 and len(ID['plain_d5']) == 10:
        print('T4d mlp - plain_d5 (indep):', fmt(pci(ID['mlp_23_T6'], ID['plain_d5'])))
        print('T4d plain_d5 - plain_d7 (indep):', fmt(pci(ID['plain_d5'], ID['plain_d7'])))

    sec('T4d independent unstacked stage 2: is the best-loop pick (mlp 8,851 vs lin 8,749) robust?')
    D2 = V.mine('indep_d_s2')
    BD2 = [r for r in HD if r['stage'] == 's2']
    for cfg in ('mlp_23_T6', 'lin_23_T6'):
        rr = [r for r in D2 if r['cfg'] == cfg]
        tot = {}
        for o, lr in OPTS:
            for st in STEPS:
                a = [r for r in rr if (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                if len(a) == 3:
                    tot[(o, lr, st)] = sum(r['val_count'] for r in a)
        totb = {}
        for o, lr in OPTS:
            for st in STEPS:
                totb[(o, lr, st)] = sum(int(round(r['val'] * 5000)) for r in BD2 if r['cfg'] == cfg and
                                        (r['opt'], r['lr'], r['steps']) == (o, lr, st))
        if len(tot) < 10:
            print(f'{cfg}: incomplete ({len(tot)} recipes)')
            continue
        oi = pick(tot)
        print(f'{cfg}: indep pick {oi[0]} {tot[oi[0]]}, runner-up {oi[1]} {tot[oi[1]]}; builder pick total '
              f'{totb[pick(totb)[0]]}; |indep - builder| per recipe: median '
              f'{np.median([abs(tot[k] - totb[k]) for k in tot]):.0f}, max {max(abs(tot[k] - totb[k]) for k in tot)}')

    sec('T4d: if `lin` had been the picked best loop (plain-param = plain_d6), builder stacked code')
    P6 = V.mine('plain6')
    f6 = {r['seed']: r['test'] for r in P6 if r['stage'] == 'final'}
    s26 = [r for r in P6 if r['stage'] == 's2']
    if f6:
        r0 = [r for r in P6 if r['stage'] == 'final'][0]
        print(f"plain_d6: recipe {r0['opt']} {r0['lr']} / {r0['steps']} (tuning val {r0['tuning_val_count']}); params "
              f"{r0['params']}; test {100 * np.mean(list(f6.values())):.2f} +- {100 * np.std(list(f6.values())):.2f}; "
              f"stage-2 diverged runs {len({(r['opt'], r['lr'], r['seed']) for r in s26 if r['diverged']})}")
        print('lin_23_T6 - plain_d6 (the T4d mark if lin were the best loop):', fmt(pci(BD['lin_23_T6'], f6)))
        print('mlp_23_T6 - plain_d6 (descriptive):', fmt(pci(BD['mlp_23_T6'], f6)))
        print('plain_d6 - plain_d7 (descriptive):', fmt(pci(f6, BD['plain_d7'])))
        print('plain_d5 - plain_d6 (descriptive):', fmt(pci(BD['plain_d5'], f6)))

    sec('K-input checks on the builder saved nets (T = K passes)')
    KS = V.mine('kswap')
    for prot in ('final', 'shared'):
        for v in VARS:
            rr = [r for r in KS if r['protocol'] == prot and r['variant'] == v]
            if not rr:
                continue
            assert all(r['reload_ok'] for r in rr)
            same = np.mean([r[f'K{K}_as{Kp}_same'] for r in rr for K in (1, 2, 3) for Kp in (1, 2, 3) if Kp != K])
            acc_sw = np.mean([r[f'K{K}_as{Kp}_acc'] for r in rr for K in (1, 2, 3) for Kp in (1, 2, 3) if Kp != K])
            acc0 = np.mean([r[f'K{K}_acc'] for r in rr for K in (1, 2, 3)])
            line = (f'{prot} {v}: K = 1-3 with another trained K bit: predictions unchanged {100 * same:.2f}%, acc '
                    f'{100 * acc_sw:.2f}% (normal {100 * acc0:.2f}%)')
            P = np.mean([np.mean([r[f'K{K}_acc'] for K in (4, 5, 6)]) for r in rr])
            Pz = np.mean([np.mean([r[f'K{K}_zero_acc'] for K in (4, 5, 6)]) for r in rr])
            Pk = {Kp: np.mean([np.mean([r[f'K{K}_as{Kp}_acc'] for K in (4, 5, 6)]) for r in rr]) for Kp in (1, 2, 3)}
            line += (f'; K = 4-6 P: normal {100 * P:.2f}, bit zeroed {100 * Pz:.2f}, bit set to K\'=1/2/3 ' +
                     '/'.join(f'{100 * Pk[k]:.2f}' for k in (1, 2, 3)))
            print(line)


if __name__ == '__main__':
    main()
