"""Analysis of T5 (SPEC_T5.md, exploratory). Prints every number used in RESULT_T5.md.

Usage (from code/): t5_analyze.py [--figs]
Reads results/t5_unit.jsonl, results/t5_check_{multiT,randT}.jsonl, results/t5_{multiT,randT}.jsonl and (read-only,
reference) results/t4cd_extrap.jsonl (T4c's final rows).
Symbols: acc(K, T) = test accuracy on the K-hop test set (5,000 examples) with T passes.
P = mean over K in {4, 5, 6} of acc(K, K). H = mean over K in {1, 2, 3} of acc(K, K + 2) - acc(K, K).
Points = 100 x fractions. Paired differences per seed (same seed = same init, same data, same training stream);
CI = 95% percentile bootstrap over seeds (common.paired_ci, one list of per-seed values).
Pass mark (SPEC_T5 section 3, per variant and scheme, seeds 0-9): (i) mean H >= -5 points; (ii) mean P >=
0.9 x the variant's T4c P (add 62.15, lin 87.10, mlp 77.35, numbers fixed in the SPEC). PASS if both.
HT17 (primary): at least one (variant, scheme) PASSes.
"""
import argparse
import csv
import os
from collections import Counter

import numpy as np

import tcommon as T
from tcommon import C
import t4cd_lib as LB

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), 'figures')
VARS = ('add', 'lin', 'mlp')
SCHEMES = ('multiT', 'randT')
KS = list(range(1, 9))
PRIM = (4, 5, 6)
TRAINK = (1, 2, 3)
OFFS = (-1, 0, 1, 2, 3, 4)
THRESH = {'add': 62.15, 'lin': 87.10, 'mlp': 77.35}     # SPEC_T5 section 3 (0.9 x T4c P), fixed before any run
SEEDS = list(range(10))


def section(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


def ms(x, k=2):
    x = np.asarray(x, dtype=float)
    return f'{x.mean():.{k}f} +- {x.std(ddof=0):.{k}f}'


def fmt(ci):
    return LB.fmt(ci)


def ci1(vals):
    """Mean and bootstrap CI of one list of per-seed values (common.paired_ci on the list itself)."""
    return C.paired_ci(list(vals))


# ----------------------------------------------------------------------------- loading

def t4c_rows():
    return {(r['variant'], r['seed']): r for r in LB.read('t4cd_extrap') if r.get('protocol') == 'final'
            and 'error' not in r}


def t4c_acc(r):
    """acc dict {(K, T): fraction} from a T4c final row (T = K - 1, K, K + 1, K + 2, K + 4)."""
    out = {}
    for K in KS:
        out[(K, K)] = r[f'test_K{K}']
        for off in (-1, 1, 2, 4):
            key = f'test_K{K}_T{K + off}'
            if key in r:
                out[(K, K + off)] = r[key]
    return out


class Arm:
    """All rows of one (protocol, variant): acc[seed][(K, T)], agree, base, traces, run rows."""

    def __init__(self, rows):
        self.rows = rows
        self.run = {r['seed']: r for r in rows if r['kind'] == 'run' and 'error' not in r}
        self.errors = [r for r in rows if 'error' in r]
        self.acc, self.agree, self.base, self.fin, self.macs = {}, {}, {}, {}, {}
        self.trace = {}
        for r in rows:
            if r['kind'] == 'eval':
                s, kt = r['seed'], (r['K'], r['T'])
                self.acc.setdefault(s, {})[kt] = r['test_acc']
                self.agree.setdefault(s, {})[kt] = r['agree_hop']
                self.base.setdefault(s, {})[kt] = r['base_rate']
                self.fin.setdefault(s, {})[kt] = r['test_finite']
                self.macs[kt] = r['macs']
            elif r['kind'] == 'trace':
                self.trace.setdefault(r['seed'], {})[r['K']] = r
        self.seeds = sorted(self.run)

    def complete(self):
        need = {(K, K + o) for K in KS for o in OFFS if K + o >= 1}
        return self.seeds == SEEDS and all(set(self.acc[s]) == need for s in self.seeds)


def P_of(acc):
    return 100 * float(np.mean([acc[(K, K)] for K in PRIM]))


def H_of(acc, off=2):
    return 100 * float(np.mean([acc[(K, K + off)] - acc[(K, K)] for K in TRAINK]))


def load():
    rows = {}
    for name in ('t5_multiT', 't5_randT', 't5_check_multiT', 't5_check_randT'):
        for r in LB.read(name):
            r['_file'] = name
            rows.setdefault((r['protocol'], r['variant']), []).append(r)
    return {k: Arm(v) for k, v in rows.items()}


# ----------------------------------------------------------------------------- sections

def records(arms):
    section('Records')
    for name in ('t5_unit', 't5_check_multiT', 't5_check_randT', 't5_multiT', 't5_randT'):
        rr = LB.read(name)
        print(f'{name}: {len(rr)} rows; code identities {dict(Counter(r["code"] for r in rr))}; '
              f'rows with error {sum("error" in r for r in rr)}; kinds {dict(Counter(r.get("kind") for r in rr))}')
    for (pr, v), a in sorted(arms.items()):
        r0 = a.run[a.seeds[0]] if a.seeds else {}
        print(f'  {pr:16s} {v}: runs {len(a.run)}, seeds {a.seeds}, complete {a.complete()}, recipe '
              f'{r0.get("opt")} {r0.get("lr")} / {r0.get("steps")}, input {r0.get("input")}, errors {len(a.errors)}')


def unit_checks():
    section('Built-in check 1: one-step unit checks (t5_run.py unit; T4c trained final nets, seeds 0-9)')
    rr = LB.read('t5_unit')
    print(f'checks recorded {len(rr)}, passed {sum(r["passed"] for r in rr)}, failed {sum(not r["passed"] for r in rr)}')
    groups = Counter()
    for r in rr:
        n = r['name']
        for v in VARS:
            n = n.replace(f'{v} ', '')
        n = n.split(', step')[0]
        groups[(n, r['passed'])] += 1
    for (n, p), c in sorted(groups.items()):
        print(f'  {"ok" if p else "FAILED"} x{c}: {n}')
    bit = [r for r in rr if 'bit_equal' in r]
    print(f'  multiT read-outs o = 1..4 bit-equal to StackMLP.forward at T = K + o: {sum(r["bit_equal"] for r in bit)} of '
          f'{len(bit)}; max diff {max(r["maxdiff"] for r in bit):.3g}')
    fz = [r for r in rr if 'frozen forward' in r['name']]
    print(f'  multiT read-outs vs frozen forward (grouped by K): max diff {max(r["maxdiff"] for r in fz):.3g}')
    ld = [r for r in rr if 'multiT loss differs' in r['name']]
    print(f'  example of "multiT loss differs": {ld[0]["name"]}: T4c loss {ld[0]["t4c"]}, multiT loss {ld[0]["multiT"]} '
          f'(first nets of the stack)')
    ec = [r for r in rr if 'e_counts' in r]
    for r in ec:
        print(f'  {r["name"]}: e counts over 200 steps x 10 seeds x 128: {r["e_counts"]}')


def full_checks(arms, t4):
    section('Built-in check 2: full-length reproduction of T4c final rows (seeds 0-9, 10-net stacks as T4c)')
    for pr, lab in (('check-randT-e0', 'randT with e forced to 0 for every example'),
                    ('check-multiT-w0', 'multiT with read-out weights (1, 0, 0, 0, 0)')):
        print(f'{pr}: {lab}')
        for v in VARS:
            a = arms.get((pr, v))
            if a is None:
                print(f'  {v}: not run')
                continue
            n_eq, n_eq_tr, worst = 0, 0, 0.0
            for s in a.seeds:
                r4 = t4[(v, s)]
                ref = t4c_acc(r4)
                eq = all(a.acc[s][kt] == x for kt, x in ref.items()) and \
                    all(a.run[s][f'val_K{K}'] == r4[f'val_K{K}'] for K in TRAINK)
                eq_tr = all(a.trace[s][K]['pchange'] == r4[f'pchange_K{K}'] and
                            a.trace[s][K]['znorm'] == r4[f'znorm_K{K}'] for K in KS)
                n_eq += eq
                n_eq_tr += eq_tr
                worst = max(worst, max(abs(a.acc[s][kt] - x) for kt, x in ref.items()))
            pa = [P_of(a.acc[s]) for s in a.seeds]
            p4 = [P_of(t4c_acc(t4[(v, s)])) for s in a.seeds]
            print(f'  {v}: {n_eq} of {len(a.seeds)} seeds bit-equal to T4c in val K1-3 and every recorded test (K, T) '
                  f'(K = 1..8, T = K-1, K, K+1, K+2, K+4); per-pass traces and |z_t| bit-equal {n_eq_tr} of '
                  f'{len(a.seeds)}; max |test difference| {worst:.3g}; P {np.mean(pa):.2f} vs T4c {np.mean(p4):.2f}')


def main_table(arms, t4):
    section('PRIMARY: pass mark per (variant, scheme), seeds 0-9, against the T4c final rows of the same variant, '
            'recipe and seed')
    print('H = mean over K 1-3 of acc(K, K+2) - acc(K, K); P = mean over K 4-6 of acc(K, K); points.')
    print('T4c reference (recomputed from results/t4cd_extrap.jsonl):')
    for v in VARS:
        P4 = [P_of(t4c_acc(t4[(v, s)])) for s in SEEDS]
        H4 = [H_of(t4c_acc(t4[(v, s)])) for s in SEEDS]
        print(f'  {v}: P_T4c {np.mean(P4):.4f} (0.9 x = {0.9 * np.mean(P4):.4f}; SPEC threshold {THRESH[v]}); '
              f'H_T4c {np.mean(H4):.2f}')
    passes = []
    out = {}
    for sch in SCHEMES:
        for v in VARS:
            a = arms.get((sch, v))
            if a is None or not a.complete():
                print(f'{v} {sch}: incomplete or missing')
                continue
            H = {s: H_of(a.acc[s]) for s in a.seeds}
            P = {s: P_of(a.acc[s]) for s in a.seeds}
            H4 = {s: H_of(t4c_acc(t4[(v, s)])) for s in a.seeds}
            P4 = {s: P_of(t4c_acc(t4[(v, s)])) for s in a.seeds}
            ciH = ci1([H[s] for s in a.seeds])
            ciP = ci1([P[s] for s in a.seeds])
            dH = C.paired_ci([H[s] - H4[s] for s in a.seeds])
            dP = C.paired_ci([P[s] - P4[s] for s in a.seeds])
            ok_i = ciH['mean'] >= -5
            ok_ii = ciP['mean'] >= THRESH[v]
            verdict = 'PASS' if (ok_i and ok_ii) else 'FAIL'
            passes.append(verdict == 'PASS')
            out[(v, sch)] = dict(H=H, P=P, verdict=verdict)
            r0 = a.run[a.seeds[0]]
            print(f'{v} {sch} ({r0["opt"]} {r0["lr"]} / {r0["steps"]}): H {fmt(ciH)} [(i) {"met" if ok_i else "NOT met"}]; '
                  f'H - H_T4c {fmt(dH)}; P {fmt(ciP)} vs threshold {THRESH[v]} [(ii) {"met" if ok_ii else "NOT met"}]; '
                  f'P - P_T4c {fmt(dP)} -> {verdict}')
            print(f'      per-seed H: {[round(H[s], 2) for s in a.seeds]}')
            print(f'      per-seed P: {[round(P[s], 2) for s in a.seeds]}')
    print(f'\nHT17 (primary): at least one (variant, scheme) PASSes: {"YES" if any(passes) else "NO"} '
          f'({sum(passes)} of {len(passes)} pass). Prediction: no (fails on (ii)).')
    return out


def acc_tables(arms, t4):
    section('acc(K, T) % (mean over seeds 0-9), T = K-1 .. K+4 (columns offset -1, 0, +1, +2, +3, +4)')
    for v in VARS:
        print(f'--- {v}')
        for lab, getter in [('T4c', lambda s, kt, v=v: t4c_acc(t4[(v, s)]).get(kt))] + \
                [(pr, lambda s, kt, pr=pr, v=v: arms[(pr, v)].acc[s].get(kt)) for pr in
                 ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT') if (pr, v) in arms]:
            for K in KS:
                cells = []
                for o in OFFS:
                    vals = [getter(s, (K, K + o)) for s in SEEDS]
                    cells.append('-' if any(x is None for x in vals) else f'{100 * np.mean(vals):6.2f}')
                print(f'  {lab:15s} K={K}: ' + ' | '.join(cells))
    a = arms[('multiT', 'add')]
    print('majority-class rate of the test sets, % (mean over seeds), K = 1..8: ' + ' '.join(
        f"{100 * np.mean([r['majority'] for r in a.rows if r['kind'] == 'eval' and r['K'] == K and r['T'] == K]):.2f}"
        for K in KS))
    section('Hold profile: mean over K of acc(K, K + o) - acc(K, K), o = 1..4, points (mean over seeds; [CI] for o = 2)')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            for Kset, lab in ((TRAINK, 'K 1-3'), ((4, 5, 6), 'K 4-6'), ((7, 8), 'K 7-8')):
                cells = []
                for o in (1, 2, 3, 4):
                    per = []
                    for s in SEEDS:
                        acc = t4c_acc(t4[(v, s)]) if pr == 'T4c' else arms[(pr, v)].acc[s]
                        if any((K, K + o) not in acc for K in Kset):
                            per = None
                            break
                        per.append(100 * np.mean([acc[(K, K + o)] - acc[(K, K)] for K in Kset]))
                    if per is None:
                        cells.append(f'+{o}: -')
                    elif o == 2:
                        cells.append(f'+{o}: {fmt(C.paired_ci(per))}')
                    else:
                        cells.append(f'+{o}: {np.mean(per):+.2f}')
                print(f'  {v} {pr:15s} {lab}: ' + '; '.join(cells))
    section('Accuracy at T = K per K (% mean +- sd over seeds) and P')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            accs = [t4c_acc(t4[(v, s)]) if pr == 'T4c' else arms[(pr, v)].acc[s] for s in SEEDS]
            print(f'  {v} {pr:15s}: ' + ' | '.join(f'K={K} {ms([100 * a[(K, K)] for a in accs])}' for K in KS) +
                  f' | P {ms([P_of(a) for a in accs])}')
    section('Exploratory: per-K differences vs T4c at T = K (points, paired over seeds), K = 4..8')
    for v in VARS:
        for pr in SCHEMES:
            a = arms[(pr, v)]
            cells = []
            for K in range(4, 9):
                ci = C.paired_ci([100 * (a.acc[s][(K, K)] - t4[(v, s)][f'test_K{K}']) for s in SEEDS])
                cells.append(f'K={K} {fmt(ci)}')
            print(f'  {v} {pr}: ' + '; '.join(cells))
    section('Exploratory: accuracy at the best fixed pass count. For each K, max over T of mean acc(K, T) (%), '
            'and the T where it occurs')
    for v in VARS:
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            cells = []
            for K in KS:
                best = max(((np.mean([a.acc[s][(K, K + o)] for s in SEEDS]), K + o) for o in OFFS if K + o >= 1))
                cells.append(f'K={K} {100 * best[0]:.2f} (T={best[1]})')
            print(f'  {v} {pr}: ' + '; '.join(cells))


def hop_tables(arms, t4):
    section('Exploratory: does the loop hold or keep hopping? Share of predictions equal to pi^T(s) (agree) and to '
            'pi^K(s) (= acc), and the base rate b(K, T) = share with pi^T(s) = pi^K(s); mean over K 1-3, %')
    for v in VARS:
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            for Kset, lab in ((TRAINK, 'K 1-3'), ((4, 5, 6), 'K 4-6')):
                cells = []
                for o in (1, 2, 3, 4):
                    ag = np.mean([a.agree[s][(K, K + o)] for s in SEEDS for K in Kset])
                    ac = np.mean([a.acc[s][(K, K + o)] for s in SEEDS for K in Kset])
                    b = np.mean([a.base[s][(K, K + o)] for s in SEEDS for K in Kset])
                    cells.append(f'T=K+{o}: acc {100 * ac:.2f}, agree pi^T {100 * ag:.2f}, b {100 * b:.2f}')
                print(f'  {v} {pr:15s} {lab}: ' + '; '.join(cells))


def traces(arms, t4):
    section('Per-pass change |z_(t+1) - z_t| / |z_t| (mean over test examples, then seeds), t = 1..K+4')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            for K in KS:
                if pr == 'T4c':
                    arr = np.array([t4[(v, s)][f'pchange_K{K}'] for s in SEEDS], dtype=float)
                    exc = sum(t4[(v, s)][f'pchange_excluded_K{K}'] for s in SEEDS)
                else:
                    a = arms[(pr, v)]
                    arr = np.array([a.trace[s][K]['pchange'] for s in SEEDS], dtype=float)
                    exc = sum(a.trace[s][K]['pchange_excluded'] for s in SEEDS)
                if K in (3, 6) or pr != 'T4c':
                    print(f'  {v} {pr:15s} K={K}: ' + ' '.join(f'{x:.3g}' for x in arr.mean(0)) +
                          f'   (excluded zero-norm pairs {exc})')
    print('Summary: per-pass change after pass K (t = K..K+4), mean over K 1-8, seeds; and at t = K+4 only')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            after, last, before = [], [], []
            for K in KS:
                for s in SEEDS:
                    tr = t4[(v, s)][f'pchange_K{K}'] if pr == 'T4c' else arms[(pr, v)].trace[s][K]['pchange']
                    after.extend(tr[K - 1:K + 4])
                    last.append(tr[K + 3])
                    before.extend(tr[:K - 1])
            print(f'  {v} {pr:15s}: t < K {np.mean(before) if before else float("nan"):.3g}; t = K..K+4 '
                  f'{np.mean(after):.3g} (min {np.min(after):.3g}, max {np.max(after):.3g}); t = K+4 {np.mean(last):.3g}')
    print('Excluded (example, pass) pairs with |z_t| = 0, total over K 1-8 and seeds, and the number of pairs')
    for (pr, v), a in sorted(arms.items()):
        if pr.startswith('check'):
            continue
        exc = sum(a.trace[s][K]['pchange_excluded'] for s in a.seeds for K in KS)
        npairs = sum(5000 * len(a.trace[s][K]['pchange']) for s in a.seeds for K in KS)   # 5,000 test examples per K
        print(f'  {v} {pr:15s}: excluded {exc} of {npairs}')
    print('Per-pass decay factor pchange(t) / pchange(t + 1), K = 6 test set, t = 1..9 (mean traces over seeds)')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT'):
            arr = np.array([t4[(v, s)]['pchange_K6'] if pr == 'T4c' else arms[(pr, v)].trace[s][6]['pchange']
                            for s in SEEDS], dtype=float).mean(0)
            print(f'  {v} {pr:7s}: ' + ' '.join(f'{arr[t] / arr[t + 1]:.2f}' for t in range(len(arr) - 1)) +
                  f'; value at t = 10: {arr[-1]:.3g}')
    print('Mean |z_t| on the K = 6 test set, t = 1 and t = K + 5 = 11')
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            zz = np.array([t4[(v, s)]['znorm_K6'] if pr == 'T4c' else arms[(pr, v)].trace[s][6]['znorm']
                           for s in SEEDS], dtype=float).mean(0)
            print(f'  {v} {pr:15s}: |z_1| {zz[0]:.3g}, |z_11| {zz[-1]:.3g}')


def scalark(arms, main):
    section('EXPLORATORY (SPEC_T5 section 4): scalarK (K / 8 appended; base net differs from T4c, so the reference is '
            'the same variant and scheme without the scalar)')
    for sch in SCHEMES:
        for v in ('lin', 'mlp'):
            a = arms.get((f'scalarK-{sch}', v))
            if a is None or not a.complete():
                print(f'{v} scalarK-{sch}: incomplete or missing')
                continue
            H = {s: H_of(a.acc[s]) for s in a.seeds}
            P = {s: P_of(a.acc[s]) for s in a.seeds}
            ref = main.get((v, sch))
            line = (f'{v} scalarK-{sch}: H {fmt(ci1(H.values()))}; P {fmt(ci1(P.values()))}; numeric thresholds of '
                    f'section 3 (descriptive, not a pass mark): H >= -5 {"yes" if np.mean(list(H.values())) >= -5 else "no"}, '
                    f'P >= {THRESH[v]} {"yes" if np.mean(list(P.values())) >= THRESH[v] else "no"}')
            print(line)
            if ref:
                dH = C.paired_ci([H[s] - ref['H'][s] for s in a.seeds])
                dP = C.paired_ci([P[s] - ref['P'][s] for s in a.seeds])
                print(f'      minus {sch} (one-hot only), paired by seed: H {fmt(dH)}; P {fmt(dP)}')
            print(f'      per-seed H: {[round(H[s], 2) for s in a.seeds]}; per-seed P: {[round(P[s], 2) for s in a.seeds]}')


def nokbit(arms, t4):
    section('Exploratory: accuracy at T = K with the one-hot K bit zeroed, K = 4..8 (scalarK: scalar kept); '
            'P with bit zeroed minus P, points')
    for v in VARS:
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            Pz = {s: 100 * np.mean([a.run[s][f'test_K{K}_noKbit'] for K in PRIM]) for s in SEEDS}
            P = {s: P_of(a.acc[s]) for s in SEEDS}
            print(f'  {v} {pr:15s}: P zeroed {np.mean(list(Pz.values())):.2f} vs {np.mean(list(P.values())):.2f}; '
                  f'difference {fmt(C.paired_ci([Pz[s] - P[s] for s in SEEDS]))}')


def costs(arms):
    section('Costs: parameters, inference MACs per example at (K, T), training MACs per run')
    for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT', 'check-randT-e0', 'check-multiT-w0'):
        for v in VARS:
            a = arms.get((pr, v))
            if a is None:
                continue
            r = a.run[a.seeds[0]]
            tm = [a.run[s]['train_macs'] for s in a.seeds]
            mt = [a.run[s]['train_mean_T'] for s in a.seeds if a.run[s]['train_mean_T'] is not None]
            mT = {T_: m_ for (K_, T_), m_ in a.macs.items()}
            print(f'  {pr:16s} {v}: params {r["params"]} (path {r["path_params"]}); inference MACs per example '
                  f'{mT[1]} at T = 1, + {mT[2] - mT[1]} per extra pass ({mT[4]} at T = 4, {mT[6]} at T = 6, '
                  f'{mT[12]} at T = 12)'
                  + f'; training MACs per example {r["train_macs_per_example"]:.0f}; training MACs per run '
                  f'{np.mean(tm):.4g}' + (f'; realised mean passes per training example {np.mean(mt):.4f}' if mt else '')
                  + f'; elapsed training s (10-net stack) {r["elapsed_s"]}')
    t4 = t4c_rows()
    for v in VARS:
        r = t4[(v, 0)]
        print(f'  T4c final {v}: params {r["params"]}; training MACs per example {r["macs"]:.0f} (mean over K 1-3 of '
              f'MACs at T = K); training MACs per run {r["train_macs"]:.4g}; steps {r["steps"]}')
    a = arms[('multiT', 'add')]
    mT = {T_: m_ for (K_, T_), m_ in a.macs.items()}
    ro = (a.run[0]['train_macs_per_example'] - np.mean([mT[K + 4] for K in TRAINK])) / 4
    print(f'  one extra multiT read-out (layers 4, 5, output) costs {ro:.0f} MACs per example')
    for pr in ('multiT', 'randT'):
        for v in VARS:
            a = arms[(pr, v)]
            mT = {T_: m_ for (K_, T_), m_ in a.macs.items()}
            print(f'  {pr} {v}: MACs ratio T = K + 4 vs T = K: ' +
                  ' '.join(f'K={K} {mT[K + 4] / mT[K]:.2f}' for K in KS))
    e = [a.run[s]['e_counts'] for (pr, v), a in arms.items() if pr.endswith('randT') and pr.startswith(('randT', 'scalarK'))
         for s in a.seeds]
    if e:
        tot = np.sum(np.array(e), 0)
        print(f'  randT e counts over all randT and scalarK-randT runs: {tot.tolist()} (shares '
              f'{[round(x, 4) for x in (tot / tot.sum()).tolist()]})')


def failures(arms):
    section('Divergences, failures, stacked-vs-frozen checks')
    for (pr, v), a in sorted(arms.items()):
        div = sum(a.run[s]['diverged'] for s in a.seeds)
        nf = sum(not x for s in a.seeds for x in a.fin[s].values())
        tf = sum(not a.trace[s][K]['trace_finite'] for s in a.seeds for K in KS)
        md = [a.run[s]['check_maxdiff'] for s in a.seeds]
        mdl = [a.run[s]['check_maxdiff_long'] for s in a.seeds]
        print(f'  {pr:16s} {v}: diverged {div} of {len(a.seeds)}; non-finite test (K, T) cells {nf}; non-finite traces '
              f'{tf}; error rows {len(a.errors)}; stacked vs frozen max |diff| at T = K {np.nanmax(md):.3g}, '
              f'at T up to K + 4 {np.nanmax(mdl):.3g}')


def path_sizes(arms, t4):
    section('Path sizes after training (mean +- sd over seeds)')
    keys = {'add': ['alpha'], 'lin': ['path_F_norm'], 'mlp': ['path_G1_norm', 'path_G2_norm']}
    for v in VARS:
        for pr in ('T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            src = [t4[(v, s)] for s in SEEDS] if pr == 'T4c' else [arms[(pr, v)].run[s] for s in SEEDS]
            print(f'  {v} {pr:15s}: ' + '; '.join(f'{k} {ms([r[k] for r in src], 3)}' for k in keys[v]))
    section('Val accuracy at T = K, K = 1-3 (% mean over seeds; trained K range)')
    for v in VARS:
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            print(f'  {v} {pr:15s}: ' + ' | '.join(f'K={K} {100 * np.mean([a.run[s][f"val_K{K}"] for s in SEEDS]):.2f}'
                                                    for K in TRAINK))


def indist(arms, t4):
    section('Descriptive (not in the pass mark): in-distribution accuracy D = mean over K 1-3 of acc(K, K); '
            'T5 arm minus T4c, paired by seed, points')
    for v in VARS:
        D4 = {s: 100 * np.mean([t4[(v, s)][f'test_K{K}'] for K in TRAINK]) for s in SEEDS}
        print(f'  {v} T4c: D {np.mean(list(D4.values())):.2f}')
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            D = {s: 100 * np.mean([a.acc[s][(K, K)] for K in TRAINK]) for s in SEEDS}
            ci = C.paired_ci([D[s] - D4[s] for s in SEEDS])
            K3 = C.paired_ci([100 * (a.acc[s][(3, 3)] - t4[(v, s)]['test_K3']) for s in SEEDS])
            print(f'  {v} {pr:15s}: D {np.mean(list(D.values())):.2f}; D - D_T4c {fmt(ci)}; at K = 3 only {fmt(K3)}')


def plain_ref(arms):
    section("Reference (descriptive, not a hypothesis): T3's ex-plain-param finals (plain MLP, 7 hidden layers, "
            "SGD 0.03 / 20,000, same seeds and test sets K <= 6; not rerun). Arm minus plain-param, P, points")
    t3pp = {r['seed']: r for r in T.read_jsonl('t3_extrap') if r.get('stage') == 'final'
            and r['arm'] == 'ex-plain-param'}
    P3 = {s: 100 * np.mean([t3pp[s][f'test_K{K}'] for K in PRIM]) for s in t3pp}
    print(f'  T3 ex-plain-param: P {ms(list(P3.values()))}; per K 4/5/6: ' +
          ' / '.join(f'{100 * np.mean([t3pp[s][f"test_K{K}"] for s in t3pp]):.2f}' for K in PRIM))
    t4 = t4c_rows()
    for v in VARS:
        ci = C.paired_ci([P_of(t4c_acc(t4[(v, s)])) - P3[s] for s in SEEDS])
        print(f'  {v} T4c             - ex-plain-param: {fmt(ci)}')
    for v in VARS:
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            if (pr, v) not in arms:
                continue
            a = arms[(pr, v)]
            ci = C.paired_ci([P_of(a.acc[s]) - P3[s] for s in SEEDS])
            print(f'  {v} {pr:15s} - ex-plain-param: {fmt(ci)}')


def hops_summary():
    section('POST HOC: how many hops does a T5 net compute? (results/t5_hops.jsonl, code/t5_hops.py). Shares of '
            'test inputs, %, mean over seeds')
    rr = LB.read('t5_hops')
    rel = [r for r in rr if r.get('kind') == 'reload']
    print(f'reload checks ok {sum(r["reload_check"] for r in rel)} of {len(rel)}; rows {len(rr)}; code '
          f'{dict(Counter(r["code"] for r in rr))}')
    rows = [r for r in rr if r.get('kind') != 'reload']
    for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
        for v in VARS:
            sel = [r for r in rows if r['protocol'] == pr and r['variant'] == v]
            if not sel:
                continue
            un = [r for r in sel if r['K'] >= 4 and r['probe'] == 'normal' and r['T'] == r['K']]
            k3 = [r for r in sel if r['K'] >= 4 and r['probe'] == 'Kbit_set_to_3']
            tr = [r for r in sel if r['K'] <= 3 and r['probe'] == 'normal' and r['T'] == r['K']]
            sh_un = np.mean([r['share_pi_h'] for r in un], 0)
            sh_k3 = np.mean([r['share_pi_h'] for r in k3], 0)
            best_un = max(np.mean([r['share_pi_h'][h] for r in un]) for h in range(12))
            print(f'  {v} {pr:15s}: unseen K 4-8 at T = K: pred = pi^K(s) {100 * np.mean([r["acc"] for r in un]):.2f}, '
                  f'= pi^1..pi^4(s) ' + '/'.join(f'{100 * x:.1f}' for x in sh_un[:4]) +
                  f', best single h {100 * best_un:.1f}, on none of pi^1..12(s) '
                  f'{100 * np.mean([r["none_share"] for r in un]):.1f}; with the K bit set to K = 3: = pi^3(s) '
                  f'{100 * sh_k3[2]:.1f} (= pi^1/pi^2/pi^4: {100 * sh_k3[0]:.1f}/{100 * sh_k3[1]:.1f}/{100 * sh_k3[3]:.1f}); '
                  f'trained K 1-3 at T = K: = pi^K(s) {100 * np.mean([r["acc"] for r in tr]):.2f}')


def posthoc_curves(arms):
    section('POST HOC: accuracy at every pass count T = 1..12 (results/t5_posthoc_curves.jsonl). acc(K, 1) is one '
            'pass; same12(T) = share of inputs whose prediction at T equals that at T = 12. %, mean over seeds')
    rr = LB.read('t5_posthoc_curves')
    if not rr:
        print('  not run')
        return
    rel = [r for r in rr if r.get('kind') == 'reload']
    print(f'reload checks (acc at T = K-1..K+4 equal the recorded rows) ok {sum(r["reload_check"] for r in rel)} '
          f'of {len(rel)}; code {dict(Counter(r["code"] for r in rr))}')
    rows = [r for r in rr if r.get('kind') != 'reload']
    t4h = [r for r in LB.read('t4cd_hops') if r['protocol'] == 'final']
    for v in VARS:
        h = [r for r in t4h if r['variant'] == v]
        print(f'  {v} T4c (t4cd_hops.jsonl): acc(K, T = 1) K=1..8: ' +
              ' '.join(f'{100 * np.mean([r[f"acc_K{K}"][0] for r in h]):.1f}' for K in KS))
        for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
            sel = [r for r in rows if r['protocol'] == pr and r['variant'] == v]
            if not sel:
                continue
            a1 = ' '.join(f'{100 * np.mean([r["acc_T"][0] for r in sel if r["K"] == K]):.1f}' for K in KS)
            s1 = np.mean([r['same_as_T12'][0] for r in sel])
            sK = np.mean([r['same_as_T12'][r['K'] - 1] for r in sel])
            print(f'  {v} {pr:15s}: acc(K, T = 1) K=1..8: {a1}; same12 at T = 1 {100 * s1:.1f}, at T = K {100 * sK:.1f}')
            curve = {K: np.mean([r['acc_T'] for r in sel if r['K'] == K], 0) for K in (2, 3, 6)}
            print('        acc(K, T) T=1..12: ' + '; '.join(f'K={K}: ' + ' '.join(f'{100 * x:.1f}' for x in c)
                                                     for K, c in curve.items()))


def posthoc_long(t4):
    section('POST HOC: lin and mlp at 20,000 steps (same optimiser and lr as the T4c pick; results/t5_posthoc_long.jsonl). '
            'Not a pass mark; HT17 is decided by the pre-registered runs above')
    rr = LB.read('t5_posthoc_long')
    if not rr:
        print('  not run')
        return
    print(f'rows {len(rr)}; code {dict(Counter(r["code"] for r in rr))}; error rows {sum("error" in r for r in rr)}')
    main = {}
    for name in ('t5_multiT', 't5_randT'):
        for r in LB.read(name):
            if r.get('kind') == 'eval':
                main[(r['protocol'], r['variant'], r['seed'], r['K'], r['T'])] = r['test_acc']
    for sch in SCHEMES:
        for v in ('lin', 'mlp'):
            pr = f'long20k-{sch}'
            sel = [r for r in rr if r['protocol'] == pr and r['variant'] == v and 'error' not in r]
            if not sel:
                continue
            acc = {}
            for r in sel:
                if r['kind'] == 'eval':
                    acc.setdefault(r['steps'], {}).setdefault(r['seed'], {})[(r['K'], r['T'])] = r['test_acc']
            runs = {(r['steps'], r['seed']): r for r in sel if r['kind'] == 'run'}
            n_eq = sum(all(acc[CKPT_STEPS][s][kt] == main[(sch, v, s) + kt] for kt in acc[CKPT_STEPS][s])
                       for s in acc.get(CKPT_STEPS, {}))
            print(f'  {v} {sch}: 5,000-step checkpoint bit-equal to the main T5 run in every (K, T): {n_eq} of '
                  f'{len(acc.get(CKPT_STEPS, {}))} seeds')
            A = acc[20000]
            ss = sorted(A)
            H = [H_of(A[s]) for s in ss]
            P = [P_of(A[s]) for s in ss]
            P4 = [P_of(t4c_acc(t4[(v, s)])) for s in ss]
            D = [100 * np.mean([A[s][(K, K)] for K in TRAINK]) for s in ss]
            div = sum(runs[(20000, s)]['diverged'] for s in ss)
            print(f'     20,000 steps: acc(K, K) K=1..8 ' + ' '.join(f'{100 * np.mean([A[s][(K, K)] for s in ss]):.2f}'
                                                                for K in KS))
            print(f'     H {fmt(ci1(H))}; P {fmt(ci1(P))} (threshold {THRESH[v]}: {"met" if np.mean(P) >= THRESH[v] else "not met"}); '
                  f'P - P_T4c {fmt(C.paired_ci([p - q for p, q in zip(P, P4)]))}; D (K 1-3) {np.mean(D):.2f}; '
                  f'diverged {div} of {len(ss)}; alpha/path: ' +
                  ('F ' + ms([runs[(20000, s)]['path_F_norm'] for s in ss], 3) if v == 'lin' else
                   'G2 ' + ms([runs[(20000, s)]['path_G2_norm'] for s in ss], 3)))
            if div:
                print('     per seed at 20,000 steps (seed: diverged, val, path norm): ' + '; '.join(
                    f"{s}: {runs[(20000, s)]['diverged']}, {100 * runs[(20000, s)]['val']:.2f}, "
                    f"{runs[(20000, s)].get('path_F_norm', runs[(20000, s)].get('path_G2_norm'))}" for s in ss))
            P5 = [P_of(acc[CKPT_STEPS][s]) for s in ss]
            print(f'     P at 20,000 minus P at 5,000 (same runs): {fmt(C.paired_ci([p - q for p, q in zip(P, P5)]))}; '
                  f'training MACs per run {runs[(20000, ss[0])]["train_macs"]:.4g}')


CKPT_STEPS = 5000


def fig_pchange(arms, t4, plt):
    cols = {'T4c': '#257de0', 'multiT': '#f47230', 'randT': '#00b894', 'scalarK-multiT': '#f2a600',
            'scalarK-randT': '#ee7fac'}
    K = 6
    rows_csv = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, v in zip(axes, VARS):
        for pr, c in cols.items():
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            arr = np.array([t4[(v, s)][f'pchange_K{K}'] if pr == 'T4c' else arms[(pr, v)].trace[s][K]['pchange']
                            for s in SEEDS], dtype=float)
            ts = np.arange(1, arr.shape[1] + 1)
            ax.plot(ts, arr.mean(0), color=c, lw=2, marker='o', ms=4, label=pr)
            for t, x, sd in zip(ts, arr.mean(0), arr.std(0)):
                rows_csv.append(dict(variant=v, arm=pr, K=K, t=int(t), pchange_mean=x, pchange_sd=sd))
        ax.axvline(K, color='#999999', lw=1, ls=':')
        ax.set_yscale('log')
        ax.set_title(f'{v}', fontsize=10)
        ax.set_xlabel('pass t (K = 6 test set; dotted: t = K)', fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('per-pass change |z_(t+1) - z_t| / |z_t|\n(mean over examples, then seeds; log)', fontsize=8)
    axes[1].legend(fontsize=8, loc='lower left')
    fig.suptitle('T5 (exploratory): the T5-trained loops settle; T4c loops do not', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 't5_pchange.png'), dpi=140)
    with open(os.path.join(FIG, 't5_pchange.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['variant', 'arm', 'K', 't', 'pchange_mean', 'pchange_sd'])
        w.writeheader()
        w.writerows(rows_csv)
    print('figure', os.path.join(FIG, 't5_pchange.png'), 'data', os.path.join(FIG, 't5_pchange.csv'))


def figures(arms, t4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    os.makedirs(FIG, exist_ok=True)
    cols = ['T4c', 'multiT', 'randT', 'scalarK-multiT', 'scalarK-randT']
    rows_csv = []
    grids = {}
    for v in VARS:
        for pr in cols:
            if pr != 'T4c' and (pr, v) not in arms:
                continue
            g = np.full((len(KS), len(OFFS)), np.nan)
            for a_i, K in enumerate(KS):
                for b_i, o in enumerate(OFFS):
                    vals = []
                    for s in SEEDS:
                        acc = t4c_acc(t4[(v, s)]) if pr == 'T4c' else arms[(pr, v)].acc[s]
                        vals.append(acc.get((K, K + o)))
                    if all(x is not None for x in vals):
                        g[a_i, b_i] = 100 * np.mean(vals)
                        rows_csv.append(dict(variant=v, arm=pr, K=K, T=K + o, offset=o, acc_mean=g[a_i, b_i],
                                             acc_sd=100 * np.std(vals), n_seeds=len(vals)))
            grids[(v, pr)] = g
    with open(os.path.join(FIG, 't5_acc_heatmaps.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['variant', 'arm', 'K', 'T', 'offset', 'acc_mean', 'acc_sd', 'n_seeds'])
        w.writeheader()
        w.writerows(rows_csv)
    cmap = LinearSegmentedColormap.from_list('blue_seq', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
    cmap.set_bad('#f2f2f2')
    fig, axes = plt.subplots(len(VARS), len(cols), figsize=(3.0 * len(cols), 3.1 * len(VARS)))
    for r_i, v in enumerate(VARS):
        for c_i, pr in enumerate(cols):
            ax = axes[r_i, c_i]
            if (v, pr) not in grids:
                ax.axis('off')
                ax.text(0.5, 0.5, 'not run\n(scalarK: lin, mlp only)', ha='center', va='center', fontsize=8,
                        color='#666666', transform=ax.transAxes)
                continue
            g = grids[(v, pr)]
            im = ax.imshow(np.ma.masked_invalid(g), cmap=cmap, vmin=0, vmax=100, aspect='auto', origin='upper')
            for a_i in range(g.shape[0]):
                for b_i in range(g.shape[1]):
                    x = g[a_i, b_i]
                    if np.isfinite(x):
                        ax.text(b_i, a_i, f'{x:.0f}', ha='center', va='center', fontsize=6.5,
                                color='white' if x > 55 else '#1a1a1a')
                    else:
                        ax.text(b_i, a_i, 'n/a', ha='center', va='center', fontsize=5.5, color='#888888')
            ax.set_xticks(range(len(OFFS)))
            ax.set_xticklabels([f'{o:+d}' if o else '0' for o in OFFS], fontsize=7)
            ax.set_yticks(range(len(KS)))
            ax.set_yticklabels(KS, fontsize=7)
            ax.axhline(2.5, color='#ffffff', lw=1.5)
            ax.axvline(0.5, color='#ffffff', lw=0.8)
            ax.axvline(1.5, color='#ffffff', lw=0.8)
            ax.set_title(f'{v}: {pr}', fontsize=9)
            if c_i == 0:
                ax.set_ylabel('hops K (1-3 trained)', fontsize=8)
            if r_i == len(VARS) - 1:
                ax.set_xlabel('passes T - K', fontsize=8)
    fig.suptitle('T5 (exploratory): test accuracy % acc(K, T), mean over seeds 0-9; '
                 'n/a = not measured (T4c has no T = K + 3; T = 0 undefined)', fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.5, label='test accuracy %')
    fig.savefig(os.path.join(FIG, 't5_acc_heatmaps.png'), dpi=140, bbox_inches='tight')
    print('figure', os.path.join(FIG, 't5_acc_heatmaps.png'), 'data', os.path.join(FIG, 't5_acc_heatmaps.csv'))
    fig_pchange(arms, t4, plt)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--figs', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    arms = load()
    t4 = t4c_rows()
    records(arms)
    unit_checks()
    full_checks(arms, t4)
    main_res = main_table(arms, t4)
    acc_tables(arms, t4)
    hop_tables(arms, t4)
    traces(arms, t4)
    scalark(arms, main_res)
    nokbit(arms, t4)
    path_sizes(arms, t4)
    indist(arms, t4)
    plain_ref(arms)
    costs(arms)
    failures(arms)
    hops_summary()
    posthoc_curves(arms)
    posthoc_long(t4)
    if a.figs:
        figures(arms, t4)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
