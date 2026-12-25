"""Reviewer T5 round 1: recompute every number of RESULT_T5.md from the builder's JSONL with my own aggregation.

Only common.paired_ci (the pre-registered statistic) and the frozen tcommon/common modules are shared with the
builder; nothing from t5_analyze.py is used. Parameter and MAC counts come from freshly built frozen modules.
Expected values are transcribed by hand from RESULT_T5.md. A mismatch is a difference larger than half a unit of
the last printed digit (string equality for numbers printed with 3 significant digits).
Usage (from verify/T5_r1/): recompute.py      Output: logs/recompute.log (printed), mismatches listed at the end.
"""
import csv
import os
from collections import Counter

import numpy as np
import torch

import vrec as V
from tcommon import C
import tcommon as T

ROOT = V.ROOT
SEEDS = list(range(10))
VARS = ('add', 'lin', 'mlp')
SCH = ('multiT', 'randT')
KS = list(range(1, 9))
N_CHECK = 0
MISMATCH = []


# ----------------------------------------------------------------------------- comparison helpers

def chk(label, exp, got, dec=2):
    """exp: number printed with `dec` decimals (or an int when dec=0)."""
    global N_CHECK
    N_CHECK += 1
    tol = 0.5 * 10 ** (-dec) + 1e-9
    ok = got is not None and np.isfinite(got) and abs(float(got) - float(exp)) <= tol
    if not ok:
        MISMATCH.append(f'{label}: RESULT {exp} vs recomputed {got}')
    print(f'  {"ok " if ok else "MISMATCH"} {label}: RESULT {exp}, recomputed {got if got is None else round(float(got), dec + 3)}')
    return ok


def chk_g(label, exp_str, got, fmt='.3g'):
    global N_CHECK
    N_CHECK += 1
    g = format(float(got), fmt)
    ok = g == exp_str or float(g) == float(exp_str)
    if not ok:
        MISMATCH.append(f'{label}: RESULT {exp_str} vs recomputed {g} ({got})')
    print(f'  {"ok " if ok else "MISMATCH"} {label}: RESULT {exp_str}, recomputed {g}')
    return ok


def chk_ci(label, exp, ci, dec=2, wins=None):
    """exp = (mean, lo, hi) as printed; wins = expected wins (n = 10) or None."""
    chk(label + ' mean', exp[0], ci['mean'], dec)
    chk(label + ' CI lo', exp[1], ci['lo'], dec)
    chk(label + ' CI hi', exp[2], ci['hi'], dec)
    if wins is not None:
        chk(label + ' wins', wins, ci['wins'], 0)


def chk_true(label, cond, detail=''):
    global N_CHECK
    N_CHECK += 1
    if not cond:
        MISMATCH.append(f'{label}: not true {detail}')
    print(f'  {"ok " if cond else "MISMATCH"} {label} {detail}')


def section(t):
    print('\n' + '=' * 110 + '\n' + t + '\n' + '=' * 110)


# ----------------------------------------------------------------------------- loading (my own aggregation)

class Arm:
    def __init__(self):
        self.acc, self.agree, self.base, self.fin = {}, {}, {}, {}
        self.macs, self.trace, self.run = {}, {}, {}


def load_arms(names):
    arms = {}
    for name in names:
        for r in V.builder(name):
            key = (r['protocol'], r['variant'])
            a = arms.setdefault(key, Arm())
            s = r['seed']
            if r.get('kind') == 'eval':
                kt = (r['K'], r['T'])
                assert kt not in a.acc.get(s, {}), ('duplicate', key, s, kt)
                a.acc.setdefault(s, {})[kt] = r['test_acc']
                a.agree.setdefault(s, {})[kt] = r['agree_hop']
                a.base.setdefault(s, {})[kt] = r['base_rate']
                a.fin.setdefault(s, {})[kt] = r['test_finite']
                a.macs[kt] = r['macs']
            elif r.get('kind') == 'trace':
                a.trace.setdefault(s, {})[r['K']] = r
            elif r.get('kind') == 'run':
                assert s not in a.run, ('duplicate run', key, s)
                a.run[s] = r
    return arms


def t4c():
    return {(r['variant'], r['seed']): r for r in V.builder('t4cd_extrap') if r.get('protocol') == 'final'
            and 'error' not in r}


def t4acc(r):
    out = {}
    for K in KS:
        out[(K, K)] = r[f'test_K{K}']
        for TT in (K - 1, K + 1, K + 2, K + 4):
            if f'test_K{K}_T{TT}' in r:
                out[(K, TT)] = r[f'test_K{K}_T{TT}']
    return out


def Pm(acc):
    return 100 * (acc[(4, 4)] + acc[(5, 5)] + acc[(6, 6)]) / 3


def Hm(acc, o=2):
    return 100 * sum(acc[(K, K + o)] - acc[(K, K)] for K in (1, 2, 3)) / 3


def Dm(acc):
    return 100 * (acc[(1, 1)] + acc[(2, 2)] + acc[(3, 3)]) / 3


def mean_over_seeds(a, kt):
    return 100 * float(np.mean([a[s][kt] for s in SEEDS]))


# ----------------------------------------------------------------------------- sections

def sec1_records():
    section('Section 1: records, code identities')
    exp_rows = {'t5_unit': 114, 't5_check_randT': 1680, 't5_check_multiT': 1680, 't5_randT': 2800,
                't5_multiT': 2800, 't5_posthoc_long': 4480, 't5_hops': 2200, 't5_posthoc_curves': 900}
    exp_code = {'t5_unit': 'fa561e47dd6d46ee', 't5_check_randT': 'fa561e47dd6d46ee',
                't5_check_multiT': 'fa561e47dd6d46ee', 't5_randT': 'fa561e47dd6d46ee', 't5_multiT': 'fa561e47dd6d46ee',
                't5_posthoc_long': 'fa561e47dd6d46ee', 't5_hops': 'bee9a78812c7827f',
                't5_posthoc_curves': '65be580020e4f698'}
    for n, k in exp_rows.items():
        rr = V.builder(n)
        chk(f'{n} rows', k, len(rr), 0)
        codes = Counter(r['code'] for r in rr)
        chk_true(f'{n} code identity all {exp_code[n]}', set(codes) == {exp_code[n]}, str(dict(codes)))
        chk_true(f'{n} no error rows', not any('error' in r for r in rr))
    # current files hash to the stored identities (nothing changed after the runs)
    import t5_run as R
    cur = C.code_identity(*R.CODE)
    chk_true('t5_run.py + imports: current files hash to fa561e47dd6d46ee', cur == 'fa561e47dd6d46ee', cur)
    cur = C.code_identity(*(R.CODE + [os.path.join(V.CODE_DIR, 't5_hops.py')]))
    chk_true('t5_hops.py identity bee9a78812c7827f', cur == 'bee9a78812c7827f', cur)
    cur = C.code_identity(*(R.CODE + [os.path.join(V.CODE_DIR, 't5_posthoc.py')]))
    chk_true('t5_posthoc.py identity 65be580020e4f698', cur == '65be580020e4f698', cur)
    nets = [f for f in os.listdir(os.path.join(V.RES, 't5_nets')) if f.endswith('.pt')]
    chk('nets of the main and scalarK runs', 100, len(nets), 0)
    smoke = os.listdir(os.path.join(V.RES, 't5_nets', 'smoke'))
    print(f'  smoke nets in results/t5_nets/smoke/: {len(smoke)}')
    # kinds
    for n in ('t5_check_randT', 't5_check_multiT', 't5_randT', 't5_multiT'):
        print(f'  {n} kinds {dict(Counter(r.get("kind") for r in V.builder(n)))}')


def sec2_checks(arms, t4):
    section('Section 2: built-in checks')
    u = V.builder('t5_unit')
    chk('unit checks recorded', 114, len(u), 0)
    chk('unit checks passed', 114, sum(r['passed'] for r in u), 0)
    bit = [r for r in u if 'bit_equal' in r]
    chk('read-outs o=1..4 bit-equal to StackMLP.forward (count)', 36, sum(r['bit_equal'] for r in bit), 0)
    chk('read-outs o=1..4 rows', 36, len(bit), 0)
    fz = [r for r in u if 'frozen forward' in r['name']]
    chk_g('read-outs vs frozen forward grouped by K, max diff', '1.14e-05', max(r['maxdiff'] for r in fz))
    ld = [r for r in u if r['name'] == 'add multiT loss differs from T4c loss'][0]
    chk('first add net multiT loss (unit, step 1)', 12.00, ld['multiT'][0], 2)
    chk_true('first add net T4c loss below 0.00001', ld['t4c'][0] < 1e-5, str(ld['t4c']))
    for nm in ('randT e=0 batches equal T4c batches (200 steps)', 'randT drawn e leaves X and y equal to T4c (200 steps)'):
        rr = [r for r in u if r['name'].endswith(nm)]
        chk_true(f'{nm}: 200 of 200 for 3 variants', len(rr) == 3 and all(r['n_equal'] == 200 and r['passed'] for r in rr))
    # full-length reproduction
    for pr in ('check-randT-e0', 'check-multiT-w0'):
        for v in VARS:
            a = arms[(pr, v)]
            n_eq, n_tr, n_extra = 0, 0, 0
            for s in SEEDS:
                r4 = t4[(v, s)]
                ref = t4acc(r4)
                eq = all(a.acc[s][kt] == x for kt, x in ref.items()) and \
                    all(a.run[s][f'val_K{K}'] == r4[f'val_K{K}'] for K in (1, 2, 3))
                tr = all(a.trace[s][K]['pchange'] == r4[f'pchange_K{K}'] and a.trace[s][K]['znorm'] == r4[f'znorm_K{K}']
                         for K in KS)
                ex = all(a.run[s][f'test_K{K}_noKbit'] == r4[f'test_K{K}_noKbit'] for K in range(4, 9))
                ps = {'add': ['alpha'], 'lin': ['path_F_norm'], 'mlp': ['path_G1_norm', 'path_G2_norm']}[v]
                ex &= all(a.run[s][k] == r4[k] for k in ps)
                n_eq += eq
                n_tr += tr
                n_extra += ex
            chk(f'{pr} {v}: seeds bit-equal to T4c (val K1-3, all recorded test (K, T))', 10, n_eq, 0)
            chk(f'{pr} {v}: per-pass traces and |z_t| bit-equal', 10, n_tr, 0)
            print(f'    (extra, not claimed) {pr} {v}: K-bit-zeroed test and path sizes bit-equal in {n_extra} of 10 seeds')
            # T5 check rows hold T = K + 3 too, T4c does not: report
    # stacked vs frozen
    for name in ('t5_multiT', 't5_randT', 't5_check_multiT', 't5_check_randT'):
        runs = [r for r in V.builder(name) if r.get('kind') == 'run']
        md = [r['check_maxdiff'] for r in runs] + [r['check_maxdiff_long'] for r in runs]
        chk_true(f'{name}: stacked vs frozen max |diff| = 0 in every run (T = K and up to K + 4)',
                 all(x == 0.0 for x in md), f'max {max(md)}; runs {len(runs)}')
    lr = [r for r in V.builder('t5_posthoc_long') if r.get('kind') == 'run']
    md = [r['check_maxdiff'] for r in lr]
    print(f'    (posthoc long, not claimed in section 2) check_maxdiff: {Counter(str(x) for x in md)}')
    # reload checks
    for n, exp in (('t5_hops', 100), ('t5_posthoc_curves', 100)):
        rel = [r for r in V.builder(n) if r.get('kind') == 'reload']
        chk(f'{n} reload checks ok', exp, sum(r['reload_check'] for r in rel), 0)
        chk(f'{n} reload rows', exp, len(rel), 0)
    # long: 5,000-step checkpoint == main runs
    main_rows = {}
    for n in ('t5_multiT', 't5_randT'):
        for r in V.builder(n):
            main_rows[(r['protocol'], r['variant'], r['seed'], r.get('kind'), r.get('K'), r.get('T'))] = r
    long = V.builder('t5_posthoc_long')
    for sch in SCH:
        for v in ('lin', 'mlp'):
            n_eq = 0
            for s in SEEDS:
                ev = [r for r in long if r['protocol'] == f'long20k-{sch}' and r['variant'] == v and r['seed'] == s
                      and r['steps'] == 5000]
                ok = len(ev) > 0
                n_ev = 0
                for r in ev:
                    if r['kind'] == 'eval':
                        n_ev += 1
                        ok &= r['test_acc'] == main_rows[(sch, v, s, 'eval', r['K'], r['T'])]['test_acc']
                    elif r['kind'] == 'trace':
                        m = main_rows[(sch, v, s, 'trace', r['K'], None)]
                        ok &= r['pchange'] == m['pchange']
                    elif r['kind'] == 'run':
                        m = main_rows[(sch, v, s, 'run', None, None)]
                        ok &= all(r[f'val_K{K}'] == m[f'val_K{K}'] for K in (1, 2, 3))
                ok &= n_ev == 47
                n_eq += ok
            chk(f'long20k-{sch} {v}: 5,000-step checkpoint bit-equal to the main run (eval, trace, val)', 10, n_eq, 0)


def sec3_primary(arms, t4):
    section('Section 3: pre-registered pass mark')
    exp = {
        ('add', 'multiT'): ((0.00, -0.00, 0.01, 6), (61.81, 61.04, 62.50, 10), (30.01, 28.80, 31.19), (-39.05, -41.44, -36.57, 0)),
        ('lin', 'multiT'): ((0.28, 0.16, 0.41, 10), (56.87, 56.66, 57.09, 10), (30.66, 29.76, 31.85), (-66.12, -67.36, -64.46, 0)),
        ('mlp', 'multiT'): ((0.88, 0.73, 1.04, 10), (58.27, 58.06, 58.51, 10), (33.26, 31.94, 34.63), (-52.68, -54.61, -50.92, 0)),
        ('add', 'randT'): ((0.01, -0.00, 0.03, 5), (61.82, 61.05, 62.50, 10), (29.59, 28.46, 30.67), (-39.46, -42.17, -36.84, 0)),
        ('lin', 'randT'): ((0.42, 0.19, 0.59, 9), (57.01, 56.67, 57.32, 10), (30.84, 29.98, 31.71), (-65.94, -66.97, -64.92, 0)),
        ('mlp', 'randT'): ((0.91, 0.71, 1.11, 10), (58.29, 57.90, 58.67, 10), (33.35, 31.72, 35.03), (-52.58, -54.86, -50.43, 0)),
    }
    thr = {'add': 62.15, 'lin': 87.10, 'mlp': 77.35}
    P4m, H4m = {}, {}
    for v, ep, eh, ex in (('add', 69.06, -61.81, 62.1498), ('lin', 96.78, -56.59, 87.1008), ('mlp', 85.94, -57.38, 77.3436)):
        P4 = [Pm(t4acc(t4[(v, s)])) for s in SEEDS]
        H4 = [Hm(t4acc(t4[(v, s)])) for s in SEEDS]
        P4m[v], H4m[v] = np.mean(P4), np.mean(H4)
        chk(f'P_T4c {v}', ep, np.mean(P4))
        chk(f'H_T4c {v}', eh, np.mean(H4))
        chk(f'0.9 x P_T4c {v}', ex, 0.9 * np.mean(P4), 4)
        r0 = t4[(v, 0)]
        print(f'    T4c recipe {v}: {r0["opt"]} {r0["lr"]} {r0["steps"]}; SPEC threshold {thr[v]}; '
              f'|SPEC - exact| = {abs(thr[v] - 0.9 * np.mean(P4)):.4f}')
    devs = [abs(thr[v] - 0.9 * P4m[v]) for v in VARS]
    print(f'    largest |SPEC threshold - exact 0.9 x P_T4c| = {max(devs):.4f} (RESULT dev. 5: "at most 0.006"; '
          f'builder JSON: "at most 0.007")')
    n_pass = 0
    gaps = []
    for (v, sch), (eH, edH, eP, edP) in exp.items():
        a = arms[(sch, v)]
        H = [Hm(a.acc[s]) for s in SEEDS]
        P = [Pm(a.acc[s]) for s in SEEDS]
        H4 = [Hm(t4acc(t4[(v, s)])) for s in SEEDS]
        P4 = [Pm(t4acc(t4[(v, s)])) for s in SEEDS]
        lab = f'{v} {sch}'
        chk_ci(lab + ' H', eH[:3], C.paired_ci(H), wins=eH[3])
        chk_ci(lab + ' H - H_T4c', edH[:3], C.paired_ci([h - g for h, g in zip(H, H4)]), wins=edH[3])
        chk_ci(lab + ' P', eP, C.paired_ci(P))
        chk_ci(lab + ' P - P_T4c', edP[:3], C.paired_ci([p - q for p, q in zip(P, P4)]), wins=edP[3])
        ok_i = np.mean(H) >= -5
        ok_ii = np.mean(P) >= thr[v]
        ok_ii_exact = np.mean(P) >= 0.9 * P4m[v]
        verdict = 'PASS' if ok_i and ok_ii else 'FAIL'
        n_pass += verdict == 'PASS'
        gaps.append(thr[v] - np.mean(P))
        chk_true(f'{lab}: (i) met, (ii) not met, FAIL (also with the exact threshold)',
                 ok_i and not ok_ii and not ok_ii_exact and verdict == 'FAIL')
        # recipe and seeds used
        recs = {(a.run[s]['opt'], a.run[s]['lr'], a.run[s]['steps']) for s in SEEDS}
        chk_true(f'{lab}: recipe = T4c pick, steps as planned', recs == {(t4[(v, 0)]['opt'], t4[(v, 0)]['lr'], t4[(v, 0)]['steps'])},
                 str(recs))
        chk_true(f'{lab}: seeds 0-9, 10 run rows, no diverged run', sorted(a.run) == SEEDS and
                 not any(a.run[s]['diverged'] for s in SEEDS))
    chk('HT17: arms that PASS', 0, n_pass, 0)
    chk_true('every P more than 32 points below its threshold', min(gaps) > 32, f'smallest gap {min(gaps):.2f}')
    print(f'    summary ranges: H {min(np.mean([Hm(arms[(s_, v)].acc[s]) for s in SEEDS]) for v in VARS for s_ in SCH):+.2f} '
          f'to {max(np.mean([Hm(arms[(s_, v)].acc[s]) for s in SEEDS]) for v in VARS for s_ in SCH):+.2f}')


def sec41_acc(arms, t4):
    section('Section 4.1: acc(K, T) tables')
    T4 = {v: {s: t4acc(t4[(v, s)]) for s in SEEDS} for v in VARS}
    exp = {
        ('add', 'T4c', 2): (0.00, 100.00, 0.00, 39.19, None, 41.97), ('add', 'T4c', 3): (0.00, 100.00, 1.87, 39.32, None, 44.45),
        ('add', 'T4c', 5): (9.88, 69.98, 15.95, 37.89, None, 41.11), ('add', 'T4c', 6): (12.89, 61.62, 13.28, 35.94, None, 37.69),
        ('add', 'multiT', 2): (98.98, 99.40, 99.40, 99.41, 99.41, 99.41), ('add', 'multiT', 3): (93.77, 93.86, 93.88, 93.88, 93.87, 93.88),
        ('add', 'multiT', 5): (43.43, 43.43, 43.44, 43.43, 43.43, 43.43), ('add', 'multiT', 6): (25.06, 25.06, 25.07, 25.07, 25.07, 25.07),
        ('add', 'randT', 2): (99.16, 99.36, 99.37, 99.37, 99.37, 99.37), ('add', 'randT', 3): (94.32, 94.33, 94.34, 94.34, 94.34, 94.34),
        ('add', 'randT', 5): (43.86,) * 6, ('add', 'randT', 6): (24.00,) * 6,
        ('lin', 'T4c', 2): (0.00, 100.00, 0.00, 45.37, None, 59.06), ('lin', 'T4c', 3): (0.00, 100.00, 0.05, 48.84, None, 62.48),
        ('lin', 'T4c', 5): (0.84, 96.68, 1.40, 48.44, None, 60.62), ('lin', 'T4c', 6): (1.33, 95.68, 1.54, 48.73, None, 61.22),
        ('lin', 'multiT', 2): (66.34, 98.30, 98.52, 98.70, 98.71, 98.76), ('lin', 'multiT', 3): (75.50, 84.01, 84.26, 84.37, 84.53, 84.88),
        ('lin', 'randT', 2): (69.29, 95.71, 95.87, 96.47, 96.44, 96.58), ('lin', 'randT', 3): (68.31, 70.78, 71.00, 71.40, 71.49, 71.62),
        ('mlp', 'T4c', 2): (0.00, 99.97, 0.00, 44.26, None, 56.71), ('mlp', 'T4c', 3): (0.01, 99.89, 0.33, 47.36, None, 59.70),
        ('mlp', 'T4c', 5): (4.62, 84.99, 6.21, 45.59, None, 52.94), ('mlp', 'T4c', 6): (5.27, 83.30, 5.12, 45.96, None, 53.76),
        ('mlp', 'multiT', 2): (57.94, 93.68, 96.07, 96.10, 96.04, 95.90), ('mlp', 'multiT', 3): (56.14, 61.53, 61.38, 61.64, 61.61, 61.78),
        ('mlp', 'randT', 2): (60.11, 92.02, 94.31, 94.38, 94.33, 94.18), ('mlp', 'randT', 3): (54.40, 58.68, 58.61, 58.68, 58.77, 58.81),
    }
    ranges = {('lin', 'multiT', 5): (44.13, 44.31), ('lin', 'multiT', 6): (28.24, 28.32),
              ('lin', 'randT', 5): (44.06, 44.28), ('lin', 'randT', 6): (27.90, 28.10),
              ('mlp', 'multiT', 5): (42.46, 42.68), ('mlp', 'multiT', 6): (29.74, 29.81),
              ('mlp', 'randT', 5): (42.84, 42.94), ('mlp', 'randT', 6): (29.64, 29.72)}
    for (v, pr, K), vals in exp.items():
        src = T4[v] if pr == 'T4c' else arms[(pr, v)].acc
        for o, e in zip(range(-1, 5), vals):
            if e is None:
                chk_true(f'{v} {pr} K={K} T=K+{o}: not recorded', (K, K + o) not in src[0])
                continue
            chk(f'{v} {pr} K={K} T=K{o:+d}', e, mean_over_seeds(src, (K, K + o)))
    for (v, pr, K), (lo, hi) in ranges.items():
        xs = [mean_over_seeds(arms[(pr, v)].acc, (K, K + o)) for o in range(-1, 5)]
        chk(f'{v} {pr} K={K} range lo', lo, min(xs))
        chk(f'{v} {pr} K={K} range hi', hi, max(xs))
    # hold on unseen K, every T5 arm (6 primary + 4 scalarK)
    worst = 0.0
    for (pr, v), a in arms.items():
        if pr.startswith('check'):
            continue
        for Kset in ((4, 5, 6), (7, 8)):
            for o in (1, 2, 3, 4):
                d = np.mean([100 * np.mean([a.acc[s][(K, K + o)] - a.acc[s][(K, K)] for K in Kset]) for s in SEEDS])
                worst = max(worst, abs(d))
    chk('unseen K: max |acc(K, K+o) - acc(K, K)| over T5 arms, o 1-4, K 4-6 and 7-8 (within 0.17)', 0.17, worst)
    expK = {'add': (21.53, 43.43, 25.06, 41.14, 22.32), 'lin': (19.52, 44.17, 28.31, 38.11, 24.12),
            'mlp': (27.48, 42.49, 29.81, 36.93, 28.46)}
    for v, vals in expK.items():
        for K, e in zip(range(4, 9), vals):
            chk(f'{v} multiT acc(K={K}, T=K)', e, mean_over_seeds(arms[('multiT', v)].acc, (K, K)))
    dd = max(abs(mean_over_seeds(arms[('randT', v)].acc, (K, K)) - mean_over_seeds(arms[('multiT', v)].acc, (K, K)))
             for v in VARS for K in range(4, 9))
    chk_true('randT rows within 2.5 points of multiT at T = K, K 4-8', dd <= 2.5, f'max {dd:.2f}')
    lo, hi, wins = 0, -1e9, 0
    diffs = []
    for v in VARS:
        for sch in SCH:
            for K in range(4, 9):
                ci = C.paired_ci([100 * (arms[(sch, v)].acc[s][(K, K)] - t4[(v, s)][f'test_K{K}']) for s in SEEDS])
                diffs.append(ci['mean'])
                wins += ci['wins']
                hi = max(hi, ci['hi'])
    chk('per-K difference to T4c, K 4-8: least negative mean', -20.40, max(diffs))
    chk('per-K difference to T4c, K 4-8: most negative mean', -78.46, min(diffs))
    chk('per-K difference to T4c, K 4-8: seeds better (all cells)', 0, wins, 0)
    t3 = {r['seed']: r for r in V.builder('t3_extrap') if r.get('stage') == 'final' and r['arm'] == 'ex-plain-param'}
    for K, e in zip((4, 5, 6), (13.05, 45.10, 27.81)):
        chk(f"T3 ex-plain-param acc K={K}", e, 100 * np.mean([t3[s][f'test_K{K}'] for s in SEEDS]))


def pooled_trace(rows_by_seed, part):
    vals = []
    for K in KS:
        for s in SEEDS:
            tr = rows_by_seed(s, K)
            if part == 'before':
                vals.extend(tr[:K - 1])
            elif part == 'after':
                vals.extend(tr[K - 1:K + 4])
            else:
                vals.append(tr[K + 3])
    return vals


def sec42_trace(arms, t4):
    section('Section 4.2: per-pass change')
    exp = {('add', 'T4c'): ('1.14', '1.09', '1.07'), ('add', 'multiT'): ('0.0212', '0.00288', '4.43e-05'),
           ('add', 'randT'): ('0.0165', '0.00198', '7.62e-06'),
           ('lin', 'T4c'): ('1.5', '1.43', '1.43'), ('lin', 'multiT'): ('0.321', '0.0941', '0.046'),
           ('lin', 'randT'): ('0.311', '0.105', '0.0569'),
           ('mlp', 'T4c'): ('1.22', '1.17', '1.16'), ('mlp', 'multiT'): ('0.17', '0.0388', '0.0132'),
           ('mlp', 'randT'): ('0.155', '0.0328', '0.0101')}

    def getter(v, pr):
        if pr == 'T4c':
            return lambda s, K: t4[(v, s)][f'pchange_K{K}']
        return lambda s, K: arms[(pr, v)].trace[s][K]['pchange']
    t4after = []
    for (v, pr), (b, a, l) in exp.items():
        g = getter(v, pr)
        chk_g(f'{v} {pr} mean per-pass change t < K', b, np.mean(pooled_trace(g, 'before')))
        chk_g(f'{v} {pr} mean per-pass change t = K..K+4', a, np.mean(pooled_trace(g, 'after')))
        chk_g(f'{v} {pr} mean per-pass change t = K+4', l, np.mean(pooled_trace(g, 'last')))
        if pr == 'T4c':
            t4after.extend(pooled_trace(g, 'after'))
    chk('T4c after pass K: min per-pass change (per seed)', 0.90, min(t4after))
    chk('T4c after pass K: max per-pass change (per seed)', 1.66, max(t4after))
    # summary rounding
    for v, pr, e in (('lin', 'multiT', 0.046), ('lin', 'randT', 0.057), ('mlp', 'multiT', 0.013), ('mlp', 'randT', 0.010)):
        chk(f'summary {v} {pr} at t = K+4', e, np.mean(pooled_trace(getter(v, pr), 'last')), 3)
    # K = 6 decay factors
    fexp = {('add', 'multiT'): (2.69, 5.80, '8.14e-07'), ('add', 'randT'): (2.18, 8.39, '6.87e-08'),
            ('lin', 'multiT'): (1.09, 1.71, None), ('lin', 'randT'): (0.97, 1.60, None),
            ('mlp', 'multiT'): (1.23, 2.06, None), ('mlp', 'randT'): (1.25, 2.21, None)}
    for (v, pr), (lo, hi, last) in fexp.items():
        arr = np.mean([arms[(pr, v)].trace[s][6]['pchange'] for s in SEEDS], 0)
        f = arr[:-1] / arr[1:]
        chk(f'{v} {pr} K=6 factor min', lo, f.min())
        chk(f'{v} {pr} K=6 factor max', hi, f.max())
        if last:
            chk_g(f'{v} {pr} K=6 value at t = 10', last, arr[-1])
    f4 = []
    for v in VARS:
        arr = np.mean([t4[(v, s)]['pchange_K6'] for s in SEEDS], 0)
        f4.extend((arr[:-1] / arr[1:]).tolist())
    chk('T4c K=6 factors min', 0.92, min(f4))
    chk('T4c K=6 factors max', 1.09, max(f4))
    t1 = [np.mean([arms[('multiT', 'lin')].trace[s][K]['pchange'][0] for s in SEEDS]) for K in range(2, 9)]
    chk('lin multiT t=1, K 2-8: min', 0.625, min(t1), 3)
    chk('lin multiT t=1, K 2-8: max', 0.708, max(t1), 3)
    zexp = {('add', 'multiT'): (9.21, 9.28), ('lin', 'multiT'): (2.44, 2.59), ('mlp', 'multiT'): (5.16, 5.59),
            ('add', 'T4c'): (7.06, 9.56), ('lin', 'T4c'): (4.17, 6.16), ('mlp', 'T4c'): (5.35, 8.78)}
    for (v, pr), (z1, z11) in zexp.items():
        zz = np.mean([t4[(v, s)]['znorm_K6'] if pr == 'T4c' else arms[(pr, v)].trace[s][6]['znorm'] for s in SEEDS], 0)
        chk_g(f'{v} {pr} |z_1| K=6', f'{z1}', zz[0])
        chk_g(f'{v} {pr} |z_11| K=6', f'{z11}', zz[10])
    for (pr, v), a in sorted(arms.items()):
        if pr.startswith('check'):
            continue
        exc = sum(a.trace[s][K]['pchange_excluded'] for s in SEEDS for K in KS)
        npairs = sum(5000 * len(a.trace[s][K]['pchange']) for s in SEEDS for K in KS)
        e = {('randT', 'lin'): 7, ('scalarK-randT', 'lin'): 168}.get((pr, v), 0)
        chk(f'{pr} {v}: excluded zero-norm pairs', e, exc, 0)
        chk(f'{pr} {v}: number of (example, pass) pairs', 3_400_000, npairs, 0)


def sec43_indist(arms, t4):
    section('Section 4.3: in-distribution accuracy D')
    T4 = {v: {s: t4acc(t4[(v, s)]) for s in SEEDS} for v in VARS}
    for v, e in (('add', 100.00), ('lin', 100.00), ('mlp', 99.96)):
        chk(f'D_T4c {v}', e, np.mean([Dm(T4[v][s]) for s in SEEDS]))
    exp = {('add', 'multiT'): (97.73, (-2.27, -2.71, -1.97), -6.14), ('add', 'randT'): (97.87, (-2.13, -2.66, -1.70), -5.67),
           ('lin', 'multiT'): (93.99, (-6.01, -7.19, -5.01), -15.99), ('lin', 'randT'): (88.58, (-11.42, -12.55, -10.29), -29.22),
           ('mlp', 'multiT'): (84.93, (-15.03, -15.96, -14.13), -38.37), ('mlp', 'randT'): (83.33, (-16.63, -17.44, -15.93), -41.21)}
    for (v, sch), (D, dD, k3) in exp.items():
        a = arms[(sch, v)].acc
        chk(f'{v} {sch} D', D, np.mean([Dm(a[s]) for s in SEEDS]))
        ci = C.paired_ci([Dm(a[s]) - Dm(T4[v][s]) for s in SEEDS])
        chk_ci(f'{v} {sch} D - D_T4c', dD, ci, wins=0)
        ci3 = C.paired_ci([100 * (a[s][(3, 3)] - T4[v][s][(3, 3)]) for s in SEEDS])
        chk(f'{v} {sch} acc(3,3) - T4c', k3, ci3['mean'])
        chk(f'{v} {sch} acc(3,3) - T4c wins', 0, ci3['wins'], 0)


def sec44_plain(arms, t4):
    section("Section 4.4: T3's ex-plain-param reference")
    t3 = {r['seed']: r for r in V.builder('t3_extrap') if r.get('stage') == 'final' and r['arm'] == 'ex-plain-param'}
    r0 = t3[0]
    print(f'    T3 ex-plain-param: cfg {r0["cfg"]}, depth {r0.get("depth")}, params {r0.get("params")}, '
          f'{r0["opt"]} {r0["lr"]} {r0["steps"]}; seeds {sorted(t3)}')
    chk('plain-param params', 28614, r0['params'], 0)
    chk_true('plain-param recipe SGD 0.03 / 20,000', (r0['opt'], r0['lr'], r0['steps']) == ('sgd', 0.03, 20000))
    P3 = {s: 100 * np.mean([t3[s][f'test_K{K}'] for K in (4, 5, 6)]) for s in SEEDS}
    chk('plain P mean', 28.65, np.mean(list(P3.values())))
    chk('plain P sd', 1.24, np.std(list(P3.values())))
    exp = {('add', 'multiT'): (1.36, -0.10, 2.85), ('add', 'randT'): (0.94, -0.57, 2.51),
           ('lin', 'multiT'): (2.01, 0.68, 3.32), ('lin', 'randT'): (2.18, 1.04, 3.29),
           ('mlp', 'multiT'): (4.61, 3.05, 6.07), ('mlp', 'randT'): (4.70, 2.87, 6.40)}
    for (v, sch), e in exp.items():
        chk_ci(f'{v} {sch} - plain-param', e, C.paired_ci([Pm(arms[(sch, v)].acc[s]) - P3[s] for s in SEEDS]))
    for v, e in (('add', 40.40), ('lin', 68.13), ('mlp', 57.28)):
        chk(f'T4c {v} - plain-param', e, np.mean([Pm(t4acc(t4[(v, s)])) - P3[s] for s in SEEDS]))


def sec45_curves(arms, t4):
    section('Section 4.5: one hop per pass? (curves)')
    cr = [r for r in V.builder('t5_posthoc_curves') if r.get('kind') != 'reload']
    h4 = [r for r in V.builder('t4cd_hops') if r['protocol'] == 'final' and r['variant'] == 'add']
    chk('t4cd_hops final add nets', 10, len(h4), 0)
    exp = {('add', 'T4c'): (100.0, 0.0, 35.6, 25.5, 49.1, 4.9, 62.3, 0.5),
           ('add', 'multiT'): (99.9, 99.0, 92.8, 21.8, 43.3, 25.0, 41.2, 22.2),
           ('add', 'randT'): (99.9, 99.2, 93.7, 21.0, 43.8, 24.0, 42.2, 21.3),
           ('lin', 'multiT'): (99.7, 66.3, 55.4, 25.2, 34.8, 28.7, 30.0, 27.9),
           ('mlp', 'multiT'): (99.6, 57.9, 44.4, 27.8, 41.2, 24.7, 40.3, 22.6)}

    def a1(v, pr, K):
        if pr == 'T4c':
            return 100 * np.mean([r[f'acc_K{K}'][0] for r in h4])
        sel = [r for r in cr if r['protocol'] == pr and r['variant'] == v and r['K'] == K]
        assert len(sel) == 10
        return 100 * np.mean([r['acc_T'][0] for r in sel])
    for (v, pr), vals in exp.items():
        for K, e in zip(KS, vals):
            chk(f'{v} {pr} acc(K={K}, T=1)', e, a1(v, pr, K), 1)
    dd = max(abs(a1(v, 'randT', K) - a1(v, 'multiT', K)) for v in ('lin', 'mlp') for K in KS)
    chk_true('lin and mlp randT within 3 points of multiT at T = 1', dd <= 3, f'max {dd:.2f}')
    for pr, e in (('multiT', 94.7), ('randT', 95.6)):
        sel = [r for r in cr if r['protocol'] == pr and r['variant'] == 'add']
        chk(f'add {pr} same-as-T12 at T = 1', e, 100 * np.mean([r['same_as_T12'][0] for r in sel]), 1)
    for pr, e, sd in (('multiT', -0.038, 0.041), ('randT', -0.028, 0.034)):
        al = [arms[(pr, 'add')].run[s]['alpha'] for s in SEEDS]
        chk(f'add {pr} alpha mean', e, np.mean(al), 3)
        chk(f'add {pr} alpha sd', sd, np.std(al), 3)
    chk('T4c alpha mean', 0.714, np.mean([t4[('add', s)]['alpha'] for s in SEEDS]), 3)
    sel = [r for r in cr if r['protocol'] == 'multiT' and r['variant'] == 'lin' and r['K'] == 3]
    curve = 100 * np.mean([r['acc_T'] for r in sel], 0)
    for TT, e in ((1, 55.4), (2, 75.5), (3, 84.0), (4, 84.3), (12, 84.9)):
        chk(f'lin multiT K=3 acc at T={TT}', e, curve[TT - 1], 1)
    sk, skp = [], []
    for v in ('lin', 'mlp'):
        for pr in SCH + ('scalarK-multiT', 'scalarK-randT'):
            sel = [r for r in cr if r['protocol'] == pr and r['variant'] == v]
            x = 100 * np.mean([r['same_as_T12'][r['K'] - 1] for r in sel])
            sk.append(x)
            if pr in SCH:
                skp.append(x)
    chk('lin/mlp same-as-T12 at T = K (all 8 lin/mlp arms incl. scalarK): min', 95.2, min(sk), 1)
    chk('lin/mlp same-as-T12 at T = K (all 8 lin/mlp arms incl. scalarK): max', 96.3, max(sk), 1)
    print(f'    NOTE: the 4 primary lin/mlp arms alone give {min(skp):.1f}-{max(skp):.1f}; 95.2 is mlp scalarK-multiT')
    for v, key, e4, e5, et in (('lin', 'path_F_norm', 7.16, 7.10, 6.59), ('mlp', 'path_G2_norm', 4.26, 4.22, 4.58)):
        chk(f'{v} multiT {key}', e4, np.mean([arms[('multiT', v)].run[s][key] for s in SEEDS]))
        chk(f'{v} randT {key}', e5, np.mean([arms[('randT', v)].run[s][key] for s in SEEDS]))
        chk(f'{v} T4c {key}', et, np.mean([t4[(v, s)][key] for s in SEEDS]))
    ag = {}
    for (pr, v), a in arms.items():
        if pr.startswith('check'):
            continue
        ag[(pr, v)] = 100 * np.mean([a.agree[s][(K, K + 1)] for s in SEEDS for K in (1, 2, 3)])
    prim = [ag[(s_, v)] for s_ in SCH for v in VARS]
    chk('K 1-3, T = K+1: share = pi^(K+1)(s), all 10 T5 arms min', 0.8, min(ag.values()), 1)
    chk('K 1-3, T = K+1: share = pi^(K+1)(s), all 10 T5 arms max', 8.1, max(ag.values()), 1)
    print(f'    NOTE: the 6 primary arms alone give {min(prim):.2f}-{max(prim):.2f}; 8.1 is mlp scalarK-randT')
    for pr, e1, e3 in (('multiT', 92.8, 93.86), ('randT', 93.7, 94.33)):
        chk(f'summary add {pr} acc(3,1)', e1, a1('add', pr, 3), 1)
        chk(f'summary add {pr} acc(3,3)', e3, mean_over_seeds(arms[(pr, 'add')].acc, (3, 3)))


def sec46_hops(arms):
    section('Section 4.6: K-bit probe (hops)')
    hr = [r for r in V.builder('t5_hops') if r.get('kind') != 'reload']
    exp = {('add', 'multiT'): (30.70, 44.3, 8.1, 93.9, 93.86), ('add', 'randT'): (30.48, 45.7, 8.2, 94.3, 94.33),
           ('lin', 'multiT'): (30.84, 45.8, 8.1, 84.8, 84.01), ('lin', 'randT'): (31.30, 44.3, 9.4, 71.5, 70.78),
           ('mlp', 'multiT'): (33.04, 42.2, 7.4, 61.9, 61.53), ('mlp', 'randT'): (33.22, 41.8, 7.8, 58.5, 58.68)}
    best_all = []
    for pr in ('multiT', 'randT', 'scalarK-multiT', 'scalarK-randT'):
        for v in VARS:
            sel = [r for r in hr if r['protocol'] == pr and r['variant'] == v]
            if not sel:
                continue
            un = [r for r in sel if r['K'] >= 4 and r['probe'] == 'normal' and r['T'] == r['K']]
            k3 = [r for r in sel if r['K'] >= 4 and r['probe'] == 'Kbit_set_to_3']
            assert len(un) == 50 and len(k3) == 50, (pr, v, len(un), len(k3))
            acc = 100 * np.mean([r['acc'] for r in un])
            # my own check of acc against the eval rows
            acc_ev = 100 * np.mean([arms[(pr, v)].acc[s][(K, K)] for s in SEEDS for K in range(4, 9)])
            best = 100 * max(np.mean([r['share_pi_h'][h] for r in un]) for h in range(12))
            best_all.append(best)
            none = 100 * np.mean([r['none_share'] for r in un])
            p3 = 100 * np.mean([r['share_pi_h'][2] for r in k3])
            if (v, pr) in exp:
                e = exp[(v, pr)]
                chk(f'{v} {pr} = pi^K(s) on K 4-8', e[0], acc)
                chk(f'{v} {pr} = pi^K(s) equals eval-row mean', e[0], acc_ev)
                chk(f'{v} {pr} best single h', e[1], best, 1)
                chk(f'{v} {pr} on none of pi^1..12', e[2], none, 1)
                chk(f'{v} {pr} K bit set to 3: = pi^3(s)', e[3], p3, 1)
                chk(f'{v} {pr} acc at K = 3', e[4], mean_over_seeds(arms[(pr, v)].acc, (3, 3)))
            else:
                print(f'    {v} {pr}: best single h {best:.1f}, K bit 3 -> pi^3 {p3:.1f}')
    chk('summary: best single h, min over all 10 T5 arms', 39.1, min(best_all), 1)
    chk('summary: best single h, max over all 10 T5 arms', 48.5, max(best_all), 1)
    prim = [best_all[i] for i in range(6)]
    print(f'    best single h over the 6 primary arms only: {min(prim):.1f}-{max(prim):.1f} (table 4.6 range)')


def sec47_scalark(arms):
    section('Section 4.7: scalarK')
    exp = {('lin', 'multiT'): ((0.40, 0.20, 0.60, 9), (30.73, 29.70, 31.90), (0.12, -0.12, 0.38, 6), (0.07, -1.47, 1.41, 6)),
           ('mlp', 'multiT'): ((0.90, 0.69, 1.11, 10), (33.25, 31.88, 34.70), (0.02, -0.17, 0.24, 4), (-0.02, -1.65, 1.63, 6)),
           ('lin', 'randT'): ((0.55, 0.38, 0.75, 10), (31.84, 31.05, 32.70), (0.13, -0.16, 0.44, 6), (1.00, 0.03, 1.95, 7)),
           ('mlp', 'randT'): ((1.01, 0.80, 1.19, 10), (32.84, 31.80, 33.84), (0.10, -0.19, 0.37, 5), (-0.52, -2.45, 1.22, 5))}
    for (v, sch), (eH, eP, edH, edP) in exp.items():
        a = arms[(f'scalarK-{sch}', v)].acc
        b = arms[(sch, v)].acc
        H = [Hm(a[s]) for s in SEEDS]
        P = [Pm(a[s]) for s in SEEDS]
        chk_ci(f'{v} scalarK-{sch} H', eH[:3], C.paired_ci(H), wins=eH[3])
        chk_ci(f'{v} scalarK-{sch} P', eP, C.paired_ci(P))
        chk_ci(f'{v} scalarK-{sch} - one-hot H', edH[:3], C.paired_ci([H[i] - Hm(b[s]) for i, s in enumerate(SEEDS)]),
               wins=edH[3])
        chk_ci(f'{v} scalarK-{sch} - one-hot P', edP[:3], C.paired_ci([P[i] - Pm(b[s]) for i, s in enumerate(SEEDS)]),
               wins=edP[3])
        thr = {'lin': 87.10, 'mlp': 77.35}[v]
        chk_true(f'{v} scalarK-{sch}: meets numeric (i), not (ii)', np.mean(H) >= -5 and np.mean(P) < thr)
        r0 = arms[(f'scalarK-{sch}', v)].run[0]
        chk_true(f'{v} scalarK-{sch}: d_in 51, input onehot+scalarK, recipe = T4c pick',
                 r0['d_in'] == 51 and r0['input'] == 'onehot+scalarK')


def sec48_nokbit(arms):
    section('Section 4.8: K bit zeroed on unseen K')
    out = {}
    for (pr, v), a in sorted(arms.items()):
        if pr.startswith('check'):
            continue
        Pz = [100 * np.mean([a.run[s][f'test_K{K}_noKbit'] for K in (4, 5, 6)]) for s in SEEDS]
        P = [Pm(a.acc[s]) for s in SEEDS]
        out[(pr, v)] = C.paired_ci([x - y for x, y in zip(Pz, P)])
        print(f'    {v} {pr}: {out[(pr, v)]["mean"]:+.2f} [{out[(pr, v)]["lo"]:+.2f}, {out[(pr, v)]["hi"]:+.2f}]')
    chk_ci('mlp scalarK-multiT noKbit', (1.42, 0.53, 2.28), out[('scalarK-multiT', 'mlp')])
    chk_ci('mlp scalarK-randT noKbit', (2.05, 1.49, 2.71), out[('scalarK-randT', 'mlp')])
    rest = {k: c for k, c in out.items() if k not in (('scalarK-multiT', 'mlp'), ('scalarK-randT', 'mlp'))}
    chk('other arms noKbit min mean', -0.34, min(c['mean'] for c in rest.values()))
    chk('other arms noKbit max mean', 0.87, max(c['mean'] for c in rest.values()))
    chk_true('other arms: every CI includes 0', all(c['lo'] <= 0 <= c['hi'] for c in rest.values()),
             str({f'{k[1]} {k[0]}': (round(c['lo'], 2), round(c['hi'], 2)) for k, c in rest.items()
                  if not c['lo'] <= 0 <= c['hi']}))


def sec49_long(arms, t4):
    section('Section 4.9: 20,000 steps (post hoc)')
    rr = V.builder('t5_posthoc_long')
    exp = {('lin', 'multiT'): (99.59, (0.05, 0.00, 0.15), (28.83, 27.70, 30.13), (-67.95, -69.25, -66.23, 0), (-1.84, -2.42, -1.24)),
           ('mlp', 'multiT'): (99.98, (0.01, 0.00, 0.03), (32.65, 30.79, 34.77), (-53.29, -55.57, -51.05, 0), (-0.62, -2.00, 0.98)),
           ('mlp', 'randT'): (97.42, (0.26, 0.01, 0.72), (30.86, 29.36, 32.57), (-55.07, -56.98, -53.23, 0), (-2.49, -3.75, -1.27)),
           ('lin', 'randT'): (17.39, (0.00,), (17.07,), (-79.71,), (-13.76,))}
    for (v, sch), (D, eH, eP, edP, ed5) in exp.items():
        acc, runs = {}, {}
        for r in rr:
            if r['protocol'] != f'long20k-{sch}' or r['variant'] != v:
                continue
            if r['kind'] == 'eval':
                acc.setdefault(r['steps'], {}).setdefault(r['seed'], {})[(r['K'], r['T'])] = r['test_acc']
            elif r['kind'] == 'run':
                runs[(r['steps'], r['seed'])] = r
        A, A5 = acc[20000], acc[5000]
        P4 = [Pm(t4acc(t4[(v, s)])) for s in SEEDS]
        H = [Hm(A[s]) for s in SEEDS]
        P = [Pm(A[s]) for s in SEEDS]
        lab = f'long {v} {sch}'
        chk(lab + ' D', D, np.mean([Dm(A[s]) for s in SEEDS]))
        if len(eH) == 3:
            chk_ci(lab + ' H', eH, C.paired_ci(H))
            chk_ci(lab + ' P', eP, C.paired_ci(P))
            chk_ci(lab + ' P - P_T4c', edP[:3], C.paired_ci([p - q for p, q in zip(P, P4)]), wins=0)
            chk_ci(lab + ' P(20k) - P(5k)', ed5, C.paired_ci([P[i] - Pm(A5[s]) for i, s in enumerate(SEEDS)]))
        else:
            chk(lab + ' H', eH[0], np.mean(H))
            chk(lab + ' P', eP[0], np.mean(P))
            chk(lab + ' P - P_T4c', edP[0], np.mean([p - q for p, q in zip(P, P4)]))
            chk(lab + ' P(20k) - P(5k)', ed5[0], np.mean([P[i] - Pm(A5[s]) for i, s in enumerate(SEEDS)]))
        div = sum(runs[(20000, s)]['diverged'] for s in SEEDS)
        chk(lab + ' diverged', 5 if (v, sch) == ('lin', 'randT') else 0, div, 0)
        if (v, sch) == ('lin', 'randT'):
            ok = [s for s in SEEDS if not runs[(20000, s)]['diverged']]
            vals = [100 * runs[(20000, s)]['val'] for s in ok]
            Fs = [runs[(20000, s)]['path_F_norm'] for s in ok]
            chk(lab + ' non-diverged val min', 16.52, min(vals))
            chk(lab + ' non-diverged val max', 22.25, max(vals))
            chk(lab + ' non-diverged |F| min', 62, min(Fs), 0)
            chk(lab + ' non-diverged |F| max', 124, max(Fs), 0)
            maj = [100 * r['majority'] for r in rr if r['protocol'] == 'long20k-randT' and r['kind'] == 'eval'
                   and r['steps'] == 20000 and r['T'] == r['K'] and r['K'] <= 6]
            print(f'    majority-class rate of the test sets, all seeds, K 1-6: {min(maj):.2f}-{max(maj):.2f} '
                  f'(RESULT: 17.30-17.54, which are seed means per K)')
            print(f'    per seed (diverged, val %, |F|): ' + '; '.join(
                f"{s}: {runs[(20000, s)]['diverged']}, {100 * runs[(20000, s)]['val']:.2f}, "
                f"{runs[(20000, s)]['path_F_norm']}" for s in SEEDS))
    # costs of the long runs
    for (v, sch), e in ((('lin', 'multiT'), '8.887e+11'), (('mlp', 'multiT'), '1.046e+12'), (('lin', 'randT'), '4.365e+11'),
                        (('mlp', 'randT'), '5.308e+11')):
        r = [r for r in rr if r['protocol'] == f'long20k-{sch}' and r['variant'] == v and r['kind'] == 'run'
             and r['steps'] == 20000][0]
        chk_g(f'long {v} {sch} training MACs per run', e, r['train_macs'], '.4g')


def sec5_costs(arms, t4):
    section('Section 5: costs (from freshly built frozen modules and from the rows)')
    import t3_extrap as E
    for v, P_, d_in in (('add', 20295, 50), ('lin', 24390, 50), ('mlp', 28614, 50), ('lin', 24454, 51), ('mlp', 28678, 51)):
        m = E.make_loop(v, 2, 3, 3, 0, d_in)
        chk(f'{v} d_in {d_in} params (fresh module)', P_, sum(p.numel() for p in m.parameters()), 0)
    exp_macs = {('add', 50): (19968, 8192, 44544, 60928), ('lin', 50): (19968, 12288, 56832, 81408),
                ('mlp', 50): (19968, 16384, 69120, 101888), ('lin', 51): (20032, 12288, None, None),
                ('mlp', 51): (20032, 16384, None, None)}
    for (v, d_in), (m1, per, m4, m6) in exp_macs.items():
        m = E.make_loop(v, 2, 3, 3, 0, d_in)
        chk(f'{v} d_in {d_in} MACs at T=1', m1, m.macs(1), 0)
        chk(f'{v} d_in {d_in} MACs per extra pass', per, m.macs(2) - m.macs(1), 0)
        if m4:
            chk(f'{v} MACs at T=4', m4, m.macs(4), 0)
            chk(f'{v} MACs at T=6', m6, m.macs(6), 0)
    # training MACs per example: my own formula
    post = 64 * 64 * 2 + 64 * 6
    chk('one read-out (layers 4, 5, output) MACs', 8576, post, 0)
    expt = {('multiT', 'add'): (95232, '7.314e+11'), ('randT', 'add'): (44543, '3.421e+11'),
            ('multiT', 'lin'): (115712, '2.222e+11'), ('randT', 'lin'): (56832, '1.091e+11'),
            ('multiT', 'mlp'): (136192, '2.615e+11'), ('randT', 'mlp'): (69121, '1.327e+11'),
            ('scalarK-multiT', 'lin'): (115776, '2.223e+11'), ('scalarK-randT', 'lin'): (56896, '1.092e+11'),
            ('scalarK-multiT', 'mlp'): (136256, '2.616e+11'), ('scalarK-randT', 'mlp'): (69185, '1.328e+11')}
    mts = []
    for (pr, v), (pe, run_) in expt.items():
        a = arms[(pr, v)]
        d_in = 51 if pr.startswith('scalarK') else 50
        m = E.make_loop(v, 2, 3, 3, 0, d_in)
        if pr.endswith('multiT'):
            mine = np.mean([m.macs(K + 4) + 4 * post for K in (1, 2, 3)])
        else:
            mT = a.run[0]['train_mean_T']                  # the table reports seed 0's row
            mts.append(np.mean([a.run[s]['train_mean_T'] for s in SEEDS]))     # realised mean per arm
            # my own realised mean of K + e from e_counts: E[K] = 2 exactly? no: use the recorded mean passes
            mine = m.macs(1) + (mT - 1) * (m.macs(2) - m.macs(1))
        chk(f'{pr} {v} training MACs per example (mine)', pe, mine, 0)
        chk(f'{pr} {v} training MACs per example (row, seed 0)', pe, a.run[0]['train_macs_per_example'], 0)
        chk_g(f'{pr} {v} training MACs per run', run_, np.mean([a.run[s]['train_macs'] for s in SEEDS]), '.4g')
        steps = a.run[0]['steps']
        chk_true(f'{pr} {v} train_macs = 3 x per-example x 128 x steps',
                 all(abs(a.run[s]['train_macs'] - 3 * a.run[s]['train_macs_per_example'] * 128 * steps) < 1 for s in SEEDS))
    chk('realised mean K + e per arm (mean over seeds) min', 3.9996, min(mts), 4)
    chk('realised mean K + e per arm (mean over seeds) max', 3.9998, max(mts), 4)
    allT = [a.run[s]['train_mean_T'] for (pr, v), a in arms.items() if pr.endswith('randT') and pr != 'check-randT-e0'
            for s in SEEDS]
    print(f'    NOTE: per seed the realised mean of K + e is {min(allT):.4f}-{max(allT):.4f}; the table gives seed 0 values')
    for v, pe, run_ in (('add', 28160, '2.163e+11'), ('lin', 32256, '6.193e+10'), ('mlp', 36352, '6.98e+10')):
        chk(f'T4c {v} training MACs per example', pe, t4[(v, 0)]['macs'], 0)
        chk_g(f'T4c {v} training MACs per run', run_, t4[(v, 0)]['train_macs'], '.4g')
    el = [a.run[s]['elapsed_s'] for (pr, v), a in arms.items() if not pr.startswith('check') for s in SEEDS]
    chk('training time per stack (run rows) min', 22, min(el), 0)
    chk('training time per stack (run rows) max', 143, max(el), 0)
    ratios = []
    for (pr, v), a in arms.items():
        if pr in SCH:
            mT = {kt[1]: m_ for kt, m_ in a.macs.items()}
            ratios.extend(mT[K + 4] / mT[K] for K in KS)
    chk('MACs ratio T = K+4 vs T = K min', 1.42, min(ratios))
    chk('MACs ratio T = K+4 vs T = K max', 4.28, max(ratios))


def sec6_fail(arms):
    section('Section 6: divergences and failures')
    main_div = sum(a.run[s]['diverged'] for (pr, v), a in arms.items() if not pr.startswith('check') for s in a.run)
    n_main = sum(len(a.run) for (pr, v), a in arms.items() if not pr.startswith('check'))
    chk('main and scalarK runs', 100, n_main, 0)
    chk('main and scalarK diverged', 0, main_div, 0)
    n_chk = sum(len(a.run) for (pr, v), a in arms.items() if pr.startswith('check'))
    chk('check runs', 60, n_chk, 0)
    chk('check runs diverged', 0, sum(a.run[s]['diverged'] for (pr, v), a in arms.items() if pr.startswith('check')
                                       for s in a.run), 0)
    nf = sum(not x for a in arms.values() for s in a.fin for x in a.fin[s].values())
    tf = sum(not a.trace[s][K]['trace_finite'] for a in arms.values() for s in a.trace for K in a.trace[s])
    chk('non-finite test cells (main, scalarK, checks)', 0, nf, 0)
    chk('non-finite traces (main, scalarK, checks)', 0, tf, 0)
    rr = V.builder('t5_posthoc_long')
    for sch in SCH:
        for v in ('lin', 'mlp'):
            d = sum(r['diverged'] for r in rr if r['kind'] == 'run' and r['steps'] == 20000 and
                    r['protocol'] == f'long20k-{sch}' and r['variant'] == v)
            print(f'    long20k-{sch} {v}: diverged {d} of 10')


def figures_csv(arms, t4):
    section('Figure data equal the JSONL')
    T4 = {v: {s: t4acc(t4[(v, s)]) for s in SEEDS} for v in VARS}
    n, bad = 0, 0
    with open(os.path.join(ROOT, 'figures', 't5_acc_heatmaps.csv')) as f:
        for row in csv.DictReader(f):
            v, pr, K, TT = row['variant'], row['arm'], int(row['K']), int(row['T'])
            src = T4[v] if pr == 'T4c' else arms[(pr, v)].acc
            x = mean_over_seeds(src, (K, TT))
            n += 1
            bad += abs(x - float(row['acc_mean'])) > 1e-9
    chk('t5_acc_heatmaps.csv rows that differ from the JSONL', 0, bad, 0)
    print(f'    rows checked {n}')
    n, bad = 0, 0
    with open(os.path.join(ROOT, 'figures', 't5_pchange.csv')) as f:
        for row in csv.DictReader(f):
            v, pr, K, t = row['variant'], row['arm'], int(row['K']), int(row['t'])
            arr = [t4[(v, s)][f'pchange_K{K}'][t - 1] if pr == 'T4c' else arms[(pr, v)].trace[s][K]['pchange'][t - 1]
                   for s in SEEDS]
            n += 1
            bad += abs(np.mean(arr) - float(row['pchange_mean'])) > 1e-12 * max(1, abs(np.mean(arr)))
    chk('t5_pchange.csv rows that differ from the JSONL', 0, bad, 0)
    print(f'    rows checked {n}')


def spec_fields(arms):
    section('SPEC conformity of the stored configuration (every run row)')
    for (pr, v), a in sorted(arms.items()):
        for s in SEEDS:
            r = a.run[s]
            ok = (r['i'], r['j'], r['c'], r['depth'], r['width'], r['batch'], r['stream_seed']) == (2, 3, 0, 5, 64, 128, 70000 + s)
            ok &= (r['alpha0'] == 1.0) if v == 'add' else (r['alpha0'] is None)
            if r['scheme'] == 'randT':
                ok &= r['e_seed'] == 71000 + s and r['e_max'] == 4
                ok &= r['e_forced_zero'] == (pr == 'check-randT-e0')
            else:
                ok &= r['readout_offsets'] == [0, 1, 2, 3, 4]
                ok &= r['readout_weights'] == ([1.0, 0.0, 0.0, 0.0, 0.0] if pr == 'check-multiT-w0' else [0.2] * 5)
            if not ok:
                chk_true(f'{pr} {v} s{s} configuration', False)
                break
        else:
            chk_true(f'{pr} {v}: configuration fields as SPEC (pair, width, depth, batch, stream, e seed / read-outs)', True)
        # e counts of randT runs: uniform and plausible
        if a.run[0]['scheme'] == 'randT' and pr != 'check-randT-e0':
            ec = np.array([a.run[s]['e_counts'] for s in SEEDS])
            st = a.run[0]['steps']
            chk_true(f'{pr} {v}: e counts sum to 128 x steps per seed, each share within 0.19-0.21',
                     all(ec[i].sum() == 128 * st for i in range(10)) and ((ec / ec.sum(1, keepdims=True)) > 0.19).all()
                     and ((ec / ec.sum(1, keepdims=True)) < 0.21).all())


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    names = ('t5_multiT', 't5_randT', 't5_check_multiT', 't5_check_randT')
    arms = load_arms(names)
    t4 = t4c()
    assert len(t4) == 40
    sec1_records()
    spec_fields(arms)
    sec2_checks(arms, t4)
    sec3_primary(arms, t4)
    sec41_acc(arms, t4)
    sec42_trace(arms, t4)
    sec43_indist(arms, t4)
    sec44_plain(arms, t4)
    sec45_curves(arms, t4)
    sec46_hops(arms)
    sec47_scalark(arms)
    sec48_nokbit(arms)
    sec49_long(arms, t4)
    sec5_costs(arms, t4)
    sec6_fail(arms)
    figures_csv(arms, t4)
    section(f'SUMMARY: {N_CHECK} checks, {len(MISMATCH)} mismatches')
    for m in MISMATCH:
        print('  ' + m)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
