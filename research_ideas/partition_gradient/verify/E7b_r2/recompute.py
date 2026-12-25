"""Review round 2 of RESULT_E7b.md: recompute every number in the RESULT from the JSONL records.

Independent of code/e7b_analyze.py (does not import it or e7b_lib). Uses only common.read_jsonl and
common.paired_ci (the frozen test bed, which defines the marks). Parses the markdown tables of
RESULT_E7b.md and compares each cell with the recomputed value; text numbers are checked one by one.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E7b_r2/recompute.py
Output: verify/E7b_r2/recompute_out.txt (also printed).
"""
import json
import math
import os
import re
import sys
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
BETAS = [1 / 32, 0.05, 0.1, 0.2]
BN = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1', 0.2: '0.2'}
NB = {v: k for k, v in BN.items()}
SHAPES = {'digits10': [(64, 64)] * 5 + [(10, 64)],
          'planted': [(64, 20)] + [(64, 64)] * 4 + [(1, 64)],
          'global': [(64, 20)] + [(64, 64)] * 4 + [(1, 64)]}
DIN = {'digits10': 64, 'planted': 20, 'global': 20}
NOUT = {'digits10': 10, 'planted': 1, 'global': 1}
LOWRANK_PREC = {'kfac-W': 'fp32', 'kfac-W-lg': 'fp32', 'seed+svd-dW': 'fp32', 'seed+act-dW': 'fp32',
                'seed+grad-dW': 'fp32', 'seed+kfac-dW': 'fp32', 'seed+kfac-dW-lg': 'fp32',
                'seed+kfac-dW-q8': 'int8', 'seed+kfac-dW-q4': 'int4'}
FT_ARMS = ['kfac-W', 'kfac-W-lg', 'seed+kfac-dW', 'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4']

OUT = []
CHECKS = []  # (label, ok, detail)


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def check(label, ok, detail=''):
    CHECKS.append((label, bool(ok), detail))
    if not ok:
        say(f'MISMATCH: {label} :: {detail}')


# ----------------------------------------------------------------------------- my own byte formulas

def comp_bytes(m, n, prec):
    if prec == 'fp32':
        return 4 * (m + n)
    if prec == 'int8':
        return m + n + 8
    if prec == 'int4':
        return (m + 1) // 2 + (n + 1) // 2 + 8  # D4 (each vector packed separately)
    raise ValueError(prec)


def sparse_bytes(m, n, k):
    if k == 0:
        return 0
    bits = math.ceil(math.log2(m * n))
    return 4 * k + min(math.ceil(m * n / 8), math.ceil(k * bits / 8))


def sign_bytes(shapes):
    return 8 + sum(math.ceil(m * n / 8) + 4 for m, n in shapes)


def budget_of(task, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in SHAPES[task]) + 1e-9))


def dense_values(d_in, w, n_out):
    return d_in * w + 4 * w * w + w * n_out


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci, wins=True):
    s = f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}]"
    return s + (f" {ci['wins']}/{ci['n']}" if wins else '')


# ----------------------------------------------------------------------------- parse RESULT

RES = open(os.path.join(ROOT, 'RESULT_E7b.md')).read()
RLINES = RES.split('\n')


def tables_after(header):
    """All tables whose header line (stripped) equals `header`; each = list of rows (list of cells)."""
    out = []
    for i, l in enumerate(RLINES):
        if l.strip() == header:
            rows = []
            j = i + 2
            while j < len(RLINES) and RLINES[j].strip().startswith('|'):
                rows.append([c.strip() for c in RLINES[j].strip().strip('|').split('|')])
                j += 1
            out.append(rows)
    if not out:
        say(f'TABLE NOT FOUND: {header}')
    return out


NUM = r'[+-]?\d+\.\d+'
CIRE = re.compile(rf'({NUM}) \[({NUM}), ({NUM})\](?: (\d+)/(\d+))?')


def decimals(s):
    return len(s.split('.')[1]) if '.' in s else 0


def close(claimed_str, value):
    """Claimed number string vs computed value: equal within the rounding of the claimed number."""
    c = float(claimed_str)
    tol = 0.5 * 10 ** (-decimals(claimed_str)) + 1e-9
    return abs(c - value) <= tol


def check_ci_cell(label, cell, ci, need_mark=None):
    m = CIRE.search(cell)
    if not m:
        check(label, False, f'cannot parse CI in cell {cell!r}')
        return
    ok = close(m.group(1), ci['mean']) and close(m.group(2), ci['lo']) and close(m.group(3), ci['hi'])
    if m.group(4) is not None:
        ok = ok and int(m.group(4)) == ci['wins'] and int(m.group(5)) == ci['n']
    mk = re.search(r'(WORKS|FAILS|UNCLEAR)', cell)
    if mk:
        ok = ok and mk.group(1) == mark(ci)
    if need_mark is not None:
        ok = ok and need_mark.replace('*', '') == mark(ci)
    check(label, ok, f'RESULT {cell!r} (mark {need_mark}) vs computed {fmt(ci)} {mark(ci)}')


def check_num(label, claimed, value):
    ok = close(str(claimed), value) if isinstance(claimed, str) else abs(claimed - value) < 1e-9
    check(label, ok, f'RESULT {claimed} vs computed {value}')


def check_eq(label, claimed, value):
    check(label, claimed == value, f'RESULT {claimed!r} vs computed {value!r}')


def main(argc: int, *argv: str) -> int:
    # ----------------------------------------------------------------------------- load data

    fin = C.read_jsonl('e7b_posthoc_final')
    tun = C.read_jsonl('e7b_posthoc_tune')
    small = C.read_jsonl('e7b_small')
    lora = C.read_jsonl('e7b_lora')
    ck = C.read_jsonl('e7b_r1_checks')
    e6c = C.read_jsonl('e6c_kfac')
    e6d = C.read_jsonl('e6d_alloc')

    P = defaultdict(dict)       # (task, beta, arm) -> {seed: test}
    ROWS = defaultdict(dict)    # (task, beta, arm) -> {seed: row}
    for r in fin:
        if r['kind'] == 'posthoc':
            P[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
            ROWS[(r['task'], r['beta'], r['arm'])][r['seed']] = r
        elif r['kind'] == 'full':
            P[(r['task'], None, 'full')][r['seed']] = r['test']
        elif r['kind'] == 'ft_final':
            P[(r['task'], r['beta'], f"ft{r['R']}")][r['seed']] = r['test']
            ROWS[(r['task'], r['beta'], f"ft{r['R']}")][r['seed']] = r
    for r in small:
        if r['kind'] == 'final':
            P[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
            ROWS[(r['task'], r['beta'], r['arm'])][r['seed']] = r
        elif r['kind'] == 'rival':
            P[(r['task'], r['beta'], f"small-dense+{r['R']}")][r['seed']] = r['test']
            ROWS[(r['task'], r['beta'], f"small-dense+{r['R']}")][r['seed']] = r
    for r in lora:
        if r['kind'] == 'final':
            P[(r['task'], r['beta'], 'lora-scratch')][r['seed']] = r['test']
            ROWS[(r['task'], r['beta'], 'lora-scratch')][r['seed']] = r


    def acc(task, beta, arm):
        v = P[(task, beta, arm)]
        assert len(v) == 10 and sorted(v) == list(range(10)), (task, beta, arm, sorted(v))
        return float(np.mean([v[s] for s in range(10)]))


    def D(task, beta_a, arm_a, beta_b, arm_b):
        a, b = P[(task, beta_a, arm_a)], P[(task, beta_b, arm_b)]
        assert sorted(a) == sorted(b) == list(range(10)), (task, arm_a, arm_b)
        return C.paired_ci([100 * (a[s] - b[s]) for s in range(10)])


    def Dd(task, beta, a, b):
        return D(task, beta, a, beta, b)


    # ----------------------------------------------------------------------------- 0. picks re-derived (val, tuning seeds)

    say('# Review round 2 of RESULT_E7b.md: recompute from the JSONL\n')
    say('## 0. Picks re-derived from tuning rows (val only)\n')
    ftt = [r for r in tun if r['kind'] == 'ft_tune']
    check_eq('no tuning ft row has a test field', 0, sum('test' in r for r in ftt))
    check_eq('no tuning posthoc row has a non-null test', 0,
             sum(r.get('test') is not None for r in tun if r['kind'] == 'posthoc'))
    check_eq('tuning seeds of tune file', [100, 101, 102], sorted({r['seed'] for r in tun}))
    MYPICK = {}
    for t in TASKS:
        for b in BETAS:
            for R in (250, 1000):
                best = None
                for a in FT_ARMS:
                    for lr in (0.001, 0.003, 0.01):
                        vs = [r['val_by_R'][str(R)] for r in ftt if r['task'] == t and r['beta'] == b and r['arm'] == a
                              and r['lr'] == lr]
                        assert len(vs) == 3
                        v = float(np.mean(vs))
                        if best is None or v > best[0] + 1e-15:
                            best = (v, a, lr)
                # ties within 1e-15 of the best: list them
                ties = []
                for a in FT_ARMS:
                    for lr in (0.001, 0.003, 0.01):
                        v = float(np.mean([r['val_by_R'][str(R)] for r in ftt if r['task'] == t and r['beta'] == b
                                           and r['arm'] == a and r['lr'] == lr]))
                        if abs(v - best[0]) < 1e-12:
                            ties.append((a, lr))
                MYPICK[(t, b, R)] = (best[1], best[2], best[0], ties)
    recpick = {(r['task'], r['beta'], r['R']): r for r in fin if r['kind'] == 'ft_pick'}
    nagree = 0
    for k, (a, lr, v, ties) in MYPICK.items():
        rp = recpick[k]
        ok = (rp['arm'], rp['lr']) == (a, lr)
        nagree += ok
        check(f'ft pick {k}', ok, f"recorded {rp['arm']} {rp['lr']} vs mine {a} {lr} (ties {ties})")
        if len(ties) > 1:
            say(f'  tie at the best val in {k}: {ties} (picked {rp["arm"]} {rp["lr"]})')
    say(f'- +ft (arm, lr) picks re-derived: {nagree}/24 agree')
    # every ft_final uses the pick
    fff = [r for r in fin if r['kind'] == 'ft_final']
    ok = all((r['arm'], r['lr']) == (recpick[(r['task'], r['beta'], r['R'])]['arm'], recpick[(r['task'], r['beta'], r['R'])]['lr'])
             for r in fff)
    check('every ft_final row uses its recorded pick', ok)
    check_eq('ft_final count', 240, len(fff))
    check('ft_final seeds 0-9 x 3 tasks x 4 betas x 2 R', Counter((r['task'], r['beta'], r['R']) for r in fff) ==
          Counter({(t, b, R): 10 for t in TASKS for b in BETAS for R in (250, 1000)}))
    # post-hoc-only pick
    ph_agree = 0
    for k in MYPICK:
        t, b, R = k
        phv = {a: np.mean([r['posthoc_val'] for r in ftt if r['task'] == t and r['beta'] == b and r['arm'] == a
                           and r['lr'] == 0.001]) for a in FT_ARMS}
        best_ph = max(FT_ARMS, key=lambda a: phv[a])
        ph_agree += best_ph == recpick[k]['arm']
        check(f'posthoc_best_arm {k}', best_ph == recpick[k]['posthoc_best_arm'], f"{best_ph} vs {recpick[k]['posthoc_best_arm']}")
    say(f'- post-hoc-only pick agrees with joint pick: {ph_agree}/24')
    edge = sum(recpick[k]['lr'] in (0.001, 0.01) for k in recpick)
    say(f'- +ft lr at grid edge: {edge}/24')

    # small-dense / lora picks
    SDPICK = {}
    for rows, arms, lrs, sts in [(small, ['small-dense', 'small-dense-q8'], [0.01, 0.03, 0.1], [2000, 4000, 8000]),
                                 (lora, ['lora-scratch'], [0.003, 0.01, 0.03, 0.1], [4000, 8000])]:
        ts = [r for r in rows if r['kind'] == 'tune_seed']
        check(f'{arms} tune_seed seeds are tuning seeds', {r['seed'] for r in ts} == {100, 101, 102})
        check(f'{arms} tune_seed rows have no test', not any('test' in r for r in ts))
        for t in TASKS:
            for b in BETAS:
                for a in arms:
                    vals = {}
                    for lr in lrs:
                        for st in sts:
                            vs = [r['val'] for r in ts if r['task'] == t and r['beta'] == b and r['arm'] == a
                                  and r['lr'] == lr and r['steps'] == st]
                            if vs:
                                assert len(vs) == 3
                                vals[(lr, st)] = float(np.mean(vs))
                    if not vals:
                        continue
                    best = max(vals, key=lambda k: (vals[k], -lrs.index(k[0]), -sts.index(k[1])))
                    SDPICK[(t, b, a)] = best
                    pk = [r for r in rows if r['kind'] == 'pick' and r['task'] == t and r['beta'] == b and r['arm'] == a][0]
                    check(f'trained pick {t} {BN[b]} {a}', (pk['lr'], pk['steps']) == best, f"{pk['lr'], pk['steps']} vs {best}")
                    # final rows at the pick
                    fr = [r for r in rows if r['kind'] == 'final' and r['task'] == t and r['beta'] == b and r['arm'] == a]
                    check(f'final rows at pick {t} {BN[b]} {a}', len(fr) == 10 and all((r['lr'], r['steps']) == best for r in fr))
                    if a == 'small-dense':
                        rv = [r for r in rows if r['kind'] == 'rival' and r['task'] == t and r['beta'] == b]
                        check(f'rival rows {t} {BN[b]}', len(rv) == 20 and all(r['lr'] == best[0] and r['steps'] == best[1] + r['R']
                                                                              and r['picked_steps'] == best[1] for r in rv))
    say(f'- trained-arm picks re-derived: {len(SDPICK)} cells (mismatches reported above if any)')

    # ----------------------------------------------------------------------------- 1. counts, codes

    say('\n## 1. Row counts and code identities\n')
    for name, rows, n, code in [('e7b_posthoc_tune', tun, 1116, '8e9c112297135642'),
                                ('e7b_posthoc_final', fin, 1884, '8e9c112297135642'),
                                ('e7b_small', small, 1369, 'd706696faa3d1964'),
                                ('e7b_lora', lora, 390, 'd706696faa3d1964'),
                                ('e7b_r1_checks', ck, 39, '36f0e4edb2975f0c')]:
        check_eq(f'{name} rows', n, len(rows))
        check_eq(f'{name} code', {code}, {r.get('code') for r in rows})
        say(f'- {name}: {len(rows)} rows, code {sorted({r.get("code") for r in rows})}, errors {sum("error" in r for r in rows)}')
    ids = {'e7b_posthoc': C.code_identity(*[os.path.join(ROOT, 'code', f) for f in
                                            ('e7b_posthoc.py', 'common.py', 'e7b_lib.py', 'e6c_kfac.py')]),
           'e7b_small': C.code_identity(*[os.path.join(ROOT, 'code', f) for f in ('e7b_small.py', 'common.py', 'e7b_lib.py')]),
           'e7b_r1_checks': C.code_identity(*[os.path.join(ROOT, 'code', f) for f in
                                              ('e7b_r1_checks.py', 'common.py', 'e7b_lib.py', 'e7b_posthoc.py', 'e6c_kfac.py')])}
    say(f'- code identities of the scripts on disk now: {ids}')
    check_eq('posthoc code identity on disk', '8e9c112297135642', ids['e7b_posthoc'])
    check_eq('small code identity on disk', 'd706696faa3d1964', ids['e7b_small'])
    check_eq('r1 code identity on disk', '36f0e4edb2975f0c', ids['e7b_r1_checks'])
    errs = [r for r in fin + tun + small + lora + ck if 'error' in r]
    check('only the 3 lora infeasible rows have an error field',
          len(errs) == 3 and all(r['kind'] == 'infeasible' and r['beta'] == 1 / 32 for r in errs))
    tests_log = open(os.path.join(ROOT, 'logs', 'e7b_test_bytes.log')).read()
    check_eq('unit tests PASS lines', 53, tests_log.count('\nPASS') + (1 if tests_log.startswith('PASS') else 0))
    check('unit tests ALL PASS', 'ALL PASS' in tests_log and 'FAIL ' not in tests_log)

    # ----------------------------------------------------------------------------- 2. built-in checks

    say('\n## 2. Built-in checks\n')
    e6cfull = {(r['task'], r['seed']): r['test'] for r in e6c if r['kind'] == 'full'}
    fullrows = [r for r in fin if r['kind'] == 'full']
    check_eq('base nets equal e6c full test (my comparison)', 30, sum(e6cfull[(r['task'], r['seed'])] == r['test'] for r in fullrows))
    e6dk = {(r['task'], r['seed'], r['rho']): r for r in e6d if r['arm'] == 'kfac-greedy'}
    cd = [r for r in fin if r['kind'] == 'check_e6d']
    check_eq('E6d ranks 60/60 (my comparison)', 60, sum(r['ranks'] == e6dk[(r['task'], r['seed'], r['rho'])]['ranks'] for r in cd))
    check_eq('E6d test 60/60 (my comparison)', 60, sum(r['test'] == e6dk[(r['task'], r['seed'], r['rho'])]['test'] for r in cd))
    check_eq('step0 tune 648', 648, sum(r['val0'] == r['posthoc_val'] for r in ftt))
    check_eq('step0 final 240', 240, sum(r['val0'] == r['posthoc_val'] for r in fff))
    # step-0 val also equals the post-hoc row's val of the same (task, seed, beta, arm)
    phval = {(r['task'], r['seed'], r['beta'], r['arm']): r['val'] for r in fin + tun if r['kind'] == 'posthoc'}
    check_eq('ft posthoc_val equals posthoc row val (tune+final)', 888,
             sum(r['posthoc_val'] == phval[(r['task'], r['seed'], r['beta'], r['arm'])] for r in ftt + fff))
    nc = [r for r in small if r['kind'] == 'nest_check'][0]
    check('nest check equal', nc['val_nested'] == nc['val_separate'])

    # byte recount for every post-hoc row
    allph = [r for r in fin + tun if r['kind'] == 'posthoc']
    nfit = nover = nbyte_ok = 0
    overs = Counter()
    for r in allph:
        t, b, a = r['task'], r['beta'], r['arm']
        sh = SHAPES[t]
        bud = budget_of(t, b)
        if a in LOWRANK_PREC:
            prec = LOWRANK_PREC[a]
            seedb = 0 if a.startswith('kfac-W') else 8
            nb = seedb + sum(rk * comp_bytes(m, n, prec) for rk, (m, n) in zip(r['ranks'], sh))
            caps_ok = all(0 <= rk <= min(m, n) for rk, (m, n) in zip(r['ranks'], sh))
            # greedy termination: nothing more fits in any uncapped layer
            avail = bud - seedb
            used = nb - seedb
            term = all(rk >= min(m, n) or used + comp_bytes(m, n, prec) > avail for rk, (m, n) in zip(r['ranks'], sh))
            # rank-1 floor when it fits
            floor_fits = sum(comp_bytes(m, n, prec) for m, n in sh) <= avail
            floor_ok = (not floor_fits) or all(rk >= 1 for rk in r['ranks'])
            check(f'lowrank structure {t} {r["seed"]} {BN[b]} {a}', caps_ok and term and floor_ok,
                  f"ranks {r['ranks']} used {used} avail {avail} term {term} floor {floor_ok}")
        elif a == 'seed+sign-dW':
            nb = sign_bytes(sh)
        elif a == 'seed+sign+kfac-dW':
            sb = sign_bytes(sh)
            nb = sb + sum(rk * comp_bytes(m, n, 'fp32') for rk, (m, n) in zip(r['ranks'], sh))
            check(f'sign bytes {t} {a}', r['sign_bytes'] == sb)
        else:
            nb = 8 + sum(sparse_bytes(m, n, k) for k, (m, n) in zip(r['ks'], sh))
            check(f'index bytes {t} {r["seed"]} {BN[b]} {a}',
                  r['index_bytes'] == [sparse_bytes(m, n, k) - 4 * k for k, (m, n) in zip(r['ks'], sh)])
            # a global-threshold selection fills the budget: one more entry would not fit (checked loosely:
            # leftover smaller than one value plus its index bytes, i.e. < 4 + bitmap/coord increment)
        ok = nb == r['bytes'] and bud == r['budget'] and r['leftover'] == bud - nb
        nbyte_ok += ok
        check(f'bytes {t} {r["seed"]} {BN[b]} {a}', ok, f"recorded {r['bytes']} / {r['budget']} / {r['leftover']} vs {nb} / {bud}")
        if nb <= bud:
            nfit += 1
        else:
            nover += 1
            overs[(a, BN[b], t, nb - bud)] += 1
        check(f'bias bytes {t}', r['bias_bytes'] == 4 * sum(m for m, _ in sh))
    say(f'- post-hoc rows: {len(allph)}; bytes recount equal: {nbyte_ok}; fit the budget: {nfit}; over: {nover} {dict(overs)}')
    check_eq('1989 post-hoc rows', 1989, len(allph))
    check_eq('1950 fit', 1950, nfit)
    check_eq('39 over', 39, nover)
    check('all over rows are sign 1/32, 32 bytes', all(k[0] == 'seed+sign-dW' and k[1] == '1/32' and k[3] == 32 for k in overs))
    check_eq('sign digits10 bytes', 2672, sign_bytes(SHAPES['digits10']))
    check_eq('sign planted bytes', 2248, sign_bytes(SHAPES['planted']))
    check_eq('budgets', [2640, 4224, 8448, 16896, 2216, 3545, 7091, 14182],
             [budget_of('digits10', b) for b in BETAS] + [budget_of('planted', b) for b in BETAS])
    check_eq('sign over = 6 scales + seed', 32, 6 * 4 + 8)
    # trained arms: bytes, widths maximal, ranks maximal, fit
    ntr = 0
    for r in [x for x in small + lora if x['kind'] == 'final']:
        t, b = r['task'], r['beta']
        bud = budget_of(t, b)
        if r['arm'] == 'small-dense':
            w = r['width']
            nb = 4 * dense_values(DIN[t], w, NOUT[t])
            maximal = nb <= bud < 4 * dense_values(DIN[t], w + 1, NOUT[t])
            bias = 4 * (5 * w + NOUT[t])
        elif r['arm'] == 'small-dense-q8':
            w = r['width']
            qb = lambda w_: dense_values(DIN[t], w_, NOUT[t]) + 4 * (5 * w_ + NOUT[t])
            nb = qb(w)
            maximal = nb <= bud < qb(w + 1)
            bias = 4 * (5 * w + NOUT[t])
        else:
            rk = r['rank']

            def lb(rk_):
                tot = 8
                for m, n in SHAPES[t]:
                    rl = min(rk_, m, n)
                    tot += 4 * rl * (m + n) if rl * (m + n) < m * n else 4 * m * n
                return tot
            nb = lb(rk)
            maximal = nb <= bud < lb(rk + 1)
            bias = 4 * sum(m for m, _ in SHAPES[t])
        ok = nb == r['bytes'] and maximal and r['bias_bytes'] == bias and r['budget'] == bud
        ntr += ok
        check(f'trained bytes {t} {BN[b]} {r["arm"]} s{r["seed"]}', ok, f"{r['bytes']} vs {nb}, maximal {maximal}")
    say(f'- trained-arm final rows: bytes, bias bytes, maximal width / rank recount equal: {ntr}/330')
    check_eq('330 trained final rows', 330, len([x for x in small + lora if x['kind'] == 'final']))

    # ----------------------------------------------------------------------------- 3. primary table

    say('\n## 3. Primary tables\n')
    for t, full in zip(TASKS, ['0.963', '0.882', '0.887']):
        check_num(f'full net {t}', full, acc(t, None, 'full'))
    H = {'HB1': ('seed+kfac-dW', 'kfac-W'), 'HB2': ('seed+kfac-dW', 'seed+act-dW'), 'HB3': ('seed+kfac-dW', 'seed+svd-dW'),
         'HB4': ('seed+kfac-dW-lg', 'seed+kfac-dW'), 'HB5': ('seed+kfac-dW-q8', 'seed+kfac-dW')}
    T3 = tables_after('| hyp | difference A - B | task | A | B | A - B (points) | mark |')[0]
    hyp = None
    n3 = 0
    for row in T3:
        if row[0]:
            hyp = row[0]
        t = row[2]
        a, b = H[hyp]
        check_num(f'T3 {hyp} {t} A', row[3], acc(t, 0.05, a))
        check_num(f'T3 {hyp} {t} B', row[4], acc(t, 0.05, b))
        check_ci_cell(f'T3 {hyp} {t} diff', row[5], Dd(t, 0.05, a, b), need_mark=row[6])
        n3 += 1
    check_eq('T3 rows', 15, n3)
    say(f'- section 3 primary table: {n3} rows checked')

    PICK = {k: (v['arm'], v['lr']) for k, v in recpick.items()}
    SDP = {(r['task'], r['beta'], r['arm']): r for r in small + lora if r['kind'] == 'pick'}
    T6 = tables_after('| task | picked arm (val) | ft lr | +ft test | small-dense steps | small-dense+1000 test | difference | mark |')[0]
    for row in T6:
        t = row[0]
        arm, lr = PICK[(t, 0.05, 1000)]
        check_eq(f'HB6 {t} arm', row[1], arm)
        check_num(f'HB6 {t} lr', float(row[2]), lr)
        check_num(f'HB6 {t} ft test', row[3], acc(t, 0.05, 'ft1000'))
        check_eq(f'HB6 {t} steps', row[4], f"{SDP[(t, 0.05, 'small-dense')]['steps']} + 1000")
        check_num(f'HB6 {t} rival test', row[5], acc(t, 0.05, 'small-dense+1000'))
        check_ci_cell(f'HB6 {t} diff', row[6], Dd(t, 0.05, 'ft1000', 'small-dense+1000'), need_mark=row[7])
    say(f'- HB6 table: {len(T6)} rows checked')

    TD = tables_after('| task | picked arm | untuned test | +ft test | +ft - untuned | untuned - small-dense+1000 | untuned - small-dense (picked steps) |')[0]
    for row in TD:
        t = row[0]
        arm = PICK[(t, 0.05, 1000)][0]
        check_eq(f'decomp {t} arm', row[1], arm)
        check_num(f'decomp {t} untuned', row[2], acc(t, 0.05, arm))
        check_num(f'decomp {t} ft', row[3], acc(t, 0.05, 'ft1000'))
        check_ci_cell(f'decomp {t} ft-untuned', row[4], Dd(t, 0.05, 'ft1000', arm))
        check_ci_cell(f'decomp {t} untuned-rival', row[5], Dd(t, 0.05, arm, 'small-dense+1000'))
        check_ci_cell(f'decomp {t} untuned-sd', row[6], Dd(t, 0.05, arm, 'small-dense'))
    say(f'- HB6 decomposition table: {len(TD)} rows checked')

    # section 3 text
    same = sum(P[('digits10', 0.05, 'ft1000')][s] == P[('digits10', 0.05, 'seed+kfac-dW-q4')][s] for s in range(10))
    check_eq('digits10 +ft test equals untuned in 9/10 seeds', 9, same)
    check_ci_cell('text: untuned q4 - rival', '+4.0 [+1.8, +7.2] 9/10', Dd('digits10', 0.05, 'seed+kfac-dW-q4', 'small-dense+1000'))
    check_ci_cell('text: untuned q4 - sd picked', '+2.6 [+1.7, +3.4] 9/10', Dd('digits10', 0.05, 'seed+kfac-dW-q4', 'small-dense'))
    check_ci_cell('text: tuning adds', '+0.0 [+0.0, +0.1] 1/10', Dd('digits10', 0.05, 'ft1000', 'seed+kfac-dW-q4'))
    check_ci_cell('text: planted untuned - rival', '-1.9 [-2.8, -0.9] 1/10', Dd('planted', 0.05, 'seed+kfac-dW-q8', 'small-dense+1000'))
    check_ci_cell('text: planted +ft - rival', '+0.3 [-0.6, +1.5] UNCLEAR', Dd('planted', 0.05, 'ft1000', 'small-dense+1000'))
    check_ci_cell('text: global untuned - rival', '-2.9 [-3.2, -2.6] 0/10', Dd('global', 0.05, 'seed+kfac-dW-q8', 'small-dense+1000'))
    check_ci_cell('text: global +ft - rival', '-1.0 [-1.3, -0.8] FAILS', Dd('global', 0.05, 'ft1000', 'small-dense+1000'))
    r1 = P[('digits10', 0.05, 'small-dense')][1]
    r1b = P[('digits10', 0.05, 'small-dense+1000')][1]
    check_num('caveat: seed 1 small-dense 8000', '0.925', r1)
    check_num('caveat: seed 1 small-dense 9000', '0.797', r1b)
    check_ci_cell('caveat: +ft - sd picked', '+2.6 [+1.8, +3.4] 9/10', Dd('digits10', 0.05, 'ft1000', 'small-dense'))
    q4b = [ROWS[('digits10', 0.05, 'seed+kfac-dW-q4')][s]['bytes'] for s in range(10)]
    sdr = SDP[('digits10', 0.05, 'small-dense')]
    check_num('caveat: q4 bytes digits10 mean', '4202', float(np.mean(q4b)))
    say(f'  q4 digits10 beta 0.05 bytes per seed: {q4b} (mean {np.mean(q4b):.1f})')
    check_eq('caveat: sd bytes / bias digits10', (3960, 220), (sdr['bytes'], sdr['bias_bytes']))
    check_eq('caveat: sd bias planted/global', (244, 244), (SDP[('planted', 0.05, 'small-dense')]['bias_bytes'],
                                                          SDP[('global', 0.05, 'small-dense')]['bias_bytes']))
    check_eq('caveat: 1100 / 1040', (1100, 1040), (1320 - 220, 1284 - 244))
    check_num('caveat: 26.0%', '26.0', 100 * 1100 / 4224)
    check_num('caveat: 29.3%', '29.3', 100 * 1040 / 3545)
    check_eq('caveat: 5522 / 4180', (5522, 4180), (4202 + 1320, 3960 + 220))
    fp32arms = ['kfac-W', 'kfac-W-lg', 'seed+svd-dW', 'seed+act-dW', 'seed+grad-dW', 'seed+kfac-dW', 'seed+kfac-dW-lg']
    cells = sorted((acc(t, 0.05, a), a, t) for a in fp32arms for t in TASKS)
    check('fp32 range low 0.181 kfac-W digits10', close('0.181', cells[0][0]) and cells[0][1:] == ('kfac-W', 'digits10'), str(cells[0]))
    check('fp32 range high 0.775 grad global', close('0.775', cells[-1][0]) and cells[-1][1:] == ('seed+grad-dW', 'global'), str(cells[-1]))
    for t, v in zip(TASKS, ['0.420', '0.612', '0.678']):
        check_num(f'seed+kfac-dW {t}', v, acc(t, 0.05, 'seed+kfac-dW'))
    # "about 3.8 x the rank"
    for t in TASKS:
        rf = np.mean([sum(ROWS[(t, 0.05, 'seed+kfac-dW')][s]['ranks']) for s in range(10)])
        rq = np.mean([sum(ROWS[(t, 0.05, 'seed+kfac-dW-q8')][s]['ranks']) for s in range(10)])
        say(f'  HB5 rank ratio q8 / fp32 at 0.05, {t}: {rq:.1f} / {rf:.1f} = {rq / rf:.2f} (RESULT: about 3.8; cost ratio 512/136 = {512 / 136:.2f})')
    # compute text
    check_eq('base steps', [4000, 4000, 2000], [ROWS[(t, 0.05, 'ft1000')][0]['base_steps'] for t in TASKS])
    check_eq('small-dense widths 9 / 12', [9, 12, 12], [SDP[(t, 0.05, 'small-dense')]['width'] for t in TASKS])

    # ----------------------------------------------------------------------------- 4.1

    say('\n## 4.1 Every arm at every beta\n')
    ROWNAME = {'1 kfac-W': 'kfac-W', '2 kfac-W-lg': 'kfac-W-lg', '3 seed+svd-dW': 'seed+svd-dW', '4 seed+act-dW': 'seed+act-dW',
               '5 seed+grad-dW': 'seed+grad-dW', '6 seed+kfac-dW': 'seed+kfac-dW', '7 seed+kfac-dW-lg': 'seed+kfac-dW-lg',
               '8 seed+kfac-dW-q8': 'seed+kfac-dW-q8', '9 seed+kfac-dW-q4': 'seed+kfac-dW-q4', '10 seed+sign-dW': 'seed+sign-dW',
               '11 seed+sign+kfac-dW': 'seed+sign+kfac-dW', '12 seed+sparse-dW': 'seed+sparse-dW', '13 seed+obs-dW': 'seed+obs-dW',
               '16 +ft, R = 250': 'ft250', '16 +ft, R = 1000': 'ft1000', '14 small-dense': 'small-dense',
               'small-dense+250': 'small-dense+250', 'small-dense+1000': 'small-dense+1000', '14 small-dense-q8': 'small-dense-q8',
               '15 lora-scratch': 'lora-scratch'}
    n41 = 0
    for t, full in zip(TASKS, ['0.963', '0.882', '0.887']):
        T = tables_after(f'| {t} (full {full}) | 1/32 | 0.05 | 0.1 | 0.2 |')[0]
        seen = set()
        for row in T:
            arm = ROWNAME[row[0]]
            seen.add(arm)
            for b, cell in zip(BETAS, row[1:]):
                have = len(P.get((t, b, arm), {})) > 0
                if cell == '-':
                    check(f'4.1 {t} {arm} {BN[b]} not run', not have)
                else:
                    check_num(f'4.1 {t} {arm} {BN[b]}', cell, acc(t, b, arm))
                    n41 += 1
        check_eq(f'4.1 {t} rows', set(ROWNAME.values()), seen)
    say(f'- 4.1: {n41} numeric cells checked')
    for t, v in zip(TASKS, ['0.095', '0.501', '0.499']):
        check_num(f'kfac-W 1/32 constant {t}', v, acc(t, 1 / 32, 'kfac-W'))
        check(f'kfac-W 1/32 has a zero layer {t}', all(0 in ROWS[(t, 1 / 32, 'kfac-W')][s]['ranks'] for s in range(10)))
        # constant output: the accuracy equals the frequency of one class in test
    for b in BETAS[:2]:
        for t in TASKS:
            arms = [a for a in ['kfac-W', 'kfac-W-lg', 'seed+svd-dW', 'seed+act-dW', 'seed+grad-dW', 'seed+kfac-dW',
                                'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4', 'seed+sign-dW', 'seed+sign+kfac-dW',
                                'seed+sparse-dW', 'seed+obs-dW'] if P.get((t, b, a))]
            best = max(arms, key=lambda a: acc(t, b, a))
            check(f'best post-hoc at {BN[b]} {t} is int4 or int8', best in ('seed+kfac-dW-q4', 'seed+kfac-dW-q8'), best)
    ordd = sorted(['seed+kfac-dW-q4', 'seed+sign-dW', 'seed+kfac-dW-q8'], key=lambda a: -acc('digits10', 1 / 32, a))
    check_eq('digits10 1/32 order q4 > sign > q8', ['seed+kfac-dW-q4', 'seed+sign-dW', 'seed+kfac-dW-q8'], ordd)
    pq4 = [acc('planted', b, 'seed+kfac-dW-q4') for b in BETAS]
    gq4 = [acc('global', b, 'seed+kfac-dW-q4') for b in BETAS]
    check('planted q4 0.854-0.857', close('0.854', min(pq4)) and close('0.857', max(pq4)), str(pq4))
    check('global q4 0.878-0.884', close('0.878', min(gq4)) and close('0.884', max(gq4)), str(gq4))
    check('q4 below q8 planted from 0.05', all(acc('planted', b, 'seed+kfac-dW-q4') < acc('planted', b, 'seed+kfac-dW-q8')
                                              for b in BETAS[1:]) and pq4[0] > acc('planted', 1 / 32, 'seed+kfac-dW-q8'))
    check('q4 below q8 global every beta', all(acc('global', b, 'seed+kfac-dW-q4') < acc('global', b, 'seed+kfac-dW-q8') for b in BETAS))
    for t in ('planted', 'global'):
        for b in BETAS:
            arms = [a for a in LOWRANK_PREC] + ['seed+sign-dW', 'seed+sparse-dW', 'seed+obs-dW'] + \
                   (['seed+sign+kfac-dW'] if b >= 0.05 else [])
            mx = max(acc(t, b, a) for a in arms)
            check(f'small-dense above every post-hoc {t} {BN[b]}', acc(t, b, 'small-dense') > mx, f'{acc(t, b, "small-dense")} vs {mx}')

    # ----------------------------------------------------------------------------- 4.2

    say('\n## 4.2 HB1-HB5 at beta 0.1\n')
    T42 = tables_after('| hyp | digits10 | planted | global |')[0]
    for row in T42:
        h = row[0].split()[0]
        a, b = H[h]
        for t, cell in zip(TASKS, row[1:]):
            check_ci_cell(f'4.2 {h} {t}', cell, Dd(t, 0.1, a, b))
    check_num('global 0.1 kfac-W 0.898', '0.898', acc('global', 0.1, 'kfac-W'))
    check_num('global 0.1 seed+kfac-dW 0.887', '0.887', acc('global', 0.1, 'seed+kfac-dW'))
    check_num('HB4 0.2 planted -15.0', '-15.0', Dd('planted', 0.2, 'seed+kfac-dW-lg', 'seed+kfac-dW')['mean'])
    check_num('HB4 0.2 global -6.4', '-6.4', Dd('global', 0.2, 'seed+kfac-dW-lg', 'seed+kfac-dW')['mean'])
    mlg = np.mean([ROWS[('planted', 0.2, 'seed+kfac-dW-lg')][s]['ranks'] for s in range(10)], axis=0)
    mg = np.mean([ROWS[('planted', 0.2, 'seed+kfac-dW')][s]['ranks'] for s in range(10)], axis=0)
    for c, v in zip('5.1 3.7 4.5 8.9 6.4 1.0'.split(), mlg):
        check_num('planted 0.2 lg ranks', c, v)
    for c, v in zip('10.4 8.3 5.8 3.7 2.1 1.0'.split(), mg):
        check_num('planted 0.2 greedy ranks', c, v)
    say(f'- lg ranks {np.round(mlg, 2)}; greedy {np.round(mg, 2)}')

    # ----------------------------------------------------------------------------- 4.3 and 4.5 (same header)

    say('\n## 4.3 sparse and 4.5 trained arms\n')
    T43, T45 = tables_after('| comparison | task | 1/32 | 0.05 | 0.1 | 0.2 |')
    comp = None
    for row in T43:
        if row[0]:
            comp = row[0]
        a = 'seed+sparse-dW' if 'sparse' in comp else 'seed+obs-dW'
        t = row[1]
        for b, cell in zip(BETAS, row[2:]):
            check_ci_cell(f'4.3 {a} {t} {BN[b]}', cell, Dd(t, b, a, 'seed+kfac-dW'))
    check_ci_cell('obs - sparse digits10 0.05', '-13.4 [-16.7, -10.1]', Dd('digits10', 0.05, 'seed+obs-dW', 'seed+sparse-dW'))
    check_ci_cell('obs - sparse global 0.05', '+8.1 [+4.0, +13.0]', Dd('global', 0.05, 'seed+obs-dW', 'seed+sparse-dW'))
    for b in BETAS:
        say(f"  obs - sparse {BN[b]}: digits10 {fmt(Dd('digits10', b, 'seed+obs-dW', 'seed+sparse-dW'))} "
            f"{mark(Dd('digits10', b, 'seed+obs-dW', 'seed+sparse-dW'))}; global {fmt(Dd('global', b, 'seed+obs-dW', 'seed+sparse-dW'))} "
            f"{mark(Dd('global', b, 'seed+obs-dW', 'seed+sparse-dW'))}")
    check('obs worse than sparse on digits10 at beta <= 0.1',
          all(Dd('digits10', b, 'seed+obs-dW', 'seed+sparse-dW')['hi'] < 0 for b in BETAS[:3]))
    check('obs better than sparse on global at beta <= 0.05',
          all(Dd('global', b, 'seed+obs-dW', 'seed+sparse-dW')['lo'] > 0 for b in BETAS[:2]))
    for t in TASKS:
        for b in BETAS:
            say(f"  sparse vs arm 6 {t} {BN[b]}: {mark(Dd(t, b, 'seed+sparse-dW', 'seed+kfac-dW'))}")
    comp = None
    for row in T45:
        if row[0]:
            comp = row[0]
        a = 'small-dense-q8' if 'q8' in comp else 'lora-scratch'
        t = row[1]
        for b, cell in zip(BETAS, row[2:]):
            if cell == 'not run':
                check(f'4.5 {a} {t} {BN[b]} not run', not P.get((t, b, a)))
            else:
                check_ci_cell(f'4.5 {a} {t} {BN[b]}', cell, Dd(t, b, a, 'small-dense'))
    wr = [SDP[(t, b, 'small-dense-q8')]['width'] / SDP[(t, b, 'small-dense')]['width'] for t in TASKS for b in BETAS]
    say(f'  q8 / fp32 width ratios: {[round(x, 2) for x in wr]} (RESULT: 2 to 2.7)')
    check('width ratio 2 to 2.7', close('2', min(wr)) and close('2.7', max(wr)))
    r8 = ROWS[('global', 0.05, 'small-dense-q8')][8]
    check('q8 global 0.05 seed 8 0.534 / fp32 val 0.536 / lr 0.1',
          close('0.534', r8['test']) and close('0.536', r8['val_fp32']) and r8['lr'] == 0.1, str((r8['test'], r8['val_fp32'], r8['lr'])))
    lr2 = SDP[('digits10', 0.1, 'lora-scratch')]
    check_eq('lora digits10 0.1 rank 2, 5720 of 8448', (2, 5720, 8448), (lr2['rank'], lr2['bytes'], lr2['budget']))
    lp = [r for r in lora if r['kind'] == 'pick']
    check_eq('lora steps at max 5/9', 5, sum(r['steps'] == 8000 for r in lp))
    check_eq('lora corner 1: planted 0.1 0.003/8000', [('planted', 0.1)],
             [(r['task'], r['beta']) for r in lp if r['lr'] == 0.003 and r['steps'] == 8000])
    sp = [r for r in small if r['kind'] == 'pick' and r['arm'] == 'small-dense']
    check_eq('small-dense steps at max 5/12', 5, sum(r['steps'] == 8000 for r in sp))
    check('three beta 0.05 cells at max, lr 0.03', all(SDP[(t, 0.05, 'small-dense')]['steps'] == 8000 and
                                                        SDP[(t, 0.05, 'small-dense')]['lr'] == 0.03 for t in TASKS))
    check_eq('small-dense corner 2/12', 2, sum(r['steps'] == 8000 and r['lr'] == 0.01 for r in sp))
    for t, trip in [('digits10', ('0.932', '0.933', '0.918')), ('global', ('0.921', '0.923', '0.923'))]:
        for arm, c in zip(['small-dense', 'small-dense+250', 'small-dense+1000'], trip):
            check_num(f'4.5 text {t} {arm}', c, acc(t, 0.05, arm))
    check_num('planted +250 0.917', '0.917', acc('planted', 0.05, 'small-dense+250'))
    check_num('planted +1000 0.903', '0.903', acc('planted', 0.05, 'small-dense+1000'))

    # ----------------------------------------------------------------------------- 4.4

    say('\n## 4.4 1-bit deltas\n')
    T44 = tables_after('| comparison | digits10 | planted | global |')[0]
    for row in T44:
        if 'sign+kfac' in row[0]:
            for t, cell in zip(TASKS, row[1:]):
                check_ci_cell(f'4.4 sign+kfac {t}', cell, Dd(t, 0.05, 'seed+sign+kfac-dW', 'seed+kfac-dW'))
        else:
            for t, cell in zip(TASKS, row[1:]):
                check_ci_cell(f'4.4 sign {t}', cell, Dd(t, 1 / 32, 'seed+sign-dW', 'seed+kfac-dW'))
    for t, s, q4, q8 in zip(TASKS, ['0.861', '0.639', '0.754'], ['0.922', '0.857', '0.884'], ['0.717', '0.848', '0.895']):
        check_num(f'sign {t}', s, acc(t, 1 / 32, 'seed+sign-dW'))
        check_num(f'q4 1/32 {t}', q4, acc(t, 1 / 32, 'seed+kfac-dW-q4'))
        check_num(f'q8 1/32 {t}', q8, acc(t, 1 / 32, 'seed+kfac-dW-q8'))
        check(f'sign constant over beta {t}', len({round(acc(t, b, "seed+sign-dW"), 12) for b in BETAS}) == 1)

    # ----------------------------------------------------------------------------- 4.6

    say('\n## 4.6 Recovery tuning at every beta\n')
    pk1000 = {(t, b): PICK[(t, b, 1000)][0] for t in TASKS for b in BETAS}
    pk250 = {(t, b): PICK[(t, b, 250)][0] for t in TASKS for b in BETAS}
    say(f'  picks R=1000: {pk1000}')
    say(f'  picks R=250:  {pk250}')
    exp = {('digits10', b): 'seed+kfac-dW-q4' for b in BETAS[:3]}
    exp[('digits10', 0.2)] = 'seed+kfac-dW-q8'
    for t in ('planted', 'global'):
        for b in BETAS:
            exp[(t, b)] = 'seed+kfac-dW-q8' if b <= 0.05 else 'kfac-W'
    check('pick description (R=1000)', pk1000 == exp)
    check('pick description (R=250)', pk250 == exp)
    T46 = tables_after('| task | beta | R | +ft arm | +ft | small-dense+R | +ft - small-dense+R | mark | +ft - same arm before tuning |')[0]
    for row in T46:
        t, b, R = row[0], NB[row[1]], int(row[2])
        arm = PICK[(t, b, R)][0]
        check_eq(f'4.6 {t} {row[1]} arm', row[3], arm)
        check_num(f'4.6 {t} {row[1]} ft', row[4], acc(t, b, f'ft{R}'))
        check_num(f'4.6 {t} {row[1]} rival', row[5], acc(t, b, f'small-dense+{R}'))
        check_ci_cell(f'4.6 {t} {row[1]} diff', row[6], Dd(t, b, f'ft{R}', f'small-dense+{R}'), need_mark=row[7])
        check_ci_cell(f'4.6 {t} {row[1]} ft-untuned', row[8], Dd(t, b, f'ft{R}', arm))
    check_eq('4.6 table rows (9 = 12 cells minus 3 primary)', 9, len(T46))
    diffmk = []
    for t in TASKS:
        for b in BETAS:
            m250 = mark(Dd(t, b, 'ft250', 'small-dense+250'))
            m1000 = mark(Dd(t, b, 'ft1000', 'small-dense+1000'))
            if m250 != m1000:
                diffmk.append((t, BN[b], m250, m1000))
    check_eq('R=250 marks differ only at planted 0.05', [('planted', '0.05', 'FAILS', 'UNCLEAR')], diffmk)
    check_ci_cell('planted 0.05 R=250', '-1.1 [-1.6, -0.7]', Dd('planted', 0.05, 'ft250', 'small-dense+250'))
    check_num('rival 8250 0.917', '0.917', acc('planted', 0.05, 'small-dense+250'))
    for b in (0.05, 0.1):
        check_num(f'digits10 {BN[b]} tuning +0.0', '+0.0', Dd('digits10', b, 'ft1000', 'seed+kfac-dW-q4')['mean'])
    # decomposition text in 4.6
    for b in BETAS:
        c = Dd('digits10', b, PICK[('digits10', b, 1000)][0], 'small-dense+1000')
        check(f'digits10 untuned beats rival at {BN[b]}', mark(c) == 'WORKS', fmt(c))
    for b, v in zip(BETAS, ['+2.3', '+0.0', '+0.0', '+0.0']):
        check_num(f'digits10 tuning adds at {BN[b]}', v, Dd('digits10', b, 'ft1000', PICK[('digits10', b, 1000)][0])['mean'])
    works_other = []
    for t in ('planted', 'global'):
        for b in BETAS:
            if mark(Dd(t, b, 'ft1000', 'small-dense+1000')) == 'WORKS':
                un = Dd(t, b, PICK[(t, b, 1000)][0], 'small-dense+1000')
                ft = Dd(t, b, 'ft1000', 'small-dense+1000')
                works_other.append((t, BN[b], round(un['mean'], 1), round(ft['mean'], 1), mark(un)))
    say(f'  other WORKS cells (task, beta, untuned - rival, +ft - rival, mark of untuned): {works_other}')
    check_eq('four other WORKS cells', [('planted', '1/32', -5.1, 0.8, 'FAILS'), ('planted', '0.2', -1.2, 2.2, 'FAILS'),
                                        ('global', '0.1', -1.4, 2.9, 'FAILS'), ('global', '0.2', -0.8, 1.5, 'FAILS')], works_other)
    TR = tables_after('| task | rival | rival test | +ft (R = 1000) - rival | mark |')[0]
    for row in TR:
        t = row[0]
        rv = {'small-dense (8000 steps)': 'small-dense', 'small-dense-q8': 'small-dense-q8',
              'small-dense+250': 'small-dense+250'}[row[1]]
        if rv == 'small-dense':
            check_eq(f'rival steps 8000 {t}', 8000, SDP[(t, 0.05, 'small-dense')]['steps'])
        check_num(f'rivals {t} {rv} test', row[2], acc(t, 0.05, rv))
        check_ci_cell(f'rivals {t} {rv}', row[3], Dd(t, 0.05, 'ft1000', rv), need_mark=row[4])
    TB = tables_after('| task | +ft arm at 1/32 | +ft total bytes | small-dense total bytes | +ft | small-dense | difference | mark |')[0]
    for row in TB:
        t = row[0]
        arm = PICK[(t, 1 / 32, 1000)][0]
        check_eq(f'bias-incl {t} arm', row[1], arm)
        tot = np.mean([ROWS[(t, 1 / 32, arm)][s]['bytes'] + ROWS[(t, 1 / 32, arm)][s]['bias_bytes'] for s in range(10)])
        check_num(f'bias-incl {t} ft total', row[2], tot)
        sd = SDP[(t, 0.05, 'small-dense')]
        check_eq(f'bias-incl {t} sd total', int(row[3]), sd['bytes'] + sd['bias_bytes'])
        check_num(f'bias-incl {t} ft', row[4], acc(t, 1 / 32, 'ft1000'))
        check_num(f'bias-incl {t} sd', row[5], acc(t, 0.05, 'small-dense'))
        check_ci_cell(f'bias-incl {t} diff', row[6], D(t, 1 / 32, 'ft1000', 0.05, 'small-dense'), need_mark=row[7])
        say(f'  bias-incl {t}: ft total bytes per seed {sorted({ROWS[(t, 1 / 32, arm)][s]["bytes"] + ROWS[(t, 1 / 32, arm)][s]["bias_bytes"] for s in range(10)})}')
    check_num('bias-incl untuned digits10 0.922', '0.922', acc('digits10', 1 / 32, 'seed+kfac-dW-q4'))
    check_ci_cell('bias-incl untuned digits10', '-1.0 [-2.2, -0.1] 2/10 FAILS', D('digits10', 1 / 32, 'seed+kfac-dW-q4', 0.05, 'small-dense'))
    check_ci_cell('bias-incl untuned planted', '-5.4 [-6.8, -4.0]', D('planted', 1 / 32, 'seed+kfac-dW-q8', 0.05, 'small-dense'))
    check_ci_cell('bias-incl untuned global', '-2.6 [-3.1, -2.2]', D('global', 1 / 32, 'seed+kfac-dW-q8', 0.05, 'small-dense'))

    # r1_checks-derived numbers (q4ft, lr_edge, int4 codes)
    say('\n## 4.6 repair checks (results/e7b_r1_checks.jsonl)\n')
    ic = [r for r in ck if r['kind'] == 'int4_codes']
    check('int4: 15 distinct codes in 9/9 nets, values -7..7',
          len(ic) == 9 and all(r['distinct_values'] == list(range(-7, 8)) for r in ic))
    q = [r for r in ck if r['kind'] == 'q4ft']
    q4 = [r for r in q if r['arm'] == 'seed+kfac-dW-q4']
    q8 = [r for r in q if r['arm'] == 'seed+kfac-dW-q8']
    check_eq('q4ft rows', (3, 3), (len(q4), len(q8)))
    lb = [r['train_loss_before'] for r in q4]
    check('train loss before 0.0008-0.0027', close('0.0008', min(lb)) and close('0.0027', max(lb)), str(lb))
    mx = [max(r['max_rel_change_U'], r['max_rel_change_V']) for r in q4]
    check('factor change per net 1.9-2.6%', close('1.9', 100 * min(mx)) and close('2.6', 100 * max(mx)), str(mx))
    check_eq('codes changed 0 of 22188', (0, 22188), (sum(r['codes_changed'] for r in q4), sum(r['n_codes'] for r in q4)))
    sc = [r['max_rel_scale_change'] for r in q4]
    check('scale change 2.4-4.6%', close('2.4', 100 * min(sc)) and close('4.6', 100 * max(sc)), str(sc))
    m = {k: np.mean([r[k] for r in q4]) for k in ('val_posthoc', 'val_tuned_fp', 'val_tuned_requant', 'val_posthoc_factors_tuned_bias')}
    check_num('q4 mean post-hoc 0.9526', '0.9526', m['val_posthoc'])
    check_num('q4 mean tuned fp 0.9573', '0.9573', m['val_tuned_fp'])
    check_num('q4 gain fp +0.46', '0.46', 100 * (m['val_tuned_fp'] - m['val_posthoc']))
    check_num('q4 mean requant 0.9536', '0.9536', m['val_tuned_requant'])
    check_num('q4 gain requant +0.09', '0.09', 100 * (m['val_tuned_requant'] - m['val_posthoc']))
    check_num('q4 post-hoc factors + tuned biases 0.9526', '0.9526', m['val_posthoc_factors_tuned_bias'])
    m8 = {k: np.mean([r[k] for r in q8]) for k in ('val_posthoc', 'val_tuned_fp', 'val_tuned_requant')}
    check_eq('q8 codes changed 9624 of 11700', (9624, 11700), (sum(r['codes_changed'] for r in q8), sum(r['n_codes'] for r in q8)))
    check_num('q8 gain requant +5.20', '5.20', 100 * (m8['val_tuned_requant'] - m8['val_posthoc']))
    check_num('q8 gain fp +5.48', '5.48', 100 * (m8['val_tuned_fp'] - m8['val_posthoc']))
    # q4ft rows vs recorded tune rows (independent lookup)
    for r in q:
        tr = [x for x in ftt if x['task'] == r['task'] and x['seed'] == r['seed'] and x['beta'] == 0.05 and x['arm'] == r['arm']
              and x['lr'] == 0.01][0]
        check(f"q4ft {r['arm']} {r['seed']} equals tune row", tr['posthoc_val'] == r['val_posthoc'] and
              tr['val_by_R']['1000'] == r['val_tuned_requant'])
    # reviewer r1 numbers quoted as the same
    r1txt = open(os.path.join(ROOT, 'verify', 'E7b_r1', 'check_q4ft_out.txt')).read()
    for r in q:
        for key in ('val_posthoc', 'val_tuned_requant', 'val_tuned_fp', 'val_posthoc_factors_tuned_bias'):
            check(f"r1 reviewer has {r['arm']} {r['seed']} {key}", f"{r[key]:.4f}" in r1txt)
    le = [r for r in ck if r['kind'] == 'lr_edge']
    rp = [r for r in le if r['is_recorded_lr']]
    nrep = 0
    for r in rp:
        tr = [x for x in ftt if x['task'] == r['task'] and x['seed'] == r['seed'] and x['beta'] == 0.05 and x['arm'] == r['arm']
              and x['lr'] == r['lr']][0]
        nrep += tr['val_by_R'] == r['val_by_R'] and tr['posthoc_val'] == r['val0']
    check_eq('lr_edge recorded lr reproduces 9/9', (9, 9), (nrep, len(rp)))
    check_eq('lr_edge rows finite 24/24', 24, sum(r['finite'] for r in le))
    TL = tables_after('| task | picked arm | lr | mean val | note |')[0]
    for row in TL:
        t, arm = row[0], row[1]
        check_eq(f'lr-edge arm {t}', arm, PICK[(t, 0.05, 1000)][0])
        lrs = [float(x) for x in row[2].split(' / ')]
        vals = row[3].split(' / ')
        for lr, v in zip(lrs, vals):
            rr = [r for r in le if r['task'] == t and r['lr'] == lr]
            check_eq(f'lr-edge {t} {lr} seeds', [100, 101, 102], sorted(r['seed'] for r in rr))
            check_num(f'lr-edge {t} {lr}', v, np.mean([r['val_by_R']['1000'] for r in rr]))
        if 'recorded pick' in row[4]:
            check_num(f'lr-edge {t} recorded pick lr', lrs[0], PICK[(t, 0.05, 1000)][1])
    # digits10 0.03: +0.2 points, one seed, 2 of 359
    d03 = {r['seed']: r['val_by_R']['1000'] for r in le if r['task'] == 'digits10' and r['lr'] == 0.03}
    d01 = {r['seed']: r['val_by_R']['1000'] for r in le if r['task'] == 'digits10' and r['lr'] == 0.01}
    moved = [s for s in d03 if d03[s] != d01[s]]
    check_eq('digits10 lr 0.03 moves one seed', 1, len(moved))
    check_num('digits10 lr 0.03 +0.2 points', '0.2', 100 * (np.mean(list(d03.values())) - np.mean(list(d01.values()))))
    check('2 of 359 val examples', abs((d03[moved[0]] - d01[moved[0]]) * 359 - 2) < 1e-4, str((d03[moved[0]] - d01[moved[0]]) * 359))
    for t in ('planted', 'global'):
        v = {lr: np.mean([r['val_by_R']['1000'] for r in le if r['task'] == t and r['lr'] == lr]) for lr in (0.001, 0.0003, 0.0001)}
        tv = {lr: np.mean([x['val_by_R']['1000'] for x in ftt if x['task'] == t and x['beta'] == 0.05 and
                           x['arm'] == 'seed+kfac-dW-q8' and x['lr'] == lr]) for lr in (0.003, 0.01)}
        best5 = max({**v, **tv}.items(), key=lambda kv: kv[1])[0]
        check(f'{t}: lr 0.001 best of five on val', best5 == 0.001, str({**v, **tv}))

    # ----------------------------------------------------------------------------- 4.7

    say('\n## 4.7 Other paired differences\n')
    check_ci_cell('grad - svd global 0.05', '+18.0 [+13.3, +22.3]', Dd('global', 0.05, 'seed+grad-dW', 'seed+svd-dW'))
    check_ci_cell('grad - svd digits10 0.05', '-5.5 [-10.4, -0.6]', Dd('digits10', 0.05, 'seed+grad-dW', 'seed+svd-dW'))
    check('grad - svd WORKS global every beta', all(mark(Dd('global', b, 'seed+grad-dW', 'seed+svd-dW')) == 'WORKS' for b in BETAS))
    check('grad - svd FAILS digits10 every beta', all(mark(Dd('digits10', b, 'seed+grad-dW', 'seed+svd-dW')) == 'FAILS' for b in BETAS))
    check_num('grad 0.775', '0.775', acc('global', 0.05, 'seed+grad-dW'))
    for b, v in zip(BETAS[:2], ['+20.4', '+6.3']):
        c = Dd('digits10', b, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8')
        check(f'q4 - q8 digits10 {BN[b]} WORKS {v}', mark(c) == 'WORKS' and close(v, c['mean']), fmt(c))
    check('q4 - q8 FAILS planted from 0.05', all(mark(Dd('planted', b, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8')) == 'FAILS' for b in BETAS[1:]))
    check('q4 - q8 FAILS global every beta', all(mark(Dd('global', b, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8')) == 'FAILS' for b in BETAS))
    say(f"  q4 - q8 digits10 at 0.1 / 0.2: {mark(Dd('digits10', 0.1, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8'))} / "
        f"{mark(Dd('digits10', 0.2, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8'))}; planted 1/32: "
        f"{mark(Dd('planted', 1 / 32, 'seed+kfac-dW-q4', 'seed+kfac-dW-q8'))}")
    c = Dd('global', 0.2, 'seed+kfac-dW', 'kfac-W')
    check_ci_cell('HB1 0.2 global', '-0.1 [-0.4, +0.2] FAILS', c)
    check('HB5 0.2 FAILS planted and global', all(mark(Dd(t, 0.2, 'seed+kfac-dW-q8', 'seed+kfac-dW')) == 'FAILS' for t in ('planted', 'global')))

    # ----------------------------------------------------------------------------- 5. costs

    say('\n## 5. Costs\n')
    check_eq('dense bytes', (84480, 70912), (4 * sum(m * n for m, n in SHAPES['digits10']), 4 * sum(m * n for m, n in SHAPES['planted'])))
    check_eq('full bias bytes', (1320, 1284), (4 * sum(m for m, _ in SHAPES['digits10']), 4 * sum(m for m, _ in SHAPES['planted'])))
    fr = {r['task']: r for r in fin if r['kind'] == 'full'}
    check_eq('recipes', [(0.03, 4000), (0.03, 4000), (0.1, 2000)], [(fr[t]['lr'], fr[t]['steps']) for t in TASKS])


    def mranks(t, b, a):
        return np.mean([ROWS[(t, b, a)][s]['ranks'] for s in range(10)], axis=0)


    def mbytes(t, b, a):
        return float(np.mean([ROWS[(t, b, a)][s]['bytes'] for s in range(10)]))


    for t, a, txt, bt in [('digits10', 'seed+kfac-dW', '2.0, 1.3, 1.0, 1.0, 1.1, 2.6', '4054'),
                          ('digits10', 'seed+kfac-dW-q8', '6.5, 5.5, 5.0, 4.8, 4.9, 6.6', '4180'),
                          ('digits10', 'seed+kfac-dW-q4', '15.5, 10.5, 8.9, 8.5, 8.6, 10.0', '4202'),
                          ('planted', 'seed+kfac-dW', '3, 1, 1, 1, 1, 1', '3324'),
                          ('planted', 'seed+kfac-dW-q8', '9.4, 7.8, 5.7, 3.3, 2.1, 1.0', None),
                          ('global', 'seed+kfac-dW', '3, 1, 1, 1, 1, 1', '3324'),
                          ('global', 'seed+kfac-dW-q8', '13.8, 6.3, 5.0, 2.7, 2.0, 1.0', None)]:
        mr = mranks(t, 0.05, a)
        ok = all(close(c.strip() if '.' in c else c.strip() + '.0', v) for c, v in zip(txt.split(','), mr))
        check(f'5 ranks {t} {a}', ok, f'{txt} vs {np.round(mr, 2)}')
        if bt is not None:
            check_num(f'5 bytes {t} {a}', bt, mbytes(t, 0.05, a))
    lo_sparse = max(r['leftover'] for r in allph if r['arm'] in ('seed+sparse-dW', 'seed+obs-dW') and r['phase'] == 'final')
    mean_left_sparse = max(np.mean([ROWS[(t, b, a)][s]['leftover'] for s in range(10)]) for t in TASKS for b in BETAS
                           for a in ('seed+sparse-dW', 'seed+obs-dW'))
    say(f'  sparse leftover: max single row {lo_sparse}, max mean {mean_left_sparse:.1f} (RESULT: at most 3 bytes, mean over seeds)')
    check('sparse mean leftover <= 3', mean_left_sparse <= 3.5)
    mean_left_fp = max(np.mean([ROWS[(t, b, a)][s]['leftover'] for s in range(10)]) for t in TASKS for b in BETAS for a in fp32arms)
    say(f'  fp32 low-rank mean leftover max: {mean_left_fp:.1f} (RESULT: up to 246)')
    check_num('fp32 leftover up to 246', '246', mean_left_fp)
    for t, (w, bb, bias) in zip(TASKS, [(9, 3960, 220), (12, 3312, 244), (12, 3312, 244)]):
        s = SDP[(t, 0.05, 'small-dense')]
        check_eq(f'sd 0.05 {t}', (w, bb, bias), (s['width'], s['bytes'], s['bias_bytes']))
    for t, (w, bb, bias) in zip(TASKS, [(22, 4044, 480), (25, 3529, 504), (25, 3529, 504)]):
        s = SDP[(t, 0.05, 'small-dense-q8')]
        check_eq(f'sdq8 0.05 {t}', (w, bb, bias), (s['width'], s['bytes'], s['bias_bytes']))
    for t, (rk, bb, bias) in zip(TASKS, [(1, 2864, 1320), (1, 2648, 1284), (1, 2648, 1284)]):
        s = SDP[(t, 0.05, 'lora-scratch')]
        check_eq(f'lora 0.05 {t}', (rk, bb, bias), (s['rank'], s['bytes'], s['bias_bytes']))
    small_steps = sorted({r['steps'] for r in small if r['kind'] == 'pick' and r['arm'] == 'small-dense'})
    check('small-dense picked steps within 2000-8000', small_steps[0] >= 2000 and small_steps[-1] <= 8000)

    # ----------------------------------------------------------------------------- 6. divergences

    say('\n## 6. Divergences\n')
    check_eq('ft tune non-finite 0/648', 0, sum(not r['finite'] for r in ftt))
    check_eq('ft final non-finite 0/240', 0, sum(not r['finite'] for r in fff))
    ts = [r for r in small if r['kind'] == 'tune_seed']
    nf = [r for r in ts if not r['finite']]
    runs = {(r['task'], r['arm'], r['beta'], r['lr'], r['seed']) for r in nf}
    check_eq('small non-finite 15 rows / 5 runs, all lr 0.1 digits10', (15, 5, {('digits10', 0.1)}),
             (len(nf), len(runs), {(r['task'], r['lr']) for r in nf}))
    check_eq('small tuning runs total 216', 216, len({(r['task'], r['arm'], r['beta'], r['lr'], r['seed']) for r in ts}))
    check_eq('small final non-finite 0', 0, sum(not r['finite'] for r in small if r['kind'] in ('final', 'rival')))
    tl = [r for r in lora if r['kind'] == 'tune_seed']
    nfl = [r for r in tl if not r['finite']]
    check_eq('lora non-finite 28 rows / 14 runs, all lr 0.1', (28, 14, {0.1}),
             (len(nfl), len({(r['task'], r['beta'], r['lr'], r['seed']) for r in nfl}), {r['lr'] for r in nfl}))
    check_eq('lora tuning runs 108', 108, len({(r['task'], r['beta'], r['lr'], r['seed']) for r in tl}))
    check_eq('lora final non-finite 0', 0, sum(not r['finite'] for r in lora if r['kind'] == 'final'))
    picked_set = {(r['task'], r['arm'], r['beta'], r['lr']) for r in small + lora if r['kind'] == 'pick'}
    check('no non-finite setting was picked', not any((r['task'], r['arm'], r['beta'], r['lr']) in picked_set for r in nf + nfl))

    # ----------------------------------------------------------------------------- 9. verdict table

    say('\n## 9. Verdicts before -> after\n')
    T9 = tables_after('| hyp | digits10 before -> after | planted before -> after | global before -> after |')[0]
    for row in T9:
        h = row[0]
        for t, cell in zip(TASKS, row[1:]):
            before, after = [x.strip() for x in cell.split('->')]
            if h == 'HB6':
                c = Dd(t, 0.05, 'ft1000', 'small-dense+1000')
            else:
                c = Dd(t, 0.05, *H[h])
            check(f'verdict {h} {t}', before == after == mark(c), f'{cell} vs {mark(c)}')
    # HB6 seed-1 robustness (round-1 claim): without seed 1
    a, b = P[('digits10', 0.05, 'ft1000')], P[('digits10', 0.05, 'small-dense+1000')]
    c = C.paired_ci([100 * (a[s] - b[s]) for s in range(10) if s != 1])
    say(f'  HB6 digits10 without seed 1: {fmt(c)} {mark(c)}')

    # ----------------------------------------------------------------------------- summary

    n = len(CHECKS)
    bad = [c for c in CHECKS if not c[1]]
    say(f'\n## Summary\n\n- checks: {n}; mismatches: {len(bad)}')
    for c in bad:
        say(f'  - {c[0]} :: {c[2]}')
    with open(os.path.join(HERE, 'recompute_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')

    return 0 if not bad else 1



if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
