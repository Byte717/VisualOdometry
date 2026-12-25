"""Reviewer E7b round 1: recompute every number in RESULT_E7b.md from the JSONL records, independently of
code/e7b_analyze.py, and compare with the numbers parsed from the RESULT tables (plus a list of numbers
quoted in the text).

Run: cd verify/E7b_r1 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
Writes recompute_out.txt (all comparisons) and prints a summary. Only common.paired_ci is reused (the
protocol's CI function); everything else is computed here.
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
BNAME = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1', 0.2: '0.2'}
OUT = []
CHECKS = {'n': 0, 'bad': []}


def log(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)


def rd(name):
    with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def mark(m, lo, hi):
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def pdiff(a, b):
    seeds = sorted(set(a) & set(b))
    assert seeds == list(range(10)), (len(seeds), seeds)
    ci = C.paired_ci([100 * (a[s] - b[s]) for s in seeds])
    ci['mark'] = mark(ci['mean'], ci['lo'], ci['hi'])
    return ci


def fmtci(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']} {ci['mark']}"


def cmp_num(label, mine, claimed, tol):
    CHECKS['n'] += 1
    ok = abs(mine - claimed) <= tol + 1e-12
    if not ok:
        CHECKS['bad'].append(f'{label}: mine {mine} vs RESULT {claimed}')
    log(('OK   ' if ok else 'MISMATCH ') + f'{label}: mine {mine} RESULT {claimed}')
    return ok


def cmp_eq(label, mine, claimed):
    CHECKS['n'] += 1
    ok = mine == claimed
    if not ok:
        CHECKS['bad'].append(f'{label}: mine {mine} vs RESULT {claimed}')
    log(('OK   ' if ok else 'MISMATCH ') + f'{label}: mine {mine} RESULT {claimed}')
    return ok


CI_RE = re.compile(r'([+-]\d+\.\d)\s*\[([+-]\d+\.\d),\s*([+-]\d+\.\d)\](?:\s*(\d+)/(\d+))?(?:\s*(WORKS|FAILS|UNCLEAR))?')


def cmp_ci(label, ci, text, mark_text=None):
    """text like '+23.9 [+17.8, +30.3] 10/10' (wins optional), mark optional (in text or separate)."""
    m = CI_RE.search(text)
    if m is None:
        CHECKS['bad'].append(f'{label}: cannot parse {text!r}')
        return
    mean, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
    cmp_num(label + ' mean', round(ci['mean'], 1), mean, 0.051)
    cmp_num(label + ' lo', round(ci['lo'], 1), lo, 0.051)
    cmp_num(label + ' hi', round(ci['hi'], 1), hi, 0.051)
    if m.group(4):
        cmp_eq(label + ' wins', ci['wins'], int(m.group(4)))
        cmp_eq(label + ' n', ci['n'], int(m.group(5)))
    mk = m.group(6) or mark_text
    if mk:
        cmp_eq(label + ' mark', ci['mark'], mk.strip('* '))


# ------------------------------------------------------------------------------------------- byte formulas

def lr_cost(m, n, prec):
    if prec == 'fp32':
        return 4 * (m + n)
    if prec == 'int8':
        return (m + n) + 8
    if prec == 'int4':  # SPEC: (m + n) / 2 + 8; builder packs each vector separately (D4)
        return math.ceil(m / 2) + math.ceil(n / 2) + 8
    raise ValueError(prec)


def sparse_bytes(m, n, k):
    if k == 0:
        return 0
    return 4 * k + min(math.ceil(m * n / 8), math.ceil(k * math.ceil(math.log2(m * n)) / 8))


def sign_bytes(m, n):
    return math.ceil(m * n / 8) + 4


def shapes_of(task):
    d_in, n_out = (64, 10) if task == 'digits10' else (20, 1)
    d = [d_in] + [64] * 5 + [n_out]
    return [(b, a) for a, b in zip(d[:-1], d[1:])]


def budget_of(task, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes_of(task)) + 1e-9))


PREC = {'kfac-W': 'fp32', 'kfac-W-lg': 'fp32', 'seed+svd-dW': 'fp32', 'seed+act-dW': 'fp32',
        'seed+grad-dW': 'fp32', 'seed+kfac-dW': 'fp32', 'seed+kfac-dW-lg': 'fp32',
        'seed+kfac-dW-q8': 'int8', 'seed+kfac-dW-q4': 'int4'}


def row_bytes(r):
    sh = shapes_of(r['task'])
    a = r['arm']
    if a in PREC:
        seed = 0 if a.startswith('kfac-W') else 8
        return seed + sum(k * lr_cost(m, n, PREC[a]) for k, (m, n) in zip(r['ranks'], sh))
    if a == 'seed+sign-dW':
        return 8 + sum(sign_bytes(m, n) for m, n in sh)
    if a == 'seed+sign+kfac-dW':
        return 8 + sum(sign_bytes(m, n) for m, n in sh) + sum(k * lr_cost(m, n, 'fp32') for k, (m, n) in zip(r['ranks'], sh))
    if a in ('seed+sparse-dW', 'seed+obs-dW'):
        return 8 + sum(sparse_bytes(m, n, k) for k, (m, n) in zip(r['ks'], sh))
    raise ValueError(a)


# ------------------------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    tun, fin, small, lora = rd('e7b_posthoc_tune'), rd('e7b_posthoc_final'), rd('e7b_small'), rd('e7b_lora')

    # ---------------- section 1 counts
    log('## Section 1: row counts and codes')
    cmp_eq('tune rows', len(tun), 1116)
    cmp_eq('final rows', len(fin), 1884)
    cmp_eq('small rows', len(small), 1369)
    cmp_eq('lora rows', len(lora), 390)
    cmp_eq('ft_tune runs', sum(r.get('kind') == 'ft_tune' for r in tun), 648)
    for name, rows, code in [('tune', tun, '8e9c112297135642'), ('final', fin, '8e9c112297135642'),
                             ('small', small, 'd706696faa3d1964'), ('lora', lora, 'd706696faa3d1964')]:
        cmp_eq(f'{name} code ids', sorted({r['code'] for r in rows}), [code])
    errs = [r for r in tun + fin + small + lora if 'error' in r]
    cmp_eq('rows with error field', len(errs), 3)
    cmp_eq('error rows are lora infeasible 1/32', sorted((r['kind'], r['beta_name']) for r in errs), [('infeasible', '1/32')] * 3)
    # independent code identity recomputation
    cd = os.path.join(ROOT, 'code')
    cmp_eq('code id posthoc (files now)', C.code_identity(*[os.path.join(cd, f) for f in
                                                             ['e7b_posthoc.py', 'common.py', 'e7b_lib.py', 'e6c_kfac.py']]), '8e9c112297135642')
    cmp_eq('code id small/lora (files now)', C.code_identity(*[os.path.join(cd, f) for f in
                                                                ['e7b_small.py', 'common.py', 'e7b_lib.py']]), 'd706696faa3d1964')

    # ---------------- duplicates / completeness
    log('## Completeness and duplicates')
    ph = [r for r in fin if r.get('kind') == 'posthoc']
    keyc = Counter((r['task'], r['beta'], r['arm'], r['seed']) for r in ph)
    cmp_eq('posthoc final duplicate keys', sum(v > 1 for v in keyc.values()), 0)
    cmp_eq('posthoc final rows (3 tasks x 10 seeds x (13 x 4 - 1))', len(ph), 3 * 10 * 51)
    pht = [r for r in tun if r.get('kind') == 'posthoc']
    cmp_eq('posthoc tune rows', len(pht), 3 * 3 * 51)
    cmp_eq('posthoc rows with test in tune phase', sum(r.get('test') is not None for r in pht), 0)
    cmp_eq('ft_tune rows with test field', sum('test' in r for r in tun if r.get('kind') == 'ft_tune'), 0)
    sm_tune_test = sum('test' in r for r in small + lora if r.get('kind') in ('tune_seed', 'tune', 'pick'))
    cmp_eq('small/lora tune rows with test', sm_tune_test, 0)
    sm_tune_seeds = sorted({r['seed'] for r in small + lora if r.get('kind') == 'tune_seed'})
    cmp_eq('small/lora tune seeds', sm_tune_seeds, [100, 101, 102])
    cmp_eq('posthoc tune seeds', sorted({r['seed'] for r in tun}), [100, 101, 102])
    for name, rows in [('small', small), ('lora', lora)]:
        fk = Counter((r['task'], r['beta'], r['arm'], r['seed']) for r in rows if r.get('kind') == 'final')
        cmp_eq(f'{name} final duplicate keys', sum(v > 1 for v in fk.values()), 0)
    ftk = Counter((r['task'], r['beta'], r['R'], r['seed']) for r in fin if r.get('kind') == 'ft_final')
    cmp_eq('ft_final duplicate keys', sum(v > 1 for v in ftk.values()), 0)
    cmp_eq('ft_final rows', len(ftk), 3 * 4 * 2 * 10)

    # ---------------- tables of test accuracies
    P = defaultdict(dict)
    PV = defaultdict(dict)
    rowmap = {}
    for r in ph:
        P[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
        PV[(r['task'], r['beta'], r['arm'])][r['seed']] = r['val']
        rowmap[(r['task'], r['beta'], r['arm'], r['seed'])] = r
    full = {}
    for r in fin:
        if r.get('kind') == 'full':
            full.setdefault(r['task'], {})[r['seed']] = r['test']
    for r in small:
        if r.get('kind') == 'final':
            P[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
        elif r.get('kind') == 'rival':
            P[(r['task'], r['beta'], 'small-dense+%d' % r['R'])][r['seed']] = r['test']
    for r in lora:
        if r.get('kind') == 'final':
            P[(r['task'], r['beta'], 'lora-scratch')][r['seed']] = r['test']
    for r in fin:
        if r.get('kind') == 'ft_final':
            P[(r['task'], r['beta'], 'ft%d' % r['R'])][r['seed']] = r['test']
    picks = {(r['task'], r['beta'], r['R']): r for r in fin if r.get('kind') == 'ft_pick'}
    sdpick = {(r['task'], r['beta'], r['arm']): r for r in small + lora if r.get('kind') == 'pick'}

    def mean(t, b, a):
        v = P[(t, b, a)]
        return float(np.mean([v[s] for s in sorted(v)])), len(v)

    # ---------------- section 2 checks
    log('## Section 2: built-in checks')
    fr = [r for r in fin if r.get('kind') == 'full']
    e6c = {(r['task'], r['seed']): r['test'] for r in C.read_jsonl('e6c_kfac') if r['kind'] == 'full'}
    cmp_eq('base nets equal e6c full test (my join)', sum(e6c[(r['task'], r['seed'])] == r['test'] for r in fr), 30)
    ce = [r for r in fin if r.get('kind') == 'check_e6d']
    e6d = {(r['task'], r['seed'], r['rho']): r for r in C.read_jsonl('e6d_alloc') if r['arm'] == 'kfac-greedy'}
    cmp_eq('E6d ranks match (my join)', sum(e6d[(r['task'], r['seed'], r['rho'])]['ranks'] == r['ranks'] for r in ce), 60)
    cmp_eq('E6d test match (my join)', sum(e6d[(r['task'], r['seed'], r['rho'])]['test'] == r['test'] for r in ce), 60)
    ftt = [r for r in tun if r.get('kind') == 'ft_tune']
    ftf = [r for r in fin if r.get('kind') == 'ft_final']
    cmp_eq('step0 match tune', sum(r['val0'] == r['posthoc_val'] for r in ftt), 648)
    cmp_eq('step0 match final', sum(r['val0'] == r['posthoc_val'] for r in ftf), 240)
    # posthoc_val in ft rows equals the posthoc row val
    tunemap = {(r['task'], r['beta'], r['arm'], r['seed']): r for r in pht}
    cmp_eq('ft_tune posthoc_val equals posthoc row val', sum(r['posthoc_val'] == tunemap[(r['task'], r['beta'], r['arm'], r['seed'])]['val'] for r in ftt), 648)
    cmp_eq('ft_final posthoc_val equals posthoc row val', sum(r['posthoc_val'] == rowmap[(r['task'], r['beta'], r['arm'], r['seed'])]['val'] for r in ftf), 240)
    # bytes recomputed independently from ranks / ks, every posthoc row (tune and final)
    nb_ok, n_fit, overs = 0, 0, Counter()
    left_ok = 0
    for r in ph + pht:
        b = row_bytes(r)
        nb_ok += (b == r['bytes'])
        bud = budget_of(r['task'], r['beta'])
        left_ok += (r['budget'] == bud and r['leftover'] == bud - b)
        if b <= bud:
            n_fit += 1
        else:
            overs[(r['arm'], r['beta_name'], r['task'], b - bud)] += 1
    cmp_eq('posthoc rows whose recorded bytes equal my recount', nb_ok, len(ph) + len(pht))
    cmp_eq('posthoc rows whose budget and leftover equal my recount', left_ok, len(ph) + len(pht))
    cmp_eq('posthoc rows fitting the budget (my count)', n_fit, 1989 - sum(overs.values()))
    cmp_eq('overshoots (arm, beta, task, bytes over)', sorted({k[:4] for k in overs}),
           sorted({('seed+sign-dW', '1/32', t, 32) for t in TASKS}))
    cmp_eq('total posthoc rows', len(ph) + len(pht), 1989)
    # greedy-maximality: no fp32/int greedy row could add one more next component that fits? (not required by
    # E6d's rule, which skips a layer for good once one of its components does not fit) - record leftover max
    lo_fp32 = max(r['leftover'] for r in ph if r['arm'] in PREC and PREC[r['arm']] == 'fp32')
    log(f'info: max leftover of fp32 low-rank arms (single row) = {lo_fp32}')
    # trained arms
    tr = [r for r in small + lora if r.get('kind') == 'final']
    cmp_eq('trained final rows', len(tr), 330)
    def sd_bytes(r):
        t = r['task']
        d_in, n_out = (64, 10) if t == 'digits10' else (20, 1)
        if r['arm'] == 'lora-scratch':
            tot = 8
            for m, n in shapes_of(t):
                rl = min(r['rank'], m, n)
                tot += 4 * rl * (m + n) if rl * (m + n) < m * n else 4 * m * n
            return tot
        w = r['width']
        d = [d_in] + [w] * 5 + [n_out]
        sh = [(b, a) for a, b in zip(d[:-1], d[1:])]
        vals = sum(m * n for m, n in sh)
        return vals + 4 * sum(m for m, _ in sh) if r['arm'] == 'small-dense-q8' else 4 * vals
    cmp_eq('trained rows: bytes equal my recount', sum(sd_bytes(r) == r['bytes'] for r in tr), 330)
    cmp_eq('trained rows fit budget (my count)', sum(sd_bytes(r) <= budget_of(r['task'], r['beta']) for r in tr), 330)
    # widths are maximal
    def max_width(t, beta, q8):
        d_in, n_out = (64, 10) if t == 'digits10' else (20, 1)
        bud = budget_of(t, beta)
        best = 0
        for w in range(1, 200):
            d = [d_in] + [w] * 5 + [n_out]
            sh = [(b, a) for a, b in zip(d[:-1], d[1:])]
            vals = sum(m * n for m, n in sh)
            by = vals + 4 * sum(m for m, _ in sh) if q8 else 4 * vals
            if by <= bud:
                best = w
        return best
    wok = 0
    for r in tr:
        if r['arm'] in ('small-dense', 'small-dense-q8'):
            wok += r['width'] == max_width(r['task'], r['beta'], r['arm'] == 'small-dense-q8')
    cmp_eq('small-dense widths maximal', wok, 240)
    def max_rank(t, beta):
        bud = budget_of(t, beta)
        best = 0
        for rr in range(1, 65):
            tot = 8
            for m, n in shapes_of(t):
                rl = min(rr, m, n)
                tot += 4 * rl * (m + n) if rl * (m + n) < m * n else 4 * m * n
            if tot <= bud:
                best = rr
        return best
    cmp_eq('lora ranks maximal', sum(r['rank'] == max_rank(r['task'], r['beta']) for r in tr if r['arm'] == 'lora-scratch'), 90)
    bias_ok = 0
    for r in tr:
        t = r['task']
        n_out = 10 if t == 'digits10' else 1
        w = r.get('width', 64)
        if r['arm'] == 'lora-scratch':
            w = 64
        bias_ok += r['bias_bytes'] == 4 * (5 * w + n_out)
    cmp_eq('trained rows bias bytes', bias_ok, 330)
    nc = [r for r in small if r.get('kind') == 'nest_check']
    cmp_eq('nest check', [r['match'] for r in nc], [True])

    # ---------------- picks: re-derive from tune rows (val only)
    log('## +ft picks re-derived from tuning rows')
    FT_ARMS = ['kfac-W', 'kfac-W-lg', 'seed+kfac-dW', 'seed+kfac-dW-lg', 'seed+kfac-dW-q8', 'seed+kfac-dW-q4']
    agree, edge = 0, 0
    mypicks = {}
    for t in TASKS:
        for b in BETAS:
            for R in (250, 1000):
                best = None
                allv = []
                for a in FT_ARMS:
                    for lr in (0.001, 0.003, 0.01):
                        v = [r['val_by_R'][str(R)] for r in ftt if r['task'] == t and r['beta'] == b and r['arm'] == a and r['lr'] == lr]
                        assert len(v) == 3
                        mv = float(np.mean(v))
                        allv.append((mv, a, lr))
                        if best is None or mv > best[0]:
                            best = (mv, a, lr)
                ties = [x for x in allv if x[0] == best[0]]
                mypicks[(t, b, R)] = best
                p = picks[(t, b, R)]
                cmp_eq(f'pick {t} {BNAME[b]} R{R}', (best[1], best[2]), (p['arm'], p['lr']))
                if len(ties) > 1:
                    log(f'info: tie at pick {t} {BNAME[b]} R{R}: {ties}')
                # post-hoc only pick
                phv = {a: float(np.mean([tunemap[(t, b, a, s)]['val'] for s in (100, 101, 102)])) for a in FT_ARMS}
                pa = max(FT_ARMS, key=lambda a: phv[a])
                phties = [a for a in FT_ARMS if phv[a] == phv[pa]]
                if len(phties) > 1:
                    log(f'info: post-hoc-only tie {t} {BNAME[b]}: {phties}')
                agree += pa == best[1]
                edge += best[2] in (0.001, 0.01)
    cmp_eq('post-hoc-only pick agrees (cells)', agree, 18)
    cmp_eq('ft lr at grid edge (cells)', edge, 15)
    # ft_final uses the picked arm/lr
    cmp_eq('ft_final rows use the pick', sum((r['arm'], r['lr']) == (picks[(r['task'], r['beta'], r['R'])]['arm'], picks[(r['task'], r['beta'], r['R'])]['lr']) for r in ftf), 240)
    # small-dense / lora picks re-derived from tune_seed rows
    for name, rows, lrs, sts in [('small', small, [0.01, 0.03, 0.1], [2000, 4000, 8000]), ('lora', lora, [0.003, 0.01, 0.03, 0.1], [4000, 8000])]:
        ts = [r for r in rows if r.get('kind') == 'tune_seed']
        ok = 0
        npk = 0
        for (t, b, a), pk in sdpick.items():
            if (a == 'lora-scratch') != (name == 'lora'):
                continue
            npk += 1
            vals = {}
            for lr in lrs:
                for st in sts:
                    v = [r['val'] for r in ts if r['task'] == t and r['beta'] == b and r['arm'] == a and r['lr'] == lr and r['steps'] == st]
                    assert len(v) == 3, (t, b, a, lr, st, len(v))
                    vals[(lr, st)] = float(np.mean(v))
            mv = max(vals.values())
            cands = [k for k in vals if vals[k] == mv]
            ok += (pk['lr'], pk['steps']) in cands
        cmp_eq(f'{name} picks re-derived from tune_seed val', ok, npk)
    # rival uses picked lr and picked steps + R
    rv = [r for r in small if r.get('kind') == 'rival']
    cmp_eq('rival rows: lr = picked lr and steps = picked + R',
           sum(r['lr'] == sdpick[(r['task'], r['beta'], 'small-dense')]['lr'] and r['steps'] == sdpick[(r['task'], r['beta'], 'small-dense')]['steps'] + r['R'] for r in rv), 240)
    fsd = [r for r in small + lora if r.get('kind') == 'final']
    cmp_eq('final trained rows use picked recipe', sum(r['lr'] == sdpick[(r['task'], r['beta'], r['arm'])]['lr'] and r['steps'] == sdpick[(r['task'], r['beta'], r['arm'])]['steps'] for r in fsd), 330)

    # ================== parse RESULT tables
    txt = open(os.path.join(ROOT, 'RESULT_E7b.md')).read().splitlines()

    # ---------------- section 3 primary table
    log('## Section 3 primary table')
    HB = {'HB1': ('seed+kfac-dW', 'kfac-W'), 'HB2': ('seed+kfac-dW', 'seed+act-dW'), 'HB3': ('seed+kfac-dW', 'seed+svd-dW'),
          'HB4': ('seed+kfac-dW-lg', 'seed+kfac-dW'), 'HB5': ('seed+kfac-dW-q8', 'seed+kfac-dW')}
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| hyp | difference A - B'))
    cur = None
    n_prim = 0
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        if c[0]:
            cur = c[0]
        t = c[2]
        a, b = HB[cur]
        cmp_num(f'{cur} {t} A mean', round(mean(t, 0.05, a)[0], 3), float(c[3]), 0.0005)
        cmp_num(f'{cur} {t} B mean', round(mean(t, 0.05, b)[0], 3), float(c[4]), 0.0005)
        cmp_ci(f'{cur} {t} 0.05', pdiff(P[(t, 0.05, a)], P[(t, 0.05, b)]), c[5], c[6])
        n_prim += 1
    cmp_eq('primary rows parsed', n_prim, 15)
    # uncompressed
    for t, v in zip(TASKS, [0.963, 0.882, 0.887]):
        cmp_num(f'full {t}', round(float(np.mean(list(full[t].values()))), 3), v, 0.0005)

    # ---------------- HB6
    log('## HB6 table')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| task | picked arm (val)'))
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        t = c[0]
        p = picks[(t, 0.05, 1000)]
        cmp_eq(f'HB6 {t} arm', p['arm'], c[1])
        cmp_eq(f'HB6 {t} lr', p['lr'], float(c[2]))
        cmp_num(f'HB6 {t} ft test', round(mean(t, 0.05, 'ft1000')[0], 3), float(c[3]), 0.0005)
        cmp_eq(f'HB6 {t} sd steps', f"{sdpick[(t, 0.05, 'small-dense')]['steps']} + 1000", c[4])
        cmp_num(f'HB6 {t} rival test', round(mean(t, 0.05, 'small-dense+1000')[0], 3), float(c[5]), 0.0005)
        cmp_ci(f'HB6 {t}', pdiff(P[(t, 0.05, 'ft1000')], P[(t, 0.05, 'small-dense+1000')]), c[6], c[7])
    # HB6 caveat numbers
    sd1 = [r for r in small if r['task'] == 'digits10' and r['beta'] == 0.05 and r['arm'] == 'small-dense' and r.get('seed') == 1 and r['kind'] in ('final', 'rival')]
    d1 = {r.get('R', 0): r['test'] for r in sd1}
    cmp_num('digits10 sd seed1 8000 test', round(d1[0], 3), 0.925, 0.0005)
    cmp_num('digits10 sd seed1 9000 test', round(d1[1000], 3), 0.797, 0.0005)
    cmp_ci('HB6 digits10 vs sd at picked steps', pdiff(P[('digits10', 0.05, 'ft1000')], P[('digits10', 0.05, 'small-dense')]), '+2.6 [+1.8, +3.4] 9/10')
    q4b = np.mean([rowmap[('digits10', 0.05, 'seed+kfac-dW-q4', s)]['bytes'] for s in range(10)])
    cmp_num('digits10 q4 bytes beta 0.05 (mean)', round(q4b), 4202, 0.5)
    cmp_eq('digits10 small-dense 0.05 bytes+bias', sdpick[('digits10', 0.05, 'small-dense')]['bytes'] + sdpick[('digits10', 0.05, 'small-dense')]['bias_bytes'], 4180)
    # HB6 robustness: without seed 1 (my extra)
    A, B = P[('digits10', 0.05, 'ft1000')], P[('digits10', 0.05, 'small-dense+1000')]
    d = [100 * (A[s] - B[s]) for s in range(10) if s != 1]
    ci = C.paired_ci(d)
    log(f'extra: HB6 digits10 without seed 1: {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] {ci["wins"]}/{ci["n"]} {mark(ci["mean"], ci["lo"], ci["hi"])}')
    log('extra: HB6 per seed: ' + '; '.join(f"{t}: " + ', '.join(f"{100*(P[(t,0.05,'ft1000')][s]-P[(t,0.05,'small-dense+1000')][s]):+.1f}" for s in range(10)) for t in TASKS))

    # ---------------- 4.1
    log('## 4.1 every arm at every beta')
    ARMLAB = {'1 kfac-W': 'kfac-W', '2 kfac-W-lg': 'kfac-W-lg', '3 seed+svd-dW': 'seed+svd-dW', '4 seed+act-dW': 'seed+act-dW',
              '5 seed+grad-dW': 'seed+grad-dW', '6 seed+kfac-dW': 'seed+kfac-dW', '7 seed+kfac-dW-lg': 'seed+kfac-dW-lg',
              '8 seed+kfac-dW-q8': 'seed+kfac-dW-q8', '9 seed+kfac-dW-q4': 'seed+kfac-dW-q4', '10 seed+sign-dW': 'seed+sign-dW',
              '11 seed+sign+kfac-dW': 'seed+sign+kfac-dW', '12 seed+sparse-dW': 'seed+sparse-dW', '13 seed+obs-dW': 'seed+obs-dW',
              '16 +ft, R = 250': 'ft250', '16 +ft, R = 1000': 'ft1000', '14 small-dense': 'small-dense',
              'small-dense+250': 'small-dense+250', 'small-dense+1000': 'small-dense+1000', '14 small-dense-q8': 'small-dense-q8',
              '15 lora-scratch': 'lora-scratch'}
    ncell = 0
    for t in TASKS:
        i0 = next(i for i, l in enumerate(txt) if l.startswith(f'| {t} (full '))
        cmp_num(f'4.1 {t} full', round(float(np.mean(list(full[t].values()))), 3), float(re.search(r'full (\d\.\d+)', txt[i0]).group(1)), 0.0005)
        for l in txt[i0 + 2:]:
            if not l.startswith('|'):
                break
            c = [x.strip() for x in l.strip('|').split('|')]
            a = ARMLAB[c[0]]
            for b, cell in zip(BETAS, c[1:5]):
                v = P.get((t, b, a), {})
                if cell == '-':
                    cmp_eq(f'4.1 {t} {a} {BNAME[b]} absent', len(v), 0)
                else:
                    cmp_eq(f'4.1 {t} {a} {BNAME[b]} n', len(v), 10)
                    cmp_num(f'4.1 {t} {a} {BNAME[b]}', round(mean(t, b, a)[0], 3), float(cell), 0.0005)
                ncell += 1
    cmp_eq('4.1 cells parsed', ncell, 3 * 20 * 4)

    # ---------------- 4.2
    log('## 4.2 HB1-HB5 at beta 0.1')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| hyp | digits10 | planted | global |'))
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        h = c[0].split()[0]
        a, b = HB[h]
        for t, cell in zip(TASKS, c[1:4]):
            cmp_ci(f'4.2 {h} {t} 0.1', pdiff(P[(t, 0.1, a)], P[(t, 0.1, b)]), cell)
    cmp_num('global kfac-W 0.1', round(mean('global', 0.1, 'kfac-W')[0], 3), 0.898, 0.0005)
    cmp_num('global seed+kfac-dW 0.1', round(mean('global', 0.1, 'seed+kfac-dW')[0], 3), 0.887, 0.0005)
    cmp_num('HB4 planted 0.2', round(pdiff(P[('planted', 0.2, 'seed+kfac-dW-lg')], P[('planted', 0.2, 'seed+kfac-dW')])['mean'], 1), -15.0, 0.051)
    cmp_num('HB4 global 0.2', round(pdiff(P[('global', 0.2, 'seed+kfac-dW-lg')], P[('global', 0.2, 'seed+kfac-dW')])['mean'], 1), -6.4, 0.051)
    for a, claim in [('seed+kfac-dW-lg', [5.1, 3.7, 4.5, 8.9, 6.4, 1.0]), ('seed+kfac-dW', [10.4, 8.3, 5.8, 3.7, 2.1, 1.0])]:
        mr = np.mean([rowmap[('planted', 0.2, a, s)]['ranks'] for s in range(10)], axis=0)
        for k in range(6):
            cmp_num(f'planted 0.2 {a} mean rank layer {k}', round(float(mr[k]), 1), claim[k], 0.051)

    # ---------------- 4.3
    log('## 4.3 sparse')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| comparison | task | 1/32 | 0.05 | 0.1 | 0.2 |'))
    cur = None
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        if c[0]:
            cur = c[0]
        a, b = [x.strip() for x in cur.split(' - ')]
        t = c[1]
        for beta, cell in zip(BETAS, c[2:6]):
            cmp_ci(f'4.3 {a} - {b} {t} {BNAME[beta]}', pdiff(P[(t, beta, a)], P[(t, beta, b)]), cell)
    cmp_ci('obs - sparse digits10 0.05', pdiff(P[('digits10', 0.05, 'seed+obs-dW')], P[('digits10', 0.05, 'seed+sparse-dW')]), '-13.4 [-16.7, -10.1]')
    cmp_ci('obs - sparse global 0.05', pdiff(P[('global', 0.05, 'seed+obs-dW')], P[('global', 0.05, 'seed+sparse-dW')]), '+8.1 [+4.0, +13.0]')
    # claim: obs worse than sparse on digits10 at beta <= 0.1, better on global at beta <= 0.05
    for b in (1 / 32, 0.05, 0.1):
        ci = pdiff(P[('digits10', b, 'seed+obs-dW')], P[('digits10', b, 'seed+sparse-dW')])
        log(f'info: obs - sparse digits10 {BNAME[b]}: {fmtci(ci)}')
    for b in (1 / 32, 0.05):
        ci = pdiff(P[('global', b, 'seed+obs-dW')], P[('global', b, 'seed+sparse-dW')])
        log(f'info: obs - sparse global {BNAME[b]}: {fmtci(ci)}')

    # ---------------- 4.4
    log('## 4.4 sign')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| comparison | digits10 | planted | global |'))
    rows44 = []
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        rows44.append([x.strip() for x in l.strip('|').split('|')])
    for t, cell in zip(TASKS, rows44[0][1:4]):
        cmp_ci(f'4.4 sign - kfac {t} 1/32', pdiff(P[(t, 1 / 32, 'seed+sign-dW')], P[(t, 1 / 32, 'seed+kfac-dW')]), cell)
    for t, cell in zip(TASKS, rows44[1][1:4]):
        cmp_ci(f'4.4 sign+kfac - kfac {t} 0.05', pdiff(P[(t, 0.05, 'seed+sign+kfac-dW')], P[(t, 0.05, 'seed+kfac-dW')]), cell)
    for t, s, q4, q8 in [('digits10', 0.861, 0.922, 0.717), ('planted', 0.639, 0.857, 0.848), ('global', 0.754, 0.884, 0.895)]:
        cmp_num(f'4.4 {t} sign', round(mean(t, 1 / 32, 'seed+sign-dW')[0], 3), s, 0.0005)
        cmp_num(f'4.4 {t} q4 1/32', round(mean(t, 1 / 32, 'seed+kfac-dW-q4')[0], 3), q4, 0.0005)
        cmp_num(f'4.4 {t} q8 1/32', round(mean(t, 1 / 32, 'seed+kfac-dW-q8')[0], 3), q8, 0.0005)

    # ---------------- 4.5
    log('## 4.5 trained')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| comparison | task | 1/32 | 0.05 | 0.1 | 0.2 |') and i > i0)
    cur = None
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        if c[0]:
            cur = c[0]
        a, b = [x.strip() for x in cur.split(' - ')]
        t = c[1]
        for beta, cell in zip(BETAS, c[2:6]):
            if cell == 'not run':
                cmp_eq(f'4.5 {a} {t} {BNAME[beta]} absent', len(P.get((t, beta, a), {})), 0)
                continue
            cmp_ci(f'4.5 {a} - {b} {t} {BNAME[beta]}', pdiff(P[(t, beta, a)], P[(t, beta, b)]), cell)
    r8 = [r for r in small if r.get('kind') == 'final' and r['task'] == 'global' and r['beta'] == 0.05 and r['arm'] == 'small-dense-q8' and r['seed'] == 8][0]
    cmp_num('global q8 seed 8 test', round(r8['test'], 3), 0.534, 0.0005)
    cmp_num('global q8 seed 8 fp32 val', round(r8['val_fp32'], 3), 0.536, 0.0005)
    cmp_eq('global q8 0.05 lr', r8['lr'], 0.1)
    lp = sdpick[('digits10', 0.1, 'lora-scratch')]
    cmp_eq('lora digits10 0.1 rank, bytes, budget', (lp['rank'], lp['bytes'], lp['budget']), (2, 5720, 8448))
    lpk = [r for r in sdpick.values() if r['arm'] == 'lora-scratch']
    cmp_eq('lora picks at 8000 steps', sum(r['steps'] == 8000 for r in lpk), 5)
    cmp_eq('lora corner picks', sorted((r['task'], r['beta_name']) for r in lpk if r['lr'] == 0.003 and r['steps'] == 8000), [('planted', '0.1')])
    spk = [r for r in sdpick.values() if r['arm'] in ('small-dense', 'small-dense-q8')]
    log(f"info: small-dense + small-dense-q8 corner picks (lr 0.01, 8000 steps) of 24: {sum(r['lr'] == 0.01 and r['steps'] == 8000 for r in spk)} (the RESULT's '2 of 12' is fp32 small-dense only, checked next)")
    log(f"info: small-dense (fp32) picks with steps at the grid maximum: {sum(r['steps'] == 8000 for r in spk if r['arm'] == 'small-dense')}/12")
    cmp_eq('small-dense (fp32 only) corner picks of 12', sum(r['lr'] == 0.01 and r['steps'] == 8000 for r in spk if r['arm'] == 'small-dense'), 2)

    # ---------------- 4.6
    log('## 4.6 +ft at every beta')
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| task | beta | R | +ft arm |'))
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        t, b, R = c[0], {'1/32': 1 / 32, '0.05': 0.05, '0.1': 0.1, '0.2': 0.2}[c[1]], int(c[2])
        p = picks[(t, b, R)]
        cmp_eq(f'4.6 {t} {c[1]} R{R} arm', p['arm'], c[3])
        cmp_num(f'4.6 {t} {c[1]} R{R} ft', round(mean(t, b, f'ft{R}')[0], 3), float(c[4]), 0.0005)
        cmp_num(f'4.6 {t} {c[1]} R{R} rival', round(mean(t, b, f'small-dense+{R}')[0], 3), float(c[5]), 0.0005)
        cmp_ci(f'4.6 {t} {c[1]} R{R} ft - rival', pdiff(P[(t, b, f'ft{R}')], P[(t, b, f'small-dense+{R}')]), c[6], c[7])
        cmp_ci(f'4.6 {t} {c[1]} R{R} ft - posthoc', pdiff(P[(t, b, f'ft{R}')], P[(t, b, p['arm'])]), c[8])
    # R=250 marks equal R=1000 marks except planted 0.05
    diffmarks = []
    for t in TASKS:
        for b in BETAS:
            m250 = pdiff(P[(t, b, 'ft250')], P[(t, b, 'small-dense+250')])['mark']
            m1000 = pdiff(P[(t, b, 'ft1000')], P[(t, b, 'small-dense+1000')])['mark']
            if m250 != m1000:
                diffmarks.append((t, BNAME[b], m250, m1000))
    cmp_eq('cells where R=250 mark differs from R=1000', diffmarks, [('planted', '0.05', 'FAILS', 'UNCLEAR')])
    cmp_ci('planted 0.05 R250', pdiff(P[('planted', 0.05, 'ft250')], P[('planted', 0.05, 'small-dense+250')]), '-1.1 [-1.6, -0.7]')
    cmp_num('planted sd+250 0.05', round(mean('planted', 0.05, 'small-dense+250')[0], 3), 0.917, 0.0005)
    # pick description
    for t in TASKS:
        log(f'info picks {t}: ' + ', '.join(f"{BNAME[b]}/R{R}: {picks[(t, b, R)]['arm']} lr {picks[(t, b, R)]['lr']}" for b in BETAS for R in (250, 1000)))
    # exploratory rivals
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| task | rival | rival test |'))
    RV = {'small-dense (8000 steps)': 'small-dense', 'small-dense-q8': 'small-dense-q8', 'small-dense+250': 'small-dense+250'}
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        t, rvn = c[0], RV[c[1]]
        if rvn == 'small-dense':
            cmp_eq(f'{t} sd 0.05 picked steps', sdpick[(t, 0.05, 'small-dense')]['steps'], 8000)
        cmp_num(f'4.6x {t} {rvn} test', round(mean(t, 0.05, rvn)[0], 3), float(c[2]), 0.0005)
        cmp_ci(f'4.6x {t} ft1000 - {rvn}', pdiff(P[(t, 0.05, 'ft1000')], P[(t, 0.05, rvn)]), c[3], c[4])
    # bias-inclusive
    i0 = next(i for i, l in enumerate(txt) if l.startswith('| task | +ft arm at 1/32 |'))
    for l in txt[i0 + 2:]:
        if not l.startswith('|'):
            break
        c = [x.strip() for x in l.strip('|').split('|')]
        t = c[0]
        p = picks[(t, 1 / 32, 1000)]
        cmp_eq(f'bias {t} arm', p['arm'], c[1])
        tot = np.mean([rowmap[(t, 1 / 32, p['arm'], s)]['bytes'] + rowmap[(t, 1 / 32, p['arm'], s)]['bias_bytes'] for s in range(10)])
        cmp_num(f'bias {t} ft total', round(float(tot)), float(c[2]), 0.5)
        sp = sdpick[(t, 0.05, 'small-dense')]
        cmp_eq(f'bias {t} sd total', sp['bytes'] + sp['bias_bytes'], int(c[3]))
        cmp_num(f'bias {t} ft', round(mean(t, 1 / 32, 'ft1000')[0], 3), float(c[4]), 0.0005)
        cmp_num(f'bias {t} sd', round(mean(t, 0.05, 'small-dense')[0], 3), float(c[5]), 0.0005)
        cmp_ci(f'bias {t} diff', pdiff(P[(t, 1 / 32, 'ft1000')], P[(t, 0.05, 'small-dense')]), c[6], c[7])

    # ---------------- 4.7
    log('## 4.7 other')
    cmp_ci('grad - svd global 0.05', pdiff(P[('global', 0.05, 'seed+grad-dW')], P[('global', 0.05, 'seed+svd-dW')]), '+18.0 [+13.3, +22.3]')
    cmp_ci('grad - svd digits10 0.05', pdiff(P[('digits10', 0.05, 'seed+grad-dW')], P[('digits10', 0.05, 'seed+svd-dW')]), '-5.5 [-10.4, -0.6]')
    for t, want in [('global', 'WORKS'), ('digits10', 'FAILS')]:
        ms = [pdiff(P[(t, b, 'seed+grad-dW')], P[(t, b, 'seed+svd-dW')])['mark'] for b in BETAS]
        cmp_eq(f'grad - svd {t} marks at every beta', ms, [want] * 4)
    cmp_num('global grad 0.05', round(mean('global', 0.05, 'seed+grad-dW')[0], 3), 0.775, 0.0005)
    for b, v in [(1 / 32, 20.4), (0.05, 6.3)]:
        ci = pdiff(P[('digits10', b, 'seed+kfac-dW-q4')], P[('digits10', b, 'seed+kfac-dW-q8')])
        cmp_num(f'q4 - q8 digits10 {BNAME[b]}', round(ci['mean'], 1), v, 0.051)
        cmp_eq(f'q4 - q8 digits10 {BNAME[b]} mark', ci['mark'], 'WORKS')
    cmp_eq('q4 - q8 planted marks (0.05, 0.1, 0.2)', [pdiff(P[('planted', b, 'seed+kfac-dW-q4')], P[('planted', b, 'seed+kfac-dW-q8')])['mark'] for b in BETAS[1:]], ['FAILS'] * 3)
    log('info q4 - q8 planted 1/32: ' + fmtci(pdiff(P[('planted', 1 / 32, 'seed+kfac-dW-q4')], P[('planted', 1 / 32, 'seed+kfac-dW-q8')])))
    cmp_eq('q4 - q8 global marks', [pdiff(P[('global', b, 'seed+kfac-dW-q4')], P[('global', b, 'seed+kfac-dW-q8')])['mark'] for b in BETAS], ['FAILS'] * 4)
    cmp_ci('HB1 global 0.2', pdiff(P[('global', 0.2, 'seed+kfac-dW')], P[('global', 0.2, 'kfac-W')]), '-0.1 [-0.4, +0.2]', 'FAILS')
    cmp_eq('HB5 0.2 marks planted, global', [pdiff(P[(t, 0.2, 'seed+kfac-dW-q8')], P[(t, 0.2, 'seed+kfac-dW')])['mark'] for t in ('planted', 'global')], ['FAILS', 'FAILS'])
    # 4.1 descriptive claims
    best_ph = {}
    for t in TASKS:
        for b in (1 / 32, 0.05):
            arms = ['kfac-W', 'kfac-W-lg', 'seed+svd-dW', 'seed+act-dW', 'seed+grad-dW', 'seed+kfac-dW', 'seed+kfac-dW-lg',
                    'seed+kfac-dW-q8', 'seed+kfac-dW-q4', 'seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW']
            vals = {a: mean(t, b, a)[0] for a in arms if P.get((t, b, a))}
            srt = sorted(vals, key=lambda a: -vals[a])
            best_ph[(t, b)] = srt[:2]
            log(f'info best post-hoc (no tuning) {t} {BNAME[b]}: {srt[:3]}')
    cmp_eq('best post-hoc at beta <= 0.05 is int4 or int8 everywhere', all(best_ph[k][0] in ('seed+kfac-dW-q8', 'seed+kfac-dW-q4') for k in best_ph), True)
    cmp_eq('digits10 1/32 second best is sign', best_ph[('digits10', 1 / 32)][1], 'seed+sign-dW')
    # small-dense above every post-hoc arm (mean test) on planted, global at every beta
    ok = True
    for t in ('planted', 'global'):
        for b in BETAS:
            sd = mean(t, b, 'small-dense')[0]
            for a in PREC.keys() | {'seed+sign-dW', 'seed+sign+kfac-dW', 'seed+sparse-dW', 'seed+obs-dW'}:
                if P.get((t, b, a)) and mean(t, b, a)[0] >= sd:
                    ok = False
                    log(f'info: post-hoc {a} >= small-dense at {t} {BNAME[b]}: {mean(t, b, a)[0]:.4f} vs {sd:.4f}')
    cmp_eq('small-dense above every untuned post-hoc arm on planted/global at every beta', ok, True)
    for t, v in [('planted', -1.7), ('global', -2.7)]:
        cmp_num(f'q8 - small-dense {t} 0.05 mean', round(pdiff(P[(t, 0.05, 'seed+kfac-dW-q8')], P[(t, 0.05, 'small-dense')])['mean'], 1), v, 0.051)

    # ---------------- section 5 costs
    log('## Section 5 costs')
    def mranks(t, b, a, key='ranks'):
        return [round(float(x), 1) for x in np.mean([rowmap[(t, b, a, s)][key] for s in range(10)], axis=0)]
    def mbytes(t, b, a):
        return float(np.mean([rowmap[(t, b, a, s)]['bytes'] for s in range(10)]))
    claims = [('digits10', 'seed+kfac-dW', [2.0, 1.3, 1.0, 1.0, 1.1, 2.6], 4054), ('digits10', 'seed+kfac-dW-q8', [6.5, 5.5, 5.0, 4.8, 4.9, 6.6], 4180),
              ('digits10', 'seed+kfac-dW-q4', [15.5, 10.5, 8.9, 8.5, 8.6, 10.0], 4202), ('planted', 'seed+kfac-dW', [3, 1, 1, 1, 1, 1], 3324),
              ('planted', 'seed+kfac-dW-q8', [9.4, 7.8, 5.7, 3.3, 2.1, 1.0], None), ('global', 'seed+kfac-dW', [3, 1, 1, 1, 1, 1], 3324),
              ('global', 'seed+kfac-dW-q8', [13.8, 6.3, 5.0, 2.7, 2.0, 1.0], None)]
    for t, a, rk, by in claims:
        mr = mranks(t, 0.05, a)
        for k in range(6):
            cmp_num(f'5 {t} {a} rank l{k}', mr[k], float(rk[k]), 0.051)
        if by is not None:
            cmp_num(f'5 {t} {a} bytes', round(mbytes(t, 0.05, a)), by, 0.5)
    # leftover claims
    sp_left = max(float(np.mean([rowmap[(t, b, a, s)]['leftover'] for s in range(10)])) for t in TASKS for b in BETAS for a in ('seed+sparse-dW', 'seed+obs-dW'))
    cmp_num('max mean leftover sparse arms', round(sp_left), 3, 0.5)
    lr_left = max(float(np.mean([rowmap[(t, b, a, s)]['leftover'] for s in range(10)])) for t in TASKS for b in BETAS
                  for a in PREC if PREC[a] == 'fp32')
    cmp_num('max mean leftover fp32 low-rank arms', round(lr_left), 246, 0.5)
    for t, w, by, bb in [('digits10', 9, 3960, 220), ('planted', 12, 3312, 244), ('global', 12, 3312, 244)]:
        sp = sdpick[(t, 0.05, 'small-dense')]
        cmp_eq(f'5 sd {t}', (sp['width'], sp['bytes'], sp['bias_bytes']), (w, by, bb))
    for t, w, by, bb in [('digits10', 22, 4044, 480), ('planted', 25, 3529, 504), ('global', 25, 3529, 504)]:
        sp = sdpick[(t, 0.05, 'small-dense-q8')]
        cmp_eq(f'5 sdq8 {t}', (sp['width'], sp['bytes'], sp['bias_bytes']), (w, by, bb))
    for t, by, bb in [('digits10', 2864, 1320), ('planted', 2648, 1284), ('global', 2648, 1284)]:
        sp = sdpick[(t, 0.05, 'lora-scratch')]
        cmp_eq(f'5 lora {t}', (sp['rank'], sp['bytes'], sp['bias_bytes']), (1, by, bb))
    for t, db, bb in [('digits10', 84480, 1320), ('planted', 70912, 1284), ('global', 70912, 1284)]:
        r0 = [r for r in fr if r['task'] == t][0]
        cmp_eq(f'5 full {t}', (r0['dense_bytes'], r0['bias_bytes']), (db, bb))
    # budgets
    for t, bl in [('digits10', [2640, 4224, 8448, 16896]), ('planted', [2216, 3545, 7091, 14182]), ('global', [2216, 3545, 7091, 14182])]:
        cmp_eq(f'budgets {t}', [budget_of(t, b) for b in BETAS], bl)

    # ---------------- section 6
    log('## Section 6 divergences')
    cmp_eq('ft tune non-finite', sum(not r['finite'] for r in ftt), 0)
    cmp_eq('ft final non-finite', sum(not r['finite'] for r in ftf), 0)
    ts = [r for r in small if r.get('kind') == 'tune_seed']
    bad_runs = {(r['task'], r['arm'], r['beta'], r['lr'], r['seed']) for r in ts if not r['finite']}
    cmp_eq('small tuning runs non-finite', len(bad_runs), 5)
    cmp_eq('small tuning runs total', len({(r['task'], r['arm'], r['beta'], r['lr'], r['seed']) for r in ts}), 216)
    cmp_eq('small non-finite rows', sum(not r['finite'] for r in ts), 15)
    cmp_eq('small non-finite all digits10 lr 0.1', {(k[0], k[3]) for k in bad_runs}, {('digits10', 0.1)})
    lt = [r for r in lora if r.get('kind') == 'tune_seed']
    bad_l = {(r['task'], r['beta'], r['lr'], r['seed']) for r in lt if not r['finite']}
    cmp_eq('lora tuning runs non-finite', len(bad_l), 14)
    cmp_eq('lora tuning runs total', len({(r['task'], r['beta'], r['lr'], r['seed']) for r in lt}), 108)
    cmp_eq('lora non-finite rows', sum(not r['finite'] for r in lt), 28)
    cmp_eq('lora non-finite all lr 0.1', {k[2] for k in bad_l}, {0.1})
    cmp_eq('trained final non-finite', sum(not r['finite'] for r in small + lora if r.get('kind') in ('final', 'rival')), 0)
    # a non-finite setting was never picked
    picked = {(r['task'], r['arm'], r['beta'], r['lr']) for r in sdpick.values()}
    cmp_eq('picked settings with a non-finite tuning run', len(picked & ({(k[0], k[1], k[2], k[3]) for k in bad_runs} | {(k[0], 'lora-scratch', k[1], k[2]) for k in bad_l})), 0)
    # rival seed 1 collapse: any other final sd/rival test < 0.85 on digits10 0.05?
    low = [(r['kind'], r['task'], r['beta_name'], r['arm'], r['seed'], round(r['test'], 3)) for r in small + lora
           if r.get('kind') in ('final', 'rival') and r['test'] < 0.6]
    log(f'info: trained final/rival rows with test < 0.6: {low}')

    # ---------------- write
    with open(os.path.join(HERE, 'recompute_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
        f.write(f"\nchecks {CHECKS['n']}, mismatches {len(CHECKS['bad'])}\n")
        for b in CHECKS['bad']:
            f.write('MISMATCH ' + b + '\n')
    print(f"checks {CHECKS['n']}, mismatches {len(CHECKS['bad'])}")
    for b in CHECKS['bad']:
        print('MISMATCH', b)
    for l in OUT:
        if l.startswith('extra') or l.startswith('info'):
            print(l)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
