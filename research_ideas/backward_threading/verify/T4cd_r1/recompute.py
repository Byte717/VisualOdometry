"""Review T4cd round 1: recompute every number of RESULT_T4cd.md from the builder's JSONL records, independently of
code/t4cd_analyze.py (only common.paired_ci is shared, as the SPEC prescribes it). Parameter and MAC counts are
recomputed from freshly built frozen modules (tcommon.Looped / common.MLP), not read from the rows.

Each check compares my value with the value written in the RESULT (typed in here from RESULT_T4cd.md) and reports
MISMATCH when they differ by more than half a unit of the RESULT's last printed digit.

Usage (from this folder): recompute.py  (stdout; saved as logs/recompute.log)
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
import tcommon as T  # noqa: E402
from tcommon import C  # noqa: E402

VARS = ['rep', 'add', 'lin', 'mlp']
KS = list(range(1, 9))
PRIM = (4, 5, 6)
TUNE = [100, 101, 102]
FINAL = list(range(10))
OPTS = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
STEPS = [5000, 20000]
NCHK, MISS = 0, []


def chk(label, mine, expected):
    """expected: string as printed in the RESULT (may carry +, %, commas). Tolerance: half a unit of its last digit."""
    global NCHK
    NCHK += 1
    s = str(expected).replace(',', '').replace('%', '').replace('+', '').strip()
    if 'e' in s:
        mant, ex = s.split('e')
        dec = len(mant.split('.')[1]) if '.' in mant else 0
        tol = 0.5 * 10 ** (-dec) * 10 ** int(ex)
    else:
        dec = len(s.split('.')[1]) if '.' in s else 0
        tol = 0.5 * 10 ** (-dec) + 1e-9
    ok = abs(float(mine) - float(s)) <= tol
    if not ok:
        MISS.append((label, mine, expected))
    print(f"  {'ok' if ok else 'MISMATCH'} {label}: mine {mine:.6g} RESULT {expected}")
    return ok


def chk_ci(label, ci, mean, lo, hi, wins=None, n=10):
    chk(label + ' mean', ci['mean'], mean)
    chk(label + ' lo', ci['lo'], lo)
    chk(label + ' hi', ci['hi'], hi)
    if wins is not None:
        chk(label + ' wins', ci['wins'], str(wins))
        chk(label + ' n', ci['n'], str(n))


def chk_eq(label, mine, expected):
    global NCHK
    NCHK += 1
    ok = mine == expected
    if not ok:
        MISS.append((label, mine, expected))
    print(f"  {'ok' if ok else 'MISMATCH'} {label}: mine {mine} RESULT {expected}")


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def pci(a, b, seeds=None):
    seeds = sorted(set(a) & set(b)) if seeds is None else seeds
    return C.paired_ci([100.0 * (a[s] - b[s]) for s in seeds])


def P_of(r):
    return float(np.mean([r[f'test_K{K}'] for K in PRIM]))


def sec(t):
    print('\n' + '=' * 90 + '\n' + t + '\n' + '=' * 90)


# ------------------------------------------------------------------------------------------------ load
X = V.builder('t4cd_extrap')
NT = V.builder('t4cd_extrap_neartie')
HOPS = V.builder('t4cd_hops')
HD = V.builder('t4cd_hard')
HX = V.builder('t4cd_hard_extra')
T3 = V.builder('t3_extrap')


def by_seed(rows, **kw):
    out = {}
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            assert r['seed'] not in out, ('duplicate seed', kw, r['seed'])
            out[r['seed']] = r
    return out


def main():
    sec('Section 1: record counts, code identities, errors')
    chk('t4cd_extrap rows', len(X), '210')
    cnt = Counter(r['protocol'] for r in X)
    for p, n in (('check-t3', 10), ('s2', 120), ('final', 40), ('shared', 40)):
        chk(f'extrap {p} rows', cnt[p], str(n))
    chk_eq('extrap codes', sorted(set(r['code'] for r in X)), ['455b21672767909f'])
    chk('neartie rows', len(NT), '170')
    chk('hops rows', len(HOPS), '90')
    chk_eq('neartie/hops codes', sorted(set(r['code'] for r in NT + HOPS)), ['f3f2109372baf5b9'])
    chk('hard rows', len(HD), '281')
    ch = Counter(r['stage'] for r in HD)
    for p, n in (('s2', 210), ('pick', 1), ('final', 70)):
        chk(f'hard {p} rows', ch[p], str(n))
    chk_eq('hard codes', sorted(set(r['code'] for r in HD)), ['0c6b80073289decc'])
    chk('hard_extra rows', len(HX), '120')
    chk_eq('hard_extra codes', sorted(set(r['code'] for r in HX)), ['a9c93fb6693d1479'])
    chk('rows with error (all files)', sum('error' in r for r in X + NT + HOPS + HD + HX), '0')

    sec('Section 2: built-in checks')
    t3f = by_seed([r for r in T3 if r.get('stage') == 'final' and r['arm'] == 'ex-loop'])
    ck = by_seed([r for r in X if r['protocol'] == 'check-t3'])
    print('  T3 ex-loop recipe', {(r['cfg'], r['c'], r['opt'], r['lr'], r['steps']) for r in t3f.values()},
          'check recipe', {(r['cfg'], r['c'], r['opt'], r['lr'], r['steps']) for r in ck.values()})
    neq = sum(all(ck[s][f'test_K{K}'] == t3f[s][f'test_K{K}'] for K in range(1, 7)) and
              all(ck[s][f'val_K{K}'] == t3f[s][f'val_K{K}'] for K in (1, 2, 3)) for s in FINAL)
    chk('check (b) seeds bit-equal to T3', neq, '10')
    for name, rows, n_expect in (('T4c s2', [r for r in X if r['protocol'] == 's2'], 75),
                                 ('T4d s2+final', [r for r in HD if r['stage'] in ('s2', 'final')], 105)):
        md = [r['check_maxdiff'] for r in rows]
        fin = [x for x in md if x is not None and np.isfinite(x)]
        print(f'  {name}: max finite check_maxdiff {max(fin)}')
        chk(f'{name} rows with check not computable', len(md) - len(fin), str(n_expect))
    allmd = [r['check_maxdiff'] for r in X + NT + HD + HX if 'check_maxdiff' in r]
    chk('max finite check_maxdiff over all files', max(x for x in allmd if np.isfinite(x)), '0')
    nc_final = [r for r in HD if r['stage'] == 'final' and not np.isfinite(r['check_maxdiff'])]
    chk('T4d final rows with check not computable (RESULT: all stage 2)', len(nc_final), '0')
    fa, sh = by_seed([r for r in X if r['protocol'] == 'final' and r['variant'] == 'mlp']), \
        by_seed([r for r in X if r['protocol'] == 'shared' and r['variant'] == 'mlp'])
    chk('mlp final == shared, seeds bit-equal K1-8', sum(all(fa[s][f'test_K{K}'] == sh[s][f'test_K{K}'] for K in KS)
                                                        for s in FINAL), '10')
    chk('hop reload checks passed', sum(r['reload_check'] for r in HOPS), '90')
    base = {(r['cfg'], r['seed']): r for r in HD if r['stage'] == 'final'}
    for cfg in ('mlp_23_T6', 'plain_d7', 'plain_d5'):
        n = sum(r['val'] == base[(cfg, r['seed'])]['val'] for r in HX if r['protocol'] == 'long' and r['cfg'] == cfg
                and r['steps'] == 20000)
        chk(f'long-run 20k checkpoint == final val, {cfg}', n, '10')

    # ------------------------------------------------------------------------------------------ picks T4c
    sec('Section 3: T4c recipe picks (my own tie rule, from val floats and from exact counts)')
    s2 = [r for r in X if r['protocol'] == 's2']
    picks = {}
    exp_pick = {'rep': (('adam', 0.001, 20000), 17695, ('sgd', 0.01, 20000), 17679, 0),
                'add': (('sgd', 0.01, 20000), 18000, ('sgd', 0.03, 20000), 18000, 1),
                'lin': (('sgd', 0.03, 5000), 18000, ('adam', 0.001, 20000), 18000, 4),
                'mlp': (('sgd', 0.01, 5000), 18000, ('sgd', 0.03, 5000), 18000, 4)}
    for v in VARS:
        tot, meanv = {}, {}
        for o, lr in OPTS:
            for st in STEPS:
                rr = [r for r in s2 if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                assert sorted(r['seed'] for r in rr) == TUNE and all(r['pair'] if 'pair' in r else True for r in rr)
                assert all((r['i'], r['j']) == (2, 3) for r in rr)
                # exact counts from the val floats (2,000 examples per K)
                tot[(o, lr, st)] = sum(int(round(r[f'val_K{K}'] * 2000)) for r in rr for K in (1, 2, 3))
                meanv[(o, lr, st)] = float(np.mean([np.mean([r[f'val_K{K}'] for K in (1, 2, 3)]) for r in rr]))
        # SPEC: highest mean val; ties -> fewer steps, smaller lr, SGD before Adam
        key = lambda k: (-tot[k], k[2], k[1], 0 if k[0] == 'sgd' else 1)
        order = sorted(tot, key=key)
        keyf = lambda k: (-meanv[k], k[2], k[1], 0 if k[0] == 'sgd' else 1)
        orderf = sorted(meanv, key=keyf)
        pk = order[0]
        picks[v] = pk
        print(f'  {v}: pick {pk} total {tot[pk]}; float-rule pick {orderf[0]}; top 6: ' +
              ', '.join(f'{k}:{tot[k]}' for k in order[:6]))
        e = exp_pick[v]
        chk_eq(f'{v} pick', pk, e[0])
        chk_eq(f'{v} float-rule pick', orderf[0], e[0])
        chk(f'{v} pick val', tot[pk], str(e[1]))
        chk_eq(f'{v} runner-up', order[1], e[2])
        chk(f'{v} runner-up val', tot[order[1]], str(e[3]))
        chk(f'{v} recipes tied with pick', sum(tot[k] == tot[pk] for k in tot) - 1, str(e[4]))
        dv = [r for r in s2 if r['variant'] == v and r['diverged'] and (r['opt'], r['lr'], r['steps']) == pk]
        chk(f'{v} picked recipe diverged tuning rows', len(dv), '0')
        # every stage-2 row was val-only
        assert not any(k.startswith('test') for r in s2 for k in r), 'test field in a stage-2 row'
    print('  no stage-2 row has a test field (val only)')

    # ------------------------------------------------------------------------------------------ finals T4c
    F = {v: by_seed([r for r in X if r['protocol'] == 'final' and r['variant'] == v]) for v in VARS}
    for v in VARS:
        rs = F[v]
        assert sorted(rs) == FINAL
        rec = {(r['opt'], r['lr'], r['steps']) for r in rs.values()}
        chk_eq(f'{v} final recipe equals pick', rec, {picks[v]})
        assert all((r['i'], r['j'], r['c']) == (2, 3, 0) for r in rs.values())
        assert all(r['alpha0'] == (1.0 if v == 'add' else None) for r in rs.values())
    P = {v: {s: P_of(F[v][s]) for s in FINAL} for v in VARS}
    sec('HT14 / HT15 / HT16 (pre-registered)')
    ci = pci(P['add'], P['rep']); chk_ci('HT14 add-rep', ci, '+49.47', '+46.86', '+51.92', 10); chk_eq('HT14 mark', mark(ci), 'WORKS')
    ci = pci(P['mlp'], P['add']); chk_ci('HT15 mlp-add', ci, '+16.88', '+13.99', '+20.02', 10); chk_eq('HT15 mlp mark', mark(ci), 'WORKS')
    ci = pci(P['lin'], P['add']); chk_ci('HT15 lin-add', ci, '+27.72', '+25.37', '+30.08', 10); chk_eq('HT15 lin mark', mark(ci), 'WORKS')
    ci = pci(P['mlp'], P['lin']); chk_ci('mlp-lin', ci, '-10.84', '-11.86', '-9.73', 0)
    chk('mlp-rep', pci(P['mlp'], P['rep'])['mean'], '+66.35')
    chk('lin-rep', pci(P['lin'], P['rep'])['mean'], '+77.19')

    def over(r, off):
        return float(np.mean([r[f'test_K{K}_T{K + off}'] - r[f'test_K{K}'] for K in (1, 2, 3)]))
    exp16 = {'rep': ('-71.65', '-73.64', '-69.71'), 'add': ('-61.81', '-62.50', '-61.03'),
             'lin': ('-56.59', '-56.79', '-56.41'), 'mlp': ('-57.38', '-57.70', '-57.09')}
    for v in VARS:
        ci = C.paired_ci([100 * over(F[v][s], 2) for s in FINAL])
        chk_ci(f'HT16 {v}', ci, *exp16[v], 0)
        chk_eq(f'HT16 {v} mark', mark(ci), 'FAILS')
        chk_eq(f'HT16 {v} falls', (-ci['mean'] >= 0.5 and -ci['hi'] > 0), True)

    sec('4.1 per-K table (mean +- sd ddof 0), P, majority, lowest seeds, per-K diffs')
    exp41 = {'rep': ['99.93', '99.53', '94.92', '20.88', '18.95', '18.93', '18.06', '18.49', '19.59'],
             'add': ['100.00', '100.00', '100.00', '75.57', '69.98', '61.62', '62.30', '57.48', '69.06'],
             'lin': ['100.00', '100.00', '100.00', '97.97', '96.68', '95.68', '95.59', '94.63', '96.78'],
             'mlp': ['100.00', '99.97', '99.89', '89.52', '84.99', '83.30', '82.01', '79.53', '85.94']}
    exp41sd = {'rep': ['2.52', '2.02', '2.45', '1.91', '1.47', '1.92'], 'add': ['3.51', '5.04', '6.37', '4.16', '3.33', '4.41'],
               'lin': ['0.75', '0.90', '1.60', '0.61', '1.44', '0.82'], 'mlp': ['3.52', '2.52', '2.59', '4.11', '5.42', '1.65']}
    for v in VARS:
        vals = [100 * np.mean([F[v][s][f'test_K{K}'] for s in FINAL]) for K in KS] + [100 * np.mean(list(P[v].values()))]
        sds = [100 * np.std([F[v][s][f'test_K{K}'] for s in FINAL]) for K in (4, 5, 6, 7, 8)] + \
            [100 * np.std(list(P[v].values()))]
        for k, (a, e) in enumerate(zip(vals, exp41[v])):
            chk(f'4.1 {v} col{k}', a, e)
        for k, (a, e) in enumerate(zip(sds, exp41sd[v])):
            chk(f'4.1 {v} sd col{k}', a, e)
    maj = [100 * np.mean([F['rep'][s][f'test_majority_K{K}'] for s in FINAL]) for K in KS]
    for K, e in zip(KS, ['17.39', '17.30', '17.36', '17.54', '17.31', '17.30', '17.38', '17.36']):
        chk(f'majority K{K}', maj[K - 1], e)
    # majority must be identical for all variants (same test sets)
    assert all(F[v][s][f'test_majority_K{K}'] == F['rep'][s][f'test_majority_K{K}'] for v in VARS for s in FINAL for K in KS)
    for (a, b), exp in ((('add', 'rep'), ('+44.24', '+39.00')), (('mlp', 'add'), ('+19.71', '+22.05')),
                        (('lin', 'add'), ('+33.29', '+37.15'))):
        for K in (4, 5, 6, 7, 8):
            ci = pci({s: F[a][s][f'test_K{K}'] for s in FINAL}, {s: F[b][s][f'test_K{K}'] for s in FINAL})
            chk_eq(f'per-K {a}-{b} K{K} mark WORKS 10/10', (mark(ci), ci['wins']), ('WORKS', 10))
            if K == 7:
                chk(f'{a}-{b} K7', ci['mean'], exp[0])
            if K == 8:
                chk(f'{a}-{b} K8', ci['mean'], exp[1])
    explow = {'lin': ('96.66', '94.40', '92.92'), 'mlp': ('83.10', '80.66', '80.72'), 'add': ('70.36', '60.54', '52.28'),
              'rep': ('16.74', '15.46', '14.94')}
    for v in VARS:
        for K, e in zip(PRIM, explow[v]):
            chk(f'lowest seed {v} K{K}', 100 * min(F[v][s][f'test_K{K}'] for s in FINAL), e)
    chk('rep unseen-K min', 100 * min(np.mean([F['rep'][s][f'test_K{K}'] for s in FINAL]) for K in range(4, 9)), '18.1')
    chk('rep unseen-K max', 100 * max(np.mean([F['rep'][s][f'test_K{K}'] for s in FINAL]) for K in range(4, 9)), '20.9')
    chk('majority unseen min', min(maj[3:]), '17.3')
    chk('majority unseen max', max(maj[3:]), '17.5')

    sec('4.2 shared recipe')
    S = {v: by_seed([r for r in X if r['protocol'] == 'shared' and r['variant'] == v]) for v in VARS}
    for v in VARS:
        chk_eq(f'{v} shared recipe', {(r['opt'], r['lr'], r['steps']) for r in S[v].values()}, {('sgd', 0.01, 5000)})
    exp42 = {'rep': ['68.44', '21.50', '19.97', '17.42', '18.84', '18.45', '19.63', '1.45'],
             'add': ['95.99', '57.57', '55.90', '47.16', '52.71', '45.97', '53.55', '6.08'],
             'lin': ['99.97', '81.96', '78.14', '72.08', '72.42', '65.71', '77.39', '3.48'],
             'mlp': ['99.89', '89.52', '84.99', '83.30', '82.01', '79.53', '85.94', '1.65']}
    PS = {v: {s: P_of(S[v][s]) for s in FINAL} for v in VARS}
    for v in VARS:
        vals = [100 * np.mean([S[v][s][f'test_K{K}'] for s in FINAL]) for K in (3, 4, 5, 6, 7, 8)] + \
            [100 * np.mean(list(PS[v].values())), 100 * np.std(list(PS[v].values()))]
        for k, (a, e) in enumerate(zip(vals, exp42[v])):
            chk(f'4.2 {v} col{k}', a, e)
    ci = pci(PS['add'], PS['rep']); chk_ci('shared add-rep', ci, '+33.92', '+30.16', '+37.44', 10)
    ci = pci(PS['mlp'], PS['add']); chk_ci('shared mlp-add', ci, '+32.39', '+28.47', '+36.68', 10)
    ci = pci(PS['lin'], PS['add']); chk_ci('shared lin-add', ci, '+23.85', '+20.11', '+27.68', 10)
    ci = pci(PS['mlp'], PS['lin']); chk_ci('shared mlp-lin', ci, '+8.54', '+6.03', '+11.11', 10)
    for (a, b) in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add')):
        for K in (4, 5, 6, 7, 8):
            ci = pci({s: S[a][s][f'test_K{K}'] for s in FINAL}, {s: S[b][s][f'test_K{K}'] for s in FINAL})
            chk_eq(f'shared per-K {a}-{b} K{K} WORKS', mark(ci), 'WORKS')
    for v, e in zip(VARS, ('-59.06', '-62.97', '-59.05', '-57.38')):
        ci = C.paired_ci([100 * over(S[v][s], 2) for s in FINAL])
        chk(f'shared HT16 {v}', ci['mean'], e)
        chk_eq(f'shared HT16 {v} mark', mark(ci), 'FAILS')

    sec('4.3 near-tie table (my own grouping)')
    tot_by = {}
    for v in VARS:
        for o, lr in OPTS:
            for st in STEPS:
                rr = [r for r in s2 if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                tot_by[(v, o, lr, st)] = sum(int(round(r[f'val_K{K}'] * 2000)) for r in rr for K in (1, 2, 3))
    pool = defaultdict(dict)       # (v, recipe) -> seed -> row
    for r in [x for x in X if x['protocol'] in ('final', 'shared')] + NT:
        k = (r['variant'], (r['opt'], r['lr'], r['steps']))
        if r['seed'] in pool[k]:
            # same recipe in two protocols: must be bit-equal
            a = pool[k][r['seed']]
            assert all(a[f'test_K{K}'] == r[f'test_K{K}'] for K in KS), ('duplicate differs', k, r['seed'])
            continue
        pool[k][r['seed']] = r
    sets = {}
    exp43 = {
        'rep': [(('adam', 0.001, 20000), 17695, '19.59', '1.92'), (('sgd', 0.01, 20000), 17679, '18.64', '1.47'),
                (('adam', 0.003, 20000), 17665, '21.70', '1.92')],
        'add': [(('sgd', 0.01, 20000), 18000, '69.06', '4.41'), (('sgd', 0.03, 20000), 18000, '70.57', '24.89'),
                (('adam', 0.001, 20000), 17979, '62.92', '7.84'), (('adam', 0.003, 20000), 17975, '93.44', '1.67'),
                (('sgd', 0.03, 5000), 17954, '62.48', '25.05')],
        'lin': [(('sgd', 0.03, 5000), 18000, '96.78', '0.82'), (('adam', 0.001, 20000), 18000, '88.51', '2.79'),
                (('adam', 0.003, 20000), 18000, '97.63', '3.22'), (('sgd', 0.01, 20000), 18000, '79.77', '3.50'),
                (('sgd', 0.03, 20000), 18000, '96.89', '0.91'), (('sgd', 0.01, 5000), 17981, '77.39', '3.48'),
                (('adam', 0.001, 5000), 17975, '68.34', '3.74')],
        'mlp': [(('sgd', 0.01, 5000), 18000, '85.94', '1.65'), (('sgd', 0.03, 5000), 18000, '95.70', '3.17'),
                (('adam', 0.001, 20000), 18000, '92.76', '2.12'), (('sgd', 0.01, 20000), 18000, '88.11', '2.03'),
                (('sgd', 0.03, 20000), 18000, '97.06', '1.21'), (('adam', 0.003, 20000), 17999, '98.46', '1.22'),
                (('adam', 0.003, 5000), 17993, '93.04', '2.86')]}
    for v in VARS:
        tp = tot_by[(v, *picks[v])]
        near = sorted([k for k in [(o, lr, st) for o, lr in OPTS for st in STEPS] if tp - tot_by[(v, *k)] <= 50],
                      key=lambda k: (-tot_by[(v, *k)], k[2], k[1], 0 if k[0] == 'sgd' else 1))
        chk_eq(f'{v} near-tied recipe set', set(near), {e[0] for e in exp43[v]})
        sets[v] = {}
        for k in near:
            rows = pool[(v, k)]
            assert sorted(rows) == FINAL, (v, k, sorted(rows))
            sets[v][k] = {s: P_of(rows[s]) for s in FINAL}
        for k, tot, pm, psd in exp43[v]:
            chk(f'4.3 {v} {k} val', tot_by[(v, *k)], str(tot))
            chk(f'4.3 {v} {k} P mean', 100 * np.mean(list(sets[v][k].values())), pm)
            chk(f'4.3 {v} {k} P sd', 100 * np.std(list(sets[v][k].values())), psd)
            rows = pool[(v, k)]
            print(f'     {v} {k}: test K4-8 ' + '/'.join(f"{100 * np.mean([rows[s][f'test_K{K}'] for s in FINAL]):.1f}"
                                                         for K in (4, 5, 6, 7, 8)) +
                  f"; HT16 {np.mean([100 * over(rows[s], 2) for s in FINAL]):+.1f}; diverged "
                  f"{sum(rows[s]['diverged'] for s in FINAL)}; per-seed P " +
                  ' '.join(f'{100 * sets[v][k][s]:.1f}' for s in FINAL))
    print('  near-tie new runs (rows / 10):', len(NT) / 10)
    for (a, b), (n, nw, rng) in ((('add', 'rep'), (15, 15, ('+40.79', '+74.80'))), (('mlp', 'add'), (35, 30, ('-7.51', '+35.98'))),
                                 (('lin', 'add'), (35, 25, ('-25.10', '+35.15'))), (('mlp', 'lin'), (49, 28, None))):
        marks, means = Counter(), []
        for ka, A in sets[a].items():
            for kb, B in sets[b].items():
                ci = pci(A, B)
                marks[mark(ci)] += 1
                means.append(ci['mean'])
        print(f'  {a}-{b}: {dict(marks)}; mean d {min(means):+.2f} .. {max(means):+.2f}')
        chk(f'4.3 {a}-{b} pairs', sum(marks.values()), str(n))
        chk(f'4.3 {a}-{b} WORKS', marks['WORKS'], str(nw))
        if rng:
            chk(f'4.3 {a}-{b} min d', min(means), rng[0]); chk(f'4.3 {a}-{b} max d', max(means), rng[1])
    print('  RESULT 4.3 also gives: mlp-add UNCLEAR 2 FAILS 3; lin-add UNCLEAR 6 FAILS 4; mlp-lin UNCLEAR 8 FAILS 13')
    for v in VARS:
        mk = Counter(mark(C.paired_ci([100 * over(pool[(v, k)][s], 2) for s in FINAL])) for k in sets[v])
        chk_eq(f'HT16 FAILS at every near-tied recipe {v}', dict(mk), {'FAILS': len(sets[v])})
    rng = {v: (min(100 * np.mean(list(x.values())) for x in sets[v].values()),
               max(100 * np.mean(list(x.values())) for x in sets[v].values())) for v in VARS}
    chk('add near-tie P min', rng['add'][0], '62.48'); chk('add near-tie P max', rng['add'][1], '93.44')
    chk('lin near-tie P min', rng['lin'][0], '68.34'); chk('lin near-tie P max', rng['lin'][1], '97.63')
    chk('mlp near-tie P min', rng['mlp'][0], '85.94'); chk('mlp near-tie P max', rng['mlp'][1], '98.46')
    chk('max spread (points, "up to 31")', max(rng[v][1] - rng[v][0] for v in VARS), '31')

    sec('4.4 overthinking details')
    exp44 = {'rep': {2: ['0.56', '99.53', '0.48', '27.19', '19.42'], 3: ['0.40', '94.92', '12.19', '19.84', '17.81'],
                     6: ['17.88', '18.93', '16.07', '17.77', '17.59']},
             'add': {2: ['0.00', '100.00', '0.00', '39.19', '41.97'], 3: ['0.00', '100.00', '1.87', '39.32', '44.45'],
                     6: ['12.89', '61.62', '13.28', '35.94', '37.69']},
             'lin': {2: ['0.00', '100.00', '0.00', '45.37', '59.06'], 3: ['0.00', '100.00', '0.05', '48.84', '62.48'],
                     6: ['1.33', '95.68', '1.54', '48.73', '61.22']},
             'mlp': {2: ['0.00', '99.97', '0.00', '44.26', '56.71'], 3: ['0.01', '99.89', '0.33', '47.36', '59.70'],
                     6: ['5.27', '83.30', '5.12', '45.96', '53.76']}}
    for v in VARS:
        for K, ev in exp44[v].items():
            for off, e in zip((-1, 0, 1, 2, 4), ev):
                key = f'test_K{K}' if off == 0 else f'test_K{K}_T{K + off}'
                chk(f'4.4 {v} K{K} off{off}', 100 * np.mean([F[v][s][key] for s in FINAL]), e)
    for off, ev in ((1, ('-93.67', '-99.37', '-99.98', '-99.84')), (4, ('-79.20', '-57.77', '-42.80', '-44.63'))):
        for v, e in zip(VARS, ev):
            chk(f'off+{off} {v}', np.mean([100 * over(F[v][s], off) for s in FINAL]), e)
    for v, e in zip(VARS, ('-96.75', '-100.00', '-100.00', '-99.93')):
        chk(f'off-1 {v}', np.mean([100 * np.mean([F[v][s][f'test_K{K}_T{K - 1}'] - F[v][s][f'test_K{K}'] for K in (2, 3)])
                                   for s in FINAL]), e)
    inj = [100 * np.mean([F[v][s][f'test_K{K}_T{K + 1}'] for s in FINAL]) for v in ('add', 'lin', 'mlp') for K in (1, 2, 3)]
    chk('one pass more, injected, min', min(inj), '0.0'); chk('one pass more, injected, max', max(inj), '1.9')
    rp = [100 * np.mean([F['rep'][s][f'test_K{K}_T{K + 1}'] for s in FINAL]) for K in (1, 2, 3)]
    chk('one pass more, rep, min', min(rp), '0.5'); chk('one pass more, rep, max', max(rp), '12.2')
    exppc = {'rep': ['1.23', '1.09', '1.17', '1.01', '0.996', '0.962', '0.905'],
             'add': ['1.25', '1.23', '1.19', '1.12', '1.07', '1.11', '1.07'],
             'lin': ['1.71', '1.53', '1.40', '1.44', '1.38', '1.48', '1.37'],
             'mlp': ['1.38', '1.33', '1.19', '1.16', '1.15', '1.19', '1.16']}
    for v in VARS:
        arr = np.array([F[v][s]['pchange_K3'] for s in FINAL], float).mean(0)
        for t, e in enumerate(exppc[v]):
            chk(f'pchange K3 {v} t{t + 1}', arr[t], e)
    for v, (lo, hi) in zip(VARS, (('0.79', '1.25'), ('1.03', '1.26'), ('1.36', '1.71'), ('1.13', '1.39'))):
        allv = np.concatenate([np.array([F[v][s][f'pchange_K{K}'] for s in FINAL], float).mean(0) for K in KS])
        chk(f'pchange range {v} min', allv.min(), lo); chk(f'pchange range {v} max', allv.max(), hi)
        chk(f'pchange excluded {v}', sum(F[v][s][f'pchange_excluded_K{K}'] for s in FINAL for K in KS), '0')
    for v, (a, b) in zip(VARS, (('10.2', '192'), ('7.06', '9.56'), ('4.17', '6.16'), ('5.35', '8.78'))):
        arr = np.array([F[v][s]['znorm_K6'] for s in FINAL], float).mean(0)
        chk(f'|z| K6 t1 {v}', arr[0], a); chk(f'|z| K6 t11 {v}', arr[10], b)
        assert len(arr) == 11

    sec('4.5 hop test (agreement with pi^T(s)) from the hop rows; base rates recomputed from the test sets')
    H = defaultdict(dict)
    for r in HOPS:
        H[(r['protocol'], r['cfg'])][r['seed']] = r
    exp45 = {'rep': ['92.4', '87.3', '73.5', '21.1', '19.2', '18.6', '18.4', '17.2', '17.3'],
             'add': ['99.3', '98.4', '96.5', '79.4', '72.6', '63.3', '59.4', '58.7', '55.0'],
             'lin': ['100.0', '100.0', '99.9', '98.5', '97.4', '96.5', '95.4', '95.1', '94.9'],
             'mlp': ['99.2', '98.6', '97.4', '91.7', '89.2', '85.8', '83.6', '83.0', '81.7']}
    # independent base rate b(K, T) from regenerated test sets
    import t4cd_extrap as XX
    data = XX.Data()

    def walk(Xin, TT):
        n = 6
        pi = Xin[:, :36].view(-1, n, n).argmax(-1)
        cur = Xin[:, 36:42].argmax(-1)
        out = []
        import torch
        ar = torch.arange(len(cur))
        for _ in range(TT):
            cur = pi[ar, cur]
            out.append(cur.clone())
        return out
    bK = {}
    for s in FINAL:
        for K in KS:
            Xin, y = data(s)['test'][K]
            w = walk(Xin, 12)
            assert bool((w[K - 1] == y).all())
            bK[(s, K)] = [float((w[t] == y).float().mean()) for t in range(12)]
    for v in VARS:
        rr = H[('final', f'{v}_23')]
        assert sorted(rr) == FINAL
        ag = np.array([[rr[s][f'agree_K{K}'] for K in KS] for s in FINAL])
        m = ag.mean((0, 1))
        for idx, (TT, e) in enumerate(zip((1, 2, 3, 4, 5, 6, 8, 10, 12), exp45[v])):
            chk(f'4.5 {v} T{TT}', 100 * m[TT - 1], e)
        # agreement at T = K + 1 on the K = 1-3 test sets
        chk_eq(f'hop rows base == my base {v}', all(np.allclose(rr[s][f'base_K{K}'], bK[(s, K)], atol=0) for s in FINAL
                                                  for K in KS), True)
        # acc at T = K in the hop rows must equal the recorded final test accuracy
        chk_eq(f'hop acc(K,K) == final test {v}', all(rr[s][f'acc_K{K}'][K - 1] == F[v][s][f'test_K{K}'] for s in FINAL
                                                      for K in KS), True)
    for v, e in zip(('lin', 'mlp', 'add', 'rep'), ('99.9', '99.3', '96.8', '65.5')):
        rr = H[('final', f'{v}_23')]
        chk(f'T=K+1 agreement K1-3 {v}', 100 * np.mean([rr[s][f'agree_K{K}'][K] for s in FINAL for K in (1, 2, 3)]), e)
    b2 = 100 * np.mean([np.mean([bK[(s, K)][K + 1] for s in FINAL]) for K in (1, 2, 3)])
    b4 = 100 * np.mean([np.mean([bK[(s, K)][K + 3] for s in FINAL]) for K in (1, 2, 3)])
    chk('b(K,K+2)', b2, '43.66'); chk('b(K,K+4)', b4, '57.70')
    for v, e2 in zip(('lin', 'mlp', 'add', 'rep'), ('43.41', '42.57', '38.19', '26.47')):
        chk(f'acc(K,K+2) {v}', 100 * np.mean([np.mean([F[v][s][f'test_K{K}_T{K + 2}'] for s in FINAL]) for K in (1, 2, 3)]), e2)
    for v, e4 in zip(('lin', 'mlp'), ('57.20', '55.32')):
        chk(f'acc(K,K+4) {v}', 100 * np.mean([np.mean([F[v][s][f'test_K{K}_T{K + 4}'] for s in FINAL]) for K in (1, 2, 3)]), e4)
    rr = H[('check-t3', 'mlp_12')]
    ag = np.array([[rr[s][f'agree_K{K}'] for K in KS] for s in FINAL]).mean((0, 1))
    for TT, e in zip((1, 2, 3, 4), ('99.1', '98.2', '97.0', '91.3')):
        chk(f'mlp_12 agreement T{TT}', 100 * ag[TT - 1], e)
    chk('mlp_12 acc(K,K+2)', 100 * np.mean([np.mean([ck[s][f'test_K{K}_T{K + 2}'] for s in FINAL]) for K in (1, 2, 3)]), '42.70')
    lin6 = 100 * np.mean([H[('final', 'lin_23')][s]['agree_K6'][5] for s in FINAL])
    chk('lin hops at K=6', lin6, '95.7')

    sec('4.6 K bit zeroed')
    for prot, D, ev in (('final', F, (('+0.36', '-0.04', '+0.76'), ('+6.27', '+5.09', '+7.38'), ('+1.24', '+0.91', '+1.59'),
                                       ('+6.73', '+5.70', '+7.83'))),
                        ('shared', S, (('+0.31', None, None), ('+6.80', None, None), ('+7.74', None, None), ('+6.73', None, None)))):
        for v, e in zip(VARS, ev):
            Pz = {s: np.mean([D[v][s][f'test_K{K}_noKbit'] for K in PRIM]) for s in FINAL}
            ci = pci(Pz, {s: P_of(D[v][s]) for s in FINAL})
            chk(f'{prot} Kbit {v} mean', ci['mean'], e[0])
            if e[1]:
                chk(f'{prot} Kbit {v} lo', ci['lo'], e[1]); chk(f'{prot} Kbit {v} hi', ci['hi'], e[2])

    sec('4.7 references')
    pp = by_seed([r for r in T3 if r.get('stage') == 'final' and r['arm'] == 'ex-plain-param'])
    print('  T3 ex-plain-param', {(r['cfg'], r['depth'], r['params'], r['opt'], r['lr'], r['steps']) for r in pp.values()})
    P3 = {s: P_of(pp[s]) for s in FINAL}
    chk('T3 plain-param P', 100 * np.mean(list(P3.values())), '28.65'); chk('T3 plain-param P sd', 100 * np.std(list(P3.values())), '1.24')
    for v, e in zip(VARS, (('-9.06', '-10.46', '-7.83'), ('+40.40', '+37.84', '+42.76'), ('+68.13', '+67.35', '+68.78'),
                           ('+57.28', '+56.45', '+58.24'))):
        chk_ci(f'{v} - T3 plain-param', pci(P[v], P3), *e)
    chk('mlp_12 K7', 100 * np.mean([ck[s]['test_K7'] for s in FINAL]), '78.75')
    chk('mlp_12 K7 sd', 100 * np.std([ck[s]['test_K7'] for s in FINAL]), '6.34')
    chk('mlp_12 K8', 100 * np.mean([ck[s]['test_K8'] for s in FINAL]), '72.86')
    chk('mlp_12 K8 sd', 100 * np.std([ck[s]['test_K8'] for s in FINAL]), '5.30')
    Pm = {s: P_of(ck[s]) for s in FINAL}
    chk('mlp_12 P', 100 * np.mean(list(Pm.values())), '83.29'); chk('mlp_12 P sd', 100 * np.std(list(Pm.values())), '5.20')
    chk_ci('lin_23 - mlp_12', pci(P['lin'], Pm), '+13.49', '+10.73', '+16.99')
    chk_ci('mlp_23 - mlp_12', pci(P['mlp'], Pm), '+2.65', '-0.41', '+6.57')
    chk('add_23 - mlp_12', pci(P['add'], Pm)['mean'], '-14.24'); chk('rep_23 - mlp_12', pci(P['rep'], Pm)['mean'], '-63.70')

    sec('4.8 path sizes')
    for v, key, e in (('add', 'alpha', ('0.714', '0.074')), ('lin', 'path_F_norm', ('6.593', '0.183')),
                      ('mlp', 'path_G1_norm', ('11.569', '0.084')), ('mlp', 'path_G2_norm', ('4.584', '0.116'))):
        x = [F[v][s][key] for s in FINAL]
        chk(f'{v} {key}', np.mean(x), e[0]); chk(f'{v} {key} sd', np.std(x), e[1])

    # ------------------------------------------------------------------------------------------ T4d
    sec('4.9 T4d picks (my own rule), finals, differences')
    d2 = [r for r in HD if r['stage'] == 's2']
    exp_d = {'rep_23_T6': (7960, 279, 1), 'add_23_T6': (8427, 92, 3), 'lin_23_T6': (8749, 62, 3), 'mlp_23_T6': (8851, 155, 2),
             'plain_d5': (8918, 463, 0), 'plain_d7': (8746, 359, 0), 'plain_d25': (7151, 280, 0)}
    exp_dpick = {c: ('adam', 0.003, 20000) for c in exp_d}
    exp_dpick['plain_d25'] = ('sgd', 0.01, 20000)
    dp = {}
    for cfg, (tv, gap, ndv) in exp_d.items():
        tot = {}
        for o, lr in OPTS:
            for st in STEPS:
                rr = [r for r in d2 if r['cfg'] == cfg and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
                assert sorted(r['seed'] for r in rr) == TUNE
                tot[(o, lr, st)] = sum(int(round(r['val'] * 5000)) for r in rr)
        order = sorted(tot, key=lambda k: (-tot[k], k[2], k[1], 0 if k[0] == 'sgd' else 1))
        dp[cfg] = (order[0], tot[order[0]])
        chk_eq(f'T4d {cfg} pick', order[0], exp_dpick[cfg])
        chk(f'T4d {cfg} val', tot[order[0]], str(tv))
        chk(f'T4d {cfg} runner-up gap', tot[order[0]] - tot[order[1]], str(gap))
        chk(f'T4d {cfg} tuning runs diverged', len({(r['opt'], r['lr'], r['seed']) for r in d2 if r['cfg'] == cfg and r['diverged']}),
            str(ndv))
        chk_eq(f'T4d {cfg} ties with pick', sum(tot[k] == tot[order[0]] for k in tot) - 1, 0)
        assert not any(k.startswith('test') and k != 'test_majority' for r in d2 for k in r)
    loops = [f'{v}_23_T6' for v in VARS]
    best = max(loops, key=lambda c: dp[c][1])
    chk_eq('T4d best loop on val', best, 'mlp_23_T6')
    print('  loop val totals:', {c: dp[c][1] for c in loops}, '; best-loop margin over runner-up:',
          dp['mlp_23_T6'][1] - dp['lin_23_T6'][1])
    chk_eq('plain_d5 has more val answers than every loop', all(dp['plain_d5'][1] > dp[c][1] for c in loops), True)
    pk = [r for r in HD if r['stage'] == 'pick'][-1]
    chk_eq('recorded pick row', (pk['best_variant'], pk['plain_depths']),
           ('mlp', {'hd-plain-same': 5, 'hd-plain-param': 7, 'hd-plain-flop': 25}))
    # independent depth rule and param / MAC counts from fresh modules
    import t4cd_hard as HH
    mlp_loop = HH.make_loop('mlp', 0)
    path = sum(p.numel() for p in mlp_loop.path_parameters())
    d_param = 5 + int(round(path / (64 * 64 + 64)))
    d_flop = 5 + (6 - 1) * (3 - 2 + 1 + 2)
    chk_eq('plain-param depth from path params', d_param, 7)
    chk_eq('plain-flop depth', d_flop, 25)
    FD = defaultdict(dict)
    for r in HD:
        if r['stage'] == 'final':
            FD[r['cfg']][r['seed']] = r
    expF = {'rep_23_T6': ('53.66', '1.47', 21832, 62464), 'add_23_T6': ('57.90', '0.74', 21833, 62464),
            'lin_23_T6': ('58.27', '0.72', 25928, 82944), 'mlp_23_T6': ('60.16', '1.60', 30152, 103424),
            'plain_d5': ('59.33', '0.65', 21832, 21504), 'plain_d7': ('58.75', '1.06', 30152, 29696),
            'plain_d25': ('47.34', '1.08', 105032, 103424)}
    for cfg, (m, sd, npar, mac) in expF.items():
        rs = FD[cfg]
        assert sorted(rs) == FINAL
        chk_eq(f'{cfg} final recipe == pick', {(r['opt'], r['lr'], r['steps']) for r in rs.values()}, {dp[cfg][0]})
        chk(f'{cfg} test mean', 100 * np.mean([rs[s]['test'] for s in FINAL]), m)
        chk(f'{cfg} test sd', 100 * np.std([rs[s]['test'] for s in FINAL]), sd)
        mod = HH.make_plain(int(cfg[7:]), 0) if cfg.startswith('plain') else HH.make_loop(cfg.split('_')[0], 0)
        n_par = sum(p.numel() for p in mod.parameters())
        n_mac = mod.macs() if hasattr(mod, 'macs') else sum(l.in_features * l.out_features for l in mod.layers)
        chk(f'{cfg} params (fresh module)', n_par, str(npar)); chk(f'{cfg} MACs (fresh module)', n_mac, str(mac))
        chk_eq(f'{cfg} params row == fresh', all(r['params'] == n_par and r['macs'] == n_mac for r in rs.values()), True)
        chk(f'{cfg} training MACs', 3 * n_mac * 128 * 20000, {'rep_23_T6': '4.797e11', 'add_23_T6': '4.797e11',
            'lin_23_T6': '6.370e11', 'mlp_23_T6': '7.943e11', 'plain_d5': '1.652e11', 'plain_d7': '2.281e11',
            'plain_d25': '7.943e11'}[cfg])
        chk_eq(f'{cfg} training MACs row', all(r['train_macs'] == 3 * n_mac * 128 * 20000 for r in rs.values()), True)
    chk('majority T4d', 100 * np.mean([FD['plain_d5'][s]['test_majority'] for s in FINAL]), '13.32')
    acc = lambda c: {s: FD[c][s]['test'] for s in FINAL}
    ci = pci(acc('mlp_23_T6'), acc('plain_d7')); chk_ci('T4d mlp - plain_d7', ci, '+1.41', '+0.68', '+2.09', 9)
    chk_eq('T4d mark', mark(ci), 'WORKS')
    ci = pci(acc('mlp_23_T6'), acc('plain_d5')); chk_ci('T4d mlp - plain_d5', ci, '+0.83', '-0.41', '+1.86', 8); chk_eq('mark', mark(ci), 'UNCLEAR')
    ci = pci(acc('mlp_23_T6'), acc('plain_d25')); chk_ci('T4d mlp - plain_d25', ci, '+12.82', '+11.63', '+14.12', 10)
    ci = pci(acc('plain_d5'), acc('plain_d7')); chk_ci('T4d d5 - d7', ci, '+0.58', '-0.20', '+1.40')
    for v, e in zip(('rep', 'add', 'lin'), ('-5.09', '-0.85', '-0.48')):
        ci = pci(acc(f'{v}_23_T6'), acc('plain_d7')); chk(f'{v} - plain-param', ci['mean'], e); chk_eq(f'{v} mark', mark(ci), 'FAILS')
    for (a, b), e, mk_ in ((('add', 'rep'), '+4.24', 'WORKS'), (('mlp', 'add'), '+2.26', 'WORKS'), (('lin', 'add'), '+0.37', 'UNCLEAR')):
        ci = pci(acc(f'{a}_23_T6'), acc(f'{b}_23_T6')); chk(f'T4d {a}-{b}', ci['mean'], e); chk_eq(f'T4d {a}-{b} mark', mark(ci), mk_)
    chk('T4d alpha', np.mean([FD['add_23_T6'][s]['alpha'] for s in FINAL]), '0.011')
    chk('T4d |F|', np.mean([FD['lin_23_T6'][s]['path_F_norm'] for s in FINAL]), '10.0')
    chk('T4d |G2|', np.mean([FD['mlp_23_T6'][s]['path_G2_norm'] for s in FINAL]), '9.30')
    chk('MAC ratio loop / plain-param', 103424 / 29696, '3.5')

    sec('4.9 post hoc: fresh seeds and 80,000 steps')
    for prot, last, seeds, exp in (('fresh', 20000, list(range(10, 20)),
                                    {'mlp_23_T6': ('59.80', '1.03'), 'plain_d7': ('58.31', '0.95'), 'plain_d5': ('59.10', '0.55'),
                                     'lp': ('+1.49', '+1.00', '+2.04', 10, 'WORKS'), 'ls': ('+0.70', '+0.02', '+1.44', 7, 'WORKS'),
                                     'sp': ('+0.79', '+0.15', '+1.58')}),
                                   ('long', 80000, FINAL,
                                    {'mlp_23_T6': ('66.08', '1.22'), 'plain_d7': ('65.00', '0.61'), 'plain_d5': ('65.80', '0.69'),
                                     'lp': ('+1.08', '+0.41', '+1.60', 9, 'WORKS'), 'ls': ('+0.28', '-0.29', '+0.80', 6, 'UNCLEAR'),
                                     'sp': ('+0.80', '+0.47', '+1.16')})):
        D = defaultdict(dict)
        for r in HX:
            if r['protocol'] == prot and r['steps'] == last:
                D[r['cfg']][r['seed']] = r
        for cfg in ('mlp_23_T6', 'plain_d7', 'plain_d5'):
            assert sorted(D[cfg]) == seeds
            chk_eq(f'{prot} {cfg} recipe', {(r['opt'], r['lr']) for r in D[cfg].values()}, {dp[cfg][0][:2]})
            chk(f'{prot} {cfg} test', 100 * np.mean([D[cfg][s]['test'] for s in seeds]), exp[cfg][0])
            chk(f'{prot} {cfg} sd', 100 * np.std([D[cfg][s]['test'] for s in seeds]), exp[cfg][1])
        a = lambda c: {s: D[c][s]['test'] for s in seeds}
        ci = pci(a('mlp_23_T6'), a('plain_d7')); chk_ci(f'{prot} loop - d7', ci, *exp['lp'][:3], exp['lp'][3]); chk_eq('mark', mark(ci), exp['lp'][4])
        ci = pci(a('mlp_23_T6'), a('plain_d5')); chk_ci(f'{prot} loop - d5', ci, *exp['ls'][:3], exp['ls'][3]); chk_eq('mark', mark(ci), exp['ls'][4])
        ci = pci(a('plain_d5'), a('plain_d7')); chk_ci(f'{prot} d5 - d7', ci, *exp['sp'])
    for cfg, ev in (('mlp_23_T6', ('60.30', '63.94', '66.14')), ('plain_d7', ('58.69', '62.89', '65.43')),
                    ('plain_d5', ('59.00', '63.01', '65.76'))):
        for st, e in zip((20000, 40000, 80000), ev):
            chk(f'long val {cfg} {st}', 100 * np.mean([r['val'] for r in HX if r['protocol'] == 'long' and r['cfg'] == cfg
                                                       and r['steps'] == st]), e)
    chk('fresh rows check computable', sum(np.isfinite(r['check_maxdiff']) for r in HX), '120')

    sec('5 costs (fresh modules; my own MAC formula)')
    import t3_extrap as E

    def my_macs(m, TT):
        L = m.base.layers
        lin = lambda k: L[k - 1].in_features * L[k - 1].out_features
        blk = lin(2) + lin(3)
        path = 0 if m.variant in ('rep', 'add') else (64 * 64 if m.variant == 'lin' else 2 * 64 * 64)
        if m.i == 1:      # check-t3 mlp_12
            blk = lin(1) + lin(2)
            return TT * blk + (TT - 1) * (path if m.variant != 'mlp' else (L[1].out_features * 64 + 64 * 50)) + \
                lin(3) + lin(4) + lin(5) + L[-1].in_features * L[-1].out_features
        return lin(1) + TT * blk + (TT - 1) * path + lin(4) + lin(5) + L[-1].in_features * L[-1].out_features
    expc = {'rep': (20294, 8192, '2.163e11', 20000), 'add': (20295, 8192, '2.163e11', 20000),
            'lin': (24390, 12288, '6.193e10', 5000), 'mlp': (28614, 16384, '6.980e10', 5000)}
    for v, (npar, per, tm, st) in expc.items():
        m = E.make_loop(v, 2, 3, 3, 0, 50)
        chk(f'T4c {v} params', sum(p.numel() for p in m.parameters()), str(npar))
        chk(f'T4c {v} MACs K=1', my_macs(m, 1), '19968')
        chk(f'T4c {v} MACs per extra pass', my_macs(m, 2) - my_macs(m, 1), str(per))
        for K, e in zip((4, 6, 8), {'rep': ('44544', '60928', '77312'), 'add': ('44544', '60928', '77312'),
                                    'lin': ('56832', '81408', '105984'), 'mlp': ('69120', '101888', '134656')}[v]):
            chk(f'T4c {v} MACs K{K}', my_macs(m, K), e)
            assert my_macs(m, K) == m.macs(K)
        chk(f'T4c {v} training MACs', 3 * np.mean([m.macs(K) for K in (1, 2, 3)]) * 128 * st, tm)
    chk('T4c shared rep/add training MACs', 3 * 28160 * 128 * 5000, '5.407e10')
    m12 = E.make_loop('mlp', 1, 2, 3, 0, 50)
    chk('mlp_12 params', sum(p.numel() for p in m12.parameters()), '27704')
    chk('mlp_12 MACs K8', m12.macs(8), '122112'); chk('mlp_12 MACs K1', m12.macs(1), '19968')
    chk('mlp_12 training MACs', 3 * np.mean([m12.macs(K) for K in (1, 2, 3)]) * 128 * 5000, '6.636e10')
    pl7 = C.MLP(50, [64] * 7, 6, seed=0)
    chk('T3 plain-param params', sum(p.numel() for p in pl7.parameters()), '28614')
    chk('T3 plain-param MACs', T.plain_macs(pl7), '28160')
    chk('T4c s2 total training MACs', sum(r['train_macs'] for r in s2 if not r['from_checkpoint']), '1.439e13')
    chk('T4d s2 total training MACs', sum(r['train_macs'] for r in d2 if not r['from_checkpoint']), '5.367e13')
    for cfg, e in (('mlp_23_T6', '3.177e12'), ('plain_d7', '9.123e11'), ('plain_d5', '6.606e11')):
        chk(f'80k training MACs {cfg}', [r for r in HX if r['protocol'] == 'long' and r['cfg'] == cfg and r['steps'] == 80000][0]['train_macs'], e)

    sec('6 divergences')
    for name, rows, (nrun, nall, nrow, nrows) in (('T4c s2', s2, (6, 60, 10, 120)), ('T4d s2', d2, (9, 105, 14, 210))):
        runs = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rows}
        bad = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rows if r['diverged']}
        chk(f'{name} diverged runs', len(bad), str(nrun)); chk(f'{name} runs', len(runs), str(nall))
        chk(f'{name} diverged rows', sum(r['diverged'] for r in rows), str(nrow)); chk(f'{name} rows', len(rows), str(nrows))
        print(f'  {name} diverged by cfg/opt: {Counter((k[0], k[1], k[2]) for k in bad)}')
    for name, rows in (('T4c final/shared/check', [r for r in X if r['protocol'] != 's2']), ('neartie', NT),
                       ('T4d final', [r for r in HD if r['stage'] == 'final']), ('T4d extra', HX)):
        chk(f'{name} diverged rows', sum(r['diverged'] for r in rows), '0')
    nf = [(r['protocol'], r['seed'], K) for r in X + NT if 'test_K1' in r for K in KS
          if not (r[f'test_finite_K{K}'] and r[f'trace_finite_K{K}'])]
    chk('final-type rows with non-finite logits or trace', len(nf), '0')

    print(f'\nTOTAL checks {NCHK}; mismatches {len(MISS)}')
    for m in MISS:
        print('  MISMATCH', m)


if __name__ == '__main__':
    main()
