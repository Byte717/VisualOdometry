"""Review T4cd round 2: recompute every number of RESULT_T4cd.md from the JSONL records with my own aggregation.

Only common.paired_ci (the protocol's bootstrap) and the builder's module constants (to rebuild code identities and
modules for parameter / MAC counts) are imported. Everything else (picks, tie rules, P, marks, tables, counts) is
my own code. Expected values are typed from RESULT_T4cd.md. A number matches if it equals the recomputed value to
the shown precision (|a - e| <= half a unit in the last shown digit).

Usage (from this folder): recompute.py   -> prints mismatches and the count of checks (logs/recompute.log)
"""
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
from tcommon import C  # noqa: E402

NCHK = 0
BAD = []
VARS = ('rep', 'add', 'lin', 'mlp')
TUNE = (100, 101, 102)
SEEDS = tuple(range(10))
GRID = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
STEPS = (5000, 20000)


# ----------------------------------------------------------------------------- checking helpers

def _tol(e):
    s = e.replace(',', '').replace('+', '').strip()
    if 'e' in s:
        mant, ex = s.split('e')
        d = len(mant.split('.')[1]) if '.' in mant else 0
        return float(s), 0.5 * 10 ** (int(ex) - d) * 1.0001
    d = len(s.split('.')[1]) if '.' in s else 0
    return float(s), 0.5 * 10 ** (-d) + 1e-9


def chk(label, actual, expected):
    """expected: a number string as printed in the RESULT, or any other value compared with ==."""
    global NCHK
    NCHK += 1
    if isinstance(expected, str) and re.fullmatch(r'[+-]?[\d,]*\.?\d+(e[+-]?\d+)?', expected.strip()):
        e, tol = _tol(expected)
        ok = actual is not None and abs(float(actual) - e) <= tol
    else:
        ok = actual == expected
    if not ok:
        BAD.append(f'{label}: recomputed {actual!r}, RESULT {expected!r}')
    return ok


def chk_ci(label, ci, s):
    """s like '+49.47 [+46.86, +51.92] 10/10' (wins/n optional)."""
    m = re.fullmatch(r'\s*([+-]?[\d.]+)\s*\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\](?:\s+(\d+)/(\d+))?\s*', s)
    assert m, s
    chk(label + ' mean', ci['mean'], m.group(1))
    chk(label + ' lo', ci['lo'], m.group(2))
    chk(label + ' hi', ci['hi'], m.group(3))
    if m.group(4):
        chk(label + ' wins', ci['wins'], int(m.group(4)))
        chk(label + ' n', ci['n'], int(m.group(5)))


def chk_ms(label, xs, s):
    """xs: fractions; s like '20.88 +- 2.52' (percent, sd with ddof 0)."""
    a, b = [t.strip() for t in s.split('+-')]
    x = 100 * np.asarray(xs, dtype=float)
    chk(label + ' mean', x.mean(), a)
    chk(label + ' sd', x.std(), b)


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def pci(a, b):
    """a, b: {seed: fraction}. Paired difference in points over seeds 0-9 (both must have all 10)."""
    assert sorted(a) == sorted(b) == list(SEEDS), (sorted(a), sorted(b))
    return C.paired_ci([100 * (a[s] - b[s]) for s in SEEDS])


def mean_pct(xs):
    return 100 * float(np.mean(xs))


def section(t):
    print('\n== ' + t)


# ----------------------------------------------------------------------------- my own aggregation

def P_of(r):
    return float(np.mean([r[f'test_K{K}'] for K in (4, 5, 6)]))


def ht16(r, off=2):
    return float(np.mean([r[f'test_K{K}_T{K + off}'] - r[f'test_K{K}'] for K in (1, 2, 3)]))


def cnt_c(r):
    """T4c correct val answers of one row (3 x 2,000), from the stored accuracies."""
    return int(sum(round(r[f'val_K{K}'] * 2000) for K in (1, 2, 3)))


def cnt_d(r):
    return int(round(r['val'] * 5000))


def totals(rows, key, cnt):
    """{config: {(opt, lr, steps): total over the 3 tuning seeds}} (only complete configs)."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r['seed'] in TUNE:
            by[r[key]][(r['opt'], r['lr'], r['steps'])][r['seed']] = cnt(r)
    out = {}
    for c, d in by.items():
        if all(sorted(d.get((o, lr, st), {})) == list(TUNE) for o, lr in GRID for st in STEPS):
            out[c] = {(o, lr, st): sum(d[(o, lr, st)].values()) for o, lr in GRID for st in STEPS}
    return out


def pick(tot, reading='literal'):
    """Returns (recipe, total, sorted table). literal: most answers, fewer steps, smaller lr, SGD before Adam.
    alt: most answers, fewer steps, SGD before Adam, smaller lr."""
    if reading == 'literal':
        key = lambda kv: (-kv[1], kv[0][2], kv[0][1], 0 if kv[0][0] == 'sgd' else 1)
    else:
        key = lambda kv: (-kv[1], kv[0][2], 0 if kv[0][0] == 'sgd' else 1, kv[0][1])
    tab = sorted(tot.items(), key=key)
    return tab[0][0], tab[0][1], tab


def by_seed(rows):
    out = {}
    for r in rows:
        out.setdefault(r['seed'], r)
    return out


def rec_name(o, lr, st):
    return f'{"SGD" if o == "sgd" else "Adam"} {lr} / {st:,}'


# ----------------------------------------------------------------------------- load

ext = V.builder('t4cd_extrap')
nt = V.builder('t4cd_extrap_neartie')
hop = V.builder('t4cd_hops')
hard = V.builder('t4cd_hard')
hx = V.builder('t4cd_hard_extra')
rc = V.builder('t4cd_r1_c')
rd = V.builder('t4cd_r1_d')
rkw = V.builder('t4cd_r1_kswap')
t3 = V.builder('t3_extrap')
S5c, S5d = V.r1('alt_stack_c'), V.r1('alt_stack_d')
Urc, Urcf, Urd, Urdf, p6r = (V.r1('indep_c_s2'), V.r1('indep_c_final'), V.r1('indep_d_s2'), V.r1('indep_d_final'),
                             V.r1('plain6'))


def main(argc: int, *argv: str) -> int:
    import t4cd_extrap as X
    import t4cd_extra as XE
    import t4cd_hard as H
    import t4cd_hard_extra as HE
    import t4cd_r1 as R1
    import t3_stack as S

    # ------------------------------------------------------------------ section 1: records and code identities
    section('1. records, code identities, errors')
    chk('extrap rows', len(ext), 210)
    pc = Counter(r['protocol'] for r in ext)
    for k, n in (('check-t3', 10), ('s2', 120), ('final', 40), ('shared', 40)):
        chk(f'extrap {k} rows', pc[k], n)
    chk('extrap code', {r['code'] for r in ext}, {'455b21672767909f'})
    chk('extrap code = file', C.code_identity(*X.CODE), '455b21672767909f')
    chk('neartie rows', len(nt), 170)
    chk('hops rows', len(hop), 90)
    chk('extra code', {r['code'] for r in nt + hop}, {'f3f2109372baf5b9'})
    chk('extra code = file', C.code_identity(*XE.CODE), 'f3f2109372baf5b9')
    chk('hard rows', len(hard), 281)
    hc = Counter(r['stage'] for r in hard)
    for k, n in (('s2', 210), ('pick', 1), ('final', 70)):
        chk(f'hard {k} rows', hc[k], n)
    chk('hard code', {r['code'] for r in hard}, {'0c6b80073289decc'})
    chk('hard code = file', C.code_identity(*H.CODE), '0c6b80073289decc')
    chk('hard_extra rows', len(hx), 120)
    chk('hard_extra code', {r['code'] for r in hx}, {'a9c93fb6693d1479'})
    chk('hard_extra code = file', C.code_identity(*HE.CODE), 'a9c93fb6693d1479')
    chk('r1_c rows', len(rc), 310)
    chk('r1_d rows', len(rd), 390)
    chk('r1_kswap rows', len(rkw), 80)
    chk('r1 code', {r['code'] for r in rc + rd + rkw}, {'aba3086c620b5f1a'})
    chk('r1 code = file', C.code_identity(*R1.CODE), 'aba3086c620b5f1a')
    allrows = ext + nt + hop + hard + hx + rc + rd + rkw
    chk('rows with error', sum('error' in r for r in allrows), 0)
    print('repair rows by (impl, stage):', dict(Counter((r['impl'], r['stage']) for r in rc + rd)))

    # ------------------------------------------------------------------ section 2: built-in checks
    section('2. built-in checks')
    t3l = {r['seed']: r for r in t3 if r.get('stage') == 'final' and r['arm'] == 'ex-loop'}
    chk_rows = {r['seed']: r for r in ext if r['protocol'] == 'check-t3'}
    neq = sum(all(chk_rows[s][f'test_K{K}'] == t3l[s][f'test_K{K}'] for K in range(1, 7)) and
              all(chk_rows[s][f'val_K{K}'] == t3l[s][f'val_K{K}'] for K in (1, 2, 3)) for s in SEEDS)
    chk('check (b) bit-equal seeds', neq, 10)
    r0 = chk_rows[0]
    chk('check config', (r0['cfg'], r0['c'], r0['opt'], r0['lr'], r0['steps']), ('mlp_12', 0, 'sgd', 0.01, 5000))
    md = [r['check_maxdiff'] for r in ext]
    finite = [x for x in md if x is not None and np.isfinite(x)]
    chk('T4c check_maxdiff max (finite)', max(finite), '0')
    s2rows = [r for r in ext if r['protocol'] == 's2']
    chk('T4c s2 rows check not computable', sum(not np.isfinite(r['check_maxdiff']) for r in s2rows), 75)
    chk('T4c non-s2 check not computable', sum(not np.isfinite(r['check_maxdiff']) for r in ext
                                              if r['protocol'] != 's2'), 0)
    hrows = [r for r in hard if r['stage'] in ('s2', 'final')]
    chk('T4d s2/final rows', len(hrows), 280)
    chk('T4d check not computable', sum(not np.isfinite(r['check_maxdiff']) for r in hrows), 105)
    chk('T4d check not computable all s2', all(r['stage'] == 's2' for r in hrows if not np.isfinite(r['check_maxdiff'])), True)
    chk('T4d check_maxdiff max', max(r['check_maxdiff'] for r in hrows if np.isfinite(r['check_maxdiff'])), '0')
    Fin = {v: by_seed([r for r in ext if r['protocol'] == 'final' and r['variant'] == v]) for v in VARS}
    Sh = {v: by_seed([r for r in ext if r['protocol'] == 'shared' and r['variant'] == v]) for v in VARS}
    chk('mlp pick = shared recipe', (Fin['mlp'][0]['opt'], Fin['mlp'][0]['lr'], Fin['mlp'][0]['steps']),
        (Sh['mlp'][0]['opt'], Sh['mlp'][0]['lr'], Sh['mlp'][0]['steps']))
    chk('mlp final = shared bit-equal seeds', sum(all(Fin['mlp'][s][f'test_K{K}'] == Sh['mlp'][s][f'test_K{K}']
                                                     for K in range(1, 9)) for s in SEEDS), 10)
    chk('hop reload check', sum(r['reload_check'] for r in hop), 90)
    long_ = [r for r in hx if r['protocol'] == 'long']
    hfin = {(r['cfg'], r['seed']): r for r in hard if r['stage'] == 'final'}
    for cfg in ('mlp_23_T6', 'plain_d7', 'plain_d5'):
        chk(f'long 20k checkpoint = final {cfg}', sum(r['val'] == hfin[(cfg, r['seed'])]['val'] for r in long_
                                                      if r['cfg'] == cfg and r['steps'] == 20000), 10)

    # ------------------------------------------------------------------ section 3: picks and primary marks
    section('3. T4c picks and pre-registered marks')
    B = totals(s2rows, 'variant', cnt_c)
    chk('val_count field = my count (s2)', all(r['val_count'] == cnt_c(r) for r in s2rows), True)
    exp_pick = {'rep': (('adam', 0.001, 20000), 17695, ('sgd', 0.01, 20000), 17679, 0),
                'add': (('sgd', 0.01, 20000), 18000, ('sgd', 0.03, 20000), 18000, 1),
                'lin': (('sgd', 0.03, 5000), 18000, ('adam', 0.001, 20000), 18000, 4),
                'mlp': (('sgd', 0.01, 5000), 18000, ('sgd', 0.03, 5000), 18000, 4)}
    for v in VARS:
        rcp, tot, tab = pick(B[v])
        e = exp_pick[v]
        chk(f'pick {v}', rcp, e[0])
        chk(f'pick {v} val', tot, str(e[1]))
        chk(f'runner-up {v}', tab[1][0], e[2])
        chk(f'runner-up {v} val', tab[1][1], str(e[3]))
        chk(f'ties {v}', sum(t == tot for _, t in tab) - 1, e[4])
        chk(f'alt reading pick {v}', pick(B[v], 'alt')[0], e[0])
        dv = any(r['diverged'] for r in s2rows if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == rcp)
        chk(f'pick {v} diverged in tuning', dv, False)
        chk(f'final rows {v} at pick', {(r['opt'], r['lr'], r['steps']) for r in Fin[v].values()}, {rcp})
    chk('no lr shared SGD/Adam', {lr for o, lr in GRID if o == 'sgd'} & {lr for o, lr in GRID if o == 'adam'}, set())
    P = {v: {s: P_of(Fin[v][s]) for s in SEEDS} for v in VARS}
    ci = pci(P['add'], P['rep']); chk_ci('HT14', ci, '+49.47 [+46.86, +51.92] 10/10'); chk('HT14 mark', mark(ci), 'WORKS')
    ci = pci(P['mlp'], P['add']); chk_ci('HT15 mlp-add', ci, '+16.88 [+13.99, +20.02] 10/10'); chk('HT15 mlp mark', mark(ci), 'WORKS')
    ci = pci(P['lin'], P['add']); chk_ci('HT15 lin-add', ci, '+27.72 [+25.37, +30.08] 10/10'); chk('HT15 lin mark', mark(ci), 'WORKS')
    ci = pci(P['mlp'], P['lin']); chk_ci('mlp-lin', ci, '-10.84 [-11.86, -9.73] 0/10')
    chk('mlp-rep', pci(P['mlp'], P['rep'])['mean'], '+66.35')
    chk('lin-rep', pci(P['lin'], P['rep'])['mean'], '+77.19')
    exp16 = {'rep': '-71.65 [-73.64, -69.71] 0/10', 'add': '-61.81 [-62.50, -61.03] 0/10',
             'lin': '-56.59 [-56.79, -56.41] 0/10', 'mlp': '-57.38 [-57.70, -57.09] 0/10'}
    for v in VARS:
        ci = C.paired_ci([100 * ht16(Fin[v][s]) for s in SEEDS])
        chk_ci(f'HT16 {v}', ci, exp16[v])
        chk(f'HT16 {v} mark', mark(ci), 'FAILS')
        chk(f'HT16 {v} falls', -ci['mean'] >= 0.5 and -ci['hi'] > 0, True)

    # ------------------------------------------------------------------ 4.1 per K
    section('4.1 per-K table')
    t41 = {'rep': ['99.93', '99.53', '94.92', '20.88 +- 2.52', '18.95 +- 2.02', '18.93 +- 2.45', '18.06 +- 1.91',
                   '18.49 +- 1.47', '19.59 +- 1.92'],
           'add': ['100.00', '100.00', '100.00', '75.57 +- 3.51', '69.98 +- 5.04', '61.62 +- 6.37', '62.30 +- 4.16',
                   '57.48 +- 3.33', '69.06 +- 4.41'],
           'lin': ['100.00', '100.00', '100.00', '97.97 +- 0.75', '96.68 +- 0.90', '95.68 +- 1.60', '95.59 +- 0.61',
                   '94.63 +- 1.44', '96.78 +- 0.82'],
           'mlp': ['100.00', '99.97', '99.89', '89.52 +- 3.52', '84.99 +- 2.52', '83.30 +- 2.59', '82.01 +- 4.11',
                   '79.53 +- 5.42', '85.94 +- 1.65']}
    for v in VARS:
        for K in range(1, 9):
            xs = [Fin[v][s][f'test_K{K}'] for s in SEEDS]
            e = t41[v][K - 1]
            if '+-' in e:
                chk_ms(f'4.1 {v} K{K}', xs, e)
            else:
                chk(f'4.1 {v} K{K}', mean_pct(xs), e)
        chk_ms(f'4.1 {v} P', [P[v][s] for s in SEEDS], t41[v][8])
    maj = ['17.39', '17.30', '17.36', '17.54', '17.31', '17.30', '17.38', '17.36']
    for K in range(1, 9):
        chk(f'majority K{K}', mean_pct([Fin['rep'][s][f'test_majority_K{K}'] for s in SEEDS]), maj[K - 1])
    rep_unseen = [mean_pct([Fin['rep'][s][f'test_K{K}'] for s in SEEDS]) for K in range(4, 9)]
    chk('rep unseen min', min(rep_unseen), '18.1'); chk('rep unseen max', max(rep_unseen), '20.9')
    mj = [mean_pct([Fin['rep'][s][f'test_majority_K{K}'] for s in SEEDS]) for K in range(4, 9)]
    chk('majority unseen min', min(mj), '17.3'); chk('majority unseen max', max(mj), '17.5')
    for a, b in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add')):
        for K in range(4, 9):
            ci = pci({s: Fin[a][s][f'test_K{K}'] for s in SEEDS}, {s: Fin[b][s][f'test_K{K}'] for s in SEEDS})
            chk(f'per-K {a}-{b} K{K} WORKS 10/10', (mark(ci), ci['wins']), ('WORKS', 10))
    for (a, b), e7, e8 in ((('add', 'rep'), '+44.24', '+39.00'), (('mlp', 'add'), '+19.71', '+22.05'),
                           (('lin', 'add'), '+33.29', '+37.15')):
        for K, e in ((7, e7), (8, e8)):
            ci = pci({s: Fin[a][s][f'test_K{K}'] for s in SEEDS}, {s: Fin[b][s][f'test_K{K}'] for s in SEEDS})
            chk(f'{a}-{b} K{K}', ci['mean'], e)
    low = {'lin': ['96.66', '94.40', '92.92'], 'mlp': ['83.10', '80.66', '80.72'], 'add': ['70.36', '60.54', '52.28'],
           'rep': ['16.74', '15.46', '14.94']}
    for v in VARS:
        for K, e in zip((4, 5, 6), low[v]):
            chk(f'lowest seed {v} K{K}', 100 * min(Fin[v][s][f'test_K{K}'] for s in SEEDS), e)

    # ------------------------------------------------------------------ 4.2 robustness
    section('4.2 robustness (shared recipe)')
    chk('shared recipe', {(r['opt'], r['lr'], r['steps']) for v in VARS for r in Sh[v].values()}, {('sgd', 0.01, 5000)})
    t42 = {'rep': ['68.44', '21.50', '19.97', '17.42', '18.84', '18.45', '19.63 +- 1.45'],
           'add': ['95.99', '57.57', '55.90', '47.16', '52.71', '45.97', '53.55 +- 6.08'],
           'lin': ['99.97', '81.96', '78.14', '72.08', '72.42', '65.71', '77.39 +- 3.48'],
           'mlp': ['99.89', '89.52', '84.99', '83.30', '82.01', '79.53', '85.94 +- 1.65']}
    PS = {v: {s: P_of(Sh[v][s]) for s in SEEDS} for v in VARS}
    for v in VARS:
        for K in range(3, 9):
            chk(f'4.2 {v} K{K}', mean_pct([Sh[v][s][f'test_K{K}'] for s in SEEDS]), t42[v][K - 3])
        chk_ms(f'4.2 {v} P', list(PS[v].values()), t42[v][6])
    ci = pci(PS['add'], PS['rep']); chk_ci('4.2 HT14', ci, '+33.92 [+30.16, +37.44] 10/10'); chk('4.2 HT14 mark', mark(ci), 'WORKS')
    ci = pci(PS['mlp'], PS['add']); chk_ci('4.2 mlp-add', ci, '+32.39 [+28.47, +36.68] 10/10'); chk('4.2 mlp mark', mark(ci), 'WORKS')
    ci = pci(PS['lin'], PS['add']); chk_ci('4.2 lin-add', ci, '+23.85 [+20.11, +27.68] 10/10'); chk('4.2 lin mark', mark(ci), 'WORKS')
    ci = pci(PS['mlp'], PS['lin']); chk_ci('4.2 mlp-lin', ci, '+8.54 [+6.03, +11.11] 10/10')
    for a, b in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add')):
        for K in range(4, 9):
            ci = pci({s: Sh[a][s][f'test_K{K}'] for s in SEEDS}, {s: Sh[b][s][f'test_K{K}'] for s in SEEDS})
            chk(f'4.2 per-K {a}-{b} K{K}', mark(ci), 'WORKS')
    for v, e in zip(VARS, ('-59.06', '-62.97', '-59.05', '-57.38')):
        ci = C.paired_ci([100 * ht16(Sh[v][s]) for s in SEEDS])
        chk(f'4.2 HT16 {v}', ci['mean'], e)
        chk(f'4.2 HT16 {v} mark', mark(ci), 'FAILS')

    # ------------------------------------------------------------------ 4.3 near ties
    section('4.3 near-tied recipes')
    stacked = defaultdict(dict)        # (v, o, lr, st) -> {seed: row}; final, shared, near-tie (same runs)
    for r in ext:
        if r['protocol'] in ('final', 'shared'):
            stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    for r in nt:
        k = (r['variant'], r['opt'], r['lr'], r['steps'])
        chk(f'near-tie run not duplicated {k} s{r["seed"]}', r['seed'] in stacked[k] and
            stacked[k][r['seed']]['protocol'] in ('final', 'shared'), False)
        stacked[k].setdefault(r['seed'], r)
    t43 = {'rep': [(('adam', 0.001, 20000), 17695, 0, '20.9 19.0 18.9 18.1 18.5', '19.59 +- 1.92'),
                   (('sgd', 0.01, 20000), 17679, 16, '20.7 18.6 16.7 17.3 16.9', '18.64 +- 1.47'),
                   (('adam', 0.003, 20000), 17665, 30, '24.6 22.1 18.4 18.6 17.5', '21.70 +- 1.92')],
           'add': [(('sgd', 0.01, 20000), 18000, 0, '75.6 70.0 61.6 62.3 57.5', '69.06 +- 4.41'),
                   (('sgd', 0.03, 20000), 18000, 0, '72.4 74.1 65.3 69.6 60.6', '70.57 +- 24.89'),
                   (('adam', 0.001, 20000), 17979, 21, '68.9 63.8 56.0 57.1 52.2', '62.92 +- 7.84'),
                   (('adam', 0.003, 20000), 17975, 25, '96.0 93.3 91.0 89.9 88.6', '93.44 +- 1.67'),
                   (('sgd', 0.03, 5000), 17954, 46, '63.1 67.0 57.3 61.4 56.7', '62.48 +- 25.05')],
           'lin': [(('sgd', 0.03, 5000), 18000, 0, '98.0 96.7 95.7 95.6 94.6', '96.78 +- 0.82'),
                   (('adam', 0.001, 20000), 18000, 0, '91.5 87.9 86.1 83.8 81.7', '88.51 +- 2.79'),
                   (('adam', 0.003, 20000), 18000, 0, '98.4 97.7 96.8 96.3 96.3', '97.63 +- 3.22'),
                   (('sgd', 0.01, 20000), 18000, 0, '84.7 80.3 74.4 74.2 67.7', '79.77 +- 3.50'),
                   (('sgd', 0.03, 20000), 18000, 0, '98.0 96.8 95.9 95.9 95.0', '96.89 +- 0.91'),
                   (('sgd', 0.01, 5000), 17981, 19, '82.0 78.1 72.1 72.4 65.7', '77.39 +- 3.48'),
                   (('adam', 0.001, 5000), 17975, 25, '71.8 67.9 65.3 64.7 58.9', '68.34 +- 3.74')],
           'mlp': [(('sgd', 0.01, 5000), 18000, 0, '89.5 85.0 83.3 82.0 79.5', '85.94 +- 1.65'),
                   (('sgd', 0.03, 5000), 18000, 0, '96.3 95.9 94.8 94.8 94.1', '95.70 +- 3.17'),
                   (('adam', 0.001, 20000), 18000, 0, '93.8 92.7 91.8 90.2 89.1', '92.76 +- 2.12'),
                   (('sgd', 0.01, 20000), 18000, 0, '91.4 87.2 85.7 83.9 81.8', '88.11 +- 2.03'),
                   (('sgd', 0.03, 20000), 18000, 0, '97.7 97.1 96.4 96.2 95.7', '97.06 +- 1.21'),
                   (('adam', 0.003, 20000), 17999, 1, '99.0 98.1 98.2 97.4 97.2', '98.46 +- 1.22'),
                   (('adam', 0.003, 5000), 17993, 7, '93.8 92.7 92.6 92.1 90.3', '93.04 +- 2.86')]}
    near = {}
    for v in VARS:
        rcp0, tot0, tab = pick(B[v])
        near[v] = [k for k, t in tab if tot0 - t <= 50]
        chk(f'4.3 {v} near-tie set', set(near[v]), {e[0] for e in t43[v]})
        for k, val, gap, tests, pms in t43[v]:
            by = stacked[(v,) + k]
            chk(f'4.3 {v} {k} seeds', sorted(by), list(SEEDS))
            chk(f'4.3 {v} {k} val', B[v][k], str(val))
            chk(f'4.3 {v} {k} gap', tot0 - B[v][k], str(gap))
            for K, e in zip((4, 5, 6, 7, 8), tests.split()):
                chk(f'4.3 {v} {k} K{K}', mean_pct([by[s][f'test_K{K}'] for s in SEEDS]), e)
            chk_ms(f'4.3 {v} {k} P', [P_of(by[s]) for s in SEEDS], pms)
            chk(f'4.3 {v} {k} no divergence', sum(by[s]['diverged'] for s in SEEDS), 0)
    chk('4.3 new recipe runs', len({(r['variant'], r['opt'], r['lr'], r['steps']) for r in nt}), 17)
    exp_pairs = {('add', 'rep'): (15, {'WORKS': 15}, '+40.79', '+74.80'),
                 ('mlp', 'add'): (35, {'WORKS': 30, 'UNCLEAR': 2, 'FAILS': 3}, '-7.51', '+35.98'),
                 ('lin', 'add'): (35, {'WORKS': 25, 'UNCLEAR': 6, 'FAILS': 4}, '-25.10', '+35.15'),
                 ('mlp', 'lin'): (49, {'WORKS': 28, 'UNCLEAR': 8, 'FAILS': 13}, None, None)}
    Pn = {v: {k: {s: P_of(stacked[(v,) + k][s]) for s in SEEDS} for k in near[v]} for v in VARS}
    pair_detail = {}
    for (a, b), (n, mk, lo, hi) in exp_pairs.items():
        cis = [(ka, kb, pci(Pn[a][ka], Pn[b][kb])) for ka in near[a] for kb in near[b]]
        pair_detail[(a, b)] = cis
        chk(f'4.3 pairs {a}-{b} n', len(cis), n)
        chk(f'4.3 pairs {a}-{b} marks', dict(Counter(mark(c) for _, _, c in cis)), mk)
        if lo:
            chk(f'4.3 pairs {a}-{b} min', min(c['mean'] for _, _, c in cis), lo)
            chk(f'4.3 pairs {a}-{b} max', max(c['mean'] for _, _, c in cis), hi)
    for v in VARS:
        chk(f'4.3 HT16 FAILS at every near-tied {v}',
            all(mark(C.paired_ci([100 * ht16(stacked[(v,) + k][s]) for s in SEEDS])) == 'FAILS' for k in near[v]), True)
    chk('4.3 near-tie recipe counts', tuple(len(near[v]) for v in VARS), (3, 5, 7, 7))
    bim = {('sgd', 0.03, 20000): '90.1 90.9 81.5 27.4 94.0 91.8 84.2 57.6 62.5 25.8',
           ('sgd', 0.03, 5000): '84.7 80.7 79.7 31.4 89.1 90.6 69.4 35.6 36.2 27.4'}
    for k, e in bim.items():
        for s, x in zip(SEEDS, e.split()):
            chk(f'bimodal add {k} s{s}', 100 * P_of(stacked[('add',) + k][s]), x)
    chk('extrapolation spread up to 31', max(max(np.mean(list(Pn[v][k].values())) for k in near[v]) -
                                            min(np.mean(list(Pn[v][k].values())) for k in near[v]) for v in VARS) * 100, '31')
    print('lin - add over near-tied pairs that are not WORKS:')
    for ka, kb, c in pair_detail[('lin', 'add')]:
        if mark(c) != 'WORKS':
            print(f'   lin {rec_name(*ka)} - add {rec_name(*kb)}: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {mark(c)}')

    # ------------------------------------------------------------------ 4.4 overthinking
    section('4.4 overthinking')
    t44 = {'rep': {2: '0.56 99.53 0.48 27.19 19.42', 3: '0.40 94.92 12.19 19.84 17.81', 6: '17.88 18.93 16.07 17.77 17.59'},
           'add': {2: '0.00 100.00 0.00 39.19 41.97', 3: '0.00 100.00 1.87 39.32 44.45', 6: '12.89 61.62 13.28 35.94 37.69'},
           'lin': {2: '0.00 100.00 0.00 45.37 59.06', 3: '0.00 100.00 0.05 48.84 62.48', 6: '1.33 95.68 1.54 48.73 61.22'},
           'mlp': {2: '0.00 99.97 0.00 44.26 56.71', 3: '0.01 99.89 0.33 47.36 59.70', 6: '5.27 83.30 5.12 45.96 53.76'}}
    for v in VARS:
        for K, s_ in t44[v].items():
            for off, e in zip((-1, 0, 1, 2, 4), s_.split()):
                key = f'test_K{K}' if off == 0 else f'test_K{K}_T{K + off}'
                chk(f'4.4 {v} K{K} T{K + off}', mean_pct([Fin[v][s][key] for s in SEEDS]), e)
    for v, e1, e4, em in zip(VARS, ('-93.67', '-99.37', '-99.98', '-99.84'), ('-79.20', '-57.77', '-42.80', '-44.63'),
                             ('-96.75', '-100.00', '-100.00', '-99.93')):
        chk(f'4.4 off+1 {v}', np.mean([100 * ht16(Fin[v][s], 1) for s in SEEDS]), e1)
        chk(f'4.4 off+4 {v}', np.mean([100 * ht16(Fin[v][s], 4) for s in SEEDS]), e4)
        chk(f'4.4 off-1 {v}', np.mean([100 * np.mean([Fin[v][s][f'test_K{K}_T{K - 1}'] - Fin[v][s][f'test_K{K}']
                                                       for K in (2, 3)]) for s in SEEDS]), em)
    # one pass more, K = 1-3 (summary: 0.0-1.9% injected; rep 0.5-12.2%)
    inj = [mean_pct([Fin[v][s][f'test_K{K}_T{K + 1}'] for s in SEEDS]) for v in ('add', 'lin', 'mlp') for K in (1, 2, 3)]
    chk('one pass more injected min', min(inj), '0.0'); chk('one pass more injected max', max(inj), '1.9')
    rp = [mean_pct([Fin['rep'][s][f'test_K{K}_T{K + 1}'] for s in SEEDS]) for K in (1, 2, 3)]
    chk('one pass more rep min', min(rp), '0.5'); chk('one pass more rep max', max(rp), '12.2')
    chk('HT16 drop range lin', -np.mean([100 * ht16(Fin['lin'][s]) for s in SEEDS]), '56.59')
    pc3 = {'rep': '1.23 1.09 1.17 1.01 0.996 0.962 0.905', 'add': '1.25 1.23 1.19 1.12 1.07 1.11 1.07',
           'lin': '1.71 1.53 1.40 1.44 1.38 1.48 1.37', 'mlp': '1.38 1.33 1.19 1.16 1.15 1.19 1.16'}
    for v in VARS:
        arr = np.array([Fin[v][s]['pchange_K3'] for s in SEEDS], dtype=float).mean(0)
        chk(f'4.4 pchange {v} length K3', len(arr), 7)
        for t, e in enumerate(pc3[v].split()):
            chk(f'4.4 pchange {v} K3 t{t + 1}', arr[t], e)
    rng = {'add': ('1.03', '1.26'), 'lin': ('1.36', '1.71'), 'mlp': ('1.13', '1.39'), 'rep': ('0.79', '1.25')}
    for v, (lo, hi) in rng.items():
        vals = np.concatenate([np.array([Fin[v][s][f'pchange_K{K}'] for s in SEEDS], dtype=float).mean(0) for K in range(1, 9)])
        chk(f'4.4 pchange range {v} lo', vals.min(), lo)
        chk(f'4.4 pchange range {v} hi', vals.max(), hi)
    chk('zero-norm exclusions', sum(Fin[v][s][f'pchange_excluded_K{K}'] for v in VARS for s in SEEDS for K in range(1, 9)), 0)
    zn = {'rep': ('10.2', '192'), 'add': ('7.06', '9.56'), 'lin': ('4.17', '6.16'), 'mlp': ('5.35', '8.78')}
    for v, (a, b) in zn.items():
        arr = np.array([Fin[v][s]['znorm_K6'] for s in SEEDS], dtype=float).mean(0)
        chk(f'|z| {v} K6 t1', arr[0], a); chk(f'|z| {v} K6 t11', arr[10], b)
    chk('|z| rep K3 t1 (summary: about 10)', np.array([Fin['rep'][s]['znorm_K3'] for s in SEEDS]).mean(0)[0], '10')

    # ------------------------------------------------------------------ 4.5 hops
    section('4.5 hops')
    hf = {v: [r for r in hop if r['protocol'] == 'final' and r['variant'] == v] for v in VARS}
    th = {'rep': '92.4 87.3 73.5 21.1 19.2 18.6 18.4 17.2 17.3', 'add': '99.3 98.4 96.5 79.4 72.6 63.3 59.4 58.7 55.0',
          'lin': '100.0 100.0 99.9 98.5 97.4 96.5 95.4 95.1 94.9', 'mlp': '99.2 98.6 97.4 91.7 89.2 85.8 83.6 83.0 81.7'}
    for v in VARS:
        ag = np.array([[r[f'agree_K{K}'] for K in range(1, 9)] for r in hf[v]])     # seeds x K x T
        chk(f'hop {v} seeds', len(hf[v]), 10)
        m = 100 * ag.mean((0, 1))
        for T_, e in zip((1, 2, 3, 4, 5, 6, 8, 10, 12), th[v].split()):
            chk(f'hop {v} T{T_}', m[T_ - 1], e)
        if v in ('lin', 'mlp'):
            print(f'   {v} agreement over T 1-12: min {m.min():.1f} max {m.max():.1f}')
    for v, e in zip(('lin', 'mlp', 'add', 'rep'), ('99.9', '99.3', '96.8', '65.5')):
        ag = np.array([[r[f'agree_K{K}'] for K in range(1, 9)] for r in hf[v]])
        chk(f'hop {v} K1-3 T=K+1', 100 * np.mean([ag[:, K - 1, K].mean() for K in (1, 2, 3)]), e)
    for v, e in zip(('lin', 'mlp', 'add', 'rep'), ('43.41', '42.57', '38.19', '26.47')):
        ac = np.array([[r[f'acc_K{K}'] for K in range(1, 9)] for r in hf[v]])
        bs = np.array([[r[f'base_K{K}'] for K in range(1, 9)] for r in hf[v]])
        chk(f'acc(K,K+2) {v}', 100 * np.mean([ac[:, K - 1, K + 1].mean() for K in (1, 2, 3)]), e)
        chk(f'b(K,K+2) {v}', 100 * np.mean([bs[:, K - 1, K + 1].mean() for K in (1, 2, 3)]), '43.66')
        # acc from the hop rows equals the final rows' acc(K, K+2)
        chk(f'hop acc = final acc {v}', np.allclose(ac[:, 0, 2], [Fin[v][r['seed']]['test_K1_T3'] for r in hf[v]]), True)
        if v in ('lin', 'mlp'):
            chk(f'acc(K,K+4) {v}', 100 * np.mean([ac[:, K - 1, K + 3].mean() for K in (1, 2, 3)]),
                {'lin': '57.20', 'mlp': '55.32'}[v])
            chk(f'b(K,K+4) {v}', 100 * np.mean([bs[:, K - 1, K + 3].mean() for K in (1, 2, 3)]), '57.70')
    agl = np.array([[r[f'agree_K{K}'] for K in range(1, 9)] for r in hf['lin']])
    chk('lin hop at K=6', 100 * agl[:, 5, 5].mean(), '95.7')
    h3 = [r for r in hop if r['protocol'] == 'check-t3']
    ag = np.array([[r[f'agree_K{K}'] for K in range(1, 9)] for r in h3])
    for T_, e in zip((1, 2, 3, 4), ('99.1', '98.2', '97.0', '91.3')):
        chk(f'T3 mlp_12 hop T{T_}', 100 * ag.mean((0, 1))[T_ - 1], e)
    ac = np.array([[r[f'acc_K{K}'] for K in range(1, 9)] for r in h3])
    chk('T3 mlp_12 acc(K,K+2)', 100 * np.mean([ac[:, K - 1, K + 1].mean() for K in (1, 2, 3)]), '42.70')

    # ------------------------------------------------------------------ 4.6 K bit
    section('4.6 K bit zeroed and K swap')
    e46 = {'rep': '+0.36 [-0.04, +0.76]', 'add': '+6.27 [+5.09, +7.38]', 'lin': '+1.24 [+0.91, +1.59]',
           'mlp': '+6.73 [+5.70, +7.83]'}
    for v in VARS:
        Pz = {s: float(np.mean([Fin[v][s][f'test_K{K}_noKbit'] for K in (4, 5, 6)])) for s in SEEDS}
        chk_ci(f'4.6 {v}', pci(Pz, P[v]), e46[v])
        Pzs = {s: float(np.mean([Sh[v][s][f'test_K{K}_noKbit'] for K in (4, 5, 6)])) for s in SEEDS}
        chk(f'4.6 shared {v}', pci(Pzs, PS[v])['mean'], {'rep': '+0.31', 'add': '+6.80', 'lin': '+7.74', 'mlp': '+6.73'}[v])
    chk('kswap reload', sum(r['reload_check'] for r in rkw), 80)
    for v, ech, ek3, ez in (('lin', '0.01', '99.20', '98.02'), ('mlp', '0.22', '96.59', '92.66'),
                            ('add', '0.67', '82.31', '75.33'), ('rep', '12.00', '20.18', '19.95')):
        rr = [r for r in rkw if r['protocol'] == 'final' and r['variant'] == v]
        same = np.mean([r[f'same_K{K}_as{Kp}'] for r in rr for K in (1, 2, 3) for Kp in (1, 2, 3) if Kp != K])
        chk(f'kswap changed {v}', 100 * (1 - same), ech)
        chk(f'kswap K\'=3 {v}', 100 * np.mean([np.mean([r[f'acc_K{K}_as3'] for K in (4, 5, 6)]) for r in rr]), ek3)
        chk(f'kswap zero {v}', 100 * np.mean([np.mean([r[f'acc_K{K}_zero'] for K in (4, 5, 6)]) for r in rr]), ez)
        chk(f'kswap normal = P {v}', 100 * np.mean([np.mean([r[f'acc_K{K}'] for K in (4, 5, 6)]) for r in rr]),
            {'lin': '96.78', 'mlp': '85.94', 'add': '69.06', 'rep': '19.59'}[v])
        chk(f'kswap zero = recorded noKbit {v}', all(abs(r[f'acc_K{K}_zero'] - Fin[v][r['seed']][f'test_K{K}_noKbit']) < 1e-9
                                                     for r in rr for K in range(4, 9)), True)
    # the reviewer's own round-1 K swap on the same nets
    k1 = V.r1('kswap')
    for v in ('lin', 'mlp', 'add', 'rep'):
        a = {r['seed']: r for r in rkw if r['protocol'] == 'final' and r['variant'] == v}
        b = {r['seed']: r for r in k1 if r['protocol'] == 'final' and r['variant'] == v}
        chk(f'kswap builder = round-1 reviewer {v}', all(abs(a[s][f'acc_K{K}_as3'] - b[s][f'K{K}_as3_acc']) < 1e-9 and
                                                        abs(a[s][f'same_K1_as2'] - b[s]['K1_as2_same']) < 1e-9
                                                        for s in SEEDS for K in range(4, 9)), True)

    # ------------------------------------------------------------------ 4.7 references
    section('4.7 T3 references')
    pp3 = {r['seed']: r for r in t3 if r.get('stage') == 'final' and r['arm'] == 'ex-plain-param'}
    chk('T3 pp params', pp3[0]['params'], 28614)
    chk('T3 pp depth', len(pp3[0].get('widths', [0] * 7)) if 'widths' in pp3[0] else pp3[0].get('depth'), 7)
    chk('T3 pp recipe', (pp3[0]['opt'], pp3[0]['lr'], pp3[0]['steps']), ('sgd', 0.03, 20000))
    P3 = {s: P_of(pp3[s]) for s in SEEDS}
    chk_ms('T3 pp P', list(P3.values()), '28.65 +- 1.24')
    for v, e in zip(VARS, ('-9.06 [-10.46, -7.83]', '+40.40 [+37.84, +42.76]', '+68.13 [+67.35, +68.78]',
                           '+57.28 [+56.45, +58.24]')):
        chk_ci(f'4.7 {v} - T3 pp', pci(P[v], P3), e)
    Pm = {s: P_of(chk_rows[s]) for s in SEEDS}
    chk_ms('mlp_12 K7', [chk_rows[s]['test_K7'] for s in SEEDS], '78.75 +- 6.34')
    chk_ms('mlp_12 K8', [chk_rows[s]['test_K8'] for s in SEEDS], '72.86 +- 5.30')
    chk_ms('mlp_12 P', list(Pm.values()), '83.29 +- 5.20')
    chk_ci('lin_23 - mlp_12', pci(P['lin'], Pm), '+13.49 [+10.73, +16.99]')
    chk_ci('mlp_23 - mlp_12', pci(P['mlp'], Pm), '+2.65 [-0.41, +6.57]')
    chk('add_23 - mlp_12', pci(P['add'], Pm)['mean'], '-14.24')
    chk('rep_23 - mlp_12', pci(P['rep'], Pm)['mean'], '-63.70')

    # ------------------------------------------------------------------ 4.8 path sizes
    section('4.8 path sizes')
    for v, key, e in (('add', 'alpha', '0.714 +- 0.074'), ('lin', 'path_F_norm', '6.593 +- 0.183'),
                      ('mlp', 'path_G1_norm', '11.569 +- 0.084'), ('mlp', 'path_G2_norm', '4.584 +- 0.116')):
        x = np.array([Fin[v][s][key] for s in SEEDS])
        a, b = [t.strip() for t in e.split('+-')]
        chk(f'4.8 {key} mean', x.mean(), a); chk(f'4.8 {key} sd', x.std(), b)

    # ------------------------------------------------------------------ 4.9 T4d
    section('4.9 T4d')
    hs2 = [r for r in hard if r['stage'] == 's2']
    chk('T4d val_count = my count', all(r['val_count'] == cnt_d(r) for r in hs2), True)
    Bd = totals(hs2, 'cfg', cnt_d)
    e49 = {'rep_23_T6': (('adam', 0.003, 20000), 7960, 279, 1), 'add_23_T6': (('adam', 0.003, 20000), 8427, 92, 3),
           'lin_23_T6': (('adam', 0.003, 20000), 8749, 62, 3), 'mlp_23_T6': (('adam', 0.003, 20000), 8851, 155, 2),
           'plain_d5': (('adam', 0.003, 20000), 8918, 463, 0), 'plain_d7': (('adam', 0.003, 20000), 8746, 359, 0),
           'plain_d25': (('sgd', 0.01, 20000), 7151, 280, 0)}
    dpk = {}
    for cfg, (rcp, val, gap, ndv) in e49.items():
        k, t, tab = pick(Bd[cfg])
        dpk[cfg] = (k, t)
        chk(f'T4d pick {cfg}', k, rcp); chk(f'T4d val {cfg}', t, str(val))
        chk(f'T4d gap {cfg}', t - tab[1][1], str(gap))
        chk(f'T4d diverged runs {cfg}', len({(r['opt'], r['lr'], r['seed']) for r in hs2 if r['cfg'] == cfg and r['diverged']}), ndv)
        chk(f'T4d no exact tie {cfg}', t != tab[1][1], True)
    gaps = [dpk[c][1] - pick(Bd[c])[2][1][1] for c in e49]
    chk('T4d smallest gap', min(gaps), '62')
    loops = ['rep_23_T6', 'add_23_T6', 'lin_23_T6', 'mlp_23_T6']
    order = sorted(loops, key=lambda c: -dpk[c][1])
    chk('T4d best loop order', order, ['mlp_23_T6', 'lin_23_T6', 'add_23_T6', 'rep_23_T6'])
    chk('T4d best margin', dpk['mlp_23_T6'][1] - dpk['lin_23_T6'][1], '102')
    pkrow = [r for r in hard if r['stage'] == 'pick'][-1]
    chk('T4d pick row', (pkrow['best_variant'], pkrow['plain_depths']),
        ('mlp', {'hd-plain-same': 5, 'hd-plain-param': 7, 'hd-plain-flop': 25}))
    chk('plain_d5 more val than every loop', all(dpk['plain_d5'][1] > dpk[c][1] for c in loops), True)
    HF = defaultdict(dict)
    for r in hard:
        if r['stage'] == 'final':
            HF[r['cfg']][r['seed']] = r
    e_fin = {'rep_23_T6': ('53.66 +- 1.47', 21832, 62464), 'add_23_T6': ('57.90 +- 0.74', 21833, 62464),
             'lin_23_T6': ('58.27 +- 0.72', 25928, 82944), 'mlp_23_T6': ('60.16 +- 1.60', 30152, 103424),
             'plain_d5': ('59.33 +- 0.65', 21832, 21504), 'plain_d7': ('58.75 +- 1.06', 30152, 29696),
             'plain_d25': ('47.34 +- 1.08', 105032, 103424)}
    for cfg, (ms_, npar, mac) in e_fin.items():
        chk(f'T4d final {cfg} seeds', sorted(HF[cfg]), list(SEEDS))
        chk(f'T4d final {cfg} recipe = pick', {(r['opt'], r['lr'], r['steps']) for r in HF[cfg].values()}, {dpk[cfg][0]})
        chk_ms(f'T4d final {cfg}', [HF[cfg][s]['test'] for s in SEEDS], ms_)
        chk(f'T4d params {cfg}', HF[cfg][0]['params'], npar)
        chk(f'T4d MACs {cfg}', HF[cfg][0]['macs'], mac)
        m = R1.d_model(cfg, 0)
        chk(f'T4d params rebuilt {cfg}', S.n_params(m), npar)
        chk(f'T4d MACs rebuilt {cfg}', S.macs_of(m), mac)
    chk('T4d majority', mean_pct([HF['plain_d5'][s]['test_majority'] for s in SEEDS]), '13.32')
    acc = lambda cfg: {s: HF[cfg][s]['test'] for s in SEEDS}
    ci = pci(acc('mlp_23_T6'), acc('plain_d7')); chk_ci('T4d primary', ci, '+1.41 [+0.68, +2.09] 9/10'); chk('T4d mark', mark(ci), 'WORKS')
    ci = pci(acc('mlp_23_T6'), acc('plain_d5')); chk_ci('T4d - same', ci, '+0.83 [-0.41, +1.86] 8/10'); chk('T4d same mark', mark(ci), 'UNCLEAR')
    ci = pci(acc('mlp_23_T6'), acc('plain_d25')); chk_ci('T4d - flop', ci, '+12.82 [+11.63, +14.12] 10/10'); chk('T4d flop mark', mark(ci), 'WORKS')
    chk_ci('plain_d5 - plain_d7', pci(acc('plain_d5'), acc('plain_d7')), '+0.58 [-0.20, +1.40]')
    for c, e in (('rep_23_T6', '-5.09'), ('add_23_T6', '-0.85'), ('lin_23_T6', '-0.48')):
        ci = pci(acc(c), acc('plain_d7')); chk(f'{c} - pp', ci['mean'], e); chk(f'{c} - pp mark', mark(ci), 'FAILS')
    for (a, b), e, mk in ((('add', 'rep'), '+4.24', 'WORKS'), (('mlp', 'add'), '+2.26', 'WORKS'), (('lin', 'add'), '+0.37', 'UNCLEAR')):
        ci = pci(acc(f'{a}_23_T6'), acc(f'{b}_23_T6')); chk(f'T4d {a}-{b}', ci['mean'], e); chk(f'T4d {a}-{b} mark', mark(ci), mk)
    chk('T4d alpha', np.mean([HF['add_23_T6'][s]['alpha'] for s in SEEDS]), '0.011')
    chk('T4d |F|', np.mean([HF['lin_23_T6'][s]['path_F_norm'] for s in SEEDS]), '10.0')
    chk('T4d |G2|', np.mean([HF['mlp_23_T6'][s]['path_G2_norm'] for s in SEEDS]), '9.30')
    chk('MAC ratio loop / pp', 103424 / 29696, '3.5')
    # post-hoc table
    for prot, e in (('fresh', ('59.80 +- 1.03', '58.31 +- 0.95', '59.10 +- 0.55', '+1.49 [+1.00, +2.04] 10/10',
                               '+0.70 [+0.02, +1.44] 7/10', ('WORKS', 'WORKS'), '+0.79 [+0.15, +1.58]')),
                    ('long', ('66.08 +- 1.22', '65.00 +- 0.61', '65.80 +- 0.69', '+1.08 [+0.41, +1.60] 9/10',
                              '+0.28 [-0.29, +0.80] 6/10', ('WORKS', 'UNCLEAR'), '+0.80 [+0.47, +1.16]'))):
        rr = [r for r in hx if r['protocol'] == prot]
        last = max(r['steps'] for r in rr)
        F2 = defaultdict(dict)
        for r in rr:
            if r['steps'] == last:
                F2[r['cfg']][r['seed']] = r
        sd = sorted(F2['mlp_23_T6'])
        chk(f'{prot} seeds', sd, list(range(10, 20)) if prot == 'fresh' else list(SEEDS))
        for cfg, ms_ in zip(('mlp_23_T6', 'plain_d7', 'plain_d5'), e[:3]):
            chk_ms(f'{prot} {cfg}', [F2[cfg][s]['test'] for s in sd], ms_)
        a2 = lambda c: [F2[c][s]['test'] for s in sd]
        ci = C.paired_ci([100 * (x - y) for x, y in zip(a2('mlp_23_T6'), a2('plain_d7'))])
        chk_ci(f'{prot} loop - pp', ci, e[3]); chk(f'{prot} pp mark', mark(ci), e[5][0])
        ci = C.paired_ci([100 * (x - y) for x, y in zip(a2('mlp_23_T6'), a2('plain_d5'))])
        chk_ci(f'{prot} loop - same', ci, e[4]); chk(f'{prot} same mark', mark(ci), e[5][1])
        ci = C.paired_ci([100 * (x - y) for x, y in zip(a2('plain_d5'), a2('plain_d7'))])
        chk_ci(f'{prot} d5 - d7', ci, e[6])
        chk(f'{prot} diverged', sum(r['diverged'] for r in rr), 0)
        chk(f'{prot} recipes = picks', all((r['opt'], r['lr']) == dpk[r['cfg']][0][:2] for r in rr), True)
    for cfg, e in (('mlp_23_T6', '60.30 63.94 66.14'), ('plain_d7', '58.69 62.89 65.43'), ('plain_d5', '59.00 63.01 65.76')):
        for st, x in zip((20000, 40000, 80000), e.split()):
            chk(f'long val {cfg} {st}', mean_pct([r['val'] for r in long_ if r['cfg'] == cfg and r['steps'] == st]), x)

    # ------------------------------------------------------------------ 5 costs
    section('5 costs')
    for v, npar, per, k468, tm in (('rep', 20294, 8192, (44544, 60928, 77312), '2.163e11'),
                                   ('add', 20295, 8192, (44544, 60928, 77312), '2.163e11'),
                                   ('lin', 24390, 12288, (56832, 81408, 105984), '6.193e10'),
                                   ('mlp', 28614, 16384, (69120, 101888, 134656), '6.980e10')):
        r = Fin[v][0]
        chk(f'cost {v} params', r['params'], npar)
        chk(f'cost {v} MAC K1', r['macs_K1'], 19968)
        chk(f'cost {v} per pass', r['macs_K2'] - r['macs_K1'], per)
        for K, e in zip((4, 6, 8), k468):
            chk(f'cost {v} MAC K{K}', r[f'macs_K{K}'], e)
        chk(f'cost {v} train', r['train_macs'], tm)
        m = X.E.make_loop(v, 2, 3, 3, 0, 50)
        chk(f'cost {v} params rebuilt', S.n_params(m), npar)
        chk(f'cost {v} MAC K8 rebuilt', m.macs(8), k468[2])
    for v, tm in (('rep', '5.407e10'), ('add', '5.407e10'), ('lin', '6.193e10'), ('mlp', '6.980e10')):
        chk(f'cost shared {v}', Sh[v][0]['train_macs'], tm)
    chk('cost check params', chk_rows[0]['params'], 27704)
    chk('cost check MAC K1', chk_rows[0]['macs_K1'], 19968)
    chk('cost check MAC K8', chk_rows[0]['macs_K8'], 122112)
    chk('cost check train', chk_rows[0]['train_macs'], '6.636e10')
    chk('T3 pp MACs', pp3[0]['macs'], 28160)
    chk('cost T4c s2 total', sum(r['train_macs'] for r in s2rows if not r['from_checkpoint']), '1.439e13')
    chk('cost T4c s2 runs', sum(1 for r in s2rows if not r['from_checkpoint']), 60)
    for cfg, e in (('mlp_23_T6', '7.943e11'), ('lin_23_T6', '6.370e11'), ('add_23_T6', '4.797e11'), ('rep_23_T6', '4.797e11'),
                   ('plain_d5', '1.652e11'), ('plain_d7', '2.281e11'), ('plain_d25', '7.943e11')):
        chk(f'cost T4d {cfg}', HF[cfg][0]['train_macs'], e)
    chk('cost T4d s2 total', sum(r['train_macs'] for r in hs2 if not r['from_checkpoint']), '5.367e13')
    chk('cost T4d s2 runs', sum(1 for r in hs2 if not r['from_checkpoint']), 105)
    for cfg, e in (('mlp_23_T6', '3.177e12'), ('plain_d7', '9.123e11'), ('plain_d5', '6.606e11')):
        chk(f'cost long {cfg}', [r for r in long_ if r['cfg'] == cfg and r['steps'] == 80000][0]['train_macs'], e)
    p6f = [r for r in rd if r['impl'] == 'S15' and r['stage'] == 'final']
    chk('plain_d6 params', p6f[0]['params'], 25992); chk('plain_d6 MACs', p6f[0]['macs'], 25600)
    chk('plain_d6 train', p6f[0]['train_macs'], '1.966e11')
    chk('plain_d6 params rebuilt', S.n_params(R1.d_model('plain_d6', 0)), 25992)
    chk('lin loop params (T4d)', HF['lin_23_T6'][0]['params'], 25928)

    def tmacs(rows, impl, stage):
        x = [r for r in rows if r['impl'] == impl and r['stage'] == stage and not r['from_checkpoint']]
        return sum(r['train_macs'] for r in x), len(x)
    for (rows, impl, stage), e, n in (((rc, 'U', 's2'), '1.439e13', 60), ((rc, 'U', 'final'), '1.067e13', 70),
                                      ((rc, 'S1', 's2'), '1.439e13', 60), ((rd, 'U', 's2'), '3.881e13', 75),
                                      ((rd, 'U', 'final'), '2.021e13', 50), ((rd, 'S1', 's2'), '3.928e13', 75),
                                      ((rd, 'S15', 's2'), '2.949e12', 15), ((rd, 'S15', 'final'), '1.966e12', 10)):
        t_, n_ = tmacs(rows, impl, stage)
        chk(f'repair cost {impl} {stage} {n}', t_, e); chk(f'repair runs {impl} {stage}', n_, n)

    # ------------------------------------------------------------------ 6 divergences
    section('6 divergences')

    def dv(rows):
        runs = {(r.get('cfg'), r['opt'], r['lr'], r['seed']) for r in rows}
        bad = {(r.get('cfg'), r['opt'], r['lr'], r['seed']) for r in rows if r['diverged']}
        return len(bad), len(runs), sum(r['diverged'] for r in rows), len(rows), bad
    b_, n_, br, nr, bad = dv(s2rows)
    chk('T4c s2 diverged runs', (b_, n_, br, nr), (6, 60, 10, 120))
    chk('T4c s2 diverged all SGD 0.1', {(k[1], k[2]) for k in bad}, {('sgd', 0.1)})
    chk('T4c s2 diverged by variant', dict(Counter(k[0].split('_')[0] for k in bad)), {'add': 2, 'lin': 2, 'mlp': 2})
    for prot, n in (('check-t3', 10), ('final', 40), ('shared', 40)):
        chk(f'T4c {prot} diverged', dv([r for r in ext if r['protocol'] == prot])[:2], (0, n))
    chk('T4c near-tie diverged', sum(r['diverged'] for r in nt), 0)
    nonfin = [(r['protocol'], K) for r in ext if 'test_K1' in r for K in range(1, 9)
              if not r[f'test_finite_K{K}'] or not r[f'trace_finite_K{K}']]
    chk('T4c non-finite test / trace', nonfin, [])
    b_, n_, br, nr, bad = dv(hs2)
    chk('T4d s2 diverged', (b_, n_, br, nr), (9, 105, 14, 210))
    chk('T4d s2 diverged SGD 0.1', {(k[1], k[2]) for k in bad}, {('sgd', 0.1)})
    chk('T4d s2 diverged by variant', dict(Counter(k[0].split('_')[0] for k in bad)), {'add': 3, 'lin': 3, 'mlp': 2, 'rep': 1})
    chk('T4d finals diverged', dv([r for r in hard if r['stage'] == 'final'])[:2], (0, 70))
    chk('T4d fresh diverged', dv([r for r in hx if r['protocol'] == 'fresh'])[:2], (0, 30))
    chk('T4d long diverged', dv([r for r in hx if r['protocol'] == 'long'])[:2], (0, 30))
    for rows, impl, stage, e in ((rc, 'U', 's2', (8, 60)), (rc, 'S1', 's2', (6, 60)), (rd, 'U', 's2', (8, 75)),
                                 (rd, 'S1', 's2', (9, 75)), (rc, 'U', 'final', (0, 70)), (rd, 'U', 'final', (0, 50)),
                                 (rd, 'S15', 'final', (0, 10)), (rd, 'S15', 's2', (0, 15))):
        x = [r for r in rows if r['impl'] == impl and r['stage'] == stage]
        b_, n_, _, _, bad = dv(x)
        chk(f'repair diverged {impl} {stage} {len(x)}', (b_, n_), e)
        if bad:
            chk(f'repair diverged {impl} {stage} SGD 0.1', {(k[1], k[2]) for k in bad}, {('sgd', 0.1)})

    # ------------------------------------------------------------------ 9 repair
    section('9 repair: implementations')
    U = totals([r for r in rc if r['impl'] == 'U' and r['stage'] == 's2'], 'variant', cnt_c)
    S1 = totals([r for r in rc if r['impl'] == 'S1' and r['stage'] == 's2'], 'variant', cnt_c)
    S5 = totals(S5c, 'variant', cnt_c)
    Ur = totals(Urc, 'variant', lambda r: r['val_count'])
    imp = {'B15': B, 'S5': S5, 'S1': S1, 'U': U, 'Ur': Ur}
    picks = {t: {v: pick(imp[t][v]) for v in VARS} for t in imp}
    e92 = {'B15': {'rep': (('adam', 0.001, 20000), 17695, None), 'add': (('sgd', 0.01, 20000), 18000, 2),
                   'lin': (('sgd', 0.03, 5000), 18000, 5), 'mlp': (('sgd', 0.01, 5000), 18000, 5)},
           'S5': {'rep': (('adam', 0.003, 20000), 17766, None), 'add': (('sgd', 0.01, 20000), 18000, 2),
                  'lin': (('sgd', 0.03, 5000), 18000, 5), 'mlp': (('sgd', 0.01, 5000), 18000, 6)},
           'S1': {'rep': (('adam', 0.003, 20000), 17766, None), 'add': (('sgd', 0.01, 20000), 18000, 2),
                  'lin': (('sgd', 0.03, 5000), 18000, 5), 'mlp': (('sgd', 0.01, 5000), 18000, 6)},
           'U': {'rep': (('sgd', 0.01, 20000), 17728, None), 'add': (('adam', 0.003, 20000), 18000, 2),
                 'lin': (('sgd', 0.03, 5000), 18000, 5), 'mlp': (('adam', 0.003, 5000), 18000, 6)}}
    e92['Ur'] = e92['U']
    for t, ev in e92.items():
        for v, (k, tot, nties) in ev.items():
            pk = picks[t][v]
            chk(f'9.2 {t} pick {v}', pk[0], k); chk(f'9.2 {t} val {v}', pk[1], str(tot))
            if nties is not None:
                chk(f'9.2 {t} at 18,000 {v}', sum(x == 18000 for _, x in pk[2]), nties)
    chk('9.2 U add Adam 0.003/20k tied with SGD 0.01/20k', (U['add'][('adam', 0.003, 20000)], U['add'][('sgd', 0.01, 20000)]),
        (18000, 18000))
    chk('9.2 B15 add Adam 0.003/20k', B['add'][('adam', 0.003, 20000)], '17975')
    chk('9.2 B15 mlp Adam 0.003/5k', B['mlp'][('adam', 0.003, 5000)], '17993')
    # U = Ur picks, and the alt reading gives the recorded picks
    for v in ('add', 'mlp'):
        chk(f'9.2 U alt reading {v}', pick(U[v], 'alt')[0], exp_pick[v][0])
    dev = {}
    for t in ('S5', 'S1', 'U'):
        dev[t] = {v: [abs(imp[t][v][k] - B[v][k]) for k in B[v]] for v in VARS}
    for t, (mlo, mhi, xlo, xhi) in (('S5', (0, 0, 22, 101)), ('S1', (0, 0, 50, 124)), ('U', (4, 48, 105, 1618))):
        meds = [np.median(dev[t][v]) for v in VARS]
        mxs = [max(dev[t][v]) for v in VARS]
        chk(f'9.2 {t} median range lo', min(meds), str(mlo)); chk(f'9.2 {t} median range hi', max(meds), str(mhi))
        chk(f'9.2 {t} max range lo', min(mxs), str(xlo)); chk(f'9.2 {t} max range hi', max(mxs), str(xhi))
    chk('9.2 U lin max dev at SGD 0.1', max(dev['U']['lin']) == abs(U['lin'][('sgd', 0.1, 5000)] - B['lin'][('sgd', 0.1, 5000)]), True)
    chk('9.2 U add max dev at SGD 0.03/5k', max(dev['U']['add']), abs(U['add'][('sgd', 0.03, 5000)] - B['add'][('sgd', 0.03, 5000)]))
    UF = defaultdict(dict)
    for r in rc:
        if r['impl'] == 'U' and r['stage'] == 'final':
            UF[(r['variant'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    upk = {v: picks['U'][v][0] for v in VARS}
    for v, es, eu in zip(VARS, ('18.64', '93.44', '96.78', '93.04'), ('19.89', '94.14', '96.16', '91.89')):
        chk(f'9.2 P stacked at U pick {v}', mean_pct([P_of(stacked[(v,) + upk[v]][s]) for s in SEEDS]), es)
        chk(f'9.2 P U finals at U pick {v}', mean_pct([P_of(UF[(v,) + upk[v]][s]) for s in SEEDS]), eu)

    def marks_at(pk, src):
        F = {v: src[(v,) + pk[v]] for v in VARS}
        PP = {v: {s: P_of(F[v][s]) for s in SEEDS} for v in VARS}
        out = {'HT14': pci(PP['add'], PP['rep']), 'mlp-add': pci(PP['mlp'], PP['add']),
               'lin-add': pci(PP['lin'], PP['add']), 'mlp-lin': pci(PP['mlp'], PP['lin'])}
        for v in VARS:
            out[f'HT16 {v}'] = C.paired_ci([100 * ht16(F[v][s]) for s in SEEDS])
        return out
    s5pk = {v: picks['S5'][v][0] for v in VARS}
    s1pk = {v: picks['S1'][v][0] for v in VARS}
    chk('S5 picks = S1 picks', s5pk, s1pk)
    tab = {'B15': marks_at({v: picks['B15'][v][0] for v in VARS}, stacked), 'S5': marks_at(s5pk, stacked),
           'Us': marks_at(upk, stacked), 'Uu': marks_at(upk, UF)}
    e_tab = {'HT14': ('+49.47', '+47.36', '+74.80', '+74.25', 'WORKS', 'WORKS', 'WORKS', 'WORKS'),
             'mlp-add': ('+16.88', '+16.88', '-0.41 [-2.24, +1.39] 5/10', '-2.25 [-5.52, +0.78] 4/10', 'WORKS', 'WORKS',
                         'UNCLEAR', 'UNCLEAR'),
             'lin-add': ('+27.72', '+27.72', '+3.34 [+2.66, +3.96] 10/10', '+2.02 [+0.19, +3.61] 8/10', 'WORKS', 'WORKS',
                         'WORKS', 'WORKS'),
             'HT16 rep': ('-71.65', '-70.54', '-72.29', '-71.22') + ('FAILS',) * 4,
             'HT16 add': ('-61.81', '-61.81', '-57.51', '-57.32') + ('FAILS',) * 4,
             'HT16 lin': ('-56.59', '-56.59', '-56.59', '-56.73') + ('FAILS',) * 4,
             'HT16 mlp': ('-57.38', '-57.38', '-56.43', '-56.41') + ('FAILS',) * 4,
             'mlp-lin': ('-10.84', '-10.84', '-3.74', '-4.27') + ('FAILS',) * 4}
    for name, e in e_tab.items():
        for col, ev, em in zip(('B15', 'S5', 'Us', 'Uu'), e[:4], e[4:]):
            ci = tab[col][name]
            if '[' in ev:
                chk_ci(f'9.2 {name} {col}', ci, ev)
            else:
                chk(f'9.2 {name} {col}', ci['mean'], ev)
            chk(f'9.2 {name} {col} mark', mark(ci), em)
    allht16 = [tab[c][f'HT16 {v}']['mean'] for c in tab for v in VARS]
    chk('HT16 range over implementations lo', min(allht16), '-72.29'); chk('HT16 range hi', max(allht16), '-56.41')
    ht14r = [tab[c]['HT14']['mean'] for c in tab]
    chk('HT14 range lo', min(ht14r), '+47.36'); chk('HT14 range hi', max(ht14r), '+74.80')
    linr = [tab[c]['lin-add']['mean'] for c in tab]
    chk('lin-add range lo', min(linr), '+2.02'); chk('lin-add range hi', max(linr), '+27.72')
    # alt reading of U picks
    upa = {v: pick(U[v], 'alt')[0] for v in VARS}
    ta_s, ta_u = marks_at(upa, stacked), marks_at(upa, UF)
    chk('alt HT14 stacked', ta_s['HT14']['mean'], '+50.41'); chk('alt HT14 U', ta_u['HT14']['mean'], '+49.19')
    chk('alt mlp-add stacked', ta_s['mlp-add']['mean'], '+16.88'); chk('alt mlp-add U', ta_u['mlp-add']['mean'], '+16.36')
    chk('alt lin-add stacked', ta_s['lin-add']['mean'], '+27.72'); chk('alt lin-add U', ta_u['lin-add']['mean'], '+27.09')
    chk('alt marks', {mark(ta_s[k]) for k in ('HT14', 'mlp-add', 'lin-add')} | {mark(ta_u[k]) for k in ('HT14', 'mlp-add', 'lin-add')},
        {'WORKS'})
    chk('alt HT16 FAILS', all(mark(t[f'HT16 {v}']) == 'FAILS' for t in (ta_s, ta_u) for v in VARS), True)
    # U vs Ur bit-equality (9.1)
    ur = {(r['variant'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in Urc}
    mu = [r for r in rc if r['impl'] == 'U' and r['stage'] == 's2']
    fin_ = [r for r in mu if all(r[f'val_finite_K{K}'] for K in (1, 2, 3))]
    eq = sum(all(r[f'val_K{K}'] == ur[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])][f'val_K{K}'] for K in (1, 2, 3))
             for r in fin_)
    chk('9.1 T4c s2 U = Ur', (eq, len(fin_)), (106, 106))
    nonf = [r for r in mu if r not in fin_]
    chk('9.1 T4c s2 non-finite rows', len(nonf), 14)
    chk('9.1 T4c non-finite in Ur too', all(ur[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])]['val_K1'] is None
                                            for r in nonf), True)
    urf = {(r['variant'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in Urcf}
    mf = [r for r in rc if r['impl'] == 'U' and r['stage'] == 'final']
    chk('9.1 T4c finals U = Ur', sum(all(r[f'test_K{K}'] == urf[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])][f'test_K{K}']
                                         for K in range(1, 9)) for r in mf), 70)
    urd = {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in Urd}
    mud = [r for r in rd if r['impl'] == 'U' and r['stage'] == 's2']
    fd = [r for r in mud if r['finite']]
    chk('9.1 T4d s2 U = Ur', (sum(r['val'] == urd[(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])]['val'] for r in fd), len(fd)),
        (138, 138))
    chk('9.1 T4d non-finite', len(mud) - len(fd), 12)
    chk('9.1 26 other rows', len(nonf) + len(mud) - len(fd), 26)
    urdf = {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in Urdf}
    mdf = [r for r in rd if r['impl'] == 'U' and r['stage'] == 'final']
    chk('9.1 T4d finals U = Ur', sum(r['test'] == urdf[(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])]['test'] for r in mdf), 50)
    p6k = {(r['stage'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in p6r}
    m6 = [r for r in rd if r['impl'] == 'S15']
    chk('9.1 S15 plain_d6 = reviewer plain6', sum(r['val'] == p6k[(r['stage'], r['opt'], r['lr'], r['steps'], r['seed'])]['val'] and
                                                  r.get('test') == p6k[(r['stage'], r['opt'], r['lr'], r['steps'], r['seed'])].get('test')
                                                  for r in m6), 40)
    # unstacked vs stacked per seed (deviation 1)
    diffs = {}
    for k in sorted(UF):
        if len(UF[k]) == 10 and len(stacked.get(k, {})) == 10:
            d = [100 * (P_of(UF[k][s]) - P_of(stacked[k][s])) for s in SEEDS]
            diffs[k] = (abs(np.mean(d)), max(abs(x) for x in d))
    chk('dev1 max per-seed at add pick', diffs[('add', 'sgd', 0.01, 20000)][1], '6.77')
    chk('dev1 max per-seed mlp Adam 0.003/5k', diffs[('mlp', 'adam', 0.003, 5000)][1], '13.27')
    chk('dev1 max per-seed overall', max(x[1] for x in diffs.values()), '13.27')
    chk('dev1 seed means lo', min(x[0] for x in diffs.values()), '0.02')
    chk('dev1 seed means hi', max(x[0] for x in diffs.values()), '1.25')
    print('U vs stacked per recipe (|seed-mean diff|, max per-seed):', {f'{k[0]} {rec_name(*k[1:])}': (round(a, 2), round(b, 2))
                                                                        for k, (a, b) in diffs.items()})

    section('9.3 T4d per implementation')
    Ud = totals(mud, 'cfg', cnt_d)
    S1d = totals([r for r in rd if r['impl'] == 'S1' and r['stage'] == 's2'], 'cfg', cnt_d)
    Urdt = totals(Urd, 'cfg', lambda r: r['val_count'])
    S5dt = totals(S5d, 'cfg', cnt_d)
    for c in loops:
        chk(f'9.3 S1 = B15 {c}', S1d[c], Bd[c])
    for c in ('lin_23_T6', 'mlp_23_T6'):
        chk(f'9.3 S5 = B15 {c}', S5dt[c], Bd[c])
    eU = {'rep_23_T6': (('adam', 0.001, 20000), 7687), 'add_23_T6': (('adam', 0.003, 20000), 8482),
          'lin_23_T6': (('adam', 0.003, 20000), 8793), 'mlp_23_T6': (('adam', 0.001, 20000), 8660)}
    for c, (k, t) in eU.items():
        pk = pick(Ud[c]); chk(f'9.3 U pick {c}', pk[0], k); chk(f'9.3 U val {c}', pk[1], str(t))
        pr = pick(Urdt[c]); chk(f'9.3 Ur pick {c}', pr[:2], pk[:2])
    uo = sorted(loops, key=lambda c: -pick(Ud[c])[1])
    chk('9.3 U best', uo[0], 'lin_23_T6'); chk('9.3 U margin', pick(Ud[uo[0]])[1] - pick(Ud[uo[1]])[1], '133')
    chk('9.3 U plain_d6 pick', pick(Ud['plain_d6'])[:2], (('adam', 0.003, 20000), 8736))
    chk('9.3 plain_d6 rounding (lin path 4,096 / 4,160)', 5 + int(round(4096 / 4160)), 6)
    devd = [abs(Ud[c][k] - Bd[c][k]) for c in loops for k in Bd[c]]
    chk('9.3 U dev median', np.median(devd), '46'); chk('9.3 U dev max', max(devd), '319')
    S15 = totals([r for r in rd if r['impl'] == 'S15' and r['stage'] == 's2'], 'cfg', cnt_d)
    chk('9.3 S15 plain_d6 pick', pick(S15['plain_d6'])[:2], (('adam', 0.003, 20000), 8847))
    UFd = defaultdict(dict)
    for r in mdf:
        UFd[(r['cfg'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    S15F = {r['seed']: r for r in p6f}
    chk_ms('plain_d6 S15 test', [S15F[s]['test'] for s in SEEDS], '58.71 +- 0.56')
    k6 = ('plain_d6', 'adam', 0.003, 20000)
    chk_ms('plain_d6 U test', [UFd[k6][s]['test'] for s in SEEDS], '58.69 +- 0.55')
    accd = lambda by: {s: by[s]['test'] for s in SEEDS}
    kl = ('lin_23_T6', 'adam', 0.003, 20000)
    ci = pci(acc('lin_23_T6'), accd(S15F)); chk_ci('9.3 lin - d6 stacked', ci, '-0.44 [-0.99, +0.00] 3/10'); chk('9.3 mark s', mark(ci), 'FAILS')
    ci = pci(accd(UFd[kl]), accd(UFd[k6])); chk_ci('9.3 lin - d6 U', ci, '-0.35 [-0.97, +0.33] 3/10'); chk('9.3 mark u', mark(ci), 'FAILS')
    chk('9.3 lin U test', mean_pct([UFd[kl][s]['test'] for s in SEEDS]), '58.35')
    km, k7, k5 = ('mlp_23_T6', 'adam', 0.003, 20000), ('plain_d7', 'adam', 0.003, 20000), ('plain_d5', 'adam', 0.003, 20000)
    ci = pci(accd(UFd[km]), accd(UFd[k7])); chk_ci('9.3 U mlp - d7', ci, '+2.03 [+1.33, +2.63] 9/10'); chk('mk', mark(ci), 'WORKS')
    ci = pci(accd(UFd[km]), accd(UFd[k5])); chk_ci('9.3 U mlp - d5', ci, '+1.22 [+0.70, +1.73] 9/10'); chk('mk2', mark(ci), 'WORKS')
    ci = pci(accd(UFd[k5]), accd(UFd[k7])); chk_ci('9.3 U d5 - d7', ci, '+0.81 [+0.04, +1.64] 7/10'); chk('mk3', mark(ci), 'WORKS')
    ci = pci(acc('mlp_23_T6'), accd(S15F)); chk_ci('mlp - d6 stacked', ci, '+1.45 [+0.48, +2.27] 8/10'); chk('mk4', mark(ci), 'WORKS')
    ci = pci(accd(S15F), acc('plain_d7')); chk_ci('d6 - d7', ci, '-0.04 [-0.73, +0.63]'); chk('mk5', mark(ci), 'UNCLEAR')
    ci = pci(acc('plain_d5'), accd(S15F)); chk_ci('d5 - d6', ci, '+0.62 [+0.01, +1.26]'); chk('mk6', mark(ci), 'WORKS')
    # ------------------------------------------------------------------ figure data
    section('figure data (figures/t4cd_extrap.csv, figures/t4cd_pchange.csv)')
    import csv
    fig = os.path.join(V.ROOT, 'figures')
    with open(os.path.join(fig, 't4cd_extrap.csv')) as f:
        rows = list(csv.DictReader(f))
    n_ok = 0
    for r in rows:
        K = int(r['K'])
        if r['protocol'] in ('final', 'shared'):
            src = Fin if r['protocol'] == 'final' else Sh
            xs = [src[r['arm']][s][f'test_K{K}'] for s in SEEDS]
        elif r['arm'].startswith('ex-plain-param'):
            xs = [pp3[s][f'test_K{K}'] for s in SEEDS]
        else:
            xs = [chk_rows[s][f'test_K{K}'] for s in SEEDS]
        n_ok += abs(float(r['mean']) - np.mean(xs)) < 1e-12 and abs(float(r['sd']) - np.std(xs)) < 1e-12
    chk('figure t4cd_extrap.csv rows equal to the records', (n_ok, len(rows)), (78, 78))
    with open(os.path.join(fig, 't4cd_pchange.csv')) as f:
        rows = list(csv.DictReader(f))
    n_ok = 0
    for r in rows:
        arr = np.array([Fin[r['arm']][s][f'pchange_K{r["K"]}'] for s in SEEDS], dtype=float)
        t_ = int(r['t']) - 1
        n_ok += abs(float(r['pchange_mean']) - arr.mean(0)[t_]) < 1e-12 and abs(float(r['pchange_sd']) - arr[:, t_].std()) < 1e-12
    chk('figure t4cd_pchange.csv rows equal to the records', (n_ok, len(rows)), (68, 68))
    print(f'\nchecks: {NCHK}; mismatches: {len(BAD)}')
    for b in BAD:
        print('MISMATCH', b)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
