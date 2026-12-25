"""Reviewer E7a_r1: recompute every number in RESULT_E7a.md from results/e7a_runs_*.jsonl, independently of
code/e7a_analyze.py (own loops, own Spearman; common.paired_ci for the pre-registered CI), and compare with the
numbers printed in RESULT_E7a.md (tables parsed from the markdown, prose numbers listed by hand below).

Usage: recompute.py   (prints to stdout; run with output to logs/recompute.log)
Mismatch classes: OK (same string at the RESULT's precision), ROUND (differs by one unit in the last printed digit,
double rounding), MISMATCH (anything else).
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402  (frozen test bed: paired_ci and code_identity only)

TASKS = ['digits10', 'planted', 'global']
ORDER = ['steps0.25', 'recipe', 'steps4', 'steps8', 'lr0.01', 'lr0.03', 'lr0.1', 'lr0.3',
         'wd0.001', 'wd0.01', 'wd0.03', 'w32', 'w128', 'w256']
SWEEP = {'recipe': 'all four'}
for _c in ORDER:
    if _c.startswith('steps'):
        SWEEP[_c] = 'steps'
    elif _c.startswith('lr'):
        SWEEP[_c] = 'lr'
    elif _c.startswith('wd'):
        SWEEP[_c] = 'wd'
    elif _c.startswith('w'):
        SWEEP[_c] = 'width'
SWEEP['recipe'] = 'all four'

STATS = {'OK': 0, 'ROUND': 0, 'MISMATCH': 0}
MISM = []


def rank_avg(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    i = 0
    xs = x[order]
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spear(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def ndec(s):
    s = s.strip()
    m = re.match(r'^[+-]?\d+(?:\.(\d+))?$', s)
    return None if m is None else (len(m.group(1)) if m.group(1) else 0)


def check(label, mine_val, res_str, fmt=None):
    """Compare a number with the RESULT string. fmt: format spec; default: same decimals as the RESULT."""
    res_str = res_str.strip().replace('−', '-')
    if fmt is None:
        d = ndec(res_str)
        if d is None:
            fmt = '.3g'
        else:
            fmt = f'+.{d}f' if res_str.startswith('+') else f'.{d}f'
    mine = format(mine_val, fmt)
    if mine == res_str or (mine.lstrip('+-') == '0' * len(mine.lstrip('+-')) and False):
        cls = 'OK'
    else:
        try:
            rv = float(res_str)
            if fmt.endswith('g'):
                tol = abs(rv) * 0.006 + 1e-12
            else:
                d = ndec(res_str) or 0
                tol = 1.0001 * 10 ** (-d)
            # -0.0 and +0.0 print differently but are the same number at this precision
            if float(mine) == rv:
                cls = 'OK'
            elif abs(float(mine_val) - rv) <= tol:
                cls = 'ROUND'
            else:
                cls = 'MISMATCH'
        except ValueError:
            cls = 'MISMATCH'
    STATS[cls] += 1
    if cls != 'OK':
        MISM.append((cls, label, mine, res_str))
        print(f'  [{cls}] {label}: mine {mine} ({mine_val!r}) vs RESULT {res_str}')
    return cls


def check_str(label, mine, res):
    cls = 'OK' if mine.strip() == res.strip() else 'MISMATCH'
    STATS[cls] += 1
    if cls != 'OK':
        MISM.append((cls, label, mine, res))
        print(f'  [{cls}] {label}: mine {mine!r} vs RESULT {res!r}')


def check_ci(label, ci, res):
    """res like '+22.9 [+18.9, +25.8] 10/10'."""
    m = re.match(r'([+-]\d+\.\d) \[([+-]\d+\.\d), ([+-]\d+\.\d)\] (\d+)/(\d+)', res.strip())
    if m is None:
        STATS['MISMATCH'] += 1
        MISM.append(('MISMATCH', label, str(ci), res))
        print(f'  [MISMATCH] {label}: cannot parse RESULT {res!r}')
        return
    check(label + ' mean', ci['mean'], m.group(1))
    check(label + ' lo', ci['lo'], m.group(2))
    check(label + ' hi', ci['hi'], m.group(3))
    check_str(label + ' wins/n', f"{ci['wins']}/{ci['n']}", f'{m.group(4)}/{m.group(5)}')


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def parse_tables(path):
    """Return a list of (first_line_no, header_cells, rows_of_cells) for every markdown table."""
    lines = open(path).read().split('\n')
    tabs, i = [], 0
    while i < len(lines):
        if lines[i].startswith('|') and i + 1 < len(lines) and lines[i + 1].startswith('|---'):
            hdr = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith('|'):
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')])
                j += 1
            tabs.append((i + 1, hdr, rows))
            i = j
        else:
            i += 1
    return tabs


def main(argc: int, *argv: str) -> int:
    files = sorted(glob.glob(os.path.join(PG, 'results', 'e7a_runs_*.jsonl')))
    rows = []
    for p in files:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    print('files', [os.path.basename(p) for p in files], 'rows', len(rows))
    nets = [r for r in rows if r['kind'] == 'net']
    comps = [r for r in rows if r['kind'] == 'comp']
    print('net rows', len(nets), 'comp rows', len(comps), 'other', len(rows) - len(nets) - len(comps))
    print('errors', sum('error' in r for r in rows), 'codes', sorted({r['code'] for r in rows}))
    ident = C.code_identity(*[os.path.join(PG, 'code', f) for f in
                              ('e7a_sweep.py', 'common.py', 'e6c_kfac.py', 'e6d_alloc.py')])
    print('code identity of current files', ident, 'analysis', C.code_identity(os.path.join(PG, 'code',
                                                                                           'e7a_analyze.py')))
    N = {}
    for r in nets:
        k = (r['task'], r['cfg'], r['seed'])
        assert k not in N, k
        N[k] = r
    K = {}
    for r in comps:
        k = (r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc'])
        assert k not in K, k
        K[k] = r
    # completeness: every non-diverged net has 4 uniform arms x 3 rho + 2 greedy x 5 rho = 22 comp rows
    nd = [k for k, r in N.items() if not r['diverged']]
    expect = 22 * len(nd)
    print('non-diverged nets', len(nd), 'expected comp rows', expect, 'found', len(K))
    for k in nd:
        n_rows = sum(1 for kk in K if kk[:3] == k)
        assert n_rows == 22, (k, n_rows)
    for k, r in N.items():
        if r['diverged']:
            assert not any(kk[:3] == k for kk in K), k
    # configuration settings
    print('configs per task', {t: sorted({k[1] for k in N if k[0] == t}) for t in TASKS})
    for (t, c, s), r in N.items():
        assert s in range(10)
    viol = [r for r in K.values() if r['stored'] > r['budget']]
    print('stored > budget rows', len(viol), '; leftover max', max(r['leftover'] for r in K.values()),
          'mean', round(float(np.mean([r['leftover'] for r in K.values()])), 2))
    # sanity: leftover = budget - stored; stored = sum r (m+n); uniform ranks rule
    for r in K.values():
        n = N[(r['task'], r['cfg'], r['seed'])]
        shapes = [l['shape'] for l in n['layers']]
        costs = [a + b for a, b in shapes]
        caps = [min(a, b) for a, b in shapes]
        assert r['stored'] == sum(x * c for x, c in zip(r['ranks'], costs))
        assert r['leftover'] == r['budget'] - r['stored']
        uni = [max(1, round(r['rho'] * c)) for c in caps]
        assert r['budget'] == sum(x * c for x, c in zip(uni, costs))
        if r['alloc'] == 'uniform':
            assert r['ranks'] == uni
        assert all(1 <= x <= c for x, c in zip(r['ranks'], caps))
    # R and rel_dW from the per-layer norms
    for r in N.values():
        if r['diverged']:
            continue
        R = sum(l['norm_dW'] ** 2 for l in r['layers']) / sum(l['norm_W0'] ** 2 for l in r['layers'])
        assert abs(R - r['R']) <= 1e-9 * abs(R), (R, r['R'])
        for l in r['layers']:
            assert abs(l['rel_dW'] - l['norm_dW'] / l['norm_W0']) <= 1e-12 * l['rel_dW']
    print('R and rel_dW consistent with per-layer norms in every non-diverged net row')

    tabs = parse_tables(os.path.join(PG, 'RESULT_E7a.md'))
    T = {ln: (h, rr) for ln, h, rr in tabs}
    print('tables found at lines', sorted(T))

    # ---------------------------------------------------------------- helpers
    def ok_nets(t, c):
        return [N[(t, c, s)] for s in range(10) if (t, c, s) in N and not N[(t, c, s)]['diverged']]

    def adv(t, c, rho=0.1, alloc='greedy', a='seed+kfac-dW', b='kfac-W', seeds=None):
        d = []
        for n in ok_nets(t, c):
            s = n['seed']
            if seeds is not None and s not in seeds:
                continue
            d.append(100 * (K[(t, c, s, rho, a, alloc)]['test'] - K[(t, c, s, rho, b, alloc)]['test']))
        return d

    def rel(n, key):
        return float(np.mean([l[key] / min(l['shape']) for l in n['layers']]))

    cfgs = {t: [c for c in ORDER if any(k[0] == t and k[1] == c for k in N)] for t in TASKS}
    P = {t: {} for t in TASKS}
    for t in TASKS:
        for c in cfgs[t]:
            ok = ok_nets(t, c)
            d = adv(t, c)
            P[t][c] = dict(R=float(np.mean([n['R'] for n in ok])), adv=float(np.mean(d)), d=d, ok=ok,
                           nall=sum(1 for s in range(10) if (t, c, s) in N))

    # ---------------------------------------------------------------- section 2: reproduction check
    print('\n== Section 2: reproduction check against E6c / E6d / E6a records')
    e6c = C.read_jsonl('e6c_kfac')
    e6d = C.read_jsonl('e6d_alloc')
    e6a = C.read_jsonl('e6_lead_a')
    cnt = {}

    def tk(name, ok):
        a, b = cnt.get(name, (0, 0))
        cnt[name] = (a + int(ok), b + 1)
    amap = {'svd': 'svd-W', 'kfac': 'kfac-W', 'seed+kfac-dW': 'seed+kfac-dW'}
    for t in TASKS:
        for s in range(10):
            n = N[(t, 'recipe', s)]
            f = [x for x in e6c if x['kind'] == 'full' and x['task'] == t and x['seed'] == s]
            assert len(f) == 1
            tk('full 0-2' if s < 3 else 'full 3-9', n['test'] == f[0]['test'])
            fa = [x for x in e6a if x.get('kind') == 'full' and x['task'] == t and x['seed'] == s][0]
            tk('full vs E6a (val and test)', n['test'] == fa['test'] and n['val'] == fa['val'])
            # per-layer energy ranks against E6a (fp32 svd there, fp64 here)
            tk('erank_W/erank_dW vs E6a layers', all(l['erank_W'] == la['erank_W'] and l['erank_dW'] == la['erank_dW']
                                                     for l, la in zip(n['layers'], fa['layers'])))
            for x in e6c:
                if x['kind'] == 'compressed' and x['task'] == t and x['seed'] == s and x['arm'] in amap:
                    y = K[(t, 'recipe', s, x['rho'], amap[x['arm']], 'uniform')]
                    same = y['test'] == x['test'] and y['val'] == x['val']
                    if x['arm'] == 'seed+kfac-dW' and x['rho'] == 0.1:
                        tk('seed+kfac-dW uni 0.1 ' + ('0-2' if s < 3 else '3-9'), same)
                    else:
                        tk('other E6c cells', same)
            for x in e6d:
                if x['task'] == t and x['seed'] == s and x['arm'] == 'kfac-greedy':
                    y = K[(t, 'recipe', s, x['rho'], 'seed+kfac-dW', 'greedy')]
                    tk(f'E6d rho {x["rho"]} test+val', y['test'] == x['test'] and y['val'] == x['val'])
                    tk(f'E6d rho {x["rho"]} ranks+budget+stored', y['ranks'] == x['ranks'] and y['budget'] == x['budget']
                       and y['stored'] == x['stored'])
            for x in e6a:
                if x.get('kind') == 'compressed' and x['task'] == t and x['seed'] == s and x['arm'] in ('seed+lr-dW', 'lr-W') \
                        and x['rho'] in (0.05, 0.1, 0.2):
                    y = K[(t, 'recipe', s, x['rho'], 'seed+svd-dW' if x['arm'] == 'seed+lr-dW' else 'svd-W', 'uniform')]
                    tk(f'E6a {x["arm"]} test', y['test'] == x['test'])
    for k, (a, b) in cnt.items():
        print(f'  {k}: {a}/{b}')
    h, rr = T[[ln for ln in T if T[ln][0][0] == 'check'][0]]
    res = {r[0]: r[1] for r in rr}
    check_str('sec2 full 0-2', f"{cnt['full 0-2'][0]}/{cnt['full 0-2'][1]}",
              res['full test accuracy vs E6c `full` rows, seeds 0-2 (required)'])
    check_str('sec2 seed+kfac-dW uni', f"{cnt['seed+kfac-dW uni 0.1 0-2'][0]}/{cnt['seed+kfac-dW uni 0.1 0-2'][1]}",
              res['`seed+kfac-dW` uniform rho 0.1 vs E6c, seeds 0-2 (required)'])
    check_str('sec2 E6d test', f"{cnt['E6d rho 0.1 test+val'][0]}/{cnt['E6d rho 0.1 test+val'][1]}",
              res['greedy `seed+kfac-dW` rho 0.1 vs E6d `kfac-greedy`: test accuracy (required)'])
    check_str('sec2 E6d ranks', f"{cnt['E6d rho 0.1 ranks+budget+stored'][0]}/{cnt['E6d rho 0.1 ranks+budget+stored'][1]}",
              res['same: ranks and budget'])
    check_str('sec2 3-9', f"{cnt['full 3-9'][0]}/{cnt['full 3-9'][1]}; {cnt['seed+kfac-dW uni 0.1 3-9'][0]}/"
                          f"{cnt['seed+kfac-dW uni 0.1 3-9'][1]}",
              res['full test, seeds 3-9; `seed+kfac-dW` uniform rho 0.1, seeds 3-9'])
    check_str('sec2 rho 0.05', f"{cnt['E6d rho 0.05 test+val'][0]}/{cnt['E6d rho 0.05 test+val'][1]}; "
                               f"{cnt['E6d rho 0.05 ranks+budget+stored'][0]}/{cnt['E6d rho 0.05 ranks+budget+stored'][1]}",
              res['greedy rho 0.05 vs E6d: test; ranks and budget'])
    check_str('sec2 other', f"{cnt['other E6c cells'][0]}/{cnt['other E6c cells'][1]}",
              res['other E6c cells (`svd`, `kfac`, `seed+kfac-dW` at the other rho)'])

    # ---------------------------------------------------------------- HA1
    print('\n== HA1')
    h, rr = T[[ln for ln in T if T[ln][0][:3] == ['task', 'configurations', 'Spearman(Adv, R)']][0]]
    con = sup = 0
    from scipy.stats import spearmanr
    for row in rr:
        t = row[0]
        a = [P[t][c]['adv'] for c in cfgs[t]]
        R = [P[t][c]['R'] for c in cfgs[t]]
        rs = spear(a, R)
        rs2 = float(spearmanr(a, R).statistic)
        assert abs(rs - rs2) < 1e-12
        print(f'  {t}: n={len(a)} Spearman {rs:+.4f} (scipy {rs2:+.4f})')
        check_str(f'HA1 {t} n', str(len(a)), row[1])
        check(f'HA1 {t} spearman', rs, row[2])
        check_str(f'HA1 {t} <=-0.5', 'yes' if rs <= -0.5 else 'no', row[3])
        check_str(f'HA1 {t} >0', 'yes' if rs > 0 else 'no', row[4])
        sup += rs <= -0.5
        con += rs > 0
    v = 'supported' if sup >= 2 else ('contradicted' if con >= 2 else 'unclear')
    print('  HA1 verdict recomputed:', v)
    check_str('HA1 verdict', v, 'contradicted')

    # seed bootstrap (secondary), same procedure, same generator as the RESULT describes
    print('\n  seed bootstrap (rng default_rng(0), tasks in order, 2000 draws, seeds resampled jointly)')
    rng = np.random.default_rng(0)
    res_boot = {'digits10': ('-0.357', '-0.175'), 'planted': ('-0.126', '+0.181'), 'global': ('+0.403', '+0.714')}
    for t in TASKS:
        A = np.full((len(cfgs[t]), 10), np.nan)
        Rm = np.full((len(cfgs[t]), 10), np.nan)
        for i, c in enumerate(cfgs[t]):
            for n in P[t][c]['ok']:
                s = n['seed']
                A[i, s] = 100 * (K[(t, c, s, 0.1, 'seed+kfac-dW', 'greedy')]['test'] - K[(t, c, s, 0.1, 'kfac-W', 'greedy')]['test'])
                Rm[i, s] = n['R']
        bs = []
        import warnings
        for _ in range(2000):
            idx = rng.integers(0, 10, 10)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                a, r = np.nanmean(A[:, idx], 1), np.nanmean(Rm[:, idx], 1)
            okm = np.isfinite(a) & np.isfinite(r)
            bs.append(spear(a[okm], r[okm]))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f'  {t}: [{lo:+.3f}, {hi:+.3f}] share<=-0.5 {np.mean(np.array(bs) <= -0.5):.3f}')
        check(f'boot {t} lo', lo, res_boot[t][0])
        check(f'boot {t} hi', hi, res_boot[t][1])

    # post hoc
    print('\n  post hoc (a) without collapsed nets, (b) median R, (c) uniform kfac Adv without collapsed')
    res_a = {'digits10': ('-0.210', 12), 'planted': ('+0.133', 12), 'global': ('+0.285', 10)}
    res_b = {'digits10': '-0.280', 'planted': '+0.033', 'global': '+0.621'}
    res_c = {'digits10': '-0.909', 'planted': '-0.748', 'global': '-0.697'}
    for t in TASKS:
        thr = (0.1 if t == 'digits10' else 0.5) + 0.10
        A, Rs, Au, Rmed = [], [], [], []
        for c in cfgs[t]:
            ok = P[t][c]['ok']
            Rmed.append(float(np.median([n['R'] for n in ok])))
            keep = [n for n in ok if n['test'] >= thr]
            if keep:
                ss = {n['seed'] for n in keep}
                A.append(np.mean(adv(t, c, seeds=ss)))
                Au.append(np.mean(adv(t, c, alloc='uniform', seeds=ss)))
                Rs.append(np.mean([n['R'] for n in keep]))
        check(f'posthoc a {t}', spear(A, Rs), res_a[t][0])
        check_str(f'posthoc a {t} n', str(len(A)), str(res_a[t][1]))
        check(f'posthoc b {t}', spear([P[t][c]['adv'] for c in cfgs[t]], Rmed), res_b[t])
        check(f'posthoc c {t}', spear(Au, Rs), res_c[t])

    # ---------------------------------------------------------------- HA2, HA3
    for name, cid, ln_key in [('HA2', 'steps8', 'HA2'), ('HA3', 'wd0.03', 'HA3')]:
        print(f'\n== {name} ({cid})')
        lns = [ln for ln in T if T[ln][0][:3] == ['task', 'full test', 'R']]
        ln = lns[0] if name == 'HA2' else lns[1]
        for row in T[ln][1]:
            t = row[0]
            ok = P[t][cid]['ok']
            ci = C.paired_ci(P[t][cid]['d'])
            print(f'  {t}: n={ci["n"]} mean {ci["mean"]:+.4f} lo {ci["lo"]:+.4f} hi {ci["hi"]:+.4f} -> {mark(ci)}')
            check(f'{name} {t} full', np.mean([n['test'] for n in ok]), row[1])
            check(f'{name} {t} R', np.mean([n['R'] for n in ok]), row[2], fmt='.3g')
            check(f'{name} {t} seed greedy', np.mean([K[(t, cid, n['seed'], 0.1, 'seed+kfac-dW', 'greedy')]['test'] for n in ok]), row[3])
            check(f'{name} {t} kfac-W greedy', np.mean([K[(t, cid, n['seed'], 0.1, 'kfac-W', 'greedy')]['test'] for n in ok]), row[4])
            check_ci(f'{name} {t} Adv', ci, row[5])
            check_str(f'{name} {t} mark', mark(ci), row[6].strip('*'))
        print('  max R:', {t: f"{max(n['R'] for n in P[t][cid]['ok']):.2g}" for t in TASKS})

    # ---------------------------------------------------------------- section 4.1 per configuration
    print('\n== Section 4.1 per configuration table')
    ln = [ln for ln in T if T[ln][0][:3] == ['task', 'config', 'sweep']][0]
    seen = set()
    for row in T[ln][1]:
        t, c = row[0], row[1]
        seen.add((t, c))
        ok = P[t][c]['ok']
        ci = C.paired_ci(P[t][c]['d'])
        check_str(f'{t} {c} sweep', SWEEP[c], row[2])
        check_str(f'{t} {c} ok/NaN', f"{len(ok)} / {P[t][c]['nall'] - len(ok)}", row[3])
        check(f'{t} {c} full', np.mean([n['test'] for n in ok]), row[4])
        check(f'{t} {c} R', P[t][c]['R'], row[5], fmt='.3g')
        check(f'{t} {c} erank dW', np.mean([rel(n, 'erank_dW') for n in ok]), row[6])
        check(f'{t} {c} erank W', np.mean([rel(n, 'erank_W') for n in ok]), row[7])
        head = 100 * np.mean([n['test'] - K[(t, c, n['seed'], 0.1, 'kfac-W', 'greedy')]['test'] for n in ok])
        check(f'{t} {c} headroom', head, row[8])
        check_ci(f'{t} {c} Adv', ci, row[9])
        check_str(f'{t} {c} mark', mark(ci), row[10])
    missing = [(t, c) for t in TASKS for c in cfgs[t] if (t, c) not in seen]
    print('  configurations missing from the RESULT table:', missing)

    # prose of 4.1
    print('\n  prose checks of 4.1')
    g = lambda t, c: P[t][c]  # noqa: E731
    check('steps digits10 R 0.25x', g('digits10', 'steps0.25')['R'], '0.063')
    check('steps digits10 R 8x', g('digits10', 'steps8')['R'], '0.068')
    check('planted R 0.25x', g('planted', 'steps0.25')['R'], '0.143')
    check('planted R 8x', g('planted', 'steps8')['R'], '1.91', fmt='.3g')
    check('global R 0.25', g('global', 'steps0.25')['R'], '0.257')
    check('global R 4x', g('global', 'steps4')['R'], '4.04', fmt='.3g')
    for t, c, v in [('planted', 'steps0.25', '0.310'), ('planted', 'steps8', '0.530'), ('global', 'steps0.25', '0.387'),
                    ('global', 'steps4', '0.478'), ('digits10', 'recipe', '0.279'), ('digits10', 'wd0.03', '0.572')]:
        check(f'erank dW {t} {c}', np.mean([rel(n, 'erank_dW') for n in g(t, c)['ok']]), v)
    for t, c, v in [('digits10', 'recipe', '0.570'), ('digits10', 'wd0.03', '0.140')]:
        check(f'erank W {t} {c}', np.mean([rel(n, 'erank_W') for n in g(t, c)['ok']]), v)

    # ---------------------------------------------------------------- 4.2
    print('\n== Section 4.2')
    ln = [ln for ln in T if T[ln][0][:2] == ['task', 'greedy rho 0.05']][0]
    for row in T[ln][1]:
        t = row[0]
        R = [P[t][c]['R'] for c in cfgs[t]]
        vals = [np.mean(adv(t, c, rho=0.05)) for c in cfgs[t]]
        check(f'4.2 {t} g0.05', spear(vals, R), row[1])
        vals = [np.mean(adv(t, c, rho=0.2)) for c in cfgs[t]]
        check(f'4.2 {t} g0.2', spear(vals, R), row[2])
        vals = [np.mean(adv(t, c, alloc='uniform')) for c in cfgs[t]]
        check(f'4.2 {t} kfac uni', spear(vals, R), row[3])
        vals = [np.mean(adv(t, c, alloc='uniform', a='seed+svd-dW', b='svd-W')) for c in cfgs[t]]
        check(f'4.2 {t} svd uni', spear(vals, R), row[4])
    # recipe arm means at rho 0.1
    res_means = {'digits10': ['0.129', '0.854', '0.205', '0.869', '0.660', '0.895'],
                 'planted': ['0.566', '0.678', '0.596', '0.727', '0.878', '0.885'],
                 'global': ['0.734', '0.766', '0.756', '0.770', '0.896', '0.894']}
    arms6 = [('svd-W', 'uniform'), ('seed+svd-dW', 'uniform'), ('kfac-W', 'uniform'), ('seed+kfac-dW', 'uniform'),
             ('kfac-W', 'greedy'), ('seed+kfac-dW', 'greedy')]
    for t in TASKS:
        for (a, al), rv in zip(arms6, res_means[t]):
            check(f'recipe mean {t} {a} {al}', np.mean([K[(t, 'recipe', s, 0.1, a, al)]['test'] for s in range(10)]), rv)
    res_lift = {'digits10': ('+45.4', '+2.6'), 'planted': ('+28.2', '+15.8'), 'global': ('+14.0', '+12.4')}
    for t in TASKS:
        for a, rv in zip(('kfac-W', 'seed+kfac-dW'), res_lift[t]):
            lift = 100 * np.mean([K[(t, 'recipe', s, 0.1, a, 'greedy')]['test'] - K[(t, 'recipe', s, 0.1, a, 'uniform')]['test']
                                  for s in range(10)])
            check(f'greedy lift {t} {a}', lift, rv)
    # summary claim: uniform svd comparison at the recipe +72.4, +11.2, +3.2 and greedy +23.5 +0.7 -0.2
    for t, rv in zip(TASKS, ('+72.4', '+11.2', '+3.2')):
        check(f'summary uniform svd Adv {t}', np.mean(adv(t, 'recipe', alloc='uniform', a='seed+svd-dW', b='svd-W')), rv)
    for t, rv in zip(TASKS, ('+23.5', '+0.7', '-0.2')):
        check(f'summary greedy Adv recipe {t}', np.mean(adv(t, 'recipe')), rv)

    # ---------------------------------------------------------------- 4.3
    print('\n== Section 4.3')
    res43 = {('digits10', 'recipe'): ('0.167', '0.132', '0.323', '0.128'),
             ('planted', 'recipe'): ('0.233', '0.229', '0.357', '0.238'),
             ('global', 'recipe'): ('0.228', '0.229', '0.311', '0.244'),
             ('digits10', 'wd0.03'): ('0.119', '0.118', None, None)}
    for (t, c), vv in res43.items():
        ok = P[t][c]['ok']
        for key, rv in zip(('erank_kW', 'erank_kdW', 'srank_W', 'srank_dW'), vv):
            if rv is not None:
                check(f'4.3 {t} {c} {key}', np.mean([rel(n, key) for n in ok]), rv)
    sr = [np.mean([rel(n, 'srank_dW') for n in P[t][c]['ok']]) for t in TASKS for c in ('wd0.001', 'wd0.01', 'wd0.03')]
    print(f'  srank(dW) under decay: min {min(sr):.3f} max {max(sr):.3f} (RESULT: 0.31-0.42)')

    # ---------------------------------------------------------------- 4.4 crossing
    print('\n== Section 4.4 crossing rho')
    grid = [0.05, 0.1, 0.2, 0.3, 0.4]
    cross = {}
    for t in TASKS:
        for c in cfgs[t]:
            means = [float(np.mean(adv(t, c, rho=r))) for r in grid]
            x = None
            if means[0] <= 0:
                x = '<=0.05'
            else:
                for (r0, m0), (r1, m1) in zip(zip(grid, means), zip(grid[1:], means[1:])):
                    if m0 > 0 >= m1:
                        x = r0 + (r1 - r0) * m0 / (m0 - m1)
                        break
                if x is None:
                    x = '>0.4'
            cross[(t, c)] = (x, means)
            print(f'  {t} {c}: ' + ' / '.join(f'{m:+.1f}' for m in means) + f' -> {x if isinstance(x, str) else round(x, 3)}')
    res44 = {('digits10', 'w256'): '0.092', ('digits10', 'wd0.001'): '0.191', ('digits10', 'lr0.1'): '0.300',
             ('planted', 'steps0.25'): '0.100', ('planted', 'recipe'): '0.187', ('planted', 'steps4'): '0.292',
             ('planted', 'lr0.01'): '0.179', ('planted', 'w32'): '0.234', ('planted', 'w128'): '0.094',
             ('global', 'lr0.01'): '0.051', ('global', 'w256'): '0.059', ('global', 'lr0.3'): '0.071',
             ('global', 'steps8'): '0.165'}
    for k, rv in res44.items():
        x = cross[k][0]
        if isinstance(x, str):
            check_str(f'cross {k}', x, rv)
        else:
            check(f'cross {k}', x, rv)
    no_cross = {'digits10': ['steps0.25', 'recipe', 'steps4', 'steps8', 'lr0.01', 'w32', 'w128'],
                'planted': ['steps8']}
    for t, cl in no_cross.items():
        mine = [c for c in cfgs[t] if cross[(t, c)][0] == '>0.4']
        check_str(f'no crossing {t}', ','.join(sorted(mine)), ','.join(sorted(cl)))
    le = {'digits10': ['wd0.01', 'wd0.03', 'lr0.3'], 'planted': ['wd0.001', 'wd0.01', 'wd0.03', 'lr0.1', 'lr0.3', 'w256']}
    for t, cl in le.items():
        mine = [c for c in cfgs[t] if cross[(t, c)][0] == '<=0.05']
        check_str(f'<=0.05 {t}', ','.join(sorted(mine)), ','.join(sorted(cl)))
    mine = [c for c in cfgs['global'] if cross[('global', c)][0] == '<=0.05']
    check_str('global <=0.05 count', str(len(mine)), '9')
    for r, rv in zip(cross[('planted', 'steps8')][1], ['+6.9', '+2.3', '+0.6', '+0.1', '+0.0']):
        check('planted steps8 Adv grid', r, rv)

    # ---------------------------------------------------------------- 4.5
    print('\n== Section 4.5')
    res45 = {'digits10': ('+0.033', '+0.413'), 'planted': ('-0.214', '+0.341'), 'global': ('-0.302', '-0.011')}
    for t in TASKS:
        a = [P[t][c]['adv'] for c in cfgs[t]]
        ed = [np.mean([rel(n, 'erank_dW') for n in P[t][c]['ok']]) for c in cfgs[t]]
        ew = [np.mean([rel(n, 'erank_W') for n in P[t][c]['ok']]) for c in cfgs[t]]
        check(f'4.5 {t} dW', spear(a, ed), res45[t][0])
        check(f'4.5 {t} W', spear(a, ew), res45[t][1])

    # ---------------------------------------------------------------- section 5 costs
    print('\n== Section 5 costs')
    ln = [ln for ln in T if T[ln][0][:3] == ['task', 'width', 'dense weight values']][0]
    wmap = {32: 'w32', 64: 'recipe', 128: 'w128', 256: 'w256'}
    for row in T[ln][1]:
        t, w = row[0], int(row[1])
        c = wmap[w]
        n = N[(t, c, 0)]
        check_str(f'cost {t} {w} dense', str(n['n_weights']), row[2])
        check_str(f'cost {t} {w} bias', str(n['n_bias']), row[3])
        for j, rho in enumerate((0.05, 0.1, 0.2)):
            b = K[(t, c, 0, rho, 'seed+kfac-dW', 'uniform')]['budget']
            check_str(f'cost {t} {w} budget {rho}', f'{b} ({b / n["n_weights"]:.3f})', row[4 + j])
        lo = [np.mean([K[(t, c, nn['seed'], 0.1, a, 'greedy')]['leftover'] for nn in P[t][c]['ok']])
              for a in ('seed+kfac-dW', 'kfac-W')]
        check_str(f'cost {t} {w} leftover', f'{lo[0]:.1f} / {lo[1]:.1f}', row[7])
    tot_steps = sum(r['steps'] for r in N.values())
    tot_s = sum(r.get('total_s', r['train_s']) for r in N.values())
    ts = sorted(r['t'] for r in rows)
    print(f'  nets {len(N)} steps {tot_steps} CPU-min {tot_s / 60:.2f} first {ts[0]} last {ts[-1]}')
    check_str('total steps', str(tot_steps), '2225000')
    check('cpu minutes', tot_s / 60, '27.2')

    # ---------------------------------------------------------------- section 6
    print('\n== Section 6 divergences / collapses')
    dv = sorted(k for k, r in N.items() if r['diverged'])
    print('  diverged', len(dv), 'with null train loss', sum(N[k].get('train_loss') is None for k in dv))
    lr_ok = all(N[k]['lr'] >= 0.1 for k in dv)
    print('  all diverged at lr >= 0.1:', lr_ok)
    for t in TASKS:
        for c in ORDER:
            d = [k[2] for k in dv if k[0] == t and k[1] == c]
            if d:
                print(f'   {t} {c}: {d}')
    check_str('n diverged', str(len(dv)), '23')
    res_div = {('digits10', 'lr0.1'): [1, 2, 4, 5, 6, 7], ('digits10', 'lr0.3'): [0, 1, 4, 5, 6, 7, 9],
               ('planted', 'lr0.1'): [0], ('planted', 'lr0.3'): [0, 2, 3, 4, 6, 7, 8, 9], ('global', 'lr0.3'): [5]}
    for (t, c), sl in res_div.items():
        check_str(f'diverged {t} {c}', str([k[2] for k in dv if k[0] == t and k[1] == c]), str(sl))
    col = sorted(k for k, r in N.items() if not r['diverged'] and r['test'] < (0.1 if k[0] == 'digits10' else 0.5) + 0.1)
    check_str('n collapsed', str(len(col)), '47')
    res_col = {('digits10', 'lr0.1'): [9], ('digits10', 'lr0.3'): [2, 3, 8], ('planted', 'lr0.1'): [2, 6, 7, 8, 9],
               ('planted', 'lr0.3'): [1, 5], ('planted', 'wd0.03'): [2, 6, 7, 9], ('global', 'steps4'): [4],
               ('global', 'steps8'): list(range(10)), ('global', 'lr0.3'): [0, 1, 2, 3, 4, 6, 7, 8, 9],
               ('global', 'wd0.01'): [0, 8], ('global', 'wd0.03'): list(range(10))}
    for (t, c), sl in res_col.items():
        check_str(f'collapsed {t} {c}', str([k[2] for k in col if k[0] == t and k[1] == c]), str(sl))
    listed = {(t, c, s) for (t, c), sl in res_col.items() for s in sl}
    print('  collapsed nets not listed in the RESULT:', sorted(set(col) - listed))
    # global steps8 / wd0.03 R
    print('  global steps8 R per seed:', [f"{N[('global', 'steps8', s)]['R']:.3g}" for s in range(10)])
    print('  global steps8 full test per seed:', [round(N[('global', 'steps8', s)]['test'], 4) for s in range(10)])
    print('  global steps4 full test per seed:', [round(N[('global', 'steps4', s)]['test'], 4) for s in range(10)])
    print('  planted wd0.03 full test per seed:', [round(N[('planted', 'wd0.03', s)]['test'], 4) for s in range(10)])

    # ---------------------------------------------------------------- figure data
    print('\n== figure csv')
    import csv
    with open(os.path.join(PG, 'figures', 'e7a_adv_vs_R.csv')) as f:
        rd = list(csv.DictReader(f))
    bad = 0
    for r in rd:
        p = P[r['task']][r['config']]
        if abs(float(r['R_mean']) - p['R']) > 1e-6 * max(1, abs(p['R'])) or abs(float(r['adv_rho0.1_mean_points']) - p['adv']) > 1e-4:
            bad += 1
            print('  csv mismatch', r)
    print(f'  csv rows {len(rd)}, mismatches {bad}')

    # ---------------------------------------------------------------- per-sweep Spearman (reviewer, descriptive)
    print('\n== Reviewer extra (descriptive): Spearman(Adv, R) within each sweep (recipe included in each), n = 4')
    for t in TASKS:
        out = []
        for sw in ('steps', 'lr', 'wd', 'width'):
            cs = [c for c in cfgs[t] if SWEEP[c] in (sw, 'all four')]
            out.append(f'{sw} {spear([P[t][c]["adv"] for c in cs], [P[t][c]["R"] for c in cs]):+.2f}')
        print(f'  {t}: ' + ', '.join(out))
    print('\n== Reviewer extra: HA1 Spearman leaving one sweep out (recipe kept)')
    for t in TASKS:
        out = []
        for sw in ('steps', 'lr', 'wd', 'width'):
            cs = [c for c in cfgs[t] if SWEEP[c] != sw]
            out.append(f'no {sw}: {spear([P[t][c]["adv"] for c in cs], [P[t][c]["R"] for c in cs]):+.3f} (n={len(cs)})')
        print(f'  {t}: ' + '; '.join(out))
    print('\n== Reviewer extra: HA1 with the recipe entered once per sweep (16 points)')
    for t in TASKS:
        cs = cfgs[t] + ['recipe'] * 3
        print(f'  {t}: {spear([P[t][c]["adv"] for c in cs], [P[t][c]["R"] for c in cs]):+.3f}')
    print('\n== Reviewer extra: HA1 with diverged seeds entered as Adv 0 (both arms at chance), R = +inf rank')
    for t in TASKS:
        a, R = [], []
        for c in cfgs[t]:
            d = P[t][c]['d'] + [0.0] * (P[t][c]['nall'] - len(P[t][c]['ok']))
            a.append(np.mean(d))
            R.append(P[t][c]['R'] if len(P[t][c]['ok']) == P[t][c]['nall'] else 1e300)
        print(f'  {t}: {spear(a, R):+.3f}')

    print(f'\nSUMMARY: OK {STATS["OK"]}, ROUND {STATS["ROUND"]}, MISMATCH {STATS["MISMATCH"]}')
    for m in MISM:
        print('  ', m)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
