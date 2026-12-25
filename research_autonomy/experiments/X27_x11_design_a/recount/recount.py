"""X27 blind recount: e, controls and marks from rows.jsonl.

Written from RULES.md sections 3, 4 and 5 alone (not from x27.py).
Readings of the rules are in NOTES.md (this folder).
Usage: python -I recount.py ../rows.jsonl > recount.out.txt
"""
import json
import math

import numpy as np

KILL = .11
E_REAL = .26
E_PLANT = .5
RATIO = 1.1
NULL_TOL = .05
T_A = .90825
W_OR = 1424.53
BREAK_EVEN = .123
GRID = (2.5e-4, 1e-3, 4e-3)
GROUPINGS = ('coupling', 'random', 'similar')
BEDS = ('real', 'planted')
POINTS = (0.2, 0.5)
SEEDS = {'real': (1, 2, 3), 'planted': (201, 202, 203)}
VOID_RATES = (2.5e-4, 5e-4, 1e-3)
TAUS = (30, 100, 300)
YARDS = ('dev', 'probe')
YCOL = {'dev': 1, 'probe': 3}
ARMKEY = {'dev': 'dev_loss', 'probe': 'probe_loss'}
EPOS = {'real': E_REAL, 'planted': E_PLANT}

TRUE, FALSE, UNTOLD = 'true', 'false', 'cannot be told'
EXACT, LB, UNK = 'exact', 'lower bound', 'unknown'


def fmt(v):
    x, kind = v
    s = '%+.4f' % x
    if kind == LB:
        s = '>=' + s
    elif kind == UNK:
        s = '?' + s
    return s


def running_mean5(y):
    """Centred running mean over 5 scorings, defined only where all 5 exist."""
    y = np.asarray(y, dtype=np.float64)
    m = np.full(len(y), np.inf)
    for i in range(2, len(y) - 2):
        m[i] = (y[i - 2] + y[i - 1] + y[i] + y[i + 1] + y[i + 2]) / 5.0
    m[np.isnan(m)] = np.inf
    return m


def cut_index(y):
    return int(np.argmin(running_mean5(y)))  # first index if tied


def pava_nonincreasing(y):
    blocks = []  # [sum, count]
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    out = []
    for s, c in blocks:
        out.extend([s / c] * c)
    return np.array(out)


def n_star(ns, fit, L):
    """Returns (n*, kind, note)."""
    if L is None or not isinstance(L, (int, float)) or not math.isfinite(L):
        return 0.0, EXACT, 'loss not a number'
    if L >= fit[0]:
        return 0.0, EXACT, 'at or above the fit at n=0'
    if L < fit[-1]:
        return float(ns[-1]), LB, 'censored at n_cut'
    for j in range(1, len(fit)):
        if fit[j] <= L:
            f0, f1 = fit[j - 1], fit[j]
            return float(ns[j - 1] + (f0 - L) / (f0 - f1) * (ns[j] - ns[j - 1])), EXACT, ''
    raise RuntimeError('no crossing found')


def e_of(n, C, common):
    return (n - common - 4 * C) / (32 * C)


def median_b(vals):
    """Median of values with status; exact iff unchanged when every lower bound goes to +inf."""
    if any(k == UNK for _, k in vals):
        xs = sorted(x for x, _ in vals)
        return xs[len(xs) // 2], UNK
    xs = sorted(x for x, _ in vals)
    m = xs[len(xs) // 2]
    raised = sorted(math.inf if k == LB else x for x, k in vals)
    exact = raised[len(raised) // 2] == m
    # the written form of RULES: middle exact and no lower bound below it
    srt = sorted(vals, key=lambda v: (v[0], v[1] == LB))
    mid = srt[len(srt) // 2]
    written = mid[1] == EXACT and not any(k == LB and x < mid[0] for x, k in vals)
    if written != exact and len(set(xs)) == len(xs):
        print('WARNING: median forms disagree on', vals)
    return m, (EXACT if exact else LB)


def ge(v, t):
    x, k = v
    if k == UNK:
        return UNTOLD
    if x >= t:
        return TRUE
    if k == EXACT:
        return FALSE
    return UNTOLD


def any_ge(vs, t):
    r = [ge(v, t) for v in vs]
    if TRUE in r:
        return TRUE
    if all(a == FALSE for a in r):
        return FALSE
    return UNTOLD


def coupling_cmp(c, r):
    if c[1] == UNK or r[1] == UNK:
        return UNTOLD
    thr = RATIO * max(r[0], 0.0)
    if c[0] >= thr and r[1] == EXACT:
        return TRUE
    if c[1] == EXACT and c[0] < thr:
        return FALSE
    return UNTOLD


def null_cmp(v):
    x, k = v
    if k == UNK:
        return UNTOLD
    if k == EXACT:
        return TRUE if abs(x) <= NULL_TOL else FALSE
    if x > NULL_TOL:
        return FALSE
    return UNTOLD


def marks(estar, readable, pc1_pass, pc2_pass, null_pass):
    """estar[(point, grouping)] = (x, kind) on the real bed's marked yardstick."""
    best = {p: any_ge([estar[(p, g)] for g in GROUPINGS], KILL) for p in readable}
    cc = {p: coupling_cmp(estar[(p, 'coupling')], estar[(p, 'random')]) for p in readable}
    ck = {p: ge(estar[(p, 'coupling')], KILL) for p in readable}
    if not pc1_pass or not null_pass:
        m1 = 'UNCLEAR'
    elif not readable:
        m1 = 'UNCLEAR'
    elif any(best[p] == TRUE for p in readable):
        m1 = 'WORKS'
    elif len(readable) == 2 and all(best[p] == FALSE for p in readable):
        m1 = 'FAILS'
    else:
        m1 = 'UNCLEAR'
    if m1 == 'FAILS':
        m2 = 'FAILS'
    elif not pc2_pass or m1 == 'UNCLEAR':
        m2 = 'UNCLEAR'
    elif len(readable) == 2 and all(cc[p] == FALSE for p in readable):
        m2 = 'FAILS'
    elif any(cc[p] == TRUE and ck[p] == TRUE for p in readable):
        m2 = 'WORKS'
    else:
        m2 = 'UNCLEAR'
    return m1, m2, best, cc, ck


def main(argc: int, *argv: str) -> int:
    path = argv[1] if argc > 1 else 'rows.jsonl'
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    print('X27 blind recount of', path, '(%d rows)' % len(rows))
    print()

    # ---------------- completeness ----------------
    by = {}
    for r in rows:
        by.setdefault(r['kind'], []).append(r)
    problems = []
    want = {'start': 1, 'check': 1, 'void': 9, 'save': 12, 'reference': 12, 'groups': 36, 'arm': 114, 'end': 1}
    for k, n in want.items():
        got = len(by.get(k, []))
        if got != n:
            problems.append('%s rows: %d, want %d' % (k, got, n))
    keyf = {
        'void': lambda r: (r['seed'], r['rate']),
        'save': lambda r: (r['bed'], r['seed'], r['point']),
        'reference': lambda r: (r['bed'], r['seed'], r['point']),
        'groups': lambda r: (r['bed'], r['seed'], r['point'], r['grouping']),
        'arm': lambda r: (r['bed'], r['seed'], r['point'], r['grouping'], r['rate']),
    }
    idx = {}
    for k, f in keyf.items():
        d = {}
        for r in by.get(k, []):
            kk = f(r)
            if kk in d:
                problems.append('duplicate %s %s' % (k, kk))
            d[kk] = r
        idx[k] = d
    want_void = {(s, rt) for s in (1, 2, 3) for rt in VOID_RATES}
    if set(idx['void']) != want_void:
        problems.append('void items differ from 3 seeds x 3 rates')
    want_sp = {(b, s, p) for b in BEDS for s in SEEDS[b] for p in POINTS}
    for k in ('save', 'reference'):
        if set(idx[k]) != want_sp:
            problems.append('%s items differ from the 12 save points' % k)
    if set(idx['groups']) != {(b, s, p, g) for (b, s, p) in want_sp for g in GROUPINGS}:
        problems.append('groups items differ')
    want_arm = {(b, s, p, g, rt) for (b, s, p) in want_sp for g in GROUPINGS for rt in GRID}
    want_arm |= {('real', s, p, 'random', 0.0) for s in SEEDS['real'] for p in POINTS}
    if set(idx['arm']) != want_arm:
        problems.append('arm items differ from the 114 expected')
    chk = by.get('check', [{}])[0]
    if chk.get('passed') is not True:
        problems.append('self-checks did not pass')
    print('Self-checks:', {k: v for k, v in chk.items() if k != 'kind'})
    Cs = {r['C'] for r in by.get('arm', [])}
    commons = {r['common'] for r in by.get('arm', [])}
    print('C values in arm rows:', sorted(Cs), ' common values:', sorted(commons))
    if len(Cs) != 1 or len(commons) != 1:
        problems.append('C or common not unique across arms')
    st = by.get('start', [{}])[0]
    print('Start row: when', st.get('when'), ' gpu', st.get('gpu'), ' dry', st.get('dry'))
    print('End row:', by.get('end', [{}])[0].get('when'))
    if problems:
        print('INCOMPLETE:')
        for p in problems:
            print('  -', p)
        print('No marks are given.')
        return 0
    print('Completeness: COMPLETE (9 void, 12 save, 12 reference, 36 groups, 114 arms, end row, self-checks passed)')
    print()
    C = Cs.pop()
    common = commons.pop()
    pos = {b: common + 4 * C + EPOS[b] * 32 * C for b in BEDS}
    print('C = %d, common = %d, 32C = %d, common+4C = %d' % (C, common, 32 * C, common + 4 * C))
    print('Readability positions: real (e=.26) n >= %.2f ; planted (e=.5) n >= %.2f' % (pos['real'], pos['planted']))
    print('Null-arm e if n* = 0: %.4f' % e_of(0, C, common))
    print()

    # ---------------- references: cut and fit ----------------
    ref = {}
    print('=== References: n_cut per seed (steps), lowest smoothed loss, fitted loss at n_cut ===')
    for b in BEDS:
        for p in POINTS:
            for s in SEEDS[b]:
                r = idx['reference'][(b, s, p)]
                cv = np.array(r['curve'], dtype=np.float64)
                ns = cv[:, 0]
                d = {'ns': ns, 'acc': cv[:, 2]}
                nnan = int(np.isnan(cv[:, 1:]).sum())
                if nnan:
                    print('  NOTE: %d NaN values in reference %s %s %s' % (nnan, b, s, p))
                sv = idx['save'][(b, s, p)]
                if abs(cv[0, 1] - sv['dev_loss']) > 1e-6:
                    print('  NOTE: reference start dev loss %.6f differs from save row %.6f' % (cv[0, 1], sv['dev_loss']))
                for y in YARDS:
                    vals = cv[:, YCOL[y]]
                    c = cut_index(vals)
                    fit = pava_nonincreasing(vals[:c + 1])
                    d[y] = {'cut': c, 'ncut': float(ns[c]), 'ns': ns[:c + 1], 'fit': fit,
                            'raw_min': float(np.nanmin(vals)), 'raw_min_n': float(ns[int(np.nanargmin(vals))])}
                ref[(b, s, p)] = d
                print('  %-7s point %.1f seed %3d: dev n_cut %5d (fit %.4f, start %.4f, raw min %.4f at %d)  probe n_cut %5d (fit %.4f, start %.4f)  len %d, last n %d' % (
                    b, p, s, d['dev']['ncut'], d['dev']['fit'][-1], d['dev']['fit'][0], d['dev']['raw_min'], d['dev']['raw_min_n'],
                    d['probe']['ncut'], d['probe']['fit'][-1], d['probe']['fit'][0], len(ns), ns[-1]))
    print()

    # ---------------- readability ----------------
    readable = {}
    marked = {}
    print('=== Readability (n_cut >= position on all 3 seeds) and the marked yardstick ===')
    for b in BEDS:
        for p in POINTS:
            for y in YARDS:
                readable[(b, p, y)] = all(ref[(b, s, p)][y]['ncut'] >= pos[b] for s in SEEDS[b])
            if readable[(b, p, 'dev')]:
                marked[(b, p)] = 'dev'
            elif readable[(b, p, 'probe')]:
                marked[(b, p)] = 'probe'
            else:
                marked[(b, p)] = None
            print('  %-7s point %.1f: dev readable %-5s (cuts %s)  probe readable %-5s (cuts %s)  -> marked: %s' % (
                b, p, readable[(b, p, 'dev')], [int(ref[(b, s, p)]['dev']['ncut']) for s in SEEDS[b]],
                readable[(b, p, 'probe')], [int(ref[(b, s, p)]['probe']['ncut']) for s in SEEDS[b]],
                {'dev': 'dev-A loss', 'probe': 'probe loss', None: 'UNREADABLE'}[marked[(b, p)]]))
    print()

    # ---------------- e per arm ----------------
    E = {}  # (bed, point, grouping, rate, yard) -> list of (x, kind) per seed, and notes
    notes = []
    for (b, s, p, g, rt), r in sorted(idx['arm'].items(), key=lambda kv: str(kv[0])):
        for y in YARDS:
            f = ref[(b, s, p)][y]
            L = r[ARMKEY[y]]
            n, kind, note = n_star(f['ns'], f['fit'], L)
            ev = e_of(n, r['C'], r['common'])
            E.setdefault((b, p, g, rt, y), {})[s] = (ev, kind, n, note)
            if note == 'loss not a number':
                notes.append('arm %s seed %s point %s %s rate %g: %s loss not a number' % (b, s, p, g, rt, y))
    rates_of = {('real', 'random'): GRID, }

    def cell(b, p, g, rt, y):
        per = [E[(b, p, g, rt, y)][s] for s in SEEDS[b]]
        med = median_b([(x, k) for x, k, _, _ in per])
        return med, per

    # ---------------- best rate per grouping ----------------
    best = {}  # (bed, point, grouping, yard) -> (rate, med, per)
    for b in BEDS:
        for p in POINTS:
            for y in YARDS:
                for g in GROUPINGS:
                    cand = None
                    for rt in GRID:
                        med, per = cell(b, p, g, rt, y)
                        if cand is None or med[0] > cand[1][0]:
                            cand = (rt, med, per)
                    best[(b, p, g, y)] = cand

    print('=== All cells: per-seed e and median, marked yardstick (dev-A loss e beside) ===')
    for b in BEDS:
        for p in POINTS:
            y = marked[(b, p)] or 'dev'
            print('-- %s bed, point %.1f, marked yardstick: %s%s' % (
                b, p, {'dev': 'dev-A loss', 'probe': 'probe loss'}[y], '' if marked[(b, p)] else ' (POINT UNREADABLE; dev-A shown)'))
            for g in GROUPINGS:
                rates = GRID + ((0.0,) if (b == 'real' and g == 'random') else ())
                for rt in rates:
                    med, per = cell(b, p, g, rt, y)
                    medd, perd = cell(b, p, g, rt, 'dev')
                    rows_ = [idx['arm'][(b, s, p, g, rt)] for s in SEEDS[b]]
                    tag = ' <- best' if (rt == best[(b, p, g, y)][0]) else ''
                    if rt == 0.0:
                        tag = ' <- NULL arm'
                    print('   %-8s rate %-7g e* %-10s per seed [%s]  | dev-A e* %-10s%s [%s]  | alpha=1 %s  dev acc %s%s' % (
                        g, rt, fmt(med), ', '.join(fmt((x, k)) for x, k, _, _ in per),
                        fmt(medd), '' if readable[(b, p, 'dev')] else ' (dev not readable)',
                        ', '.join(fmt((x, k)) for x, k, _, _ in perd),
                        [rr['alpha_ones'] for rr in rows_], [rr['dev_acc'] for rr in rows_], tag))
            print()
    for n_ in notes:
        print('NOTE:', n_)
    worse = [(k, s) for k, d in E.items() for s, v in d.items() if v[3] == 'at or above the fit at n=0']
    print('Arm-seeds at or above the reference start (n* = 0), by (bed, point, grouping, rate, yard): %d' % len(worse))
    for k, s in worse:
        print('   ', k, 'seed', s)
    print()

    # ---------------- best per grouping on the marked yardstick ----------------
    estar = {}
    print('=== Best rate per grouping on the marked yardstick: e* (median of 3 seeds) ===')
    for b in BEDS:
        for p in POINTS:
            y = marked[(b, p)]
            for g in GROUPINGS:
                yy = y or 'dev'
                rt, med, per = best[(b, p, g, yy)]
                estar[(b, p, g)] = med
                edge = ' (at the edge of the grid)' if rt in (GRID[0], GRID[-1]) else ''
                dev_b = best[(b, p, g, 'dev')]
                print('  %-7s %.1f %-8s yard %-5s best rate %-7g%s e* %s (%s)  per seed [%s]  n* [%s]  e*>=.26: %s | dev-A best rate %g e* %s%s' % (
                    b, p, g, y or 'NONE', rt, edge, fmt(med), med[1], ', '.join(fmt((x, k)) for x, k, _, _ in per),
                    ', '.join('%.1f' % n for _, _, n, _ in per), ge(med, .26),
                    dev_b[0], fmt(dev_b[1]), '' if readable[(b, p, 'dev')] else ' (dev not readable)'))
    print()

    # ---------------- groups ----------------
    print('=== Grouping work (u) and share of found groups equal to true groups (planted) ===')
    for b in BEDS:
        for p in POINTS:
            for g in GROUPINGS:
                gs = [idx['groups'][(b, s, p, g)] for s in SEEDS[b]]
                print('  %-7s %.1f %-8s work_u %s  recovered %s' % (b, p, g, [round(x['work_u'], 3) for x in gs], [x['recovered'] for x in gs]))
    print()

    # ---------------- null control ----------------
    readable_real = [p for p in POINTS if marked[('real', p)] is not None]
    null = {}
    print('=== Null control (real bed, random, rate 0), |median e| <= .05 at each readable point ===')
    null_pass = True
    for p in POINTS:
        y = marked[('real', p)]
        if y is None:
            print('  point %.1f: unreadable, not used' % p)
            continue
        med, per = cell('real', p, 'random', 0.0, y)
        xs = [x for x, _, _, _ in per]
        spread = max(xs) - min(xs)
        res = null_cmp(med)
        null[p] = {'med': med, 'per': per, 'spread': spread, 'res': res}
        if res == FALSE:
            null_pass = False
        print('  point %.1f (%s): median e %s, per seed [%s], spread (max-min) %.4f -> %s' % (
            p, y, fmt(med), ', '.join(fmt((x, k)) for x, k, _, _ in per), spread, res))
    if not readable_real:
        print('  null control vacuous: no real point readable')
    print('  NULL CONTROL:', 'passes' if null_pass else 'FAILS')
    print()

    # ---------------- PC1 and PC2 ----------------
    print('=== Planted bed controls ===')
    pc1 = {}
    pc2 = {}
    for p in POINTS:
        if marked[('planted', p)] is None:
            pc1[p] = 'unreadable'
            pc2[p] = 'unreadable'
        else:
            pc1[p] = any_ge([estar[('planted', p, 'coupling')], estar[('planted', p, 'similar')]], E_PLANT)
            pc2[p] = coupling_cmp(estar[('planted', p, 'coupling')], estar[('planted', p, 'random')])
        print('  point %.1f: coupling %s, similar %s, random %s ; PC1 (max(coupling, similar) >= .5): %s ; PC2 (coupling >= 1.1 max(random, 0)): %s' % (
            p, fmt(estar[('planted', p, 'coupling')]), fmt(estar[('planted', p, 'similar')]), fmt(estar[('planted', p, 'random')]), pc1[p], pc2[p]))
    pc1_pass = all(pc1[p] == TRUE for p in POINTS)
    pc2_pass = all(pc2[p] == TRUE for p in POINTS)
    pc1_fail_alt = any(pc1[p] in (FALSE, 'unreadable') for p in POINTS)
    pc2_fail_alt = any(pc2[p] in (FALSE, 'unreadable') for p in POINTS)
    print('  PC1:', 'passes' if pc1_pass else 'does not pass', '| literal alternative (untold not failed):', 'fails' if pc1_fail_alt else 'not failed')
    print('  PC2:', 'passes' if pc2_pass else 'does not pass', '| literal alternative (untold not failed):', 'fails' if pc2_fail_alt else 'not failed')
    print()

    # ---------------- void check ----------------
    print('=== Void check: 392-wide net alone, hits (two scorings in a row >= T_A = %.5f, u <= W_OR = %.2f) ===' % (T_A, W_OR))
    void_any = False
    hits = {}
    held_med = {}
    for rt in VOID_RATES:
        for ti, tau in enumerate(TAUS):
            hs = []
            firsts = []
            helds = []
            for s in (1, 2, 3):
                r = idx['void'][(s, rt)]
                cv = np.array(r['curve'], dtype=np.float64)
                keep = cv[:, 0] <= W_OR + 1e-9
                u = cv[keep, 0]
                a = cv[keep, 1 + ti]
                first = None
                held = -1.0
                for i in range(len(a) - 1):
                    lvl = min(a[i], a[i + 1])
                    held = max(held, lvl)
                    if first is None and a[i] >= T_A and a[i + 1] >= T_A:
                        first = float(u[i])
                hs.append(first is not None)
                firsts.append(first)
                helds.append(held)
            hits[(rt, tau)] = sum(hs)
            held_med[(rt, tau)] = float(np.median(helds))
            if sum(hs) >= 2:
                void_any = True
            print('  rate %-7g tau %3d: hits %d/3  first-hit u %s  best level held 2-in-a-row per seed %s (median %.4f)' % (
                rt, tau, sum(hs), ['%.1f' % f if f is not None else '-' for f in firsts], ['%.4f' % h for h in helds], held_med[(rt, tau)]))
    for tau in TAUS:
        br = None
        for rt in VOID_RATES:
            if br is None or held_med[(rt, tau)] > held_med[(br, tau)]:
                br = rt
        print('  tau %3d: best rate by median held level %g%s' % (tau, br, ' (TOP EDGE 1e-3)' if br == VOID_RATES[-1] else ''))
    vr = idx['void'][(1, VOID_RATES[0])]
    print('  void rows: steps %s, last u %.4f, scorings %d' % (vr['steps'], vr['curve'][-1][0], len(vr['curve'])))
    print('  VOID:', 'YES' if void_any else 'no')
    print()

    # ---------------- marks ----------------
    est_real = {(p, g): estar[('real', p, g)] for p in POINTS for g in GROUPINGS}
    m1, m2, bestcmp, cc, ck = marks(est_real, readable_real, pc1_pass, pc2_pass, null_pass)
    m1a, m2a, _, _, _ = marks(est_real, readable_real, not pc1_fail_alt, not pc2_fail_alt, null_pass)
    print('=== Marks ===')
    for p in POINTS:
        if p in readable_real:
            vals = [est_real[(p, g)] for g in GROUPINGS]
            print('  real point %.1f (%s): best of three e* %s -> ">= .11": %s ; coupling >= 1.1 max(random,0): %s ; coupling >= .11: %s' % (
                p, marked[('real', p)], fmt(max(vals, key=lambda v: v[0])), bestcmp[p], cc[p], ck[p]))
        else:
            print('  real point %.1f: unreadable' % p)
    print('  MARK 1:', m1)
    print('  MARK 2:', m2)
    if (m1a, m2a) != (m1, m2):
        print('  (literal alternative reading of the planted controls gives Mark 1 %s, Mark 2 %s)' % (m1a, m2a))
    else:
        print('  (literal alternative reading of the planted controls gives the same marks)')
    print()

    # ---------------- best cell details and qualifiers ----------------
    print('=== Best cell per real point (the design\'s e*) ===')
    quals = []
    for p in readable_real:
        y = marked[('real', p)]
        g = max(GROUPINGS, key=lambda gg: (est_real[(p, gg)][0], -GROUPINGS.index(gg)))
        rt, med, per = best[('real', p, g, y)]
        rows_ = [idx['arm'][('real', s, p, g, rt)] for s in SEEDS['real']]
        refacc = [float(np.interp(n, ref[('real', s, p)]['ns'], ref[('real', s, p)]['acc'])) for s, (_, _, n, _) in zip(SEEDS['real'], per)]
        print('  point %.1f (%s): %s rate %g e* %s per seed [%s] n* [%s]' % (
            p, y, g, rt, fmt(med), ', '.join(fmt((x, k)) for x, k, _, _ in per), ', '.join('%.1f' % n for _, _, n, _ in per)))
        print('    arm dev-A acc %s vs reference dev-A acc at n* %s' % ([rr['dev_acc'] for rr in rows_], ['%.4f' % a for a in refacc]))
        if p in null:
            below = [s for s, (x, k, _, _) in zip(SEEDS['real'], per) if k == EXACT and x < KILL]
            margin = med[0] - KILL
            noise = bool(below) or (margin < null[p]['spread'])
            print('    seeds exactly below .11: %s ; margin above .11 %.4f vs null spread %.4f -> at the noise level: %s ; saves no work (.11 <= e* < .123): %s ; e* >= .26: %s' % (
                below, margin, null[p]['spread'], noise, KILL <= med[0] < BREAK_EVEN, ge(med, .26)))
            if bestcmp.get(p) == TRUE:
                quals.append((p, noise, KILL <= med[0] < BREAK_EVEN))
    print()

    # ---------------- null correction ----------------
    print('=== Null correction (e minus the same seed\'s null e), real bed, chosen cells ===')
    est_corr = {}
    for p in POINTS:
        y = marked[('real', p)]
        if y is None:
            for g in GROUPINGS:
                est_corr[(p, g)] = est_real[(p, g)]
            continue
        nper = E[('real', p, 'random', 0.0, y)]
        for g in GROUPINGS:
            rt = best[('real', p, g, y)][0]
            per = E[('real', p, g, rt, y)]
            vals = []
            for s in SEEDS['real']:
                x, k, _, _ = per[s]
                nx, nk, _, _ = nper[s]
                kind = UNK if nk != EXACT else k
                vals.append((x - nx, kind))
            med = median_b(vals)
            est_corr[(p, g)] = med
            print('  point %.1f %-8s rate %-7g corrected e* %s per seed [%s]' % (p, g, rt, fmt(med), ', '.join(fmt(v) for v in vals)))
    c1, c2, _, _, _ = marks(est_corr, readable_real, pc1_pass, pc2_pass, null_pass)
    print('  marks under the correction: Mark 1 %s, Mark 2 %s ->%s' % (
        c1, c2, ' no flip' if (c1, c2) == (m1, m2) else ' FLIP: ' + ', '.join(
            n for n, a, bb in (('Mark 1', m1, c1), ('Mark 2', m2, c2)) if a != bb)))
    print()

    # ---------------- verdict ----------------
    words = 'Mark 1 %s, Mark 2 %s' % (m1, m2)
    if m1 == 'WORKS' and quals:
        q = []
        if all(n for _, n, _ in quals):
            q.append('at the noise level')
        if all(sw for _, _, sw in quals):
            q.append('saves no work in this build')
        if q:
            words += ' (Mark 1 WORKS ' + ' and '.join(q) + ')'
        words += '; WORKS qualifiers per point: ' + '; '.join('point %.1f noise %s saves-no-work %s' % (p, n, sw) for p, n, sw in quals)
    if void_any:
        verdict = 'VOID: the narrow net alone reaches the target; Design A cannot be judged on this bed. ' + words
    else:
        verdict = words
    print('=== VERDICT ===')
    print(' ', verdict)
    print()
    print('SUMMARY: complete=yes; marked yardsticks %s; null %s; PC1 %s; PC2 %s; void %s; Mark 1 %s; Mark 2 %s' % (
        {('%s %.1f' % k): v for k, v in marked.items()}, 'passes' if null_pass else 'FAILS',
        'passes' if pc1_pass else 'does not pass', 'passes' if pc2_pass else 'does not pass',
        'YES' if void_any else 'no', m1, m2))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
