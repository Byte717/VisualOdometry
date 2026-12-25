"""Review T4ab round 1: recompute every number of RESULT_T4ab.md from the JSONL records, independently of
code/t4ab_analyze.py (only common.paired_ci is shared, as the SPEC prescribes it).

For each table I build the markdown rows in the RESULT's own format and check whether each row occurs verbatim in
RESULT_T4ab.md. Rows that do not occur are printed as MISMATCH with my value, so they can be inspected by hand.
Text numbers are printed with labels and compared by hand in REVIEW.md.

Usage (from this folder): recompute.py   (prints to stdout; save as logs/recompute.log)
"""
import json
import os
import re
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # backward_threading/
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code'))
import common as C  # noqa: E402  (frozen; only paired_ci is used)

ARCHS = ['mlp64', 'res64']
TASKS = ['planted', 'global', 'digits2', 'digits10']
VARS = ['rep', 'add']
TS = [2, 3, 4, 8]
ETAS = [1.0, 0.5, 0.25, 0.1]
TUNE = [100, 101, 102]
FINAL = list(range(10))
PAIRS = [(i, j) for i in range(2, 6) for j in range(i + 1, 6)]
ORDER = [(v, p) for v in VARS for p in PAIRS]
METHODS = [('damped', e) for e in ETAS] + [('avg', None), ('noise', None)]

RESULT = open(os.path.join(ROOT, 'RESULT_T4ab.md')).read()
N_CHECK = 0
N_MISS = 0
MISSES = []


def read(name):
    with open(os.path.join(RES, f'{name}.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def ci(d):
    return C.paired_ci(list(d))


def mk(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def hurts(c):
    return c['mean'] >= 0.5 and c['lo'] > 0


def f(c):
    return f"{c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['n']}"


def check(line, tag=''):
    """Count a table row as checked; record a mismatch if it is not verbatim in the RESULT."""
    global N_CHECK, N_MISS
    n_num = len(re.findall(r'[-+]?\d+\.?\d*', line))
    N_CHECK += n_num
    if line in RESULT:
        print('  ok   ', line)
        return True
    N_MISS += 1
    MISSES.append((tag, line))
    print('  MISS ', line)
    return False


def say(*a):
    print(*a)


def mname(m, e):
    return f'eta={e:g}' if m == 'damped' else m


def cname(v, i, j, T):
    return f'{v} ({i},{j}) T={T}'


# ============================================================================ T4a
def t4a():
    rows = read('t4ab_zs')
    cells, base = {}, {}
    nerr = 0
    for r in rows:
        if r.get('kind') == 'error' or 'error' in r:
            nerr += 1
            continue
        if r['kind'] == 'base':
            base[(r['arch'], r['task'], r['seed'])] = r
        else:
            k = (r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'], r['method'], r['eta'])
            assert k not in cells
            cells[k] = r
    say('=' * 30, 'T4a records')
    say(f'rows {len(rows)}, cells {len(cells)}, base {len(base)}, errors {nerr}')
    exp = {(a, t, s, v, p[0], p[1], T, m, e) for a in ARCHS for t in TASKS for s in TUNE + FINAL
           for v, p in ORDER for T in TS for m, e in METHODS}
    say(f'expected cell keys {len(exp)}; present {len(exp & set(cells))}; extra {len(set(cells) - exp)}')
    say(f'cells with diverged flag: {sum(r["diverged"] for r in cells.values())}; '
        f'non-finite val: {sum(not r["finite_val"] for r in cells.values())}; '
        f'non-finite test: {sum(not r.get("finite_test", True) for r in cells.values())}')

    # --- base check against t1_base.jsonl, independently
    t1b = read('t1_base')
    picks = {(r['arch'], r['task']): (r['lr'], r['steps']) for r in t1b if r.get('kind') == 'pick'}
    okf = okt = nf = nt = 0
    for (a, t, s), b in base.items():
        lr, st = picks[(a, t)]
        assert (b['base_lr'], b['base_steps']) == (lr, st)
        kinds = ('final',) if s in FINAL else ('tune', 'tune-e6a')
        hit = [r for r in t1b if r.get('kind') in kinds and r['arch'] == a and r['task'] == t and r.get('seed') == s
               and r['lr'] == lr and r['steps'] == st]
        assert len(hit) == 1, (a, t, s, len(hit))
        h = hit[0]
        if s in FINAL:
            nf += 1
            okf += int(h['val'] == b['base_val'] and h['test'] == b['base_test'])
        else:
            nt += 1
            okt += int(h['val'] == b['base_val'] and b['base_test'] is None)
    say(f'base vs T1 base rows (my own match): final {okf}/{nf}, tuning (val) {okt}/{nt}')
    # every cell row carries the same base_val / base_test as its base row
    bad = sum(1 for k, r in cells.items() if r['base_val'] != base[k[:3]]['base_val']
              or r['base_test'] != base[k[:3]]['base_test'])
    say(f'cell rows whose base fields differ from the base row: {bad}')
    # test never read on tuning seeds
    say(f'tuning-seed cells with a test value: {sum(1 for k, r in cells.items() if k[2] in TUNE and r["test"] is not None)}; '
        f'tuning-seed znorm_set != val: {sum(1 for k, r in cells.items() if k[2] in TUNE and r["znorm_set"] != "val")}')

    # --- eta = 1 vs t1_zs.jsonl, independently
    t1z = {}
    for r in read('t1_zs'):
        if r.get('variant') in VARS and 'error' not in r:
            t1z[(r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'])] = r
    n = eqv = 0
    for k, r in cells.items():
        if k[2] in FINAL and k[7] == 'damped' and k[8] == 1.0:
            z = t1z[k[:7]]
            n += 1
            eqv += int(r['val'] == z['val'] and r['test'] == z['test'])
    say(f'eta=1 vs t1_zs (my own match, val and test): {eqv}/{n}')
    # also T = 2 avg == eta 0.5 exactly
    same = [cells[(a, t, s, v, p[0], p[1], 2, 'avg', None)]['test'] == cells[(a, t, s, v, p[0], p[1], 2, 'damped', 0.5)]['test']
            for a in ARCHS for t in TASKS for s in FINAL for v, p in ORDER]
    say(f'T=2 avg test == eta=0.5 test: {sum(same)}/{len(same)}')
    # val_correct consistent with val
    badc = sum(1 for r in cells.values() if abs(r['val_correct'] - r['val'] * r['n_val']) > 1e-3)
    say(f'cells whose val_correct != val * n_val: {badc}')
    nval = {(a, t): sorted({base[(a, t, s)]['n_val'] for s in TUNE + FINAL}) for a in ARCHS for t in TASKS}
    say(f'n_val by (arch, task): {nval}')
    ntest = {t: sorted({base[(a, t, s)]['n_test'] for a in ARCHS for s in FINAL}) for t in TASKS}
    say(f'n_test by task: {ntest}')

    # ---------------------------------------------------------------- HT9 (own pick)
    say('\n' + '=' * 30, 'HT9')
    ranked = {}
    for a in ARCHS:
        for t in TASKS:
            cand = []
            for v, p in ORDER:
                for T in TS:
                    for m, e in METHODS:
                        if m == 'noise':
                            continue
                        sc = Fraction(0)
                        for s in TUNE:
                            r = cells[(a, t, s, v, p[0], p[1], T, m, e)]
                            b = base[(a, t, s)]
                            nv = b['n_val']
                            bc = round(b['base_val'] * nv)
                            cc = round(r['val'] * nv)
                            sc += Fraction(cc - bc, nv)
                        sc /= 3
                        ek = e if m == 'damped' else -1.0          # avg after eta = 0.1 (builder's deviation 2)
                        cand.append(((-sc, T, -ek, ORDER.index((v, p))), (v, p, T, m, e), sc))
            cand.sort(key=lambda c: c[0])
            ranked[(a, t)] = cand
            best = cand[0]
            ntied = sum(1 for c in cand if c[2] == best[2])
            v, p, T, m, e = best[1]
            d = [100 * (cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] - base[(a, t, s)]['base_test']) for s in FINAL]
            c = ci(d)
            bt = np.mean([base[(a, t, s)]['base_test'] for s in FINAL])
            pt = np.mean([cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] for s in FINAL])
            check(f'| {a} | {t} | {v} ({p[0]},{p[1]}) T={T} {mname(m, e)} | {100 * float(best[2]):+.3f} | {ntied} of {len(cand)} | '
                  f'{bt:.4f} | {pt:.4f} | {f(c)} | **{mk(c)}** |', 'HT9')
            # sensitivity: alternative tie rule, avg BEFORE every eta
            cand2 = sorted(cand, key=lambda c: (c[0][0], c[0][1], (-2.0 if c[1][3] == 'avg' else c[0][2]), c[0][3]))
            v2, p2, T2, m2, e2 = cand2[0][1]
            if cand2[0][1] != best[1]:
                d2 = [100 * (cells[(a, t, s, v2, p2[0], p2[1], T2, m2, e2)]['test'] - base[(a, t, s)]['base_test']) for s in FINAL]
                say(f'    alt tie rule (avg first) {a} {t}: {v2} {p2} T={T2} {mname(m2, e2)} -> {f(ci(d2))} {mk(ci(d2))}')
            # ties at best: list them
            if ntied > 1:
                say(f'    tied at best: ' + '; '.join(f'{c[1][0]} {c[1][1]} T={c[1][2]} {mname(c[1][3], c[1][4])}'
                                                  for c in cand if c[2] == best[2]))
            # how many candidates within 1 answer per seed on average of the best (near ties)
            nv = base[(a, t, TUNE[0])]['n_val']
            near = sum(1 for c in cand if best[2] - c[2] <= Fraction(1, nv))
            say(f'    candidates within 1/{nv} (one val answer, averaged) of the best: {near}')
    # top-5 sensitivity
    say('top-5 sensitivity:')
    n_fail_top5 = 0
    for a in ARCHS:
        for t in TASKS:
            for rk, (_, (v, p, T, m, e), sc) in enumerate(ranked[(a, t)][:5], 1):
                d = [100 * (cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] - base[(a, t, s)]['base_test']) for s in FINAL]
                c = ci(d)
                n_fail_top5 += int(mk(c) == 'FAILS')
                say(f'| {a} | {t} | {rk} | {v} ({p[0]},{p[1]}) T={T} {mname(m, e)} | {100 * float(sc):+.3f} | {f(c)} | {mk(c)} |')
    say(f'top-5 FAILS: {n_fail_top5}/40')
    # picks' eta and T
    # all-cell test-gain scan (section 4.2 second paragraph)
    npos = 0
    best = None
    ntot = 0
    for a in ARCHS:
        for t in TASKS:
            for v, p in ORDER:
                for T in TS:
                    for m, e in METHODS[:-1]:
                        d = [100 * (cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] - base[(a, t, s)]['base_test']) for s in FINAL]
                        c = ci(d)
                        ntot += 1
                        npos += int(c['mean'] >= 0.5 and c['lo'] > 0)
                        if best is None or c['mean'] > best[0]['mean']:
                            best = (c, a, t, v, p, T, mname(m, e))
    say(f'damped/avg cells with test gain mean>=0.5 and CI lo>0: {npos}/{ntot}; largest: {f(best[0])} {best[1:]}')

    # ---------------------------------------------------------------- per-cell
    pc = {}
    for a in ARCHS:
        for t in TASKS:
            for v, p in ORDER:
                for T in TS:
                    rec = {}
                    for m, e in METHODS:
                        acc = [cells[(a, t, s, v, p[0], p[1], T, m, e)]['test'] for s in FINAL]
                        drop = ci([100 * (base[(a, t, s)]['base_test'] - x) for s, x in zip(FINAL, acc)])
                        rec[(m, e)] = dict(acc=acc, drop=drop, h=hurts(drop))
                    rec['ht10'] = ci([100 * (x - y) for x, y in zip(rec[('damped', 0.25)]['acc'], rec[('damped', 1.0)]['acc'])])
                    rec['ht11'] = ci([100 * (x - y) for x, y in zip(rec[('damped', 1.0)]['acc'], rec[('noise', None)]['acc'])])
                    pc[(a, t, v, p, T)] = rec

    # ---------------------------------------------------------------- HT10
    say('\n' + '=' * 30, 'HT10')
    for a in ARCHS:
        tot = np.zeros(7, int)
        for t in TASKS:
            c = np.zeros(7, int)
            for v, p in ORDER:
                for T in TS:
                    r = pc[(a, t, v, p, T)]
                    c[0] += 1
                    if not r[('damped', 1.0)]['h']:
                        continue
                    c[1] += 1
                    m = mk(r['ht10'])
                    c[2 + ['WORKS', 'UNCLEAR', 'FAILS'].index(m)] += 1
                    c[5] += int(r['ht10']['lo'] > 0)
                    c[6] += int(r[('damped', 0.25)]['h'])
            tot += c
            check(f'| {a} | {t} | ' + ' | '.join(str(x) for x in c) + ' |', 'HT10')
        check(f'| **{a}** | **all** | {tot[0]} | {tot[1]} | **{tot[2]}** | {tot[3]} | {tot[4]} | {tot[5]} | {tot[6]} |', 'HT10')
        say(f'  HT10 {a}: {tot[2]}/{tot[1]} = {100 * tot[2] / tot[1]:.1f}% -> {"holds" if tot[2] / tot[1] >= 0.75 else "does not hold"}; '
            f'CI-lo-only {tot[5]}/{tot[1]}')
    # alternative reading: eta=0.25 no longer HURTS
    for a in ARCHS:
        h = [(t, v, p, T) for t in TASKS for v, p in ORDER for T in TS if pc[(a, t, v, p, T)][('damped', 1.0)]['h']]
        nh = sum(1 for k in h if not pc[(a,) + k][('damped', 0.25)]['h'])
        dl = sum(1 for k in h if pc[(a,) + k][('damped', 0.25)]['drop']['mean'] < pc[(a,) + k][('damped', 1.0)]['drop']['mean'])
        say(f'  HT10 alt readings {a}: eta=0.25 no longer HURTS in {nh}/{len(h)}; smaller mean drop in {dl}/{len(h)}')

    # ---------------------------------------------------------------- HT11
    say('\n' + '=' * 30, 'HT11')
    for a in ARCHS:
        tot = np.zeros(8, int)
        for t in TASKS:
            c = np.zeros(8, int)
            for v, p in ORDER:
                for T in TS:
                    r = pc[(a, t, v, p, T)]
                    c[0] += 1
                    h1, hn = r[('damped', 1.0)]['h'], r[('noise', None)]['h']
                    if not (h1 or hn):
                        continue
                    c[1] += 1
                    c[2] += int(h1)
                    c[3] += int(hn)
                    m = mk(r['ht11'])
                    c[4 + ['WORKS', 'UNCLEAR', 'FAILS'].index(m)] += 1
                    c[7] += int(r['ht11']['hi'] < 0)
            tot += c
            check(f'| {a} | {t} | ' + ' | '.join(str(x) for x in c) + ' |', 'HT11')
        check(f'| **{a}** | **all** | {tot[0]} | {tot[1]} | {tot[2]} | {tot[3]} | **{tot[4]}** | {tot[5]} | {tot[6]} | {tot[7]} |', 'HT11')
        say(f'  HT11 {a}: {tot[4]}/{tot[1]} = {100 * tot[4] / tot[1]:.1f}%')
    # HT11 res64 exceptions by variant
    for a in ARCHS:
        for t in TASKS:
            for v in VARS:
                e = w = 0
                for p in PAIRS:
                    for T in TS:
                        r = pc[(a, t, v, p, T)]
                        if r[('damped', 1.0)]['h'] or r[('noise', None)]['h']:
                            e += 1
                            w += int(mk(r['ht11']) == 'WORKS')
                say(f'  HT11 by variant {a} {t} {v}: {w}/{e}')

    # ---------------------------------------------------------------- appendix cell lists
    say('\n' + '=' * 30, 'appendix')
    app = RESULT.split('## Appendix')[1]
    for a in ARCHS:
        for t in TASKS:
            blk = app.split(f'**{a} {t}**')[1].split('**')[0]
            for v, p in ORDER:
                ents = []
                for T in TS:
                    r = pc[(a, t, v, p, T)]
                    h1, hn = r[('damped', 1.0)]['h'], r[('noise', None)]['h']
                    ents.append(f"{mk(r['ht10'])[0] if h1 else '.'}/{mk(r['ht11'])[0] if (h1 or hn) else '.'}")
                line = f'| {v} ({p[0]},{p[1]}) | ' + ' | '.join(ents) + ' |'
                global N_CHECK, N_MISS
                N_CHECK += 4
                if line not in blk:
                    N_MISS += 1
                    MISSES.append(('appendix', f'{a} {t} {line}'))
                    say('  MISS appendix', a, t, line)
    say('appendix checked')

    # ---------------------------------------------------------------- 4.1 secondary
    say('\n' + '=' * 30, '4.1 secondary')
    md = {}
    for a in ARCHS:
        for t in TASKS:
            for m, e in METHODS:
                for v in VARS:
                    for T in TS:
                        md[(a, t, m, e, v, T)] = np.mean([pc[(a, t, v, p, T)][(m, e)]['drop']['mean'] for p in PAIRS])
                md[(a, t, m, e, 'nh')] = sum(pc[(a, t, v, p, T)][(m, e)]['h'] for v in VARS for p in PAIRS for T in TS)
            g = lambda ms, v, T: ' / '.join(f'{md[(a, t, m, e, v, T)]:.1f}' for m, e in ms)
            ms1 = METHODS[:4]
            ms2 = METHODS[4:]
            check(f'| {a} | {t} | eta=1 / 0.5 / 0.25 / 0.1 | {g(ms1, "rep", 2)} | {g(ms1, "rep", 8)} | {g(ms1, "add", 2)} | '
                  f'{g(ms1, "add", 8)} | ' + ' / '.join(str(md[(a, t, m, e, "nh")]) for m, e in ms1) + ' |', '4.1')
            check(f'| {a} | {t} | avg / noise | {g(ms2, "rep", 2)} | {g(ms2, "rep", 8)} | {g(ms2, "add", 2)} | '
                  f'{g(ms2, "add", 8)} | ' + ' / '.join(str(md[(a, t, m, e, "nh")]) for m, e in ms2) + ' |', '4.1')
    nonmono = [(a, t, v, T) for a in ARCHS for t in TASKS for v in VARS for T in TS
               if any(md[(a, t, 'damped', ETAS[k + 1], v, T)] > md[(a, t, 'damped', ETAS[k], v, T)] for k in range(3))]
    say(f'non-monotone rows: {len(nonmono)} {nonmono}')
    for a, t, v, T in nonmono:
        say('   values', [round(md[(a, t, 'damped', e, v, T)], 3) for e in ETAS])
    # avg vs eta 0.5 for T>2 (mlp64 rep planted T=4)
    say(f"mlp64 planted rep T=4: avg {md[('mlp64', 'planted', 'avg', None, 'rep', 4)]:.1f} vs eta0.5 "
        f"{md[('mlp64', 'planted', 'damped', 0.5, 'rep', 4)]:.1f}")
    for a in ARCHS:
        for v in VARS:
            cmp_ = [(t, T, round(md[(a, t, 'avg', None, v, T)], 1), round(md[(a, t, 'damped', 0.5, v, T)], 1))
                    for t in TASKS for T in (3, 4, 8)]
            nless = sum(1 for x in cmp_ if x[2] < x[3])
            say(f'  avg < eta0.5 mean drop for T>2 {a} {v}: {nless}/{len(cmp_)}')
    # move sizes: ratio of means per (seed, pair) then mean (builder), and mean of per-seed ratio
    for a in ARCHS:
        for t in TASKS:
            for v in VARS:
                mv = [np.mean([cells[(a, t, s, v, p[0], p[1], T, 'noise', None)]['move_norm'] /
                               cells[(a, t, s, v, p[0], p[1], T, 'noise', None)]['znorm'][0] for s in FINAL for p in PAIRS])
                      for T in TS]
                say(f'  move/|z1| {a} {t} {v}: ' + ' / '.join(f'{x:.2f}' for x in mv))

    # ---------------------------------------------------------------- 4.3 |z_t|
    say('\n' + '=' * 30, '4.3 |z|')
    for a in ARCHS:
        for t in TASKS:
            for v in VARS:
                ents, z1s = [], []
                for m, e in METHODS:
                    pp = []
                    for p in PAIRS:
                        rs = [cells[(a, t, s, v, p[0], p[1], 8, m, e)] for s in FINAL]
                        if m == 'damped':
                            num = [r['znorm'][7] for r in rs]
                        elif m == 'avg':
                            num = [r['zbar_norm'] for r in rs]
                        else:
                            num = [r['znoise_norm'] for r in rs]
                        den = [r['znorm'][0] for r in rs]
                        z1s += den
                        pp.append(np.mean(np.array(num) / np.array(den)))
                    ents.append(f'{np.mean(pp):.2f} [{np.max(pp):.2f}]')
                sel = [ents[0], ents[2], ents[3], ents[4], ents[5]]
                check(f'| {a} | {t} | {v} | ' + ' | '.join(sel) + f' | {np.mean(z1s):.2f} |', '4.3')
    # trajectory res64 digits2 add
    for a, t, v in (('res64', 'digits2', 'add'),):
        traj = np.mean([[z / r['znorm'][0] for z in r['znorm']] for p in PAIRS for s in FINAL
                        for r in [cells[(a, t, s, v, p[0], p[1], 8, 'damped', 1.0)]]], axis=0)
        say(f'  traj {a} {t} {v}: ' + ' '.join(f'{x:.2f}' for x in traj))
    # damped znorm is the handed-on iterate: check znorm[T-1] of damped eta < 1 differs from plain
    # max eta 0.25 / 0.1 means
    for e in (0.25, 0.1):
        mx = max((np.mean([np.mean([cells[(a, t, s, v, p[0], p[1], 8, 'damped', e)]['znorm'][7] /
                                    cells[(a, t, s, v, p[0], p[1], 8, 'damped', e)]['znorm'][0] for s in FINAL]) for p in PAIRS]),
                  a, t, v) for a in ARCHS for t in TASKS for v in VARS)
        say(f'  largest mean |z8|/|z1| at eta={e}: {mx[0]:.2f} {mx[1:]}')
    # res64 digits2 damage at T<=4 for eta=1
    say('  res64 digits2 eta=1 mean drop at T<=4: ' + str(sorted(round(md[('res64', 'digits2', 'damped', 1.0, v, T)], 2)
                                                                for v in VARS for T in (2, 3, 4))))

    # ---------------------------------------------------------------- 4.4 cos
    say('\n' + '=' * 30, '4.4 cos')
    cr = [r for r in read('t4ab_cos') if r['kind'] == 'cell']
    done = [r for r in read('t4ab_cos') if r['kind'] == 'done']
    say(f'cos rows {len(cr)}, done markers {len(done)}')
    ex = sum(r['n_excluded'] for r in cr)
    nn = sum(r['n'] for r in cr)
    say(f'excluded {ex} of {nn} ({100 * ex / nn:.2f}%); res64 global {sum(r["n_excluded"] for r in cr if r["arch"] == "res64" and r["task"] == "global")}, '
        f'res64 planted {sum(r["n_excluded"] for r in cr if r["arch"] == "res64" and r["task"] == "planted")}')
    for a in ARCHS:
        for t in TASKS:
            for v in VARS:
                rs = [r for r in cr if r['arch'] == a and r['task'] == t and r['variant'] == v]
                assert len(rs) == 10 * 6 * 4
                e = w = 0
                for p in PAIRS:
                    for T in TS:
                        r = pc[(a, t, v, p, T)]
                        if r[('damped', 1.0)]['h'] or r[('noise', None)]['h']:
                            e += 1
                            w += int(mk(r['ht11']) == 'WORKS')
                check(f"| {a} | {t} | {v} | {np.mean([r['cos_move'] for r in rs]):+.3f} | {np.mean([r['par_frac'] for r in rs]):.3f} | "
                      f"{np.mean([r['cos_zT'] for r in rs]):+.3f} | {w}/{e} |", '4.4')

    # ---------------------------------------------------------------- 5 costs (T4a)
    say('\n' + '=' * 30, '5 costs T4a')
    for a in ARCHS:
        for t in TASKS:
            b = base[(a, t, 0)]
            pr = {v: cells[(a, t, 0, v, 2, 3, 2, 'damped', 1.0)]['params'] for v in VARS}
            ms = []
            for T in TS:
                mm = [cells[(a, t, 0, v, p[0], p[1], T, 'damped', 1.0)]['macs'] for v, p in ORDER]
                ms.append(f'{min(mm):,}-{max(mm):,}')
            # all methods share the loop's MACs
            allm = {cells[(a, t, s, v, p[0], p[1], T, m, e)]['macs'] == cells[(a, t, s, v, p[0], p[1], T, 'damped', 1.0)]['macs']
                    for s in FINAL for v, p in ORDER for T in TS for m, e in METHODS}
            line = f"| {a} | {t} | {b['params']:,} | {b['macs']:,} | {pr['rep']:,} | {pr['add']:,} | " + ' / '.join(ms) + ' |'
            if a == 'mlp64':
                check(line, '5')
            else:
                say('  res64 (RESULT says "as mlp64")', line, 'same-macs-all-methods', allm)
    return pc


# ============================================================================ T4b
def t4b():
    say('\n' + '=' * 30, 'T4b records')
    rows = read('t4ab_cut')
    say(f'rows {len(rows)}, errors {sum("error" in r for r in rows)}')
    # independent rebuild check vs recorded rows
    t1f = [r for r in read('t1_final') if r['arch'] == 'mlp64' and r['arm'] in ('ft-loop', 'lo-loop')]
    t2f = []
    for k in (0, 1):
        t2f += read(f't2_final_mlp64_s{k}')
    t2f = [r for r in t2f if r['arm'] == 'loop']
    n1 = m1 = n2 = m2 = 0
    for r in rows:
        if r['source'] == 'T1':
            h = [x for x in t1f if x['task'] == r['task'] and x['arm'] == r['arm'] and x['seed'] == r['seed']]
            assert len(h) == 1
            h = h[0]
            n1 += 1
            ok = (h['val'] == r['val'] and h['test'] == r['test'] and h['diverged'] == r['diverged']
                  and h['variant'] == r['variant'] and h['i'] == r['i'] and h['j'] == r['j'] and h['T'] == r['T_train']
                  and h['lr'] == r['lr'] and h['steps'] == r['steps'] and h['val0'] == r['val0'] and h['base_val'] == r['base_val'])
            m1 += int(ok)
        else:
            h = [x for x in t2f if x['task'] == r['task'] and x['seed'] == r['seed']]
            assert len(h) == 1
            h = h[0]
            n2 += 1
            ok = (h['val'] == r['val'] and h['test'] == r['test'] and h['train'] == r['train']
                  and bool(h['diverged']) == bool(r['diverged']) and h['variant'] == r['variant'] and h['i'] == r['i']
                  and h['j'] == r['j'] and h['T'] == r['T_train'] and h['lr'] == r['lr'] and h['steps'] == r['steps'])
            m2 += int(ok)
    say(f'my match of rebuilt rows vs recorded finals: T1 {m1}/{n1}, T2 {m2}/{n2}')
    say(f"cut_eq_base test {sum(r['cut_eq_base_test'] for r in rows)}, val {sum(r['cut_eq_base_val'] for r in rows)}; "
        f"init_eq_base {sum(1 for r in rows if r.get('init_eq_base'))}/{sum(1 for r in rows if 'init_eq_base' in r)}; "
        f"test_T_train_eq_rec {sum(r['test_T_train_eq_rec'] for r in rows)}; probe T_train == test {sum(r['test_by_T'][str(r['T_train'])] == r['test'] for r in rows)}; "
        f"diverged {sum(r['diverged'] for r in rows)}")
    # T2 recorded rows diverged?
    say(f"T2 recorded loop finals diverged: {sum(bool(h['diverged']) for h in t2f)} of {len(t2f)}")

    g = {}
    for r in rows:
        g.setdefault((r['source'], r['arm'], r['task']), []).append(r)
    order = [(s, a, t) for s, a in (('T1', 'ft-loop'), ('T1', 'lo-loop'), ('T2', 'sc-loop')) for t in TASKS]
    res = {}
    say('\n--- 4.5 table')
    for k in order:
        rs = sorted(g[k], key=lambda r: r['seed'])
        assert [r['seed'] for r in rs] == FINAL
        Tt = rs[0]['T_train']
        acc = lambda T: [r['test_by_T'][str(T)] for r in rs]
        cols = [f'{np.mean(acc(T)):.4f}' for T in (1, Tt - 1, Tt, Tt + 1, Tt + 3)]
        if Tt - 1 == 1:
            cols[1] = '(= T=1)'
        dcut = ci([100 * (x - y) for x, y in zip(acc(1), acc(Tt))])
        d1 = ci([100 * (x - y) for x, y in zip(acc(Tt + 1), acc(Tt))])
        d3 = ci([100 * (x - y) for x, y in zip(acc(Tt + 3), acc(Tt))])
        res[k] = dict(rs=rs, Tt=Tt, dcut=dcut, acc=acc)
        r0 = rs[0]
        check(f"| {k[0]} | {k[1]} | {k[2]} | {cname(r0['variant'], r0['i'], r0['j'], Tt)} | " + ' | '.join(cols) +
              f' | {f(d1)} | {f(d3)} |', '4.5')
        if Tt >= 3:
            dm = ci([100 * (x - y) for x, y in zip(acc(Tt - 1), acc(Tt))])
            say(f'   d(T_train-1) {k}: {f(dm)}')
        if k[1] == 'lo-loop':
            say(f'   lo-loop d(T=1) {k[2]}: {f(dcut)}')

    say('\n--- HT12')
    for t in TASKS:
        v = res[('T1', 'ft-loop', t)]
        r0 = v['rs'][0]
        c = v['dcut']
        if r0['variant'] == 'rep':
            check(f"| {t} | {cname(r0['variant'], r0['i'], r0['j'], v['Tt'])} | {f(c)} | not marked (`rep`) | "
                  f"{'yes' if abs(c['mean']) < 0.5 else 'no'} | - |", 'HT12')
        else:
            m = mk(c)
            sm = abs(c['mean']) < 0.5
            check(f"| {t} | {cname(r0['variant'], r0['i'], r0['j'], v['Tt'])} | {f(c)} | **{m}** | {'yes' if sm else 'no'} | "
                  f"**{'yes' if (m == 'FAILS' and sm) else 'no'}** |", 'HT12')
    for t in ('digits2', 'digits10'):
        rs = res[('T1', 'ft-loop', t)]['rs']
        if rs[0]['variant'] == 'add':
            al = [r['path']['alpha'] for r in rs]
            say(f'   {t} alpha mean {np.mean(al):.5f} min {min(al):.4f} max {max(al):.4f}')
        else:
            say(f"   {t} |G2|_F mean {np.mean([r['path']['G2_fro'] for r in rs]):.4f}; |G1|_F {np.mean([r['path']['G1_fro'] for r in rs]):.2f}"
                f" init {np.mean([r['init_path']['G1_fro'] for r in rs]):.2f}")
        say(f"   {t} fb pass2 {np.mean([r['fb_ratio_pass2'] for r in rs]):.4f}; fp {np.mean([r['fp_ratio'] for r in rs]):.4f}")
    for t in ('planted', 'global'):
        v = res[('T1', 'ft-loop', t)]
        a1 = np.mean([r['test_by_T']['1'] for r in v['rs']])
        aT = np.mean([r['test_by_T'][str(v['Tt'])] for r in v['rs']])
        say(f"   rep {t}: T=1 {a1:.4f} vs T_train {aT:.4f}")
    # digits2 mlp: per-seed T=2 vs T=3 test counts
    rs = res[('T1', 'ft-loop', 'digits2')]['rs']
    say('   digits2 ft mlp per-seed (T2 - T3) x n_test: ' +
        str([round((r['test_by_T']['2'] - r['test_by_T']['3']) * 360, 3) for r in rs]))

    say('\n--- HT13')
    for t in TASKS:
        v = res[('T2', 'sc-loop', t)]
        rs = v['rs']
        d = ci([100 * (r['test_by_T'][str(v['Tt'])] - r['test_by_T']['1']) for r in rs])
        say(f"   {t} {cname(rs[0]['variant'], rs[0]['i'], rs[0]['j'], v['Tt'])} {f(d)} {mk(d)} "
            f"{np.mean([r['test_by_T'][str(v['Tt'])] for r in rs]):.4f} {np.mean([r['test_by_T']['1'] for r in rs]):.4f}"
            f"  min T_train acc {min(r['test_by_T'][str(v['Tt'])] for r in rs):.4f}")
        v['d13'] = d
    fr = read('t4ab_fresh')
    say(f'fresh rows {len(fr)}, errors {sum("error" in r for r in fr)}, recorded {sum(r["recorded"] for r in fr)}, '
        f'match {sum(bool(r["match"]) for r in fr if r["recorded"])}, diverged {[(r["task"], r["seed"], r["diverged_step"]) for r in fr if r["diverged"]]}')
    # independent check of the recorded fresh rows
    t2fr = []
    for k in (0, 1):
        p = os.path.join(RES, f't2_fresh_mlp64_s{k}.jsonl')
        if os.path.exists(p):
            t2fr += read(f't2_fresh_mlp64_s{k}')
    t2fr = [r for r in t2fr if r['arm'] == 'loop']
    say(f'T2 fresh loop rows: {sorted({(r["task"], r["seed"]) for r in t2fr})[:3]}... n={len(t2fr)}')
    mm = 0
    for r in fr:
        if r['recorded']:
            h = [x for x in t2fr if x['task'] == r['task'] and x['seed'] == r['seed']]
            assert len(h) == 1
            h = h[0]
            mm += int(h['val'] == r['val'] and h['test'] == r['test'] and h['train'] == r['train'] and bool(h['diverged']) == bool(r['diverged']))
    say(f'my fresh match: {mm}/{sum(r["recorded"] for r in fr)}')
    for t in TASKS:
        rs = sorted([r for r in fr if r['task'] == t], key=lambda r: r['seed'])
        Tt = rs[0]['T_train']
        d = ci([100 * (r['test_by_T'][str(Tt)] - r['test_by_T']['1']) for r in rs])
        v = res[('T2', 'sc-loop', t)]
        r0 = rs[0]
        check(f"| {t} | {cname(r0['variant'], r0['i'], r0['j'], Tt)} | {f(v['d13'])} | **{mk(v['d13'])}** | "
              f"{np.mean([r['test_by_T'][str(Tt)] for r in v['rs']]):.4f} | {np.mean([r['test_by_T']['1'] for r in v['rs']]):.4f} | "
              f"{f(d)} | **{mk(d)}** |", 'HT13')
        for r in rs:
            if r['diverged']:
                say(f"   diverged fresh {t} s{r['seed']}: test_by_T {r['test_by_T']}; d = {100 * (r['test_by_T'][str(Tt)] - r['test_by_T']['1'])}")
        # sensitivity: drop diverged nets
        rs2 = [r for r in rs if not r['diverged']]
        if len(rs2) < len(rs):
            d2 = ci([100 * (r['test_by_T'][str(Tt)] - r['test_by_T']['1']) for r in rs2])
            say(f'   fresh {t} without diverged nets: {f(d2)} {mk(d2)}')

    say('\n--- 4.6 path table (my numbers)')
    mm_ = lambda xs: f'{np.mean(xs):.3g} [{np.min(xs):.3g}, {np.max(xs):.3g}]'
    for k in order:
        rs = res[k]['rs']
        r0 = rs[0]
        if r0['variant'] == 'add':
            ps = 'alpha ' + mm_([r['path']['alpha'] for r in rs]); pi = 'alpha ' + mm_([r['init_path']['alpha'] for r in rs])
        elif r0['variant'] == 'lin':
            ps = '|F|_F ' + mm_([r['path']['F_fro'] for r in rs]); pi = '|F|_F ' + mm_([r['init_path']['F_fro'] for r in rs])
        elif r0['variant'] == 'mlp':
            ps = ('|G1|_F ' + mm_([r['path']['G1_fro'] for r in rs]) + '; |G2|_F ' + mm_([r['path']['G2_fro'] for r in rs]) +
                  '; |c1| ' + mm_([r['path']['c1_norm'] for r in rs]) + '; |c2| ' + mm_([r['path']['c2_norm'] for r in rs]))
            pi = '|G1|_F ' + mm_([r['init_path']['G1_fro'] for r in rs]) + '; |G2|_F ' + mm_([r['init_path']['G2_fro'] for r in rs])
        else:
            ps, pi = 'none', '-'
        say(f"  {k} {ps} | {pi} | fp {mm_([r['fp_ratio'] for r in rs])} | fb2 {mm_([r['fb_ratio_pass2'] for r in rs])} | "
            f"fb all {np.mean([np.mean(r['fb_ratio']) for r in rs]):.3g}")
    say(f"  excluded |u|=0 {sum(r['fb_n_u_zero'] for r in rows)}; |z1|=0 {sum(r['fp_n_zero'] for r in rows)}; "
        f"non-finite fp {sum(not r['fp_finite'] for r in rows)}")
    say('  per-pass relative change:')
    for k in order:
        rs = res[k]['rs']
        say(f'   {k}: ' + ' '.join(f'{x:.3f}' for x in np.mean([r['zstep_rel'] for r in rs], axis=0)))

    say('\n--- 4.7 curves')
    cur = read('t4ab_curve')
    say(f"curve rows {len(cur)}, check_T_train {sum(r['check_T_train'] for r in cur)}")
    # cross-check curve rows against probe rows at every T the probe measured
    probe = {(r['source'], r['arm'], r['task'], r['seed']): r for r in rows}
    for r in fr:
        probe[('T2fresh', r['arm'], r['task'], r['seed'])] = r
    nx = ne = 0
    for r in cur:
        p = probe[(r['source'], r['arm'], r['task'], r['seed'])]
        for T, a in p['test_by_T'].items():
            nx += 1
            ne += int(r['test_by_T'][T] == a)
    say(f'curve vs probe at the probed T: {ne}/{nx} equal')
    for src, arm in (('T1', 'ft-loop'), ('T1', 'lo-loop'), ('T2', 'sc-loop'), ('T2fresh', 'sc-loop')):
        for t in TASKS:
            rs = [r for r in cur if r['source'] == src and r['arm'] == arm and r['task'] == t]
            assert len(rs) == 10
            ms = [np.mean([r['test_by_T'][str(k)] for r in rs]) for k in range(1, 9)]
            Tt = rs[0]['T_train']
            cells_ = [(f'**{x:.4f}**' if k == Tt else f'{x:.4f}') for k, x in zip(range(1, 9), ms)]
            lab = 'T2, seeds 10-19' if src == 'T2fresh' else src
            check(f"| {lab} | {arm} | {t} | {cname(rs[0]['variant'], rs[0]['i'], rs[0]['j'], Tt)} | " + ' | '.join(cells_) + ' |', '4.7')
            if t == 'global' and src == 'T1' and arm == 'ft-loop':
                say(f'   odd T: {[round(ms[k - 1], 4) for k in (1, 3, 5, 7)]}; even T: {[round(ms[k - 1], 4) for k in (2, 4, 6, 8)]}')
            if src in ('T2', 'T2fresh') and rs[0]['variant'] == 'rep':
                say(f'   {src} {t} odd T: {[round(ms[k - 1], 4) for k in (1, 3, 5, 7)]}; even T>=4: {[round(ms[k - 1], 4) for k in (4, 6, 8)]}')

    say('\n--- 5 costs T4b')
    for k in order:
        r0 = res[k]['rs'][0]
        # all seeds same cost
        same = len({(r['params'], r['path_params'], r['trainable'], r['macs'], r['macs_T1'], r['train_macs']) for r in res[k]['rs']}) == 1
        tm = 3 * r0['macs'] * 64 * r0['steps']
        check(f"| {k[0]} | {k[1]} | {k[2]} | {cname(r0['variant'], r0['i'], r0['j'], r0['T_train'])} | {r0['params']:,} | "
              f"{r0['path_params']:,} | {r0['trainable']:,} | {r0['macs']:,} | {r0['macs_T1']:,} | {r0['lr']} / {r0['steps']} | "
              f"{tm:.3g} |", '5b')
        if not same or tm != r0['train_macs']:
            say('   cost inconsistency', k, same, tm, r0['train_macs'])


def extra(pc):
    say('\n' + '=' * 30, 'extra text checks')
    # HT10 FAILS cell
    for (a, t, v, p, T), r in pc.items():
        if r[('damped', 1.0)]['h'] and mk(r['ht10']) == 'FAILS':
            say(f"  HT10 FAILS cell {a} {t} {v} {p} T={T}: d {f(r['ht10'])}; eta=1 drop {f(r[('damped', 1.0)]['drop'])}")
    # per-net: any net better at some T > T_train than at T_train (curve rows, seeds 0-9 and fresh)
    cur = read('t4ab_curve')
    gains = []
    for r in cur:
        Tt = r['T_train']
        base_acc = r['test_by_T'][str(Tt)]
        for T in range(Tt + 1, 9):
            g = r['test_by_T'][str(T)] - base_acc
            if g > 0:
                gains.append((round(100 * g, 2), r['source'], r['arm'], r['task'], r['seed'], T))
    nets = {g[1:5] for g in gains}
    say(f'  nets with higher test at some T > T_train than at T_train: {len(nets)} of {len(cur)}; largest gains: '
        f'{sorted(gains, reverse=True)[:6]}')
    for src in ('T1', 'T2', 'T2fresh'):
        ns = {g[1:5] for g in gains if g[1] == src}
        say(f'    {src}: {len(ns)} nets')
    # per-seed constancy for the near-zero path nets
    for src, arm, task in (('T1', 'ft-loop', 'digits10'), ('T1', 'lo-loop', 'digits2'), ('T1', 'lo-loop', 'digits10'),
                           ('T1', 'ft-loop', 'digits2')):
        rs = [r for r in cur if (r['source'], r['arm'], r['task']) == (src, arm, task)]
        c2 = sum(len({r['test_by_T'][str(T)] for T in range(2, 9)}) == 1 for r in rs)
        c3 = sum(len({r['test_by_T'][str(T)] for T in range(3, 9)}) == 1 for r in rs)
        say(f'  {src} {arm} {task}: constant for T>=2 in {c2}/10 seeds, for T>=3 in {c3}/10')
    # timestamps
    for name in ('t4ab_zs', 't4ab_cut', 't4ab_cos', 't4ab_fresh', 't4ab_curve'):
        ts = sorted(r['t'] for r in read(name))
        say(f'  {name}: {ts[0]} .. {ts[-1]}')
    # fresh seed 16 recorded T2 row
    for k in (0, 1):
        for r in read(f't2_fresh_mlp64_s{k}'):
            if r['arm'] == 'loop' and r['task'] == 'planted' and r['seed'] == 16:
                say(f"  T2 fresh planted s16 recorded: diverged {r['diverged']} step {r.get('diverged_step')} val {r['val']} test {r['test']}")
    for r in read('t4ab_fresh'):
        if r['task'] == 'planted' and r['seed'] == 16:
            say(f"  T4 fresh planted s16: diverged_step {r['diverged_step']} val {r['val']} test {r['test']} cut_eq_base {r.get('cut_eq_base_test')}")


def main(argc: int, *argv: str) -> int:
    pc = t4a()
    t4b()
    extra(pc)
    say('\n' + '=' * 30)
    say(f'numbers checked (in table rows): {N_CHECK}; rows not found verbatim: {N_MISS}')
    for m in MISSES:
        say('  MISS', m)
    say('EXIT recompute 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
