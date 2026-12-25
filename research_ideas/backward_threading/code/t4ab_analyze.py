"""T4ab analysis (SPEC_T4.md T4a and T4b). Prints every number of RESULT_T4ab.md from the JSONL records.

Operationalisations, written before the full T4a / T4b runs (a smoke test had printed 16 T4a cells of planted
seed 0, 8 per arch; no T4b number had been seen):
- d = paired difference in accuracy points (100 x accuracy), per seed; marks from SPEC section 0 via
  common.paired_ci: WORKS if mean >= +0.5 and CI lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise.
  A zero-shot cell HURTS if its drop (base test - cell test, points) has mean >= 0.5 and CI lower > 0.
- HT9: per (arch, task), candidates = every damped cell (variant, pair, T, eta) and every averaged cell
  (variant, pair, T). Score = mean over tuning seeds 100-102 of (cell val - base val), computed exactly from
  correct counts (fractions). Ties (exactly equal scores) go to smaller T, then larger eta, with 'avg' ranked
  after every eta (the SPEC gives no place for avg in the eta order), then the earlier (variant, pair) in T1's
  order (rep before add; pairs in t1_lib.pairs order). d = picked-cell test - base test, final seeds 0-9.
- HT10: per arch, pooled over the 4 tasks (4 x 48 cells). Cells where eta = 1 HURTS. In each such cell
  d = test(eta = 0.25) - test(eta = 1); "eta = 0.25 HURTS less" = d marked WORKS. HT10 holds on an arch if
  the WORKS count is >= 75% of the cells where eta = 1 HURTS. Sensitivity (not the decision): CI lower > 0 alone.
- HT11: per arch, pooled over tasks. Cells where eta = 1 HURTS or matched noise HURTS. d = test(eta = 1) -
  test(noise); "the plain loop HURTS less" = d marked WORKS. HT11 holds if the WORKS count is > 50% of those cells.
- HT12: T1 ft-loop picks with a path (add, lin, mlp), mlp64, per task: d = test(T = 1) - test(T_train).
  Mark as usual; the SPEC's prediction "FAILS (|mean| < 0.5)" counts as held only if the mark is FAILS and
  |mean| < 0.5. rep picks and the lo-loop picks are reported without a mark.
- HT13: T2 sc-loop picks, mlp64, per task: d = test(T_train) - test(T = 1); prediction: WORKS on every task.
"""
import csv
import os
import sys
from fractions import Fraction

import numpy as np

import tcommon as T
from tcommon import C
import t1_lib as L

ARCHS = ['mlp64', 'res64']
TASKS = L.TASKS
VARIANTS = ['rep', 'add']
TS = [2, 3, 4, 8]
ETAS = [1.0, 0.5, 0.25, 0.1]
METHODS = [('damped', e) for e in ETAS] + [('avg', None), ('noise', None)]
T1_ORDER = [(v, p) for v in VARIANTS for p in L.pairs(v)]
OUT_CELLS = os.path.join(T.RESULTS, 't4ab_zs_cells.csv')


def mname(method, eta):
    return f'eta={eta:g}' if method == 'damped' else method


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def hurts(ci_drop):
    return ci_drop['mean'] >= 0.5 and ci_drop['lo'] > 0


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def pci(d):
    return C.paired_ci(list(d))


def pts(a, b):
    return 100.0 * (a - b)


# ----------------------------------------------------------------------------- T4a

def load_zs():
    rows = T.read_jsonl('t4ab_zs')
    cells = {}
    base = {}
    errors = [r for r in rows if r.get('kind') == 'error' or 'error' in r]
    for r in rows:
        if r['kind'] == 'base':
            base[(r['arch'], r['task'], r['seed'])] = r
        elif r['kind'] == 'cell':
            key = (r['arch'], r['task'], r['seed'], r['variant'], r['i'], r['j'], r['T'], r['method'], r['eta'])
            assert key not in cells, key
            cells[key] = r
    return rows, cells, base, errors


def t4a(out):
    rows, cells, base, errors = load_zs()
    P = lambda *a: print(*a, file=out)
    P('=' * 100)
    P('T4a: zero-shot loops with damping, averaging, matched noise')
    P('=' * 100)
    P(f'rows: {len(rows)} (cells {len(cells)}, base {len(base)}, error {len(errors)}); code identities:',
      sorted({r["code"] for r in rows}))
    nb = {role: sum(1 for r in base.values() if r['role'] == role) for role in ('final', 'tune')}
    nbok = {role: sum(1 for r in base.values() if r['role'] == role and r['base_check']) for role in ('final', 'tune')}
    P(f'base check vs T1 base rows: final seeds (val and test) {nbok["final"]}/{nb["final"]}; tuning seeds (val) '
      f'{nbok["tune"]}/{nb["tune"]}')
    eq = [r['t1_check'] for r in cells.values() if r['role'] == 'final' and r['method'] == 'damped' and r['eta'] == 1.0]
    P(f'eta = 1 vs T1 zero-shot rows (val and test, exact): {sum(eq)}/{len(eq)} equal')
    ndiv = sum(r['diverged'] for r in cells.values())
    P(f'cells with non-finite outputs (diverged): {ndiv}/{len(cells)}')
    expected = len(ARCHS) * len(TASKS) * 13 * 48 * len(METHODS)
    P(f'cell rows expected {expected}, present {len(cells)}')

    # ---- HT9
    P('\n--- HT9 (primary T4a): best zero-shot loop picked on val (tuning seeds) vs the untouched base, test, final seeds')
    P('score = mean over tuning seeds of (cell val - base val), exact; ties: smaller T, larger eta (avg after 0.1), T1 order')
    P('| arch | task | pick | mean val gain on tuning seeds (pts) | candidates tied at best | base test | picked test | picked - base: mean [95% CI] wins/n | verdict |')
    ht9, ranked = {}, {}
    for arch in ARCHS:
        for task in TASKS:
            cand = []
            for v, p in T1_ORDER:
                for Tp in TS:
                    for method, eta in METHODS:
                        if method == 'noise':
                            continue
                        sc = Fraction(0)
                        for s in L.TUNE:
                            r = cells[(arch, task, s, v, p[0], p[1], Tp, method, eta)]
                            b = base[(arch, task, s)]
                            n = r['n_val']
                            bc = int(round(b['base_val'] * n))
                            sc += Fraction(r['val_correct'] - bc, n)
                        sc /= len(L.TUNE)
                        eta_key = eta if method == 'damped' else -1.0
                        cand.append(((-sc, Tp, -eta_key, T1_ORDER.index((v, p))), (v, p, Tp, method, eta), sc))
            cand.sort(key=lambda c: c[0])
            best = cand[0]
            n_tied = sum(1 for c in cand if c[2] == best[2])
            v, p, Tp, method, eta = best[1]
            d, bt, pt = [], [], []
            for s in L.FINAL:
                r = cells[(arch, task, s, v, p[0], p[1], Tp, method, eta)]
                b = base[(arch, task, s)]
                d.append(pts(r['test'], b['base_test']))
                bt.append(b['base_test'])
                pt.append(r['test'])
            ci = pci(d)
            ht9[(arch, task)] = (best[1], ci)
            ranked[(arch, task)] = cand
            P(f'| {arch} | {task} | {v} ({p[0]},{p[1]}) T={Tp} {mname(method, eta)} | {100 * float(best[2]):+.3f} | '
              f'{n_tied} of {len(cand)} | {np.mean(bt):.4f} | {np.mean(pt):.4f} | {fmt(ci)} | {mark(ci)} |')
    P('Prediction: FAILS or UNCLEAR on mlp64; on res64 at most a small gain (UNCLEAR, or WORKS below +1 point).')
    for arch in ARCHS:
        ms = [mark(ht9[(arch, t)][1]) for t in TASKS]
        P(f'  {arch}: marks {dict(zip(TASKS, ms))}')
    P('\n--- HT9 sensitivity (exploratory, decided after the HT9 table): the 5 best-ranked candidates on val (the')
    P('pick is rank 1), each with its own picked - base test difference; shows whether the mark rests on a near-tie')
    P('| arch | task | rank | candidate | val gain (pts) | picked - base test: mean [95% CI] wins/n | mark |')
    for arch in ARCHS:
        for task in TASKS:
            for rk, (_, (v, p, Tp, method, eta), sc) in enumerate(ranked[(arch, task)][:5], 1):
                d = [pts(cells[(arch, task, s, v, p[0], p[1], Tp, method, eta)]['test'], base[(arch, task, s)]['base_test'])
                     for s in L.FINAL]
                ci = pci(d)
                P(f'| {arch} | {task} | {rk} | {v} ({p[0]},{p[1]}) T={Tp} {mname(method, eta)} | {100 * float(sc):+.3f} | '
                  f'{fmt(ci)} | {mark(ci)} |')

    # ---- per-cell table (final seeds)
    percell = {}
    for arch in ARCHS:
        for task in TASKS:
            for v, p in T1_ORDER:
                for Tp in TS:
                    rec = {}
                    for method, eta in METHODS:
                        drops = []
                        accs = []
                        for s in L.FINAL:
                            r = cells[(arch, task, s, v, p[0], p[1], Tp, method, eta)]
                            drops.append(pts(base[(arch, task, s)]['base_test'], r['test']))
                            accs.append(r['test'])
                        ci = pci(drops)
                        rec[(method, eta)] = dict(drop=ci, hurts=hurts(ci), acc=accs)
                    a1, a25, an = rec[('damped', 1.0)]['acc'], rec[('damped', 0.25)]['acc'], rec[('noise', None)]['acc']
                    rec['ht10'] = pci([pts(x, y) for x, y in zip(a25, a1)])
                    rec['ht11'] = pci([pts(x, y) for x, y in zip(a1, an)])
                    percell[(arch, task, v, p, Tp)] = rec

    # ---- HT10
    P('\n--- HT10: damped eta = 0.25 HURTS less than eta = 1, in cells where eta = 1 HURTS (final seeds, test)')
    P('d = test(eta=0.25) - test(eta=1); "HURTS less" = d marked WORKS; holds if WORKS >= 75% of the cells')
    P('| arch | task | cells | eta=1 HURTS | d WORKS | d UNCLEAR | d FAILS | d CI lower > 0 (sensitivity) | eta=0.25 still HURTS |')
    ht10 = {}
    for arch in ARCHS:
        tot = dict(n=0, h=0, W=0, U=0, F=0, lo=0, h25=0)
        for task in TASKS:
            c = dict(n=0, h=0, W=0, U=0, F=0, lo=0, h25=0)
            for v, p in T1_ORDER:
                for Tp in TS:
                    rec = percell[(arch, task, v, p, Tp)]
                    c['n'] += 1
                    if not rec[('damped', 1.0)]['hurts']:
                        continue
                    c['h'] += 1
                    mk = mark(rec['ht10'])
                    c[mk[0]] += 1
                    c['lo'] += int(rec['ht10']['lo'] > 0)
                    c['h25'] += int(rec[('damped', 0.25)]['hurts'])
            for k in tot:
                tot[k] += c[k]
            P(f"| {arch} | {task} | {c['n']} | {c['h']} | {c['W']} | {c['U']} | {c['F']} | {c['lo']} | {c['h25']} |")
        share = tot['W'] / tot['h'] if tot['h'] else float('nan')
        ht10[arch] = (tot, share)
        P(f"| {arch} | all | {tot['n']} | {tot['h']} | {tot['W']} | {tot['U']} | {tot['F']} | {tot['lo']} | {tot['h25']} |")
    for arch in ARCHS:
        tot, share = ht10[arch]
        P(f"  HT10 {arch}: {tot['W']}/{tot['h']} = {100 * share:.1f}% -> {'holds' if share >= 0.75 else 'does not hold'}"
          f" (sensitivity, CI lower > 0 only: {tot['lo']}/{tot['h']} = {100 * tot['lo'] / tot['h']:.1f}%)")

    # ---- HT11
    P('\n--- HT11: plain loop (eta = 1) HURTS less than matched noise, in cells where either HURTS (final seeds, test)')
    P('d = test(eta=1) - test(noise); "plain loop HURTS less" = d marked WORKS; holds if WORKS > 50% of the cells')
    P('| arch | task | cells | either HURTS | eta=1 HURTS | noise HURTS | d WORKS | d UNCLEAR | d FAILS | noise hurts less (d CI upper < 0) |')
    ht11 = {}
    for arch in ARCHS:
        tot = dict(n=0, e=0, h1=0, hn=0, W=0, U=0, F=0, neg=0)
        for task in TASKS:
            c = dict(n=0, e=0, h1=0, hn=0, W=0, U=0, F=0, neg=0)
            for v, p in T1_ORDER:
                for Tp in TS:
                    rec = percell[(arch, task, v, p, Tp)]
                    c['n'] += 1
                    h1, hn = rec[('damped', 1.0)]['hurts'], rec[('noise', None)]['hurts']
                    if not (h1 or hn):
                        continue
                    c['e'] += 1
                    c['h1'] += int(h1)
                    c['hn'] += int(hn)
                    mk = mark(rec['ht11'])
                    c[mk[0]] += 1
                    c['neg'] += int(rec['ht11']['hi'] < 0)
            for k in tot:
                tot[k] += c[k]
            P(f"| {arch} | {task} | {c['n']} | {c['e']} | {c['h1']} | {c['hn']} | {c['W']} | {c['U']} | {c['F']} | {c['neg']} |")
        share = tot['W'] / tot['e'] if tot['e'] else float('nan')
        ht11[arch] = (tot, share)
        P(f"| {arch} | all | {tot['n']} | {tot['e']} | {tot['h1']} | {tot['hn']} | {tot['W']} | {tot['U']} | {tot['F']} | {tot['neg']} |")
    for arch in ARCHS:
        tot, share = ht11[arch]
        P(f"  HT11 {arch}: {tot['W']}/{tot['e']} = {100 * share:.1f}% -> {'holds' if share > 0.5 else 'does not hold'}")

    # ---- cell lists
    P('\n--- Cell lists (final seeds). Entry = HT10 mark / HT11 mark for the cell; "." = cell not in that count')
    P('(HT10 counts cells where eta=1 HURTS; HT11 cells where eta=1 or noise HURTS). W = WORKS, U = UNCLEAR, F = FAILS.')
    for arch in ARCHS:
        for task in TASKS:
            P(f'{arch} {task}: | (variant, pair) | T=2 | T=3 | T=4 | T=8 |')
            for v, p in T1_ORDER:
                ents = []
                for Tp in TS:
                    rec = percell[(arch, task, v, p, Tp)]
                    h1, hn = rec[('damped', 1.0)]['hurts'], rec[('noise', None)]['hurts']
                    e10 = mark(rec['ht10'])[0] if h1 else '.'
                    e11 = mark(rec['ht11'])[0] if (h1 or hn) else '.'
                    ents.append(f'{e10}/{e11}')
                P(f'| {v} ({p[0]},{p[1]}) | ' + ' | '.join(ents) + ' |')

    # ---- CSV of the per-cell table
    with open(OUT_CELLS, 'w', newline='') as f:
        wr = csv.writer(f)
        hdr = ['arch', 'task', 'variant', 'i', 'j', 'T']
        for method, eta in METHODS:
            nm = mname(method, eta)
            hdr += [f'{nm}_drop_mean', f'{nm}_drop_lo', f'{nm}_drop_hi', f'{nm}_hurts']
        hdr += ['ht10_d_mean', 'ht10_d_lo', 'ht10_d_hi', 'ht10_mark', 'ht11_d_mean', 'ht11_d_lo', 'ht11_d_hi', 'ht11_mark']
        wr.writerow(hdr)
        for (arch, task, v, p, Tp), rec in percell.items():
            row = [arch, task, v, p[0], p[1], Tp]
            for key in METHODS:
                c = rec[key]['drop']
                row += [round(c['mean'], 4), round(c['lo'], 4), round(c['hi'], 4), rec[key]['hurts']]
            for h in ('ht10', 'ht11'):
                c = rec[h]
                row += [round(c['mean'], 4), round(c['lo'], 4), round(c['hi'], 4), mark(c)]
            wr.writerow(row)
    P(f'per-cell table written: {os.path.relpath(OUT_CELLS, T.ROOT)}')

    # ---- secondary: mean drop by method and T
    P('\n--- Secondary (descriptive): mean test drop (points; base - cell), over the 6 pairs and final seeds 0-9')
    P('| arch | task | method | rep T=2 | rep 3 | rep 4 | rep 8 | add T=2 | add 3 | add 4 | add 8 | cells that HURT (of 48) |')
    for arch in ARCHS:
        for task in TASKS:
            for method, eta in METHODS:
                vals, nh = [], 0
                for v in VARIANTS:
                    for Tp in TS:
                        ds = [percell[(arch, task, v, p, Tp)][(method, eta)]['drop']['mean'] for p in L.pairs(v)]
                        nh += sum(percell[(arch, task, v, p, Tp)][(method, eta)]['hurts'] for p in L.pairs(v))
                        vals.append(np.mean(ds))
                P(f'| {arch} | {task} | {mname(method, eta)} | ' + ' | '.join(f'{x:.1f}' for x in vals) + f' | {nh} |')

    if FIGURES:
        figure_drop(percell)

    # ---- checks on the secondary table
    nonmono = []
    for arch in ARCHS:
        for task in TASKS:
            for v in VARIANTS:
                for Tp in TS:
                    seq = [float(np.mean([percell[(arch, task, v, p, Tp)][('damped', e)]['drop']['mean'] for p in L.pairs(v)]))
                           for e in ETAS]
                    if any(seq[k + 1] > seq[k] for k in range(len(seq) - 1)):
                        nonmono.append((arch, task, v, Tp, [round(x, 3) for x in seq]))
    P(f'\nmean drop not decreasing from eta = 1 to 0.5 to 0.25 to 0.1 in {len(nonmono)} of 64 (arch, task, variant, T) '
      f'rows: {nonmono}')
    same = [cells[(a, t, s, v, p[0], p[1], 2, 'avg', None)]['test'] == cells[(a, t, s, v, p[0], p[1], 2, 'damped', 0.5)]['test']
            for a in ARCHS for t in TASKS for s in L.FINAL for v, p in T1_ORDER]
    P(f'T = 2: avg test accuracy equals eta = 0.5 test accuracy exactly in {sum(same)} of {len(same)} (cell, seed) pairs')
    P('matched-noise move size |z_T - z_1| / |z_1| (mean over examples, seeds, pairs), T = 2 / 3 / 4 / 8:')
    for arch in ARCHS:
        for task in TASKS:
            for v in VARIANTS:
                mv = [np.mean([cells[(arch, task, s, v, p[0], p[1], Tp, 'noise', None)]['move_norm'] /
                               cells[(arch, task, s, v, p[0], p[1], Tp, 'noise', None)]['znorm'][0]
                               for s in L.FINAL for p in L.pairs(v)]) for Tp in TS]
                P(f'  {arch} {task} {v}: ' + ' / '.join(f'{x:.2f}' for x in mv))

    # ---- secondary: cells that beat the base on test
    P('\n--- Secondary (descriptive, many comparisons, no verdict): damped / avg cells whose test gain over the base has')
    P('mean >= +0.5 and CI lower > 0 (final seeds), and the best mean gain among all such cells')
    for arch in ARCHS:
        for task in TASKS:
            n_c, n_pos, best = 0, 0, None
            for v, p in T1_ORDER:
                for Tp in TS:
                    for method, eta in METHODS[:-1]:
                        c = percell[(arch, task, v, p, Tp)][(method, eta)]['drop']
                        gain = dict(mean=-c['mean'], lo=-c['hi'], hi=-c['lo'])
                        n_c += 1
                        if gain['mean'] >= 0.5 and gain['lo'] > 0:
                            n_pos += 1
                        if best is None or gain['mean'] > best[0]:
                            best = (gain['mean'], gain['lo'], gain['hi'], f'{v} ({p[0]},{p[1]}) T={Tp} {mname(method, eta)}')
            P(f'  {arch} {task}: {n_pos}/{n_c} cells; largest mean gain {best[0]:+.2f} [{best[1]:+.2f}, {best[2]:+.2f}] '
              f'({best[3]})')

    # ---- |z_t|
    P('\n--- |z_t| (mean over examples of the Euclidean norm of the handed-on layer-j state; final seeds, test)')
    P('ratio |z_T| / |z_1| at T = 8, mean over seeds and the 6 pairs [max over pairs of the seed mean]; '
      'avg: |zbar|/|z_1|; noise: |z_noise|/|z_1|')
    P('| arch | task | variant | eta=1 | eta=0.5 | eta=0.25 | eta=0.1 | avg | noise | mean |z_1| |')
    for arch in ARCHS:
        for task in TASKS:
            for v in VARIANTS:
                ents, z1s = [], []
                for method, eta in METHODS:
                    per_pair = []
                    for p in L.pairs(v):
                        rs = [cells[(arch, task, s, v, p[0], p[1], 8, method, eta)] for s in L.FINAL]
                        if method == 'damped':
                            num = [r['znorm'][-1] for r in rs]
                        elif method == 'avg':
                            num = [r['zbar_norm'] for r in rs]
                        else:
                            num = [r['znoise_norm'] for r in rs]
                        den = [r['znorm'][0] for r in rs]
                        z1s += den
                        per_pair.append(np.mean([a / b for a, b in zip(num, den)]))
                    ents.append(f'{np.mean(per_pair):.2f} [{np.max(per_pair):.2f}]')
                P(f'| {arch} | {task} | {v} | ' + ' | '.join(ents) + f' | {np.mean(z1s):.2f} |')
    P('plain loop |z_t| / |z_1| for t = 1..8 (eta = 1, T = 8 cells), mean over seeds and pairs:')
    for arch in ARCHS:
        for task in TASKS:
            for v in VARIANTS:
                traj = np.mean([[z / r['znorm'][0] for z in r['znorm']]
                                for p in L.pairs(v) for s in L.FINAL
                                for r in [cells[(arch, task, s, v, p[0], p[1], 8, 'damped', 1.0)]]], axis=0)
                P(f'  {arch} {task} {v}: ' + ' '.join(f'{x:.2f}' for x in traj))

    # ---- exploratory: direction of the plain loop's move (t4ab_cos.py)
    cos_rows = [r for r in T.read_jsonl('t4ab_cos') if r['kind'] == 'cell']
    P('\n--- Exploratory (not pre-registered; decided after the HT11 table): direction of the plain loop move, test,')
    P('final seeds. cos_move = cos(z_T - z_1, z_1); par = |cos_move| = share of the move along z_1; cos_zT = cos(z_T, z_1).')
    P('Mean over seeds, pairs and T in {2, 3, 4, 8}; HT11 share = WORKS / cells where either HURTS (from above)')
    P(f'rows: {len(cos_rows)}; code: {sorted({r["code"] for r in T.read_jsonl("t4ab_cos")})}; examples excluded '
      f'(|z_1| = 0 or no move): {sum(r["n_excluded"] for r in cos_rows)} of {sum(r["n"] for r in cos_rows)} '
      f'example-cells ({100 * sum(r["n_excluded"] for r in cos_rows) / sum(r["n"] for r in cos_rows):.2f}%)')
    P('| arch | task | variant | cos_move | par | cos_zT | HT11 WORKS / either HURTS (this variant) |')
    for arch in ARCHS:
        for task in TASKS:
            for v in VARIANTS:
                rs = [r for r in cos_rows if r['arch'] == arch and r['task'] == task and r['variant'] == v]
                e = w = 0
                for p in L.pairs(v):
                    for Tp in TS:
                        rec = percell[(arch, task, v, p, Tp)]
                        if rec[('damped', 1.0)]['hurts'] or rec[('noise', None)]['hurts']:
                            e += 1
                            w += int(mark(rec['ht11']) == 'WORKS')
                P(f"| {arch} | {task} | {v} | {np.mean([r['cos_move'] for r in rs]):+.3f} | "
                  f"{np.mean([r['par_frac'] for r in rs]):.3f} | {np.mean([r['cos_zT'] for r in rs]):+.3f} | {w}/{e} |")

    # ---- costs
    P('\n--- Costs (T4a, no training: training MACs 0)')
    P('| arch | task | base params | base MACs | rep params | add params | MACs at T = 2 / 3 / 4 / 8 (min-max over pairs) |')
    for arch in ARCHS:
        for task in TASKS:
            b = base[(arch, task, 0)]
            pr = {v: cells[(arch, task, 0, v, 2, 3, 2, 'damped', 1.0)]['params'] for v in VARIANTS}
            ms = []
            for Tp in TS:
                mm = [cells[(arch, task, 0, v, p[0], p[1], Tp, 'damped', 1.0)]['macs'] for v, p in T1_ORDER]
                ms.append(f'{min(mm):,}-{max(mm):,}')
            P(f"| {arch} | {task} | {b['params']:,} | {b['macs']:,} | {pr['rep']:,} | {pr['add']:,} | " + ' / '.join(ms) + ' |')
    return ht9, ht10, ht11


FIGURES = False
FIG = os.path.join(T.ROOT, 'figures', 't4ab_zs_drop')


def figure_drop(percell):
    """Mean test drop (points) against T, per method; panels: rows (arch, variant), columns task.
    Data (mean over the 6 pairs of the per-cell mean over final seeds) saved beside the PNG as CSV."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = {('damped', 0.1): ('#84b9f3', '-', 'o'), ('damped', 0.25): ('#338ced', '-', 'o'),
             ('damped', 0.5): ('#1b64be', '-', 'o'), ('damped', 1.0): ('#0e3d7e', '-', 'o'),
             ('avg', None): ('#f47230', '--', 's'), ('noise', None): ('#00b894', ':', 'D')}
    order = [('damped', 1.0), ('damped', 0.5), ('damped', 0.25), ('damped', 0.1), ('avg', None), ('noise', None)]
    rows = [(a, v) for a in ARCHS for v in VARIANTS]
    data = []
    fig, axes = plt.subplots(len(rows), len(TASKS), figsize=(13, 11), sharex=True)
    for ri, (arch, v) in enumerate(rows):
        for ci, task in enumerate(TASKS):
            ax = axes[ri][ci]
            for key in order:
                ys = [float(np.mean([percell[(arch, task, v, p, Tp)][key]['drop']['mean'] for p in L.pairs(v)]))
                      for Tp in TS]
                for Tp, y in zip(TS, ys):
                    data.append([arch, v, task, mname(*key), Tp, round(y, 4)])
                col, ls, mk = style[key]
                ax.plot(TS, ys, color=col, ls=ls, lw=2, marker=mk, ms=5, label=mname(*key))
            ax.axhline(0, color='#c2c2c2', lw=1)
            ax.grid(True, color='#e7e7e7', lw=0.6)
            ax.set_xticks(TS)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors='#666666', labelsize=8)
            if ri == 0:
                ax.set_title(task, fontsize=10, color='#191919')
            if ci == 0:
                ax.set_ylabel(f'{arch} {v}\nmean test drop (pts)', fontsize=9, color='#666666')
            if ri == len(rows) - 1:
                ax.set_xlabel('T (passes)', fontsize=9, color='#666666')
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.suptitle('T4a: zero-shot loop damage (base - looped test accuracy), mean over 6 pairs and seeds 0-9',
                 y=0.995, fontsize=11, color='#191919')
    fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, 0.968), ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG + '.png', dpi=130)
    with open(FIG + '.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['arch', 'variant', 'task', 'method', 'T', 'mean_test_drop_pts'])
        wr.writerows(data)


# ----------------------------------------------------------------------------- T4b

def t4b(out):
    P = lambda *a: print(*a, file=out)
    rows = T.read_jsonl('t4ab_cut')
    P('\n' + '=' * 100)
    P('T4b: did the trained loop switch itself off?')
    P('=' * 100)
    errs = [r for r in rows if 'error' in r]
    P(f'rows: {len(rows)} (errors {len(errs)}); code identities: {sorted({r["code"] for r in rows})}')
    P(f'recorded rows came from code identities: {sorted({r["rec_code"] for r in rows})}')
    ok = [r for r in rows if r.get('match')]
    P(f'rebuild check (val, test, divergence flag; T1 also base val and step-0 val; T2 also train acc), exact: '
      f'{len(ok)}/{len(rows)} match')
    for src in ('T1', 'T2'):
        rs = [r for r in rows if r['source'] == src]
        P(f'  {src}: {sum(r["match"] for r in rs)}/{len(rs)} match')
    P(f"T = 1 output bit-equal to the wrapped base's forward: test {sum(r['cut_eq_base_test'] for r in ok)}/{len(ok)}, "
      f"val {sum(r['cut_eq_base_val'] for r in ok)}/{len(ok)}")
    zp = [r for r in rows if r.get('init_eq_base') is not None]
    P(f'zero-path nets at init: looped output at T_train bit-equal to the base: {sum(r["init_eq_base"] for r in zp)}/{len(zp)}'
      f' (nets with a zero-initialised path; T1 rep and T2 rep have no path and are not in this count)')
    P(f'test at T_train from the probe equals the recorded test: {sum(r["test_T_train_eq_rec"] for r in ok)}/{len(ok)}')
    P(f'diverged rebuilt runs: {sum(r["diverged"] for r in rows)}')

    groups = {}
    for r in ok:
        groups.setdefault((r['source'], r['arm'], r['task']), []).append(r)
    order = [(s, a, t) for s, a in (('T1', 'ft-loop'), ('T1', 'lo-loop'), ('T2', 'sc-loop')) for t in TASKS]

    def cfgname(r):
        return f"{r['variant']} ({r['i']},{r['j']}) T={r['T_train']}"

    P('\n--- Test accuracy by number of passes (mean over seeds 0-9); d(T) = test(T) - test(T_train), points')
    P('| source | arm | task | config | T=1 (cut) | T_train-1 | T_train | T_train+1 | T_train+3 | d(T=1) | d(T_train+1) | d(T_train+3) |')
    res = {}
    for key in order:
        rs = sorted(groups[key], key=lambda r: r['seed'])
        assert [r['seed'] for r in rs] == L.FINAL, key
        Ttr = rs[0]['T_train']
        acc = lambda t: [r['test_by_T'][str(t)] for r in rs]
        cols = []
        for t in (1, Ttr - 1, Ttr, Ttr + 1, Ttr + 3):
            cols.append(f'{np.mean(acc(t)):.4f}' if t >= 1 else '-')
        if Ttr - 1 == 1:
            cols[1] = '(= T=1)'
        dcut = pci([pts(a, b) for a, b in zip(acc(1), acc(Ttr))])
        dp1 = pci([pts(a, b) for a, b in zip(acc(Ttr + 1), acc(Ttr))])
        dp3 = pci([pts(a, b) for a, b in zip(acc(Ttr + 3), acc(Ttr))])
        res[key] = dict(rs=rs, dcut=dcut, Ttr=Ttr)
        P(f'| {key[0]} | {key[1]} | {key[2]} | {cfgname(rs[0])} | ' + ' | '.join(cols) +
          f' | {fmt(dcut)} | {fmt(dp1)} | {fmt(dp3)} |')
    P('T_train - 1 for T_train = 3 or 4 (descriptive): ' + '; '.join(
        f"{k[0]} {k[1]} {k[2]}: d(T_train-1) {fmt(pci([pts(r['test_by_T'][str(v['Ttr'] - 1)], r['test_by_T'][str(v['Ttr'])]) for r in v['rs']]))}"
        for k, v in res.items() if v['Ttr'] >= 3))

    P('\n--- HT12: T1 ft-loop picks, d = test(T=1) - test(T_train); marks only for picks with a path (add, lin, mlp)')
    P('Prediction: FAILS with |mean| < 0.5 (the loop was nearly switched off)')
    P('| task | pick | mean [95% CI] wins/n | mark | |mean| < 0.5 | prediction held |')
    for t in TASKS:
        v = res[('T1', 'ft-loop', t)]
        r0 = v['rs'][0]
        if r0['variant'] == 'rep':
            P(f"| {t} | {cfgname(r0)} | {fmt(v['dcut'])} | not marked (rep) | {abs(v['dcut']['mean']) < 0.5} | - |")
        else:
            mk = mark(v['dcut'])
            small = abs(v['dcut']['mean']) < 0.5
            P(f"| {t} | {cfgname(r0)} | {fmt(v['dcut'])} | {mk} | {small} | {mk == 'FAILS' and small} |")
    P('Descriptive (not part of HT12): T1 lo-loop picks, same d')
    for t in TASKS:
        v = res[('T1', 'lo-loop', t)]
        P(f"  {t} {cfgname(v['rs'][0])}: {fmt(v['dcut'])} (standard mark would be {mark(v['dcut'])})")

    P('\n--- HT13: T2 sc-loop picks, d = test(T_train) - test(T=1); prediction: WORKS on every task')
    P('| task | pick | mean [95% CI] wins/n | mark | test T_train | test T=1 |')
    for t in TASKS:
        v = res[('T2', 'sc-loop', t)]
        rs = v['rs']
        d = pci([pts(r['test_by_T'][str(v['Ttr'])], r['test_by_T']['1']) for r in rs])
        P(f"| {t} | {cfgname(rs[0])} | {fmt(d)} | {mark(d)} | {np.mean([r['test_by_T'][str(v['Ttr'])] for r in rs]):.4f} | "
          f"{np.mean([r['test_by_T']['1'] for r in rs]):.4f} |")

    # fresh-seed confirmation of HT13 (t4ab_fresh.py)
    fr = T.read_jsonl('t4ab_fresh')
    P('\n--- HT13 fresh-seed confirmation (seeds 10-19; SPEC.md "what would change the conclusions"; decided after HT13)')
    P(f'rows: {len(fr)} (errors {sum("error" in r for r in fr)}); code: {sorted({r["code"] for r in fr})}')
    rec_rows = [r for r in fr if r['recorded']]
    P(f'rebuilt runs equal to the T2 fresh rows (planted, global; val, test, train, divergence flag): '
      f'{sum(bool(r["match"]) for r in rec_rows)}/{len(rec_rows)}; new runs (digits2, digits10, no T2 fresh rows): '
      f'{sum(not r["recorded"] for r in fr)}')
    fin = [r for r in fr if not r['diverged']]
    P(f'diverged runs: {sum(r["diverged"] for r in fr)} ' +
      str([(r['task'], r['seed'], r['diverged_step']) for r in fr if r['diverged']]) +
      f'; non-diverged nets with T = 1 bit-equal to the base: {sum(r["cut_eq_base_test"] and r["cut_eq_base_val"] for r in fin)}/{len(fin)}'
      f'; probe test at T_train equals the run: {sum(r["test_T_train_eq_run"] for r in fr)}/{len(fr)}')
    P('| task | pick | mean [95% CI] wins/n | mark | test T_train | test T=1 | fp ratio (mean) |')
    for t in TASKS:
        rs = sorted([r for r in fr if r['task'] == t], key=lambda r: r['seed'])
        assert [r['seed'] for r in rs] == list(range(10, 20)), t
        Ttr = rs[0]['T_train']
        d = pci([pts(r['test_by_T'][str(Ttr)], r['test_by_T']['1']) for r in rs])
        fps = [r['fp_ratio'] for r in rs if not r['diverged'] and np.isfinite(r['fp_ratio'])]
        P(f"| {t} | {cfgname(rs[0])} | {fmt(d)} | {mark(d)} | {np.mean([r['test_by_T'][str(Ttr)] for r in rs]):.4f} | "
          f"{np.mean([r['test_by_T']['1'] for r in rs]):.4f} | {np.mean(fps):.3g} (n = {len(fps)} non-diverged nets) |")

    P('\n--- Path size and how much the feedback changes layer i input (test), mean over seeds [min, max]')
    P('fp ratio = |z_2 - z_1| / |z_1|; fb ratio = |c(u, z_{t-1}) - u| / |u| at pass 2 (and mean over passes 2..T_train)')
    P('| source | arm | task | config | path size (trained) | path size at init | fp ratio | fb ratio pass 2 | fb ratio, passes 2..T_train |')
    for key in order:
        rs = res[key]['rs']
        r0 = rs[0]
        mm = lambda xs: f'{np.mean(xs):.3g} [{np.min(xs):.3g}, {np.max(xs):.3g}]'
        if r0['variant'] == 'add':
            ps, pi = 'alpha ' + mm([r['path']['alpha'] for r in rs]), 'alpha ' + mm([r['init_path']['alpha'] for r in rs])
        elif r0['variant'] == 'lin':
            ps, pi = '|F|_F ' + mm([r['path']['F_fro'] for r in rs]), '|F|_F ' + mm([r['init_path']['F_fro'] for r in rs])
        elif r0['variant'] == 'mlp':
            ps = ('|G1|_F ' + mm([r['path']['G1_fro'] for r in rs]) + '; |G2|_F ' + mm([r['path']['G2_fro'] for r in rs])
                  + '; |c1| ' + mm([r['path']['c1_norm'] for r in rs]) + '; |c2| ' + mm([r['path']['c2_norm'] for r in rs]))
            pi = ('|G1|_F ' + mm([r['init_path']['G1_fro'] for r in rs]) + '; |G2|_F ' + mm([r['init_path']['G2_fro'] for r in rs]))
        else:
            ps, pi = 'none (rep)', '-'
        fb_all = [np.mean(r['fb_ratio']) for r in rs]
        P(f"| {key[0]} | {key[1]} | {key[2]} | {cfgname(r0)} | {ps} | {pi} | {mm([r['fp_ratio'] for r in rs])} | "
          f"{mm([r['fb_ratio_pass2'] for r in rs])} | {mm(fb_all)} |")
    nz = sum(r['fb_n_u_zero'] for r in ok)
    nfz = sum(r['fp_n_zero'] for r in ok)
    P(f'examples excluded for |u| = 0 (fb ratio): {nz}; for |z_1| = 0 (fp ratio): {nfz}; non-finite fp ratios: '
      f'{sum(not r["fp_finite"] for r in ok)}')

    P('\n--- Descriptive: per-pass relative change |z_{t+1} - z_t| / |z_t| for t = 1..T_train + 2 (mean over seeds)')
    for key in order:
        rs = res[key]['rs']
        traj = np.mean([r['zstep_rel'] for r in rs], axis=0)
        P(f"  {key[0]} {key[1]} {key[2]} {cfgname(rs[0])}: " + ' '.join(f'{x:.3f}' for x in traj))

    cur = T.read_jsonl('t4ab_curve')
    P('\n--- Exploratory (decided after the T4b table): test accuracy at every T = 1..8, mean over seeds (t4ab_curve.py)')
    P(f'rows: {len(cur)}; code: {sorted({r["code"] for r in cur})}; loaded weights reproduce the probe at T_train: '
      f'{sum(r["check_T_train"] for r in cur)}/{len(cur)}')
    P('| source | arm | task | config | ' + ' | '.join(f'T={t}' for t in range(1, 9)) + ' |')
    for src, arm in (('T1', 'ft-loop'), ('T1', 'lo-loop'), ('T2', 'sc-loop'), ('T2fresh', 'sc-loop')):
        for t in TASKS:
            rs = [r for r in cur if r['source'] == src and r['arm'] == arm and r['task'] == t]
            if not rs:
                continue
            means = [np.mean([r['test_by_T'][str(k)] for r in rs]) for k in range(1, 9)]
            cells = [(f'**{x:.4f}**' if k == rs[0]['T_train'] else f'{x:.4f}') for k, x in zip(range(1, 9), means)]
            P(f"| {src} | {arm} | {t} | {cfgname(rs[0])} | " + ' | '.join(cells) + ' |')
    P('(bold = T_train; T2fresh = seeds 10-19, planted includes the diverged seed 16 at chance for every T)')

    P('\n--- Costs of the rebuilt nets (from the rows; training MACs = 3 x MACs(T_train) x 64 x steps of the recorded run)')
    P('| source | arm | task | config | params | path params | trainable | MACs at T_train | MACs at T=1 | lr / steps | training MACs |')
    for key in order:
        r0 = res[key]['rs'][0]
        P(f"| {key[0]} | {key[1]} | {key[2]} | {cfgname(r0)} | {r0['params']:,} | {r0['path_params']:,} | {r0['trainable']:,} | "
          f"{r0['macs']:,} | {r0['macs_T1']:,} | {r0['lr']} / {r0['steps']} | {r0['train_macs']:.3g} |")
    return res


def main(argc: int, *argv: str) -> int:
    global FIGURES
    FIGURES = '--figures' in argv[1:]
    out = sys.stdout
    t4a(out)
    t4b(out)
    print('\nEXIT analyze 0', file=out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
