"""Review round 1 of E8b: recompute every number in RESULT_E8b.md from the JSONL records, with my own code.

Independent of code/e8b_analyze.py (I do not import it). Uses common.paired_ci (the protocol's CI) and reads:
results/e8b_tune.jsonl, e8b_final.jsonl, e8b_tables_{tune,final}.jsonl, e8b_diag_refit.jsonl, e7b_posthoc_{tune,final},
e6c_kfac, e7b_small, and verify/E7b_r2/extra_rival.jsonl.

Part A: the RESULT tables, regenerated in the RESULT's own row format, then compared line by line with the
markdown rows of RESULT_E8b.md (after removing bold markers). Prose numbers are printed with the RESULT's value.
Part B: every arm row's allocation re-derived from the recorded error tables with my own byte function, my own
greedy and my own (differently organised) exact DP; ranks, bits, bytes and predicted E compared with the row.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E8b_r1/recompute.py
Output: verify/E8b_r1/recompute_out.txt (also printed).
"""
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

OUT = []
TASKS = ['digits10', 'planted', 'global']
BETAS = [1 / 32, 0.05, 0.1]
BN = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1', 0.2: '0.2'}
BITS = [2, 3, 4, 8]
ARMS = [f'q{b}' for b in BITS] + [f'q{b}-refit' for b in BITS] + ['qmix', 'qmix-refit']
FINAL = list(range(10))
TUNE = [100, 101, 102]
GEN = []  # generated table rows (normalised) for the line-by-line comparison


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def gen(line):
    GEN.append(line)
    say(line)


def rd(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def res(name):
    return rd(os.path.join(ROOT, 'results', name + '.jsonl'))


def mark(ci):
    m, lo, hi = ci['mean'], ci['lo'], ci['hi']
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS, HURTS' if (m <= -0.5 and hi < 0) else 'FAILS'
    return 'UNCLEAR'


def word(ci):
    return mark(ci).split(',')[0]


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def pdiff(a, b):
    assert sorted(a) == FINAL and sorted(b) == FINAL, (sorted(a), sorted(b))
    return C.paired_ci([100.0 * (a[s] - b[s]) for s in FINAL])


def mn(d):
    return float(np.mean([d[s] for s in sorted(d)]))


# ----------------------------------------------------------------------------- own byte / allocation code

def budget_of(shapes, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes) + 1e-9))


def bias_of(shapes):
    return 4 * sum(m for m, _ in shapes)


def comp_bytes(m, n, b):
    if b == 'fp32':
        return 4 * (m + n)
    return -(-m * b // 8) + -(-n * b // 8) + 8


def my_greedy(spectra, costs, caps, avail):
    L = len(costs)
    r = [1] * L if sum(costs) <= avail else [0] * L
    used = sum(c * x for c, x in zip(costs, r))
    items = []
    for l in range(L):
        for k in range(r[l], caps[l]):
            items.append((-(float(spectra[l][k]) ** 2) / costs[l], l, k))
    items.sort()
    for _, l, k in items:
        if k == r[l] and used + costs[l] <= avail:
            r[l] += 1
            used += costs[l]
    return r, used


def my_dp(options, avail):
    """Exact-cost formulation: F[c] = min total error with total cost exactly c; answer min over c <= avail.
    options[l] = list of (cost, error, tag). Returns (indices, total error, cost)."""
    INF = math.inf
    F = np.full(avail + 1, INF)
    F[0] = 0.0
    back = []
    for opts in options:
        G = np.full(avail + 1, INF)
        arg = np.full(avail + 1, -1, dtype=np.int64)
        for i, (c, e, _) in enumerate(opts):
            if c > avail:
                continue
            cand = np.full(avail + 1, INF)
            cand[c:] = F[:avail + 1 - c] + e
            upd = cand < G
            G[upd] = cand[upd]
            arg[upd] = i
        back.append(arg)
        F = G
    cbest = int(np.argmin(F))  # first minimum
    tot = float(F[cbest])
    idx = [0] * len(options)
    c = cbest
    for l in reversed(range(len(options))):
        i = int(back[l][c])
        idx[l] = i
        c -= options[l][i][0]
    assert c == 0
    return idx, tot, cbest


def mix_opts(shapes, tab):
    out = []
    for (m, n), t in zip(shapes, tab):
        o = [(0, t['2'][0], (0, None))]
        for b in BITS:
            cb = comp_bytes(m, n, b)
            for r in range(1, len(t[str(b)])):
                o.append((r * cb, t[str(b)][r], (r, b)))
        out.append(o)
    return out


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    tun, fin = res('e8b_tune'), res('e8b_final')
    ttab, ftab = res('e8b_tables_tune'), res('e8b_tables_final')
    diag = res('e8b_diag_refit')
    e7f, e7t, e6c, small = res('e7b_posthoc_final'), res('e7b_posthoc_tune'), res('e6c_kfac'), res('e7b_small')
    ext = rd(os.path.join(ROOT, 'verify', 'E7b_r2', 'extra_rival.jsonl'))

    say('# E8b review round 1: recompute from the records\n')
    # ------------------------------------------------------------------ records
    say('## 1. Records')
    for name, rows in [('e8b_tune', tun), ('e8b_final', fin), ('e8b_tables_tune', ttab), ('e8b_tables_final', ftab),
                       ('e8b_diag_refit', diag)]:
        say(f"- {name}: {len(rows)} rows, kinds {dict(Counter(r['kind'] for r in rows))}, codes "
            f"{sorted(set(r.get('code') for r in rows))}, error rows {sum('error' in r for r in rows)}")
    armF = [r for r in fin if r['kind'] == 'arm']
    armT = [r for r in tun if r['kind'] == 'arm']
    say(f'- arm rows: final {len(armF)}, tune {len(armT)}; total {len(armF) + len(armT)} (RESULT: 2340)')
    keyc = Counter((r['task'], r['seed'], r['mode'], r['beta'], r['arm']) for r in armF + armT)
    say(f'- duplicate arm keys: {sum(v > 1 for v in keyc.values())}')
    say(f"- tune arm rows with a test value: {sum(r.get('test') is not None for r in armT)} (must be 0)")
    pick_pos = [i for i, r in enumerate(fin) if r['kind'] == 'pick']
    first_other = min(i for i, r in enumerate(fin) if r['kind'] != 'pick')
    say(f'- pick rows in e8b_final: {len(pick_pos)}, positions {min(pick_pos)}-{max(pick_pos)}; first non-pick row at '
        f'{first_other}; pick time {fin[0]["t"]}, first final arm row time '
        f'{min(r["t"] for r in armF)}; last tune row time {max(r["t"] for r in tun)}')

    TE = defaultdict(dict)
    VF = defaultdict(dict)
    VT = defaultdict(dict)
    RF = {}
    for r in armF:
        k = (r['task'], r['mode'], r['beta'], r['arm'])
        TE[k][r['seed']] = r['test']
        VF[k][r['seed']] = r['val']
        RF[k + (r['seed'],)] = r
    for r in armT:
        VT[(r['task'], r['mode'], r['beta'], r['arm'])][r['seed']] = r['val']
    picks = {(p['task'], p['mode'], p['beta']): p for p in fin if p['kind'] == 'pick'}

    # ------------------------------------------------------------------ checks 1-3 from records (own comparisons)
    say('\n## 2. Built-in checks re-done from the records')
    dense7 = {(r['task'], r['seed']): r['test'] for r in e7f if r['kind'] == 'full'}
    dense6 = {(r['task'], r['seed']): r['test'] for r in e6c if r['kind'] == 'full'}
    dense7t = {(r['task'], r['seed']): r['val'] for r in e7t if r['kind'] == 'full'}
    fullF = [r for r in fin if r['kind'] == 'full']
    fullT = [r for r in tun if r['kind'] == 'full']
    say(f"- check 1: final dense test == E7b {sum(r['test'] == dense7[(r['task'], r['seed'])] for r in fullF)}/"
        f"{len(fullF)}, == E6c {sum(r['test'] == dense6[(r['task'], r['seed'])] for r in fullF)}/{len(fullF)}; "
        f"tune dense val == E7b {sum(r['val'] == dense7t[(r['task'], r['seed'])] for r in fullT)}/{len(fullT)}")
    e7idx = {}
    for rows, ph in [(e7f, 'final'), (e7t, 'tune')]:
        for r in rows:
            if r['kind'] == 'posthoc':
                e7idx[(ph, r['task'], r['seed'], r['beta'], r['arm'])] = r
    for ph, arows, acc in [('final', armF, 'test'), ('tune', armT, 'val')]:
        for beta in BETAS:
            for b in (4, 8):
                ok, n = 0, 0
                for r in arows:
                    if r['mode'] != 'weights' or r['beta'] != beta or r['arm'] != f'q{b}':
                        continue
                    ref = e7idx[(ph, r['task'], r['seed'], beta, f'seed+kfac-dW-q{b}')]
                    n += 1
                    ok += (ref['ranks'] == r['ranks'] and ref['bytes'] == r['bytes'] and ref[acc] == r[acc]
                           and (ph == 'tune' or ref['val'] == r['val']))
                say(f'- check 2 {ph} beta {BN[beta]} q{b}: ranks, bytes, val' + (' and test' if ph == 'final' else '') +
                    f' equal E7b row {ok}/{n}')
    # bytes recomputed from ranks/bits/shapes with my own function
    shapes_of = {}
    for t in ttab + ftab:
        shapes_of[(t['task'], t['seed'])] = [tuple(s) for s in t['shapes']]
    nbad, over = 0, 0
    for r in armF + armT:
        sh = shapes_of[(r['task'], r['seed'])]
        fb = sum(rr * comp_bytes(m, n, bb) for rr, bb, (m, n) in zip(r['ranks'], r['bits'], sh) if rr > 0)
        bud = budget_of(sh, r['beta'])
        bias = bias_of(sh) if r['mode'] == 'all' else 0
        tot = 8 + fb + bias
        nbad += (fb != r['factor_bytes'] or tot != r['bytes'] or bud != r['budget'])
        over += tot > bud
        if any((rr > 0) != (bb is not None) for rr, bb in zip(r['ranks'], r['bits'])):
            nbad += 1
    say(f'- check 3 (own byte function, seed 8 bytes + factors + biases in all mode): rows whose bytes/budget differ '
        f'from the record {nbad}; rows over budget {over} of {len(armF) + len(armT)}')
    say(f'- budgets: ' + '; '.join(f"{t} {BN[b]} {budget_of(shapes_of[(t, 0)], b)}" for t in TASKS for b in BETAS)
        + f"; bias bytes digits10 {bias_of(shapes_of[('digits10', 0)])}, planted {bias_of(shapes_of[('planted', 0)])}")
    say('- one 64x64 component at b = 2/3/4/8: ' + '/'.join(str(comp_bytes(64, 64, b)) for b in BITS) +
        '; one 10x64: ' + '/'.join(str(comp_bytes(10, 64, b)) for b in BITS) +
        '; one 1x64: ' + '/'.join(str(comp_bytes(1, 64, b)) for b in BITS))

    nq = [r for r in tun + fin if r['kind'] == 'check_dp_noquant']
    strict = [r for r in nq if r['rel_gain'] > 1e-12]
    say(f"- check 4 (records): {sum(r['dp_le_greedy'] for r in nq)}/{len(nq)} DP <= greedy; strictly lower {len(strict)}; "
        f"max gain {100 * max(r['rel_gain'] for r in nq):.1f}%; per cost " +
        ', '.join(f"{c} {sum(1 for r in strict if r['cost'] == c)}/{sum(1 for r in nq if r['cost'] == c)}"
                  for c in ['fp32', 'b8', 'b4', 'b3', 'b2']) +
        f"; measured vs tail max rel {max(r['measured_rel_diff'] for r in nq):.1e}")
    top = max(nq, key=lambda r: r['rel_gain'])
    say(f"  largest: {top['phase']} {top['task']} seed {top['seed']} {top['mode']} {top['beta_name']} {top['cost']} "
        f"greedy {top['greedy_ranks']} DP {top['dp_ranks']} gain {100 * top['rel_gain']:.1f}%")
    ls = [r for r in tun + fin if r['kind'] == 'check_refit_lstsq']
    say(f"- refit vs lstsq (records): {len(ls)} nets, V max rel {max(r['max_rel_diff'] for r in ls):.2e}, objective "
        f"{max(r['obj_rel_diff'] for r in ls):.2e}, layers {sorted(set(r['layer'] for r in ls))}")
    mono = [r for r in tun + fin if r['kind'] == 'check_refit_mono']
    per = Counter()
    for r in mono:
        per[(r['task'], r['violations'])] += 1
    say(f"- refit mono (records): violations {sum(r['violations'] for r in mono)} of {sum(r['n_pairs'] for r in mono)}; "
        f"(task, violations) -> nets: {dict(per)}")
    dk = Counter(r.get('kind') for r in diag)
    say(f'- diag rows kinds {dict(dk)}')
    cells = [r for r in diag if r.get('kind') in ('cell', 'viol_cell', 'violation')]
    if cells:
        say(f"  diag cells: {len(cells)}; layers {Counter(r.get('layer') for r in cells)}; r {Counter(r.get('r') for r in cells)}; "
            f"b {Counter(r.get('b') for r in cells)}")

    # ------------------------------------------------------------------ picks (own)
    say('\n## 3. Picks re-made from the tune rows (own code)')
    nval = {}
    for t in TASKS:
        nval[t] = len(C.TASKS[t](100)['yva'])
    say(f'- val sizes: {nval}')
    mism = 0
    alt = {}
    for (task, mode, beta), p in sorted(picks.items(), key=lambda kv: (TASKS.index(kv[0][0]), kv[0][1], kv[0][2])):
        means = {a: float(np.mean([VT[(task, mode, beta, a)][s] for s in TUNE])) for a in ARMS}
        cnt = {a: sum(int(round(VT[(task, mode, beta, a)][s] * nval[task])) for s in TUNE) for a in ARMS}
        for a in ARMS:  # counts are exact integers
            for s in TUNE:
                x = VT[(task, mode, beta, a)][s] * nval[task]
                assert abs(x - round(x)) < 1e-3
        for key, cands in [('best_fixed', ARMS[:4]), ('best_fixed_refit', ARMS[4:8]), ('he8_best', ARMS)]:
            bf = None
            for a in cands:
                if bf is None or means[a] > means[bf]:
                    bf = a
            top = max(cnt[a] for a in cands)
            bc = [a for a in cands if cnt[a] == top][0]
            if bf != p[key]:
                mism += 1
                say(f'  MISMATCH float pick {task} {mode} {BN[beta]} {key}: mine {bf}, recorded {p[key]}')
            if bc != p[key]:
                alt[(task, mode, beta, key)] = bc
                say(f'  count-tie: {task} {mode} {BN[beta]} {key}: recorded {p[key]} (count {cnt[p[key]]}, mean '
                    f'{means[p[key]]!r}); count rule -> {bc} (count {cnt[bc]}, mean {means[bc]!r}); tied '
                    f'{[a for a in cands if cnt[a] == top]}')
        for a in ARMS:
            if abs(p['val_means'][a] - means[a]) > 0:
                mism += 1
    say(f'- float-mean picks that differ from the recorded picks: {mism} (18 cells x 3 picks)')
    say(f'- cells where the count rule (earliest arm among equal correct counts) differs: {len(alt)}')

    def bfr(task, mode, beta, refit):
        return TE[(task, mode, beta, picks[(task, mode, beta)]['best_fixed_refit' if refit else 'best_fixed'])]

    # ------------------------------------------------------------------ HE6
    say('\n## 4. HE6')
    he6 = {}
    for task in TASKS:
        a, b = TE[(task, 'weights', 0.05, 'qmix-refit')], bfr(task, 'weights', 0.05, True)
        ci = pdiff(a, b)
        he6[task] = ci
        gen(f"| {task} | {picks[(task, 'weights', 0.05)]['best_fixed_refit']} | {mn(a):.3f} | {mn(b):.3f} | {fmt(ci)} | "
            f"{mark(ci)} | {'yes' if word(ci) == 'UNCLEAR' else 'no'} |")
    for (task, mode, beta, key), a2 in alt.items():
        if mode == 'weights' and beta == 0.05 and key == 'best_fixed_refit':
            ci = pdiff(TE[(task, mode, beta, 'qmix-refit')], TE[(task, mode, beta, a2)])
            say(f'  HE6 {task} with count-rule pick {a2}: {fmt(ci)} {mark(ci)} (prediction UNCLEAR met: '
                f'{word(ci) == "UNCLEAR"})')
    # all three count-tied arms of HE8's digits10 0.05 cell, and any other arm reading
    for a2 in ['q3-refit', 'q4-refit']:
        ci = pdiff(TE[('digits10', 'weights', 0.05, 'qmix-refit')], TE[('digits10', 'weights', 0.05, a2)])
        say(f'  HE6 digits10 qmix-refit - {a2}: {fmt(ci)} {mark(ci)}')

    # ------------------------------------------------------------------ HE7
    say('\n## 5. HE7')
    for b in (3, 2):
        for task in TASKS:
            a, c = TE[(task, 'weights', 0.05, f'q{b}-refit')], TE[(task, 'weights', 0.05, f'q{b}')]
            ci = pdiff(a, c)
            gen(f"| q{b}-refit - q{b} | {task} | {mn(a):.3f} | {mn(c):.3f} | {fmt(ci)} | {mark(ci)} | "
                f"{'yes' if word(ci) == 'WORKS' else 'no'} |")
    # rank equality of q{b} and q{b}-refit
    neq = sum(RF[(t, m_, be, f'q{b}', s)]['ranks'] != RF[(t, m_, be, f'q{b}-refit', s)]['ranks']
              for t in TASKS for m_ in ('weights', 'all') for be in BETAS for b in BITS for s in FINAL)
    say(f'- q(b)-refit ranks differ from q(b) ranks in {neq} final rows (must be 0)')

    # ------------------------------------------------------------------ HE8
    say('\n## 6. HE8')
    SD = defaultdict(dict)
    SDr = defaultdict(list)
    for r in small:
        if r['kind'] == 'final':
            SD[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
            SDr[(r['task'], r['beta'], r['arm'])].append(r)
    sdpick = {(r['task'], r['beta'], r['arm']): r for r in small if r['kind'] == 'pick'}
    for k, rows in SDr.items():
        cfg = {(r['width'], r['lr'], r['steps'], r['bytes'], r['bias_bytes'], r['budget']) for r in rows}
        p = sdpick[k]
        if len(cfg) != 1 or len(rows) != 10 or list(cfg)[0][:3] != (p['width'], p['lr'], p['steps']):
            say(f'  RIVAL ROW PROBLEM {k}: {cfg} pick {(p["width"], p["lr"], p["steps"])}')
    say(f'- rival rows: every (task, beta, arm) has 10 final rows of one config equal to E7b pick row: checked '
        f'{len(SDr)} groups (problems printed above if any)')
    PRED8 = {'digits10': 'WORKS', 'planted': 'UNCLEAR', 'global': 'FAILS'}
    for beta in (0.05, 1 / 32):
        for task in TASKS:
            p = picks[(task, 'weights', beta)]['he8_best']
            a = TE[(task, 'weights', beta, p)]
            s = SD[(task, beta, 'small-dense')]
            r0 = SDr[(task, beta, 'small-dense')][0]
            ci = pdiff(a, s)
            gen(f"| {BN[beta]} | {task} | {p} | {mn(a):.3f} | {r0['width']}, {r0['lr']}, {r0['steps']} | {mn(s):.3f} | "
                f"{fmt(ci)} | {mark(ci)} | {'yes' if word(ci) == PRED8[task] else 'no'} |")
    for a2 in ['q3-refit', 'qmix-refit']:
        ci = pdiff(TE[('digits10', 'weights', 0.05, a2)], SD[('digits10', 0.05, 'small-dense')])
        say(f'  HE8 digits10 0.05 with {a2}: {fmt(ci)} {mark(ci)}')

    say('\n## 4.1 secondary rivals')
    EXT = defaultdict(dict)
    EXTc = defaultdict(set)
    for r in ext:
        if r['kind'] == 'extended_rival':
            EXT[r['task']][r['seed']] = r['test']
            EXTc[r['task']].add((r['width'], r['lr'], r['steps'], r['beta']))
    say(f'- extended rival configs: {dict(EXTc)}')
    for beta in (0.05, 1 / 32):
        for task in TASKS:
            p = picks[(task, 'weights', beta)]['he8_best']
            s = SD[(task, beta, 'small-dense-q8')]
            r0 = SDr[(task, beta, 'small-dense-q8')][0]
            ci = pdiff(TE[(task, 'weights', beta, p)], s)
            gen(f"| {BN[beta]} | {task} | small-dense-q8 ({r0['width']}, {r0['lr']}, {r0['steps']}) | {mn(s):.3f} | "
                f"{fmt(ci)} | {mark(ci)} |")
    for task in ('planted', 'global'):
        p = picks[(task, 'weights', 0.05)]['he8_best']
        ci = pdiff(TE[(task, 'weights', 0.05, p)], EXT[task])
        w, lr, st, _ = list(EXTc[task])[0]
        say(f"| 0.05 | {task} | longer small-dense ({w}, {lr}, {st}) | {mn(EXT[task]):.3f} | {fmt(ci)} | {mark(ci)} |")
    q8g = SD[('global', 0.05, 'small-dense-q8')]
    say(f'- small-dense-q8 global 0.05 per seed: {[round(q8g[s], 3) for s in FINAL]}')

    say('\n## 4.2 all-bytes')
    for beta in (0.05, 1 / 32):
        for task in TASKS:
            p = picks[(task, 'all', beta)]['he8_best']
            a = TE[(task, 'all', beta, p)]
            tb = np.mean([RF[(task, 'all', beta, p, s)]['bytes'] for s in FINAL])
            bud = RF[(task, 'all', beta, p, 0)]['budget']
            r0 = SDr[(task, beta, 'small-dense')][0]
            s = SD[(task, beta, 'small-dense')]
            ci = pdiff(a, s)
            gen(f"| {BN[beta]} | {task} | {p} | {tb:.0f} / {bud} | {mn(a):.3f} | {r0['bytes'] + r0['bias_bytes']} | "
                f"{mn(s):.3f} | {fmt(ci)} | {mark(ci)} |")
            r8 = SDr[(task, beta, 'small-dense-q8')][0]
            ci8 = pdiff(a, SD[(task, beta, 'small-dense-q8')])
            say(f"  vs small-dense-q8: total {r8['bytes'] + r8['bias_bytes']} (budget {r8['budget']}) {fmt(ci8)} {mark(ci8)}")

    # ------------------------------------------------------------------ 4.3
    say('\n## 4.3 every arm, mean test')
    dense = {t: {s: dense7[(t, s)] for s in FINAL} for t in TASKS}
    say('- dense means: ' + ', '.join(f'{t} {mn(dense[t]):.3f}' for t in TASKS))
    for mode in ('weights', 'all'):
        say(f'(mode {mode})')
        for arm in ARMS + ['best-fixed (pick)', 'best-fixed-refit (pick)', 'small-dense (E7b)', 'small-dense-q8 (E7b)']:
            if mode == 'all' and arm.startswith('small'):
                continue
            cells = []
            for task in TASKS:
                for beta in BETAS:
                    if arm in ARMS:
                        d = TE[(task, mode, beta, arm)]
                    elif arm.startswith('best-fixed-refit'):
                        d = bfr(task, mode, beta, True)
                    elif arm.startswith('best-fixed'):
                        d = bfr(task, mode, beta, False)
                    else:
                        d = SD[(task, beta, arm.split(' ')[0])]
                    cells.append(f'{mn(d):.3f}')
            line = f'| {arm} | ' + ' | '.join(cells) + ' |'
            if mode == 'weights':
                gen(line)
            else:
                say(line)

    # ------------------------------------------------------------------ 4.4
    say('\n## 4.4 HE6 / HE7 at other betas (weights)')
    for beta in (1 / 32, 0.1):
        cells = []
        for task in TASKS:
            ci = pdiff(TE[(task, 'weights', beta, 'qmix-refit')], bfr(task, 'weights', beta, True))
            cells.append(f'{fmt(ci)[:fmt(ci).rfind(" ")]} {mark(ci)}')
        gen(f'| qmix-refit - best-fixed-refit | {BN[beta]} | ' + ' | '.join(cells) + ' |')
    for b in (3, 2):
        for beta in (1 / 32, 0.1):
            cells = []
            for task in TASKS:
                ci = pdiff(TE[(task, 'weights', beta, f'q{b}-refit')], TE[(task, 'weights', beta, f'q{b}')])
                cells.append(f'{fmt(ci)[:fmt(ci).rfind(" ")]} {mark(ci)}')
            gen(f'| q{b}-refit - q{b} | {BN[beta]} | ' + ' | '.join(cells) + ' |')
    cnt = Counter()
    for beta in BETAS:
        for task in TASKS:
            ci = pdiff(TE[(task, 'weights', beta, 'qmix-refit')], bfr(task, 'weights', beta, True))
            cnt[mark(ci)] += 1
    say(f'- qmix-refit - best-fixed-refit over 9 weights cells: {dict(cnt)}')
    q8w = []
    for beta in BETAS:
        for task in TASKS:
            for mode in ('weights', 'all'):
                ci = pdiff(TE[(task, mode, beta, 'q8-refit')], TE[(task, mode, beta, 'q8')])
                q8w.append((abs(ci['mean']), mark(ci)))
    say(f'- q8-refit - q8: max |mean| {max(x[0] for x in q8w):.2f} points; marks {Counter(x[1] for x in q8w)}')

    # ------------------------------------------------------------------ 4.5
    say('\n## 4.5 chosen (r_l, b_l), qmix-refit weights')
    for task in TASKS:
        for beta in BETAS:
            rows = [RF[(task, 'weights', beta, 'qmix-refit', s)] for s in FINAL]
            parts = []
            for l in range(6):
                bc = Counter(r['bits'][l] for r in rows)
                parts.append(f"{np.mean([r['ranks'][l] for r in rows]):.1f} (" +
                             ', '.join(f"{'r0' if k is None else str(k) + 'b'} x{v}" for k, v in
                                       sorted(bc.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))) + ')')
            nmix = sum(len({b for b in r['bits'] if b is not None}) > 1 for r in rows)
            line = f'| {task} | {BN[beta]} | ' + ' | '.join(parts) + ' |'
            if beta == 0.05:
                gen(line)
            else:
                say(line)
            say(f'    nets with more than one precision: {nmix}/10')

    # ------------------------------------------------------------------ 4.6
    say('\n## 4.6 headroom')
    for task in TASKS:
        cells = []
        for beta in [1 / 32, 0.05, 0.1, 0.2]:
            cells.append(fmt(pdiff(dense[task], SD[(task, beta, 'small-dense')])))
        gen(f'| {task} | ' + ' | '.join(cells) + ' |')
    for task in TASKS:
        for beta in BETAS:
            p = picks[(task, 'weights', beta)]['he8_best']
            ci = pdiff(TE[(task, 'weights', beta, p)], dense[task])
            say(f'- best E8b arm ({p}) - dense, {task} {BN[beta]}: {fmt(ci)} {mark(ci)}')

    # ------------------------------------------------------------------ 4.7 and 5
    say('\n## 4.7 / 5 exploratory and costs')
    from scipy.stats import spearmanr
    for task in TASKS:
        for beta in BETAS:
            rh = []
            for s in FINAL:
                pe = [RF[(task, 'weights', beta, a, s)]['pred_E'] for a in ARMS]
                va = [RF[(task, 'weights', beta, a, s)]['val'] for a in ARMS]
                rh.append(float(spearmanr(pe, va).statistic))
            bk = picks[(task, 'weights', beta)]['best_fixed_refit']
            gain = np.mean([1 - RF[(task, 'weights', beta, 'qmix-refit', s)]['pred_E'] /
                            RF[(task, 'weights', beta, bk, s)]['pred_E'] for s in FINAL])
            say(f'- {task} {BN[beta]}: Spearman median {np.median(rh):+.2f}; qmix-refit pred E below best-fixed-refit by '
                f'{100 * gain:.1f}%')
    for task in TASKS:
        for beta in BETAS:
            parts = []
            for a in ARMS:
                rows = [RF[(task, 'weights', beta, a, s)] for s in FINAL]
                parts.append(f"{a} bytes {np.mean([r['bytes'] for r in rows]):.0f} left "
                             f"{np.mean([r['leftover'] for r in rows]):.1f} values {np.mean([r['values'] for r in rows]):.0f} "
                             f"E/E0 {np.mean([r['pred_E'] / r['E0'] for r in rows]):.4f}")
            say(f'- {task} {BN[beta]}: ' + '; '.join(parts))
    lo = [RF[(t, 'weights', 0.05, a, s)]['leftover'] for t in TASKS for a in ARMS for s in FINAL]
    say(f'- leftover at 0.05 (weights) per row: min {min(lo)}, max {max(lo)}; arm-mean bytes range per task: ' +
        '; '.join(f"{t} {min(np.mean([RF[(t, 'weights', 0.05, a, s)]['bytes'] for s in FINAL]) for a in ARMS):.0f}-"
                  f"{max(np.mean([RF[(t, 'weights', 0.05, a, s)]['bytes'] for s in FINAL]) for a in ARMS):.0f}"
                  for t in TASKS))
    tsec = [r['secs'] for r in armF]
    say(f'- arm secs median {np.median(tsec):.3f}; table secs median '
        f"{np.median([r['table_secs'] for r in mono]):.2f}")
    for t in TASKS:
        for b in (1 / 32, 0.05):
            p = sdpick[(t, b, 'small-dense')]
            say(f"- small-dense {t} {BN[b]}: width {p['width']} lr {p['lr']} steps {p['steps']} bytes {p['bytes']}")

    # ------------------------------------------------------------------ line-by-line comparison with the RESULT
    say('\n## 7. Generated rows vs RESULT_E8b.md rows')
    with open(os.path.join(ROOT, 'RESULT_E8b.md')) as f:
        res_lines = [l.rstrip('\n') for l in f]

    def norm(s):
        s = s.replace('**', '')
        s = re.sub(r'\s+', ' ', s)
        s = s.replace('width ', '').replace('lr ', '').replace(' steps', '')
        return s.strip()

    def nums(s):
        return re.findall(r'[-+]?\d+\.\d+|[-+]?\d+', s)

    res_rows = [norm(l) for l in res_lines if l.startswith('|')]

    def cells(s):
        return [c.strip() for c in s.strip('|').split('|')]

    matched, miss = 0, []
    for g in GEN:
        gc = cells(norm(g))
        found = False
        for rr in res_rows:
            rc = cells(rr)
            if len(rc) != len(gc):
                continue
            # cell-by-cell equality; the RESULT leaves the first cell blank on continuation rows
            if gc == rc or (rc[0] == '' and gc[1:] == rc[1:]):
                found = True
                break
        matched += found
        if not found:
            miss.append(g)
    say(f'- generated rows: {len(GEN)}; equal cell by cell to a RESULT row: {matched}; not found: {len(miss)}')
    for g in miss:
        say(f'  NOT FOUND: {g}')

    # ------------------------------------------------------------------ Part B: allocations from the tables
    say('\n## 8. Part B: every arm row re-derived from the recorded error tables (own greedy, own DP, own bytes)')
    tabs = {(t['phase'], t['task'], t['seed']): t for t in ttab + ftab}
    nrow, bad, tie, pe_gap = 0, [], 0, 0.0
    for r in armF + armT:
        t = tabs[(r['phase'], r['task'], r['seed'])]
        sh = [tuple(s) for s in t['shapes']]
        avail = budget_of(sh, r['beta']) - 8 - (bias_of(sh) if r['mode'] == 'all' else 0)
        tab = t['refit'] if r['arm'].endswith('-refit') else t['plain']
        caps = [min(m, n) for m, n in sh]
        if r['arm'].startswith('qmix'):
            opts = mix_opts(sh, tab)
            idx, tot, used = my_dp(opts, avail)
            ranks = [opts[l][i][2][0] for l, i in enumerate(idx)]
            bits = [opts[l][i][2][1] for l, i in enumerate(idx)]
            pe = tot
        else:
            b = int(r['arm'][1:].split('-')[0])
            costs = [comp_bytes(m, n, b) for m, n in sh]
            ranks, used = my_greedy(t['spectra'], costs, caps, avail)
            bits = [b if x > 0 else None for x in ranks]
            pe = sum(tab['2'][0] if x == 0 else tab[str(b)][x] for tab, x in zip(tab, ranks))
        nrow += 1
        gap = abs(pe - r['pred_E']) / r['pred_E']
        pe_gap = max(pe_gap, gap)
        fb = sum(x * comp_bytes(m, n, bb) for x, bb, (m, n) in zip(ranks, bits, sh) if x > 0)
        if ranks != r['ranks'] or bits != r['bits'] or fb != r['factor_bytes']:
            if r['arm'].startswith('qmix') and gap < 1e-12:
                tie += 1
            else:
                bad.append((r['phase'], r['task'], r['seed'], r['mode'], r['beta_name'], r['arm'], ranks, bits,
                            r['ranks'], r['bits'], pe, r['pred_E']))
    say(f'- rows re-derived: {nrow}; allocation differs with a different predicted E: {len(bad)}; differs at equal '
        f'predicted E (tie): {tie}; max relative gap of predicted E {pe_gap:.1e}')
    for b in bad[:10]:
        say(f'  DIFF {b}')
    # qmix optimality vs every fixed arm in the same table family (all rows)
    say('\nEXIT 0')
    with open(os.path.join(HERE, 'recompute_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
