"""Review round 1 of E8b: extra checks (reviewer's; no verdict is re-made here).

A. Exact values of every primary difference (HE6, HE7, HE8) and their distance to the mark thresholds; marks
   recomputed from integer correct counts (k = acc x n_test) to rule out float artefacts.
B. DP exactness on real error tables: options restricted to r <= 2 per layer (9 options per layer, 6 layers,
   531441 combinations), brute force against the builder's e8b_lib.dp_alloc and my DP, many budgets, plain and
   refit, tuning and final nets.
C. The tied pick (digits10, weights, beta 0.05): per-seed val counts of the tied arms.
D. Check 4: of the cells where the DP's sigma^2 tail beats greedy's, how many leave a layer at rank 0 that greedy
   kept at rank >= 1 (the RESULT says "mainly by dropping greedy's rank-1 floor").
E. Context for HE6 at digits10 0.1 (WORKS): qmix-refit against every fixed refit arm on test (exploratory).
F. The diagnostic ranges quoted in RESULT section 4.7.
G. Metadata bytes not counted (ranks, per-layer precision): rows that would go over budget if counted.
H. Exploratory: K-FAC predicted E against the actual training-loss increase (train data only, 1024 examples;
   no val or test read), digits10 / planted / global at beta 0.05, final seeds 0-9, all 10 arms.

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E8b_r1/extra.py
Output: verify/E8b_r1/extra_out.txt, verify/E8b_r1/extra_kfac_loss.jsonl
"""
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun as RR  # noqa: E402  (puts code/ on sys.path)
import common as C  # noqa: E402
import e8b_lib as Q  # noqa: E402  (only to test the builder's dp_alloc)

OUT = []
TASKS = ['digits10', 'planted', 'global']
ARMS = RR.ARMS
FINAL = list(range(10))


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def mark(m, lo, hi):
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS, HURTS' if (m <= -0.5 and hi < 0) else 'FAILS'
    return 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    fin = C.read_jsonl('e8b_final')
    tun = C.read_jsonl('e8b_tune')
    small = C.read_jsonl('e7b_small')
    TE = defaultdict(dict)
    R = {}
    for r in fin:
        if r['kind'] == 'arm':
            TE[(r['task'], r['mode'], r['beta'], r['arm'])][r['seed']] = r['test']
            R[(r['task'], r['mode'], r['beta'], r['arm'], r['seed'])] = r
    picks = {(p['task'], p['mode'], p['beta']): p for p in fin if p['kind'] == 'pick'}
    SD = defaultdict(dict)
    for r in small:
        if r['kind'] == 'final':
            SD[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
    ntest = {t: len(C.TASKS[t](0)['yte']) for t in TASKS}
    nval = {t: len(C.TASKS[t](0)['yva']) for t in TASKS}
    say(f'test sizes {ntest}; val sizes {nval}')

    # ------------------------------------------------------------------ A
    say('\n## A. Exact primary differences (points), float and integer-count versions')

    def exact(label, task, a, b):
        d = [100.0 * (a[s] - b[s]) for s in FINAL]
        ci = C.paired_ci(d)
        ka = {s: a[s] * ntest[task] for s in FINAL}
        kb = {s: b[s] * ntest[task] for s in FINAL}
        assert all(abs(ka[s] - round(ka[s])) < 1e-2 and abs(kb[s] - round(kb[s])) < 1e-2 for s in FINAL)
        di = [100.0 * (round(ka[s]) - round(kb[s])) / ntest[task] for s in FINAL]
        ci2 = C.paired_ci(di)
        m1, m2 = mark(ci['mean'], ci['lo'], ci['hi']), mark(ci2['mean'], ci2['lo'], ci2['hi'])
        near = min(abs(ci['mean'] - 0.5), abs(ci['mean'] + 0.5), abs(ci['lo']), abs(ci['hi'] - 0.5), abs(ci['hi']))
        say(f"- {label}: mean {ci['mean']:.6f} lo {ci['lo']:.6f} hi {ci['hi']:.6f} -> {m1}; integer counts: mean "
            f"{ci2['mean']:.6f} lo {ci2['lo']:.6f} hi {ci2['hi']:.6f} -> {m2}; nearest threshold distance {near:.4f}"
            + ('  <-- MARK DIFFERS' if m1 != m2 else ''))
        return ci

    for t in TASKS:
        p = picks[(t, 'weights', 0.05)]['best_fixed_refit']
        exact(f'HE6 {t} qmix-refit - {p}', t, TE[(t, 'weights', 0.05, 'qmix-refit')], TE[(t, 'weights', 0.05, p)])
    exact('HE6 digits10 qmix-refit - q3-refit (count-tie pick)', 'digits10', TE[('digits10', 'weights', 0.05, 'qmix-refit')],
          TE[('digits10', 'weights', 0.05, 'q3-refit')])
    for b in (3, 2):
        for t in TASKS:
            exact(f'HE7 {t} q{b}-refit - q{b}', t, TE[(t, 'weights', 0.05, f'q{b}-refit')], TE[(t, 'weights', 0.05, f'q{b}')])
    for beta in (0.05, 1 / 32):
        for t in TASKS:
            p = picks[(t, 'weights', beta)]['he8_best']
            exact(f'HE8 {t} {beta:.4g} {p} - small-dense', t, TE[(t, 'weights', beta, p)], SD[(t, beta, 'small-dense')])
    # secondary cells printed close to a threshold in the RESULT
    for beta in (1 / 32, 0.1):
        exact(f'4.4 global q3-refit - q3 beta {beta:.4g}', 'global', TE[('global', 'weights', beta, 'q3-refit')],
              TE[('global', 'weights', beta, 'q3')])

    # ------------------------------------------------------------------ B
    say('\n## B. DP exactness on real error tables (r <= 2 per layer, brute force over all combinations)')
    tabs = C.read_jsonl('e8b_tables_tune') + C.read_jsonl('e8b_tables_final')
    nets = [t for t in tabs if t['seed'] in (100, 0, 1)]
    ncase, nbad_b, nbad_m, n_nonzero = 0, 0, 0, 0
    t0 = time.time()
    for t in nets:
        sh = [tuple(s) for s in t['shapes']]
        for kind in ('plain', 'refit'):
            opts = []
            for (m, n), tab in zip(sh, t[kind]):
                o = [(0, tab['2'][0], (0, None))]
                for b in RR.BITS:
                    for r in (1, 2):
                        if r >= len(tab[str(b)]):
                            continue
                        o.append((r * RR.cbytes(m, n, b), tab[str(b)][r], (r, b)))
                opts.append(o)
            costs = np.array([0])
            errs = np.array([0.0])
            for o in opts:
                c = np.array([x[0] for x in o])
                e = np.array([x[1] for x in o])
                costs = (costs[:, None] + c[None, :]).reshape(-1)
                errs = (errs[:, None] + e[None, :]).reshape(-1)
            maxc = int(costs.max())
            for avail in sorted(set(np.linspace(0, maxc, 41).astype(int).tolist() + [60, 100, 150, 250, 400])):
                feas = costs <= avail
                best = float(errs[feas].min())
                idx_b, e_b, c_b = Q.dp_alloc(opts, avail)
                idx_m, e_m = RR.my_dp(opts, avail)
                ncase += 1
                nbad_b += not (abs(e_b - best) <= 1e-12 * max(best, 1e-300) and c_b <= avail)
                nbad_m += not (abs(e_m - best) <= 1e-12 * max(best, 1e-300))
                n_nonzero += any(i > 0 for i in idx_b)
    say(f'- {len(nets)} nets x (plain, refit) x ~46 budgets = {ncase} cases; builder dp_alloc != brute force: {nbad_b}; '
        f'my DP != brute force: {nbad_m}; cases where the DP keeps some update: {n_nonzero}; {time.time() - t0:.0f} s')

    # ------------------------------------------------------------------ C
    say('\n## C. The count-tied pick, digits10 weights beta 0.05 (tuning seeds, val counts out of 359)')
    for a in ['q3-refit', 'q4-refit', 'qmix-refit', 'q4', 'qmix']:
        v = [r['val'] for r in tun if r['kind'] == 'arm' and r['task'] == 'digits10' and r['mode'] == 'weights'
             and r['beta'] == 0.05 and r['arm'] == a]
        k = [round(x * 359) for x in v]
        say(f'- {a}: per-seed val counts {k} (sum {sum(k)}), float mean {np.mean(v)!r}')

    # ------------------------------------------------------------------ D
    say('\n## D. Check 4: how the DP beats greedy without quantisation')
    nq = [r for r in tun + fin if r['kind'] == 'check_dp_noquant' and r['rel_gain'] > 1e-12]
    drop = sum(any(d == 0 and g >= 1 for d, g in zip(r['dp_ranks'], r['greedy_ranks'])) for r in nq)
    floor_on = sum(all(g >= 1 for g in r['greedy_ranks']) for r in nq)
    say(f'- strictly better cells: {len(nq)}; DP leaves a layer at rank 0 that greedy kept at >= 1: {drop}; greedy had '
        f'its rank-1 floor (every layer >= 1): {floor_on}')
    big = [r for r in nq if r['rel_gain'] > 0.05]
    say(f"- cells with gain > 5%: {len(big)}; of them with a dropped layer: "
        f"{sum(any(d == 0 and g >= 1 for d, g in zip(r['dp_ranks'], r['greedy_ranks'])) for r in big)}; "
        f"by task {dict(Counter(r['task'] for r in big))}")

    # ------------------------------------------------------------------ E
    say('\n## E. digits10 beta 0.1 (weights), test, exploratory: qmix-refit against each fixed refit arm')
    for a in ['q3-refit', 'q4-refit', 'q8-refit']:
        d = [100 * (TE[('digits10', 'weights', 0.1, 'qmix-refit')][s] - TE[('digits10', 'weights', 0.1, a)][s]) for s in FINAL]
        ci = C.paired_ci(d)
        say(f"- qmix-refit - {a}: {ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {mark(ci['mean'], ci['lo'], ci['hi'])}")

    # ------------------------------------------------------------------ F
    say('\n## F. Diagnostic ranges (RESULT 4.7)')
    dg = [r for r in C.read_jsonl('e8b_diag_refit') if r['kind'] == 'violation']
    agree = [abs(r['final_err_plain'] - r['final_err_refit']) / r['final_err_plain'] for r in dg]
    say(f"- {len(dg)} cells; plain/E0 {min(r['plain_rel_E0'] for r in dg):.1e} to {max(r['plain_rel_E0'] for r in dg):.1e}; "
        f"refit/E0 {min(r['refit_rel_E0'] for r in dg):.1e} to {max(r['refit_rel_E0'] for r in dg):.1e}; lstsq/E0 "
        f"{min(r['lstsq_rel_E0'] for r in dg):.1e} to {max(r['lstsq_rel_E0'] for r in dg):.1e}; after quantising V the "
        f"plain and refit errors differ by at most {max(agree):.1e} relative; u exact {sum(r['u_quant_exact'] for r in dg)}")

    # ------------------------------------------------------------------ G
    say('\n## G. Metadata not counted (ranks r_l, and b_l for qmix): rows with leftover below the extra bytes')
    rows = [r for r in fin + tun if r['kind'] == 'arm']
    for extra, label, sel in [(6, 'ranks, 1 byte per layer (all arms)', lambda r: True),
                              (8, 'ranks + 2 bits per layer for b_l (qmix arms)', lambda r: r['arm'].startswith('qmix'))]:
        rr = [r for r in rows if sel(r)]
        over = [r for r in rr if r['leftover'] < extra]
        prim = [r for r in over if r['phase'] == 'final' and r['mode'] == 'weights' and r['beta'] == 0.05]
        say(f'- {label}: {len(over)}/{len(rr)} rows would exceed the budget; at beta 0.05 weights final: {len(prim)} '
            f"({dict(Counter(r['arm'] for r in prim))})")

    # ------------------------------------------------------------------ H
    say('\n## H. Exploratory: K-FAC predicted E against the actual training-loss increase (train data, 1024 examples)')
    wpath = os.path.join(HERE, 'extra_kfac_loss.jsonl')
    done = set()
    if os.path.exists(wpath):
        with open(wpath) as f:
            for l in f:
                if l.strip():
                    x = json.loads(l)
                    done.add((x['task'], x['seed']))
    w = RR.Writer(wpath)
    for task in TASKS:
        for s in FINAL:
            if (task, s) in done:
                continue
            net = RR.MyNet(task, s)

            X, y, n_out = net.D['Xtr'][:1024], net.D['ytr'][:1024], net.D['n_out']

            def loss_of(Ws):
                with torch.no_grad():
                    for L, W_, bb in zip(net.shell.layers, Ws, net.bias):
                        L.weight.copy_(W_.float())
                        L.bias.copy_(bb)
                    return float(C.loss_fn(net.shell(X), y, n_out))
            base = loss_of([L.weight.detach().double() for L in net.m.layers])
            row = dict(kind='kfac_vs_loss', task=task, seed=s, beta=0.05, base_loss=base, arms={})
            for arm in ARMS:
                r0 = R[(task, 'weights', 0.05, arm, s)]
                refit = arm.endswith('-refit')
                Ws = [net.layer_w(l, rr, bb, refit)[0] for l, (rr, bb) in enumerate(zip(r0['ranks'], r0['bits']))]
                row['arms'][arm] = dict(pred_E=r0['pred_E'], E0=r0['E0'], loss=loss_of(Ws), val=r0['val'])
            row['loss_W0'] = loss_of(net.W0)
            w.write(**row)
    from scipy.stats import spearmanr
    rows = []
    with open(wpath) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for task in TASKS:
        rr = [r for r in rows if r['task'] == task]
        rho_pl, rho_lv, q8q3 = [], [], []
        for r in rr:
            pe = [r['arms'][a]['pred_E'] for a in ARMS]
            lo = [r['arms'][a]['loss'] - r['base_loss'] for a in ARMS]
            va = [r['arms'][a]['val'] for a in ARMS]
            rho_pl.append(spearmanr(pe, lo).statistic)
            rho_lv.append(spearmanr(lo, va).statistic)
            q8q3.append((r['arms']['q8']['pred_E'] < r['arms']['q3']['pred_E'],
                         r['arms']['q8']['loss'] < r['arms']['q3']['loss']))
        say(f'- {task} (n = {len(rr)} nets): Spearman(pred E, actual loss increase) median {np.median(rho_pl):+.2f} '
            f'(range {min(rho_pl):+.2f} to {max(rho_pl):+.2f}); Spearman(actual loss increase, val) median '
            f'{np.median(rho_lv):+.2f}; q8 below q3 in pred E in {sum(a for a, _ in q8q3)} nets, in actual loss in '
            f'{sum(b for _, b in q8q3)} nets')
        ms = {a: (np.mean([r['arms'][a]['pred_E'] / r['arms'][a]['E0'] for r in rr]),
                  np.mean([r['arms'][a]['loss'] - r['base_loss'] for r in rr])) for a in ARMS}
        say('  mean pred E / E0 and actual loss increase: ' + '; '.join(f'{a} {v[0]:.4f} / {v[1]:+.4f}' for a, v in ms.items()))
        say(f"  mean E0 (whole update dropped, K-FAC) {np.mean([r['arms']['q2']['E0'] for r in rr]):.3e}; actual loss "
            f"increase with W_0 only {np.mean([r['loss_W0'] - r['base_loss'] for r in rr]):+.3f}")
    say('\nEXIT 0')
    with open(os.path.join(HERE, 'extra_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
