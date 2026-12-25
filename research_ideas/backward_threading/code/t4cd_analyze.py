"""Analysis of T4c and T4d (SPEC_T4.md). Prints every number used in RESULT_T4cd.md.

Usage (from code/): t4cd_analyze.py [--figs]
Reads results/t4cd_extrap.jsonl, results/t4cd_extrap_neartie.jsonl, results/t4cd_hops.jsonl, results/t4cd_hard.jsonl,
results/t4cd_hard_extra.jsonl, the repair records results/t4cd_r1_{c,d,kswap}.jsonl (t4cd_r1.py), and (read-only,
reference) results/t3_extrap.jsonl and the reviewer's records verify/T4cd_r1/{alt_stack_c,alt_stack_d,indep_c_s2,
indep_c_final,indep_d_s2,plain6}.jsonl (other faithful implementations; data only).
Symbols: acc(K, T) = test accuracy on the K-hop test set with T passes; primary metric per seed
P = mean over K in {4, 5, 6} of acc(K, T = K); differences d in accuracy points (100 x), paired over seeds;
CI = 95% percentile bootstrap over seeds (common.paired_ci).
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

import tcommon as T
from tcommon import C
import t4cd_lib as LB

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), 'figures')
VARS = LB.VARIANTS
KS = list(range(1, 9))
PRIM = (4, 5, 6)
TRAINK = (1, 2, 3)
OFFS = (-1, 1, 2, 4)


def ms(x):
    x = np.asarray(x, dtype=float)
    return f'{100 * x.mean():.2f} +- {100 * x.std(ddof=0):.2f}'


def prim(r):
    return float(np.mean([r[f'test_K{K}'] for K in PRIM]))


def over(r, off):
    """mean over K in {1, 2, 3} of acc(K, K + off) - acc(K, K) (fraction); None if not defined for all K."""
    ds = []
    for K in TRAINK:
        key = f'test_K{K}_T{K + off}'
        if key not in r:
            return None
        ds.append(r[key] - r[f'test_K{K}'])
    return float(np.mean(ds))


def section(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


# ----------------------------------------------------------------------------- T4c

def t4c(figs):
    rows = LB.read('t4cd_extrap')
    section('T4c: records')
    print('rows', len(rows), 'by protocol', dict(Counter(r['protocol'] for r in rows)))
    print('code identities', dict(Counter((r['protocol'], r['code']) for r in rows)))
    print('rows with error', sum('error' in r for r in rows))
    ok = [r for r in rows if 'error' not in r]

    # ---------------------------------------------------------------- checks
    section('T4c built-in check (b): T3 ex-loop configuration and recipe reproduced')
    t3 = {r['seed']: r for r in T.read_jsonl('t3_extrap') if r.get('stage') == 'final' and r['arm'] == 'ex-loop'}
    chk = {r['seed']: r for r in ok if r['protocol'] == 'check-t3'}
    r0 = next(iter(chk.values()))
    print(f"config {r0['cfg']} c={r0['c']} recipe {r0['opt']} {r0['lr']} {r0['steps']}; T3 recipe "
          f"{t3[0]['opt']} {t3[0]['lr']} {t3[0]['steps']}")
    n_eq = 0
    for s in sorted(chk):
        eq = all(chk[s][f'test_K{K}'] == t3[s][f'test_K{K}'] for K in range(1, 7)) and \
            all(chk[s][f'val_K{K}'] == t3[s][f'val_K{K}'] for K in TRAINK)
        n_eq += eq
    print(f'seeds bit-equal (val K1-3 and test K1-6, exact float equality): {n_eq} of {len(chk)}')
    mds = [r['check_maxdiff'] for r in ok if r.get('check_maxdiff') is not None]
    fin = [x for x in mds if np.isfinite(x)]
    print(f'stacked vs frozen forward (check_maxdiff): rows {len(mds)}, finite {len(fin)}, max {max(fin):.3g}; '
          f'not computable (a net in the stack non-finite): {len(mds) - len(fin)}')
    print('by protocol, rows with check not computable:',
          dict(Counter(r['protocol'] for r in ok if not np.isfinite(r['check_maxdiff']))))

    # ---------------------------------------------------------------- picks
    section('T4c recipe picks (stage 2, tuning seeds 100-102, val K = 1-3, correct answers of 18,000)')
    s2 = [r for r in ok if r['protocol'] == 's2']
    picks = {}
    for v in VARS:
        rr = [r for r in s2 if r['variant'] == v]
        o, lr, st, tot, table = LB.pick_recipe(LB.totals_from_rows(rr, 6000))
        picks[v] = (o, lr, st, tot)
        top = ', '.join(f'{k[0]} {k[1]} / {k[2]}: {t}' for k, t in table[:4])
        print(f'{v}: pick {o} {lr} / {st} ({tot}; mean val {100 * tot / 18000:.2f}%). Top 4: {top}')
        print(f'    runner-up gap {tot - table[1][1]} answers; recipes tied with the pick: '
              f'{sum(t == tot for _, t in table) - 1}; worst recipe {table[-1][1]}')
        dv = [r for r in rr if r['diverged']]
        print(f'    stage-2 diverged: {len({(r["opt"], r["lr"], r["seed"]) for r in dv})} of 15 runs '
              f'({len(dv)} of {len(rr)} rows); picked recipe diverged in tuning: '
              f'{any(r["diverged"] for r in rr if (r["opt"], r["lr"], r["steps"]) == (o, lr, st))}')
        full = {}
        for r in rr:
            full.setdefault((r['opt'], r['lr'], r['steps']), []).append(r)
        line = '; '.join(f"{k[0]} {k[1]}/{k[2]}: " + '/'.join(f"{100 * np.mean([x[f'val_K{K}'] for x in full[k]]):.1f}"
                                                               for K in TRAINK) for k in sorted(full))
        print('    mean val per K (1/2/3) per recipe:', line)

    # ---------------------------------------------------------------- finals
    def by_seed(protocol, v):
        return {r['seed']: r for r in ok if r['protocol'] == protocol and r['variant'] == v}

    t3pp = {r['seed']: r for r in T.read_jsonl('t3_extrap') if r.get('stage') == 'final'
            and r['arm'] == 'ex-plain-param'}
    out_csv = []
    for protocol, title in (('final', 'PRE-REGISTERED PICKS (each variant at its own recipe)'),
                            ('shared', 'ROBUSTNESS (not pre-registered): every variant at T3\'s ex-loop recipe')):
        F = {v: by_seed(protocol, v) for v in VARS}
        if not all(len(F[v]) == 10 for v in VARS):
            print(protocol, 'incomplete', {v: len(F[v]) for v in VARS})
            continue
        section(f'T4c {title}')
        for v in VARS:
            r = next(iter(F[v].values()))
            print(f"{v}: recipe {r['opt']} {r['lr']} / {r['steps']}; diverged {sum(x['diverged'] for x in F[v].values())}"
                  f" of 10; seeds {sorted(F[v])}")
        print('\nTest accuracy % at T = K (mean +- sd over seeds 0-9); P = mean over K 4-6')
        print('variant | ' + ' | '.join(f'K={K}' for K in KS) + ' | P')
        for v in VARS:
            cells = [ms([F[v][s][f'test_K{K}'] for s in F[v]]) for K in KS]
            print(f'{v} | ' + ' | '.join(cells) + f' | {ms([prim(F[v][s]) for s in F[v]])}')
            for K in KS:
                out_csv.append(dict(protocol=protocol, arm=v, K=K,
                                    mean=np.mean([F[v][s][f'test_K{K}'] for s in F[v]]),
                                    sd=np.std([F[v][s][f'test_K{K}'] for s in F[v]])))
        maj = [np.mean([F['rep'][s][f'test_majority_K{K}'] for s in F['rep']]) for K in KS]
        print('majority-class rate | ' + ' | '.join(f'{100 * m:.2f}' for m in maj))
        print('min single-seed accuracy at K 4/5/6 per variant:',
              {v: [round(100 * min(F[v][s][f'test_K{K}'] for s in F[v]), 2) for K in PRIM] for v in VARS})

        P = {v: {s: prim(F[v][s]) for s in F[v]} for v in VARS}
        lab = '' if protocol == 'final' else ' [robustness, not a pre-registered mark]'
        print(f'\nHT14 (primary T4c) add - rep, P, points{lab}')
        ci, d, _ = LB.paired(P['add'], P['rep'])
        print(f'  {LB.fmt(ci)} {LB.mark(ci)}   per-seed d: {[round(x, 2) for x in d]}')
        print(f'HT15 mlp - add and lin - add, P, points{lab}')
        for a in ('mlp', 'lin'):
            ci, d, _ = LB.paired(P[a], P['add'])
            print(f'  {a} - add: {LB.fmt(ci)} {LB.mark(ci)}   per-seed d: {[round(x, 2) for x in d]}')
        print('Other pairs (descriptive):')
        for a, b in (('mlp', 'rep'), ('lin', 'rep'), ('mlp', 'lin')):
            ci, d, _ = LB.paired(P[a], P[b])
            print(f'  {a} - {b}: {LB.fmt(ci)} {LB.mark(ci)}')
        print('Per K (secondary; K = 7, 8 per K), points:')
        for a, b in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add')):
            cells = []
            for K in (4, 5, 6, 7, 8):
                ci, _, _ = LB.paired({s: F[a][s][f'test_K{K}'] for s in F[a]}, {s: F[b][s][f'test_K{K}'] for s in F[b]})
                cells.append(f'K={K} {LB.fmt(ci)} {LB.mark(ci)}')
            print(f'  {a} - {b}: ' + '; '.join(cells))
        print("Reference (T3's ex-plain-param finals, 7 layers, not rerun; same test sets): variant - plain-param, P")
        P3 = {s: prim(t3pp[s]) for s in t3pp}
        print(f'  T3 ex-plain-param P = {ms(list(P3.values()))}')
        for v in VARS:
            ci, _, _ = LB.paired(P[v], P3)
            print(f'  {v} - ex-plain-param: {LB.fmt(ci)} {LB.mark(ci)}')

        # overthinking
        print(f'\nHT16 (overthinking): d = mean over K in 1-3 of acc(K, K + 2) - acc(K, K), points{lab}')
        for v in VARS:
            dd = {s: over(F[v][s], 2) for s in F[v]}
            ci = C.paired_ci([100 * dd[s] for s in sorted(dd)])
            print(f'  {v}: {LB.fmt(ci)} {LB.mark(ci)}; descriptive drop criterion: {LB.drop_mark(ci)}')
        print('Also (descriptive): mean over K 1-3 of acc(K, K + off) - acc(K, K), points')
        for v in VARS:
            cells = []
            for off in (1, 4):
                ci = C.paired_ci([100 * over(F[v][s], off) for s in sorted(F[v])])
                cells.append(f'off +{off}: {LB.fmt(ci)}')
            ds = [100 * np.mean([F[v][s][f'test_K{K}_T{K - 1}'] - F[v][s][f'test_K{K}'] for K in (2, 3)])
                  for s in sorted(F[v])]
            ci = C.paired_ci(ds)
            cells.append(f'off -1 (K 2-3 only): {LB.fmt(ci)}')
            print(f'  {v}: ' + '; '.join(cells))
        print('Accuracy % by K and T (mean over seeds); columns T = K-1, K, K+1, K+2, K+4')
        for v in VARS:
            for K in KS:
                cells = []
                for off in (-1, 0, 1, 2, 4):
                    key = f'test_K{K}' if off == 0 else f'test_K{K}_T{K + off}'
                    cells.append(f'{100 * np.mean([F[v][s][key] for s in F[v]]):.2f}' if key in F[v][0] else '-')
                print(f'  {v} K={K}: ' + ' | '.join(cells))
        print('Per-pass change |z_(t+1) - z_t| / |z_t| (mean over test examples, then over seeds), t = 1..K+4')
        for v in VARS:
            for K in KS:
                arr = np.array([F[v][s][f'pchange_K{K}'] for s in sorted(F[v])], dtype=float)
                exc = sum(F[v][s][f'pchange_excluded_K{K}'] for s in F[v])
                print(f'  {v} K={K}: ' + ' '.join(f'{x:.3g}' for x in arr.mean(0)) +
                      f'   (seed max at t=K+4: {arr[:, -1].max():.3g}; excluded zero-norm pairs {exc})')
        print('Mean |z_t| (over examples, then seeds), t = 1..K+5, K = 3 and 6')
        for v in VARS:
            for K in (3, 6):
                arr = np.array([F[v][s][f'znorm_K{K}'] for s in sorted(F[v])], dtype=float)
                print(f'  {v} K={K}: ' + ' '.join(f'{x:.3g}' for x in arr.mean(0)))
        print('Path sizes (mean +- sd over seeds)')
        for v, keys in (('add', ['alpha']), ('lin', ['path_F_norm']), ('mlp', ['path_G1_norm', 'path_G2_norm'])):
            print(f'  {v}: ' + '; '.join(f"{k} {np.mean([F[v][s][k] for s in F[v]]):.3f} +- "
                                          f"{np.std([F[v][s][k] for s in F[v]]):.3f}" for k in keys))
        print('Exploratory: acc % at T = K with the (untrained) K bit zeroed, K = 4..8, vs normal input')
        for v in VARS:
            cells = []
            for K in range(4, 9):
                a = np.mean([F[v][s][f'test_K{K}_noKbit'] for s in F[v]])
                b = np.mean([F[v][s][f'test_K{K}'] for s in F[v]])
                cells.append(f'K={K} {100 * a:.2f} ({100 * (a - b):+.2f})')
            print(f'  {v}: ' + '; '.join(cells))
            Pz = {s: np.mean([F[v][s][f'test_K{K}_noKbit'] for K in PRIM]) for s in F[v]}
            ci, _, _ = LB.paired(Pz, P[v])
            print(f'     P with K bit zeroed minus P: {LB.fmt(ci)}')
        if protocol == 'final':
            Fpick = F
    # same-run determinism: shared vs final where the recipe coincides
    section('T4c shared vs picked: runs with the same recipe (bit-equality)')
    for v in VARS:
        a, b = by_seed('final', v), by_seed('shared', v)
        if not a or not b:
            continue
        ra, rb = a[0], b[0]
        if (ra['opt'], ra['lr'], ra['steps']) == (rb['opt'], rb['lr'], rb['steps']):
            eq = sum(all(a[s][f'test_K{K}'] == b[s][f'test_K{K}'] for K in KS) for s in a)
            print(f'{v}: same recipe; {eq} of {len(a)} seeds bit-equal in test K1-8')
        else:
            print(f'{v}: different recipes (picked {ra["opt"]} {ra["lr"]}/{ra["steps"]}, shared {rb["opt"]} {rb["lr"]}/{rb["steps"]})')

    # reference: T3's mlp_12 reproduced, at K 7, 8 and other T
    section("T4c reference: T3's ex-loop (mlp_12, c = 0) as reproduced by the check run (not a T4c arm)")
    R = chk
    print('test % per K: ' + ' | '.join(f'K={K} {ms([R[s][f"test_K{K}"] for s in R])}' for K in KS))
    print(f'P = {ms([prim(R[s]) for s in R])}')
    ci = C.paired_ci([100 * over(R[s], 2) for s in sorted(R)])
    print(f'overthinking (K+2) - K over K 1-3: {LB.fmt(ci)} {LB.mark(ci)}')
    if 'Fpick' in locals():
        Pm = {s: prim(R[s]) for s in R}
        for v in VARS:
            ci, _, _ = LB.paired({s: prim(Fpick[v][s]) for s in Fpick[v]}, Pm)
            print(f'  {v}_23 - mlp_12 (T3 config), P: {LB.fmt(ci)}')
    print('T3 ex-plain-param per K 1-6: ' + ' | '.join(f'K={K} {ms([t3pp[s][f"test_K{K}"] for s in t3pp])}'
                                                       for K in range(1, 7)))

    # costs
    section('T4c costs (parameters; MACs per example at T = K; training MACs = 3 x mean MACs over K 1-3 x 128 x steps)')
    for protocol in ('final', 'shared', 'check-t3'):
        cfgs = sorted({r['cfg'] for r in ok if r['protocol'] == protocol})
        for cfg in cfgs:
            r = next(x for x in ok if x['protocol'] == protocol and x['cfg'] == cfg)
            print(f"{protocol} {r['cfg']}: params {r['params']} (path {r['path_params']}); MACs K1-8 "
                  + ', '.join(str(r[f'macs_K{K}']) for K in KS) + f"; mean over K 1-3 {r['macs']:.0f}; "
                  f"steps {r['steps']}; training MACs per run {r['train_macs']:.4g}")
    s2tot = sum(r['train_macs'] for r in ok if r['protocol'] == 's2' and not r['from_checkpoint'])
    print(f'stage 2 total training MACs (60 runs of 20,000 steps): {s2tot:.4g}')
    print("T3 ex-plain-param (reference): params", t3pp[0]['params'], 'MACs', t3pp[0]['macs'])

    section('T4c divergences and failures')
    for protocol in ('check-t3', 's2', 'final', 'shared'):
        rr = [r for r in ok if r['protocol'] == protocol]
        runs = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rr}
        bad = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rr if r['diverged']}
        print(f'{protocol}: {len(bad)} of {len(runs)} runs diverged ({sum(r["diverged"] for r in rr)} of {len(rr)} rows);'
              f' by variant {dict(Counter(k[0] for k in bad))}')
    nf = [(r['protocol'], r['cfg'], r['seed'], K) for r in ok if 'test_K1' in r for K in KS if not r[f'test_finite_K{K}']]
    print('final-type rows with non-finite test logits (scored at the majority rate):', nf)
    nt = [(r['protocol'], r['cfg'], r['seed'], K) for r in ok if 'test_K1' in r for K in KS if not r[f'trace_finite_K{K}']]
    print('final-type rows with a non-finite pass trace:', nt)

    if figs and out_csv:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        os.makedirs(FIG, exist_ok=True)
        for K in range(1, 7):
            out_csv.append(dict(protocol='t3-reference', arm='ex-plain-param (T3)', K=K,
                                mean=np.mean([t3pp[s][f'test_K{K}'] for s in t3pp]),
                                sd=np.std([t3pp[s][f'test_K{K}'] for s in t3pp])))
        for K in KS:
            out_csv.append(dict(protocol='t3-reference', arm='mlp_12 (T3 config, rerun)', K=K,
                                mean=np.mean([R[s][f'test_K{K}'] for s in R]),
                                sd=np.std([R[s][f'test_K{K}'] for s in R])))
        with open(os.path.join(FIG, 't4cd_extrap.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['protocol', 'arm', 'K', 'mean', 'sd'])
            w.writeheader()
            w.writerows(out_csv)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        colors = {'rep': '#257de0', 'add': '#f47230', 'lin': '#00b894', 'mlp': '#f2a600',
                  'ex-plain-param (T3)': '#666666', 'mlp_12 (T3 config, rerun)': '#6a4ce2'}
        markers = {'rep': 'o', 'add': 's', 'lin': '^', 'mlp': 'D', 'ex-plain-param (T3)': 'x',
                   'mlp_12 (T3 config, rerun)': 'v'}
        for ax, protocol, title in ((axes[0], 'final', 'picked recipes (pre-registered)'),
                                    (axes[1], 'shared', "robustness: T3's recipe for all")):
            for arm in list(VARS) + ['ex-plain-param (T3)', 'mlp_12 (T3 config, rerun)']:
                pts = [r for r in out_csv if r['arm'] == arm and r['protocol'] in (protocol, 't3-reference')]
                if not pts:
                    continue
                ks = [p['K'] for p in pts]
                ax.errorbar(ks, [100 * p['mean'] for p in pts], yerr=[100 * p['sd'] for p in pts],
                            marker=markers[arm], ms=5, capsize=2, lw=2, elinewidth=1, color=colors[arm],
                            label=arm, ls='-' if arm in VARS else '--')
            ax.axvspan(0.5, 3.5, color='#EEEEEE', zorder=0)
            maj = [100 * np.mean([R[s][f'test_majority_K{K}'] for s in R]) for K in KS]
            ax.plot(KS, maj, color='#999999', lw=1, ls=':', label='majority class')
            ax.set_xlabel('hops K (test; T = K passes); grey = training range')
            ax.set_title(title, fontsize=10)
            ax.set_xticks(KS)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel('test accuracy % (mean +- sd, seeds 0-9)')
        axes[0].legend(fontsize=8, loc='lower left')
        fig.suptitle('T4c: loop (2, 3) variants extrapolating to unseen K (exploratory)', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 't4cd_extrap.png'), dpi=130)
        print('figure', os.path.join(FIG, 't4cd_extrap.png'))
        # per-pass change
        rowsc = []
        for v in VARS:
            for K in (3, 6):
                arr = np.array([Fpick[v][s][f'pchange_K{K}'] for s in sorted(Fpick[v])], dtype=float)
                for t, x in enumerate(arr.mean(0), start=1):
                    rowsc.append(dict(arm=v, K=K, t=t, pchange_mean=x, pchange_sd=arr[:, t - 1].std()))
        with open(os.path.join(FIG, 't4cd_pchange.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['arm', 'K', 't', 'pchange_mean', 'pchange_sd'])
            w.writeheader()
            w.writerows(rowsc)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, K in zip(axes, (3, 6)):
            for v in VARS:
                pts = [r for r in rowsc if r['arm'] == v and r['K'] == K]
                ax.plot([p['t'] for p in pts], [p['pchange_mean'] for p in pts], marker=markers[v], ms=5, lw=2,
                        color=colors[v], label=v)
            ax.axvline(K, color='k', lw=0.8, ls=':')
            ax.set_ylim(0, None)
            ax.set_xlabel('pass t; dotted: t = K (change made by the first pass beyond T = K)')
            ax.set_title(f'K = {K} test set, picked recipes', fontsize=10)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel('|z_(t+1) - z_t| / |z_t| (mean over examples and seeds)')
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 't4cd_pchange.png'), dpi=130)
        print('figure', os.path.join(FIG, 't4cd_pchange.png'))


# ----------------------------------------------------------------------------- T4c exploratory follow-ups

def t4c_neartie():
    section('T4c EXPLORATORY (decided after seeing the finals): every recipe within 50 of 18,000 val answers of the pick')
    base = [r for r in LB.read('t4cd_extrap') if r['protocol'] in ('final', 'shared') and 'error' not in r]
    nt = [r for r in LB.read('t4cd_extrap_neartie') if 'error' not in r]
    if not nt:
        print('no near-tie rows')
        return
    print('near-tie rows', len(nt), 'code', dict(Counter(r['code'] for r in nt)), 'errors',
          sum('error' in r for r in LB.read('t4cd_extrap_neartie')))
    s2 = [r for r in LB.read('t4cd_extrap') if r['protocol'] == 's2' and 'error' not in r]
    sets = {}
    for v in VARS:
        o0, lr0, st0, tot0, table = LB.pick_recipe(LB.totals_from_rows([r for r in s2 if r['variant'] == v], 6000))
        sets[v] = {}
        for (o, lr, st), tot in table:
            if tot0 - tot > 50:
                continue
            rr = [r for r in base + nt if r['variant'] == v and (r['opt'], r['lr'], r['steps']) == (o, lr, st)]
            by = {}
            for r in rr:
                by.setdefault(r['seed'], r)          # final, shared and neartie runs of one recipe are the same runs
            assert sorted(by) == list(range(10)), (v, o, lr, st, sorted(by))
            sets[v][(o, lr, st)] = (tot, by)
        print(f'{v}: {len(sets[v])} recipes within 50 of the pick ({tot0})')
        for (o, lr, st), (tot, by) in sets[v].items():
            Pm = [prim(by[s]) for s in by]
            dv = sum(by[s]['diverged'] for s in by)
            tag = ' <- pick' if (o, lr, st) == (o0, lr0, st0) else ''
            print(f'   {o} {lr} / {st}: val {tot} (gap {tot0 - tot}); test % K=4/5/6/7/8 ' +
                  '/'.join(f"{100 * np.mean([by[s][f'test_K{K}'] for s in by]):.1f}" for K in (4, 5, 6, 7, 8)) +
                  f'; P {ms(Pm)}; overthinking (K+2)-K {np.mean([100 * over(by[s], 2) for s in by]):+.1f}; '
                  f'diverged {dv}{tag}')
    print('Marks over all combinations of near-tied recipes (paired over seeds 0-9; P):')
    for a, b in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add'), ('mlp', 'lin')):
        marks, means = Counter(), []
        for ka, (_, A) in sets[a].items():
            for kb, (_, B) in sets[b].items():
                ci, _, _ = LB.paired({s: prim(A[s]) for s in A}, {s: prim(B[s]) for s in B})
                marks[LB.mark(ci)] += 1
                means.append(ci['mean'])
        print(f'  {a} - {b}: {sum(marks.values())} combinations; marks {dict(marks)}; mean d from {min(means):+.2f} '
              f'to {max(means):+.2f}')
    print('HT16 marks over near-tied recipes, per variant:')
    for v in VARS:
        marks = Counter()
        for _, (_, A) in sets[v].items():
            ci = C.paired_ci([100 * over(A[s], 2) for s in sorted(A)])
            marks[LB.mark(ci)] += 1
        print(f'  {v}: {dict(marks)}')


def t4c_hops():
    section('T4c EXPLORATORY (decided after seeing the finals): does the loop do one hop per pass?')
    rows = [r for r in LB.read('t4cd_hops') if 'error' not in r]
    if not rows:
        print('no hop rows')
        return
    print('rows', len(rows), 'by protocol', dict(Counter(r['protocol'] for r in rows)), 'code',
          dict(Counter(r['code'] for r in rows)))
    print('reload check (loaded net reproduces its recorded test accuracy at T = K, all K, exact):',
          sum(r['reload_check'] for r in rows), 'of', len(rows))
    for protocol in ('final', 'shared', 'check-t3'):
        for cfg in sorted({r['cfg'] for r in rows if r['protocol'] == protocol}):
            rr = [r for r in rows if r['protocol'] == protocol and r['cfg'] == cfg]
            ag = np.array([[r[f'agree_K{K}'] for K in KS] for r in rr])          # seeds x K x T
            bs = np.array([[r[f'base_K{K}'] for K in KS] for r in rr])
            ac = np.array([[r[f'acc_K{K}'] for K in KS] for r in rr])
            Tn = ag.shape[2]
            print(f'{protocol} {cfg} ({len(rr)} seeds): share of predictions equal to pi^T(s), mean over the 8 test '
                  f'sets, T = 1..{Tn}: ' + ' '.join(f'{100 * x:.1f}' for x in ag.mean((0, 1))))
            print(f'    same, K = 1-3 test sets only: ' + ' '.join(f'{100 * x:.1f}' for x in ag[:, :3].mean((0, 1))))
            # overthinking explained: acc(K, K + 2) vs the hop-executor base rate b(K, K + 2), K = 1-3
            a2 = np.mean([ac[:, K - 1, K + 1].mean() for K in TRAINK])
            b2 = np.mean([bs[:, K - 1, K + 1].mean() for K in TRAINK])
            a4 = np.mean([ac[:, K - 1, K + 3].mean() for K in TRAINK])
            b4 = np.mean([bs[:, K - 1, K + 3].mean() for K in TRAINK])
            print(f'    K = 1-3: acc(K, K+2) {100 * a2:.2f} vs one-hop-per-pass base rate b(K, K+2) {100 * b2:.2f}; '
                  f'acc(K, K+4) {100 * a4:.2f} vs b(K, K+4) {100 * b4:.2f}')
            print(f'    agreement with pi^T(s) at T = K, K+1, K+2, K+4 (mean over K 1-3): ' +
                  ' '.join(f"{100 * np.mean([ag[:, K - 1, K - 1 + o].mean() for K in TRAINK]):.1f}" for o in (0, 1, 2, 4)))
            print(f'    agreement with pi^T(s) at T = K (= accuracy) and T = K+2, K = 4..8: ' +
                  '; '.join(f"K={K} {100 * ag[:, K - 1, K - 1].mean():.1f}/{100 * ag[:, K - 1, K + 1].mean():.1f}"
                            for K in range(4, 9)))


# ----------------------------------------------------------------------------- T4d

def t4d():
    rows = LB.read('t4cd_hard')
    section('T4d: records')
    if not rows:
        print('no T4d rows')
        return
    print('rows', len(rows), 'by stage', dict(Counter(r['stage'] for r in rows)))
    print('code identities', dict(Counter((r['stage'], r['code']) for r in rows)))
    print('rows with error', sum('error' in r for r in rows))
    ok = [r for r in rows if 'error' not in r and r['stage'] in ('s2', 'final')]
    mds = [r['check_maxdiff'] for r in ok]
    fin = [x for x in mds if np.isfinite(x)]
    print(f'stacked vs frozen (check_maxdiff): rows {len(mds)}, finite {len(fin)}, max {max(fin):.3g}')
    s2 = [r for r in ok if r['stage'] == 's2']
    cfgs = sorted({r['cfg'] for r in s2})
    section('T4d recipe picks (tuning seeds, val, correct answers of 15,000)')
    picks = {}
    for cfg in cfgs:
        rr = [r for r in s2 if r['cfg'] == cfg]
        try:
            o, lr, st, tot, table = LB.pick_recipe(LB.totals_from_rows(rr, 5000))
        except RuntimeError as e:
            print(cfg, 'incomplete:', e)
            continue
        picks[cfg] = (o, lr, st, tot)
        top = ', '.join(f'{k[0]} {k[1]} / {k[2]}: {t}' for k, t in table[:4])
        dv = {(r['opt'], r['lr'], r['seed']) for r in rr if r['diverged']}
        print(f'{cfg}: pick {o} {lr} / {st} ({tot}; {100 * tot / 15000:.2f}%). Top 4: {top}. Runner-up gap '
              f'{tot - table[1][1]}; diverged {len(dv)} of 15 runs ({sum(r["diverged"] for r in rr)} rows)')
    pk = [r for r in rows if r['stage'] == 'pick']
    if not pk:
        return
    pk = pk[-1]
    print('recorded pick row: best loop', pk['best_variant'], 'order', pk['variant_order'], 'plain depths',
          pk['plain_depths'])
    best = pk['best_variant']
    deps = pk['plain_depths']
    fr = [r for r in ok if r['stage'] == 'final']
    F = defaultdict(dict)
    for r in fr:
        F[r['cfg']][r['seed']] = r
    section('T4d final runs (seeds 0-9, test %, mean +- sd)')
    for cfg in sorted(F):
        rr = list(F[cfg].values())
        r = rr[0]
        print(f"{cfg}: {ms([x['test'] for x in rr])}; val {ms([x['val'] for x in rr])}; recipe {r['opt']} {r['lr']} / "
              f"{r['steps']}; params {r['params']}; MACs {r['macs']}; training MACs {r['train_macs']:.4g}; "
              f"diverged {sum(x['diverged'] for x in rr)} of {len(rr)}; arms {r.get('arms', r['arm'])}; "
              f"min/max seed {100 * min(x['test'] for x in rr):.2f}/{100 * max(x['test'] for x in rr):.2f}")
    print('majority-class rate % (mean over seeds):', round(100 * np.mean([x['test_majority'] for x in
                                                                           F[f'plain_d{deps["hd-plain-same"]}'].values()]), 2)
          if f'plain_d{deps["hd-plain-same"]}' in F else '-')
    for v in VARS:
        cfg = f'{v}_23_T6'
        if cfg in F and v in ('add', 'lin', 'mlp'):
            key = {'add': 'alpha', 'lin': 'path_F_norm', 'mlp': 'path_G2_norm'}[v]
            print(f'  {cfg} {key}: {np.mean([x[key] for x in F[cfg].values()]):.3f}')
    bcfg = f'{best}_23_T6'
    acc = lambda cfg: {s: F[cfg][s]['test'] for s in F[cfg]}
    if bcfg in F and f'plain_d{deps["hd-plain-param"]}' in F:
        section('T4d primary (secondary item of SPEC_T4): best loop - plain-param, test points')
        ci, d, _ = LB.paired(acc(bcfg), acc(f'plain_d{deps["hd-plain-param"]}'))
        print(f'{bcfg} - plain_d{deps["hd-plain-param"]}: {LB.fmt(ci)} {LB.mark(ci)} (prediction WORKS); per-seed '
              f'{[round(x, 2) for x in d]}')
        for arm in ('hd-plain-same', 'hd-plain-flop'):
            c2 = f'plain_d{deps[arm]}'
            if c2 in F:
                ci, _, _ = LB.paired(acc(bcfg), acc(c2))
                print(f'{bcfg} - {c2} ({arm}): {LB.fmt(ci)} {LB.mark(ci)}')
        ci, _, _ = LB.paired(acc(f'plain_d{deps["hd-plain-same"]}'), acc(f'plain_d{deps["hd-plain-param"]}'))
        print(f'plain-same - plain-param (descriptive): {LB.fmt(ci)} {LB.mark(ci)}')
        print('Descriptive: every loop variant - plain-param, and - plain-same')
        for v in VARS:
            cfg = f'{v}_23_T6'
            if cfg in F:
                ci, _, _ = LB.paired(acc(cfg), acc(f'plain_d{deps["hd-plain-param"]}'))
                ci2, _, _ = LB.paired(acc(cfg), acc(f'plain_d{deps["hd-plain-same"]}'))
                print(f'  {cfg}: vs plain-param {LB.fmt(ci)} {LB.mark(ci)}; vs plain-same {LB.fmt(ci2)} {LB.mark(ci2)}')
        print('Descriptive: loop variants among themselves (same as T4c pairs)')
        for a, b in (('add', 'rep'), ('mlp', 'add'), ('lin', 'add')):
            if f'{a}_23_T6' in F and f'{b}_23_T6' in F:
                ci, _, _ = LB.paired(acc(f'{a}_23_T6'), acc(f'{b}_23_T6'))
                print(f'  {a} - {b}: {LB.fmt(ci)} {LB.mark(ci)}')
    section('T4d divergences')
    for stage in ('s2', 'final'):
        rr = [r for r in ok if r['stage'] == stage]
        runs = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rr}
        bad = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in rr if r['diverged']}
        print(f'{stage}: {len(bad)} of {len(runs)} runs diverged ({sum(r["diverged"] for r in rr)} of {len(rr)} rows); '
              f'by cfg {dict(Counter(k[0] for k in bad))}; by opt {dict(Counter((k[1], k[2]) for k in bad))}')
    s2tot = sum(r['train_macs'] for r in s2 if not r['from_checkpoint'])
    print(f'stage-2 training MACs total: {s2tot:.4g}')


def t4d_extra():
    rows = [r for r in LB.read('t4cd_hard_extra')]
    section('T4d EXPLORATORY (decided after seeing the T4d finals): fresh seeds 10-19 and 80,000 steps')
    if not rows:
        print('no rows')
        return
    print('rows', len(rows), 'by protocol', dict(Counter(r['protocol'] for r in rows)), 'code',
          dict(Counter(r['code'] for r in rows)), 'errors', sum('error' in r for r in rows))
    ok = [r for r in rows if 'error' not in r]
    fin = [r['check_maxdiff'] for r in ok if np.isfinite(r['check_maxdiff'])]
    print(f'stacked vs frozen: {len(fin)} of {len(ok)} rows computable, max {max(fin):.3g}')
    base = {(r['cfg'], r['seed']): r for r in LB.read('t4cd_hard') if r.get('stage') == 'final'}
    pk = [r for r in LB.read('t4cd_hard') if r.get('stage') == 'pick'][-1]
    lc = f"{pk['best_variant']}_23_T6"
    pp, ps = f"plain_d{pk['plain_depths']['hd-plain-param']}", f"plain_d{pk['plain_depths']['hd-plain-same']}"
    for protocol in ('fresh', 'long'):
        rr = [r for r in ok if r['protocol'] == protocol]
        if not rr:
            continue
        last = max(r['steps'] for r in rr)
        F = defaultdict(dict)
        for r in rr:
            if r['steps'] == last:
                F[r['cfg']][r['seed']] = r
        print(f'-- {protocol} (test at {last} steps):')
        for cfg in (lc, pp, ps):
            if cfg not in F:
                continue
            x = list(F[cfg].values())
            print(f"  {cfg}: test {ms([y['test'] for y in x])}; val {ms([y['val'] for y in x])}; seeds {sorted(F[cfg])}; "
                  f"recipe {x[0]['opt']} {x[0]['lr']} / {last}; diverged {sum(y['diverged'] for y in x)}; "
                  f"training MACs {x[0]['train_macs']:.4g}")
        if protocol == 'long':
            for cfg in (lc, pp, ps):
                line = []
                for st in sorted({r['steps'] for r in rr}):
                    v = [r['val'] for r in rr if r['cfg'] == cfg and r['steps'] == st]
                    line.append(f'{st}: {100 * np.mean(v):.2f}')
                eq = sum(r['val'] == base[(cfg, r['seed'])]['val'] for r in rr if r['cfg'] == cfg
                         and r['steps'] == base[(cfg, r['seed'])]['steps'])
                print(f'  {cfg} mean val by steps: ' + ', '.join(line) +
                      f'; 20,000-step checkpoint val equals the recorded final in {eq} of 10 seeds')
        acc = lambda c: {s_: F[c][s_]['test'] for s_ in F[c]}
        for c2, lab in ((pp, 'plain-param'), (ps, 'plain-same')):
            ci, d, _ = LB.paired(acc(lc), acc(c2))
            print(f'  {lc} - {c2} ({lab}): {LB.fmt(ci)} {LB.mark(ci)}')
        ci, _, _ = LB.paired(acc(ps), acc(pp))
        print(f'  {ps} - {pp}: {LB.fmt(ci)} {LB.mark(ci)}')


# ----------------------------------------------------------------------------- repair round 1

VER = os.path.join(os.path.dirname(HERE), 'verify', 'T4cd_r1')        # the reviewer's records (read-only)
D_PLAIN5_PARAMS = 21832                                                  # plain_d5 parameters (T4d)


def read_path(p):
    import json
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def pick_alt(totals):
    """The other reading of the tie rule: fewer steps, then SGD before Adam, then the smaller lr."""
    table = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0][2], 0 if kv[0][0] == 'sgd' else 1, kv[0][1]))
    (o, lr, st), tot = table[0]
    return o, lr, st, tot, table


def totals_by(rows, key, n):
    """{config: {(opt, lr, steps): total val answers over the tuning seeds}} for every complete config."""
    out = {}
    for k in sorted({r[key] for r in rows}):
        try:
            out[k] = LB.totals_from_rows([r for r in rows if r[key] == k and r['seed'] in LB.TUNE], n)
        except RuntimeError:
            pass
    return out


def rk(k):
    return f'{k[0]} {k[1]}/{k[2]}'


def c_marks(F):
    """F: {variant: {seed: row}} -> ({name: ci}, P)."""
    P = {v: {s: prim(F[v][s]) for s in F[v]} for v in VARS}
    out = {'HT14 add - rep': LB.paired(P['add'], P['rep'])[0],
           'HT15 mlp - add': LB.paired(P['mlp'], P['add'])[0],
           'HT15 lin - add': LB.paired(P['lin'], P['add'])[0],
           '(descr.) mlp - lin': LB.paired(P['mlp'], P['lin'])[0]}
    for v in VARS:
        out[f'HT16 {v}'] = C.paired_ci([100 * over(F[v][s], 2) for s in sorted(F[v])])
    return out, P


def repair_r1():
    section('REPAIR ROUND 1 (verify/T4cd_r1/REVIEW.md): are the recorded marks determined by the protocol?')
    mine_c = [r for r in LB.read('t4cd_r1_c') if 'error' not in r]
    mine_d = [r for r in LB.read('t4cd_r1_d') if 'error' not in r]
    for name in ('t4cd_r1_c', 't4cd_r1_d', 't4cd_r1_kswap'):
        rr = LB.read(name)
        print(f'{name}: rows {len(rr)}; code {dict(Counter(r["code"] for r in rr))}; errors '
              f'{sum("error" in r for r in rr)}; by (impl, stage) {dict(Counter((r.get("impl"), r.get("stage")) for r in rr))}')

    # ---------------------------------------------------------------- strict built-in check (b)
    t3 = {r['seed']: r for r in T.read_jsonl('t3_extrap') if r.get('stage') == 'final' and r['arm'] == 'ex-loop'}
    chk = {r['seed']: r for r in LB.read('t4cd_extrap') if r['protocol'] == 'check-t3' and 'error' not in r}
    n_eq = sum(all(chk[s][f'test_K{K}'] == t3[s][f'test_K{K}'] for K in range(1, 7)) and
               all(chk[s][f'val_K{K}'] == t3[s][f'val_K{K}'] for K in TRAINK) for s in chk)
    print(f'\nStrict built-in check (b), all 10 seeds required (the script required >= 2): {n_eq} of {len(chk)} '
          f'bit-equal -> {"PASS" if n_eq == 10 == len(chk) else "FAIL"}')

    # ---------------------------------------------------------------- tie rule
    section('Repair: tie rule reading (T4c stage 2 of the recorded runs)')
    sgd_lr = {lr for o, lr in LB.OPT_GRID if o == 'sgd'}
    adam_lr = {lr for o, lr in LB.OPT_GRID if o == 'adam'}
    print(f'SGD lrs {sorted(sgd_lr)}, Adam lrs {sorted(adam_lr)}; shared lrs: {sorted(sgd_lr & adam_lr)} -> under the '
          f'literal reading (steps, lr, optimiser) the clause "SGD before Adam" can never decide a tie, and every '
          f'Adam lr is smaller than every SGD lr.')

    # ---------------------------------------------------------------- T4c stage-2 totals per implementation
    section('Repair T4c: stage-2 picks per faithful implementation (val K 1-3, tuning seeds, of 18,000)')
    rec_s2 = [r for r in LB.read('t4cd_extrap') if r.get('protocol') == 's2' and 'error' not in r]
    impls = [('B15', 'recorded: builder code, 15-net stacks', totals_by(rec_s2, 'variant', 6000)),
             ('S5', 'reviewer: builder code, 5-net stacks', totals_by(read_path(os.path.join(VER, 'alt_stack_c.jsonl')),
                                                                      'variant', 6000)),
             ('S1', 'mine: builder code, 1-net stacks',
              totals_by([r for r in mine_c if r['impl'] == 'S1' and r['stage'] == 's2'], 'variant', 6000)),
             ('U', 'mine: unstacked, frozen forward + torch.optim',
              totals_by([r for r in mine_c if r['impl'] == 'U' and r['stage'] == 's2'], 'variant', 6000)),
             ('Ur', 'reviewer: unstacked (indep.py)', totals_by(read_path(os.path.join(VER, 'indep_c_s2.jsonl')),
                                                               'variant', 6000))]
    B = impls[0][2]
    picks = {}
    for tag, desc, tot in impls:
        if sorted(tot) != sorted(VARS):
            print(f'{tag} ({desc}): incomplete, variants {sorted(tot)}')
            continue
        picks[tag] = {}
        print(f'{tag} ({desc}):')
        for v in VARS:
            o, lr, st, t0, table = LB.pick_recipe(tot[v])
            oa, lra, sta, _, _ = pick_alt(tot[v])
            picks[tag][v] = {'literal': (o, lr, st), 'alt': (oa, lra, sta)}
            tied = [rk(k) for k, t in table if t == t0]
            dev = [abs(tot[v][k] - B[v][k]) for k in tot[v]]
            print(f'   {v}: pick {rk((o, lr, st))} ({t0}); other reading {rk((oa, lra, sta))}; tied at the top '
                  f'{len(tied)}: {", ".join(tied)}; runner-up {rk(table[1][0])} {table[1][1]}; '
                  f'|{tag} - B15| per recipe: median {np.median(dev):.0f}, max {max(dev)}')
        print(f'   totals: ' + '; '.join(f'{v}: ' + ', '.join(f'{rk(k)} {tot[v][k]}' for k in sorted(tot[v]))
                                       for v in VARS))
    # U (mine) vs Ur (reviewer) bit-equality
    rv = {(r['variant'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in read_path(os.path.join(VER, 'indep_c_s2.jsonl'))}
    mu = [r for r in mine_c if r['impl'] == 'U' and r['stage'] == 's2']
    fin_u = [r for r in mu if all(r[f'val_finite_K{K}'] for K in TRAINK)]
    eq = sum(1 for r in fin_u if (k := (r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])) in rv
             and all(r[f'val_K{K}'] == rv[k][f'val_K{K}'] for K in TRAINK))
    nonfin_both = sum(1 for r in mu if r not in fin_u and all(
        rv[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])][f'val_K{K}'] is None for K in TRAINK))
    print(f'my U stage-2 rows bit-equal (val K 1-3) to the reviewer\'s unstacked rows: {eq} of {len(fin_u)} rows with '
          f'finite val; the other {len(mu) - len(fin_u)} rows are diverged nets with non-finite outputs in both '
          f'({nonfin_both}), scored at the majority rate here (t3_stack.score) and as 0 correct by the reviewer')
    rvf = {(r['variant'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in read_path(os.path.join(VER, 'indep_c_final.jsonl'))}
    mf = [r for r in mine_c if r['impl'] == 'U' and r['stage'] == 'final']
    both = [r for r in mf if (r['variant'], r['opt'], r['lr'], r['steps'], r['seed']) in rvf]
    eqf = sum(all(r[f'test_K{K}'] == rvf[(r['variant'], r['opt'], r['lr'], r['steps'], r['seed'])][f'test_K{K}']
                  for K in KS) for r in both)
    print(f'my U finals bit-equal (test K 1-8) to the reviewer\'s unstacked finals: {eqf} of {len(both)} in common '
          f'(my U finals {len(mf)})')

    # ---------------------------------------------------------------- T4c marks at each implementation's picks
    stacked = defaultdict(dict)
    for r in LB.read('t4cd_extrap'):
        if r['protocol'] in ('final', 'shared') and 'error' not in r:
            stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    for r in LB.read('t4cd_extrap_neartie'):
        if 'error' not in r:
            stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    for r in mine_c:
        if r['impl'] == 'S15' and r['stage'] == 'final':
            stacked[(r['variant'], r['opt'], r['lr'], r['steps'])].setdefault(r['seed'], r)
    ufin = defaultdict(dict)
    for r in mf:
        ufin[(r['variant'], r['opt'], r['lr'], r['steps'])][r['seed']] = r

    section('Repair T4c: marks at each implementation\'s own picks (seeds 0-9)')
    allm = defaultdict(list)          # mark name -> [(label, ci)] under the literal reading
    for tag in picks:
        for reading in ('literal', 'alt'):
            pk = {v: picks[tag][v][reading] for v in VARS}
            sets = [('stacked finals', stacked)] + ([('U finals', ufin)] if tag in ('U', 'Ur') else [])
            for flab, src in sets:
                if not all(len(src.get((v,) + pk[v], {})) == 10 for v in VARS):
                    miss = [v for v in VARS if len(src.get((v,) + pk[v], {})) != 10]
                    print(f'{tag} {reading}, {flab}: missing finals for {miss}')
                    continue
                m, P = c_marks({v: src[(v,) + pk[v]] for v in VARS})
                print(f'{tag} picks ({reading} tie reading), {flab}: ' + ', '.join(f'{v} {rk(pk[v])}' for v in VARS))
                print('     P % ' + ', '.join(f'{v} {100 * np.mean(list(P[v].values())):.2f}' for v in VARS))
                for name, ci in m.items():
                    print(f'     {name}: {LB.fmt(ci)} {LB.mark(ci)}')
                    if reading == 'literal':
                        allm[name].append((f'{tag}/{flab}', ci))
    section('Repair T4c: determinacy of each recorded mark (literal tie rule; every implementation and set of finals)')
    for name, lst in allm.items():
        marks = Counter(LB.mark(ci) for _, ci in lst)
        means = [ci['mean'] for _, ci in lst]
        verdict = 'determined by the protocol' if len(marks) == 1 else 'NOT determined by the protocol'
        print(f'{name}: {verdict}; marks {dict(marks)}; mean d from {min(means):+.2f} to {max(means):+.2f}; ' +
              '; '.join(f'{lab} {LB.mark(ci)} {ci["mean"]:+.2f}' for lab, ci in lst))

    section('Repair T4c: unstacked vs stacked finals at the same recipe and seed (P, points)')
    for key in sorted(set(stacked) & set(ufin)):
        a, b = stacked[key], ufin[key]
        if len(a) == 10 and len(b) == 10:
            d = [100 * (prim(b[s]) - prim(a[s])) for s in range(10)]
            print(f'{key[0]} {rk(key[1:])}: P U {100 * np.mean([prim(b[s]) for s in b]):.2f} vs stacked '
                  f'{100 * np.mean([prim(a[s]) for s in a]):.2f}; seed-mean difference {np.mean(d):+.2f}; '
                  f'max |per-seed difference| {max(abs(x) for x in d):.2f}; seeds bit-equal '
                  f'{sum(all(a[s][f"test_K{K}"] == b[s][f"test_K{K}"] for K in KS) for s in range(10))}')

    section('Repair T4c: per-seed P of the two bimodal add recipes (stacked near-tie runs, %)')
    for key in (('add', 'sgd', 0.03, 20000), ('add', 'sgd', 0.03, 5000)):
        by = stacked[key]
        print(f'{key[0]} {rk(key[1:])}: ' + ' '.join(f'{100 * prim(by[s]):.1f}' for s in range(10)) +
              f'  (mean {100 * np.mean([prim(by[s]) for s in range(10)]):.2f})')

    # ---------------------------------------------------------------- K-input check
    section('Repair T4c: K-input check on the saved nets (inference only; t4cd_r1.py kswap)')
    ks = [r for r in LB.read('t4cd_r1_kswap') if 'error' not in r]
    print(f'rows {len(ks)}; reload check (acc(K, K) reproduced exactly, all K): {sum(r["reload_check"] for r in ks)} of {len(ks)}')
    for protocol in ('final', 'shared'):
        for v in VARS:
            rr = [r for r in ks if r['protocol'] == protocol and r['variant'] == v]
            if not rr:
                continue
            same = np.mean([r[f'same_K{K}_as{Kp}'] for r in rr for K in TRAINK for Kp in TRAINK if Kp != K])
            accs = np.mean([r[f'acc_K{K}_as{Kp}'] for r in rr for K in TRAINK for Kp in TRAINK if Kp != K])
            acc0 = np.mean([r[f'acc_K{K}'] for r in rr for K in TRAINK])
            Pn = np.mean([np.mean([r[f'acc_K{K}'] for K in PRIM]) for r in rr])
            Pz = np.mean([np.mean([r[f'acc_K{K}_zero'] for K in PRIM]) for r in rr])
            Pa = [np.mean([np.mean([r[f'acc_K{K}_as{Kp}'] for K in PRIM]) for r in rr]) for Kp in TRAINK]
            print(f'{protocol} {v}: K = 1-3 with another trained K bit: predictions changed {100 * (1 - same):.2f}%, '
                  f'acc {100 * accs:.2f}% (normal {100 * acc0:.2f}%); K = 4-6 P: normal {100 * Pn:.2f}, bit zeroed '
                  f'{100 * Pz:.2f}, bit set to K\' = 1/2/3 ' + '/'.join(f'{100 * x:.2f}' for x in Pa))

    # ---------------------------------------------------------------- T4d
    section('Repair T4d: stage-2 picks and the best loop per faithful implementation (val, tuning seeds, of 15,000)')
    rec_d = [r for r in LB.read('t4cd_hard') if r.get('stage') == 's2' and 'error' not in r]
    pr = {r['cfg']: (r['macs'], r['params']) for r in rec_d}
    loops = [f'{v}_23_T6' for v in VARS]
    dimpls = [('B15', 'recorded', totals_by(rec_d, 'cfg', 5000)),
              ('S5', 'reviewer: 5-net stacks (mlp, lin only)', totals_by(read_path(os.path.join(VER, 'alt_stack_d.jsonl')), 'cfg', 5000)),
              ('S1', 'mine: 1-net stacks', totals_by([r for r in mine_d if r['impl'] == 'S1' and r['stage'] == 's2'], 'cfg', 5000)),
              ('U', 'mine: unstacked', totals_by([r for r in mine_d if r['impl'] == 'U' and r['stage'] == 's2'], 'cfg', 5000)),
              ('Ur', 'reviewer: unstacked', totals_by(read_path(os.path.join(VER, 'indep_d_s2.jsonl')), 'cfg', 5000))]
    s15 = totals_by([r for r in mine_d if r['impl'] == 'S15' and r['stage'] == 's2'], 'cfg', 5000)
    Bd = dimpls[0][2]
    rvd = {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in read_path(os.path.join(VER, 'indep_d_s2.jsonl'))}
    mud = [r for r in mine_d if r['impl'] == 'U' and r['stage'] == 's2']
    com = [r for r in mud if (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) in rvd]
    eqd = sum(1 for r in com if r['finite'] and r['val'] == rvd[(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])]['val'])
    nfd = sum(1 for r in com if not r['finite'] and rvd[(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])]['val'] is None)
    print(f'my U T4d stage-2 rows bit-equal (val) to the reviewer\'s unstacked rows: {eqd} of '
          f'{sum(r["finite"] for r in com)} rows with finite val; {nfd} of {sum(not r["finite"] for r in com)} other rows '
          f'are non-finite in both (scoring convention as above); rows in common {len(com)}, mine {len(mud)}')
    rvdf = {(r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in read_path(os.path.join(VER, 'indep_d_final.jsonl'))}
    mdf = [r for r in mine_d if r['impl'] == 'U' and r['stage'] == 'final'
           and (r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) in rvdf]
    print(f'my U T4d finals bit-equal (test) to the reviewer\'s unstacked finals: '
          f'{sum(r["test"] == rvdf[(r["cfg"], r["opt"], r["lr"], r["steps"], r["seed"])]["test"] for r in mdf)} of '
          f'{len(mdf)} in common')
    rp6 = {(r['opt'], r['lr'], r['steps'], r['seed']): r for r in read_path(os.path.join(VER, 'plain6.jsonl'))}
    m6 = [r for r in mine_d if r['impl'] == 'S15' and r['cfg'] == 'plain_d6']
    eq6 = sum(1 for r in m6 if (k := (r['opt'], r['lr'], r['steps'], r['seed'])) in rp6 and r['val'] == rp6[k]['val']
              and r.get('test') == rp6[k].get('test'))
    print(f'my S15 plain_d6 rows (builder code and stack layout) bit-equal to the reviewer\'s plain6 rows: {eq6} of {len(m6)}')
    dpk = {}
    for tag, desc, tot in dimpls:
        have = [c for c in loops if c in tot]
        if not have:
            continue
        pk = {c: LB.pick_recipe(tot[c]) for c in have}
        order = sorted(have, key=lambda c: (-pk[c][3], pr[c][0], pr[c][1], loops.index(c)))
        best = order[0]
        dp = 5 + int(round((pr[best][1] - D_PLAIN5_PARAMS) / (64 * 64 + 64)))
        pcfg = f'plain_d{dp}'
        psrc = tot if pcfg in tot else (Bd if pcfg in Bd else s15)
        plab = tag if pcfg in tot else ('B15' if pcfg in Bd else 'S15')
        ppk = LB.pick_recipe(psrc[pcfg]) if pcfg in psrc else None
        dpk[tag] = dict(best=best, loop_pick=pk[best][:3], pcfg=pcfg, plain_pick=ppk[:3] if ppk else None,
                        plain_src=plab)
        print(f'{tag} ({desc}): ' + '; '.join(f'{c} {rk(pk[c][:3])} {pk[c][3]}' for c in have) +
              f' -> best loop {best} (margin {pk[order[0]][3] - pk[order[1]][3]} over {order[1]}); plain-param '
              f'{pcfg}' + (f' pick {rk(ppk[:3])} {ppk[3]} ({plab} stage 2)' if ppk else ' (no stage 2)'))
        dev = [abs(tot[c][k] - Bd[c][k]) for c in have for k in tot[c]]
        print(f'     |{tag} - B15| per loop recipe total: median {np.median(dev):.0f}, max {max(dev)}')
    if 'plain_d6' in s15:
        o, lr, st, t0, table = LB.pick_recipe(s15['plain_d6'])
        print(f'S15 (mine, builder code and 15-net stack) plain_d6: pick {rk((o, lr, st))} {t0}; runner-up '
              f'{rk(table[1][0])} {table[1][1]}')

    dst = defaultdict(dict)
    for r in LB.read('t4cd_hard'):
        if r.get('stage') == 'final' and 'error' not in r:
            dst[(r['cfg'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    for r in mine_d:
        if r['impl'] == 'S15' and r['stage'] == 'final':
            dst[(r['cfg'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    dU = defaultdict(dict)
    for r in mine_d:
        if r['impl'] == 'U' and r['stage'] == 'final':
            dU[(r['cfg'], r['opt'], r['lr'], r['steps'])][r['seed']] = r
    acc = lambda by: {s: by[s]['test'] for s in by}
    section('Repair T4d: the pre-registered difference (best loop - plain-param) at each implementation\'s picks')
    dm = []
    for tag, p in dpk.items():
        for flab, src in [('stacked finals', dst)] + ([('U finals', dU)] if tag in ('U', 'Ur') else []):
            a = src.get((p['best'],) + p['loop_pick'], {})
            b = src.get((p['pcfg'],) + p['plain_pick'], {}) if p['plain_pick'] else {}
            if len(a) != 10 or len(b) != 10:
                print(f'{tag}, {flab}: missing finals ({p["best"]} {len(a)}, {p["pcfg"]} {len(b)})')
                continue
            ci, _, _ = LB.paired(acc(a), acc(b))
            dm.append((f'{tag}/{flab}', ci))
            print(f'{tag}, {flab}: {p["best"]} {rk(p["loop_pick"])} ({100 * np.mean(list(acc(a).values())):.2f}) - '
                  f'{p["pcfg"]} {rk(p["plain_pick"])} ({100 * np.mean(list(acc(b).values())):.2f}): {LB.fmt(ci)} {LB.mark(ci)}')
    if dm:
        marks = Counter(LB.mark(ci) for _, ci in dm)
        print(f'T4d best loop - plain-param: {"determined by the protocol" if len(marks) == 1 else "NOT determined by the protocol"}; '
              f'marks {dict(marks)}; mean d from {min(ci["mean"] for _, ci in dm):+.2f} to {max(ci["mean"] for _, ci in dm):+.2f}')
    print('Descriptive pairs (stacked finals at the recorded / S15 picks):')
    canon = {c: LB.pick_recipe(Bd[c])[:3] for c in Bd}
    canon.update({c: LB.pick_recipe(s15[c])[:3] for c in s15 if c not in canon})
    key = lambda c: (c,) + canon[c] if c in canon and len(dst.get((c,) + canon[c], {})) == 10 else None
    for a, b in (('lin_23_T6', 'plain_d6'), ('mlp_23_T6', 'plain_d6'), ('plain_d6', 'plain_d7'), ('plain_d5', 'plain_d6')):
        ka, kb = key(a), key(b)
        if ka and kb:
            ci, _, _ = LB.paired(acc(dst[ka]), acc(dst[kb]))
            print(f'  {a} {rk(ka[1:])} - {b} {rk(kb[1:])}: {LB.fmt(ci)} {LB.mark(ci)}')
    print('U finals at the recorded picks (seeds 0-9):')
    for c in sorted({k[0] for k in dU}):
        for k in [k for k in dU if k[0] == c]:
            x = list(dU[k].values())
            ref = dst.get(k, {})
            print(f'  {c} {rk(k[1:])}: U test {ms([y["test"] for y in x])}' +
                  (f'; stacked {ms([ref[s]["test"] for s in ref])}; max |per-seed U - stacked| '
                   f'{max(abs(100 * (dU[k][s]["test"] - ref[s]["test"])) for s in ref):.2f}' if len(ref) == 10 else ''))
    pk = [r for r in LB.read('t4cd_hard') if r.get('stage') == 'pick'][-1]
    rec_keys = {c: (c,) + canon[c] for c in ('mlp_23_T6', 'plain_d7', 'plain_d5')}
    for a, b in (('mlp_23_T6', 'plain_d7'), ('mlp_23_T6', 'plain_d5'), ('plain_d5', 'plain_d7')):
        A, Bb = dU.get(rec_keys[a], {}), dU.get(rec_keys[b], {})
        if len(A) == 10 and len(Bb) == 10:
            ci, _, _ = LB.paired(acc(A), acc(Bb))
            print(f'  U {a} - {b} (recorded recipes): {LB.fmt(ci)} {LB.mark(ci)}')
    print('recorded best loop', pk['best_variant'])

    section('Repair: costs and failures of the repair runs (t4cd_r1.py)')
    for name, rr in (('t4cd_r1_c', mine_c), ('t4cd_r1_d', mine_d)):
        for impl in ('U', 'S1', 'S15'):
            for stage in ('s2', 'final'):
                x = [r for r in rr if r['impl'] == impl and r['stage'] == stage]
                if not x:
                    continue
                runs = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in x}
                bad = {(r['cfg'], r['opt'], r['lr'], r['seed']) for r in x if r['diverged']}
                tm = sum(r['train_macs'] for r in x if not r['from_checkpoint'])
                print(f'{name} {impl} {stage}: {len(runs)} runs ({len(x)} rows); diverged {len(bad)} runs, all '
                      f'{sorted({(k[1], k[2]) for k in bad})}; training MACs {tm:.4g}')
    for cfg in ('plain_d6',):
        x = [r for r in mine_d if r['cfg'] == cfg and r['stage'] == 'final' and r['impl'] == 'S15']
        if x:
            print(f'{cfg} (T4d, S15 finals): params {x[0]["params"]}; MACs {x[0]["macs"]}; training MACs per run '
                  f'{x[0]["train_macs"]:.4g}; test {ms([r["test"] for r in x])}; diverged {sum(r["diverged"] for r in x)}')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--figs', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    t4c(a.figs)
    t4c_neartie()
    t4c_hops()
    t4d()
    t4d_extra()
    repair_r1()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
