"""T3 analysis: every number in RESULT_T3.md comes from this script (reads results/t3_*.jsonl only).

Run (from code/): OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_analyze.py [--figs]
Accuracy differences are in points (100 x fraction). Marks (SPEC section 0): WORKS if mean >= +0.5 and CI
lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise; HURTS (zero-shot) if the mean drop >= 0.5 and the
CI of the drop excludes 0. CI = 95% percentile bootstrap over seeds (common.paired_ci, 10,000 draws).
"""
import argparse
import csv
import os
from collections import Counter, defaultdict

import numpy as np

import tcommon as T
from tcommon import C

FIG = os.path.join(T.ROOT, 'figures')


def load(name):
    p = os.path.join(T.RESULTS, f'{name}.jsonl')
    return T.read_jsonl(name) if os.path.exists(p) else []


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def hurts(ci_drop):
    return 'HURTS' if ci_drop['mean'] >= 0.5 and ci_drop['lo'] > 0 else 'no'


def fmt_ci(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def ms(xs):
    xs = np.asarray(xs, float) * 100
    return f'{xs.mean():.2f} +- {xs.std(ddof=1) if len(xs) > 1 else 0:.2f}'


def header(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


def sanity(name, rows):
    errs = [r for r in rows if 'error' in r]
    md = [r['check_maxdiff'] for r in rows if 'check_maxdiff' in r and r['check_maxdiff'] == r['check_maxdiff']]
    nan_md = sum(1 for r in rows if 'check_maxdiff' in r and r['check_maxdiff'] != r['check_maxdiff'])
    codes = Counter(r.get('code') for r in rows)
    print(f'{name}: {len(rows)} rows, {len(errs)} error rows, code identities {dict(codes)}')
    if md:
        print(f'  stacked-vs-frozen forward check: max |diff| = {max(md):.2e} over {len(md)} rows'
              f' ({nan_md} rows skipped: the check is skipped for a whole stack that holds a net with'
              f' non-finite outputs)')
        skipped = Counter(r.get('stage') for r in rows if 'check_maxdiff' in r
                          and r['check_maxdiff'] != r['check_maxdiff'])
        if skipped:
            print(f'  skipped checks by stage: {dict(skipped)}')
    divs = Counter(r.get('stage') for r in rows if r.get('diverged'))
    print(f'  diverged runs (rows) by stage: {dict(divs) if divs else 0}')
    for r in errs[:5]:
        print('  error:', r.get('stage'), r.get('arm'), r.get('cfg'), r.get('seed'), r['error'][:120])


# ----------------------------------------------------------------------------- pointer (item 1)

def pointer(rows, figs):
    header('T3.1 pointer chasing')
    sanity('t3_pointer', rows)
    rows = [r for r in rows if 'error' not in r]
    s1 = [r for r in rows if r['stage'] == 's1']
    # stage 1
    for w in sorted({r['width'] for r in s1}):
        for steps in sorted({r['steps'] for r in s1 if r['width'] == w}):
            for K in (2, 3, 4):
                rr = [r for r in s1 if r['width'] == w and r['K'] == K and r['steps'] == steps]
                by = defaultdict(dict)
                for r in rr:
                    by[r['cfg']][r['seed']] = r
                full = {c: d for c, d in by.items() if len(d) == 3}
                if not full:
                    continue
                tab = sorted(((np.mean([x['val'] for x in d.values()]), -list(d.values())[0]['macs'], c)
                              for c, d in full.items()), reverse=True)
                div = sum(r['diverged'] for r in rr)
                print(f'\nstage 1 width {w} K {K} at {steps} steps: {len(full)} configs x 3 tuning seeds, '
                      f'{div} diverged runs')
                for m, negm, c in tab[:5]:
                    print(f'   {c:12s} mean val {100 * m:6.2f}  MACs {-negm}')
                best_var = {}
                for m, negm, c in tab:
                    best_var.setdefault(c.split('_')[0], (c, m))
                print('   best per variant: ' + ', '.join(f'{v} {c} {100 * m:.2f}' for v, (c, m) in best_var.items()))
                vals = [m for m, _, _ in tab]
                print(f'   spread of the 128 config means: min {100 * min(vals):.2f}, median '
                      f'{100 * np.median(vals):.2f}, max {100 * max(vals):.2f}')
    # stage 2
    s2 = [r for r in rows if r['stage'] == 's2']
    for (w, K, arm) in sorted({(r['width'], r['K'], r['arm']) for r in s2}):
        rr = [r for r in s2 if r['width'] == w and r['K'] == K and r['arm'] == arm]
        by = defaultdict(dict)
        for r in rr:
            by[(r['opt'], r['lr'], r['steps'])][r['seed']] = r['val']
        best = max(by.items(), key=lambda kv: (np.mean(list(kv[1].values())), -kv[0][2]))
        div = sum(r['diverged'] for r in rr)
        print(f'stage 2 width {w} K {K} {arm:15s} {rr[0]["cfg"]:12s}: best {best[0]} mean val '
              f'{100 * np.mean(list(best[1].values())):.2f}; {len(rr)} rows, {div} diverged')
    # final
    fin = [r for r in rows if r['stage'] == 'final']
    F = defaultdict(dict)
    for r in fin:
        key = (r['width'], r['K'], r['arm'])
        if r['seed'] in F[key]:
            print('WARNING duplicate final row', key, r['seed'])
            continue
        F[key][r['seed']] = r
    print('\nfinal runs (seeds 0-9): test accuracy % mean +- sd over seeds; majority-class rate of the test sets')
    out_csv = []
    for key in sorted(F):
        d = F[key]
        r0 = next(iter(d.values()))
        div = sum(r['diverged'] for r in d.values())
        print(f'  width {key[0]:3d} K {key[1]} {key[2]:15s} {r0["cfg"]:12s} {r0["opt"]} lr {r0["lr"]} steps '
              f'{r0["steps"]:5d}: test {ms([r["test"] for r in d.values()])} (n={len(d)}), majority '
              f'{100 * np.mean([r["test_majority"] for r in d.values()]):.2f}, diverged {div}; params '
              f'{r0["params"]}, MACs/example {r0["macs"]}, training MACs {r0["train_macs"]:.3e}')
        out_csv.append(dict(width=key[0], K=key[1], arm=key[2], cfg=r0['cfg'],
                            test_mean=100 * np.mean([r['test'] for r in d.values()]),
                            test_sd=100 * np.std([r['test'] for r in d.values()], ddof=1),
                            majority=100 * np.mean([r['test_majority'] for r in d.values()]),
                            params=r0['params'], macs=r0['macs'], train_macs=r0['train_macs']))

    def paired(w, K, a, b):
        da, db = F.get((w, K, a), {}), F.get((w, K, b), {})
        seeds = sorted(set(da) & set(db))
        if len(seeds) < 2:
            return None
        return C.paired_ci([100 * (da[s]['test'] - db[s]['test']) for s in seeds])
    for K in (2, 3, 4):
        mj = {}
        for (w, k, a), d in F.items():
            if k == K:
                for sd, r in d.items():
                    mj[sd] = r['test_majority']
        if mj:
            print(f'  majority-class rate of the K = {K} test sets (seeds {min(mj)}-{max(mj)}): mean '
                  f'{100 * np.mean(list(mj.values())):.2f}, range {100 * min(mj.values()):.2f}-{100 * max(mj.values()):.2f}')
    print('\nHT8 (primary for T3): sc-loop - sc-plain-param, width 64, test accuracy points, mean [95% CI] wins/n')
    for K, pred in ((3, 'WORKS'), (4, 'WORKS'), (2, 'UNCLEAR or FAILS')):
        ci = paired(64, K, 'sc-loop', 'sc-plain-param')
        if ci:
            print(f'  K = {K}: {fmt_ci(ci)}  -> {verdict(ci)}   (prediction: {pred})')
        else:
            print(f'  K = {K}: not available')
    print('\nsecondary paired differences (test points):')
    for w in sorted({k[0] for k in F}):
        for K in (2, 3, 4):
            for b in ('sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
                if w == 64 and b == 'sc-plain-param':
                    continue
                ci = paired(w, K, 'sc-loop', b)
                if ci:
                    print(f'  width {w} K {K} sc-loop - {b:15s}: {fmt_ci(ci)} -> {verdict(ci)}')
            ci = paired(w, K, 'sc-plain-flop', 'sc-plain-param')
            if ci:
                print(f'  width {w} K {K} sc-plain-flop - sc-plain-param: {fmt_ci(ci)} -> {verdict(ci)}')
    if figs and out_csv:
        save_pointer_fig(out_csv)
    return F


def save_pointer_fig(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, 't3_pointer_final.csv')
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    widths = sorted({r['width'] for r in rows})
    arms = ['sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop']
    colors = ['#2a6fdb', '#9aa5b1', '#e08a1e', '#5b8c3a']
    fig, axes = plt.subplots(1, len(widths), figsize=(5.5 * len(widths), 3.8), squeeze=False)
    for ax, w in zip(axes[0], widths):
        for n, a in enumerate(arms):
            xs, ys, es = [], [], []
            for K in (2, 3, 4):
                r = [x for x in rows if x['width'] == w and x['K'] == K and x['arm'] == a]
                if r:
                    xs.append(K + (n - 1.5) * 0.18); ys.append(r[0]['test_mean']); es.append(r[0]['test_sd'])
            ax.bar(xs, ys, width=0.17, yerr=es, color=colors[n], label=a, capsize=2)
        maj = np.mean([x['majority'] for x in rows if x['width'] == w])
        ax.set_xticks([2, 3, 4]); ax.set_xlabel('hops K'); ax.set_ylabel('test accuracy (%)')
        ax.set_title(f'pointer chasing, width {w} (mean +- sd, 10 seeds)\n'
                     f'y axis cut at 85%; majority class {maj:.1f}%', fontsize=9)
        ax.set_ylim(85, 100.5)
    axes[0][0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 't3_pointer_final.png'), dpi=130)
    print('figure: figures/t3_pointer_final.png (+ .csv)')


def pointer_alt(rows, F):
    header('T3.1 EXPLORATORY sensitivity arm sc-loop-alt (best of the 4 configs that ran 20,000-step stage 1)')
    if not rows:
        print('not run')
        return
    sanity('t3_pointer_alt', rows)
    rows = [r for r in rows if 'error' not in r]
    for K in sorted({r['K'] for r in rows if r['stage'] == 's2'}):
        rr = [r for r in rows if r['stage'] == 's2' and r['K'] == K]
        b2 = defaultdict(dict)
        for r in rr:
            b2[(r['opt'], r['lr'], r['steps'])][r['seed']] = r
        bad = sorted({(k[0], k[1]) for k, d in b2.items() for r in d.values() if r['diverged']})
        print(f'stage 2 K {K} {rr[0]["cfg"]}: {len(rr)} runs, {sum(r["diverged"] for r in rr)} diverged '
              f'(optimiser settings with a divergence: {bad})')
    fin = defaultdict(dict)
    for r in rows:
        if r['stage'] == 'final':
            fin[r['K']].setdefault(r['seed'], r)
    for K in sorted(fin):
        d = fin[K]
        r0 = next(iter(d.values()))
        print(f'K {K}: {r0["cfg"]} (stage-1 val at 20k steps {100 * r0["s1_val"]:.2f}, best of {r0["s1_subset"]}); '
              f'{r0["opt"]} lr {r0["lr"]} steps {r0["steps"]}: test {ms([r["test"] for r in d.values()])} (n={len(d)}), '
              f'diverged {sum(r["diverged"] for r in d.values())}, params {r0["params"]}, MACs {r0["macs"]}, '
              f'training MACs {r0["train_macs"]:.3e}')
        for b in ('sc-plain-param', 'sc-loop', 'sc-plain-flop'):
            db = F.get((64, K, b), {})
            seeds = sorted(set(d) & set(db))
            if len(seeds) < 2:
                continue
            if b == 'sc-plain-param':
                ok = all(db[s]['depth'] == r0['plain_param_depth'] for s in seeds)
                note = '' if ok else ' (WARNING: control depth differs)'
            else:
                note = ' (control MAC-matched to the primary pick, not to this arm)' if b == 'sc-plain-flop' else ''
            ci = C.paired_ci([100 * (d[s]['test'] - db[s]['test']) for s in seeds])
            print(f'   sc-loop-alt - {b:15s}: {fmt_ci(ci)} -> {verdict(ci)}{note}')


def pointer_fresh(rows):
    header('T3.1 CONFIRMATION on fresh seeds 10-19 (same picked recipes; not the primary table)')
    if not rows:
        print('not run')
        return
    sanity('t3_pointer_fresh', rows)
    rows = [r for r in rows if 'error' not in r]
    Fr = defaultdict(dict)
    for r in rows:
        Fr[(r['K'], r['arm'])].setdefault(r['seed'], r)
    for (K, arm) in sorted(Fr):
        d = Fr[(K, arm)]
        r0 = next(iter(d.values()))
        print(f'  K {K} {arm:15s} {r0["cfg"]:10s}: test {ms([r["test"] for r in d.values()])} (n={len(d)}), '
              f'majority {100 * np.mean([r["test_majority"] for r in d.values()]):.2f}, '
              f'diverged {sum(r["diverged"] for r in d.values())}')
    for K in sorted({k[0] for k in Fr}):
        for b in ('sc-plain-param', 'sc-plain-same', 'sc-plain-flop'):
            da, db = Fr.get((K, 'sc-loop'), {}), Fr.get((K, b), {})
            seeds = sorted(set(da) & set(db))
            if len(seeds) > 1:
                ci = C.paired_ci([100 * (da[s]['test'] - db[s]['test']) for s in seeds])
                print(f'  K {K} sc-loop - {b:15s} (seeds 10-19): {fmt_ci(ci)} -> {verdict(ci)}')


# ----------------------------------------------------------------------------- extrapolation (item 2)

def extrap(rows, figs):
    header('T3.2 extrapolation (exploratory)')
    if not rows:
        print('not run')
        return
    sanity('t3_extrap', rows)
    rows = [r for r in rows if 'error' not in r]
    s1 = [r for r in rows if r['stage'] == 's1']
    by = defaultdict(dict)
    for r in s1:
        by[(r['cfg'], r['c'])][r['seed']] = r
    full = {k: d for k, d in by.items() if len(d) == 3}
    if full:
        tab = sorted(((np.mean([x['val'] for x in d.values()]), -list(d.values())[0]['macs'], k)
                      for k, d in full.items()), reverse=True)
        print(f'stage 1 (Adam 0.001, 5000 steps): {len(full)} (config, c) x 3 seeds; '
              f'{sum(r["diverged"] for r in s1)} diverged runs. Top 5 by mean val over K <= 3:')
        for m, negm, k in tab[:5]:
            print(f'   {k[0]:8s} c={k[1]} mean val {100 * m:.2f}')
        for c in (0, 1):
            cm = [m for m, _, k in tab if k[1] == c]
            print(f'   c = {c}: best {100 * max(cm):.2f}, median {100 * np.median(cm):.2f}')
    s2 = [r for r in rows if r['stage'] == 's2']
    for arm in sorted({r['arm'] for r in s2}):
        rr = [r for r in s2 if r['arm'] == arm]
        b2 = defaultdict(dict)
        for r in rr:
            b2[(r['opt'], r['lr'], r['steps'])][r['seed']] = r['val']
        best = max(b2.items(), key=lambda kv: (np.mean(list(kv[1].values())), -kv[0][2]))
        print(f'stage 2 {arm:14s} {rr[0]["cfg"]:9s}: best {best[0]} mean val (K<=3) '
              f'{100 * np.mean(list(best[1].values())):.2f}; {sum(r["diverged"] for r in rr)} diverged')
    fin = [r for r in rows if r['stage'] == 'final']
    Fd = defaultdict(dict)
    for r in fin:
        Fd[r['arm']].setdefault(r['seed'], r)
    if not Fd:
        print('no final runs')
        return
    Ks = (1, 2, 3, 4, 5, 6)
    print('\nfinal (seeds 0-9): test accuracy % per K (mean +- sd); K 4-6 never seen in training')
    maj = {K: 100 * np.mean([r[f'test_majority_K{K}'] for d in Fd.values() for r in d.values()]) for K in Ks}
    print('  majority-class rate:     ' + '  '.join(f'K{K} {maj[K]:5.2f}' for K in Ks))
    out = []
    order = ['ex-loop', 'ex-loop-fixT', 'ex-plain-same', 'ex-plain-param', 'ex-plain-flop']
    for arm in [a for a in order if a in Fd]:
        d = Fd[arm]
        r0 = next(iter(d.values()))
        accs = {K: [r[f'test_K{K}'] for r in d.values()] for K in Ks}
        print(f'  {arm:14s} {r0["cfg"]:9s} c={r0["c"]}: ' + '  '.join(
            f'K{K} {100 * np.mean(accs[K]):5.2f}+-{100 * np.std(accs[K], ddof=1):4.2f}' for K in Ks)
            + f'  (n={len(d)}, {r0["opt"]} lr {r0["lr"]} steps {r0["steps"]}, diverged '
              f'{sum(r["diverged"] for r in d.values())}, params {r0["params"]}, MACs {r0["macs"]:.0f}, '
              f'train MACs {r0["train_macs"]:.3e})')
        for K in Ks:
            out.append(dict(arm=arm, K=K, test_mean=100 * np.mean(accs[K]), test_sd=100 * np.std(accs[K], ddof=1),
                            majority=maj[K]))
        if arm == 'ex-loop':
            fx = {K: [r[f'test_fixT_K{K}'] for r in d.values()] for K in Ks}
            print(f'  {"ex-loop @T=3+c":14s} (same nets, scored at T = 3 + c): ' + '  '.join(
                f'K{K} {100 * np.mean(fx[K]):5.2f}' for K in Ks))
            print('  ex-loop MACs per example by K: ' + ', '.join(f'K{K} {r0[f"macs_K{K}"]}' for K in Ks))
            for K in Ks:
                out.append(dict(arm='ex-loop@T=3+c', K=K, test_mean=100 * np.mean(fx[K]),
                                test_sd=100 * np.std(fx[K], ddof=1), majority=maj[K]))
    print('\npaired differences ex-loop - other arm (test points, mean [CI] wins/n; exploratory marks):')
    for b in [a for a in order[1:] if a in Fd]:
        cells = []
        for K in Ks:
            seeds = sorted(set(Fd['ex-loop']) & set(Fd[b]))
            ci = C.paired_ci([100 * (Fd['ex-loop'][s][f'test_K{K}'] - Fd[b][s][f'test_K{K}']) for s in seeds])
            cells.append(f'K{K} {fmt_ci(ci)} {verdict(ci)}')
        print(f'  vs {b}:\n     ' + '\n     '.join(cells))
    if figs and out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        os.makedirs(FIG, exist_ok=True)
        with open(os.path.join(FIG, 't3_extrap.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            wr.writeheader()
            wr.writerows(out)
        fig, ax = plt.subplots(figsize=(6, 4))
        for arm in sorted({o['arm'] for o in out}):
            oo = [o for o in out if o['arm'] == arm]
            ax.errorbar([o['K'] for o in oo], [o['test_mean'] for o in oo], yerr=[o['test_sd'] for o in oo],
                        marker='o', capsize=2, label=arm, ls='--' if '@' in arm else '-')
        ax.plot(Ks, [maj[K] for K in Ks], 'k:', label='majority class')
        ax.axvspan(3.5, 6.5, color='0.92', zorder=0)
        ax.set_xlabel('hops K (trained on K = 1-3; shaded: never seen)')
        ax.set_ylabel('test accuracy (%)')
        ax.set_title('extrapolation to more hops (mean +- sd, 10 seeds)')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, 't3_extrap.png'), dpi=130)
        print('figure: figures/t3_extrap.png (+ .csv)')


# ----------------------------------------------------------------------------- CNN (item 3)

def cnn(rows):
    header('T3.3 CNN on digits10 (exploratory, seeds 0-4)')
    if not rows:
        print('not run')
        return
    sanity('t3_cnn', rows)
    rows = [r for r in rows if 'error' not in r]
    bt = [r for r in rows if r['stage'] == 'base-tune']
    if bt:
        b = defaultdict(dict)
        for r in bt:
            b[(r['lr'], r['steps'])][r['seed']] = r['val']
        print('base recipe tuning (mean val %): ' + ', '.join(
            f'lr {k[0]} / {k[1]}: {100 * np.mean(list(v.values())):.2f}' for k, v in sorted(b.items())))
    bf = {r['seed']: r for r in rows if r['stage'] == 'base-final'}
    if bf:
        r0 = next(iter(bf.values()))
        print(f'base nets (seeds {sorted(bf)}): lr {r0["lr"]} steps {r0["steps"]}, test '
              f'{ms([r["test"] for r in bf.values()])}, params {r0["params"]}, MACs {r0["macs"]}')
    zs = [r for r in rows if r['stage'] == 'zs']
    if zs:
        print('\nzero-shot loops on trained bases (test points; drop = base - looped; HURTS mark per cell):')
        cells = defaultdict(dict)
        for r in zs:
            cells[(r['variant'], r['i'], r['j'], r['T'])][r['seed']] = r
        n_h = Counter()
        n_all = Counter()
        for k in sorted(cells):
            d = cells[k]
            ci = C.paired_ci([100 * (r['base_test'] - r['test']) for r in d.values()])
            h = hurts(ci)
            n_all[k[0]] += 1
            n_h[k[0]] += h == 'HURTS'
            fp = np.mean([r['fp_ratio'] for r in d.values()])
            print(f'  {k[0]} ({k[1]},{k[2]}) T={k[3]}: drop {fmt_ci(ci)} {h}; fixed-point ratio {fp:.3f}; '
                  f'looped test {ms([r["test"] for r in d.values()])}')
        print('  share of cells that HURT: ' + ', '.join(f'{v} {n_h[v]}/{n_all[v]}' for v in n_all))
        for v in ('rep', 'add'):
            dr, fps, Ts = [], [], []
            for k, d in cells.items():
                if k[0] == v:
                    dr.append(np.mean([100 * (r['base_test'] - r['test']) for r in d.values()]))
                    fps.append(np.mean([r['fp_ratio'] for r in d.values()]))
                    Ts.append(k[3])
            if len(dr) > 2:
                print(f'  {v}: Spearman(T, drop) = {C.spearman(Ts, dr):+.2f}; Spearman(fixed-point ratio, drop) = '
                      f'{C.spearman(fps, dr):+.2f} over {len(dr)} cells')
    for stage, a, b in (('ft', 'ft-loop', 'ft-noloop'), ('sc', 'sc-loop', 'sc-plain-param')):
        s1 = [r for r in rows if r['stage'] == f'{stage}-s1']
        if s1:
            by = defaultdict(dict)
            for r in s1:
                by[r['cfg']][r['seed']] = r['val']
            tab = sorted(((np.mean(list(d.values())), c) for c, d in by.items() if len(d) == 3), reverse=True)
            print(f'\n{stage} stage 1: {len(tab)} configs; top 3: ' + ', '.join(f'{c} {100 * m:.2f}' for m, c in tab[:3])
                  + f'; diverged runs {sum(r["diverged"] for r in s1)}')
        s2 = [r for r in rows if r['stage'] == f'{stage}-s2']
        for arm in (a, b):
            rr = [r for r in s2 if r['arm'] == arm]
            if rr:
                b2 = defaultdict(dict)
                for r in rr:
                    b2[(r['lr'], r['steps'])][r['seed']] = r['val']
                best = max(b2.items(), key=lambda kv: (np.mean(list(kv[1].values())), -kv[0][1]))
                print(f'{stage} stage 2 {arm} {rr[0]["cfg"]}: best lr/steps {best[0]} mean val '
                      f'{100 * np.mean(list(best[1].values())):.2f}; diverged {sum(r["diverged"] for r in rr)}')
        fin = defaultdict(dict)
        for r in rows:
            if r['stage'] == f'{stage}-final':
                fin[r['arm']].setdefault(r['seed'], r)
        for arm in (a, b):
            if arm in fin:
                d = fin[arm]
                r0 = next(iter(d.values()))
                print(f'{stage} final {arm:15s} {r0["cfg"]:10s} lr {r0["lr"]} steps {r0["steps"]}: test '
                      f'{ms([r["test"] for r in d.values()])} (n={len(d)}), diverged '
                      f'{sum(r["diverged"] for r in d.values())}, params {r0["params"]}, MACs {r0["macs"]}, '
                      f'training MACs {r0["train_macs"]:.3e}')
        if a in fin and b in fin:
            seeds = sorted(set(fin[a]) & set(fin[b]))
            ci = C.paired_ci([100 * (fin[a][s]['test'] - fin[b][s]['test']) for s in seeds])
            print(f'{stage}: {a} - {b} (test points): {fmt_ci(ci)} -> {verdict(ci)}')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--figs', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    F = pointer(load('t3_pointer'), a.figs)
    pointer_alt(load('t3_pointer_alt'), F)
    pointer_fresh(load('t3_pointer_fresh'))
    extrap(load('t3_extrap'), a.figs)
    cnn(load('t3_cnn'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
