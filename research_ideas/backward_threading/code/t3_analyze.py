"""T3 analysis: every number in RESULT_T3.md comes from this script. It reads results/t3_*.jsonl; for one
comparison it also reads the reviewer's stage-1 rows verify/T3_r1/s1_20k_shard{0,1}.jsonl (read-only).

Run (from code/): OMP_NUM_THREADS=1 ~/.venvs/orin/bin/python t3_analyze.py [--figs]
Accuracy differences are in points (100 x fraction). Marks (SPEC section 0): WORKS if mean >= +0.5 and CI
lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise; HURTS (zero-shot) if the mean drop >= 0.5 and the
CI of the drop excludes 0. CI = 95% percentile bootstrap over seeds (common.paired_ci, 10,000 draws).
Repair round 1 (2026-12-24): divergences are counted as rows and as runs (a stage-2 run writes a 5,000- and
a 20,000-step row); stage-1 tables show exact counts of correct val answers; section pointer_r1 analyses the
SPEC stage 1 (results/t3_pointer_r1_s1.jsonl) and the runs that follow it (results/t3_pointer_r1.jsonl).
The pre-repair version of this script is code/superseded_t3_r0/t3_analyze.py.
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

import tcommon as T
from tcommon import C

FIG = os.path.join(T.ROOT, 'figures')


def load(name):
    p = os.path.join(T.RESULTS, f'{name}.jsonl')
    return T.read_jsonl(name) if os.path.exists(p) else []


def load_path(path):
    """Read-only JSONL reader for a file outside results/ (the reviewer's records); [] if absent."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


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


# A training run can write several rows (one per checkpoint, e.g. 5,000 and 20,000 steps of one stage-2 run).
# Rows of one run share these fields; 'steps' / 'from_checkpoint' / accuracies differ.
RUNKEY = ('item', 'protocol', 'stage', 'arm', 'width', 'K', 'cfg', 'c', 'variant', 'i', 'j', 'T', 'opt', 'lr',
          'seed')


def run_key(r):
    return tuple(r.get(k) for k in RUNKEY)


def div_counts(rows):
    """(diverged rows, rows, diverged runs, runs). A run is diverged if any of its rows is (the flag is sticky)."""
    runs = defaultdict(list)
    for r in rows:
        runs[run_key(r)].append(r)
    return (sum(bool(r.get('diverged')) for r in rows), len(rows),
            sum(any(bool(x.get('diverged')) for x in rr) for rr in runs.values()), len(runs))


def fmt_div(rows):
    dr, n, dru, nru = div_counts(rows)
    return f'diverged rows {dr} of {n}, diverged runs {dru} of {nru}'


def exact(v, n=5000):
    """Number of correct answers out of n (val and test sets have 5,000 examples)."""
    return int(round(v * n))


def same_num(a, b):
    return (a == b) or (a != a and b != b)   # NaN == NaN for this purpose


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
        per = defaultdict(float)
        for r in rows:
            if 'check_maxdiff' in r and r['check_maxdiff'] == r['check_maxdiff']:
                per[r.get('stage')] = max(per[r.get('stage')], r['check_maxdiff'])
        print('  max |diff| by stage: ' + ', '.join(f'{k} {v:.1e}' for k, v in sorted(per.items(), key=str)))
    for st in sorted({r.get('stage') for r in rows if 'error' not in r}, key=str):
        rr = [r for r in rows if r.get('stage') == st and 'error' not in r]
        print(f'  stage {st}: {fmt_div(rr)}')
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
                      f'{div} diverged rows (one row per run at this step count)')
                for m, negm, c in tab[:5]:
                    tot = sum(exact(x['val']) for x in full[c].values())
                    print(f'   {c:12s} mean val {100 * m:6.2f} ({tot} of 15,000 correct)  MACs {-negm}')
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
        print(f'stage 2 width {w} K {K} {arm:15s} {rr[0]["cfg"]:12s}: best {best[0]} mean val '
              f'{100 * np.mean(list(best[1].values())):.2f}; {fmt_div(rr)}')
    s2w = defaultdict(list)
    for r in s2:
        s2w[r['width']].append(r)
    for w, rr in sorted(s2w.items()):
        print(f'stage 2 width {w}, all K and arms: {fmt_div(rr)}')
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


def save_pointer_fig(rows, name='t3_pointer_final', subtitle='first run (5,000-step stage 1)', seeds=None):
    """Bar chart of final test accuracy (mean +- sd over seeds 0-9) per K and arm; per-seed dots if given.
    Data: figures/<name>.csv (summary) and figures/<name>_seeds.csv (per seed, if given)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(FIG, f'{name}.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    if seeds:
        with open(os.path.join(FIG, f'{name}_seeds.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(seeds[0].keys()))
            wr.writeheader()
            wr.writerows(seeds)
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
                    if seeds:
                        pts = [x['test'] for x in seeds if x['K'] == K and x['arm'] == a]
                        ax.plot([xs[-1]] * len(pts), pts, 'k.', ms=3, zorder=3)
            ax.bar(xs, ys, width=0.17, yerr=None if seeds else es, color=colors[n], label=a, capsize=2)
        maj = np.mean([x['majority'] for x in rows if x['width'] == w])
        ax.set_xticks([2, 3, 4]); ax.set_xlabel('hops K'); ax.set_ylabel('test accuracy (%)')
        what = 'bars: mean, dots: seeds' if seeds else 'mean +- sd'
        ax.set_title(f'pointer chasing, width {w}, {subtitle}\n({what}, seeds 0-9; '
                     f'y axis cut at 80%; majority class {maj:.1f}%)', fontsize=8)
        ax.set_ylim(80, 100.8)
    axes[0][0].legend(fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f'{name}.png'), dpi=130)
    print(f'figure: figures/{name}.png (+ .csv)')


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
        print(f'stage 2 K {K} {rr[0]["cfg"]}: {fmt_div(rr)} '
              f'(optimiser settings with a divergence: {bad})')
    rr = [r for r in rows if r['stage'] == 's2']
    print(f'stage 2, all K: {fmt_div(rr)} (each run writes a 5,000-step and a 20,000-step row)')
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
        tot = {k: sum(int(round(x['val'] * 6000)) for x in d.values()) for k, d in full.items()}
        top = max(tot.values())
        tied = sorted(k for k, t in tot.items() if t == top)
        print(f'   (config, c) pairs with the top exact count ({top} of 18,000 val answers): {len(tied)} {tied}')
    s2 = [r for r in rows if r['stage'] == 's2']
    for arm in sorted({r['arm'] for r in s2}):
        rr = [r for r in s2 if r['arm'] == arm]
        b2 = defaultdict(dict)
        for r in rr:
            b2[(r['opt'], r['lr'], r['steps'])][r['seed']] = r['val']
        best = max(b2.items(), key=lambda kv: (np.mean(list(kv[1].values())), -kv[0][2]))
        print(f'stage 2 {arm:14s} {rr[0]["cfg"]:9s}: best {best[0]} mean val (K<=3) '
              f'{100 * np.mean(list(best[1].values())):.2f}; {fmt_div(rr)}')
    if s2:
        print(f'stage 2, all arms: {fmt_div(s2)}')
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
    return Fd


def r1_flop_extra(w128rows, F, xrows, Fd):
    """Repair r1 / B2, secondary parts: MAC-closest plain-flop at width 128 (8 layers) and in the extrapolation
    part (12 layers), against the first run's arms (same seeds, streams and data)."""
    header('REPAIR r1 / B2 (secondary): MAC-closest plain-flop at width 128 and in the extrapolation part')
    if w128rows:
        sanity('t3_pointer_r1_w128', w128rows)
        rows = [r for r in w128rows if 'error' not in r]
        for K in (2, 3, 4):
            s2 = [r for r in rows if r['stage'] == 's2' and r['K'] == K]
            fin = {r['seed']: r for r in rows if r['stage'] == 'final' and r['K'] == K}
            if not fin:
                continue
            rec, v, _ = s2_pick(s2)
            r0 = next(iter(fin.values()))
            assert rec == (r0['opt'], r0['lr'], r0['steps'])
            bad = sorted({(r['opt'], r['lr'], r['steps']) for r in s2 if r['diverged']})
            print(f'  width 128 K {K}: diverged tuning rows at (opt, lr, steps) {bad}; at the pick: '
                  f'{sum(1 for r in s2 if r["diverged"] and (r["opt"], r["lr"], r["steps"]) == rec)}')
            print(f'  width 128 K {K} {r0["cfg"]} [{r0["flop_rule"]}]: stage-2 pick {rec} mean val {v:.2f}; {fmt_div(s2)}; '
                  f'test {ms([r["test"] for r in fin.values()])}; params {r0["params"]}, MACs {r0["macs"]}, '
                  f'training MACs {r0["train_macs"]:.3e}')
            for arm in ('sc-loop', 'sc-plain-flop', 'sc-plain-param', 'sc-plain-same'):
                ci = paired_rows(F.get((128, K, arm), {}), fin)
                if ci:
                    print(f'     width 128 {arm} ({next(iter(F[(128, K, arm)].values()))["cfg"]}) - {r0["cfg"]}: '
                          f'{fmt_ci(ci)} -> {verdict(ci)}')
    if xrows and Fd:
        sanity('t3_extrap_r1', xrows)
        rows = [r for r in xrows if 'error' not in r]
        s2 = [r for r in rows if r['stage'] == 's2']
        by = defaultdict(dict)
        for r in s2:
            by[(r['opt'], r['lr'], r['steps'])][r['seed']] = int(round(r['val'] * 6000))
        cand = sorted(((sum(d.values()), -k[2], -OPT_ORDER.index((k[0], k[1])), k) for k, d in by.items()
                       if len(d) == 3), reverse=True)
        fin = {r['seed']: r for r in rows if r['stage'] == 'final'}
        r0 = next(iter(fin.values()))
        assert cand[0][3] == (r0['opt'], r0['lr'], r0['steps'])
        bad = sorted({(r['opt'], r['lr'], r['steps']) for r in s2 if r['diverged']})
        print(f'  extrapolation 12 layers: diverged tuning rows at (opt, lr, steps) {bad}; at the pick: '
              f'{sum(1 for r in s2 if r["diverged"] and (r["opt"], r["lr"], r["steps"]) == cand[0][3])}')
        Ks = (1, 2, 3, 4, 5, 6)
        print(f'  extrapolation {r0["cfg"]} [{r0["flop_rule"]}]: stage-2 pick {cand[0][3]} mean val (K<=3) '
              f'{cand[0][0] / 180:.2f}; {fmt_div(s2)}; params {r0["params"]}, MACs {r0["macs"]:.0f}, training MACs '
              f'{r0["train_macs"]:.3e}')
        print('     test: ' + '  '.join(f'K{K} {ms([r[f"test_K{K}"] for r in fin.values()])}' for K in Ks))
        for arm in ('ex-loop', 'ex-plain-flop'):
            if arm in Fd:
                seeds = sorted(set(Fd[arm]) & set(fin))
                cells = []
                for K in Ks:
                    ci = C.paired_ci([100 * (Fd[arm][s][f'test_K{K}'] - fin[s][f'test_K{K}']) for s in seeds])
                    cells.append(f'K{K} {fmt_ci(ci)} {verdict(ci)}')
                print(f'     {arm} ({next(iter(Fd[arm].values()))["cfg"]}) - {r0["cfg"]}:\n        '
                      + '\n        '.join(cells))


def plain_macs_formula(depth, w, d_in, n_out=6):
    return d_in * w + (depth - 1) * w * w + w * n_out


def matching(old, r1, w128rows, xrows, xr1rows):
    """RESULT section 2.5: parameter and MAC matching of the controls, from the final rows."""
    header('Parameter and MAC matching of the controls (RESULT 2.5)')

    def pct(a, b):
        return 100.0 * (a - b) / b
    P = [r for r in r1 if r.get('protocol') == 's1-20k' and r['stage'] == 'final']
    for K in (3, 4, 2):
        rows = {r['arm']: r for r in P if r['K'] == K}
        if 'sc-loop' not in rows:
            continue
        lp, ps, pp, pf = rows['sc-loop'], rows['sc-plain-same'], rows['sc-plain-param'], rows['sc-plain-flop']
        p = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}[lp['variant']]
        formula = 5 + (lp['T'] - 1) * (lp['j'] - lp['i'] + 1 + p)
        fm = plain_macs_formula(formula, 64, 42)
        print(f'r1 K {K} {lp["cfg"]}: path {lp["params"] - ps["params"]} parameters; plain-param {pp["cfg"]} '
              f'{pp["params"]} vs loop {lp["params"]} ({pct(pp["params"], lp["params"]):+.1f}%); loop MACs {lp["macs"]}; '
              f'plain-flop {pf["cfg"]} {pf["macs"]} MACs ({pct(pf["macs"], lp["macs"]):+.2f}%); SPEC formula depth '
              f'{formula}: {fm} MACs ({pct(fm, lp["macs"]):+.1f}%)')
    for w in (64, 128):
        F = {r['arm']: r for r in old if r['stage'] == 'final' and r['width'] == w and r['K'] == 3}
        if not F:
            continue
        lp, ps, pp, pf = F['sc-loop'], F['sc-plain-same'], F['sc-plain-param'], F['sc-plain-flop']
        src = [r for r in r1 if r.get('protocol') == 's1-5k' and r['stage'] == 'final'] if w == 64 else \
            [r for r in w128rows if r['stage'] == 'final']
        d8 = src[0] if src else None
        line = (f'first run, width {w}, {lp["cfg"]}: path {lp["params"] - ps["params"]} parameters; plain-param '
                f'{pp["cfg"]} {pp["params"]} vs loop {lp["params"]} ({pct(pp["params"], lp["params"]):+.1f}%); loop MACs '
                f'{lp["macs"]}; first-RESULT plain-flop {pf["cfg"]} {pf["macs"]} ({pct(pf["macs"], lp["macs"]):+.1f}%)')
        if d8:
            line += f'; repair plain-flop {d8["cfg"]} {d8["macs"]} ({pct(d8["macs"], lp["macs"]):+.1f}%)'
        print(line)
    xf = {r['arm']: r for r in xrows if r.get('stage') == 'final'}
    x1 = [r for r in xr1rows if r.get('stage') == 'final']
    if xf and x1:
        ref = xf['ex-loop-fixT']['macs']
        print(f'extrapolation: loop at T = 3 + c = {ref:.0f} MACs; first-RESULT ex-plain-flop {xf["ex-plain-flop"]["cfg"]} '
              f'{xf["ex-plain-flop"]["macs"]:.0f} ({pct(xf["ex-plain-flop"]["macs"], ref):+.1f}%); repair {x1[0]["cfg"]} '
              f'{x1[0]["macs"]:.0f} ({pct(x1[0]["macs"], ref):+.1f}%)')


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
        if stage == 'ft' and bf:
            # r1 wording check: how far did fine-tuning move the base nets? (test answers out of the test set)
            for arm in (a, b):
                if arm in fin:
                    eq = sum(same_num(fin[arm][s]['test'], bf[s]['test']) for s in fin[arm] if s in bf)
                    print(f'  ft {arm}: test accuracy equals the untouched base net in {eq} of {len(fin[arm])} seeds')
            rr = [r for r in s2 if r['arm'] == a]
            if rr:
                b2 = defaultdict(dict)
                for r in rr:
                    b2[(r['lr'], r['steps'])][r['seed']] = r['val']
                print('  ft stage 2 ft-loop mean val (tuning seeds) by recipe: ' + ', '.join(
                    f'{k}: {100 * np.mean(list(v.values())):.2f}' for k, v in sorted(b2.items())))


# ----------------------------------------------------------------------------- repair round 1 (pointer)

OPT_ORDER = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
ARMS4 = ['sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop']


def s1_table(rows, K, steps):
    """Stage-1 ranking by exact counts: (correct val answers over the 3 tuning seeds, -MACs, cfg), best first."""
    by = defaultdict(dict)
    for r in rows:
        if r['stage'] == 's1' and r['width'] == 64 and r['K'] == K and r['steps'] == steps and 'error' not in r:
            by[r['cfg']][r['seed']] = r
    full = {c: d for c, d in by.items() if len(d) == 3}
    return sorted(((sum(exact(x['val']) for x in d.values()), -d[100]['macs'], c) for c, d in full.items()),
                  reverse=True), full


def s2_pick(rows):
    """Stage-2 pick by exact counts; ties: fewer steps, then the earlier optimiser of the grid."""
    by = defaultdict(dict)
    for r in rows:
        by[(r['opt'], r['lr'], r['steps'])][r['seed']] = exact(r['val'])
    cand = sorted(((sum(d.values()), -k[2], -OPT_ORDER.index((k[0], k[1])), k) for k, d in by.items()
                   if len(d) == 3), reverse=True)
    return cand[0][3], cand[0][0] / 150.0, len(cand)


def paired_rows(da, db, field='test'):
    seeds = sorted(set(da) & set(db))
    if len(seeds) < 2:
        return None
    return C.paired_ci([100 * (da[s][field] - db[s][field]) for s in seeds])


def pointer_r1(s1, r1, old, oldfresh, figs):
    header('REPAIR r1 / B1: the SPEC stage 1 (Adam 0.001, 20,000 steps), width 64, K = 2, 3, 4; then stage 2, '
           'seeds 0-9 and 10-19')
    if not s1:
        print('not run')
        return
    sanity('t3_pointer_r1_s1', s1)
    s1 = [r for r in s1 if 'error' not in r]
    old = [r for r in old if 'error' not in r]
    # 1. reproduction checks against the first run
    o1 = {(r['K'], r['cfg'], r['seed'], r['steps']): r for r in old if r['stage'] == 's1' and r['width'] == 64}
    for steps in (5000, 20000):
        pairs = [(r, o1[(r['K'], r['cfg'], r['seed'], steps)]) for r in s1 if r['steps'] == steps
                 and (r['K'], r['cfg'], r['seed'], steps) in o1]
        same = sum(same_num(a['val'], b['val']) and same_num(a['val_loss'], b['val_loss']) for a, b in pairs)
        print(f'reproduction: r1 stage-1 rows at {steps} steps equal to the first run\'s rows (val and val loss, '
              f'bit for bit): {same} of {len(pairs)}')
    picks = {}
    for K in (2, 3, 4):
        tab, full = s1_table(s1, K, 20000)
        rrK = [r for r in s1 if r['K'] == K]
        print(f'\nr1 stage 1, K = {K}, 20,000 steps: {len(full)} configs x 3 tuning seeds; {fmt_div(rrK)} '
              f'(each run writes a 5,000- and a 20,000-step row)')
        for tot, negm, c in tab[:8]:
            print(f'   {c:10s} {tot:6d} of 15,000 correct = {tot / 150:.3f}%  MACs {-negm}')
        top = tab[0][0]
        tied = [c for t, _, c in tab if t == top]
        print(f'   configs tied at the top count: {len(tied)} {tied if len(tied) <= 12 else ""}')
        cs = [c for _, _, c in tab]
        rk = cs.index('mlp_12_T2')
        print(f'   mlp_12_T2 (the first run\'s 5,000-step pick) ranks {rk + 1} with {tab[rk][0]} of 15,000')
        best_var = {}
        for t, negm, c in tab:
            best_var.setdefault(c.split('_')[0], (c, t))
        print('   best per variant: ' + ', '.join(f'{v} {c} {t / 150:.2f}' for v, (c, t) in best_var.items()))
        vals = [t / 150 for t, _, _ in tab]
        print(f'   spread of the config means: min {min(vals):.2f}, median {np.median(vals):.2f}, max {max(vals):.2f}')
        fl = sorted(((np.mean([x['val'] for x in d.values()]), -d[100]['macs'], c) for c, d in full.items()),
                    reverse=True)
        print(f'   pick {tab[0][2]}; the first run\'s float rule on the same rows picks {fl[0][2]}; ranks 1-3 span '
              f'{tab[0][0] - tab[2][0]} of 15,000 answers = {(tab[0][0] - tab[2][0]) / 150:.2f} points')
        t5, _ = s1_table(s1, K, 5000)
        print(f'   (the same r1 rows at their 5,000-step checkpoint pick {t5[0][2]}, {t5[0][0]} of 15,000)')
        picks[K] = tab[0][2]
        # read-only comparison with the reviewer's run of the same stage 1 (verify/T3_r1, 6-net stacks: K = 3, 4
        # x 3 seeds per stack instead of 9). Same code and streams; only the stack size differs.
        rv = [r for p in ('s1_20k_shard0', 's1_20k_shard1')
              for r in load_path(os.path.join(T.ROOT, 'verify', 'T3_r1', f'{p}.jsonl'))]
        rv = [dict(r, stage='s1') for r in rv if r['K'] == K and 'error' not in r]
        if rv:
            tv, fv = s1_table(rv, K, 20000)
            mine = {c: t for t, _, c in tab}
            theirs = {c: t for t, _, c in tv}
            common_c = sorted(set(mine) & set(theirs))
            diffs = [abs(mine[c] - theirs[c]) for c in common_c]
            rk_v = [c for _, _, c in tv].index(tab[0][2]) + 1
            rk_m = [c for _, _, c in tab].index(tv[0][2]) + 1
            eq = 0
            for c in common_c:
                for s in (100, 101, 102):
                    eq += same_num(full[c][s]['val'], fv[c][s]['val'])
            print(f'   reviewer\'s 6-net-stack run (read-only, verify/T3_r1): pick {tv[0][2]} ({tv[0][0]}); my pick '
                  f'ranks {rk_v} there ({theirs[tab[0][2]]}); their pick ranks {rk_m} here ({mine[tv[0][2]]}). '
                  f'{len(common_c)} configs in both; val rows bit-equal {eq} of {3 * len(common_c)}; |difference of '
                  f'the 15,000-answer totals| median {np.median(diffs):.0f}, max {max(diffs)}; Spearman of the '
                  f'totals {C.spearman([mine[c] for c in common_c], [theirs[c] for c in common_c]):+.3f}')
    if len(s1) and not r1:
        return
    r1 = [r for r in r1 if 'error' not in r]
    sanity('t3_pointer_r1', r1)
    for proto in sorted({r.get('protocol') for r in r1}):
        for st in ('s2', 'final', 'fresh'):
            rr = [r for r in r1 if r.get('protocol') == proto and r['stage'] == st]
            if rr:
                print(f'  protocol {proto}, stage {st}: {fmt_div(rr)}; code identities '
                      f'{dict(Counter(r["code"] for r in rr))}')
    P = [r for r in r1 if r.get('protocol') == 's1-20k']
    # 2. stage 2
    print('\nr1 stage 2 (protocol s1-20k): pick per arm by exact counts (correct val answers over 3 seeds)')
    picks2 = {}
    for K in (2, 3, 4):
        for arm in ARMS4:
            rr = [r for r in P if r['stage'] == 's2' and r['K'] == K and r['arm'] == arm]
            if not rr:
                continue
            assert rr[0]['matched_cfg'] == picks[K], (K, arm, rr[0]['matched_cfg'], picks[K])
            rec, v, nc = s2_pick(rr)
            picks2[(K, arm)] = rec
            extra = f' [{rr[0].get("flop_rule")}]' if arm == 'sc-plain-flop' else ''
            badset = sorted({(r['opt'], r['lr']) for r in rr if r['diverged']})
            at_pick = sum(1 for r in rr if r['diverged'] and (r['opt'], r['lr'], r['steps']) == rec)
            print(f'  K {K} {arm:15s} {rr[0]["cfg"]:10s}{extra}: pick {rec} mean val {v:.2f} ({nc} recipes); '
                  f'{fmt_div(rr)}; optimisers with a divergence {badset}; diverged rows at the picked recipe {at_pick}')
        rr = [r for r in P if r['stage'] == 's2' and r['K'] == K]
        if rr:
            print(f'  K {K} stage 2, all arms: {fmt_div(rr)}')
    # same control nets, same stacks -> rows must equal the first run's
    oldS2 = {(r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']): r for r in old
             if r['stage'] == 's2' and r['width'] == 64 and r['arm'] in ('sc-plain-same', 'sc-plain-param')}
    pairs = [(r, oldS2[(r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed'])]) for r in P
             if r['stage'] == 's2' and r['arm'] in ('sc-plain-same', 'sc-plain-param')
             and (r['K'], r['cfg'], r['opt'], r['lr'], r['steps'], r['seed']) in oldS2]
    same = sum(same_num(a['val'], b['val']) and same_num(a['val_loss'], b['val_loss']) for a, b in pairs)
    print(f'reproduction: r1 stage-2 rows of plain-same / plain-param equal to the first run\'s: {same} of {len(pairs)}')
    # 3. finals
    F1, Fr1 = defaultdict(dict), defaultdict(dict)
    for r in P:
        if r['stage'] == 'final':
            F1[(r['K'], r['arm'])].setdefault(r['seed'], r)
        elif r['stage'] == 'fresh':
            Fr1[(r['K'], r['arm'])].setdefault(r['seed'], r)
    for name, D in (('final', F1), ('fresh', Fr1)):
        for (K, arm), d in D.items():
            r0 = next(iter(d.values()))
            rec = (r0['opt'], r0['lr'], r0['steps'])
            if picks2.get((K, arm)) != rec:
                print(f'WARNING {name} K {K} {arm}: recipe {rec} is not the stage-2 pick {picks2.get((K, arm))}')
    OF = {(r['K'], r['arm'], r['seed']): r for r in old if r['stage'] == 'final' and r['width'] == 64}
    OFr = {(r['K'], r['arm'], r['seed']): r for r in oldfresh if 'error' not in r}
    for name, D, O in (('final', F1, OF), ('fresh', Fr1, OFr)):
        pairs = [(r, O[(K, arm, s)]) for (K, arm), d in D.items() if arm in ('sc-plain-same', 'sc-plain-param')
                 for s, r in d.items() if (K, arm, s) in O and O[(K, arm, s)]['cfg'] == r['cfg']]
        same = sum(same_num(a['test'], b['test']) and same_num(a['val'], b['val']) for a, b in pairs)
        print(f'reproduction: r1 {name} rows of plain-same / plain-param equal to the first run\'s (val and test): '
              f'{same} of {len(pairs)}')
    out_csv = []
    for name, D, seeds_lbl in (('final', F1, 'seeds 0-9'), ('fresh', Fr1, 'seeds 10-19')):
        print(f'\nr1 {name} runs ({seeds_lbl}), protocol s1-20k: test % mean +- sd')
        for K in (2, 3, 4):
            for arm in ARMS4:
                d = D.get((K, arm))
                if not d:
                    continue
                r0 = next(iter(d.values()))
                te = [r['test'] for r in d.values()]
                n100 = sum(exact(t) == 5000 for t in te)
                others = [100 * t for t in te if exact(t) < 5000]
                rng = f', others {min(others):.2f}-{max(others):.2f}' if others else ''
                print(f'  K {K} {arm:15s} {r0["cfg"]:10s} {r0["opt"]} lr {r0["lr"]} steps {r0["steps"]:5d}: test '
                      f'{ms(te)} (n={len(d)}; {n100} at 100.00%{rng}), majority '
                      f'{100 * np.mean([r["test_majority"] for r in d.values()]):.2f} '
                      f'({100 * min(r["test_majority"] for r in d.values()):.2f}-'
                      f'{100 * max(r["test_majority"] for r in d.values()):.2f}), {fmt_div(list(d.values()))}; '
                      f'params {r0["params"]}, MACs {r0["macs"]}, training MACs {r0["train_macs"]:.3e}')
                if name == 'final':
                    out_csv.append(dict(protocol='s1-20k', width=64, K=K, arm=arm, cfg=r0['cfg'],
                                        test_mean=100 * np.mean(te), test_sd=100 * np.std(te, ddof=1),
                                        n_at_100=n100, majority=100 * np.mean([r['test_majority'] for r in d.values()]),
                                        params=r0['params'], macs=r0['macs'], train_macs=r0['train_macs']))
    print('\nHT8 (PRIMARY, repaired protocol s1-20k): sc-loop - sc-plain-param, width 64, test points, seeds 0-9')
    for K, pred in ((3, 'WORKS'), (4, 'WORKS'), (2, 'UNCLEAR or FAILS')):
        ci = paired_rows(F1.get((K, 'sc-loop'), {}), F1.get((K, 'sc-plain-param'), {}))
        print(f'  K = {K}: ' + (f'{fmt_ci(ci)}  -> {verdict(ci)}   (prediction: {pred})' if ci else 'not available'))
    for name, D in (('seeds 0-9', F1), ('fresh seeds 10-19', Fr1)):
        print(f'\nr1 secondary paired differences, {name} (test points):')
        for K in (2, 3, 4):
            for a, b in (('sc-loop', 'sc-plain-param'), ('sc-loop', 'sc-plain-same'), ('sc-loop', 'sc-plain-flop'),
                         ('sc-plain-flop', 'sc-plain-param'), ('sc-plain-same', 'sc-plain-param')):
                ci = paired_rows(D.get((K, a), {}), D.get((K, b), {}))
                if ci:
                    print(f'  K {K} {a} - {b}: {fmt_ci(ci)} -> {verdict(ci)}')
    # 4. SPEC-protocol loop vs the first run's loop (same seeds, same streams)
    print('\nr1 loop (SPEC stage 1) - first-run loop (5,000-step stage 1, mlp_12_T2), test points:')
    for K in (2, 3, 4):
        for name, D, O in (('seeds 0-9', F1, OF), ('seeds 10-19', Fr1, OFr)):
            da = D.get((K, 'sc-loop'), {})
            db = {s: O[(K, 'sc-loop', s)] for s in da if (K, 'sc-loop', s) in O}
            ci = paired_rows(da, db)
            if ci:
                same_cfg = next(iter(da.values()))['cfg'] == next(iter(db.values()))['cfg']
                print(f'  K {K} {name}: {next(iter(da.values()))["cfg"]} - {next(iter(db.values()))["cfg"]}: '
                      f'{fmt_ci(ci)}' + (' (same configuration)' if same_cfg else ''))
    # 5. best plain net at K = 4 anywhere in the T3 pointer records (width 64)
    allplain = [r for r in old if r['stage'] == 'final' and r['width'] == 64 and r['K'] == 4 and r['arm'] != 'sc-loop']
    allplain += [r for r in oldfresh if r['K'] == 4 and r['arm'] != 'sc-loop' and 'error' not in r]
    allplain += [r for r in r1 if r['stage'] in ('final', 'fresh') and r['K'] == 4 and r['arm'] != 'sc-loop']
    if allplain:
        best = max(allplain, key=lambda r: r['test'])
        print(f'\nK = 4, width 64: best plain-net test accuracy over all final and fresh runs of T3 and r1 '
              f'({len(allplain)} runs): {100 * best["test"]:.2f} ({best["arm"]} {best["cfg"]} seed {best["seed"]})')
    oldloop4 = [r for r in old if r['stage'] == 'final' and r['width'] == 64 and r['K'] == 4 and r['arm'] == 'sc-loop']
    oldloop4 += [r for r in oldfresh if r['K'] == 4 and r['arm'] == 'sc-loop']
    if oldloop4:
        print(f'K = 4: first-run loop mlp_12_T2, best test over seeds 0-19: {100 * max(r["test"] for r in oldloop4):.2f}')
    # 5b. EXPLORATORY sensitivity (protocol s1-20k-rank): HT8 for the stage-1 ranks 1-3
    RK = [r for r in r1 if r.get('protocol') == 's1-20k-rank']
    if RK:
        print('\nEXPLORATORY (decided after the primary r1 results): HT8 = loop - plain-param for the configurations '
              'ranked 1-3 in the 20,000-step stage 1 (rank 1 = the primary pick)')
        for K in (3, 4):
            tab, _ = s1_table(s1, K, 20000)
            for rank, (tot, negm, cid) in enumerate(tab[:3], start=1):
                for name, seeds_lbl in (('final', 'seeds 0-9'), ('fresh', 'seeds 10-19')):
                    D, O = (F1, OF) if name == 'final' else (Fr1, OFr)
                    if rank == 1:
                        lp, ct, src = D.get((K, 'sc-loop'), {}), D.get((K, 'sc-plain-param'), {}), 'r1 primary'
                    elif cid == 'mlp_12_T2':
                        lp = {s: r for (k, a, s), r in O.items() if k == K and a == 'sc-loop'}
                        ct = {s: r for (k, a, s), r in O.items() if k == K and a == 'sc-plain-param'}
                        src = 'first run (identical runs: same net, stream and grid)'
                    else:
                        lp = {r['seed']: r for r in RK if r['stage'] == name and r['K'] == K and r['arm'] == 'sc-loop'
                              and r['cfg'] == cid}
                        ct = {r['seed']: r for r in RK if r['stage'] == name and r['K'] == K
                              and r['arm'] == 'sc-plain-param' and r['matched_cfg'] == cid}
                        src = 'r1 rank runs, own plain-param'
                        if not ct:
                            ct = {s: r for (k, a, s), r in O.items() if k == K and a == 'sc-plain-param'}
                            src = 'r1 rank runs; plain-param = the first run\'s 7-layer rows'
                    if not lp or not ct:
                        continue
                    r0, c0 = next(iter(lp.values())), next(iter(ct.values()))
                    if rank > 1 and cid != 'mlp_12_T2':
                        rr = [r for r in RK if r['stage'] == 's2' and r['K'] == K and r['arm'] == 'sc-loop'
                              and r['cfg'] == cid]
                        rec, v, _ = s2_pick(rr)
                        assert rec == (r0['opt'], r0['lr'], r0['steps']), (K, cid, rec)
                    te = [r['test'] for r in lp.values()]
                    n100 = sum(exact(t) == 5000 for t in te)
                    oth = [100 * t for t in te if exact(t) < 5000]
                    rng = f', others {min(oth):.2f}-{max(oth):.2f}' if oth else ''
                    ci = paired_rows(lp, ct)
                    print(f'  K {K} rank {rank} {cid:10s} ({tot} of 15,000; MACs {-negm}) {seeds_lbl}: loop '
                          f'{r0["opt"]} {r0["lr"]} {r0["steps"]} test {ms(te)} ({n100} at 100.00%{rng}); control '
                          f'{c0["cfg"]} test {ms([r["test"] for r in ct.values()])}; HT8 {fmt_ci(ci)} -> {verdict(ci)} '
                          f'[{src}]; loop params {r0["params"]}, training MACs {r0["train_macs"]:.3e}; control params '
                          f'{c0["params"]}, MACs {c0["macs"]}')
        print(f'  r1 rank runs: {fmt_div(RK)}')
        for key in sorted({(r['K'], r['arm'], r['cfg']) for r in RK}):
            rr = [r for r in RK if (r['K'], r['arm'], r['cfg']) == key and r['stage'] == 's2']
            print(f'    stage 2 K {key[0]} {key[1]} {key[2]}: {fmt_div(rr)}; optimisers with a divergence '
                  f'{sorted({(r["opt"], r["lr"]) for r in rr if r["diverged"]})}')
        # read-only: the reviewer ran mlp_12_T5 at K = 4 with the same 15-net stage-2 and 10-net final stacks
        rvf = load_path(os.path.join(T.ROOT, 'verify', 'T3_r1', 'extra_final_K4.jsonl'))
        rvf = {(r['stage'].replace('-x', ''), r['seed']): r for r in rvf if r.get('cfg') == 'mlp_12_T5'}
        mine = {(r['stage'], r['seed']): r for r in RK if r['cfg'] == 'mlp_12_T5' and r['stage'] in ('final', 'fresh')}
        if rvf and mine:
            eq = sum(same_num(mine[k]['test'], rvf[k]['test']) for k in mine if k in rvf)
            print(f'  mlp_12_T5 K = 4: test accuracies equal to the reviewer\'s rows (verify/T3_r1/extra_final_K4.jsonl, '
                  f'read-only): {eq} of {sum(k in rvf for k in mine)}')
    # 6. B2: the MAC-closest plain-flop for the first run's pick (protocol s1-5k)
    D8 = [r for r in r1 if r.get('protocol') == 's1-5k']
    if D8:
        print('\nREPAIR r1 / B2: MAC-closest plain-flop for the first run\'s pick mlp_12_T2 (protocol s1-5k)')
        F8, Fr8 = defaultdict(dict), defaultdict(dict)
        for K in (2, 3, 4):
            rr = [r for r in D8 if r['stage'] == 's2' and r['K'] == K]
            if rr:
                rec, v, nc = s2_pick(rr)
                print(f'  K {K} {rr[0]["cfg"]} [{rr[0].get("flop_rule")}]: stage-2 pick {rec} mean val {v:.2f}; '
                      f'{fmt_div(rr)}')
            for r in D8:
                if r['K'] == K and r['stage'] == 'final':
                    F8[K].setdefault(r['seed'], r)
                elif r['K'] == K and r['stage'] == 'fresh':
                    Fr8[K].setdefault(r['seed'], r)
            for name, D, O in (('seeds 0-9', F8, OF), ('seeds 10-19', Fr8, OFr)):
                d = D.get(K)
                if not d:
                    continue
                r0 = next(iter(d.values()))
                if rr and (r0['opt'], r0['lr'], r0['steps']) != rec:
                    print(f'  WARNING: {name} recipe differs from the stage-2 pick')
                print(f'  K {K} {name}: {r0["cfg"]} {r0["opt"]} lr {r0["lr"]} steps {r0["steps"]} test {ms([r["test"] for r in d.values()])}'
                      f' (n={len(d)}), {fmt_div(list(d.values()))}; params {r0["params"]}, MACs {r0["macs"]}, '
                      f'training MACs {r0["train_macs"]:.3e}')
                for arm in ('sc-loop', 'sc-plain-flop', 'sc-plain-param', 'sc-plain-same'):
                    db = {s: O[(K, arm, s)] for s in d if (K, arm, s) in O}
                    ci = paired_rows(db, d)
                    if ci:
                        print(f'     {arm} ({next(iter(db.values()))["cfg"]}) - {r0["cfg"]}: {fmt_ci(ci)} -> {verdict(ci)}')
    # 7. input coverage of the pointer task (non-blocking item 4)
    n = 6
    n_inp = (n - 1) ** n * n
    for st in (5000, 20000):
        draws = 128 * st
        print(f'pointer inputs: {n_inp} distinct (pi without self-loops x start node); {st} steps x batch 128 = '
              f'{draws} uniform draws; expected share of inputs never drawn = (1 - 1/{n_inp})^{draws} = '
              f'{(1 - 1 / n_inp) ** draws:.2e}')
    if figs and out_csv:
        seeds = [dict(K=K, arm=arm, cfg=r['cfg'], seed=s, test=100 * r['test'])
                 for (K, arm), d in sorted(F1.items()) for s, r in sorted(d.items())]
        save_pointer_fig(out_csv, 't3_r1_pointer_final', 'SPEC stage 1 (r1)', seeds)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--figs', action='store_true')
    a = ap.parse_args(list(argv[1:]))
    C.setup(1)
    F = pointer(load('t3_pointer'), a.figs)
    pointer_alt(load('t3_pointer_alt'), F)
    pointer_fresh(load('t3_pointer_fresh'))
    pointer_r1(load('t3_pointer_r1_s1'), load('t3_pointer_r1'), load('t3_pointer'), load('t3_pointer_fresh'), a.figs)
    Fd = extrap(load('t3_extrap'), a.figs)
    r1_flop_extra(load('t3_pointer_r1_w128'), F, load('t3_extrap_r1'), Fd)
    matching(load('t3_pointer'), load('t3_pointer_r1'), load('t3_pointer_r1_w128'), load('t3_extrap'),
             load('t3_extrap_r1'))
    cnn(load('t3_cnn'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
