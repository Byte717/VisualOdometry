"""E7c analysis: every number in RESULT_E7c.md comes from this script (reads results/e7c_*.jsonl only, plus
results/e7b_*.jsonl for the small-dense cross-check if present). Writes figures/e7c_test_acc.{png,csv}.
Repair after review round 1 (sections 11-12): also reads results/e7c_fill_*.jsonl (e7c_fill.py) and, for two
outside cross-checks only, verify/E7c_r1/conf_budget.jsonl and conf_extra.jsonl if present. Writes
figures/e7c_fill_decomp.{png,csv}. Sections 1-10 print exactly what they printed before the repair.

Usage (from code/): e7c_analyze.py [nofig]
Differences are test accuracy in points (x 100), paired over final seeds 0-9, mean [95% percentile bootstrap
CI] wins/n (common.paired_ci). Marks (SPEC_E7 section 0): WORKS if mean >= +0.5 and CI lower > 0; FAILS if
CI upper < +0.5; UNCLEAR otherwise.
"""
import csv
import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np

import common as C

TASKS = ['digits10', 'planted', 'global']
BETAS = [0.05, 0.1]
TUNE, FINAL = [100, 101, 102], list(range(10))
PRIMARY = ['small-dense', 'lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
EXPL = ['warm-proj-bal', 'lora-gboth-nat']
SDEXT = ['small-dense-ext', 'small-dense-tot']  # exploratory comparator checks (e7c_sdext.py)
REF = 'ref-seed+kfac-dW'
GRAD_ARMS = ['lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']  # arms 3-6 for HC2
GRID = {'small-dense': ([0.01, 0.03, 0.1], [2000, 4000, 8000]),
        'small-dense-ext': ([0.003, 0.01, 0.03, 0.1], [2000, 4000, 8000, 16000]),
        'small-dense-tot': ([0.003, 0.01, 0.03, 0.1], [2000, 4000, 8000, 16000])}
GRID_LORA = ([0.003, 0.01, 0.03, 0.1], [4000, 8000])


def load(prefix):
    rows = []
    for f in sorted(os.listdir(C.RESULTS)):
        if f.startswith(prefix) and f.endswith('.jsonl'):
            for r in C.read_jsonl(f[:-6]):
                r['_file'] = f
                rows.append(r)
    return rows


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt_ci(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def main(argc: int, *argv: str) -> int:
    sdext = load('e7c_sdext')
    tune = load('e7c_tune_') + [r for r in sdext if r['kind'] == 'tune']
    final = load('e7c_final_') + [r for r in sdext if r['kind'] == 'final']
    ref = [r for r in load('e7c_ref') if r['_file'] == 'e7c_ref.jsonl']
    rerun = [r for r in load('e7c_ref_rerun')]
    checks = load('e7c_check')
    fresh_rows = load('e7c_fresh')
    allf = final + [r for r in ref if r['kind'] == 'final']

    # ------------------------------------------------------------------ 1. records, code identities, errors
    print('## 1. Records')
    by_file = defaultdict(Counter)
    for r in tune + final + ref + rerun + checks + fresh_rows:
        by_file[r['_file']][r['code']] += 1
    for f, c in sorted(by_file.items()):
        print(f'- {f}: ' + ', '.join(f'{n} rows code {k}' for k, n in c.items()))
    errs = [r for r in tune + final + ref + rerun if r.get('error')]
    print(f'- rows with an error field: {len(errs)}')
    for r in errs[:20]:
        print('  ', r['kind'], r['task'], r['beta'], r['arm'], r.get('lr'), r.get('steps'), r['seed'], r['error'])

    # ------------------------------------------------------------------ 2. checks
    print('\n## 2. Built-in checks')
    cc = Counter((r['name'], r['ok']) for r in checks + ref + rerun if r['kind'] == 'check')
    for (n, ok), k in sorted(cc.items()):
        print(f'- {n}: ok={ok} x {k}')
    for r in checks:
        if r['kind'] == 'check' and r['name'] == 'checkpoint_equals_short_run':
            print(f"  {r['task']} beta {r['beta']} {r['arm']} lr {r['lr']} {r['short']} vs {r['long']}: ok={r['ok']} "
                  f"val {r['val_short']:.4f} / {r['val_ckpt']:.4f} diverged={r.get('diverged')}")
    if rerun:
        a = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in ref if r['kind'] == 'final'}
        b = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in rerun if r['kind'] == 'final'}
        same = sum(a[k] == b.get(k) for k in a)
        print(f'- reference rerun with the final code: {same}/{len(a)} rows identical (test, val, ranks)')

    # ------------------------------------------------------------------ 3. picks (recomputed from tuning rows)
    print('\n## 3. Picks on val (tuning seeds 100-102; mean val; ties -> first in grid order)')
    picks = {}
    for t, b, a in itertools.product(TASKS, BETAS, PRIMARY + EXPL + SDEXT):
        rows = [r for r in tune if r['task'] == t and r['beta'] == b and r['arm'] == a]
        if not rows:
            continue
        lrs, sts = GRID.get(a, GRID_LORA)
        if any(sorted(r['seed'] for r in rows if r['lr'] == lr and r['steps'] == st) != TUNE
               for lr, st in itertools.product(lrs, sts)):
            print(f'- {t} beta {b} {a}: INCOMPLETE tuning grid ({len(rows)} rows)')
            continue
        best, bv, table = None, -1.0, {}
        for lr, st in itertools.product(lrs, sts):
            v = [r['val'] for r in rows if r['lr'] == lr and r['steps'] == st]
            mv = float(np.mean([x if x is not None else 0.0 for x in v]))
            table[(lr, st)] = mv
            if mv > bv:
                best, bv = (lr, st), mv
        picks[(t, b, a)] = (best[0], best[1], bv)
        fr = [r for r in final if r['task'] == t and r['beta'] == b and r['arm'] == a]
        agree = all(r['lr'] == best[0] and r['steps'] == best[1] for r in fr) if fr else None
        corner = []
        if best[0] in (lrs[0], lrs[-1]):
            corner.append('lr edge')
        if best[1] == sts[-1]:
            corner.append('max steps')
        ndiv = sum(1 for r in rows if r.get('diverged') or r.get('error'))
        print(f'- {t} beta {b} {a}: lr {best[0]} steps {best[1]} val {bv:.4f} ({", ".join(corner) or "lr interior, not max steps"}); '
              f'final rows agree: {agree}; tuning evaluations diverged or failed: {ndiv}/{len(rows)}')
    print('\n### Mean tuning val per grid point (rows lr, columns steps)')
    for t, b, a in itertools.product(TASKS, BETAS, PRIMARY + EXPL + SDEXT):
        rows = [r for r in tune if r['task'] == t and r['beta'] == b and r['arm'] == a]
        if not rows:
            continue
        lrs, sts = GRID.get(a, GRID_LORA)
        cells = []
        for lr in lrs:
            cells.append(f'lr {lr}: ' + ' / '.join(
                f"{np.mean([r['val'] if r['val'] is not None else 0 for r in rows if r['lr'] == lr and r['steps'] == st]):.3f}"
                for st in sts))
        print(f'- {t} b{b} {a} (steps {sts}): ' + '; '.join(cells))

    # ------------------------------------------------------------------ 4. final test means, costs, ranks
    print('\n## 4. Final test accuracy (mean over seeds 0-9) and costs')
    res = defaultdict(dict)  # (task, beta, arm) -> seed -> test
    meta = defaultdict(list)
    for r in allf:
        if r.get('error'):
            continue
        res[(r['task'], r['beta'], r['arm'])][r['seed']] = r['test']
        meta[(r['task'], r['beta'], r['arm'])].append(r)
    full = {}
    for r in ref:
        if r['kind'] == 'final':
            full.setdefault((r['task'], r['seed']), r['full_test'])
    print('| task | beta | arm | test | ranks (mean per layer, input first) | stored values (min-max) | budget | '
          'bias values | trainable params | steps (lr) | diverged finals |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    csv_rows = []
    for t, b in itertools.product(TASKS, BETAS):
        for a in PRIMARY + EXPL + SDEXT + [REF]:
            k = (t, b, a)
            if k not in res:
                continue
            rows = meta[k]
            te = [res[k][s] for s in FINAL if s in res[k]]
            ranks = [r['ranks'] for r in rows if 'ranks' in r]
            rk = '[' + ', '.join(f'{x:.1f}' for x in np.mean(ranks, 0)) + ']' if ranks else f"width {rows[0].get('width')}"
            st = [r['stored'] for r in rows]
            ntr = rows[0].get('n_trainable', '-')
            steps = f"{rows[0]['steps']} ({rows[0]['lr']})"
            if a.startswith('warm-proj'):
                steps += f" incl. {rows[0]['dense_steps']} dense"
            ndv = sum(1 for r in rows if r.get('diverged'))
            ci = C.paired_ci(np.array(te) * 100)
            print(f"| {t} | {b} | {a} | {np.mean(te):.3f} | {rk} | {min(st)}-{max(st)} | {rows[0]['budget']} | "
                  f"{rows[0].get('n_bias')} | {ntr} | {steps} | {ndv}/{len(rows)} |")
            csv_rows.append([t, b, a, len(te), round(float(np.mean(te)), 5), round(ci['lo'] / 100, 5), round(ci['hi'] / 100, 5)])
        fl = [full[(t, s)] for s in FINAL if (t, s) in full]
        print(f'| {t} | {b} | full 5 x 64 (E6a recipe) | {np.mean(fl):.3f} | full rank | {"-"} | - | - | - | - | - |')

    # ------------------------------------------------------------------ 5. hypotheses
    def diff(t, b, a1, a2):
        s = [x for x in FINAL if x in res[(t, b, a1)] and x in res[(t, b, a2)]]
        d = [100 * (res[(t, b, a1)][x] - res[(t, b, a2)][x]) for x in s]
        return C.paired_ci(d)

    def table(title, pairs, betas=(0.1,)):
        print(f'\n### {title}')
        print('| beta | task | difference | mean [95% CI] wins/n (points) | mark |')
        print('|---|---|---|---|---|')
        for b in betas:
            for t in TASKS:
                a1, a2 = pairs(t, b)
                if (t, b, a1) not in res or (t, b, a2) not in res:
                    print(f'| {b} | {t} | {a1} - {a2} | missing | - |')
                    continue
                ci = diff(t, b, a1, a2)
                print(f'| {b} | {t} | {a1} - {a2} | {fmt_ci(ci)} | {mark(ci)} |')

    def best_grad(t, b, arms):
        cand = [(picks[(t, b, a)][2], -i, a) for i, a in enumerate(arms) if (t, b, a) in picks]
        return max(cand)[2]

    print('\n## 5. Pre-registered hypotheses')
    table('HC1 (primary, beta = 0.1): lora-gboth - lora-u', lambda t, b: ('lora-gboth', 'lora-u'))
    print('\nHC2 pick (best of arms 3-6 on tuning val, beta 0.1): ' + ', '.join(
        f"{t}: {best_grad(t, 0.1, GRAD_ARMS)} (val {picks[(t, 0.1, best_grad(t, 0.1, GRAD_ARMS))][2]:.4f}; "
        + ', '.join(f"{a} {picks[(t, 0.1, a)][2]:.4f}" for a in GRAD_ARMS) + ')' for t in TASKS))
    table('HC2 (beta = 0.1): best gradient-chosen arm (picked on val among arms 3-6) - small-dense',
          lambda t, b: (best_grad(t, b, GRAD_ARMS), 'small-dense'))
    table('HC3 (beta = 0.1): warm-proj - lora-u', lambda t, b: ('warm-proj', 'lora-u'))

    print('\n## 6. Secondary (pre-registered as secondary)')
    print('HC2 pick at beta 0.05: ' + ', '.join(f"{t}: {best_grad(t, 0.05, GRAD_ARMS)}" for t in TASKS))
    table('HC1-HC3 at beta = 0.05', lambda t, b: ('lora-gboth', 'lora-u'), betas=(0.05,))
    table('', lambda t, b: (best_grad(t, b, GRAD_ARMS), 'small-dense'), betas=(0.05,))
    table('', lambda t, b: ('warm-proj', 'lora-u'), betas=(0.05,))
    table('lora-u-beta - lora-u', lambda t, b: ('lora-u-beta', 'lora-u'), betas=BETAS)
    table('lora-galloc - lora-u (arm 3 alone)', lambda t, b: ('lora-galloc', 'lora-u'), betas=BETAS)
    table('lora-ginit - lora-u (arm 4 alone)', lambda t, b: ('lora-ginit', 'lora-u'), betas=BETAS)
    table('lora-u - small-dense', lambda t, b: ('lora-u', 'small-dense'), betas=BETAS)
    table('reference post-hoc seed+kfac-dW - small-dense', lambda t, b: (REF, 'small-dense'), betas=BETAS)
    table('reference post-hoc seed+kfac-dW - lora-u', lambda t, b: (REF, 'lora-u'), betas=BETAS)

    print('\n## 7. Exploratory (not pre-registered)')
    print('Descriptive: each gradient-chosen arm (and each exploratory arm) against small-dense (no pick)')
    for a in GRAD_ARMS + EXPL:
        table(f'{a} - small-dense', lambda t, b, a=a: (a, 'small-dense'), betas=BETAS)
    print('\nArms added after a smoke test on tuning seed 100:')
    table('warm-proj-bal - lora-u', lambda t, b: ('warm-proj-bal', 'lora-u'), betas=BETAS)
    table('warm-proj-bal - warm-proj', lambda t, b: ('warm-proj-bal', 'warm-proj'), betas=BETAS)
    table('lora-gboth-nat - lora-u', lambda t, b: ('lora-gboth-nat', 'lora-u'), betas=BETAS)
    table('lora-gboth-nat - lora-gboth', lambda t, b: ('lora-gboth-nat', 'lora-gboth'), betas=BETAS)
    if any((t, 0.1, 'warm-proj-bal') in picks for t in TASKS):
        arms6 = GRAD_ARMS + EXPL
        print('\nHC2-style pick with the exploratory arms included: ' + ', '.join(
            f"b{b} {t}: {best_grad(t, b, arms6)}" for b in BETAS for t in TASKS))
        table('best of arms 3-6 + exploratory (picked on val) - small-dense',
              lambda t, b: (best_grad(t, b, arms6), 'small-dense'), betas=BETAS)

    if any((t, 0.1, 'small-dense-ext') in picks for t in TASKS):
        print('\nComparator checks (e7c_sdext.py): small-dense with an extended grid (ext) and with total values matched (tot)')
        table('small-dense-ext - small-dense', lambda t, b: ('small-dense-ext', 'small-dense'), betas=BETAS)
        table('HC2-picked arm - small-dense-ext', lambda t, b: (best_grad(t, b, GRAD_ARMS), 'small-dense-ext'), betas=BETAS)
        table('HC2-picked arm - small-dense-tot', lambda t, b: (best_grad(t, b, GRAD_ARMS), 'small-dense-tot'), betas=BETAS)
        table('lora-gboth - small-dense-tot', lambda t, b: ('lora-gboth', 'small-dense-tot'), betas=BETAS)

    fresh = load('e7c_fresh')
    if fresh:
        fr = defaultdict(dict)
        for r in fresh:
            if not r.get('error'):
                fr[r['arm']][r['seed']] = r['test']
        sd = sorted(set(fr['warm-proj']) & set(fr['small-dense']))
        ci = C.paired_ci([100 * (fr['warm-proj'][x] - fr['small-dense'][x]) for x in sd])
        print('\nFresh seeds 10-19 (e7c_fresh.py), global, beta 0.1, picked recipes: warm-proj test '
              f"{np.mean([fr['warm-proj'][x] for x in sd]):.3f}, small-dense {np.mean([fr['small-dense'][x] for x in sd]):.3f}; "
              f'warm-proj - small-dense {fmt_ci(ci)} {mark(ci)}; errors {sum(1 for r in fresh if r.get("error"))}, '
              f'diverged {sum(1 for r in fresh if r.get("diverged"))}')

    # ------------------------------------------------------------------ 8. divergence counts
    print('\n## 8. Divergences and failures')
    dv = Counter()
    tot = Counter()
    for r in tune:
        if r['steps'] == max(GRID.get(r['arm'], GRID_LORA)[1]) or r['arm'].startswith('warm-proj'):
            key = (r['arm'], r['lr'])
            tot[key] += 1
            dv[key] += bool(r.get('diverged') or r.get('error'))
    print('Tuning runs diverged (non-finite val loss at the end of the run) or failed, per arm and lr, over tasks, betas and tuning seeds:')
    for a in PRIMARY + EXPL + SDEXT:
        lrs = GRID.get(a, GRID_LORA)[0]
        print(f'- {a}: ' + ', '.join(f'lr {lr}: {dv[(a, lr)]}/{tot[(a, lr)]}' for lr in lrs))
    print('Final runs at chance level (test acc < 0.2 on digits10, < 0.55 on the binary tasks), per (task, beta, arm): '
          'diverged = non-finite loss; collapsed = finite loss (constant output)')
    for t, b, a in itertools.product(TASKS, BETAS, PRIMARY + EXPL + SDEXT):
        rr = [r for r in final if r['task'] == t and r['beta'] == b and r['arm'] == a and not r.get('error')]
        low = [r for r in rr if r['test'] < (0.2 if t == 'digits10' else 0.55)]
        if low:
            nd_ = sum(1 for r in low if r.get('diverged'))
            print(f'- {t} b{b} {a}: {len(low)}/{len(rr)} (diverged {nd_}, collapsed {len(low) - nd_}; seeds '
                  f'{sorted(r["seed"] for r in low)})')
    nd = sum(1 for r in final if r.get('diverged'))
    print(f'- final runs diverged: {nd}/{len(final)}; final rows with error: {sum(1 for r in final if r.get("error"))}')
    # collapsed (constant prediction) check for the tuning rows: val at chance level
    wp = [r for r in tune if r['arm'].startswith('warm-proj') and 'proj_val' in r]
    if wp:
        print('- warm-proj projected-start val (mean over tuning runs), per task and beta: ' + '; '.join(
            f"{a} {t} b{b}: warm {np.mean([r['warm_val'] for r in wp if r['task'] == t and r['beta'] == b and r['arm'] == a]):.3f} "
            f"-> projected {np.mean([r['proj_val'] for r in wp if r['task'] == t and r['beta'] == b and r['arm'] == a]):.3f}"
            for a in ['warm-proj', 'warm-proj-bal'] for t in TASKS for b in BETAS
            if any(r['task'] == t and r['beta'] == b and r['arm'] == a for r in wp)))
        fn = [r for r in wp if r['arm'] == 'warm-proj' and r['task'] == 'digits10' and r['beta'] == 0.1]
        if fn and 'factor_norms' in fn[0]:
            print('- warm-proj factor norms |U_l|, |V_l| (digits10, beta 0.1, first tuning run): ' + str(fn[0]['factor_norms']))
        fn = [r for r in wp if r['arm'] == 'warm-proj' and r['task'] == 'planted' and r['beta'] == 0.1]
        if fn and 'factor_norms' in fn[0]:
            print('- warm-proj factor norms |U_l|, |V_l| (planted, beta 0.1, first tuning run): ' + str(fn[0]['factor_norms']))

    # ------------------------------------------------------------------ 9. compute
    print('\n## 9. Compute (wall seconds, this machine, shared; not a controlled timing)')
    for a in PRIMARY + EXPL + SDEXT + [REF]:
        w = [r['wall_s'] for r in allf if r['arm'] == a and 'wall_s' in r]
        if w:
            print(f'- {a}: final runs {len(w)}, mean wall {np.mean(w):.1f} s')
    tw = sum(r.get('wall_s', 0) for r in tune if r['steps'] == max(GRID.get(r['arm'], GRID_LORA)[1]) or r['arm'].startswith('warm-proj'))
    print(f'- tuning wall total (sum over runs): {tw / 3600:.2f} h')

    # ------------------------------------------------------------------ 10. E7b cross-check
    print('\n## 10. Cross-check of small-dense against group E7b (results/e7b_small.jsonl)')
    e7b = load('e7b_small') if any(f.startswith('e7b_small') for f in os.listdir(C.RESULTS)) else []
    fin = [r for r in e7b if r.get('kind') == 'final' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
    ts = [r for r in e7b if r.get('kind') == 'tune_seed' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
    if not fin and not ts:
        print('- no E7b small-dense rows at beta 0.05 / 0.1 found')
    else:
        codes = sorted(set(r['code'] for r in fin + ts))
        mine_t = {(r['task'], r['beta'], r['lr'], r['steps'], r['seed']): r for r in tune if r['arm'] == 'small-dense'}
        mine_f = {(r['task'], r['beta'], r['seed']): r for r in final if r['arm'] == 'small-dense'}
        eq_t = sum(1 for r in ts if (k := (r['task'], r['beta'], r['lr'], r['steps'], r['seed'])) in mine_t
                   and mine_t[k]['val'] == r['val'] and mine_t[k]['width'] == r['width'])
        cmp_t = sum(1 for r in ts if (r['task'], r['beta'], r['lr'], r['steps'], r['seed']) in mine_t)
        eq_f = sum(1 for r in fin if (k := (r['task'], r['beta'], r['seed'])) in mine_f and mine_f[k]['test'] == r['test']
                   and mine_f[k]['val'] == r['val'] and mine_f[k]['lr'] == r['lr'] and mine_f[k]['steps'] == r['steps']
                   and mine_f[k]['width'] == r['width'])
        cmp_f = sum(1 for r in fin if (r['task'], r['beta'], r['seed']) in mine_f)
        print(f'- E7b code identities {codes}')
        print(f'- tuning evaluations (task, beta, lr, steps, seed): {eq_t}/{cmp_t} identical val and width '
              f'(E7b rows at these betas: {len(ts)})')
        print(f'- final runs (task, beta, seed): {eq_f}/{cmp_f} identical picked recipe, width, val and test '
              f'(E7b rows at these betas: {len(fin)})')

    # ------------------------------------------------------------------ 11-12. repair after review round 1
    fill_csv = repair_section(res, picks, tune, final, fresh_rows, meta)
    review_points(res, tune, final, fresh_rows, meta, allf)

    # ------------------------------------------------------------------ figure
    if 'nofig' not in argv:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out = os.path.join(C.ROOT, 'figures')
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'e7c_test_acc.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task', 'beta', 'arm', 'n_seeds', 'mean_test', 'ci_lo_of_mean', 'ci_hi_of_mean'])
            w.writerows(csv_rows)
        arms = PRIMARY + EXPL + SDEXT + [REF]
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        for i, b in enumerate(BETAS):
            for j, t in enumerate(TASKS):
                ax = axes[i, j]
                rr = {r[2]: r for r in csv_rows if r[0] == t and r[1] == b}
                xs = [k for k, a in enumerate(arms) if a in rr]
                for k in xs:
                    r = rr[arms[k]]
                    col = '#666666' if arms[k] in ['small-dense', REF] + SDEXT else '#f47230' if arms[k] in EXPL else '#257de0'
                    ax.errorbar(k, r[4], yerr=[[r[4] - r[5]], [r[6] - r[4]]], fmt='o', color=col, capsize=3)
                if (t, b, 'small-dense') in res:
                    ax.axhline(np.mean(list(res[(t, b, 'small-dense')].values())), color='#666666', lw=0.8, ls='--')
                ax.set_title(f'{t}, beta {b}', fontsize=10)
                ax.grid(axis='y', color='#e6e6e6')
                if j == 0:
                    ax.set_ylabel('test accuracy (mean, 95% CI)')
        for ax in axes[1]:
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels(arms, rotation=60, ha='right', fontsize=8)
        fig.suptitle('E7c: low-rank nets built from the seed, trained from the start (dashed: small-dense)', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, 'e7c_test_acc.png'), dpi=130)
        print('\nfigure: figures/e7c_test_acc.png (data figures/e7c_test_acc.csv)')
        if fill_csv:
            fill_figure(fill_csv, out)
    return 0


# ============================================================================ repair after review round 1
FILL = ['lora-ufill', 'lora-ginit-fill']
LORA6 = ['lora-u', 'lora-galloc', 'lora-ginit', 'lora-gboth'] + FILL
# decomposition of HC1 (exploratory): budget spend, rank placement at about equal spend, directions
DECOMP = [('lora-gboth', 'lora-u', 'HC1 (reproduced)'),
          ('lora-ufill', 'lora-u', 'budget spend only (random V, fill ranks)'),
          ('lora-galloc', 'lora-ufill', 'gradient ranks at about equal spend (random V)'),
          ('lora-gboth', 'lora-ginit-fill', 'gradient ranks at about equal spend (gradient V)'),
          ('lora-ginit-fill', 'lora-ufill', 'gradient directions at equal spend (fill ranks)'),
          ('lora-gboth', 'lora-galloc', 'gradient directions given gradient ranks'),
          ('lora-gboth', 'lora-ufill', 'all gradient information at about equal spend')]
EXT_LRS, EXT_STEPS, EXT_MAX = [0.001, 0.003, 0.01, 0.03, 0.1], [4000, 8000, 16000], {0.1: 8000}


def _same_f(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b))


def _ci_of(dct, a1, a2, seeds):
    s = [x for x in seeds if x in dct.get(a1, {}) and x in dct.get(a2, {})]
    return C.paired_ci([100 * (dct[a1][x] - dct[a2][x]) for x in s]) if s else None


def _pick(rows, lrs, steps_of):
    best, bv = None, -1.0
    for lr in lrs:
        for st in steps_of(lr):
            v = [r['val'] for r in rows if r['lr'] == lr and r['steps'] == st]
            if len(v) != len(TUNE):
                return None
            mv = float(np.mean([x if x is not None else 0.0 for x in v]))
            if mv > bv:
                best, bv = (lr, st), mv
    return best[0], best[1], bv


def repair_section(res, picks, tune, final, fresh_rows, meta):
    ft, ff, fr, fx = load('e7c_fill_tune_'), load('e7c_fill_final_'), load('e7c_fill_fresh_'), load('e7c_fill_ext_')
    if not ft:
        return None
    print('\n## 11. Repair after review round 1: budget-filling control arms (e7c_fill.py; exploratory, added after '
          'verify/E7c_r1/REVIEW.md)')
    by = defaultdict(Counter)
    for r in ft + ff + fr + fx:
        by[r['_file']][r['code']] += 1
    for f, c in sorted(by.items()):
        print(f'- {f}: ' + ', '.join(f'{n} rows code {k}' for k, n in c.items()))
    errs = [r for r in ft + ff + fr + fx if r.get('error')]
    print(f'- rows with an error field: {len(errs)}')
    for r in errs[:10]:
        print('  ', r['kind'], r['task'], r['beta'], r['arm'], r.get('lr'), r.get('steps'), r['seed'], r['error'])

    # ---- fill ranks and spend
    print('\n### 11.1 Ranks and stored values of the control arms (final rows)')
    for t, b in itertools.product(TASKS, BETAS):
        rr = [r for r in ff if r['task'] == t and r['beta'] == b and r['arm'] == 'lora-ufill' and not r.get('error')]
        if rr:
            g = meta.get((t, b, 'lora-galloc'), [])
            gg = g + meta.get((t, b, 'lora-gboth'), [])
            print(f"- {t} beta {b}: fill ranks {rr[0]['ranks']} = {rr[0]['stored']} values of {rr[0]['budget']} "
                  f"({100 * rr[0]['stored'] / rr[0]['budget']:.0f}%); lora-u {meta[(t, b, 'lora-u')][0]['ranks']} = "
                  f"{meta[(t, b, 'lora-u')][0]['stored']} ({100 * meta[(t, b, 'lora-u')][0]['stored'] / rr[0]['budget']:.0f}%); "
                  f"lora-galloc / lora-gboth {min(x['stored'] for x in gg)}-{max(x['stored'] for x in gg)}; "
                  f"seeds where fill stores >= lora-galloc: "
                  f"{sum(1 for x in g if rr[0]['stored'] >= x['stored'])}/{len(g)}")

    # ---- built-in checks
    print('\n### 11.2 Built-in checks')
    pt = {(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']): r for r in tune}
    fill_t = {(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']): r for r in ft}
    for af, ap in (('lora-ufill', 'lora-u'), ('lora-ginit-fill', 'lora-ginit')):
        rows = [r for r in ft if r['task'] == 'digits10' and r['beta'] == 0.1 and r['arm'] == af]
        eq = sum(1 for r in rows if (k := ('digits10', 0.1, ap, r['lr'], r['steps'], r['seed'])) in pt
                 and pt[k]['val'] == r['val'] and _same_f(pt[k]['val_loss'], r['val_loss']) and pt[k]['ranks'] == r['ranks'])
        fin = [r for r in ff if r['task'] == 'digits10' and r['beta'] == 0.1 and r['arm'] == af]
        eqf = sum(1 for r in fin if res[('digits10', 0.1, ap)].get(r['seed']) == r['test'])
        print(f'- digits10 beta 0.1, {af} has the same ranks as {ap} (nothing fits in the 16 values left): tuning '
              f'evaluations identical (val, val loss, ranks) {eq}/{len(rows)}; finals identical test {eqf}/{len(fin)}')
    ext_t = [r for r in fx if r['kind'] == 'tune']
    for a in ['lora-u', 'lora-galloc', 'lora-gboth'] + FILL:
        src = fill_t if a in FILL else pt
        rows = [r for r in ext_t if r['arm'] == a and r['lr'] in GRID_LORA[0] and r['steps'] in GRID_LORA[1]]
        eq = sum(1 for r in rows if (k := (r['task'], r['beta'], a, r['lr'], r['steps'], r['seed'])) in src
                 and src[k]['val'] == r['val'] and _same_f(src[k]['val_loss'], r['val_loss']))
        if rows:
            print(f"- extended-grid run, {a}: tuning evaluations at the pre-registered grid points identical to "
                  f"{'e7c_fill_tune' if a in FILL else 'the primary tuning rows'} (val, val loss): {eq}/{len(rows)}")
    fpk = {}
    for t, b, a in itertools.product(TASKS, BETAS, FILL):
        rows = [r for r in ft if r['task'] == t and r['beta'] == b and r['arm'] == a and r.get('grid') == 'pre']
        p = _pick(rows, GRID_LORA[0], lambda lr: GRID_LORA[1])
        if p:
            fpk[(t, b, a)] = p
    pk_rows = [r for r in fx if r['kind'] == 'pick']
    agree = sum(1 for r in pk_rows if tuple(r['pre'][:2]) == (fpk if r['arm'] in FILL else picks)[(r['task'], r['beta'], r['arm'])][:2])
    if pk_rows:
        print(f'- extended-grid run: its pick on the pre-registered grid equals the pick used for the finals: {agree}/{len(pk_rows)}')
    vdir = os.path.join(C.ROOT, 'verify', 'E7c_r1')
    if os.path.exists(os.path.join(vdir, 'conf_budget.jsonl')):  # outside cross-check with the reviewer's rows
        cb = [json.loads(x) for x in open(os.path.join(vdir, 'conf_budget.jsonl')) if x.strip()]
        cbf = {(r['task'], r['seed']): r['test'] for r in cb if r['kind'] == 'final' and r['arm'] == 'lora-ufill'
               and r['pick'] == 'pre'}
        mine = {(r['task'], r['seed']): r['test'] for r in ff if r['arm'] == 'lora-ufill' and r['beta'] == 0.1
                and r['task'] in ('planted', 'global')}
        eq = sum(1 for k in cbf if mine.get(k) == cbf[k])
        print(f'- cross-check with the review (verify/E7c_r1/conf_budget.jsonl): lora-ufill finals on planted and global '
              f'at beta 0.1 identical test {eq}/{len(cbf)}')
        ce = os.path.join(vdir, 'conf_extra.jsonl')
        if os.path.exists(ce) and fr:
            cx = {(r['task'], r['arm'], r['seed']): r['test'] for r in (json.loads(x) for x in open(ce) if x.strip())
                  if r['kind'] == 'fresh_hc1'}
            mf = {(r['task'], r['arm'], r['seed']): r['test'] for r in fr if not r.get('error')}
            eq = sum(1 for k in cx if mf.get(k) == cx[k])
            print(f'- cross-check with the review (verify/E7c_r1/conf_extra.jsonl): fresh-seed rows (lora-u, lora-gboth, '
                  f'lora-ufill) identical test {eq}/{len(cx)}')

    # ---- picks
    print('\n### 11.3 Picks of the control arms (pre-registered LoRA grid, tuning seeds 100-102)')
    for (t, b, a), (lr, st, v) in sorted(fpk.items()):
        fin = [r for r in ff if r['task'] == t and r['beta'] == b and r['arm'] == a]
        ok = all(r['lr'] == lr and r['steps'] == st for r in fin)
        edge = ', '.join(x for x, c in (('lr edge', lr in (GRID_LORA[0][0], GRID_LORA[0][-1])), ('max steps', st == GRID_LORA[1][-1])) if c)
        ndv = sum(1 for r in ft if r['task'] == t and r['beta'] == b and r['arm'] == a and (r.get('diverged') or r.get('error')))
        print(f'- {t} beta {b} {a}: lr {lr} steps {st} val {v:.4f} ({edge or "interior"}); final rows agree: {ok}; '
              f'tuning evaluations diverged: {ndv}/24')
    print('- control-arm tuning runs diverged (end of the 8000-step run), over tasks, betas and tuning seeds: ' + '; '.join(
        f"{a}: " + ', '.join(f"lr {lr} {sum(1 for r in ft if r['arm'] == a and r['lr'] == lr and r['steps'] == 8000 and (r.get('diverged') or r.get('error')))}/"
                             f"{sum(1 for r in ft if r['arm'] == a and r['lr'] == lr and r['steps'] == 8000)}" for lr in GRID_LORA[0])
        for a in FILL) + f"; all evaluations: {sum(1 for r in ft if r.get('diverged') or r.get('error'))}/{len(ft)}")

    # ---- final test, decomposition
    R = defaultdict(lambda: defaultdict(dict))  # (task, beta) -> arm -> seed -> test
    for (t, b, a), d in res.items():
        R[(t, b)][a] = dict(d)
    for r in ff:
        if not r.get('error'):
            R[(r['task'], r['beta'])][r['arm']][r['seed']] = r['test']
    ndf = sum(1 for r in ff if r.get('diverged'))
    print(f'\n### 11.4 Mean test, final seeds 0-9 (control-arm finals diverged: {ndf}/{len(ff)})')
    print('| task, beta | ' + ' | '.join(LORA6) + ' |')
    print('|---|' + '---|' * len(LORA6))
    for t, b in itertools.product(TASKS, BETAS):
        print(f'| {t}, {b} | ' + ' | '.join(f"{np.mean(list(R[(t, b)][a].values())):.3f}" if R[(t, b)].get(a) else '-'
                                            for a in LORA6) + ' |')
    out_csv = []
    for b in (0.1, 0.05):
        print(f'\n### 11.5 Decomposition of HC1, beta {b} (paired over seeds 0-9; test points)')
        print('| difference | meaning | ' + ' | '.join(TASKS) + ' |')
        print('|---|---|' + '---|' * len(TASKS))
        for a1, a2, what in DECOMP:
            cells = []
            for t in TASKS:
                ci = _ci_of(R[(t, b)], a1, a2, FINAL)
                cells.append(f'{fmt_ci(ci)} {mark(ci)}' if ci else '-')
                if ci and b == 0.1:
                    out_csv.append(['seeds 0-9', t, f'{a1} - {a2}', what, ci['n'], round(ci['mean'], 4),
                                    round(ci['lo'], 4), round(ci['hi'], 4), ci['wins'], mark(ci)])
            print(f'| {a1} - {a2} | {what} | ' + ' | '.join(cells) + ' |')

    # ---- fresh seeds
    if fr:
        Fz = defaultdict(lambda: defaultdict(dict))
        for r in fr:
            if not r.get('error'):
                Fz[r['task']][r['arm']][r['seed']] = r['test']
        ndv = sum(1 for r in fr if r.get('diverged'))
        print(f'\n### 11.6 Fresh seeds 10-19, beta 0.1, picked recipes (rows {len(fr)}, errors '
              f'{sum(1 for r in fr if r.get("error"))}, diverged {ndv})')
        print('Mean test: ' + '; '.join(f"{t}: " + ', '.join(f"{a} {np.mean(list(Fz[t][a].values())):.3f}"
                                                             for a in LORA6 if Fz[t].get(a)) for t in TASKS))
        print('| difference | meaning | ' + ' | '.join(TASKS) + ' |')
        print('|---|---|' + '---|' * len(TASKS))
        fresh_seeds = list(range(10, 20))
        for a1, a2, what in DECOMP:
            cells = []
            for t in TASKS:
                ci = _ci_of(Fz[t], a1, a2, fresh_seeds)
                cells.append(f'{fmt_ci(ci)} {mark(ci)}' if ci else '-')
                if ci:
                    out_csv.append(['seeds 10-19', t, f'{a1} - {a2}', what, ci['n'], round(ci['mean'], 4),
                                    round(ci['lo'], 4), round(ci['hi'], 4), ci['wins'], mark(ci)])
            print(f'| {a1} - {a2} | {what} | ' + ' | '.join(cells) + ' |')

    # ---- extended grid
    if fx:
        print('\n### 11.7 Extended grid (lr {0.001, 0.003, 0.01, 0.03, 0.1} x steps {4000, 8000, 16000}, lr 0.1 up to '
              '8000), planted and global, beta 0.1')
        X = defaultdict(lambda: defaultdict(dict))
        for r in pk_rows:
            t, a = r['task'], r['arm']
            lr, st, v = r['ext']
            if r['ext_finals_run']:
                rows = [x for x in fx if x['kind'] == 'final' and x['task'] == t and x['arm'] == a and not x.get('error')]
                src = 'new finals'
            else:
                rows = None
                src = 'same as the pre-registered-grid pick'
            if rows is not None:
                X[t][a] = {x['seed']: x['test'] for x in rows}
            else:
                X[t][a] = dict(R[(t, 0.1)][a])
            pre = R[(t, 0.1)][a]
            ndv = sum(1 for x in fx if x['kind'] == 'final' and x['task'] == t and x['arm'] == a and x.get('diverged'))
            print(f"- {t} {a}: pre-registered-grid pick lr {r['pre'][0]} / {r['pre'][1]} (val {r['pre'][2]:.4f}, test "
                  f"{np.mean(list(pre.values())):.3f}); extended-grid pick lr {lr} / {st} (val {v:.4f}, test "
                  f"{np.mean(list(X[t][a].values())):.3f}; {src}; diverged finals {ndv})")
        print('| difference (extended-grid picks) | meaning | planted | global |')
        print('|---|---|---|---|')
        for a1, a2, what in DECOMP:
            cells = []
            for t in ('planted', 'global'):
                ci = _ci_of(X[t], a1, a2, FINAL)
                cells.append(f'{fmt_ci(ci)} {mark(ci)}' if ci else '-')
                if ci:
                    out_csv.append(['seeds 0-9, extended grid', t, f'{a1} - {a2}', what, ci['n'], round(ci['mean'], 4),
                                    round(ci['lo'], 4), round(ci['hi'], 4), ci['wins'], mark(ci)])
            print(f'| {a1} - {a2} | {what} | ' + ' | '.join(cells) + ' |')
        ndt = sum(1 for r in ext_t if r.get('diverged') or r.get('error'))
        print(f'- extended-grid tuning evaluations diverged or failed: {ndt}/{len(ext_t)}')
    wall = [r['wall_s'] for r in ft if 'wall_s' in r] + [r['wall_s'] for r in ff + fr + fx if 'wall_s' in r and r['kind'] != 'tune']
    tw = sum(r['wall_s'] for r in ft + ext_t if 'wall_s' in r and r['steps'] == r['run_steps'])
    print(f'- control-arm compute: tuning runs {tw / 3600:.2f} h single-thread (sum of run wall times); final, fresh '
          f'and extended finals {sum(r["wall_s"] for r in ff + fr + fx if r["kind"] in ("final", "fresh") and "wall_s" in r) / 3600:.2f} h')
    return out_csv


def review_points(res, tune, final, fresh_rows, meta, allf):
    print('\n## 12. Numbers for the non-blocking review points (verify/E7c_r1/REVIEW.md section 4)')
    # point 2: the HC2 WORKS recipe and divergence of its neighbours
    wp = [r for r in tune if r['arm'] == 'warm-proj' and r['task'] == 'global']
    for b in BETAS:
        for lr in GRID_LORA[0]:
            for st in GRID_LORA[1]:
                rr = [r for r in wp if r['beta'] == b and r['lr'] == lr and r['steps'] == st]
                nd = sum(1 for r in rr if r.get('diverged') or r.get('error'))
                if b == 0.1 and lr == 0.03:
                    print(f'- point 2: warm-proj, global, beta {b}, lr {lr}, {st} steps: diverged {nd}/{len(rr)}; val '
                          + ', '.join(f"{r['val']:.3f}" if r['val'] is not None else 'error' for r in sorted(rr, key=lambda x: x['seed'])))
    print('- point 2: warm-proj tuning runs on global (both betas, both steps, 3 seeds) diverged or failed, per lr: ' + ', '.join(
        f"lr {lr}: {sum(1 for r in wp if r['lr'] == lr and (r.get('diverged') or r.get('error')))}/"
        f"{sum(1 for r in wp if r['lr'] == lr)}" for lr in GRID_LORA[0]))
    f1 = [r for r in final if r['arm'] == 'warm-proj' and r['task'] == 'global' and r['beta'] == 0.1]
    f2 = [r for r in fresh_rows if r['arm'] == 'warm-proj']
    print(f"- point 2: warm-proj finals at the picked recipe (global, beta 0.1, lr {f1[0]['lr']} / {f1[0]['steps']}): "
          f"diverged {sum(1 for r in f1 + f2 if r.get('diverged') or r.get('error'))}/{len(f1) + len(f2)} (seeds 0-19)")
    # point 4: the 8-byte seed at digits10 beta 0.05
    bud = None
    cnt = []
    for a in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj', REF] + EXPL:
        rr = meta.get(('digits10', 0.05, a), [])
        if rr:
            bud = rr[0]['budget']
            cnt.append(f"{a} {sum(1 for r in rr if r['stored'] == r['budget'])}/{len(rr)}")
    print(f'- point 4: digits10 beta 0.05, finals storing exactly the budget ({bud} values): ' + ', '.join(cnt)
          + f'; with the 8-byte seed that is {4 * bud + 8} bytes against small-dense {4 * bud} weight bytes '
          f'(+{100 * 8 / (4 * bud):.1f}%)')
    # point 5: budget spend at beta 0.05 and the digits10 WORKS without the diverged lora-u seed
    for t in TASKS:
        u = meta[(t, 0.05, 'lora-u')][0]
        g = meta[(t, 0.05, 'lora-galloc')] + meta[(t, 0.05, 'lora-gboth')]
        print(f"- point 5: {t} beta 0.05: lora-u stores {u['stored']} of {u['budget']} values "
              f"({100 * u['stored'] / u['budget']:.0f}%); lora-galloc and lora-gboth {min(r['stored'] for r in g)}-"
              f"{max(r['stored'] for r in g)}")
    dvs = [r['seed'] for r in final if r['task'] == 'digits10' and r['beta'] == 0.05 and r['arm'] == 'lora-u' and r.get('diverged')]
    k = ('digits10', 0.05)
    s = [x for x in FINAL if x not in dvs]
    ci = C.paired_ci([100 * (res[k + ('lora-gboth',)][x] - res[k + ('lora-u',)][x]) for x in s])
    print(f'- point 5: digits10 beta 0.05, lora-gboth - lora-u without the diverged lora-u seed(s) {dvs}: {fmt_ci(ci)} {mark(ci)}')
    # point 6: warm-proj factor norms
    fn = [r for r in tune if r['arm'] == 'warm-proj' and r['task'] == 'digits10' and r['beta'] == 0.1 and r['lr'] == 0.003
          and 'factor_norms' in r]
    ratios = [u / v for r in fn for u, v in r['factor_norms'] if v > 0]
    us = [u for r in fn for u, _ in r['factor_norms']]
    vs = [v for r in fn for _, v in r['factor_norms']]
    r0 = [u / v for u, v in fn[0]['factor_norms']]
    print(f'- point 6: warm-proj factor norms, digits10 beta 0.1 lr 0.003, all {len(fn)} tuning runs: |U_l| '
          f'{min(us):.1f}-{max(us):.1f}, |V_l| {min(vs):.3f}-{max(vs):.3f}, ratio |U_l|/|V_l| {min(ratios):.0f}-{max(ratios):.0f}; '
          f'first run only: ratio {min(r0):.0f}-{max(r0):.0f}')
    # point 10: wall time per arm group
    lora_like = ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj'] + EXPL
    mw = {a: np.mean([r['wall_s'] for r in allf if r['arm'] == a and 'wall_s' in r]) for a in lora_like + ['small-dense'] + SDEXT}
    print(f"- point 10: mean final wall time, LoRA-type arms (primary and exploratory, warm-proj included): "
          f"{min(mw[a] for a in lora_like):.1f}-{max(mw[a] for a in lora_like):.1f} s; small-dense {mw['small-dense']:.1f} s, "
          f"small-dense-ext {mw['small-dense-ext']:.1f} s, small-dense-tot {mw['small-dense-tot']:.1f} s")


def fill_figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with open(os.path.join(out, 'e7c_fill_decomp.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed_set', 'task', 'difference', 'meaning', 'n', 'mean_points', 'ci_lo', 'ci_hi', 'wins', 'mark'])
        w.writerows(rows)
    sets = ['seeds 0-9', 'seeds 10-19', 'seeds 0-9, extended grid']
    cols = {'seeds 0-9': '#257de0', 'seeds 10-19': '#f47230', 'seeds 0-9, extended grid': '#666666'}
    diffs = [f'{a1} - {a2}' for a1, a2, _ in DECOMP]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    for ax, t in zip(axes, TASKS):
        for j, sset in enumerate(sets):
            for i, d in enumerate(diffs):
                rr = [r for r in rows if r[0] == sset and r[1] == t and r[2] == d]
                if not rr:
                    continue
                m, lo, hi = rr[0][5], rr[0][6], rr[0][7]
                y = i + (j - 1) * 0.22
                ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o', color=cols[sset], capsize=2, ms=4,
                            label=sset if i == 0 or not ax.get_legend_handles_labels()[1].count(sset) else None)
        ax.axvline(0, color='#999999', lw=0.8)
        ax.axvline(0.5, color='#cccccc', lw=0.8, ls='--')
        ax.set_title(f'{t}, beta 0.1', fontsize=10)
        ax.grid(axis='x', color='#eeeeee')
        ax.set_xlabel('paired test difference (points), mean and 95% CI')
    axes[0].set_yticks(range(len(diffs)))
    axes[0].set_yticklabels(diffs, fontsize=8)
    axes[0].invert_yaxis()
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle('E7c repair: HC1 split into budget spend, gradient ranks and gradient directions '
                 '(dashed: +0.5 mark threshold)', fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, 'e7c_fill_decomp.png'), dpi=130)
    print('figure: figures/e7c_fill_decomp.png (data figures/e7c_fill_decomp.csv)')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
