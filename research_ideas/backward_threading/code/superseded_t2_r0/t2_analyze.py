"""T2 analysis: every number in RESULT_T2.md comes from this script and the T2 JSONL files.

Run (from code/): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t2_analyze.py
Prints markdown sections to stdout; writes figures/t2_frontier.png with figures/t2_frontier.csv
(plotted means) and figures/t2_frontier_runs.csv (per-seed rows).

Symbols: d = per-seed paired difference in accuracy points (100 x accuracy); mean [lo, hi] = mean of d
with its 95% percentile bootstrap CI over seeds (common.paired_ci, 10,000 resamples, seed 0);
wins/n = seeds with d > 0 out of n pairs. Marks (SPEC section 0): WORKS if mean >= +0.5 and lo > 0;
FAILS if hi < +0.5; UNCLEAR otherwise.
"""
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

import t2_lib as L2
from tcommon import C, RESULTS

ROOT = os.path.dirname(RESULTS)
FIG = os.path.join(ROOT, 'figures')
ARMS = ['loop', 'plain-same', 'plain-param', 'plain-flop', 'plain-train']


def rows(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def ok(rs):
    return [r for r in rs if 'error' not in r]


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt_ci(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def paired(rs, a, b, key, metric):
    """Per-seed d = 100 (metric(a) - metric(b)) over seeds present in both arms."""
    A = {r['seed']: r[metric] for r in rs if r['arm'] == a and key(r)}
    B = {r['seed']: r[metric] for r in rs if r['arm'] == b and key(r)}
    seeds = sorted(set(A) & set(B))
    if not seeds:
        return None, []
    d = [100 * (A[s] - B[s]) for s in seeds]
    return C.paired_ci(d), seeds


def mean_sd(xs):
    xs = np.asarray(xs, float)
    return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else 0.0)


def section(title):
    print(f'\n## {title}\n')


# ----------------------------------------------------------------------------- sections

def s_identities():
    section('Runs, code identities, errors')
    print('| file group | rows | error rows | code identities |')
    print('|---|---|---|---|')
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RESULTS, 't2_*.jsonl'))):
        g = os.path.basename(p).rsplit('_s', 1)[0] if '_s' in os.path.basename(p)[-9:] else \
            os.path.basename(p)[:-6]
        with open(p) as f:
            groups[g] += [json.loads(l) for l in f if l.strip()]
    for g, rs in groups.items():
        codes = sorted(Counter(r.get('code') for r in rs).items())
        print(f"| {g} | {len(rs)} | {sum('error' in r for r in rs)} | "
              + ', '.join(f'{c} ({n})' for c, n in codes) + ' |')


def s_checks():
    section('Built-in checks')
    rs = rows('t2_check.jsonl')
    for r in rs:
        if r['check'] == 'step_sharing':
            print(f"- step sharing {r['task']} {r['arm']} {r['cfg']} lr {r['lr']}: ok={r['ok']} "
                  f"(val {r['val_shared']:.4f} vs {r['val_separate']:.4f}; diverged step "
                  f"{r.get('diverged_step_shared')} vs {r.get('diverged_step_separate')})")
        elif r['check'] == 'pairing_init':
            print(f"- loop base init == plain-same init (same seed): ok={r['ok']}")
        elif r['check'] == 'theory_cost':
            print(f"- THEORY.md section 5 cost {r['cfg']}: want (params, MACs) {r['want']}, got {r['got']}: ok={r['ok']}")
    m = [r for r in rs if r['check'] == 'matching']
    print('\nParameter matching of sc-plain-param (within 5%) and MAC ratio of sc-plain-flop, all 96 configurations:\n')
    print('| arch | task (d_in) | configs with param mismatch > 5% | plain-param/loop params range | '
          'plain-flop/loop MACs, i >= 2 | plain-flop/loop MACs, i = 1 |')
    print('|---|---|---|---|---|---|')
    for arch in ('mlp64', 'mlp32'):
        for task in ('planted', 'digits2', 'digits10'):
            q = [r for r in m if r['arch'] == arch and r['task'] == task]
            bad = sorted({r['cfg'].split('_T')[0] for r in q if not r['param_within_5pct']})
            pr = [r['param_ratio'] for r in q]
            f2 = [r['flop_mac_ratio'] for r in q if not r['cfg'].split('_')[1].startswith('1')]
            f1 = [r['flop_mac_ratio'] for r in q if r['cfg'].split('_')[1].startswith('1')]
            print(f"| {arch} | {task} ({q[0]['d_in']}) | {sum(not r['param_within_5pct'] for r in q)}"
                  f" ({', '.join(bad) or '-'}) | {min(pr):.3f}-{max(pr):.3f} | {min(f2):.3f}-{max(f2):.3f} | "
                  f"{min(f1):.3f}-{max(f1):.3f} |")
    return m


def s_recipes():
    section('Base recipes')
    import e6c_kfac
    print('- mlp64 planted, global, digits10: E6a picks', {t: v[:2] for t, v in e6c_kfac.picked_recipes().items()})
    for arch in ('mlp64', 'mlp32'):
        rs = ok(rows(f't2_recipe_{arch}_s*.jsonl'))
        for task in L2.TASKS:
            q = [r for r in rs if r['task'] == task]
            if not q:
                continue
            best, tab = L2.pick_recipe(q, 10 if task == 'digits10' else 1)
            cells = ', '.join(f'{k[0]}/{k[1]}: {100 * v:.2f}' for k, v in sorted(tab.items()))
            print(f'- {arch} {task}: picked lr/steps {best[0]}/{best[1]} (mean val % over seeds 100-102: {cells})')


def s_stage1(arch):
    section(f'Stage 1 ({arch}): configuration pick at the base recipe (mean val % over tuning seeds)')
    rs = ok(rows(f't2_stage1_{arch}_s*.jsonl'))
    allr = rows(f't2_stage1_{arch}_s*.jsonl')
    picks = {}
    for task in L2.TASKS:
        q = [r for r in rs if r['task'] == task]
        if len(q) < 288:
            print(f'- {task}: incomplete ({len(q)} rows)')
            continue
        n_out = 10 if task == 'digits10' else 1
        best, tab = L2.pick_stage1(q, n_out)
        picks[task] = best
        top = sorted(tab, key=lambda k: -tab[k]['mean_val'])[:5]
        per_v = {}
        for v in L2.VARIANTS:
            ks = [k for k in tab if k.startswith(v + '_')]
            kb = max(ks, key=lambda k: tab[k]['mean_val'])
            per_v[v] = f"{kb} {100 * tab[kb]['mean_val']:.2f}"
        div = Counter(r['variant'] for r in q if r['diverged'])
        nerr = sum(1 for r in allr if r['task'] == task and 'error' in r)
        top_s = ', '.join('%s %.2f' % (k, 100 * tab[k]['mean_val']) for k in top)
        print(f"- **{task}**: pick **{best}** (mean val {100 * tab[best]['mean_val']:.2f}, MACs {tab[best]['macs']}); "
              f"top 5: {top_s}")
        print(f"  best per variant: {per_v}; diverged runs (of 288): {dict(div) or 0}; error rows: {nerr}")
        T_mean = {T: np.mean([tab[k]['mean_val'] for k in tab if k.endswith(f'T{T}')]) for T in L2.T_GRID}
        print(f"  mean over configurations by T: " + ', '.join(f'T={T}: {100 * v:.2f}' for T, v in T_mean.items()))
    print(f'\nStage-1 ({arch}) runs that diverged (loss NaN/inf), by variant and T, all four tasks pooled:\n')
    print('| variant | T=2 | T=3 | T=4 |')
    print('|---|---|---|---|')
    for v in L2.VARIANTS:
        cells = []
        for T in L2.T_GRID:
            q = [r for r in rs if r['variant'] == v and r['T'] == T]
            cells.append(f"{sum(r['diverged'] for r in q)}/{len(q)}")
        print(f"| {v} | {' | '.join(cells)} |")
    print(f"\nTotal stage-1 divergences: {sum(r['diverged'] for r in rs)}/{len(rs)}; per task: "
          + ', '.join(f"{t} {sum(r['diverged'] for r in rs if r['task'] == t)}" for t in L2.TASKS))
    return picks


def s_pick_matching(arch):
    """Parameters and MACs of the controls built for each pick (the SPEC's 5% parameter check)."""
    rs = final_rows(arch)
    if not rs:
        return
    print(f'\nMatching for the picked configurations ({arch}):\n')
    print('| task | pick | loop params | plain-param params (ratio, within 5%) | loop MACs | plain-flop MACs (ratio) |')
    print('|---|---|---|---|---|---|')
    for task in L2.TASKS:
        g = {a: next((r for r in rs if r['task'] == task and r['arm'] == a), None) for a in ARMS}
        if g['loop'] is None:
            continue
        pr = g['plain-param']['params'] / g['loop']['params']
        mr = g['plain-flop']['macs'] / g['loop']['macs']
        print(f"| {task} | {g['loop']['cfg']} | {g['loop']['params']} | {g['plain-param']['params']} ({pr:.3f}, "
              f"{'yes' if abs(pr - 1) <= 0.05 else 'NO'}) | {g['loop']['macs']} | {g['plain-flop']['macs']} ({mr:.3f}) |")


def s_stage2(arch):
    section(f'Stage 2 ({arch}): lr x steps pick per arm (mean val % over tuning seeds)')
    rs = ok(rows(f't2_stage2_{arch}_s*.jsonl'))
    print('| task | arm | cfg | picked lr/steps | grid (lr/steps: val %) | diverged runs |')
    print('|---|---|---|---|---|---|')
    for task in L2.TASKS:
        for arm in ARMS[:4]:
            q = [r for r in rs if r['task'] == task and r['arm'] == arm]
            if not q:
                continue
            best, tab = L2.pick_recipe(q, 10 if task == 'digits10' else 1)
            cells = ', '.join(f'{k[0]}/{k[1]}: {100 * v:.1f}' for k, v in sorted(tab.items()))
            ndiv = len({(r['lr'], r['seed']) for r in q if r['diverged']})
            print(f"| {task} | {arm} | {q[0]['cfg']} | {best[0]}/{best[1]} | {cells} | {ndiv}/9 |")


def final_rows(arch, phase='final'):
    return ok(rows(f't2_{phase}_{arch}_s*.jsonl'))


def s_final_table(arch, phase='final'):
    section(f'{phase} runs ({arch}): arms, costs, accuracy (seeds {"0-9" if phase == "final" else "10-19"})')
    rs = final_rows(arch, phase)
    allr = rows(f't2_{phase}_{arch}_s*.jsonl')
    print('| task | arm | cfg / depth | lr | steps | params | MACs/example | training MACs | test % mean (sd) | '
          'val % mean | train % mean | n | diverged | errors |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for task in L2.TASKS:
        for arm in ARMS:
            q = [r for r in rs if r['task'] == task and r['arm'] == arm]
            if not q:
                continue
            te = mean_sd([r['test'] for r in q])
            r0 = q[0]
            what = r0['cfg'] if arm == 'loop' else f"{r0['depth']} x {r0['width']}"
            nerr = sum(1 for r in allr if r['task'] == task and r['arm'] == arm and 'error' in r)
            print(f"| {task} | {arm} | {what} | {r0['lr']} | {r0['steps']} | {r0['params']} | {r0['macs']} | "
                  f"{r0['train_macs']:.3g} | {100 * te[0]:.2f} ({100 * te[1]:.2f}) | "
                  f"{100 * np.mean([r['val'] for r in q]):.2f} | {100 * np.mean([r['train'] for r in q]):.2f} | "
                  f"{len(q)} | {sum(r['diverged'] for r in q)} | {nerr} |")
    return rs


def s_hyp(arch, rs, label, a, b, metric='test', key=lambda r: True, tasks=L2.TASKS, task_field='task'):
    print(f'\n**{label}** (d = {a} - {b}, {metric} accuracy points, {arch})\n')
    print('| task | mean [95% CI] wins/n | verdict | seeds |')
    print('|---|---|---|---|')
    out = {}
    for task in tasks:
        ci, seeds = paired(rs, a, b, lambda r: key(r) and r[task_field] == task, metric)
        if ci is None:
            print(f'| {task} | not run | - | - |')
            continue
        v = verdict(ci)
        out[task] = (ci, v)
        print(f"| {task} | {fmt_ci(ci)} | **{v}** | {seeds[0]}-{seeds[-1]} (n={len(seeds)}) |")
    return out


def s_capacity():
    section('Capacity on random labels (mlp32, 10,000 steps, selection by final train accuracy)')
    rr = ok(rows('t2_cap-recipe_mlp32_s*.jsonl'))
    for N in (2000, 4000):
        q = [r for r in rr if r['N'] == N]
        if q:
            best, tab = L2.pick_recipe(q, 1, metric='train')
            print(f"- N={N}: plain mlp32 stage-1 lr {best[0]} (mean train %: "
                  + ', '.join(f'{k[0]}: {100 * v:.2f}' for k, v in sorted(tab.items())) + ')')
    s1 = ok(rows('t2_cap-stage1_mlp32_s*.jsonl'))
    for N in (2000, 4000):
        q = [dict(r, val=r['train']) for r in s1 if r['N'] == N]
        if len(q) < 288:
            print(f'- N={N}: stage 1 incomplete ({len(q)})')
            continue
        best, tab = L2.pick_stage1(q, 1)
        top = sorted(tab, key=lambda k: -tab[k]['mean_val'])[:5]
        per_v = {v: max((k for k in tab if k.startswith(v + '_')), key=lambda k: tab[k]['mean_val'])
                 for v in L2.VARIANTS}
        print(f"- N={N}: stage-1 pick **{best}** (mean train {100 * tab[best]['mean_val']:.2f}); top 5: "
              + ', '.join(f"{k} {100 * tab[k]['mean_val']:.2f}" for k in top)
              + '; best per variant: ' + ', '.join(f"{k} {100 * tab[k]['mean_val']:.2f}" for k in per_v.values())
              + f"; diverged runs: {sum(r['diverged'] for r in q)}/288")
    s2 = ok(rows('t2_cap-stage2_mlp32_s*.jsonl'))
    for N in (2000, 4000):
        for arm in ('loop', 'plain-param', 'plain-flop'):
            q = [r for r in s2 if r['N'] == N and r['arm'] == arm]
            if q:
                best, tab = L2.pick_recipe(q, 1, metric='train')
                print(f"- N={N} {arm} ({q[0]['cfg']}, depth {q[0]['depth']}): lr {best[0]} (mean train %: "
                      + ', '.join(f'{k[0]}: {100 * v:.2f}' for k, v in sorted(tab.items())) + ')')
    fr = ok(rows('t2_cap-final_mlp32_s*.jsonl'))
    allr = rows('t2_cap-final_mlp32_s*.jsonl')
    print('\n| N | arm | cfg / depth | lr | params | MACs/example | training MACs | train % mean (sd) | '
          'fresh-label val % | n | diverged | errors |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for N in (2000, 4000):
        for arm in ('loop', 'plain-param', 'plain-flop'):
            q = [r for r in fr if r['N'] == N and r['arm'] == arm]
            if not q:
                continue
            r0 = q[0]
            tr = mean_sd([r['train'] for r in q])
            what = r0['cfg'] if arm == 'loop' else f"{r0['depth']} x {r0['width']}"
            print(f"| {N} | {arm} | {what} | {r0['lr']} | {r0['params']} | {r0['macs']} | {r0['train_macs']:.3g} | "
                  f"{100 * tr[0]:.2f} ({100 * tr[1]:.2f}) | {100 * np.mean([r['val'] for r in q]):.2f} | {len(q)} | "
                  f"{sum(r['diverged'] for r in q)} | "
                  f"{sum(1 for r in allr if r['N'] == N and r['arm'] == arm and 'error' in r)} |")
    return fr


def frontier_envelope(points):
    """points: list of (x, y). Returns the running max of y over x sorted ascending (upper-left envelope)."""
    pts = sorted(points)
    xs, ys, best = [], [], -1.0
    for x, y in pts:
        if y > best:
            best = y
            xs.append(x)
            ys.append(y)
    return xs, ys


def front_value(points, x0):
    vals = [y for x, y in points if x <= x0]
    return max(vals) if vals else float('nan')


def s_frontier():
    section('Efficiency frontier (descriptive; base recipe for every net; seeds 0-4; test %)')
    rs = ok(rows('t2_frontier_mlp64_s*.jsonl'))
    if not rs:
        print('not run')
        return
    os.makedirs(FIG, exist_ok=True)
    agg = defaultdict(list)
    for r in rs:
        agg[(r['task'], r['arm'], r['width'], r['depth'], r['cfg'])].append(r)
    table = []
    for (task, arm, w, dp, cfg), q in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or 0)):
        te = mean_sd([r['test'] for r in q])
        table.append(dict(task=task, kind=arm, width=w, depth=dp if dp is not None else 5, cfg=cfg or '',
                          params=q[0]['params'], macs=q[0]['macs'], n_seeds=len(q), mean_test=te[0],
                          sd_test=te[1], mean_val=float(np.mean([r['val'] for r in q])),
                          diverged=sum(r['diverged'] for r in q), lr=q[0]['lr'], steps=q[0]['steps']))
    for t in table:
        plain = [(u['params'], u['mean_test']) for u in table if u['task'] == t['task'] and u['kind'] == 'plain']
        plain_m = [(u['macs'], u['mean_test']) for u in table if u['task'] == t['task'] and u['kind'] == 'plain']
        t['plain_front_at_params'] = front_value(plain, t['params'])
        t['plain_front_at_macs'] = front_value(plain_m, t['macs'])
    with open(os.path.join(FIG, 't2_frontier.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        wr.writeheader()
        wr.writerows(table)
    with open(os.path.join(FIG, 't2_frontier_runs.csv'), 'w', newline='') as f:
        keys = ['task', 'arm', 'arch', 'width', 'depth', 'cfg', 'seed', 'lr', 'steps', 'params', 'macs', 'train_macs',
                'val', 'test', 'train', 'diverged']
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rs:
            wr.writerow({k: r.get(k) for k in keys})
    print('| task | loop cfg | base width | params | MACs | loop test % (sd) | best plain with <= params | '
          'loop - that | best plain with <= MACs | loop - that | plain 5 x width (same base) | paired d [CI] |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for t in [u for u in table if u['kind'] == 'loop']:
        same = [u for u in table if u['task'] == t['task'] and u['kind'] == 'plain' and u['width'] == t['width']
                and u['depth'] == 5][0]
        A = {r['seed']: r['test'] for r in rs if r['task'] == t['task'] and r['arm'] == 'loop' and r['width'] == t['width']}
        B = {r['seed']: r['test'] for r in rs if r['task'] == t['task'] and r['arm'] == 'plain'
             and r['width'] == t['width'] and r['depth'] == 5}
        ci = C.paired_ci([100 * (A[s] - B[s]) for s in sorted(set(A) & set(B))])
        print(f"| {t['task']} | {t['cfg']} | {t['width']} | {t['params']} | {t['macs']} | {100 * t['mean_test']:.2f} "
              f"({100 * t['sd_test']:.2f}) | {100 * t['plain_front_at_params']:.2f} | "
              f"{100 * (t['mean_test'] - t['plain_front_at_params']):+.2f} | {100 * t['plain_front_at_macs']:.2f} | "
              f"{100 * (t['mean_test'] - t['plain_front_at_macs']):+.2f} | {100 * same['mean_test']:.2f} | {fmt_ci(ci)} |")
    print()
    for task in L2.TASKS:
        pl = [u for u in table if u['task'] == task and u['kind'] == 'plain']
        b = max(pl, key=lambda u: u['mean_test'])
        print(f"- {task}: best plain net of the whole grid: width {b['width']} x depth {b['depth']}, "
              f"{b['params']} params, test {100 * b['mean_test']:.2f} (sd {100 * b['sd_test']:.2f}); "
              f"plain 5 x 64: {100 * [u for u in pl if u['width'] == 64 and u['depth'] == 5][0]['mean_test']:.2f}")
    n_above_p = sum(1 for t in table if t['kind'] == 'loop' and t['mean_test'] > t['plain_front_at_params'])
    n_above_m = sum(1 for t in table if t['kind'] == 'loop' and t['mean_test'] > t['plain_front_at_macs'])
    n_loop = sum(1 for t in table if t['kind'] == 'loop')
    print(f'\nLoop points above the plain frontier at their parameter count: {n_above_p}/{n_loop}; '
          f'at their MAC count: {n_above_m}/{n_loop}.')
    print(f"Plain frontier runs: {sum(1 for r in rs if r['arm'] == 'plain')}, diverged "
          f"{sum(r['diverged'] for r in rs if r['arm'] == 'plain')}; loop runs: "
          f"{sum(1 for r in rs if r['arm'] == 'loop')}, diverged {sum(r['diverged'] for r in rs if r['arm'] == 'loop')}.")
    plot_frontier(table)


def plot_frontier(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, orange = '#257de0', '#f47230'
    ink, ink2, grid = '#191919', '#666666', '#e5e5e5'
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for col, task in enumerate(L2.TASKS):
        for row, (xk, xl) in enumerate((('params', 'parameters'), ('macs', 'MACs per example'))):
            ax = axes[row, col]
            pl = [t for t in table if t['task'] == task and t['kind'] == 'plain']
            lp = [t for t in table if t['task'] == task and t['kind'] == 'loop']
            ax.scatter([t[xk] for t in pl], [100 * t['mean_test'] for t in pl], s=22, color=blue, alpha=0.55,
                       marker='o', linewidths=0, label='plain MLP (width x depth grid)')
            ex, ey = frontier_envelope([(t[xk], 100 * t['mean_test']) for t in pl])
            ex = ex + [max(t[xk] for t in pl + lp)]
            ey = ey + [ey[-1]]
            ax.step(ex, ey, where='post', color=blue, lw=2, label='plain frontier (best at <= x)')
            ax.scatter([t[xk] for t in lp], [100 * t['mean_test'] for t in lp], s=70, color=orange, marker='^',
                       edgecolors='white', linewidths=1.5, zorder=5, label=f'loop {lp[0]["cfg"] if lp else ""}')
            for t in lp:
                ax.annotate(f"w{t['width']}", (t[xk], 100 * t['mean_test']), textcoords='offset points',
                            xytext=(6, -10), fontsize=8, color=ink2)
            ax.set_xscale('log')
            ax.grid(True, color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            for s in ('left', 'bottom'):
                ax.spines[s].set_color(ink2)
            ax.tick_params(colors=ink2, labelsize=8)
            ax.set_xlabel(xl + ' (log scale)', color=ink2, fontsize=9)
            if col == 0:
                ax.set_ylabel('test accuracy %, mean of seeds 0-4', color=ink2, fontsize=9)
            ax.set_title(f"{task}, loop {lp[0]['cfg'] if lp else '-'}", color=ink, fontsize=10, loc='left')
    h, lab = axes[0, 0].get_legend_handles_labels()
    lab = [x if not x.startswith('loop') else 'picked mlp64 loop configuration on a base of width w (label w16/w32/w64)'
           for x in lab]
    fig.legend(h, lab, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('T2 efficiency frontier: plain MLPs (widths 16-128, depths 1-8) vs the picked mlp64 loop '
                 'on bases of width 16/32/64 (all at the task base recipe; points are means of seeds 0-4)',
                 color=ink, fontsize=11, x=0.01, ha='left')
    fig.savefig(os.path.join(FIG, 't2_frontier.png'), dpi=130)
    plt.close(fig)
    print(f"\nFigure: figures/t2_frontier.png (data: figures/t2_frontier.csv, figures/t2_frontier_runs.csv)")


def s_reproducibility():
    """Identical runs recorded in two phases (same model, init seed, batch stream, lr, steps) must agree."""
    section('Reproducibility: identical runs recorded in two phases')
    fin = final_rows('mlp64')
    fro = ok(rows('t2_frontier_mlp64_s*.jsonl'))
    s2 = ok(rows('t2_stage2_mlp64_s*.jsonl'))
    s1 = ok(rows('t2_stage1_mlp64_s*.jsonl'))
    n = same = 0
    for r in fro:
        if r['width'] != 64:
            continue
        for f in fin:
            if (f['task'] == r['task'] and f['seed'] == r['seed'] and f['lr'] == r['lr'] and f['steps'] == r['steps']
                    and ((r['arm'] == 'loop' and f['arm'] == 'loop' and f['cfg'] == r['cfg'])
                         or (r['arm'] == 'plain' and f['arm'] != 'loop' and f['depth'] == r['depth']))):
                n += 1
                same += int(f['test'] == r['test'] and f['val'] == r['val'])
    m = k = 0
    for r in s2:
        if r['arm'] != 'loop':
            continue
        for q in s1:
            if (q['task'] == r['task'] and q['cfg'] == r['cfg'] and q['seed'] == r['seed'] and q['lr'] == r['lr']
                    and q['steps'] == r['steps']):
                m += 1
                k += int(q['val'] == r['val'])
    print(f'- frontier (width 64) vs final runs with the same model, seed, lr and steps: {same}/{n} identical '
          f'(val and test)')
    print(f'- stage-2 loop runs vs stage-1 runs of the same configuration at the base recipe (stage 2 evaluates the '
          f'2000-step point inside a 4000-step run): {k}/{m} identical val')


def s_sensitivity(arch, rs, a, b, label, seeds=L2.FINAL_SEEDS):
    """Labelled sensitivity only (not the pre-registered analysis): drop seed pairs with a diverged run."""
    D = {(r['arm'], r['task'], r['seed']): r for r in rs}
    for task in L2.TASKS:
        div = [s for s in seeds if any(D.get((x, task, s), {}).get('diverged') for x in (a, b))]
        if not div:
            continue
        keep = [r for r in rs if r['task'] == task and r['seed'] not in div]
        ci, seeds = paired(keep, a, b, lambda r: True, 'test')
        print(f'- sensitivity ({label}, {arch}, {task}): seeds with a diverged run in either arm: {div}; '
              f'without them d = {fmt_ci(ci)} (not a pre-registered analysis; the verdict above stands)')


def s_divergence():
    section('Divergences (loss became NaN or inf), collapses and error rows, all T2 runs')
    print('A collapse = finite loss throughout but final train accuracy below chance + 5 points '
          '(binary 0.55, digits10 0.15); it is not a divergence by the SPEC definition.\n')
    print('| phase | arch | arm | runs | diverged | collapsed | error rows |')
    print('|---|---|---|---|---|---|---|')
    allr = [r for r in rows('t2_*.jsonl') if 'phase' in r]
    seen = set()
    cnt = defaultdict(lambda: [0, 0, 0, 0])
    for r in allr:
        # one training run may write two rows (2000 and 4000 steps): count runs once
        k = (r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg'), r['lr'], r['seed'], r.get('run_steps'),
             r.get('width'), r.get('depth'))
        if k in seen:
            continue
        seen.add(k)
        c = cnt[(r['phase'], r['arch'] if not r['arch'].startswith('mlp') or r['arch'] in ('mlp64', 'mlp32')
                 else 'frontier', r['arm'])]
        c[0] += 1
        c[1] += int(bool(r.get('diverged')))
        c[2] += int('error' in r)
        ch = 0.1 if r['task'] == 'digits10' else 0.5
        c[3] += int('error' not in r and not r.get('diverged') and r.get('train', 1.0) < ch + 0.05)
    for k in sorted(cnt):
        print(f'| {k[0]} | {k[1]} | {k[2]} | {cnt[k][0]} | {cnt[k][1]} | {cnt[k][3]} | {cnt[k][2]} |')


def s_extra_counts():
    section('Extra counts cited in RESULT_T2.md')
    allr = [r for r in rows('t2_*.jsonl') if 'phase' in r]
    div = [r for r in allr if r.get('diverged')]
    print(f"- diverged rows (a run with a 2000- and a 4000-step row counts twice): {len(div)}; of these with "
          f"finite predictions: {sum(1 for r in div if r.get('finite'))}")
    s2 = [r for r in allr if r['phase'] == 'stage2' and r['steps'] == 4000 and r.get('diverged')]
    print('- stage-2 diverged runs by lr (both archs): '
          + ', '.join(f'lr {lr}: {n}' for lr, n in sorted(Counter(r['lr'] for r in s2).items())))
    cap = [r for r in allr if r['phase'] in ('cap-recipe', 'cap-stage2') and not r.get('diverged')
           and r.get('train', 1) < 0.55]
    print('- capacity tuning collapses by lr: '
          + ', '.join(f'lr {lr}: {n}' for lr, n in sorted(Counter(r['lr'] for r in cap).items())))
    for r in allr:
        if r['phase'] == 'fresh' and r['arm'] == 'loop' and r.get('diverged'):
            print(f"- fresh {r['arch']} {r['task']} loop seed {r['seed']}: diverged at step {r['diverged_step']}, "
                  f"test {100 * r['test']:.1f}")
    sup = sorted(glob.glob(os.path.join(RESULTS, 'superseded', '*.jsonl')))
    tot = 0
    for p in sup:
        with open(p) as f:
            n = sum(1 for l in f if l.strip())
        tot += n if p.endswith('_v1_tiebug.jsonl') else 0
        print(f'- superseded file {os.path.basename(p)}: {n} rows')
    print(f'- rows in the v1 tie-rule files: {tot}')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    s_identities()
    s_checks()
    s_recipes()
    verdicts = {}
    for arch in ('mlp64', 'mlp32'):
        if not rows(f't2_stage1_{arch}_s*.jsonl'):
            continue
        s_stage1(arch)
        s_stage2(arch)
        rs = s_final_table(arch)
        if not rs:
            continue
        s_pick_matching(arch)
        section(f'Hypotheses ({arch}{", PRIMARY" if arch == "mlp64" else ", secondary"})')
        verdicts[(arch, 'HT5')] = s_hyp(arch, rs, 'HT5: sc-loop - sc-plain-param', 'loop', 'plain-param')
        verdicts[(arch, 'HT6')] = s_hyp(arch, rs, 'HT6: sc-loop - sc-plain-flop', 'loop', 'plain-flop')
        verdicts[(arch, 'HT6b')] = s_hyp(arch, rs, 'HT6b: sc-loop - sc-plain-train', 'loop', 'plain-train')
        verdicts[(arch, 'same')] = s_hyp(arch, rs, 'secondary: sc-loop - sc-plain-same', 'loop', 'plain-same')
        print()
        for b, lab in (('plain-param', 'HT5'), ('plain-flop', 'HT6'), ('plain-train', 'HT6b'), ('plain-same', 'same')):
            s_sensitivity(arch, rs, 'loop', b, lab)
        fr = final_rows(arch, 'fresh')
        if fr:
            s_final_table(arch, 'fresh')
            section(f'Fresh seeds 10-19 ({arch})')
            trig = {(t, b) for h, b in (('HT5', 'plain-param'), ('HT6', 'plain-flop'), ('HT6b', 'plain-train'))
                    for t, (ci, v) in verdicts[(arch, h)].items() if v == 'WORKS'}
            print('Triggered (WORKS on seeds 0-9): ' + ', '.join(f'{t}: loop - {b}' for t, b in sorted(trig))
                  + '. Other fresh comparisons are descriptive.')
            for b in ['plain-param', 'plain-flop', 'plain-train', 'plain-same']:
                if any(r['arm'] == b for r in fr):
                    verdicts[(arch, f'fresh {b}')] = s_hyp(arch, fr, f'fresh seeds 10-19: sc-loop - sc-{b}', 'loop', b,
                                                           tasks=sorted({r['task'] for r in fr}, key=L2.TASKS.index))
            print()
            for b in ['plain-param', 'plain-flop', 'plain-train', 'plain-same']:
                s_sensitivity(arch, fr, 'loop', b, f'fresh, loop - {b}', seeds=L2.FRESH_SEEDS)
            both = rs + fr
            print('\nPooled seeds 0-19 (descriptive only, tasks with fresh runs):\n')
            for b in ['plain-param', 'plain-flop', 'plain-train']:
                for task in sorted({r['task'] for r in fr}, key=L2.TASKS.index):
                    ci, seeds = paired(both, 'loop', b, lambda r: r['task'] == task, 'test')
                    print(f'- {task} loop - {b}: {fmt_ci(ci)}')
    fr = s_capacity()
    if fr:
        section('HT7 (capacity)')
        verdicts['HT7'] = s_hyp('mlp32', fr, 'HT7: sc-loop - sc-plain-param, train accuracy', 'loop', 'plain-param',
                                metric='train', tasks=[2000, 4000], task_field='N')
        s_hyp('mlp32', fr, 'secondary: capacity sc-loop - sc-plain-flop, train accuracy', 'loop', 'plain-flop',
              metric='train', tasks=[2000, 4000], task_field='N')
    s_frontier()
    s_reproducibility()
    s_divergence()
    s_extra_counts()
    section('Verdict summary')
    for k, v in verdicts.items():
        print(f"- {k}: " + '; '.join(f'{t}: {ci["mean"]:+.2f} {w}' for t, (ci, w) in v.items()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
