"""T2 analysis: every number in RESULT_T2.md comes from this script and the T2 JSONL files.

Run (from code/): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python t2_analyze.py
Prints markdown sections to stdout; writes figures/t2_frontier.png with figures/t2_frontier.csv
(plotted means) and figures/t2_frontier_runs.csv (per-seed rows).

Symbols: d = per-seed paired difference in accuracy points (100 x accuracy); mean [lo, hi] = mean of d
with its 95% percentile bootstrap CI over seeds (common.paired_ci, 10,000 resamples, seed 0);
wins/n = seeds with d > 0 out of n pairs. Marks (SPEC section 0): WORKS if mean >= +0.5 and lo > 0;
FAILS if hi < +0.5; UNCLEAR otherwise.

r1 (review round 1): divergences are counted per run (any row diverged) and collapses at the run's last
row (B3); the fresh-seed trigger covers every marked comparison, plain-same included, with a coverage line
(B2); the HT6 cells whose FLOP control changed are printed before (superseded v0 rows) and after (B1); the
v1 tie-rule flips, a sensitivity line without failed runs, the frontier per-width lines and the exploratory
plain-param+1 arm are printed. The v0 output is kept in logs/t2_analyze_before_r1.log.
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
FRONT_LOOP_WIDTHS = [16, 32, 64]   # as t2_run.FRONT_LOOP_WIDTHS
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
        elif r['check'] == 'flop_closest':
            print(f"- r1: MAC-closest sc-plain-flop for {r['arch']} {r['task']} {r['cfg']}: want (depth, plain MACs, "
                  f"loop MACs) {r['want']}, got {r['got']} (formula depth {r['depth_formula']}): ok={r['ok']}")
    m = [r for r in rs if r['check'] == 'matching']
    ex = [r for r in m if 'flop_exact_i_ge_2' in r]
    print(f"- r1: formula depth exactly MAC-matched for every i >= 2 configuration: "
          f"{sum(r['flop_exact_i_ge_2'] for r in ex)}/{len(ex)}")
    print('\nParameter matching of sc-plain-param (within 5%) and MAC ratio of sc-plain-flop, all 96 configurations. '
          'For i = 1 the used depth is the MAC-closest one (r1); the formula depth (v0, superseded) is shown for '
          'reference.\n')
    print('| arch | task (d_in) | configs with param mismatch > 5% | plain-param/loop params range | '
          'plain-flop/loop MACs, i >= 2 | i = 1, MAC-closest depth (used) | i = 1, formula depth (v0) | '
          'i = 1 configs whose depth changed |')
    print('|---|---|---|---|---|---|---|---|')
    for arch in ('mlp64', 'mlp32'):
        for task in ('planted', 'digits2', 'digits10'):
            q = [r for r in m if r['arch'] == arch and r['task'] == task]
            bad = sorted({r['cfg'].split('_T')[0] for r in q if not r['param_within_5pct']})
            pr = [r['param_ratio'] for r in q]
            f2 = [r['flop_mac_ratio'] for r in q if not r['cfg'].split('_')[1].startswith('1')]
            q1 = [r for r in q if r['cfg'].split('_')[1].startswith('1')]
            f1 = [r['flop_mac_ratio'] for r in q1]
            f1f = [r['flop_mac_ratio_formula'] for r in q1]
            print(f"| {arch} | {task} ({q[0]['d_in']}) | {sum(not r['param_within_5pct'] for r in q)}"
                  f" ({', '.join(bad) or '-'}) | {min(pr):.3f}-{max(pr):.3f} | {min(f2):.3f}-{max(f2):.3f} | "
                  f"{min(f1):.3f}-{max(f1):.3f} | {min(f1f):.3f}-{max(f1f):.3f} | "
                  f"{sum(r['depth_flop_used'] != r['depth_flop'] for r in q1)}/{len(q1)} |")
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
    print('| task | pick | loop params | plain-param params (ratio, within 5%) | loop MACs | plain-flop depth | '
          'plain-flop params | plain-flop MACs (ratio) |')
    print('|---|---|---|---|---|---|---|---|')
    for task in L2.TASKS:
        g = {a: next((r for r in rs if r['task'] == task and r['arm'] == a), None) for a in ARMS}
        if g['loop'] is None:
            continue
        pr = g['plain-param']['params'] / g['loop']['params']
        mr = g['plain-flop']['macs'] / g['loop']['macs']
        print(f"| {task} | {g['loop']['cfg']} | {g['loop']['params']} | {g['plain-param']['params']} ({pr:.3f}, "
              f"{'yes' if abs(pr - 1) <= 0.05 else 'NO'}) | {g['loop']['macs']} | {g['plain-flop']['depth']} | "
              f"{g['plain-flop']['params']} | {g['plain-flop']['macs']} ({mr:.3f}) |")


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
          'val % mean | train % mean | n | diverged | collapsed | errors |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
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
                  f"{len(q)} | {sum(r['diverged'] for r in q)} | {sum(collapsed(r) for r in q)} | {nerr} |")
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
        for wd in FRONT_LOOP_WIDTHS:
            b = max([u for u in pl if u['width'] == wd], key=lambda u: u['mean_test'])
            lp = [u for u in table if u['task'] == task and u['kind'] == 'loop' and u['width'] == wd][0]
            print(f"  - width {wd}: best plain net of this width {wd} x {b['depth']} ({b['params']} params) "
                  f"{100 * b['mean_test']:.2f}; loop on the {wd}-wide base {100 * lp['mean_test']:.2f} "
                  f"(loop - that {100 * (lp['mean_test'] - b['mean_test']):+.2f}; r1 wording, review item 6)")
    print(f"- plain nets in the frontier grid: {len({(u['task'], u['width'], u['depth']) for u in table if u['kind'] == 'plain'}) // 4} per task")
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
        fail = [s for s in seeds if any((x, task, s) in D and failed(D[(x, task, s)]) for x in (a, b))]
        if div:
            keep = [r for r in rs if r['task'] == task and r['seed'] not in div]
            ci, _ = paired(keep, a, b, lambda r: True, 'test')
            print(f'- sensitivity ({label}, {arch}, {task}): seeds with a diverged run in either arm: {div}; '
                  f'without them d = {fmt_ci(ci)} (not a pre-registered analysis; the verdict above stands)')
        if fail and fail != div:
            keep = [r for r in rs if r['task'] == task and r['seed'] not in fail]
            ci, _ = paired(keep, a, b, lambda r: True, 'test')
            print(f'- sensitivity ({label}, {arch}, {task}): seeds with a failed run (diverged or collapsed) in '
                  f'either arm: {fail}; without them d = {fmt_ci(ci)} (not pre-registered; the verdict stands)')


def collapsed(r):
    """Finite loss throughout but train accuracy below chance + 5 points (my label, not a SPEC term)."""
    ch = 0.1 if r['task'] == 'digits10' else 0.5
    return 'error' not in r and not r.get('diverged') and r.get('train', 1.0) < ch + 0.05


def failed(r):
    return bool(r.get('diverged')) or collapsed(r)


def runs_of(allr):
    """Group rows into training runs. One run may write two rows (its 2000- and 4000-step points).
    r1 (review B3): a run counts as diverged if ANY of its rows diverged (v0 looked only at the first row
    and missed divergences after step 2000), and its collapse is judged at its last row."""
    by = defaultdict(list)
    for r in allr:
        k = (r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg'), r['lr'], r['seed'], r.get('run_steps'),
             r.get('width'), r.get('depth'))
        by[k].append(r)
    out = []
    for k, q in by.items():
        last = max(q, key=lambda r: r.get('steps') or 0)
        out.append(dict(key=k, phase=k[0], arch=k[1], task=k[2], arm=k[3], lr=k[5], seed=k[6], rows=q,
                        diverged=any(r.get('diverged') for r in q), error=any('error' in r for r in q),
                        collapsed=collapsed(last) and not any(r.get('diverged') for r in q), last=last))
    return out


def s_divergence():
    section('Divergences (loss became NaN or inf), collapses and error rows, all T2 runs')
    print('A collapse = finite loss throughout but train accuracy below chance + 5 points (binary 0.55, '
          'digits10 0.15) at the last step of the run; it is not a divergence by the SPEC definition. A run '
          'counts as diverged if any of its rows diverged (r1 fix, review B3).\n')
    print('| phase | arch | arm | runs | diverged | collapsed | error rows |')
    print('|---|---|---|---|---|---|---|')
    allr = [r for r in rows('t2_*.jsonl') if 'phase' in r]
    cnt = defaultdict(lambda: [0, 0, 0, 0])
    for u in runs_of(allr):
        arch = u['arch'] if not u['arch'].startswith('mlp') or u['arch'] in ('mlp64', 'mlp32') else 'frontier'
        c = cnt[(u['phase'], arch, u['arm'])]
        c[0] += 1
        c[1] += int(u['diverged'])
        c[2] += int(u['error'])
        c[3] += int(u['collapsed'])
    for k in sorted(cnt):
        print(f'| {k[0]} | {k[1]} | {k[2]} | {cnt[k][0]} | {cnt[k][1]} | {cnt[k][3]} | {cnt[k][2]} |')
    print('\nStage-2 diverged runs per arm (mlp64 / mlp32, of 36 runs each):')
    st2 = [u for u in runs_of(allr) if u['phase'] == 'stage2']
    for arm in ARMS[:4]:
        print(f"- {arm}: " + ' / '.join(str(sum(u['diverged'] for u in st2 if u['arch'] == a and u['arm'] == arm))
                                        for a in ('mlp64', 'mlp32')))
    late = [u for u in st2 if u['diverged'] and not all(r.get('diverged') for r in u['rows'])]
    for u in late:
        print(f"- diverged after its 2000-step row: {u['arch']} {u['task']} {u['arm']} lr {u['lr']} seed {u['seed']} "
              f"at step {max(r.get('diverged_step') or 0 for r in u['rows'])}")
    print(f"- stage-2 diverged runs, both archs: {sum(u['diverged'] for u in st2)}; by lr: "
          + ', '.join(f'lr {lr}: {n}' for lr, n in sorted(Counter(u['lr'] for u in st2 if u['diverged']).items())))
    print('\nCollapses per phase (runs, judged at the last step): '
          + ', '.join(f'{p} {n}' for p, n in sorted(Counter(u['phase'] for u in runs_of(allr) if u['collapsed']).items())))
    print('\nEvery failed run (diverged or collapsed) in the final, fresh and capacity-final phases:')
    for u in sorted(runs_of(allr), key=lambda u: (u['phase'], u['arch'], u['task'], u['arm'], u['seed'])):
        if u['phase'] in ('final', 'fresh', 'cap-final', 'xfinal') and (u['diverged'] or u['collapsed']):
            r = u['last']
            print(f"- {u['phase']} {u['arch']} {u['task']} {u['arm']} seed {u['seed']}: "
                  + (f"diverged at step {r.get('diverged_step')}" if u['diverged'] else 'collapsed (finite loss)')
                  + f", train {100 * r['train']:.1f}, test {100 * r['test']:.1f}")


def s_extra_counts():
    section('Extra counts cited in RESULT_T2.md')
    allr = [r for r in rows('t2_*.jsonl') if 'phase' in r]
    div = [r for r in allr if r.get('diverged')]
    print(f"- diverged rows (a run with a 2000- and a 4000-step row counts twice): {len(div)}; of these with "
          f"finite predictions: {sum(1 for r in div if r.get('finite'))}")
    ru = runs_of(allr)
    cap = [u for u in ru if u['phase'] in ('cap-recipe', 'cap-stage1', 'cap-stage2') and u['collapsed']]
    print('- capacity tuning collapses (cap-recipe, cap-stage1, cap-stage2) by phase: '
          + ', '.join(f'{p}: {n}' for p, n in sorted(Counter(u['phase'] for u in cap).items()))
          + '; by lr: ' + ', '.join(f'lr {lr}: {n}' for lr, n in sorted(Counter(u['lr'] for u in cap).items())))
    for r in allr:
        if r['phase'] == 'fresh' and r['arm'] == 'loop' and r.get('diverged'):
            print(f"- fresh {r['arch']} {r['task']} loop seed {r['seed']}: diverged at step {r['diverged_step']}, "
                  f"test {100 * r['test']:.1f}")
    sup = sorted(glob.glob(os.path.join(RESULTS, 'superseded', 't2_*.jsonl')))
    tot = Counter()
    for p in sup:
        with open(p) as f:
            n = sum(1 for l in f if l.strip())
        for tag in ('_v1_tiebug', '_r1_flopdepth'):
            tot[tag] += n if p.endswith(tag + '.jsonl') else 0
        print(f'- superseded file {os.path.basename(p)}: {n} rows')
    print(f"- rows in the v1 tie-rule files: {tot['_v1_tiebug']}; rows in the r1 flop-depth files: "
          f"{tot['_r1_flopdepth']}")


def n_out_of(task):
    return 10 if task == 'digits10' else 1


def sup_rows(pattern):
    return ok(rows(os.path.join('superseded', pattern)))


R1_CELLS = [('mlp64', 'planted'), ('mlp32', 'digits10')]   # i = 1 picks whose flop depth changed in r1


def s_r1_flop_before_after():
    """Review round 1, B1: HT6 with the superseded v0 FLOP control (formula depth, from
    results/superseded/*_r1_flopdepth.jsonl) next to the r1 control (MAC-closest depth). The loop rows are
    the same in both lines."""
    section('Repair round 1, B1: HT6 before (v0 formula-depth control, superseded) and after (MAC-closest control)')
    print('| arch | task | phase | control | depth | params | MACs | stage-2 pick (val %) | control test % mean | '
          'loop - control | mark | r1 control - v0 control |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    out = {}
    for arch, task in R1_CELLS:
        old2 = [r for r in sup_rows(f't2_stage2_{arch}_s*_r1_flopdepth.jsonl')
                if r['task'] == task and r['arm'] == 'plain-flop']
        new2 = [r for r in ok(rows(f't2_stage2_{arch}_s*.jsonl')) if r['task'] == task and r['arm'] == 'plain-flop']
        pk = {}
        for lab, q in (('v0', old2), ('r1', new2)):
            best, tab = L2.pick_recipe(q, n_out_of(task))
            pk[lab] = f'{best[0]}/{best[1]} ({100 * tab[best]:.2f})'
        for phase in ('final', 'fresh'):
            cur = final_rows(arch, phase)
            loop = [r for r in cur if r['task'] == task and r['arm'] == 'loop']
            new = [r for r in cur if r['task'] == task and r['arm'] == 'plain-flop']
            old = [r for r in sup_rows(f't2_{phase}_{arch}_s*_r1_flopdepth.jsonl')
                   if r['task'] == task and r['arm'] == 'plain-flop']
            for lab, ctl in (('v0 formula depth', old), ('r1 MAC-closest', new)):
                if not ctl:
                    continue
                rs = loop + [dict(r, arm='ctl') for r in ctl]
                ci, _ = paired(rs, 'loop', 'ctl', lambda r: True, 'test')
                v = verdict(ci)
                out[(arch, task, phase, lab[:2])] = (ci, v)
                diff = ''
                if lab.startswith('r1') and old:
                    ci2, _ = paired([dict(r, arm='new') for r in new] + [dict(r, arm='old') for r in old], 'new', 'old',
                                    lambda r: True, 'test')
                    diff = fmt_ci(ci2)
                print(f"| {arch} | {task} | {phase} | {lab} | {ctl[0]['depth']} | {ctl[0]['params']} | {ctl[0]['macs']} | "
                      f"{pk[lab[:2]]} | {100 * np.mean([r['test'] for r in ctl]):.2f} | {fmt_ci(ci)} | {v} | {diff} |")
    return out


def _best_v1(keys, score, cost):
    """The v1 tie rule, reconstructed from its description (means rounded to 1e-9, then cheaper)."""
    m = max(round(score(k), 9) for k in keys)
    return min([k for k in keys if round(score(k), 9) == m], key=cost)


def all_picks():
    out = {}
    for arch in ('mlp64', 'mlp32'):
        rr = ok(rows(f't2_recipe_{arch}_s*.jsonl'))
        s1 = ok(rows(f't2_stage1_{arch}_s*.jsonl'))
        s2 = ok(rows(f't2_stage2_{arch}_s*.jsonl'))
        for task in L2.TASKS:
            q = [r for r in rr if r['task'] == task]
            if q:
                out[('base recipe', arch, task)] = L2.pick_recipe(q, n_out_of(task))[0]
            out[('stage-1 config', arch, task)] = L2.pick_stage1([r for r in s1 if r['task'] == task], n_out_of(task))[0]
            for arm in ARMS[:4]:
                q = [r for r in s2 if r['task'] == task and r['arm'] == arm]
                out[('stage-2 recipe', arch, task, arm)] = L2.pick_recipe(q, n_out_of(task))[0]
    cr = ok(rows('t2_cap-recipe_mlp32_s*.jsonl'))
    c1 = ok(rows('t2_cap-stage1_mlp32_s*.jsonl'))
    c2 = ok(rows('t2_cap-stage2_mlp32_s*.jsonl'))
    for N in (2000, 4000):
        out[('capacity lr', N)] = L2.pick_recipe([r for r in cr if r['N'] == N], 1, metric='train')[0]
        out[('capacity config', N)] = L2.pick_stage1([dict(r, val=r['train']) for r in c1 if r['N'] == N], 1)[0]
        for arm in ('loop', 'plain-param', 'plain-flop'):
            out[('capacity recipe', N, arm)] = L2.pick_recipe([r for r in c2 if r['N'] == N and r['arm'] == arm], 1,
                                                              metric='train')[0]
    return out


def s_v1_flips():
    section('Deviation 1 wording (review non-blocking 7): picks the v1 tie rule would change on the current rows')
    cur = all_picks()
    keep = L2._best
    try:
        L2._best = _best_v1
        v1 = all_picks()
    finally:
        L2._best = keep
    diff = [k for k in cur if cur[k] != v1[k]]
    print(f'- picks compared: {len(cur)}; changed by the v1 rule: {len(diff)}')
    for k in diff:
        print(f'  - {k}: corrected rule {cur[k]}, v1 rule {v1[k]}')
    old = [r for r in sup_rows('t2_picks_v1_tiebug.jsonl') if r['kind'] == 'stage1_pick']
    print('- stage-1 picks recorded under v1 (superseded/t2_picks_v1_tiebug.jsonl): '
          + ', '.join(f"{r['arch']} {r['task']} {r['cfg']}" for r in old))


def s_r1_exploratory_x():
    """Exploratory (not pre-registered; suggested by review round 1, its E2)."""
    q2 = ok(rows('t2_xstage2_mlp64_s*.jsonl'))
    qf = ok(rows('t2_xfinal_mlp64_s*.jsonl'))
    if not q2 or not qf:
        return
    section('Exploratory (r1, review E2): mlp64 planted loop vs plain-param + 1 layer (more parameters than the loop)')
    best, tab = L2.pick_recipe(q2, 1)
    ndiv = len({(r['lr'], r['seed']) for r in q2 if r['diverged']})
    print(f"- control {qf[0]['depth']} x {qf[0]['width']}: params {qf[0]['params']}, MACs {qf[0]['macs']}; stage-2 pick "
          f"{best[0]}/{best[1]} (grid: " + ', '.join(f'{k[0]}/{k[1]}: {100 * v:.2f}' for k, v in sorted(tab.items()))
          + f'); diverged stage-2 runs {ndiv}/9')
    for phase, seeds in (('final', L2.FINAL_SEEDS), ('fresh', L2.FRESH_SEEDS)):
        loop = [r for r in final_rows('mlp64', phase) if r['task'] == 'planted' and r['arm'] == 'loop']
        x = [r for r in qf if r['seed'] in seeds]
        rs = loop + x
        ci, ss = paired(rs, 'loop', L2_X, lambda r: True, 'test')
        print(f"- seeds {seeds[0]}-{seeds[-1]}: control test {100 * np.mean([r['test'] for r in x]):.2f} "
              f"(diverged {sum(r['diverged'] for r in x)}, collapsed {sum(collapsed(r) for r in x)}); loop - control "
              f"{fmt_ci(ci)} {verdict(ci)} (exploratory mark)")
        s_sensitivity('mlp64', [dict(r, task='planted') for r in rs], 'loop', L2_X, 'exploratory loop - plain-param+1',
                      seeds=seeds)


L2_X = 'plain-param+1'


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
            # r1 (review B2): every marked comparison on a standard task triggers the fresh-seed check, the
            # secondary loop - plain-same included (v0 looked at HT5, HT6 and HT6b only)
            trig = {(t, b) for h, b in (('HT5', 'plain-param'), ('HT6', 'plain-flop'), ('HT6b', 'plain-train'),
                                        ('same', 'plain-same'))
                    for t, (ci, v) in verdicts[(arch, h)].items() if v == 'WORKS'}
            print('Triggered (WORKS on seeds 0-9, any marked comparison): '
                  + ', '.join(f'{t}: loop - {b}' for t, b in sorted(trig)) + '. Other fresh comparisons are descriptive.')
            for t, b in sorted(trig):
                have = all(any(r['arm'] == x and r['task'] == t and r['seed'] == s for r in fr)
                           for x in ('loop', b) for s in L2.FRESH_SEEDS)
                print(f"- fresh-seed coverage, {t}: loop - {b}: {'complete, seeds 10-19' if have else 'MISSING'}")
            for b in ['plain-param', 'plain-flop', 'plain-train', 'plain-same']:
                if any(r['arm'] == b for r in fr):
                    verdicts[(arch, f'fresh {b}')] = s_hyp(arch, fr, f'fresh seeds 10-19: sc-loop - sc-{b}', 'loop', b,
                                                           tasks=sorted({r['task'] for r in fr}, key=L2.TASKS.index))
            print()
            for b in ['plain-param', 'plain-flop', 'plain-train', 'plain-same']:
                s_sensitivity(arch, fr, 'loop', b, f'fresh, loop - {b}', seeds=L2.FRESH_SEEDS)
            both = rs + fr
            print('\nPooled seeds 0-19 (descriptive only, tasks with fresh runs):\n')
            for b in ['plain-param', 'plain-flop', 'plain-train', 'plain-same']:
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
    ba = s_r1_flop_before_after()
    s_v1_flips()
    s_r1_exploratory_x()
    section('Verdict summary')
    for k, v in verdicts.items():
        print(f"- {k}: " + '; '.join(f'{t}: {ci["mean"]:+.2f} {w}' for t, (ci, w) in v.items()))
    print('- r1 B1 before (v0) / after (r1): ' + '; '.join(
        f"{a} {t} {ph} {lab}: {ci['mean']:+.2f} {w}" for (a, t, ph, lab), (ci, w) in ba.items()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
