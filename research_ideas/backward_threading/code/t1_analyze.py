"""T1 analysis: every number in RESULT_T1.md comes from this script (reads results/t1_*.jsonl only).
Usage: t1_analyze.py [--figures]
Prints markdown sections to stdout; writes results/t1_zs_table.csv, results/t1_full_table.csv,
results/t1_costs.csv and (with --figures) figures/t1_zs_drop.png + figures/t1_zs_drop.csv.

Symbols: acc = accuracy in [0, 1]; differences d are in accuracy points (100 x acc difference), paired per
seed (same task data, same base net, same fine-tuning stream). CI = 95% percentile bootstrap over seeds
(common.paired_ci, 10,000 resamples, seed 0). Marks (SPEC section 0): WORKS if mean >= +0.5 and CI
lower > 0; FAILS if CI upper < +0.5; UNCLEAR otherwise. Zero-shot drop = 100 x (base test acc - looped test
acc); a cell HURTS if mean drop >= 0.5 and the CI lower bound of the drop > 0.
"""
import collections
import csv
import math
import os
import warnings

import numpy as np

import tcommon as T
from tcommon import C
import t1_lib as L

warnings.filterwarnings('ignore')
ROOT = T.ROOT
ZERO_PATH_ARMS = {'lo-loop', 'ft-adapter', 'lo-adapter', 'ft-noloop', 'ft-deeper'}


def rows_of(name):
    """Rows of results/<name>.jsonl, de-duplicated on the run key (first row kept; duplicates counted)."""
    rows = L.read_rows(name)
    seen, out, dup = set(), [], 0
    for r in rows:
        if 'stage' in r:
            k = (r['stage'], r['arch'], r['task'], r['seed'], r['arm'], r['cfg'], r['lr'], r['steps'])
        elif name == 't1_zs':
            k = (r['arch'], r['task'], r['seed'], r['variant'], r.get('i'), r.get('j'), r['T'])
        else:
            k = (r.get('kind'), r.get('arch'), r.get('task'), r.get('seed'), r.get('lr'), r.get('steps'))
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        out.append(r)
    return out, len(rows), dup


def verdict(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return C.spearman(a, b)


def by_arm(rows, stage):
    """(arch, task, arm, seed) -> row for one stage."""
    out = {}
    for r in rows:
        if r['stage'] == stage and 'error' not in r:
            out[(r['arch'], r['task'], r['arm'], r['seed'])] = r
    return out


def compare(tab, arch, task, a, b, seeds):
    d, miss = [], 0
    for s in seeds:
        ra, rb = tab.get((arch, task, a, s)), tab.get((arch, task, b, s))
        if ra is None or rb is None:
            miss += 1
            continue
        d.append(100.0 * (ra['test'] - rb['test']))
    if not d:
        return None, miss
    return C.paired_ci(d), miss


def section(title):
    print(f'\n## {title}\n')


def main(argc: int, *argv: str) -> int:
    figures = '--figures' in argv
    base, n_base_raw, dup_base = rows_of('t1_base')
    zs, n_zs_raw, dup_zs = rows_of('t1_zs')
    st = {}
    for name in ('s1', 's2', 'final', 'full', 'fresh'):
        st[name] = rows_of(f't1_{name}')
    allrun = [r for name in st for r in st[name][0]]

    # ------------------------------------------------------------------ 1. records and code identities
    section('1. Records and code identities')
    for name, (rows, n_raw, dup) in [('t1_base', (base, n_base_raw, dup_base)), ('t1_zs', (zs, n_zs_raw, dup_zs))] + \
            [(f't1_{k}', v) for k, v in st.items()]:
        if n_raw == 0:
            print(f'- {name}.jsonl: no rows')
            continue
        codes = collections.Counter(r.get('code') for r in rows)
        errs = sum('error' in r for r in rows)
        print(f'- {name}.jsonl: {n_raw} rows ({dup} duplicate keys dropped), errors {errs}, code identities '
              + ', '.join(f'{c} x{n}' for c, n in codes.items()))

    # ------------------------------------------------------------------ 2. built-in checks
    section('2. Built-in checks')
    e = [r for r in base if r.get('kind') == 'final' and 'e6a_val' in r]
    ok = sum(r['val'] == r['e6a_val'] and r['test'] == r['e6a_test'] for r in e)
    print(f'- mlp64 bases (digits10, planted, global; seeds 0-9) reproduce E6a val and test exactly: {ok}/{len(e)}')
    fp = [r for r in allrun if 'error' not in r and (r['arm'] in ZERO_PATH_ARMS or
                                                     (r['arm'] == 'ft-loop' and r['variant'] != 'rep'))]
    bad = [r for r in fp if r['val0'] != r['base_val']]
    print(f'- Function preservation at step 0 (zero-path loops add/lin/mlp, adapters, deeper, noloop): '
          f'val0 == base val in {len(fp) - len(bad)}/{len(fp)} runs')
    for r in bad[:10]:
        print(f'  - mismatch: {r["stage"]} {r["arch"]} {r["task"]} s{r["seed"]} {r["arm"]} {r["cfg"]} '
              f'val0={r["val0"]} base={r["base_val"]}')
    # determinism: stage-2 (0.01, 2000) vs stage 1
    s1k = {(r['arch'], r['task'], r['seed'], r['arm'], r['cfg']): r['val'] for r in st['s1'][0] if 'error' not in r}
    same = [(s1k.get((r['arch'], r['task'], r['seed'], r['arm'], r['cfg'])), r['val']) for r in st['s2'][0]
            if (r['lr'], r['steps']) == L.S1_RECIPE and (r['arch'], r['task'], r['seed'], r['arm'], r['cfg']) in s1k]
    print(f'- Determinism: stage-2 runs at lr 0.01 / 2000 steps equal their stage-1 runs: '
          f'{sum(a == b for a, b in same)}/{len(same)}')
    fin = by_arm(st['final'][0], 'final')
    fullk = {(r['arch'], r['task'], r['arm'], r['cfg'], r['seed']): r['test'] for r in st['full'][0] if 'error' not in r}
    pairs_ = [(fullk.get((r['arch'], r['task'], r['arm'], r['cfg'], r['seed'])), r['test']) for r in fin.values()
              if (r['lr'], r['steps']) == L.S1_RECIPE and (r['arch'], r['task'], r['arm'], r['cfg'], r['seed']) in fullk]
    print(f'- Determinism: final runs whose pick is lr 0.01 / 2000 equal the same run in the full table: '
          f'{sum(a == b for a, b in pairs_)}/{len(pairs_)}')
    # matching of parameters and MACs for the picked configurations
    for (arch, task, arm, s), r in sorted(fin.items()):
        if arm != 'ft-loop' or s != 0:
            continue
        ad, dp = fin.get((arch, task, 'ft-adapter', 0)), fin.get((arch, task, 'ft-deeper', 0))
        msg = f'  - {arch} {task}: picked {r["cfg"]}: loop path params {r["path_params"]}, loop MACs {r["macs"]}'
        if ad:
            msg += f'; adapter params {ad["path_params"]} ({ad["kind"]})'
        if dp:
            msg += f'; deeper MACs {dp["macs"]} (match: {dp["macs"] == r["macs"]}), deeper extra params {dp["path_params"]}'
        print(msg)

    # ------------------------------------------------------------------ 3. picks
    section('3. Picks (tuning seeds 100-102, val only)')
    print('Base recipes (lr / steps):')
    for r in base:
        if r.get('kind') == 'pick':
            src = r.get('source', '')
            mv = f" mean val {r['mean_val']:.4f}" if 'mean_val' in r else ''
            print(f"- {r['arch']} {r['task']}: {r['lr']} / {r['steps']}{mv} ({src.split(',')[0]})")
    s1rows = st['s1'][0]
    s2rows = st['s2'][0]
    print('\nStage 1 (lr 0.01, 2000 steps) and stage 2 picks:')
    for arch in L.ARCHS:
        for task in L.TASKS:
            for arm, cf in (('ft-loop', L.ft_configs()), ('lo-loop', L.lo_configs()),
                            ('lo-adapter', L.lo_adapter_configs())):
                try:
                    cfg, mean = L.pick_config(s1rows, arch, task, arm, cf)
                except RuntimeError:
                    continue
                print(f'- {arch} {task} {arm}: stage 1 pick {L.cfg_key(cfg)} (mean val {mean:.4f})')
            for arm in L.FT_ARMS + L.LO_ARMS:
                try:
                    (lr, steps), mean, ckey = L.pick_recipe(s2rows, arch, task, arm)
                except RuntimeError:
                    continue
                print(f'  - {arm}: stage 2 pick lr {lr} / {steps} steps (mean val {mean:.4f})')
    # stage-1 ranking: the best few ft-loop configurations per task (mlp64), mean val
    print('\nStage 1, mlp64, ft-loop: the 5 best configurations by mean tuning val, and the base mean val:')
    for task in L.TASKS:
        g = collections.defaultdict(list)
        for r in s1rows:
            if r['arch'] == 'mlp64' and r['task'] == task and r['arm'] == 'ft-loop' and 'error' not in r:
                g[r['cfg']].append(r['val'])
        bv = np.mean([r['val'] for r in base if r.get('kind', '').startswith('tune') and r['arch'] == 'mlp64'
                      and r['task'] == task and (r['lr'], r['steps']) == L.base_recipes().get(('mlp64', task))])
        top = sorted(g.items(), key=lambda kv: -np.mean(kv[1]))[:5]
        print(f'- {task} (base {bv:.4f}): ' + '; '.join(f'{k.split("|kind")[0]} {np.mean(v):.4f}' for k, v in top))

    # ------------------------------------------------------------------ 4. primary hypotheses
    section('4. Fine-tuning comparisons (final seeds 0-9, test, accuracy points)')
    comps = [('HT2 (primary)', 'mlp64', 'ft-loop', 'ft-noloop'), ('HT3', 'mlp64', 'lo-loop', 'lo-adapter'),
             ('HT4', 'mlp64', 'ft-loop', 'ft-loop-random'),
             ('secondary', 'mlp64', 'ft-loop', 'ft-adapter'), ('secondary', 'mlp64', 'ft-loop', 'ft-deeper'),
             ('secondary HT2', 'mlp32', 'ft-loop', 'ft-noloop'), ('secondary HT2', 'res64', 'ft-loop', 'ft-noloop')]
    works, notes = [], []
    for label, arch, a, b in comps:
        print(f'\n{label}: {a} - {b}, {arch}\n')
        print('| task | mean [95% CI] wins/n | verdict | acc A | acc B | picked loop |')
        print('|---|---|---|---|---|---|')
        for task in L.TASKS:
            ci, miss = compare(fin, arch, task, a, b, L.FINAL)
            if ci is None:
                print(f'| {task} | not run | | | | |')
                continue
            v = verdict(ci)
            if v == 'WORKS':
                works.append((label, arch, task, a, b))
            ma = np.mean([fin[(arch, task, a, s)]['test'] for s in L.FINAL if (arch, task, a, s) in fin])
            mb = np.mean([fin[(arch, task, b, s)]['test'] for s in L.FINAL if (arch, task, b, s) in fin])
            pk = fin.get((arch, task, a, 0), {}).get('cfg', '').split('|kind')[0]
            print(f'| {task} | {fmt(ci)} | {v} | {ma:.4f} | {mb:.4f} | {pk} |' + (f' missing {miss}' if miss else ''))
            dv = [s for s in L.FINAL if fin.get((arch, task, a, s), {}).get('diverged')
                  or fin.get((arch, task, b, s), {}).get('diverged')]
            if dv:
                d2 = [100.0 * (fin[(arch, task, a, s)]['test'] - fin[(arch, task, b, s)]['test'])
                      for s in L.FINAL if s not in dv and (arch, task, a, s) in fin and (arch, task, b, s) in fin]
                notes.append(f'{label} {arch} {task}: seeds {dv} diverged (scored as chance per SPEC). Sensitivity only '
                             f'(not a verdict): without them, {fmt(C.paired_ci(d2))}')
    for n_ in notes:
        print('- ' + n_)
    print('\nComparisons marked WORKS on final seeds:', works if works else 'none')
    fr = by_arm(st['fresh'][0], 'fresh')
    if fr:
        print('\nFresh seeds 10-19 (rerun of WORKS comparisons):\n')
        print('| comparison | task | final seeds 0-9 | fresh seeds 10-19 | verdict (fresh) |')
        print('|---|---|---|---|---|')
        for label, arch, a, b in comps:
            for task in L.TASKS:
                ci2, _ = compare(fr, arch, task, a, b, L.FRESH)
                if ci2 is None:
                    continue
                ci1, _ = compare(fin, arch, task, a, b, L.FINAL)
                print(f'| {label} {arch} {a} - {b} | {task} | {fmt(ci1)} {verdict(ci1)} | {fmt(ci2)} | {verdict(ci2)} |')

    # ------------------------------------------------------------------ 5. HT1 zero-shot
    section('5. HT1: zero-shot loops on trained bases (final seeds 0-9, test)')
    basez = {(r['arch'], r['task'], r['seed']): r for r in zs if r['variant'] == 'none'}
    cells = collections.defaultdict(dict)   # (arch, task, variant, i, j, T) -> seed -> (drop, ratio, finite)
    for r in zs:
        if r['variant'] == 'none' or 'error' in r:
            continue
        b = basez.get((r['arch'], r['task'], r['seed']))
        if b is None:
            continue
        cells[(r['arch'], r['task'], r['variant'], r['i'], r['j'], r['T'])][r['seed']] = (
            100.0 * (b['base_test'] - r['test']), r['ratio'], r['finite_test'])
    zs_csv = []
    for k, v in sorted(cells.items(), key=lambda kv: str(kv[0])):
        dr = [v[s][0] for s in sorted(v)]
        ci = C.paired_ci(dr)
        zs_csv.append(dict(arch=k[0], task=k[1], variant=k[2], i=k[3], j=k[4], T=k[5], n=len(dr),
                           mean_drop=ci['mean'], lo=ci['lo'], hi=ci['hi'], hurts=int(ci['mean'] >= 0.5 and ci['lo'] > 0),
                           mean_ratio=float(np.mean([v[s][1] for s in v])),
                           nonfinite=sum(not v[s][2] for s in v)))
    with open(os.path.join(T.RESULTS, 't1_zs_table.csv'), 'w', newline='') as f:
        if zs_csv:
            w = csv.DictWriter(f, fieldnames=list(zs_csv[0]))
            w.writeheader()
            w.writerows(zs_csv)
    zt = {(c['arch'], c['task'], c['variant'], c['i'], c['j'], c['T']): c for c in zs_csv}
    for arch in L.ARCHS:
        if not any(k[0] == arch for k in zt):
            continue
        print(f'\n{arch}: rep and add (alpha = 1), 6 pairs x T in {{2, 3, 4, 8}} = 48 cells per task\n')
        print('| task | cells that HURT | (a) >= 90%? | mean drop (pts) all cells | (pair, variant) cells with '
              'Spearman(T, drop) > 0 | (b) most? | Spearman(ratio, drop), T=2, per-seed pooled (n) | (c) > 0.5? | '
              'same on cell means (n) |')
        print('|---|---|---|---|---|---|---|---|---|')
        for task in L.TASKS:
            cc = [c for k, c in zt.items() if k[0] == arch and k[1] == task and k[2] in ('rep', 'add')]
            if not cc:
                continue
            nh = sum(c['hurts'] for c in cc)
            md = np.mean([c['mean_drop'] for c in cc])
            npos, ncell = 0, 0
            for v in ('rep', 'add'):
                for (i, j) in L.pairs(v):
                    ts = [2, 3, 4, 8]
                    ds = [zt[(arch, task, v, i, j, t)]['mean_drop'] for t in ts if (arch, task, v, i, j, t) in zt]
                    if len(ds) == 4:
                        ncell += 1
                        npos += int(spearman(ts, ds) > 0)
            xs, ys = [], []
            for v in ('rep', 'add'):
                for (i, j) in L.pairs(v):
                    for s, (d, rt, _) in cells.get((arch, task, v, i, j, 2), {}).items():
                        xs.append(rt if math.isfinite(rt) else 1e30)
                        ys.append(d)
            rho = spearman(xs, ys)
            cm = [(zt[(arch, task, v, i, j, 2)]['mean_ratio'], zt[(arch, task, v, i, j, 2)]['mean_drop'])
                  for v in ('rep', 'add') for (i, j) in L.pairs(v) if (arch, task, v, i, j, 2) in zt]
            rho_c = spearman([min(a, 1e30) for a, _ in cm], [b for _, b in cm])
            yn = lambda c: 'yes' if c else 'no'
            print(f'| {task} | {nh}/{len(cc)} ({100 * nh / len(cc):.0f}%) | {yn(nh / len(cc) >= 0.9)} | {md:.1f} | '
                  f'{npos}/{ncell} | {yn(npos > ncell / 2)} | {rho:+.2f} ({len(xs)}) | {yn(rho > 0.5)} | '
                  f'{rho_c:+.2f} ({len(cm)}) |')
        # lin / mlp random paths (descriptive)
        print(f'\n{arch}: lin and mlp with a random frozen path, 10 pairs x T in {{2, 3}} = 40 cells per task (descriptive)\n')
        print('| task | cells that HURT | mean drop (pts) | cells with non-finite outputs in any seed |')
        print('|---|---|---|---|')
        for task in L.TASKS:
            cc = [c for k, c in zt.items() if k[0] == arch and k[1] == task and k[2] in ('lin', 'mlp')]
            if cc:
                print(f'| {task} | {sum(c["hurts"] for c in cc)}/{len(cc)} | {np.mean([c["mean_drop"] for c in cc]):.1f} | '
                      f'{sum(c["nonfinite"] > 0 for c in cc)} |')
        print(f'\n{arch}: mean zero-shot drop (pts) by variant and T, averaged over pairs and seeds\n')
        print('| task | ' + ' | '.join(f'{v} T={t}' for v, t in [('rep', 2), ('rep', 3), ('rep', 4), ('rep', 8),
                                                                  ('add', 2), ('add', 3), ('add', 4), ('add', 8),
                                                                  ('lin', 2), ('lin', 3), ('mlp', 2), ('mlp', 3)]) + ' |')
        print('|---|' + '---|' * 12)
        for task in L.TASKS:
            vals = []
            for v, t in [('rep', 2), ('rep', 3), ('rep', 4), ('rep', 8), ('add', 2), ('add', 3), ('add', 4), ('add', 8),
                         ('lin', 2), ('lin', 3), ('mlp', 2), ('mlp', 3)]:
                cc = [c['mean_drop'] for k, c in zt.items() if k[:3] == (arch, task, v) and k[5] == t]
                vals.append(f'{np.mean(cc):.1f}' if cc else '-')
            print(f'| {task} | ' + ' | '.join(vals) + ' |')
    # res64 vs mlp64
    if any(k[0] == 'res64' for k in zt):
        print('\nHT1 mechanism: is res64 hurt less than mlp64 at the same (variant, pair, T)? d = drop(mlp64) - '
              'drop(res64), paired over seeds; 48 rep/add cells per task\n')
        print('| task | res64 hurt less (CI lower > 0) | res64 hurt more (CI upper < 0) | unclear | mean d over cells (pts) |')
        print('|---|---|---|---|---|')
        for task in L.TASKS:
            less = more = unc = 0
            ds = []
            for v in ('rep', 'add'):
                for (i, j) in L.pairs(v):
                    for t in (2, 3, 4, 8):
                        a = cells.get(('mlp64', task, v, i, j, t), {})
                        b = cells.get(('res64', task, v, i, j, t), {})
                        d = [a[s][0] - b[s][0] for s in L.FINAL if s in a and s in b]
                        if not d:
                            continue
                        ci = C.paired_ci(d)
                        ds.append(ci['mean'])
                        if ci['lo'] > 0:
                            less += 1
                        elif ci['hi'] < 0:
                            more += 1
                        else:
                            unc += 1
            if ds:
                print(f'| {task} | {less} | {more} | {unc} | {np.mean(ds):+.1f} |')
    if figures and zt:
        fig_zs(zt, cells)

    # ------------------------------------------------------------------ 6. full 64-configuration table
    full = st['full'][0]
    if full:
        section('6. Secondary (descriptive): all 64 ft-loop configurations on final seeds, lr 0.01 / 2000 steps')
        ref = {(r['task'], r['seed']): r['test'] for r in full if r['arm'] == 'ft-noloop' and 'error' not in r}
        g = collections.defaultdict(dict)
        for r in full:
            if r['arm'] == 'ft-loop' and 'error' not in r:
                g[(r['task'], r['cfg'])][r['seed']] = r
        out = []
        for (task, cfg), sr in sorted(g.items()):
            d = [100.0 * (sr[s]['test'] - ref[(task, s)]) for s in sorted(sr) if (task, s) in ref]
            ci = C.paired_ci(d) if d else None
            out.append(dict(task=task, cfg=cfg.split('|kind')[0], n=len(sr),
                            mean_test=float(np.mean([x['test'] for x in sr.values()])),
                            mean_val=float(np.mean([x['val'] for x in sr.values()])),
                            d_vs_noloop=ci['mean'] if ci else None, lo=ci['lo'] if ci else None,
                            hi=ci['hi'] if ci else None, wins=ci['wins'] if ci else None,
                            diverged=sum(x['diverged'] for x in sr.values()),
                            macs=list(sr.values())[0]['macs'], params=list(sr.values())[0]['params']))
        with open(os.path.join(T.RESULTS, 't1_full_table.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print('d = ft-loop - ft-noloop (both at lr 0.01 / 2000 steps), test, points. Full table: results/t1_full_table.csv\n')
        print('| task | configs | ft-noloop mean test | CI lower > 0 | CI upper < 0 | best config d [CI] | worst config d [CI] | runs diverged |')
        print('|---|---|---|---|---|---|---|---|')
        for task in L.TASKS:
            oo = [o for o in out if o['task'] == task and o['d_vs_noloop'] is not None]
            if not oo:
                continue
            best = max(oo, key=lambda o: o['d_vs_noloop'])
            worst = min(oo, key=lambda o: o['d_vs_noloop'])
            nl = np.mean([v for (t, s), v in ref.items() if t == task])
            print(f'| {task} | {len(oo)} | {nl:.4f} | {sum(o["lo"] > 0 for o in oo)} | {sum(o["hi"] < 0 for o in oo)} | '
                  f'{best["cfg"]} {best["d_vs_noloop"]:+.2f} [{best["lo"]:+.2f}, {best["hi"]:+.2f}] | '
                  f'{worst["cfg"]} {worst["d_vs_noloop"]:+.2f} [{worst["lo"]:+.2f}, {worst["hi"]:+.2f}] | '
                  f'{sum(o["diverged"] for o in oo)} |')
        print('\nMean d by variant (averaged over pairs and T), points:\n')
        print('| task | rep | add | lin | mlp |')
        print('|---|---|---|---|---|')
        for task in L.TASKS:
            vals = []
            for v in ('rep', 'add', 'lin', 'mlp'):
                oo = [o['d_vs_noloop'] for o in out if o['task'] == task and o['cfg'].startswith(f'variant={v}|')
                      and o['d_vs_noloop'] is not None]
                vals.append(f'{np.mean(oo):+.2f}' if oo else '-')
            print(f'| {task} | ' + ' | '.join(vals) + ' |')

    # ------------------------------------------------------------------ 7. costs
    section('7. Parameters, inference MACs per example, training MACs (picked configurations, final runs)')
    print('Training MACs = 3 x MACs x 64 x steps of the fine-tuning (the base net\'s own training is not included).\n')
    print('| arch | task | arm | configuration | params | trainable | new params | MACs/example | MACs vs base | lr / steps | training MACs |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    cost_rows = []
    for arch in L.ARCHS:
        for task in L.TASKS:
            b0 = fin.get((arch, task, 'ft-noloop', 0))
            for arm in L.FT_ARMS + L.LO_ARMS:
                r = fin.get((arch, task, arm, 0))
                if r is None:
                    continue
                rel = f"{r['macs'] / b0['macs']:.2f}x" if b0 else '-'
                cfg = r['cfg'].replace('|', ' ').replace('=None', '').replace('variant', 'v')
                cfg = ' '.join(x for x in cfg.split() if '=' in x)
                print(f"| {arch} | {task} | {arm} | {cfg} | {r['params']} | {r['trainable']} | {r['path_params']} | "
                      f"{r['macs']} | {rel} | {r['lr']} / {r['steps']} | {r['train_macs']:.3g} |")
                cost_rows.append(dict(arch=arch, task=task, arm=arm, cfg=r['cfg'], params=r['params'],
                                      trainable=r['trainable'], new_params=r['path_params'], macs=r['macs'],
                                      lr=r['lr'], steps=r['steps'], train_macs=r['train_macs']))
    if cost_rows:
        with open(os.path.join(T.RESULTS, 't1_costs.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cost_rows[0]))
            w.writeheader()
            w.writerows(cost_rows)
    print('\nBase nets (plain, final seeds): params and MACs per example, training MACs of the base recipe, '
          'mean val and test acc over seeds 0-9:')
    seen = set()
    for r in base:
        if r.get('kind') == 'final' and (r['arch'], r['task']) not in seen:
            seen.add((r['arch'], r['task']))
            bb = [x for x in base if x.get('kind') == 'final' and x['arch'] == r['arch'] and x['task'] == r['task']]
            print(f"- {r['arch']} {r['task']}: params {r['params']}, MACs {r['macs']}, recipe {r['lr']} / {r['steps']}, "
                  f"training MACs {r['train_macs']:.3g}, val {np.mean([x['val'] for x in bb]):.4f}, "
                  f"test {np.mean([x['test'] for x in bb]):.4f} (n = {len(bb)})")
    print('\nZero-shot loops: MACs per example = base + (T - 1) x (block + path); parameters = base (+1 for add, '
          '+ path for lin / mlp). Per-configuration values: results/t1_zs.jsonl (fields params, macs). Ranges:')
    rg = collections.defaultdict(list)
    for r in zs:
        if r['variant'] != 'none' and 'error' not in r and r['seed'] == 0:
            rg[(r['arch'], r['task'], r['variant'])].append((r['params'], r['macs']))
    for (arch, task, v), xs in sorted(rg.items()):
        if task in ('planted', 'digits10'):
            print(f"- {arch} {task} {v}: params {min(p for p, _ in xs)}-{max(p for p, _ in xs)}, "
                  f"MACs {min(m for _, m in xs)}-{max(m for _, m in xs)}")
    print('\nSelection compute: total training MACs spent on the tuning seeds (stage 1 + stage 2), per arm '
          '(the loop arms searched their configurations in stage 1; ft controls only had the stage-2 grid):\n')
    print('| arch | arm | runs | training MACs (sum) |')
    print('|---|---|---|---|')
    tot = collections.defaultdict(lambda: [0, 0.0])
    for name in ('s1', 's2'):
        for r in st[name][0]:
            if 'error' not in r:
                tot[(r['arch'], r['arm'])][0] += 1
                tot[(r['arch'], r['arm'])][1] += r['train_macs']
    for (arch, arm), (n, m) in sorted(tot.items()):
        print(f'| {arch} | {arm} | {n} | {m:.3g} |')

    # ------------------------------------------------------------------ 8. divergences and failures
    section('8. Divergences and failures')
    print('| stage | arch | arm | runs | diverged | non-finite val predictions (scored as chance) | errors |')
    print('|---|---|---|---|---|---|---|')
    for name, (rows, _, _) in st.items():
        g = collections.defaultdict(list)
        for r in rows:
            g[(r['arch'], r['arm'])].append(r)
        for (arch, arm), rr in sorted(g.items()):
            print(f"| {name} | {arch} | {arm} | {len(rr)} | {sum(bool(r.get('diverged')) for r in rr)} | "
                  f"{sum(r.get('finite_val') is False for r in rr)} | {sum('error' in r for r in rr)} |")
    print('\nDiverged runs by configuration (count over seeds):')
    g = collections.Counter((name, r['arch'], r['task'], r['arm'], r['cfg'].split('|kind')[0])
                            for name, (rows, _, _) in st.items() for r in rows if r.get('diverged'))
    for k, n in sorted(g.items()):
        print(f'- {k[0]} {k[1]} {k[2]} {k[3]} {k[4]}: {n}')
    nz = [r for r in zs if r['variant'] != 'none']
    print(f"\nZero-shot: {len(nz)} evaluations, non-finite test outputs (scored as chance) in "
          f"{sum(r.get('finite_test') is False for r in nz)}, errors {sum('error' in r for r in nz)}; by variant and T:")
    exc = collections.Counter()
    for r in nz:
        exc[(r['arch'], r['task'])] += r.get('ratio_n_zero', 0)
    print('Fixed-point ratio: input evaluations excluded because |z_1| = 0 (each row uses all test inputs): '
          + ', '.join(f'{a} {t} {n}' for (a, t), n in sorted(exc.items()) if n) + f'; all others 0; rows with a '
          f"non-finite ratio: {sum(r.get('ratio_finite') is False for r in nz)}")
    g = collections.Counter((r['arch'], r['variant'], r['T']) for r in nz if r.get('finite_test') is False)
    for k, n in sorted(g.items()):
        print(f'- {k[0]} {k[1]} T={k[2]}: {n}')
    runs = {}   # one base training run per (kind, arch, task, seed, lr); the 2000-step row is a snapshot of it
    for r in base:
        if r.get('kind') in ('tune', 'tune-e6a', 'final', 'fresh'):
            k = (r['kind'], r['arch'], r['task'], r['seed'], r['lr'])
            runs[k] = runs.get(k, False) or bool(r.get('diverged'))
    bd = [k for k, v in runs.items() if v]
    print(f'\nBase training runs diverged: {len(bd)} of {len(runs)}'
          + (': ' + ', '.join(f"{k[0]} {k[1]} {k[2]} s{k[3]} lr {k[4]}" for k in bd) if bd else ''))
    return 0


def fig_zs(zt, cells):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    data = []
    colors = {'planted': '#1f77b4', 'global': '#ff7f0e', 'digits2': '#2ca02c', 'digits10': '#d62728'}
    for task in L.TASKS:
        for v, ls in (('rep', '-'), ('add', '--')):
            ys = []
            for t in (2, 3, 4, 8):
                cc = [c['mean_drop'] for k, c in zt.items() if k[:3] == ('mlp64', task, v) and k[5] == t]
                ys.append(float(np.mean(cc)) if cc else float('nan'))
                data.append(dict(panel='drop_vs_T', task=task, variant=v, T=t, ratio='', mean_drop=ys[-1]))
            ax[0].plot([2, 3, 4, 8], ys, ls, marker='o', color=colors[task], label=f'{task} {v}')
        for v, mk in (('rep', 'o'), ('add', 's')):
            xs, ys = [], []
            for (i, j) in L.pairs(v):
                c = zt.get(('mlp64', task, v, i, j, 2))
                if c:
                    xs.append(c['mean_ratio'])
                    ys.append(c['mean_drop'])
                    data.append(dict(panel='drop_vs_ratio_T2', task=task, variant=f'{v} ({i},{j})', T=2,
                                     ratio=c['mean_ratio'], mean_drop=c['mean_drop']))
            ax[1].scatter(xs, ys, marker=mk, color=colors[task], label=f'{task} {v}')
    ax[0].set_xlabel('T (passes)')
    ax[0].set_ylabel('mean test drop (accuracy points)')
    ax[0].set_title('mlp64 zero-shot: drop vs T (mean over 6 pairs, 10 seeds)')
    ax[0].legend(fontsize=6, ncol=2, loc='center right')
    ax[1].set_xscale('log')
    ax[1].set_xlabel('fixed-point ratio |z2 - z1| / |z1| (mean over test inputs and seeds)')
    ax[1].set_ylabel('mean test drop at T = 2 (points)')
    ax[1].set_title('mlp64 zero-shot: drop vs ratio, per pair')
    ax[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'figures', 't1_zs_drop.png'), dpi=120)
    with open(os.path.join(ROOT, 'figures', 't1_zs_drop.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
