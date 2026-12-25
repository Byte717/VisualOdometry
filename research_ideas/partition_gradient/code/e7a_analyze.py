"""E7a analysis: every number in RESULT_E7a.md comes from this script (reads results/e7a_runs_*.jsonl).

Usage: e7a_analyze.py [--fig]
  --fig also writes figures/e7a_adv_vs_R.png and its data figures/e7a_adv_vs_R.csv.
Adv = 100 x (test acc of seed+kfac-dW greedy - test acc of kfac-W greedy) at rho = 0.1 (accuracy points).
"""
import csv
import glob
import json
import os
import warnings

import numpy as np

import common as C
from e7a_sweep import configs

TASKS = ['digits10', 'planted', 'global']
ORDER = ['steps0.25', 'recipe', 'steps4', 'steps8', 'lr0.01', 'lr0.03', 'lr0.1', 'lr0.3',
         'wd0.001', 'wd0.01', 'wd0.03', 'w32', 'w128', 'w256']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def load():
    rows, files = [], sorted(glob.glob(os.path.join(ROOT, 'results', 'e7a_runs_*.jsonl')))
    for p in files:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows, files


def main(argc: int, *argv: str) -> int:
    rows, files = load()
    print('files:', [os.path.basename(p) for p in files])
    print('codes:', sorted({r['code'] for r in rows}))
    nets = [r for r in rows if r['kind'] == 'net']
    errs = [r for r in nets if 'error' in r]
    keys = [(r['task'], r['cfg'], r['seed']) for r in nets if 'error' not in r]
    assert len(keys) == len(set(keys)), 'duplicate net rows'
    net = {(r['task'], r['cfg'], r['seed']): r for r in nets if 'error' not in r}
    comp = {}
    for r in rows:
        if r['kind'] == 'comp':
            k = (r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc'])
            assert k not in comp, k
            comp[k] = r
    print(f'nets: {len(net)}  errors: {len(errs)}  compression rows: {len(comp)}')
    leftover = [r['leftover'] for r in comp.values()]
    print(f'stored <= budget in every comp row: {all(r["stored"] <= r["budget"] for r in comp.values())}; '
          f'leftover values: max {max(leftover)}, mean {np.mean(leftover):.2f}')

    # ------------------------------------------------------------------ built-in reproduction check
    print('\n## Reproduction check (recipe config, wd 0, width 64) against E6c / E6d rows')
    e6c = C.read_jsonl('e6c_kfac')
    e6d = C.read_jsonl('e6d_alloc')
    e6a = C.read_jsonl('e6_lead_a')
    checks = {}

    def tick(name, ok):
        a, b = checks.get(name, (0, 0))
        checks[name] = (a + int(ok), b + 1)
    amap = {'svd': 'svd-W', 'kfac': 'kfac-W', 'seed+kfac-dW': 'seed+kfac-dW'}
    lr_diff = []
    for t in TASKS:
        for s in range(10):
            n = net[(t, 'recipe', s)]
            full = [x for x in e6c if x['kind'] == 'full' and x['task'] == t and x['seed'] == s][0]
            tick('full test (seeds 0-2)' if s < 3 else 'full test (seeds 3-9)', n['test'] == full['test'])
            for x in e6c:
                if x['kind'] == 'compressed' and x['task'] == t and x['seed'] == s and x['arm'] in amap:
                    ok = comp[(t, 'recipe', s, x['rho'], amap[x['arm']], 'uniform')]['test'] == x['test']
                    if x['arm'] == 'seed+kfac-dW' and x['rho'] == 0.1:
                        tick('seed+kfac-dW uniform rho 0.1 (seeds 0-2)' if s < 3 else
                             'seed+kfac-dW uniform rho 0.1 (seeds 3-9)', ok)
                    else:
                        tick(f'E6c {x["arm"]} uniform, other rho/arm cells', ok)
            for x in e6d:
                if x['task'] == t and x['seed'] == s and x['arm'] == 'kfac-greedy':
                    c = comp[(t, 'recipe', s, x['rho'], 'seed+kfac-dW', 'greedy')]
                    tick(f'E6d kfac-greedy rho {x["rho"]} test', c['test'] == x['test'])
                    tick(f'E6d kfac-greedy rho {x["rho"]} ranks and budget',
                         c['ranks'] == x['ranks'] and c['budget'] == x['budget'])
            for x in e6a:
                if x.get('kind') == 'compressed' and x['task'] == t and x['seed'] == s and x['arm'] == 'seed+lr-dW' \
                        and x['rho'] in (0.05, 0.1, 0.2):
                    c = comp[(t, 'recipe', s, x['rho'], 'seed+svd-dW', 'uniform')]
                    tick('E6a seed+lr-dW (fp32) vs seed+svd-dW (fp64)', c['test'] == x['test'])
                    lr_diff.append(abs(c['test'] - x['test']))
    for k, (a, b) in checks.items():
        print(f'- {k}: {a}/{b} equal')
    print(f'- E6a seed+lr-dW max |test diff| {max(lr_diff):.6f}')

    # ------------------------------------------------------------------ per-configuration table
    def adv_pairs(t, cid, rho=0.1, alloc='greedy', a='seed+kfac-dW', b='kfac-W'):
        d = []
        for s in range(10):
            ka, kb = (t, cid, s, rho, a, alloc), (t, cid, s, rho, b, alloc)
            if ka in comp and kb in comp:
                d.append(100 * (comp[ka]['test'] - comp[kb]['test']))
        return d

    def rel_erank(n, key):
        return float(np.mean([l[key] / min(l['shape']) for l in n['layers']]))

    pts = {t: [] for t in TASKS}
    print('\n## Per configuration (final seeds 0-9; Adv = seed+kfac-dW greedy - kfac-W greedy at rho 0.1, test, '
          'points)')
    print('| task | config | sweeps | lr | steps | wd | width | nets ok / diverged | full test | R | '
          'mean rel |dW|/|W0| | mean erank90(dW)/min(m,n) | mean erank90(W)/min(m,n) | headroom: full - kfac-W greedy '
          '(rho 0.1) | Adv mean [CI] wins/n | mark |')
    print('|' + '---|' * 16)
    for t in TASKS:
        cf = configs(t)
        for cid in ORDER:
            if cid not in cf:
                continue
            ns = [net[(t, cid, s)] for s in range(10) if (t, cid, s) in net]
            ok = [n for n in ns if not n['diverged']]
            div = len(ns) - len(ok)
            c = cf[cid]
            if not ok:
                print(f'| {t} | {cid} | {",".join(c["sweeps"])} | {c["lr"]:g} | {c["steps"]} | {c["wd"]:g} | '
                      f'{c["width"]} | 0 / {div} | {np.mean([n["test"] for n in ns]):.3f} | - | - | - | - | - | '
                      f'no non-diverged net | - |')
                continue
            d = adv_pairs(t, cid)
            ci = C.paired_ci(d)
            R = float(np.mean([n['R'] for n in ok]))
            rel = float(np.mean([np.mean([l['rel_dW'] for l in n['layers']]) for n in ok]))
            ed = float(np.mean([rel_erank(n, 'erank_dW') for n in ok]))
            ew = float(np.mean([rel_erank(n, 'erank_W') for n in ok]))
            te = float(np.mean([n['test'] for n in ok]))
            head = 100 * float(np.mean([n['test'] - comp[(t, cid, n['seed'], 0.1, 'kfac-W', 'greedy')]['test']
                                        for n in ok]))
            pts[t].append(dict(cfg=cid, sweeps=c['sweeps'], R=R, adv=ci['mean'], erank_dW=ed, erank_W=ew,
                               full=te, n=len(ok), div=div))
            print(f'| {t} | {cid} | {",".join(c["sweeps"])} | {c["lr"]:g} | {c["steps"]} | {c["wd"]:g} | '
                  f'{c["width"]} | {len(ok)} / {div} | {te:.3f} | {R:.3g} | {rel:.3g} | {ed:.3f} | {ew:.3f} | '
                  f'{head:+.1f} | {fmt(ci)} | {mark(ci)} |')

    print('\nSecondary: mean over layers and non-diverged seeds of the stable rank |M|_F^2 / sigma_max^2 divided by '
          'min(m, n), and of the 90%-energy rank of the whitened matrices B W A and B dW A divided by min(m, n)')
    print('| task | config | srank(W) | srank(dW) | erank90(BWA) | erank90(B dW A) |')
    print('|---|---|---|---|---|---|')
    for t in TASKS:
        for p in pts[t]:
            ok = [net[(t, p['cfg'], s)] for s in range(10) if (t, p['cfg'], s) in net
                  and not net[(t, p['cfg'], s)]['diverged']]
            v = [float(np.mean([rel_erank(n, k) for n in ok])) for k in ('srank_W', 'srank_dW', 'erank_kW', 'erank_kdW')]
            print(f'| {t} | {p["cfg"]} | ' + ' | '.join(f'{x:.3f}' for x in v) + ' |')

    # ------------------------------------------------------------------ HA1
    print('\n## HA1 (primary): Spearman(Adv, R) over configurations, one point per configuration (mean over seeds)')
    print('| task | configurations | Spearman(Adv, R) | <= -0.5 | > 0 |')
    print('|---|---|---|---|---|')
    sup = con = 0
    rhos_ha1 = {}
    for t in TASKS:
        rs = C.spearman([p['adv'] for p in pts[t]], [p['R'] for p in pts[t]])
        rhos_ha1[t] = rs
        sup += rs <= -0.5
        con += rs > 0
        print(f'| {t} | {len(pts[t])} | {rs:+.3f} | {"yes" if rs <= -0.5 else "no"} | {"yes" if rs > 0 else "no"} |')
    verdict = 'supported' if sup >= 2 else ('contradicted' if con >= 2 else 'unclear')
    print(f'HA1 verdict: {verdict} (tasks with <= -0.5: {sup}; tasks with > 0: {con})')

    # seed bootstrap of the Spearman (secondary: how stable the per-task coefficient is)
    print('\nSecondary: seed bootstrap of Spearman(Adv, R) (seeds resampled jointly across configs, 2000 draws)')
    rng = np.random.default_rng(0)
    for t in TASKS:
        cids = [p['cfg'] for p in pts[t]]
        A = np.full((len(cids), 10), np.nan)
        Rm = np.full((len(cids), 10), np.nan)
        for i, cid in enumerate(cids):
            for s in range(10):
                n = net.get((t, cid, s))
                ka, kb = (t, cid, s, 0.1, 'seed+kfac-dW', 'greedy'), (t, cid, s, 0.1, 'kfac-W', 'greedy')
                if n is not None and not n['diverged'] and ka in comp:
                    A[i, s] = 100 * (comp[ka]['test'] - comp[kb]['test'])
                    Rm[i, s] = n['R']
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, 10, 10)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # a config whose drawn seeds all diverged
                a, r = np.nanmean(A[:, idx], 1), np.nanmean(Rm[:, idx], 1)
            ok = np.isfinite(a) & np.isfinite(r)
            bs.append(C.spearman(a[ok], r[ok]))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f'- {t}: {rhos_ha1[t]:+.3f}, bootstrap 95% interval [{lo:+.3f}, {hi:+.3f}], '
              f'share of draws <= -0.5: {np.mean(np.array(bs) <= -0.5):.2f}')

    # post-hoc sensitivity (NOT pre-registered): collapsed nets and robust R
    print('\nPost-hoc sensitivity (not pre-registered; the HA1 verdict above stands): '
          '(a) also leave out collapsed nets (finite weights but full test accuracy < chance + 0.10, i.e. < 0.2 on '
          'digits10, < 0.6 on planted/global); (b) median R per configuration instead of the mean')
    print('| task | (a) configurations left | (a) Spearman(Adv, R) | (b) Spearman(Adv, median R) | '
          '(c) as (a) for the uniform-allocation kfac Adv |')
    print('|---|---|---|---|---|')
    for t in TASKS:
        chance = 0.1 if t == 'digits10' else 0.5
        A, Rs, Rmed, Au = [], [], [], []
        for p in pts[t]:
            ok = [net[(t, p['cfg'], s)] for s in range(10) if (t, p['cfg'], s) in net
                  and not net[(t, p['cfg'], s)]['diverged']]
            Rmed.append(float(np.median([n['R'] for n in ok])))
            keep = [n for n in ok if n['test'] >= chance + 0.10]
            if keep:
                A.append(np.mean([100 * (comp[(t, p['cfg'], n['seed'], 0.1, 'seed+kfac-dW', 'greedy')]['test']
                                         - comp[(t, p['cfg'], n['seed'], 0.1, 'kfac-W', 'greedy')]['test'])
                                  for n in keep]))
                Rs.append(np.mean([n['R'] for n in keep]))
                Au.append(np.mean([100 * (comp[(t, p['cfg'], n['seed'], 0.1, 'seed+kfac-dW', 'uniform')]['test']
                                          - comp[(t, p['cfg'], n['seed'], 0.1, 'kfac-W', 'uniform')]['test'])
                                   for n in keep]))
        print(f'| {t} | {len(A)} | {C.spearman(A, Rs):+.3f} | '
              f'{C.spearman([p["adv"] for p in pts[t]], Rmed):+.3f} | {C.spearman(Au, Rs):+.3f} |')

    # ------------------------------------------------------------------ HA2, HA3
    maxR = {}
    for name, cid, pred in [('HA2 (steps x 8)', 'steps8', 'none'), ('HA3 (weight decay 3e-2)', 'wd0.03', 'FAILS')]:
        print(f'\n## {name}: Adv per task (prediction: {pred})')
        print('| task | full test | R | seed+kfac-dW greedy | kfac-W greedy | Adv mean [CI] wins/n | mark |')
        print('|---|---|---|---|---|---|---|')
        for t in TASKS:
            d = adv_pairs(t, cid)
            if not d:
                print(f'| {t} | - | - | - | - | no non-diverged pair | - |')
                continue
            ci = C.paired_ci(d)
            ok = [net[(t, cid, s)] for s in range(10) if (t, cid, s) in net and not net[(t, cid, s)]['diverged']]
            a = np.mean([comp[(t, cid, n['seed'], 0.1, 'seed+kfac-dW', 'greedy')]['test'] for n in ok])
            b = np.mean([comp[(t, cid, n['seed'], 0.1, 'kfac-W', 'greedy')]['test'] for n in ok])
            print(f'| {t} | {np.mean([n["test"] for n in ok]):.3f} | {np.mean([n["R"] for n in ok]):.3g} | {a:.3f} | '
                  f'{b:.3f} | {fmt(ci)} | {mark(ci)} |')
            maxR[(t, cid)] = max(n['R'] for n in ok)
        print('max R over seeds: ' + ', '.join(f'{t} {maxR[(t, cid)]:.2g}' for t in TASKS if (t, cid) in maxR))

    # ------------------------------------------------------------------ secondary: all arms per config
    arms = [('svd-W', 'uniform'), ('seed+svd-dW', 'uniform'), ('kfac-W', 'uniform'), ('seed+kfac-dW', 'uniform'),
            ('kfac-W', 'greedy'), ('seed+kfac-dW', 'greedy')]
    print('\n## Secondary: mean test accuracy of every arm (non-diverged nets)')
    print('| task | config | rho | ' + ' | '.join(f'{a} {al}' for a, al in arms) + ' |')
    print('|' + '---|' * (3 + len(arms)))
    for t in TASKS:
        for p in pts[t]:
            for rho in (0.05, 0.1, 0.2):
                vals = []
                for a, al in arms:
                    v = [comp[(t, p['cfg'], s, rho, a, al)]['test'] for s in range(10)
                         if (t, p['cfg'], s, rho, a, al) in comp]
                    vals.append(f'{np.mean(v):.3f}')
                print(f'| {t} | {p["cfg"]} | {rho} | ' + ' | '.join(vals) + ' |')

    print('\n## Secondary: Adv at rho 0.05 and 0.2 (greedy), and the uniform-allocation Advs at rho 0.1')
    print('| task | config | Adv greedy rho 0.05 | Adv greedy rho 0.2 | seed+kfac-dW - kfac-W uniform rho 0.1 | '
          'seed+svd-dW - svd-W uniform rho 0.1 |')
    print('|---|---|---|---|---|---|')
    sec = {t: {'g05': [], 'g2': [], 'ku': [], 'su': []} for t in TASKS}
    for t in TASKS:
        for p in pts[t]:
            c1 = C.paired_ci(adv_pairs(t, p['cfg'], rho=0.05))
            c2 = C.paired_ci(adv_pairs(t, p['cfg'], rho=0.2))
            c3 = C.paired_ci(adv_pairs(t, p['cfg'], alloc='uniform'))
            c4 = C.paired_ci(adv_pairs(t, p['cfg'], alloc='uniform', a='seed+svd-dW', b='svd-W'))
            for k, c in zip(('g05', 'g2', 'ku', 'su'), (c1, c2, c3, c4)):
                sec[t][k].append(c['mean'])
            print(f'| {t} | {p["cfg"]} | {fmt(c1)} | {fmt(c2)} | {fmt(c3)} | {fmt(c4)} |')
    print('\nSecondary: greedy minus uniform allocation at the recipe, rho 0.1 (mean test, points)')
    for t in TASKS:
        lift = [100 * float(np.mean([comp[(t, 'recipe', s, 0.1, a, 'greedy')]['test']
                                     - comp[(t, 'recipe', s, 0.1, a, 'uniform')]['test'] for s in range(10)]))
                for a in ('kfac-W', 'seed+kfac-dW')]
        print(f'- {t}: kfac-W {lift[0]:+.1f}, seed+kfac-dW {lift[1]:+.1f}')
    print('\nSecondary: Spearman with R over configurations of the other advantages')
    print('| task | greedy rho 0.05 | greedy rho 0.2 | kfac uniform rho 0.1 | svd uniform rho 0.1 |')
    print('|---|---|---|---|---|')
    for t in TASKS:
        Rs = [p['R'] for p in pts[t]]
        print(f'| {t} | ' + ' | '.join(f'{C.spearman(sec[t][k], Rs):+.3f}' for k in ('g05', 'g2', 'ku', 'su')) + ' |')

    # ------------------------------------------------------------------ exploratory
    print('\n## Exploratory: rho at which the greedy arms cross (mean over seeds; rho grid 0.05, 0.1, 0.2 and '
          'exploratory 0.3, 0.4)')
    print('| task | config | Adv at 0.05 / 0.1 / 0.2 / 0.3 / 0.4 | crossing rho (linear interpolation of mean Adv) |')
    print('|---|---|---|---|')
    grid = [0.05, 0.1, 0.2, 0.3, 0.4]
    for t in TASKS:
        for p in pts[t]:
            means = [float(np.mean(adv_pairs(t, p['cfg'], rho=r))) for r in grid]
            cross = None
            if means[0] <= 0:
                cross = '<= 0.05 (kfac-W already level or ahead)'
            else:
                for (r0, m0), (r1, m1) in zip(zip(grid, means), zip(grid[1:], means[1:])):
                    if m0 > 0 >= m1:
                        cross = f'{r0 + (r1 - r0) * m0 / (m0 - m1):.3f}'
                        break
                if cross is None:
                    cross = '> 0.4 (no crossing in the grid)'
            p['cross'] = cross
            print(f'| {t} | {p["cfg"]} | ' + ' / '.join(f'{m:+.1f}' for m in means) + f' | {cross} |')

    print('\nExploratory: Spearman over configurations of Adv (rho 0.1) with the mean relative 90%-energy rank')
    print('| task | Spearman(Adv, erank90(dW)/min(m,n)) | Spearman(Adv, erank90(W)/min(m,n)) | Spearman(R, erank dW) |')
    print('|---|---|---|---|')
    for t in TASKS:
        a = [p['adv'] for p in pts[t]]
        print(f'| {t} | {C.spearman(a, [p["erank_dW"] for p in pts[t]]):+.3f} | '
              f'{C.spearman(a, [p["erank_W"] for p in pts[t]]):+.3f} | '
              f'{C.spearman([p["R"] for p in pts[t]], [p["erank_dW"] for p in pts[t]]):+.3f} |')

    # ------------------------------------------------------------------ costs
    print('\n## Costs: stored values per net (equal across arms at a rho; bytes = 4 x values, fp32; biases full, '
          'not counted)')
    print('| task | width | dense weight values | biases | rho 0.05 | rho 0.1 | rho 0.2 | mean greedy leftover rho 0.1 '
          '(seed+kfac-dW / kfac-W) |')
    print('|---|---|---|---|---|---|---|---|')
    for t in TASKS:
        for cid in ('w32', 'recipe', 'w128', 'w256'):
            n = net[(t, cid, 0)]
            b = [comp[(t, cid, 0, r, 'seed+kfac-dW', 'uniform')]['budget'] for r in (0.05, 0.1, 0.2)]
            lo = [np.mean([comp[(t, cid, s, 0.1, a, 'greedy')]['leftover'] for s in range(10)
                           if (t, cid, s, 0.1, a, 'greedy') in comp]) for a in ('seed+kfac-dW', 'kfac-W')]
            print(f'| {t} | {n["width"]} | {n["n_weights"]} | {n["n_bias"]} | '
                  + ' | '.join(f'{x} ({x / n["n_weights"]:.3f})' for x in b) + f' | {lo[0]:.1f} / {lo[1]:.1f} |')
    tot_steps = sum(r['steps'] for r in net.values())
    tot_s = sum(r.get('total_s', r['train_s']) for r in net.values())
    print(f'Total: {len(net)} nets, {tot_steps} SGD steps, {tot_s / 60:.1f} CPU-minutes of train + measure time '
          f'(1 thread).')
    ts = sorted(r['t'] for r in rows)
    print(f'Row timestamps: first {ts[0]}, last {ts[-1]}')

    # ------------------------------------------------------------------ divergences
    print('\n## Divergences and failures')
    dv = [(k, r) for k, r in net.items() if r['diverged']]
    print(f'diverged nets (non-finite weights or moments): {len(dv)}; errors: {len(errs)}; '
          f'of them with a non-finite (recorded as null) training loss: '
          f'{sum(1 for _, r in dv if r.get("train_loss") is None)}')
    for t in TASKS:
        for cid in ORDER:
            d = [k[2] for k, r in dv if k[0] == t and k[1] == cid]
            if d:
                print(f'- {t} {cid}: seeds {d}')
    low = [(k, r['test']) for k, r in net.items()
           if not r['diverged'] and r['test'] < (0.1 if k[0] == 'digits10' else 0.5) + 0.10]
    print(f'collapsed nets (finite, full test accuracy < chance + 0.10; kept in the primary analysis): {len(low)}')
    for t in TASKS:
        for cid in ORDER:
            d = [k[2] for k, v in low if k[0] == t and k[1] == cid]
            if d:
                print(f'- {t} {cid}: seeds {d}')

    if '--fig' in argv:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
        csvp = os.path.join(ROOT, 'figures', 'e7a_adv_vs_R.csv')
        with open(csvp, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task', 'config', 'sweeps', 'R_mean', 'adv_rho0.1_mean_points', 'n_nets', 'n_diverged'])
            for t in TASKS:
                for p in pts[t]:
                    w.writerow([t, p['cfg'], '+'.join(p['sweeps']), f'{p["R"]:.6f}', f'{p["adv"]:.4f}', p['n'],
                                p['div']])
        colors = {'steps': '#257de0', 'lr': '#f47230', 'wd': '#00b894', 'width': '#f2a600'}
        markers = {'steps': 'o', 'lr': 's', 'wd': '^', 'width': 'D'}
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
        XMAX = 20.0
        for ax, t in zip(axs, TASKS):
            chance = 0.1 if t == 'digits10' else 0.5
            placed = []
            ys = [p['adv'] for p in pts[t]]
            yspan = (max(ys) - min(ys)) or 1.0
            for p in pts[t]:
                sw = p['sweeps']
                col = '#222222' if len(sw) > 1 else colors[sw[0]]
                mk = '*' if len(sw) > 1 else markers[sw[0]]
                off = p['R'] > XMAX
                x = XMAX if off else p['R']
                hollow = p['full'] < chance + 0.10
                ax.scatter(x, p['adv'], marker='>' if off else mk, s=70 if mk == '*' else 50, zorder=3,
                           facecolors='white' if hollow else col, edgecolors=col if hollow else 'white',
                           linewidths=1.5 if hollow else 1)
                lab = p['cfg'] + (f' (R {p["R"]:.1e})' if off else '')
                # simple label placement: first offset whose box does not hit a placed one (axes-fraction units)
                lx = np.log10(x / 0.01) / np.log10(XMAX / 0.01)
                ly = (p['adv'] - min(ys)) / yspan
                w, h = 0.011 * len(lab), 0.05
                for dx, dy in [(0.012, 0.012), (0.012, -0.06), (-w - 0.012, 0.012), (-w - 0.012, -0.06),
                               (0.012, 0.07), (0.012, -0.12)]:
                    bx, by = lx + dx, ly + dy
                    # boxes [bx, bx + w] x [by, by + h] must not intersect any placed box
                    if all(bx + w < qx or qx + qw < bx or abs(by - qy) > h for qx, qy, qw in placed):
                        break
                placed.append((bx, by, w))
                ax.annotate(lab, (x, p['adv']), fontsize=7, color='#444444', xytext=(dx * 330, dy * 250),
                            textcoords='offset points')
            ax.axhline(0, color='#999999', lw=0.8, zorder=1)
            ax.axvline(XMAX, color='#cccccc', lw=0.8, ls=':', zorder=1)
            ax.set_xscale('log')
            ax.set_xlim(0.01, XMAX * 1.6)
            ax.set_xlabel('R = sum_l |dW_l|^2 / sum_l |W0_l|^2 (mean over seeds, log)')
            ax.set_title(f'{t}: Spearman(Adv, R) = {rhos_ha1[t]:+.2f}', fontsize=10)
            ax.grid(alpha=0.25)
        axs[0].set_ylabel('Adv at rho 0.1 (test points)')
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], marker=markers[k], ls='', color=c, label=k + ' sweep') for k, c in colors.items()]
        handles.append(Line2D([], [], marker='*', ls='', color='#222222', label='recipe (all sweeps)'))
        handles.append(Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor='#444444',
                              label='hollow: full net near chance'))
        handles.append(Line2D([], [], marker='>', ls='', color='#444444', label='R > 20, drawn at the edge'))
        axs[0].legend(handles=handles, fontsize=7, loc='lower left')
        fig.savefig(os.path.join(ROOT, 'figures', 'e7a_adv_vs_R.png'), dpi=130)
        print('\nwrote figures/e7a_adv_vs_R.png and figures/e7a_adv_vs_R.csv')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
