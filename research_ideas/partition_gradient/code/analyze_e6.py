"""Tables for E6a / E6b / E6c from the JSONL records (final seeds only, paired over seeds)."""
import sys
from collections import defaultdict

import numpy as np

import common as C


def table_a():
    R = [r for r in C.read_jsonl('e6_lead_a') if r.get('kind') == 'compressed']
    full = {(r['task'], r['seed']): r for r in C.read_jsonl('e6_lead_a') if r.get('kind') == 'full'}
    acc = defaultdict(dict)
    for r in R:
        acc[(r['task'], r['rho'], r['arm'])][r['seed']] = (r['val'], r['test'], r['stored_frac'])
    print('## E6a: test accuracy, all layers compressed at once (mean over 10 seeds); stored = fraction of weight values')
    for task in ['digits10', 'planted', 'global']:
        fe = np.mean([full[(task, s)]['test'] for s in range(10)])
        print(f'\n{task}: uncompressed test {fe:.4f}')
        print('| rho | stored | lr-W | seed+lr-dW | prune-W | seed+prune-dW | seed+lr-dW minus lr-W (CI) | seed+prune-dW minus prune-W (CI) |')
        print('|---|---|---|---|---|---|---|---|')
        for rho in [0.05, 0.1, 0.2, 0.3]:
            m = {a: np.mean([v[1] for v in acc[(task, rho, a)].values()]) for a in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW']}
            sf = np.mean([v[2] for v in acc[(task, rho, 'lr-W')].values()])
            seeds = sorted(acc[(task, rho, 'lr-W')])
            d1 = C.paired_ci([100 * (acc[(task, rho, 'seed+lr-dW')][s][1] - acc[(task, rho, 'lr-W')][s][1]) for s in seeds])
            d2 = C.paired_ci([100 * (acc[(task, rho, 'seed+prune-dW')][s][1] - acc[(task, rho, 'prune-W')][s][1]) for s in seeds])
            print(f"| {rho} | {sf:.3f} | {m['lr-W']:.4f} | {m['seed+lr-dW']:.4f} | {m['prune-W']:.4f} | {m['seed+prune-dW']:.4f} | "
                  f"{d1['mean']:+.2f} [{d1['lo']:+.2f}, {d1['hi']:+.2f}] {d1['wins']}/{d1['n']} | {d2['mean']:+.2f} [{d2['lo']:+.2f}, {d2['hi']:+.2f}] {d2['wins']}/{d2['n']} |")
    print('\n## E6a: per-layer energy rank (90% of squared Frobenius norm), mean over seeds; W vs Delta W')
    for task in ['digits10', 'planted', 'global']:
        rows = [full[(task, s)]['layers'] for s in range(10)]
        nl = len(rows[0])
        print(f'\n{task}: | layer | shape | erank W | erank dW | grad energy |')
        sp = []
        for l in range(nl):
            print(f"| {l} | {rows[0][l]['shape']} | {np.mean([r[l]['erank_W'] for r in rows]):.1f} | {np.mean([r[l]['erank_dW'] for r in rows]):.1f} | {np.mean([r[l]['grad_energy'] for r in rows]):.3g} |")
        for r in rows:
            sp.append(C.spearman([x['grad_energy'] for x in r[:-1]], [x['erank_dW'] / min(x['shape']) for x in r[:-1]]))
        print('Spearman(grad energy, relative erank of dW), hidden+input layers only, mean over seeds:', round(float(np.mean(sp)), 3))


def table_b():
    R = [r for r in C.read_jsonl('e6_lead_b') if r.get('kind') == 'final']
    acc = defaultdict(dict)
    meta = {}
    for r in R:
        acc[(r['task'], r['arm'])][r['seed']] = r['test']
        meta[(r['task'], r['arm'])] = (r['params'], r['lr'])
    print('\n## E6b: routed experts vs one net (test accuracy, 10 seeds)')
    print('| task | single16 | experts 4 x width 4 (equal params) | experts 4 x width 16 (4x params) | 4x4 minus single (CI) | 4x16 minus single (CI) | params single / 4x4 / 4x16 |')
    print('|---|---|---|---|---|---|---|')
    for task in ['planted', 'global', 'digits2']:
        if (task, 'experts4x16') not in acc:
            continue
        s16, e4, e16 = acc[(task, 'single16')], acc[(task, 'experts4x4')], acc[(task, 'experts4x16')]
        seeds = sorted(s16)
        d1 = C.paired_ci([100 * (e4[s] - s16[s]) for s in seeds])
        d2 = C.paired_ci([100 * (e16[s] - s16[s]) for s in seeds])
        print(f"| {task} | {np.mean(list(s16.values())):.4f} | {np.mean(list(e4.values())):.4f} | {np.mean(list(e16.values())):.4f} | "
              f"{d1['mean']:+.2f} [{d1['lo']:+.2f}, {d1['hi']:+.2f}] | {d2['mean']:+.2f} [{d2['lo']:+.2f}, {d2['hi']:+.2f}] | "
              f"{meta[(task,'single16')][0]} / {meta[(task,'experts4x4')][0]} / {meta[(task,'experts4x16')][0]} |")
    ag = [r['router_val_agreement'] for r in R]
    print('router val agreement with k-means: mean', round(float(np.mean(ag)), 3), 'min', round(float(np.min(ag)), 3))


def table_c():
    R = C.read_jsonl('e6c_kfac')
    comp = [r for r in R if r.get('kind') == 'compressed']
    acc = defaultdict(dict)
    for r in comp:
        acc[(r['task'], r['rho'], r['arm'])][r['seed']] = r['test']
    full = {(r['task'], r['seed']): r['test'] for r in R if r.get('kind') == 'full'}
    print('\n## E6c: compression in the metric of recorded statistics (test accuracy, mean over seeds)')
    print('| task | rho | svd | act | grad | kfac | seed+kfac-dW | kfac minus svd (CI) | grad minus svd (CI) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for task in ['digits10', 'planted', 'global']:
        for rho in [0.05, 0.1, 0.2]:
            if (task, rho, 'svd') not in acc:
                continue
            seeds = sorted(acc[(task, rho, 'svd')])
            m = {a: np.mean([acc[(task, rho, a)][s] for s in seeds if s in acc[(task, rho, a)]]) for a in ['svd', 'act', 'grad', 'kfac', 'seed+kfac-dW']}
            d1 = C.paired_ci([100 * (acc[(task, rho, 'kfac')][s] - acc[(task, rho, 'svd')][s]) for s in seeds])
            d2 = C.paired_ci([100 * (acc[(task, rho, 'grad')][s] - acc[(task, rho, 'svd')][s]) for s in seeds])
            print(f"| {task} | {rho} | {m['svd']:.4f} | {m['act']:.4f} | {m['grad']:.4f} | {m['kfac']:.4f} | {m['seed+kfac-dW']:.4f} | "
                  f"{d1['mean']:+.2f} [{d1['lo']:+.2f}, {d1['hi']:+.2f}] n={d1['n']} | {d2['mean']:+.2f} [{d2['lo']:+.2f}, {d2['hi']:+.2f}] |")
    # consistency check: e6c svd must equal e6a lr-W for the same seed
    a = {(r['task'], r['rho'], r['seed']): r['test'] for r in C.read_jsonl('e6_lead_a') if r.get('kind') == 'compressed' and r['arm'] == 'lr-W'}
    diffs = [abs(acc[(t, rho, 'svd')][s] - a[(t, rho, s)]) for (t, rho, arm) in acc if arm == 'svd' for s in acc[(t, rho, 'svd')] if (t, rho, s) in a]
    print('check: max |E6c svd - E6a lr-W| over matched cells =', max(diffs) if diffs else 'n/a', f'({len(diffs)} cells)')




def table_d():
    R = C.read_jsonl('e6d_alloc')
    acc = defaultdict(dict)
    ranks = defaultdict(list)
    for r in R:
        acc[(r['task'], r['rho'], r['arm'])][r['seed']] = r['test']
        ranks[(r['task'], r['rho'], r['arm'])].append(r['ranks'])
        assert r['stored'] <= r['budget']
    print('\n## E6d: allocation of the Delta-W rank budget (test accuracy, mean over seeds)')
    print('| task | rho | uniform | grad | inverse | greedy | kfac-greedy | grad minus uniform | grad minus greedy | kfac-greedy minus greedy |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for task in ['digits10', 'planted', 'global']:
        for rho in [0.05, 0.1]:
            seeds = sorted(acc[(task, rho, 'uniform')])
            m = {a: np.mean([acc[(task, rho, a)][s] for s in seeds]) for a in ['uniform', 'grad', 'inverse', 'greedy', 'kfac-greedy']}
            f = lambda a, b: C.paired_ci([100 * (acc[(task, rho, a)][s] - acc[(task, rho, b)][s]) for s in seeds])
            d1, d2, d3 = f('grad', 'uniform'), f('grad', 'greedy'), f('kfac-greedy', 'greedy')
            fmt = lambda d: f"{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
            print(f"| {task} | {rho} | {m['uniform']:.4f} | {m['grad']:.4f} | {m['inverse']:.4f} | {m['greedy']:.4f} | {m['kfac-greedy']:.4f} | {fmt(d1)} | {fmt(d2)} | {fmt(d3)} |")
    print('\nmean ranks per layer (seed-averaged):')
    for task in ['digits10', 'planted', 'global']:
        for arm in ['uniform', 'grad', 'greedy', 'kfac-greedy']:
            print(task, 0.05, arm, np.round(np.mean(ranks[(task, 0.05, arm)], 0), 1).tolist())


if __name__ == '__main__':
    for p in sys.argv[1:]:
        {'a': table_a, 'b': table_b, 'c': table_c, 'd': table_d}[p]()
