"""Independent recomputation of every RESULT_E6.md table from the lead's JSONL records (read-only).

Does not import analyze_e6.py. Uses its own paired bootstrap (same recipe as common.paired_ci, re-implemented)
and applies the SPEC section 0 marks mechanically.
"""
import json
import os
from collections import defaultdict

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(BASE, 'results')


def load(name):
    with open(os.path.join(RES, name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi), int((d > 0).sum()), len(d)


def mark(m, lo, hi):
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(c):
    return f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] {c[3]}/{c[4]} -> {mark(c[0], c[1], c[2])}"


def e6a():
    R = load('e6_lead_a')
    full = {(r['task'], r['seed']): r for r in R if r.get('kind') == 'full'}
    acc = defaultdict(dict)
    nrow = defaultdict(int)
    for r in R:
        if r.get('kind') == 'compressed':
            acc[(r['task'], r['rho'], r['arm'])][r['seed']] = r
            nrow[(r['task'], r['rho'], r['arm'])] += 1
    assert all(v == 10 for v in nrow.values()), 'duplicate or missing rows'
    print('## E6a')
    for t in ['digits10', 'planted', 'global']:
        fe = np.mean([full[(t, s)]['test'] for s in range(10)])
        print(t, 'full test', round(fe, 4), 'seeds', sorted({s for (tt, s) in full if tt == t}))
        for rho in [0.05, 0.1, 0.2, 0.3]:
            g = lambda a: acc[(t, rho, a)]
            seeds = sorted(g('lr-W'))
            assert seeds == list(range(10))
            sf = {round(g(a)[s]['stored_frac'], 6) for a in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW'] for s in seeds}
            m = {a: np.mean([g(a)[s]['test'] for s in seeds]) for a in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW']}
            d1 = ci([100 * (g('seed+lr-dW')[s]['test'] - g('lr-W')[s]['test']) for s in seeds])
            d2 = ci([100 * (g('seed+prune-dW')[s]['test'] - g('prune-W')[s]['test']) for s in seeds])
            print(f"  rho {rho} stored {sorted(sf)} | " + ' '.join(f"{a}={m[a]:.3f}" for a in m) + f" | dlr {fmt(d1)} | dprune {fmt(d2)}")
        rows = [full[(t, s)]['layers'] for s in range(10)]
        er = [(np.mean([r[l]['erank_W'] for r in rows]), np.mean([r[l]['erank_dW'] for r in rows]),
               np.mean([r[l]['grad_energy'] for r in rows])) for l in range(len(rows[0]))]
        print('  erank W / dW / gradE per layer:', [(round(a, 1), round(b, 1), round(c)) for a, b, c in er])
        from scipy.stats import spearmanr
        sp = [spearmanr([x['grad_energy'] for x in r[:-1]], [x['erank_dW'] / min(x['shape']) for x in r[:-1]]).statistic for r in rows]
        sp_idx = [spearmanr([x['grad_energy'] for x in r[:-1]], [-x['layer'] for x in r[:-1]]).statistic for r in rows]
        print('  spearman(gradE, rel erank dW) mean', round(float(np.mean(sp)), 3), '| spearman(gradE, -layer index) mean', round(float(np.mean(sp_idx)), 3))


def e6b_e(name):
    R = [r for r in load(name) if r.get('kind') == 'final']
    acc = defaultdict(dict)
    meta = {}
    cnt = defaultdict(int)
    for r in R:
        acc[(r['task'], r['arm'])][r['seed']] = r
        cnt[(r['task'], r['arm'])] += 1
    assert all(v == 10 for v in cnt.values()), cnt
    print('##', name)
    for t in ['planted', 'global', 'digits2']:
        s16, e4, e16 = acc[(t, 'single16')], acc[(t, 'experts4x4')], acc[(t, 'experts4x16')]
        seeds = sorted(s16)
        d1 = ci([100 * (e4[s]['test'] - s16[s]['test']) for s in seeds])
        d2 = ci([100 * (e16[s]['test'] - s16[s]['test']) for s in seeds])
        d3 = ci([100 * (e4[s]['test'] - e16[s]['test']) for s in seeds])
        rs = ''
        if 'restarts' in s16[0]:
            rs = ' restarted nets single/4x4/4x16: ' + '/'.join(str(sum(sum(1 for a in acc[(t, arm)][s]['restarts'] if a > 0) for s in seeds)) for arm in ['single16', 'experts4x4', 'experts4x16'])
            rs += ' | seeds with a 4x4 restart: ' + str([s for s in seeds if any(a > 0 for a in e4[s]['restarts'])])
        print(f"  {t}: single {np.mean([s16[s]['test'] for s in seeds]):.4f} 4x4 {np.mean([e4[s]['test'] for s in seeds]):.4f} "
              f"4x16 {np.mean([e16[s]['test'] for s in seeds]):.4f} | 4x4-single {fmt(d1)} | 4x16-single {fmt(d2)} | 4x4-4x16 {fmt(d3)}"
              f" | lr {s16[0]['lr']}/{e4[0]['lr']}/{e16[0]['lr']} params {s16[0]['params']}/{e4[0]['params']}/{e16[0]['params']}"
              f" agree {np.mean([s16[s]['router_val_agreement'] for s in seeds]):.3f}" + rs)
        print('    per-seed 4x4 test:', [round(e4[s]['test'], 3) for s in seeds], 'single:', [round(s16[s]['test'], 3) for s in seeds])


def e6c():
    R = load('e6c_kfac')
    acc = defaultdict(dict)
    for r in R:
        if r.get('kind') == 'compressed':
            assert r['seed'] not in acc[(r['task'], r['rho'], r['arm'])]
            acc[(r['task'], r['rho'], r['arm'])][r['seed']] = r['test']
    fullc = {(r['task'], r['seed']): r['test'] for r in R if r.get('kind') == 'full'}
    A = load('e6_lead_a')
    fulla = {(r['task'], r['seed']): r['test'] for r in A if r.get('kind') == 'full'}
    lrw = {(r['task'], r['rho'], r['seed']): r['test'] for r in A if r.get('kind') == 'compressed' and r['arm'] == 'lr-W'}
    sdw = {(r['task'], r['rho'], r['seed']): r['test'] for r in A if r.get('kind') == 'compressed' and r['arm'] == 'seed+lr-dW'}
    print('## E6c')
    print('  full test identical to E6a:', all(fullc[k] == fulla[k] for k in fulla), len(fulla))
    dd = [abs(acc[(t, rho, 'svd')][s] - lrw[(t, rho, s)]) for t in ['digits10', 'planted', 'global'] for rho in [0.05, 0.1, 0.2] for s in range(10)]
    print('  max |svd - E6a lr-W|', max(dd), len(dd))
    for t in ['digits10', 'planted', 'global']:
        for rho in [0.05, 0.1, 0.2]:
            seeds = sorted(acc[(t, rho, 'svd')])
            assert seeds == list(range(10))
            m = {a: np.mean([acc[(t, rho, a)][s] for s in seeds]) for a in ['svd', 'act', 'grad', 'kfac', 'seed+kfac-dW']}
            d1 = ci([100 * (acc[(t, rho, 'kfac')][s] - acc[(t, rho, 'svd')][s]) for s in seeds])
            d2 = ci([100 * (acc[(t, rho, 'grad')][s] - acc[(t, rho, 'svd')][s]) for s in seeds])
            d3 = ci([100 * (acc[(t, rho, 'act')][s] - acc[(t, rho, 'svd')][s]) for s in seeds])
            d4 = ci([100 * (acc[(t, rho, 'seed+kfac-dW')][s] - sdw[(t, rho, s)]) for s in seeds])
            print(f"  {t} {rho}: " + ' '.join(f"{a}={m[a]:.3f}" for a in m) + f" | kfac-svd {fmt(d1)} | grad-svd {fmt(d2)} | act-svd {fmt(d3)} | seed+kfac-dW minus seed+lr-dW(E6a) {fmt(d4)}")


def e6d():
    R = load('e6d_alloc')
    acc = defaultdict(dict)
    rk = defaultdict(list)
    for r in R:
        assert r['seed'] not in acc[(r['task'], r['rho'], r['arm'])]
        acc[(r['task'], r['rho'], r['arm'])][r['seed']] = r['test']
        rk[(r['task'], r['rho'], r['arm'])].append(r['ranks'])
        assert r['stored'] <= r['budget']
    A = load('e6_lead_a')
    sdw = {(r['task'], r['rho'], r['seed']): r['test'] for r in A if r.get('kind') == 'compressed' and r['arm'] == 'seed+lr-dW'}
    budgets = defaultdict(set)
    under = defaultdict(list)
    for r in R:
        budgets[(r['task'], r['rho'])].add(r['budget'])
        under[(r['task'], r['rho'], r['arm'])].append(r['budget'] - r['stored'])
    print('## E6d  budgets', dict(budgets))
    ge_a = {(r['task'], r['seed']): [x['grad_energy'] for x in r['layers']] for r in A if r.get('kind') == 'full'}
    same_net = all(r['grad_energy'] == ge_a[(r['task'], r['seed'])] for r in R)
    print('  E6d nets identical to E6a nets (grad-energy lists bit-equal for every row):', same_net)
    arms = ['uniform', 'grad', 'inverse', 'greedy', 'kfac-greedy']
    for t in ['digits10', 'planted', 'global']:
        for rho in [0.05, 0.1]:
            seeds = sorted(acc[(t, rho, 'uniform')])
            assert seeds == list(range(10))
            print(f"  uniform == E6a seed+lr-dW per seed: {all(acc[(t, rho, 'uniform')][s] == sdw[(t, rho, s)] for s in seeds)}"
                  f"  max diff {max(abs(acc[(t, rho, 'uniform')][s] - sdw[(t, rho, s)]) for s in seeds)}")
            m = {a: np.mean([acc[(t, rho, a)][s] for s in seeds]) for a in arms}
            f = lambda a, b: ci([100 * (acc[(t, rho, a)][s] - acc[(t, rho, b)][s]) for s in seeds])
            print(f"  {t} {rho}: " + ' '.join(f"{a}={m[a]:.3f}" for a in arms))
            print(f"     grad-uniform {fmt(f('grad', 'uniform'))} | grad-greedy {fmt(f('grad', 'greedy'))} | kfacg-greedy {fmt(f('kfac-greedy', 'greedy'))}")
            others = [a for a in arms if a != 'kfac-greedy']
            best_other = max(others, key=lambda a: m[a])
            print(f"     kfac-greedy minus best other ({best_other}) {fmt(f('kfac-greedy', best_other))} | kfacg-grad {fmt(f('kfac-greedy', 'grad'))}"
                  f" | inverse-uniform {fmt(f('inverse', 'uniform'))} | grad-inverse {fmt(f('grad', 'inverse'))}")
            print('     unused budget (mean) per arm:', {a: round(float(np.mean(under[(t, rho, a)])), 1) for a in arms})
            if rho == 0.05:
                print('     mean ranks:', {a: np.round(np.mean(rk[(t, rho, a)], 0), 1).tolist() for a in arms})
            if t == 'global' and rho == 0.1:
                print('     per-seed grad-uniform:', [round(100 * (acc[(t, rho, 'grad')][s] - acc[(t, rho, 'uniform')][s]), 2) for s in seeds])
                print('     per-seed uniform:', [round(acc[(t, rho, 'uniform')][s], 4) for s in seeds])
                print('     per-seed grad:', [round(acc[(t, rho, 'grad')][s], 4) for s in seeds])


def e6f():
    R = load('e6f_scratch')
    fin = defaultdict(dict)
    for r in R:
        if r.get('kind') == 'final':
            assert r['seed'] not in fin[(r['task'], r['arm'])]
            fin[(r['task'], r['arm'])][r['seed']] = r
    D = load('e6d_alloc')
    kg = {(r['task'], r['seed']): r['test'] for r in D if r['arm'] == 'kfac-greedy' and r['rho'] == 0.1}
    kgb = {(r['task'], r['seed']): (r['stored'], r['budget']) for r in D if r['arm'] == 'kfac-greedy' and r['rho'] == 0.1}
    A = load('e6_lead_a')
    sdw = {(r['task'], r['seed']): r['test'] for r in A if r.get('kind') == 'compressed' and r['arm'] == 'seed+lr-dW' and r['rho'] == 0.1}
    fulla = {(r['task'], r['seed']): r['test'] for r in A if r.get('kind') == 'full'}
    print('## E6f')
    for t in ['digits10', 'planted', 'global']:
        sd, lo = fin[(t, 'small-dense')], fin[(t, 'lora-scratch')]
        seeds = sorted(sd)
        assert seeds == list(range(10))
        d1 = ci([100 * (kg[(t, s)] - sd[s]['test']) for s in seeds])
        d2 = ci([100 * (lo[s]['test'] - sd[s]['test']) for s in seeds])
        d3 = ci([100 * (sd[s]['test'] - fulla[(t, s)]) for s in seeds])
        d4 = ci([100 * (lo[s]['test'] - sdw[(t, s)]) for s in seeds])
        print(f"  {t}: full {np.mean([fulla[(t, s)] for s in seeds]):.3f} small {np.mean([sd[s]['test'] for s in seeds]):.3f} lora {np.mean([lo[s]['test'] for s in seeds]):.3f}"
              f" seed+lr-dW {np.mean([sdw[(t, s)] for s in seeds]):.3f} kfacg {np.mean([kg[(t, s)] for s in seeds]):.3f}")
        print(f"     kfacg-small {fmt(d1)} | lora-small {fmt(d2)} | small-full {fmt(d3)} | lora - posthoc seed+lr-dW {fmt(d4)}")
        print(f"     stored small {sd[0]['stored']} lora {lo[0]['stored']} budget {sd[0]['budget']} | kfacg stored/budget {kgb[(t, 0)]}"
              f" | recipes small {sd[0]['lr']}/{sd[0]['steps']} lora {lo[0]['lr']}/{lo[0]['steps']}")


if __name__ == '__main__':
    e6a()
    e6b_e('e6_lead_b')
    e6b_e('e6e_restart_b')
    e6c()
    e6d()
    e6f()
