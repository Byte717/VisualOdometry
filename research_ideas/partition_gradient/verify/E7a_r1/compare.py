"""Reviewer E7a_r1: compare rerun records with the builder's records.

Usage: compare.py   (reads verify/E7a_r1/results/*.jsonl and results/e7a_runs_*.jsonl, e6_lead_a.jsonl)
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))


def load(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main(argc: int, *argv: str) -> int:
    orig = []
    for p in sorted(glob.glob(os.path.join(PG, 'results', 'e7a_runs_*.jsonl'))):
        orig += load(p)
    ON = {(r['task'], r['cfg'], r['seed']): r for r in orig if r['kind'] == 'net'}
    OC = {(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc']): r for r in orig if r['kind'] == 'comp'}

    # ------------------------------------------------------------ tuning rows (E6a, the recipe pick)
    print('== E6a tuning rows (recipe pick that E7a reads with picked_recipes)')
    tune = load(os.path.join(HERE, 'results', 'rerun_tune.jsonl'))
    e6a = [r for r in load(os.path.join(PG, 'results', 'e6_lead_a.jsonl')) if r.get('kind') == 'tune']
    eq = 0
    for r in tune:
        x = [y for y in e6a if y['task'] == r['task'] and y['lr'] == r['lr'] and y['steps'] == r['steps']]
        ok = len(x) == 1 and x[0]['val'] == r['val']
        eq += ok
        if not ok:
            print('  differs', r, x)
    print(f'  {eq}/{len(tune)} tuning rows bit-identical (val mean over seeds 100-102)')
    for t in ('digits10', 'planted', 'global'):
        rr = [r for r in tune if r['task'] == t]
        b = max(rr, key=lambda r: r['val'])
        print(f'  {t}: best on val lr {b["lr"]} steps {b["steps"]} val {b["val"]:.4f}')

    # ------------------------------------------------------------ builder-code rerun
    print('\n== builder code (e7a_sweep.process_net) rerun vs records')
    br = load(os.path.join(HERE, 'results', 'rerun_builder.jsonl'))
    skip = {'t', 'code', 'train_s', 'total_s'}
    nn = nc = bad = 0
    for r in br:
        if r['kind'] == 'net':
            o = ON[(r['task'], r['cfg'], r['seed'])]
            nn += 1
        else:
            o = OC[(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc'])]
            nc += 1
        a = {k: v for k, v in r.items() if k not in skip}
        b = {k: v for k, v in o.items() if k not in skip}
        if a != b:
            bad += 1
            diff = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
            print('  differs', r['kind'], r['task'], r['cfg'], r['seed'], r.get('rho'), r.get('arm'), r.get('alloc'), diff)
    print(f'  net rows {nn}, comp rows {nc}, rows not identical (ignoring t, code, timing): {bad}')

    # ------------------------------------------------------------ my reimplementation
    print('\n== my reimplementation vs records')
    mr = load(os.path.join(HERE, 'results', 'rerun_mine.jsonl'))
    stat = {'net_acc_equal': [0, 0], 'diverged_equal': [0, 0], 'R_rel<1e-10': [0, 0], 'R_bit_equal': [0, 0],
            'ranks_int_equal': [0, 0], 'srank_rel<1e-9': [0, 0], 'norms_rel<1e-10': [0, 0],
            'comp_ranks_budget_equal': [0, 0], 'comp_val_test_equal': [0, 0]}
    worst = {'R': 0.0, 'srank': 0.0, 'norm': 0.0}

    def tick(k, ok):
        stat[k][0] += int(bool(ok))
        stat[k][1] += 1
    for r in mr:
        if r['kind'] == 'net':
            o = ON[(r['task'], r['cfg'], r['seed'])]
            tick('net_acc_equal', r['val'] == o['val'] and r['test'] == o['test'] and r['train_acc'] == o['train_acc'])
            tick('diverged_equal', r['diverged'] == o['diverged'])
            if not r['diverged'] and not o['diverged']:
                rel = abs(r['R'] - o['R']) / abs(o['R'])
                worst['R'] = max(worst['R'], rel)
                tick('R_rel<1e-10', rel < 1e-10)
                tick('R_bit_equal', r['R'] == o['R'])
                ints = all(a[k] == b[k] for a, b in zip(r['layers'], o['layers'])
                           for k in ('erank_W', 'erank_dW', 'erank_kW', 'erank_kdW'))
                tick('ranks_int_equal', ints)
                if not ints:
                    print('  erank differs', r['task'], r['cfg'], r['seed'],
                          [(k, a[k], b[k]) for a, b in zip(r['layers'], o['layers'])
                           for k in ('erank_W', 'erank_dW', 'erank_kW', 'erank_kdW') if a[k] != b[k]])
                sr = max(abs(a[k] - b[k]) / abs(b[k]) for a, b in zip(r['layers'], o['layers'])
                         for k in ('srank_W', 'srank_dW'))
                worst['srank'] = max(worst['srank'], sr)
                tick('srank_rel<1e-9', sr < 1e-9)
                nr = max(abs(a[k] - b[k]) / abs(b[k]) for a, b in zip(r['layers'], o['layers'])
                         for k in ('norm_W0', 'norm_dW'))
                worst['norm'] = max(worst['norm'], nr)
                tick('norms_rel<1e-10', nr < 1e-10)
        elif r['kind'] == 'comp':
            o = OC[(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'], r['alloc'])]
            tick('comp_ranks_budget_equal', r['ranks'] == o['ranks'] and r['budget'] == o['budget'] and r['stored'] == o['stored'])
            same = r['val'] == o['val'] and r['test'] == o['test']
            tick('comp_val_test_equal', same)
            if not same:
                print(f"  comp acc differs {r['task']} {r['cfg']} s{r['seed']} rho {r['rho']} {r['arm']} {r['alloc']}: "
                      f"mine val {r['val']:.6f} test {r['test']:.6f}; orig val {o['val']:.6f} test {o['test']:.6f}; "
                      f"ranks equal {r['ranks'] == o['ranks']}")
    for k, (a, b) in stat.items():
        print(f'  {k}: {a}/{b}')
    print('  worst relative differences:', {k: f'{v:.2e}' for k, v in worst.items()})
    cov = sorted({(r['task'], r['cfg']) for r in mr if r['kind'] == 'net'})
    print(f'  configurations covered: {len(cov)}; nets {sum(1 for r in mr if r["kind"] == "net")}; '
          f'diverged among them {sum(1 for r in mr if r["kind"] == "net" and r["diverged"])}')
    arms = sorted({(r['arm'], r['alloc'], r['rho']) for r in mr if r['kind'] == 'comp'})
    per = {}
    for r in mr:
        if r['kind'] == 'comp':
            per.setdefault((r['task'], r['arm'], r['alloc'], r['rho']), set()).add((r['cfg'], r['seed']))
    print(f'  arm x rho combinations: {len(arms)}; min nets per (task, arm, alloc, rho): {min(len(v) for v in per.values())}')

    # ------------------------------------------------------------ confound: output layer in full
    print('\n== diagnostic: output layer kept in full in both arms (rho 0.1 greedy, hidden layers share the rest)')
    D = {}
    for r in mr:
        if r['kind'] == 'diag_outfull':
            D[(r['task'], r['cfg'], r['seed'], r['arm'])] = r
    for t in ('digits10', 'planted', 'global'):
        print(f'  {t}: config seed | Adv normal (records) | Adv output-full | kfac-W normal / output-full | '
              f'seed+kfac-dW normal / output-full | full net')
        advs_n, advs_o = [], []
        for (tt, c, s, arm) in sorted(D):
            if tt != t or arm != 'kfac-W':
                continue
            a_n = 100 * (OC[(t, c, s, 0.1, 'seed+kfac-dW', 'greedy')]['test'] - OC[(t, c, s, 0.1, 'kfac-W', 'greedy')]['test'])
            a_o = 100 * (D[(t, c, s, 'seed+kfac-dW')]['test'] - D[(t, c, s, 'kfac-W')]['test'])
            advs_n.append(a_n)
            advs_o.append(a_o)
            print(f'    {c} s{s} | {a_n:+.1f} | {a_o:+.1f} | {OC[(t, c, s, 0.1, "kfac-W", "greedy")]["test"]:.3f} / '
                  f'{D[(t, c, s, "kfac-W")]["test"]:.3f} | {OC[(t, c, s, 0.1, "seed+kfac-dW", "greedy")]["test"]:.3f} / '
                  f'{D[(t, c, s, "seed+kfac-dW")]["test"]:.3f} | {ON[(t, c, s)]["test"]:.3f}')
        if advs_n:
            print(f'    mean over sampled nets: normal {np.mean(advs_n):+.2f}, output-full {np.mean(advs_o):+.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
