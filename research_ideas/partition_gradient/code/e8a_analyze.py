"""E8a analysis: every number in RESULT_E8a.md is printed by this script from the JSONL records.

Reads results/e8a_*.jsonl (this group's runs), results/e7a_runs_*.jsonl (built-in check 2) and
results/e7b_posthoc_final.jsonl (extra check of the int8 protocol). Test accuracy, final seeds 0-9, unless stated.

Usage: e8a_analyze.py [--fig]
  --fig also writes figures/e8a_adv_vs_aT.png and its data figures/e8a_adv_vs_aT.csv.

Differences are in accuracy points (100 x accuracy), paired per seed, common.paired_ci.
Marks (SPEC_E8 section 0): HURTS if mean <= -0.5 and CI upper < 0; else WORKS if mean >= +0.5 and CI lower > 0;
FAILS if CI upper < +0.5; UNCLEAR otherwise. (A HURTS cell also meets the FAILS rule; it is shown as HURTS.)
Cells are selected by their nominal a_T ("a_T >= 0.3", "a_T <= 0.7"): the grid target (0.9, 0.7, 0.5, 0.3, 0.1, 0.03)
where the cell has one, else the exact a_T (E7a's decays). Rounding lambda to 3 significant digits moves the exact a_T
by < 0.1% (e.g. AdamW aT0.7: 0.70016); the primary SGD cell sets are the same under either rule.
"""
import csv
import glob
import json
import math
import os

import numpy as np

import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))
TUNE = [100, 101, 102]
ARMS = ['kfac-W', 'seed', 'seedA', 'seedC']
RHOS = [0.05, 0.1, 0.2]
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}
E7A_CFG = {'wd0': 'recipe', 'wd0.001': 'wd0.001', 'wd0.01': 'wd0.01', 'wd0.03': 'wd0.03'}
HIDDEN = [0, 1, 2, 3, 4]  # layers whose outputs are hidden units; layer 5 is the output layer


def mark(ci):
    if ci['mean'] <= -0.5 and ci['hi'] < 0:
        return 'HURTS'
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def read(pattern):
    rows, files = [], sorted(glob.glob(os.path.join(ROOT, 'results', pattern)))
    for p in files:
        with open(p) as f:
            rows += [dict(json.loads(l), _file=os.path.basename(p)) for l in f if l.strip()]
    return rows, files


class Data:
    def __init__(self):
        self.rows, self.files = [], []
        for pat in ('e8a_sgd_*.jsonl', 'e8a_adam_*.jsonl', 'e8a_adamtune.jsonl'):
            r, f = read(pat)
            self.rows += r
            self.files += f
        self.net, self.comp, self.errors = {}, {}, []
        for r in self.rows:
            stage = 'lr_tune' if r['_file'] == 'e8a_adamtune.jsonl' else 'grid'
            if r['kind'] == 'net':
                if 'error' in r:
                    self.errors.append(r)
                    continue
                k = (stage, r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'])
                assert k not in self.net, ('duplicate net', k)
                self.net[k] = r
            else:
                key2 = r['rho'] if r['protocol'] == 'values' else r['beta']
                k = (stage, r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'], r['protocol'], r['arm'], key2)
                assert k not in self.comp, ('duplicate comp', k)
                self.comp[k] = r
        # grid cells: (opt, task) -> ordered list of (decay_id, lam, a_T, lr)
        self.cells = {}
        self.nominal = {}  # cell selection by a_T uses the grid target where one exists (else the exact a_T)
        for (stage, opt, task, did, lr, s), r in self.net.items():
            if stage != 'grid':
                continue
            self.cells.setdefault((opt, task), {})[did] = (r['lam'], r['a_T'], lr)
            tg = r.get('a_T_target')
            self.nominal[(opt, task, did)] = tg if tg is not None else r['a_T']
        for k in self.cells:
            self.cells[k] = sorted(((d, *v) for d, v in self.cells[k].items()), key=lambda x: x[1])

    def lr_of(self, opt, task):
        lrs = {v[3] for v in self.cells[(opt, task)]}
        assert len(lrs) == 1
        return lrs.pop()

    def get_net(self, opt, task, did, s, stage='grid'):
        return self.net.get((stage, opt, task, did, self.lr_of(opt, task), s))

    def ok(self, opt, task, did, s):
        n = self.get_net(opt, task, did, s)
        return n is not None and not n['diverged']

    def acc(self, opt, task, did, s, arm, rho=0.1, protocol='values', field='test'):
        key2 = rho if protocol == 'values' else 0.05
        r = self.comp.get(('grid', opt, task, did, self.lr_of(opt, task), s, protocol, arm, key2))
        return None if r is None else r[field]

    def diff(self, opt, task, did, a, b, rho=0.1, protocol='values', seeds=FINAL):
        d = []
        for s in seeds:
            if not self.ok(opt, task, did, s):
                continue
            x, y = self.acc(opt, task, did, s, a, rho, protocol), self.acc(opt, task, did, s, b, rho, protocol)
            d.append(100 * (x - y))
        return C.paired_ci(d) if d else None

    def mean_acc(self, opt, task, did, arm, rho=0.1, protocol='values'):
        v = [self.acc(opt, task, did, s, arm, rho, protocol) for s in FINAL if self.ok(opt, task, did, s)]
        return float(np.mean(v)) if v else float('nan')

    def dense(self, opt, task, did, seeds=FINAL, field='test'):
        return [self.get_net(opt, task, did, s)[field] for s in seeds if self.ok(opt, task, did, s)]


def section(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


def aT_str(a):
    return f'{a:.3g}'


def check1():
    section('Built-in check 1: pure decay (zero gradients), W_T vs a_T W_0, max relative error over layers')
    rows = C.read_jsonl('e8a_check1')
    print('code identities:', sorted({r['code'] for r in rows}))
    tol = 1e-5
    for opt, dtype in (('sgd', 'float32'), ('sgd', 'float64'), ('adamw', 'float32'), ('adamw', 'float64')):
        sel = [r for r in rows if r['opt'] == opt and r['dtype'] == dtype]
        if opt == 'sgd':
            e = [r['max_rel_err'] for r in sel]
            bad = [(r['task'], r['decay_id'], f"{r['max_rel_err']:.2e}") for r in sel if r['max_rel_err'] >= tol]
            print(f'{opt:5s} {dtype}: runs {len(sel)}, max error {max(e):.2e}, runs < 1e-5: {len(sel) - len(bad)}/'
                  f'{len(sel)}; failing: {bad}')
            req = [r for r in sel if r['decay_id'] in ('wd0.001', 'wd0.01')]
            print(f'      E7a decays 1e-3 and 1e-2 only: max {max(r["max_rel_err"] for r in req):.2e}, '
                  f'{sum(r["max_rel_err"] < tol for r in req)}/{len(req)} < 1e-5')
        else:
            for key, name in (('max_rel_err_spec', 'SPEC a_T = (1 - eta lam)^T'),
                              ('max_rel_err_f32', 'a_T = fl32(1 - eta lam)^T')):
                e = [r[key] for r in sel]
                print(f'{opt:5s} {dtype} [{name}]: runs {len(sel)}, max error {max(e):.2e}, '
                      f'{sum(x < tol for x in e)}/{len(e)} < 1e-5')
    bias = max(max(r['bias_absmax']) for r in rows)
    print(f'biases (W_0 = 0) after pure decay: max |b| = {bias}')


def check2(Dd):
    section('Built-in check 2: E7a reproduction at decays {0, 1e-3, 1e-2, 3e-2} (final seeds, exact equality)')
    e7, _ = read('e7a_runs_*.jsonl')
    n7 = {(r['task'], r['cfg'], r['seed']): r for r in e7 if r['kind'] == 'net' and 'error' not in r}
    c7 = {(r['task'], r['cfg'], r['seed'], r['rho'], r['arm']): r for r in e7
          if r['kind'] == 'comp' and r['alloc'] == 'greedy' and not r['explore']}
    cnt = {}

    def tick(name, ok):
        a, b = cnt.get(name, (0, 0))
        cnt[name] = (a + bool(ok), b + 1)

    for task in TASKS:
        for did, cfg in E7A_CFG.items():
            for s in FINAL:
                n = Dd.get_net('sgd', task, did, s)
                r7 = n7[(task, cfg, s)]
                tick('dense test (required)', n['test'] == r7['test'])
                tick('dense val', n['val'] == r7['val'])
                for arm, arm7 in (('kfac-W', 'kfac-W'), ('seed', 'seed+kfac-dW')):
                    for rho in RHOS:
                        a = Dd.comp[('grid', 'sgd', task, did, n['lr'], s, 'values', arm, rho)]
                        b = c7[(task, cfg, s, rho, arm7)]
                        tag = f'{arm} greedy rho {rho} test' + (' (required)' if rho == 0.1 else '')
                        tick(tag, a['test'] == b['test'])
                        tick(f'{arm} greedy rho {rho} ranks and val', a['ranks'] == b['ranks'] and a['val'] == b['val'])
    for k, (a, b) in cnt.items():
        print(f'{k:45s} {a}/{b}')
    req = [v for k, v in cnt.items() if 'required' in k]
    print('CHECK 2:', 'PASS' if all(a == b for a, b in req) else 'FAIL')


def check3(Dd):
    section('Built-in check 3: at decay 0 (a_T = 1), seedA equals seed exactly')
    tot, eq = 0, 0
    for (stage, opt, task, did, lr, s, prot, arm, k2), r in Dd.comp.items():
        if arm != 'seedA' or stage != 'grid':
            continue
        if not ((opt == 'sgd' and did == 'wd0') or (opt == 'adamw' and did == 'aT1')):
            continue
        o = Dd.comp[(stage, opt, task, did, lr, s, prot, 'seed', k2)]
        same = r['ranks'] == o['ranks'] and r['val'] == o['val'] and r.get('test') == o.get('test')
        tot += 1
        eq += same
    print(f'seedA == seed (ranks, val, test where stored), all seeds, values rho 0.05/0.1/0.2 and int8 bytes: {eq}/{tot}')
    print('CHECK 3:', 'PASS' if eq == tot and tot > 0 else 'FAIL')
    # extra: int8 seed at SGD wd 0 vs E7b's seed+kfac-dW-q8 at beta 0.05
    e7b = [r for r in C.read_jsonl('e7b_posthoc_final') if r['kind'] == 'posthoc' and r['arm'] == 'seed+kfac-dW-q8'
           and r['beta'] == 0.05]
    m = {(r['task'], r['seed']): r for r in e7b}
    a = b = 0
    for task in TASKS:
        for s in FINAL:
            x = Dd.comp[('grid', 'sgd', task, 'wd0', Dd.lr_of('sgd', task), s, 'bytes_int8', 'seed', 0.05)]
            y = m[(task, s)]
            b += 1
            a += x['test'] == y['test'] and x['ranks'] == y['ranks'] and x['bytes'] == y['bytes']
    print(f'extra: int8 `seed` at SGD decay 0, beta 0.05 == E7b seed+kfac-dW-q8 (test, ranks, bytes): {a}/{b}')


def grids(Dd):
    section('Decay grids (a_T exact from the recipe; SGD recurrence, AdamW fl32(1 - eta lam)^T)')
    for task in TASKS:
        print(f'{task} SGD lr {Dd.lr_of("sgd", task)} steps {Dd.get_net("sgd", task, "wd0", 0)["steps"]}: ' +
              ', '.join(f'{d} lam {l:g} a_T {aT_str(a)}' for d, l, a, _ in Dd.cells[('sgd', task)]))
    tune = [r for r in Dd.net.values() if r.get('stage') == 'lr_tune']
    for task in TASKS:
        v = {}
        for r in tune:
            if r['task'] == task:
                v.setdefault(r['lr'], []).append(r['val'])
        lr = Dd.lr_of('adamw', task)
        print(f'{task} AdamW lr pick (mean dense val, tuning seeds 100-102, lambda 0): ' +
              ', '.join(f'{k:g}: {np.mean(x):.4f} (n={len(x)})' for k, x in sorted(v.items())) + f' -> picked {lr:g}')
        cells = Dd.cells[('adamw', task)]
        spec = {d: Dd.get_net('adamw', task, d, 0)['a_T_spec'] for d, *_ in cells}
        print('   ' + ', '.join(f'{d} lam {l:g} a_T {a:.5g} (SPEC formula {spec[d]:.5g})' for d, l, a, _ in cells))


def dense_table(Dd):
    section('Dense nets per cell (final seeds): test mean, diverged, collapsed (test < chance + 0.10)')
    print('| opt | task | decay | lambda | a_T | nets ok / diverged | collapsed | dense test | R = sum|dW|^2/sum|W0|^2 |')
    print('|---|---|---|---|---|---|---|---|---|')
    tot_div = tot_col = 0
    for opt in ('sgd', 'adamw'):
        for task in TASKS:
            for did, lam, a, lr in Dd.cells[(opt, task)]:
                nets = [Dd.get_net(opt, task, did, s) for s in FINAL]
                div = [s for s, n in zip(FINAL, nets) if n['diverged']]
                ok = [n for n in nets if not n['diverged']]
                col = [n['seed'] for n in ok if n['test'] < CHANCE[task] + 0.10]
                tot_div += len(div)
                tot_col += len(col)
                print(f'| {opt} | {task} | {did} | {lam:g} | {aT_str(a)} | {len(ok)} / {len(div)} | {len(col)} '
                      f'{col if col else ""} | {np.mean([n["test"] for n in ok]):.3f} | '
                      f'{np.mean([n["R"] for n in ok]):.3g} |')
    tdiv = sum(n['diverged'] for (st, *_), n in Dd.net.items() if n['seed'] in TUNE)
    tcol = []
    for (st, opt, task, did, lr, s), n in Dd.net.items():
        if s in TUNE and not n['diverged'] and n['val'] < CHANCE[task] + 0.10:
            tcol.append((st, opt, task, did, lr, s))
    print(f'final seeds: diverged {tot_div}, collapsed {tot_col}; tuning seeds: diverged {tdiv}, collapsed (val) '
          f'{len(tcol)} {tcol}; code errors: {len(Dd.errors)}')


def cell_table(Dd, opt, a, b, rho=0.1, protocol='values', title=''):
    print(f'\n{title}')
    print(f'| task | decay | a_T | {a} | {b} | {a} - {b} mean [CI] wins/n | mark |')
    print('|---|---|---|---|---|---|---|')
    out = {}
    for task in TASKS:
        for did, lam, aT, lr in Dd.cells[(opt, task)]:
            ci = Dd.diff(opt, task, did, a, b, rho, protocol)
            out[(task, did)] = (Dd.nominal[(opt, task, did)], ci, mark(ci), aT)
            print(f'| {task} | {did} | {aT_str(aT)} | {Dd.mean_acc(opt, task, did, a, rho, protocol):.3f} | '
                  f'{Dd.mean_acc(opt, task, did, b, rho, protocol):.3f} | {fmt(ci)} | {mark(ci)} |')
    return out


def he1(Dd, opt='sgd', label='HE1 (primary)'):
    section(f'{label}: Adv_A = acc(seedA) - acc(kfac-W), rho 0.1 greedy, {opt}')
    out = cell_table(Dd, opt, 'seedA', 'kfac-W')
    for task in TASKS:
        cells = {k[1]: v for k, v in out.items() if k[0] == task}
        hurts = [d for d, v in cells.items() if v[2] == 'HURTS']
        line = f'{task}: (a) cells HURTS: {hurts if hurts else "none"}'
        ok = not hurts
        if task == 'digits10':
            need = [d for d, v in cells.items() if v[0] >= 0.3]
            notw = [d for d in need if cells[d][2] != 'WORKS']
            line += f'; (b) cells with nominal a_T >= 0.3: {need}; not WORKS: {notw if notw else "none"}'
            ok = ok and not notw
        print(line + f' -> {"supported" if ok else "not supported"}')
    near = [(k, round(v[1]['mean'], 3), round(v[1]['hi'], 3)) for k, v in out.items()
            if v[1]['mean'] < 0 and v[1]['hi'] < 0]
    print('cells with mean < 0 and CI upper < 0 (mean, CI upper; HURTS needs mean <= -0.5):', near if near else 'none')
    return out


def tiny_aT(Dd):
    section('Diagnostic (added after the runs): seedA vs kfac-W where a_T < 1e-3 (SGD decays 1e-2 and 3e-2)')
    for task in TASKS:
        for did, lam, aT, lr in Dd.cells[('sgd', task)]:
            if aT >= 1e-3:
                continue
            for prot, k2 in (('values', 0.1), ('bytes_int8', 0.05)):
                rs, ts = 0, 0
                for s in FINAL:
                    a = Dd.comp[('grid', 'sgd', task, did, lr, s, prot, 'seedA', k2)]
                    b = Dd.comp[('grid', 'sgd', task, did, lr, s, prot, 'kfac-W', k2)]
                    rs += a['ranks'] == b['ranks']
                    ts += a['test'] == b['test']
                print(f'{task} {did} {prot}: equal ranks {rs}/10, equal test {ts}/10')


def he2(Dd, opt='sgd', label='HE2'):
    section(f'{label}: seedA - seed, rho 0.1 greedy, {opt}. Prediction: WORKS in every cell with a_T <= 0.7')
    out = cell_table(Dd, opt, 'seedA', 'seed')
    for task in TASKS:
        cells = {k[1]: v for k, v in out.items() if k[0] == task}
        need = [d for d, v in cells.items() if v[0] <= 0.7]
        notw = [(d, cells[d][2]) for d in need if cells[d][2] != 'WORKS']
        print(f'{task}: cells with nominal a_T <= 0.7: {need}; not WORKS: {notw if notw else "none"} -> '
              f'{"supported" if not notw else "not supported"}')
    return out


def he3(Dd, opt='sgd', label='HE3'):
    section(f'{label}: c_l vs a_T, hidden layers 0-4, final seeds (non-diverged), {opt}. Prediction: median |c_l - a_T| '
            f'<= 0.1 at every decay')
    print('| task | decay | a_T | nets | median c_l [q25, q75] | median |c_l - a_T| | <= 0.1 | per layer median c_l (0..5) |')
    print('|---|---|---|---|---|---|---|---|')
    pooled = {}
    fails = []
    for task in TASKS:
        for did, lam, aT, lr in Dd.cells[(opt, task)]:
            cs, dev, per = [], [], {l: [] for l in range(6)}
            n = 0
            for s in FINAL:
                if not Dd.ok(opt, task, did, s):
                    continue
                net = Dd.get_net(opt, task, did, s)
                n += 1
                for l in range(6):
                    per[l].append(net['c'][l])
                for l in HIDDEN:
                    cs.append(net['c'][l])
                    dev.append(abs(net['c'][l] - net['a_T']))
            pooled.setdefault(did, []).extend(dev)
            md = float(np.median(dev))
            if md > 0.1:
                fails.append((task, did, round(md, 3)))
            print(f'| {task} | {did} | {aT_str(aT)} | {n} | {np.median(cs):.3f} [{np.quantile(cs, 0.25):.3f}, '
                  f'{np.quantile(cs, 0.75):.3f}] | {md:.3f} | {"yes" if md <= 0.1 else "no"} | '
                  + ' '.join(f'{np.median(per[l]):.2f}' for l in range(6)) + ' |')
    print('per (task, decay) cells with median > 0.1:', fails if fails else 'none',
          '->', 'supported' if not fails else 'not supported')
    pf = [(d, round(float(np.median(v)), 3)) for d, v in pooled.items() if np.median(v) > 0.1]
    print('pooled over tasks per decay id: ' + ', '.join(f'{d} {np.median(v):.3f}' for d, v in pooled.items()))
    print('pooled cells with median > 0.1:', pf if pf else 'none', '->', 'supported' if not pf else 'not supported')
    cell_table(Dd, opt, 'seedC', 'seedA', title=f'seedC - seedA (no prediction), rho 0.1 greedy, {opt}')


def he4(Dd):
    section('HE4 (practical): pick (decay, arm in {kfac-W, seed, seedA}) on val (tuning seeds 100-102, rho 0.1, SGD); '
            'compare with (decay 0, seed) on final-seed test. Prediction: WORKS digits10, UNCLEAR planted and global')
    order = {'kfac-W': 0, 'seed': 1, 'seedA': 2}
    res = {}
    for task in TASKS:
        cand = []
        for did, lam, aT, lr in Dd.cells[('sgd', task)]:
            for arm in order:
                v = [Dd.acc('sgd', task, did, s, arm, field='val') for s in TUNE if Dd.ok('sgd', task, did, s)]
                if len(v) == len(TUNE):
                    cand.append((-float(np.mean(v)), lam, order[arm], did, arm, float(np.mean(v))))
        cand.sort()
        top = cand[0]
        did, arm = top[3], top[4]
        print(f'{task}: top 5 by val: ' + '; '.join(f'({c[3]}, {c[4]}) {c[5]:.4f}' for c in cand[:5]))
        d = []
        for s in FINAL:
            if Dd.ok('sgd', task, did, s) and Dd.ok('sgd', task, 'wd0', s):
                d.append(100 * (Dd.acc('sgd', task, did, s, arm) - Dd.acc('sgd', task, 'wd0', s, 'seed')))
        ci = C.paired_ci(d)
        res[task] = (did, arm, ci)
        dv = [c for c in cand if c[3] == 'wd0' and c[4] == 'seed'][0][5]
        print(f'   pick ({did}, {arm}) val {top[5]:.4f} vs default (wd0, seed) val {dv:.4f}; test pick '
              f'{np.mean([Dd.acc("sgd", task, did, s, arm) for s in FINAL if Dd.ok("sgd", task, did, s)]):.3f} vs '
              f'default {np.mean([Dd.acc("sgd", task, "wd0", s, "seed") for s in FINAL]):.3f}; '
              f'pick - default {fmt(ci)} {mark(ci)}')
    return res


def he5(Dd):
    section('HE5 (AdamW): at lambda 0, Adv_SGD - Adv_Adam paired by seed, Adv = acc(seed) - acc(kfac-W), rho 0.1 '
            'greedy. Prediction: WORKS on digits10')
    for task in TASKS:
        d, a_s, a_a = [], [], []
        for s in FINAL:
            if Dd.ok('sgd', task, 'wd0', s) and Dd.ok('adamw', task, 'aT1', s):
                x = 100 * (Dd.acc('sgd', task, 'wd0', s, 'seed') - Dd.acc('sgd', task, 'wd0', s, 'kfac-W'))
                y = 100 * (Dd.acc('adamw', task, 'aT1', s, 'seed') - Dd.acc('adamw', task, 'aT1', s, 'kfac-W'))
                d.append(x - y)
                a_s.append(x)
                a_a.append(y)
        ci = C.paired_ci(d)
        print(f'{task}: Adv_SGD {np.mean(a_s):+.1f}, Adv_Adam {np.mean(a_a):+.1f}; Adv_SGD - Adv_Adam {fmt(ci)} '
              f'{mark(ci)}; dense test SGD {np.mean(Dd.dense("sgd", task, "wd0")):.3f}, Adam '
              f'{np.mean(Dd.dense("adamw", task, "aT1")):.3f}')
    print('\nRelative 90%-energy rank (erank90 / min(m, n)) at lambda 0, mean over final seeds and the 5 hidden layers '
          '[all 6 layers]:')
    print('| task | opt | dW plain | dW K-FAC-whitened | W plain | W whitened | R = sum|dW|^2/sum|W0|^2 |')
    print('|---|---|---|---|---|---|---|')
    for task in TASKS:
        for opt, did in (('sgd', 'wd0'), ('adamw', 'aT1')):
            nets = [Dd.get_net(opt, task, did, s) for s in FINAL if Dd.ok(opt, task, did, s)]
            v = {}
            for key in ('rerank_dW', 'rerank_kdW', 'rerank_W', 'rerank_kW'):
                h = np.mean([n['layers'][l][key] for n in nets for l in HIDDEN])
                a = np.mean([n['layers'][l][key] for n in nets for l in range(6)])
                v[key] = f'{h:.3f} [{a:.3f}]'
            print(f'| {task} | {opt} | {v["rerank_dW"]} | {v["rerank_kdW"]} | {v["rerank_W"]} | {v["rerank_kW"]} | '
                  f'{np.mean([n["R"] for n in nets]):.3g} |')


def layer_stats(Dd):
    section('Secondary: per-cell layer statistics (final seeds; mean over the 5 hidden layers, then over nets)')
    print('| opt | task | decay | a_T | |R|/|W| | rel erank90 plain dW / R / W | whitened dW / R / W |')
    print('|---|---|---|---|---|---|---|')
    for opt in ('sgd', 'adamw'):
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[(opt, task)]:
                nets = [Dd.get_net(opt, task, did, s) for s in FINAL if Dd.ok(opt, task, did, s)]

                def m(key):
                    vals = [n['layers'][l][key] for n in nets for l in HIDDEN if n['layers'][l][key] is not None]
                    return float(np.mean(vals)) if vals else float('nan')
                print(f'| {opt} | {task} | {did} | {aT_str(aT)} | {m("rel_R"):.3f} | {m("rerank_dW"):.3f} / '
                      f'{m("rerank_R"):.3f} / {m("rerank_W"):.3f} | {m("rerank_kdW"):.3f} / {m("rerank_kR"):.3f} / '
                      f'{m("rerank_kW"):.3f} |')


def secondary(Dd):
    section('Secondary: AdamW decay grid')
    he1(Dd, 'adamw', 'HE1 under AdamW (secondary)')
    he2(Dd, 'adamw', 'HE2 under AdamW (secondary)')
    he3(Dd, 'adamw', 'HE3 under AdamW (secondary)')
    for rho in (0.05, 0.2):
        section(f'Secondary: rho {rho} (values protocol), SGD')
        cell_table(Dd, 'sgd', 'seedA', 'kfac-W', rho, title=f'Adv_A at rho {rho}')
        cell_table(Dd, 'sgd', 'seedA', 'seed', rho, title=f'seedA - seed at rho {rho}')
        cell_table(Dd, 'sgd', 'seed', 'kfac-W', rho, title=f'Adv = seed - kfac-W at rho {rho}')
    section('Secondary: bytes protocol, int8 factors, beta 0.05 (E7b accounting)')
    for opt in ('sgd', 'adamw'):
        print(f'\n{opt}: mean test of kfac-W / seed / seedA / seedC (int8, beta 0.05)')
        print('| task | decay | a_T | kfac-W | seed | seedA | seedC |')
        print('|---|---|---|---|---|---|---|')
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[(opt, task)]:
                print(f'| {task} | {did} | {aT_str(aT)} | ' + ' | '.join(
                    f'{Dd.mean_acc(opt, task, did, a, protocol="bytes_int8"):.3f}' for a in ARMS) + ' |')
        cell_table(Dd, opt, 'seedA', 'kfac-W', protocol='bytes_int8', title=f'{opt} int8: seedA - kfac-W')
        cell_table(Dd, opt, 'seedA', 'seed', protocol='bytes_int8', title=f'{opt} int8: seedA - seed')
    section('Secondary: Adv = seed - kfac-W at rho 0.1 (E7a quantity), SGD and AdamW')
    for opt in ('sgd', 'adamw'):
        cell_table(Dd, opt, 'seed', 'kfac-W', title=f'{opt}: seed - kfac-W, rho 0.1')


def costs(Dd):
    section('Costs')
    for prot in ('values', 'bytes_int8'):
        rows = [r for k, r in Dd.comp.items() if k[0] == 'grid' and r['protocol'] == prot]
        lo = [r['leftover'] for r in rows]
        over = [r for r in rows if r['leftover'] < 0]
        print(f'{prot}: rows {len(rows)}, leftover mean {np.mean(lo):.2f} max {max(lo)}, over budget {len(over)}')
    for task in TASKS:
        r = [x for k, x in Dd.comp.items() if k[0] == 'grid' and k[2] == task and x['seed'] == 0 and k[3] in ('wd0',)
             and x['opt'] == 'sgd']
        bud = sorted({(x['protocol'], x.get('rho', x.get('beta')), x['budget']) for x in r})
        n = Dd.get_net('sgd', task, 'wd0', 0)
        print(f'{task}: dense weight values {n["n_weights"]}, biases {n["n_bias"]}; budgets ' +
              ', '.join(f'{p} {k}: {b}' for p, k, b in bud))
        ib = [x for x in r if x['protocol'] == 'bytes_int8']
        print('   int8 beta 0.05 bytes used (seed 0, decay 0): ' + ', '.join(f'{x["arm"]} {x["bytes"]} (seed bytes '
                                                                          f'{x["seed_bytes"]})' for x in ib))
    nets = list(Dd.net.values())
    steps = sum(n['steps'] for n in nets)
    ts = sum(n.get('total_s', n.get('train_s', 0)) for n in nets)
    print(f'nets trained: {len(nets)} (+ {len(Dd.errors)} errors); optimiser steps {steps}; '
          f'train+measure CPU time {ts / 60:.1f} min (1 thread)')
    times = sorted(r['t'] for r in Dd.rows)
    print('first row', times[0], 'last row', times[-1])
    print('code identities of run rows:', sorted({r['code'] for r in Dd.rows}))


def figure(Dd):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    for opt in ('sgd', 'adamw'):
        for task in TASKS:
            for did, lam, aT, lr in Dd.cells[(opt, task)]:
                a = Dd.diff(opt, task, did, 'seed', 'kfac-W')
                b = Dd.diff(opt, task, did, 'seedA', 'kfac-W')
                rows.append(dict(opt=opt, task=task, decay_id=did, lam=lam, lr=lr, a_T=aT, n=a['n'],
                                 dense_test=float(np.mean(Dd.dense(opt, task, did))),
                                 adv_mean=a['mean'], adv_lo=a['lo'], adv_hi=a['hi'],
                                 advA_mean=b['mean'], advA_lo=b['lo'], advA_hi=b['hi']))
    path = os.path.join(ROOT, 'figures', 'e8a_adv_vs_aT.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    clip = -3.0  # a_T < 1e-3 (SGD decays 1e-2 and 3e-2) is drawn at x = -3 as triangles, not joined by lines
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=False)
    col = {'adv': '#257de0', 'advA': '#f47230'}
    names = {'adv': 'Adv = seed - kfac-W', 'advA': 'Adv_A = seedA - kfac-W'}
    for ax, task in zip(axes, TASKS):
        for opt, ls, hollow in (('sgd', '-', False), ('adamw', '--', True)):
            rr = sorted([r for r in rows if r['task'] == task and r['opt'] == opt], key=lambda r: r['a_T'])
            for key in ('adv', 'advA'):
                lab = f'{names[key]} ({"SGD" if opt == "sgd" else "AdamW"})'
                for part in ('in', 'out'):
                    sel = [r for r in rr if (r['a_T'] >= 1e-3) == (part == 'in')]
                    if not sel:
                        continue
                    x = [math.log10(r['a_T']) if part == 'in' else clip for r in sel]
                    y = [r[f'{key}_mean'] for r in sel]
                    err = [[r[f'{key}_mean'] - r[f'{key}_lo'] for r in sel], [r[f'{key}_hi'] - r[f'{key}_mean'] for r in sel]]
                    ax.errorbar(x, y, yerr=err, color=col[key], ls=ls if part == 'in' else 'none', lw=2,
                                marker='o' if part == 'in' else '<', ms=7, mfc='white' if hollow else col[key],
                                mec=col[key], capsize=2, label=lab if part == 'in' else None)
        ax.axhline(0, color='#888888', lw=1)
        ax.axvline(-2.6, color='#bbbbbb', lw=1, ls=':')
        ax.set_xticks([-3, -2, -1, 0])
        ax.set_xticklabels(['<1e-3', '1e-2', '0.1', '1'])
        ax.set_title(task)
        ax.set_xlabel('a_T, the seed share left in W_T (log scale)')
        ax.grid(alpha=0.25)
    axes[0].set_ylabel('accuracy points (test, rho 0.1, mean, 95% CI)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle('E8a: keeping the seed vs compressing W, by a_T (triangles at <1e-3: SGD decays 1e-2 and 3e-2)')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(ROOT, 'figures', 'e8a_adv_vs_aT.png'), dpi=130)
    print('\nfigure written: figures/e8a_adv_vs_aT.png, data figures/e8a_adv_vs_aT.csv')


def main(argc: int, *argv: str) -> int:
    Dd = Data()
    section('Files and identities')
    print('run files:', [os.path.basename(p) for p in Dd.files])
    print('nets:', len(Dd.net), 'compression rows:', len(Dd.comp), 'errors:', len(Dd.errors))
    print('analysis identity:', C.code_identity(os.path.abspath(__file__)))
    st = C.read_jsonl('e8a_selftest')
    print('selftest rows:', [(r['kind'], r.get('task'), r.get('ok', r.get('equal'))) for r in st])
    check1()
    check2(Dd)
    check3(Dd)
    grids(Dd)
    dense_table(Dd)
    he1(Dd)
    he2(Dd)
    he3(Dd)
    he4(Dd)
    he5(Dd)
    tiny_aT(Dd)
    layer_stats(Dd)
    secondary(Dd)
    costs(Dd)
    if '--fig' in argv:
        figure(Dd)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
