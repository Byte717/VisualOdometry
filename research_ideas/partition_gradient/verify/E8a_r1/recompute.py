"""Reviewer E8a r1: recompute every number in RESULT_E8a.md from the JSONL records, with my own code.

Reads results/e8a_*.jsonl, results/e7a_runs_*.jsonl (check 2), results/e7b_posthoc_final.jsonl (extra int8 check).
Builds every table of the RESULT in the RESULT's own text format and compares it, row by row, with the RESULT
(after removing '**' and backticks). Prints every mismatch. Also checks record integrity (row counts, test fields
absent for tuning seeds, one row per (net, protocol, arm, budget), code identities, budget assertions).

Statistic: common.paired_ci (the protocol's function, ONE list of per-seed differences). Marks re-implemented here
from SPEC_E8 section 0.
Usage: recompute.py   (writes verify/E8a_r1/recompute_tables.md and prints a mismatch summary)
"""
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))
TUNE = [100, 101, 102]
HIDDEN = [0, 1, 2, 3, 4]
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}
SGD_ORDER = ['wd0', 'aT0.9', 'aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']
ADAM_ORDER = ['aT1', 'aT0.7', 'aT0.3', 'aT0.03']
NOMINAL = {'aT0.9': 0.9, 'aT0.7': 0.7, 'aT0.5': 0.5, 'aT0.1': 0.1, 'aT0.03': 0.03, 'aT1': 1.0, 'aT0.3': 0.3}
MISMATCH = []
CHECKED = [0]
EDGE = []


def mark(ci):
    m, lo, hi = ci['mean'], ci['lo'], ci['hi']
    identical = m == 0 and lo == 0 and hi == 0
    for v, thr, name in ((m, 0.5, 'mean vs +0.5'), (m, -0.5, 'mean vs -0.5'), (hi, 0.5, 'hi vs +0.5'),
                         (hi, 0.0, 'hi vs 0'), (lo, 0.0, 'lo vs 0')):
        if abs(v - thr) < 1e-9 and not identical:
            EDGE.append((name, v, ci))
    if m <= -0.5 and hi < 0:
        return 'HURTS'
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def load(name):
    with open(os.path.join(ROOT, 'results', name)) as f:
        return [json.loads(l) for l in f if l.strip()]


# ----------------------------------------------------------------------------------------------- data

class D:
    def __init__(self):
        self.files = {}
        for f in ('e8a_selftest.jsonl', 'e8a_check1.jsonl', 'e8a_grid.jsonl', 'e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl',
                  'e8a_adamtune.jsonl', 'e8a_adam_a.jsonl'):
            self.files[f] = load(f)
        self.net = {}
        self.comp = {}
        self.tune_net = {}
        self.tune_comp = {}
        self.errors = []
        self.codes = Counter()
        for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl', 'e8a_adam_a.jsonl', 'e8a_adamtune.jsonl'):
            for r in self.files[f]:
                self.codes[r['code']] += 1
                if 'error' in r:
                    self.errors.append(r)
                    continue
                tune = f == 'e8a_adamtune.jsonl'
                key = (r['opt'], r['task'], r['decay_id'], r['seed']) + ((r['lr'],) if tune else ())
                if r['kind'] == 'net':
                    d = self.tune_net if tune else self.net
                    assert key not in d, ('dup net', key)
                    d[key] = r
                else:
                    k2 = (r['protocol'], r['arm'], r['rho'] if r['protocol'] == 'values' else r['beta'])
                    d = self.tune_comp if tune else self.comp
                    assert key + k2 not in d, ('dup comp', key + k2)
                    d[key + k2] = r
        self.lr = {}
        for (opt, task, did, s), r in self.net.items():
            self.lr.setdefault((opt, task), set()).add(r['lr'])
        for k, v in self.lr.items():
            assert len(v) == 1, (k, v)
            self.lr[k] = v.pop()

    def aT(self, opt, task, did):
        return self.net[(opt, task, did, 0)]['a_T']

    def ok(self, opt, task, did, s):
        return not self.net[(opt, task, did, s)]['diverged']

    def acc(self, opt, task, did, s, arm, rho=0.1, prot='values', field='test'):
        k2 = rho if prot == 'values' else 0.05
        return self.comp[(opt, task, did, s, prot, arm, k2)][field]

    def diff(self, opt, task, did, a, b, rho=0.1, prot='values'):
        d = [100 * (self.acc(opt, task, did, s, a, rho, prot) - self.acc(opt, task, did, s, b, rho, prot))
             for s in FINAL if self.ok(opt, task, did, s)]
        return C.paired_ci(d)

    def mean(self, opt, task, did, arm, rho=0.1, prot='values'):
        return float(np.mean([self.acc(opt, task, did, s, arm, rho, prot) for s in FINAL if self.ok(opt, task, did, s)]))

    def dense(self, opt, task, did):
        return float(np.mean([self.net[(opt, task, did, s)]['test'] for s in FINAL if self.ok(opt, task, did, s)]))


# ----------------------------------------------------------------------------------------------- RESULT text

def result_lines():
    with open(os.path.join(ROOT, 'RESULT_E8a.md')) as f:
        return [l.rstrip('\n').replace('**', '').replace('`', '') for l in f]


RL = result_lines()


def find_row(prefix_cells, section=None):
    """First RESULT table row whose leading cells equal prefix_cells (stripped)."""
    lo, hi = 0, len(RL)
    if section is not None:
        lo = next(i for i, l in enumerate(RL) if l.startswith(section))
        hi = next((i for i in range(lo + 1, len(RL)) if RL[i].startswith('#') and not RL[i].startswith('####')
                   and i > lo + 1 and RL[i].split(' ')[0].count('#') <= section.split(' ')[0].count('#')), len(RL))
    for l in RL[lo:hi]:
        if not l.startswith('|'):
            continue
        cells = [c.strip() for c in l.strip().strip('|').split('|')]
        if cells[:len(prefix_cells)] == list(prefix_cells):
            return cells
    return None


def cmp_row(tag, mine, prefix, section=None):
    """mine: list of cells (strings) for the whole row; compares with the RESULT row that starts with prefix."""
    CHECKED[0] += 1
    got = find_row(prefix, section)
    if got is None:
        MISMATCH.append((tag, 'row not found in RESULT', prefix, mine))
        return
    if [c.strip() for c in mine] != got:
        MISMATCH.append((tag, 'RESULT: ' + ' | '.join(got), 'MINE:   ' + ' | '.join(mine)))


OUT = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s)


# ----------------------------------------------------------------------------------------------- checks

def integrity(Dd):
    p('## Record integrity')
    want = {'e8a_selftest.jsonl': 7, 'e8a_check1.jsonl': 102, 'e8a_grid.jsonl': 63, 'e8a_sgd_a.jsonl': 3978,
            'e8a_adamtune.jsonl': 459, 'e8a_adam_a.jsonl': 2652, 'e8a_sgd_b.jsonl': 1989}
    for f, n in want.items():
        got = len(Dd.files[f])
        p(f'{f}: {got} rows (RESULT {n})', 'OK' if got == n else 'MISMATCH')
        if got != n:
            MISMATCH.append(('row count', f, got, n))
    nn = len(Dd.net) + len(Dd.tune_net)
    nc = len(Dd.comp) + len(Dd.tune_comp)
    p(f'nets {nn} (RESULT 534), compression rows {nc} (RESULT 8544), error rows {len(Dd.errors)}')
    p('code identities of run rows:', dict(Dd.codes))
    # per net: exactly 12 values rows + 4 int8 rows
    per = Counter()
    for k in list(Dd.comp) + list(Dd.tune_comp):
        per[k[:4] + (k[7:] if len(k) > 7 and not isinstance(k[4], str) else ())] += 1
    bad = []
    for d, comp in ((Dd.net, Dd.comp), (Dd.tune_net, Dd.tune_comp)):
        cnt = Counter()
        for k in comp:
            nk = k[:4] if d is Dd.net else k[:5]
            cnt[nk] += 1
        for k, r in d.items():
            exp = 0 if r['diverged'] else 16
            if cnt[k] != exp:
                bad.append((k, cnt[k]))
    p('nets with a comp-row count other than 16:', bad if bad else 'none')
    # tuning seeds: no test field anywhere
    leak = 0
    tune_rows = 0
    for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl', 'e8a_adam_a.jsonl', 'e8a_adamtune.jsonl'):
        for r in Dd.files[f]:
            if r['seed'] in TUNE:
                tune_rows += 1
                if any(k.startswith('test') and k != 'test_removed' for k in r):
                    leak += 1
            else:
                assert 'test' in r, r
    p(f'tuning-seed rows {tune_rows}; rows with any test field: {leak}')
    if leak:
        MISMATCH.append(('test leak', leak))
    # budgets
    over = [k for k, r in list(Dd.comp.items()) + list(Dd.tune_comp.items())
            if (r['protocol'] == 'values' and r['stored'] > r['budget']) or
            (r['protocol'] == 'bytes_int8' and r['bytes'] > r['budget'])]
    p('rows over budget:', len(over))
    # values-protocol budget recomputed from shapes
    bud_bad = 0
    for k, r in Dd.comp.items():
        if r['protocol'] != 'values':
            continue
        net = Dd.net[k[:4]]
        shapes = [tuple(l['shape']) for l in net['layers']]
        b = sum(max(1, round(r['rho'] * min(m, n))) * (m + n) for m, n in shapes)
        st = sum(x * (m + n) for x, (m, n) in zip(r['ranks'], shapes))
        bud_bad += (b != r['budget']) or (st != r['stored']) or (r['leftover'] != b - st)
        if r['arm'] != 'kfac-W' and False:
            pass
    p('values rows whose budget / stored / leftover disagree with the shapes:', bud_bad)
    ib_bad = 0
    for k, r in Dd.comp.items():
        if r['protocol'] != 'bytes_int8':
            continue
        net = Dd.net[k[:4]]
        shapes = [tuple(l['shape']) for l in net['layers']]
        budget = int(np.floor(0.05 * 4 * sum(m * n for m, n in shapes) + 1e-9))
        sb = {'kfac-W': 0, 'seed': 8, 'seedA': 8, 'seedC': 8 + 4 * len(shapes)}[r['arm']]
        used = sb + sum(x * (m + n + 8) for x, (m, n) in zip(r['ranks'], shapes))
        ib_bad += (budget != r['budget']) or (used != r['bytes']) or (r['seed_bytes'] != sb)
    p('int8 rows whose budget / bytes / seed bytes disagree with the shapes:', ib_bad)


def check1_tab(Dd):
    p('\n## Check 1 table')
    rows = Dd.files['e8a_check1.jsonl']
    tol = 1e-5
    sel = lambda o, dt: [r for r in rows if r['opt'] == o and r['dtype'] == dt]  # noqa: E731
    lines = []
    s64 = [r['max_rel_err'] for r in sel('sgd', 'float64')]
    s32 = [r['max_rel_err'] for r in sel('sgd', 'float32')]
    s32e = [r['max_rel_err'] for r in sel('sgd', 'float32') if r['decay_id'] in ('wd0.001', 'wd0.01')]
    a64 = [r['max_rel_err_spec'] for r in sel('adamw', 'float64')]
    a32 = [r['max_rel_err_spec'] for r in sel('adamw', 'float32')]
    a32f = [r['max_rel_err_f32'] for r in sel('adamw', 'float32')]
    mine = [('SGD, float64', 'recurrence', s64), ('SGD, float32', 'recurrence', s32),
            ("SGD, float32, E7a's decays 1e-3 and 1e-2 only", 'recurrence', s32e),
            ('AdamW, float64', 'SPEC (1 - eta lambda)^T', a64), ('AdamW, float32', 'SPEC (1 - eta lambda)^T', a32),
            ('AdamW, float32', 'fl32(1 - eta lambda)^T', a32f)]
    for name, at, v in mine:
        cells = [name, at, str(len(v)), f'{max(v):.2e}' if max(v) < 10 else f'{max(v):.1f}',
                 f'{sum(x < tol for x in v)}/{len(v)}']
        cmp_row('check1', cells, cells[:2])
        p(' | '.join(cells))


def check2(Dd):
    p('\n## Check 2: E7a reproduction (my own join to results/e7a_runs_*.jsonl)')
    e7 = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'e7a_runs_*.jsonl'))):
        e7 += [json.loads(l) for l in open(f) if l.strip()]
    n7 = defaultdict(list)
    c7 = defaultdict(list)
    for r in e7:
        if 'error' in r:
            continue
        if r['kind'] == 'net':
            n7[(r['task'], r['cfg'], r['seed'])].append(r)
        elif r['alloc'] == 'greedy' and not r.get('explore'):
            c7[(r['task'], r['cfg'], r['seed'], r['rho'], r['arm'])].append(r)
    dup = [k for k, v in n7.items() if len(v) > 1] + [k for k, v in c7.items() if len(v) > 1]
    p('duplicate E7a keys:', len(dup))
    cfg = {'wd0': 'recipe', 'wd0.001': 'wd0.001', 'wd0.01': 'wd0.01', 'wd0.03': 'wd0.03'}
    cnt = Counter()
    tot = Counter()
    for task in TASKS:
        for did, c in cfg.items():
            for s in FINAL:
                n = Dd.net[('sgd', task, did, s)]
                r7 = n7[(task, c, s)][0]
                assert r7['wd'] == n['lam'] and r7['lr'] == n['lr'] and r7['steps'] == n['steps']
                tot['dense'] += 1
                cnt['dense'] += n['test'] == r7['test'] and n['val'] == r7['val']
                for arm, a7 in (('kfac-W', 'kfac-W'), ('seed', 'seed+kfac-dW')):
                    for rho in (0.05, 0.1, 0.2):
                        a = Dd.comp[('sgd', task, did, s, 'values', arm, rho)]
                        b = c7[(task, c, s, rho, a7)][0]
                        k = f'{arm} rho {rho}'
                        tot[k] += 1
                        cnt[k] += a['test'] == b['test'] and a['val'] == b['val'] and a['ranks'] == b['ranks']
    for k in tot:
        p(f'{k}: {cnt[k]}/{tot[k]} equal (test, val, ranks)')
        if cnt[k] != tot[k]:
            MISMATCH.append(('check2', k, cnt[k], tot[k]))


def check3(Dd):
    p('\n## Check 3: seedA == seed at a_T = 1')
    tot = eq = 0
    for d, comp in ((Dd.net, Dd.comp), (Dd.tune_net, Dd.tune_comp)):
        for k, r in comp.items():
            if r['arm'] != 'seedA' or r['a_T'] != 1.0:
                continue
            if r['opt'] == 'adamw' and d is Dd.tune_net:
                continue  # the RESULT counts grid nets only (SGD wd0 and AdamW aT1, 13 seeds each)
            o = comp[k[:-2] + ('seed', k[-1])]
            tot += 1
            eq += r['ranks'] == o['ranks'] and r['val'] == o['val'] and r.get('test') == o.get('test')
    p(f'{eq}/{tot} (RESULT 312/312)')
    if (eq, tot) != (312, 312):
        MISMATCH.append(('check3', eq, tot))
    e7b = [r for r in load('e7b_posthoc_final.jsonl') if r.get('kind') == 'posthoc' and r.get('arm') == 'seed+kfac-dW-q8' and r.get('beta') == 0.05]
    m = {(r['task'], r['seed']): r for r in e7b}
    a = 0
    for task in TASKS:
        for s in FINAL:
            x = Dd.comp[('sgd', task, 'wd0', s, 'bytes_int8', 'seed', 0.05)]
            y = m[(task, s)]
            a += x['test'] == y['test'] and x['ranks'] == y['ranks'] and x['bytes'] == y['bytes']
    p(f'int8 seed vs E7b seed+kfac-dW-q8: {a}/30')


def grids(Dd):
    p('\n## Decay grids')
    for task in TASKS:
        for did in SGD_ORDER:
            r = Dd.net[('sgd', task, did, 0)]
            p(task, did, r['lam'], f"{r['a_T']:.3g}")
        sec = '### Decay grids'
        cells = None
    # digits10/planted share; global separate. The RESULT prints a_T at 3 significant digits.
    for task in ('digits10', 'global'):
        for did in SGD_ORDER:
            if did == 'wd0':
                continue  # not listed in the RESULT's grid tables
            r = Dd.net[('sgd', task, did, 0)]
            # numeric comparison: the RESULT writes 8.8e-5 / 0.900 where Python prints 8.8e-05 / 0.9
            idx = [i for i, l in enumerate(RL) if l.startswith(f'  | {did} |')]
            k = 0 if task == 'digits10' else 1
            CHECKED[0] += 1
            got = [c.strip() for c in RL[idx[k]].strip().strip('|').split('|')] if len(idx) > k else None
            ok = got is not None and float(got[1]) == r['lam'] and \
                abs(float(got[2]) - r['a_T']) <= 0.5 * 10 ** (np.floor(np.log10(r['a_T'])) - 2) * 1.0001
            if not ok:
                MISMATCH.append(('grid', task, 'RESULT', got, 'MINE', [did, r['lam'], r['a_T']]))
    # AdamW lr pick
    for task in TASKS:
        v = {lr: np.mean([r['val'] for k, r in Dd.tune_net.items() if k[1] == task and k[4] == lr])
             for lr in (3e-4, 1e-3, 3e-3)}
        n = {lr: sum(1 for k in Dd.tune_net if k[1] == task and k[4] == lr) for lr in v}
        best = max(v.items(), key=lambda x: (x[1], -x[0]))[0]
        assert Dd.lr[('adamw', task)] == best, (task, best)
        mine = [task, ' / '.join(f'{v[lr]:.4f}' for lr in (3e-4, 1e-3, 3e-3)), {3e-4: '3e-4', 1e-3: '1e-3', 3e-3: '3e-3'}[best]]
        p('adam lr pick', mine, 'n per lr', n)
        idx = [i for i, l in enumerate(RL) if l.startswith(f'  | {task} | 0.')]
        CHECKED[0] += 1
        got = [c.strip() for c in RL[idx[0]].strip().strip('|').split('|')] if idx else None
        if got != mine:
            MISMATCH.append(('adam lr pick', got, mine))
        # all tuning nets: lambda 0, test removed
        for k, r in Dd.tune_net.items():
            assert r['lam'] == 0.0 and 'test' not in r
    for task in TASKS:
        lams, ats = [], []
        for did in ADAM_ORDER[1:]:
            r = Dd.net[('adamw', task, did, 0)]
            lams.append(f"{r['lam']:.3g}")
            ats.append(f"{r['a_T']:.3f}" if r['a_T'] > 0.1 else f"{r['a_T']:.4f}")
        mine = [task, ' / '.join(lams), ' / '.join(ats)]
        p('adam lambda', mine)
        idx = [i for i, l in enumerate(RL) if l.startswith(f'  | {task} | ') and ' / ' in l and 'e-' not in l.split('|')[2]]
        CHECKED[0] += 1
        got = None
        for i in idx:
            c = [x.strip() for x in RL[i].strip().strip('|').split('|')]
            if len(c) == 3 and c[1].count('/') == 2 and not c[1].startswith('0.9'):
                got = c
        if got != mine:
            MISMATCH.append(('adam lambda', got, mine))


def aTs(a):
    return f'{a:.3g}'


def he1(Dd):
    p('\n## HE1')
    res = {}
    for task in TASKS:
        for did in SGD_ORDER:
            ci = Dd.diff('sgd', task, did, 'seedA', 'kfac-W')
            mk = mark(ci)
            res[(task, did)] = (ci, mk)
            cells = [task, did, aTs(Dd.aT('sgd', task, did)), f"{Dd.dense('sgd', task, did):.3f}",
                     f"{Dd.mean('sgd', task, did, 'seedA'):.3f}", f"{Dd.mean('sgd', task, did, 'kfac-W'):.3f}", fmt(ci), mk]
            cmp_row('HE1', cells, cells[:2], '### HE1')
            p(' | '.join(cells))
    for task in TASKS:
        hurts = [d for d in SGD_ORDER if res[(task, d)][1] == 'HURTS']
        line = f'{task}: HURTS cells {hurts}'
        ok = not hurts
        if task == 'digits10':
            need = [d for d in SGD_ORDER if Dd.aT('sgd', task, d) >= 0.3]  # literal exact a_T
            need_nom = [d for d in SGD_ORDER if NOMINAL.get(d, Dd.aT('sgd', task, d)) >= 0.3]
            notw = [d for d in need if res[(task, d)][1] != 'WORKS']
            line += f'; (b) literal cells {need} nominal {need_nom}; not WORKS {notw}'
            ok = ok and not notw
        p(line, '->', 'supported' if ok else 'not supported')
    near = [(k, round(v[0]['mean'], 3), round(v[0]['hi'], 3)) for k, v in res.items() if v[0]['mean'] < 0 and v[0]['hi'] < 0]
    p('negative cells with CI upper < 0:', near)
    return res


def he2(Dd, opt='sgd', order=SGD_ORDER):
    p(f'\n## HE2 {opt}')
    res = {}
    for task in TASKS:
        for did in order:
            ci = Dd.diff(opt, task, did, 'seedA', 'seed')
            res[(task, did)] = (ci, mark(ci))
    for task in TASKS:
        lit = [d for d in order if Dd.aT(opt, task, d) <= 0.7]
        nom = [d for d in order if NOMINAL.get(d, Dd.aT(opt, task, d)) <= 0.7]
        for name, cells in (('literal', lit), ('nominal', nom)):
            notw = [(d, res[(task, d)][1]) for d in cells if res[(task, d)][1] != 'WORKS']
            p(f'{task} {name} cells {cells}: not WORKS {notw} ->', 'supported' if not notw else 'not supported')
    if opt == 'sgd':
        # compare with the pivot table: cells "mean [lo, hi] w/n MARK"
        pat = re.compile(r'([+-]\d+\.\d)(?: \[([+-]\d+\.\d), ([+-]\d+\.\d)\])?(?: (\d+)/(\d+))? (WORKS|FAILS|UNCLEAR|HURTS)')
        for did in order:
            got = find_row([did], '### HE2')
            CHECKED[0] += 1
            for i, task in enumerate(TASKS):
                ci, mk = res[(task, did)]
                m = pat.search(got[2 + i]) if got else None
                if m is None:
                    MISMATCH.append(('HE2', did, task, 'unparsed', got))
                    continue
                mine = (f"{ci['mean']:+.1f}", f"{ci['lo']:+.1f}", f"{ci['hi']:+.1f}", str(ci['wins']), str(ci['n']), mk)
                theirs = m.groups()
                for a, b in zip(mine, theirs):
                    if b is not None and a != b:
                        MISMATCH.append(('HE2', did, task, 'RESULT', theirs, 'MINE', mine))
                        break
            # a_T column
            a = [Dd.aT(opt, t, did) for t in TASKS]
            p(did, ' | '.join(fmt(res[(t, did)][0]) + ' ' + res[(t, did)][1] for t in TASKS), ' a_T', [f'{x:.3g}' for x in a])
    return res


def he3(Dd):
    p('\n## HE3')
    fails = []
    pooled = defaultdict(list)
    for did in SGD_ORDER:
        cells = []
        for task in TASKS:
            cs, dev = [], []
            for s in FINAL:
                if not Dd.ok('sgd', task, did, s):
                    continue
                n = Dd.net[('sgd', task, did, s)]
                assert n['c'] == [l['c'] for l in n['layers']]
                for l in HIDDEN:
                    cs.append(n['c'][l])
                    dev.append(abs(n['c'][l] - n['a_T']))
            pooled[did] += dev
            md = float(np.median(dev))
            if md > 0.1:
                fails.append((task, did, round(md, 3)))
            cells.append(f'{np.median(cs):.3f} / {md:.3f}')
        got = find_row([did], '### HE3') or find_row([did + ' (a_T 1)'], '### HE3') or \
            next((find_row([x], '### HE3') for x in [l.strip().strip('|').split('|')[0].strip() for l in RL
                                                       if l.startswith(f'| {did} (')]), None)
        CHECKED[0] += 1
        if got is not None:
            got = [g.split(' (')[0] for g in got]  # drop annotations such as '(degenerate: W ~ 0)'
        if got is None or got[1:4] != cells:
            MISMATCH.append(('HE3', did, 'RESULT', got, 'MINE', cells))
        p(did, cells)
    p('cells > 0.1:', len(fails), 'of', 27)
    p('pooled:', {d: round(float(np.median(v)), 3) for d, v in pooled.items()})
    # other hidden-layer definitions (sensitivity): layers 1-4 only, and all 6 layers
    for name, Ls in (('layers 1-4', [1, 2, 3, 4]), ('all 6 layers', [0, 1, 2, 3, 4, 5])):
        n_ok = 0
        for task in TASKS:
            for did in SGD_ORDER:
                dev = [abs(Dd.net[('sgd', task, did, s)]['c'][l] - Dd.aT('sgd', task, did)) for s in FINAL for l in Ls]
                n_ok += np.median(dev) <= 0.1
        p(f'sensitivity {name}: cells with median <= 0.1: {n_ok}/27')
    # seedC - seedA summary
    for task in TASKS:
        p(task, 'seedC - seedA:', [(d, round(Dd.diff('sgd', task, d, 'seedC', 'seedA')['mean'], 1),
                                    mark(Dd.diff('sgd', task, d, 'seedC', 'seedA'))) for d in SGD_ORDER])


def he4(Dd):
    p('\n## HE4')
    order = {'kfac-W': 0, 'seed': 1, 'seedA': 2}
    for task in TASKS:
        cand = []
        for did in SGD_ORDER:
            lam = Dd.net[('sgd', task, did, 100)]['lam']
            for arm in order:
                v = [Dd.acc('sgd', task, did, s, arm, field='val') for s in TUNE if Dd.ok('sgd', task, did, s)]
                assert len(v) == 3
                cand.append((-float(np.mean(v)), lam, order[arm], did, arm, float(np.mean(v))))
        cand.sort()
        top = cand[0]
        ties = [c for c in cand if c[0] == top[0]]
        did, arm = top[3], top[4]
        d = [100 * (Dd.acc('sgd', task, did, s, arm) - Dd.acc('sgd', task, 'wd0', s, 'seed')) for s in FINAL]
        ci = C.paired_ci(d)
        dv = [c for c in cand if c[3] == 'wd0' and c[4] == 'seed'][0][5]
        tp = np.mean([Dd.acc('sgd', task, did, s, arm) for s in FINAL])
        td = np.mean([Dd.acc('sgd', task, 'wd0', s, 'seed') for s in FINAL])
        p(f'{task}: pick ({did}, {arm}) val {top[5]:.4f}; ties {[(c[3], c[4]) for c in ties]}; default val {dv:.4f};'
          f' test {tp:.3f} / {td:.3f}; {fmt(ci)} {mark(ci)}; top5 {[(c[3], c[4], round(c[5], 4)) for c in cand[:5]]}')
        got = find_row([task], '### HE4')
        CHECKED[0] += 1
        mine = (f'{dv:.4f}', f'{tp:.3f} / {td:.3f}', fmt(ci), mark(ci))
        if got is None or tuple(got[2:6]) != mine or f'({did}, {arm}) {top[5]:.4f}' not in got[1]:
            MISMATCH.append(('HE4', task, 'RESULT', got, 'MINE', (did, arm, f'{top[5]:.4f}') + mine))
        # the pick without collapsed tuning nets (sensitivity)


def he5(Dd):
    p('\n## HE5')
    for task in TASKS:
        x = [100 * (Dd.acc('sgd', task, 'wd0', s, 'seed') - Dd.acc('sgd', task, 'wd0', s, 'kfac-W')) for s in FINAL]
        y = [100 * (Dd.acc('adamw', task, 'aT1', s, 'seed') - Dd.acc('adamw', task, 'aT1', s, 'kfac-W')) for s in FINAL]
        ci = C.paired_ci([a - b for a, b in zip(x, y)])
        mine = [task, f"{Dd.dense('sgd', task, 'wd0'):.3f} / {Dd.dense('adamw', task, 'aT1'):.3f}",
                f'{np.mean(x):+.1f}', f'{np.mean(y):+.1f}', fmt(ci)]
        got = find_row([task], '### HE5')
        CHECKED[0] += 1
        if got is None or got[:5] != mine or not got[5].startswith(mark(ci)):
            MISMATCH.append(('HE5', 'RESULT', got, 'MINE', mine + [mark(ci)]))
        p(mine, mark(ci))
    for task in TASKS:
        for opt, did, name in (('sgd', 'wd0', 'SGD'), ('adamw', 'aT1', 'Adam')):
            nets = [Dd.net[(opt, task, did, s)] for s in FINAL]
            cells = [task, name]
            for key in ('rerank_dW', 'rerank_kdW', 'rerank_W', 'rerank_kW'):
                h = np.mean([n['layers'][l][key] for n in nets for l in HIDDEN])
                a = np.mean([n['layers'][l][key] for n in nets for l in range(6)])
                cells.append(f'{h:.3f} [{a:.3f}]')
            cells.append(f"{np.mean([n['R'] for n in nets]):.3g}")
            # independent: erank from the stored erank fields where present
            got = find_row(cells[:2], '### HE5')
            CHECKED[0] += 1
            if got != cells:
                MISMATCH.append(('HE5 erank', 'RESULT', got, 'MINE', cells))
            p(' | '.join(cells))


def sec41(Dd):
    p('\n## 4.1 AdamW grid')
    he2(Dd, 'adamw', ADAM_ORDER)
    for task in TASKS:
        for did in ADAM_ORDER:
            a = Dd.aT('adamw', task, did)
            ca = Dd.diff('adamw', task, did, 'seedA', 'kfac-W')
            cb = Dd.diff('adamw', task, did, 'seedA', 'seed')
            cc = Dd.diff('adamw', task, did, 'seed', 'kfac-W')
            dev = [abs(Dd.net[('adamw', task, did, s)]['c'][l] - a) for s in FINAL for l in HIDDEN]
            dense = Dd.dense('adamw', task, did)
            cells = [task, did, f'{dense:.3f}', f"{ca['mean']:+.1f} [{ca['lo']:+.1f}, {ca['hi']:+.1f}] {mark(ca)}",
                     f"{cb['mean']:+.1f} [{cb['lo']:+.1f}, {cb['hi']:+.1f}] {mark(cb)}", f"{cc['mean']:+.1f} {mark(cc)}",
                     f'{np.median(dev):.3f}']
            # the RESULT writes "aT1 (1)" for digits10 and omits a few CIs on identical cells: compare numbers only
            got = None
            for l in RL:
                if l.startswith(f'| {task} | {did}') and l.count('|') == 8:
                    got = [c.strip() for c in l.strip().strip('|').split('|')]
            CHECKED[0] += 1
            nums_mine = re.findall(r'[+-]?\d+\.\d+|WORKS|FAILS|UNCLEAR|HURTS', ' '.join(cells[2:]))
            nums_got = re.findall(r'[+-]?\d+\.\d+|WORKS|FAILS|UNCLEAR|HURTS', ' '.join(got[2:])) if got else None
            if got is None:
                MISMATCH.append(('4.1', task, did, 'row not found'))
            else:
                # identical cells are abbreviated in the RESULT ("+0.0 FAILS"), so compare as a subsequence
                it = iter(nums_mine)
                if not all(any(x == y for y in it) for x in nums_got):
                    MISMATCH.append(('4.1', 'RESULT', got, 'MINE', cells))
            p(' | '.join(cells), f'(a_T {a:.5f})')


def sec42(Dd):
    p('\n## 4.2 other rho')
    L = {'WORKS': 'W', 'FAILS': 'F', 'UNCLEAR': 'U', 'HURTS': 'H'}
    for did in SGD_ORDER:
        cols = []
        for a, b, rho in (('seedA', 'kfac-W', 0.05), ('seedA', 'kfac-W', 0.2), ('seedA', 'seed', 0.05), ('seedA', 'seed', 0.2)):
            parts = []
            for task in TASKS:
                ci = Dd.diff('sgd', task, did, a, b, rho)
                s = f"{ci['mean']:+.1f}" if not (ci['mean'] == 0 and ci['lo'] == 0 and ci['hi'] == 0) else '0'
                parts.append(f'{s} {L[mark(ci)]}')
            cols.append(' / '.join(parts))
        cells = [did] + cols
        cmp_row('4.2', cells, [did], '### 4.2')
        p(' | '.join(cells))
    # the claim: at rho 0.2 on planted and global every paired difference among the three arms has |mean| < 0.5
    worst = 0
    for task in ('planted', 'global'):
        for did in SGD_ORDER:
            for a, b in (('seedA', 'kfac-W'), ('seedA', 'seed'), ('seed', 'kfac-W')):
                ci = Dd.diff('sgd', task, did, a, b, 0.2)
                worst = max(worst, abs(ci['mean']))
                if abs(ci['mean']) >= 0.5 or mark(ci) not in ('FAILS', 'UNCLEAR'):
                    p('  rho 0.2 claim broken:', task, did, a, b, fmt(ci), mark(ci))
    p('rho 0.2 planted/global: max |mean| over the three pairs', round(worst, 3))
    for task in TASKS:
        for did in SGD_ORDER:
            ci = Dd.diff('sgd', task, did, 'seedA', 'kfac-W', 0.05)
            if mark(ci) == 'HURTS':
                p('  rho 0.05 Adv_A HURTS:', task, did, fmt(ci))


def sec43(Dd):
    p('\n## 4.3 int8')
    L = {'WORKS': 'W', 'FAILS': 'F', 'UNCLEAR': 'U', 'HURTS': 'H'}

    def z(ci):
        return '0' if (ci['mean'] == 0 and ci['lo'] == 0 and ci['hi'] == 0) else f"{ci['mean']:+.1f}"
    for did in SGD_ORDER:
        cells = [did]
        for task in TASKS:
            cells.append('/'.join(f"{Dd.mean('sgd', task, did, a, prot='bytes_int8'):.3f}".lstrip('0')
                                  for a in ('kfac-W', 'seed', 'seedA', 'seedC')))
            a = Dd.diff('sgd', task, did, 'seedA', 'kfac-W', prot='bytes_int8')
            b = Dd.diff('sgd', task, did, 'seedA', 'seed', prot='bytes_int8')
            cells.append(f'{z(a)} {L[mark(a)]}, {z(b)} {L[mark(b)]}')
        cmp_row('4.3', cells, [did], '### 4.3')
        p(' | '.join(cells))
    for task in TASKS:
        a = [Dd.diff('adamw', task, d, 'seedA', 'kfac-W', prot='bytes_int8') for d in ADAM_ORDER]
        b = [Dd.diff('adamw', task, d, 'seedA', 'seed', prot='bytes_int8') for d in ADAM_ORDER]
        cells = [task, ', '.join(f'{z(c)} {L[mark(c)]}' for c in a), ', '.join(f'{z(c)} {L[mark(c)]}' for c in b)]
        got = None
        for l in RL:
            if l.startswith(f'| {task} | ') and l.count(',') >= 6:
                got = [c.strip() for c in l.strip().strip('|').split('|')]
        CHECKED[0] += 1
        if got != cells:
            MISMATCH.append(('4.3 adamw', 'RESULT', got, 'MINE', cells))
        p(' | '.join(cells))
    # the worked example
    for s in [0]:
        k = Dd.comp[('sgd', 'digits10', 'wd0.01', s, 'bytes_int8', 'kfac-W', 0.05)]
        a = Dd.comp[('sgd', 'digits10', 'wd0.01', s, 'bytes_int8', 'seedA', 0.05)]
        p('example digits10 wd0.01 seed 0: kfac-W bytes', k['bytes'], k['ranks'], '; seedA bytes', a['bytes'], a['ranks'],
          'budget', a['budget'])
    for task in TASKS:
        r = {a: Dd.comp[('sgd', task, 'wd0', 0, 'bytes_int8', a, 0.05)] for a in ('kfac-W', 'seed', 'seedA', 'seedC')}
        p('int8 bytes seed 0 decay 0', task, {a: (x['bytes'], x['seed_bytes'], x['budget']) for a, x in r.items()})


def sec44(Dd):
    p('\n## 4.4 layer stats')
    for task in TASKS:
        cells = [task]
        for did in ('wd0', 'wd0.03'):
            nets = [Dd.net[('sgd', task, did, s)] for s in FINAL if Dd.ok('sgd', task, did, s)]
            v = [np.mean([n['layers'][l][k] for n in nets for l in HIDDEN]) for k in ('rerank_dW', 'rerank_R', 'rerank_W')]
            cells.append(' / '.join(f'{x:.3f}' for x in v))
        p(' | '.join(cells))
        got = find_row([task], '### 4.4')
        CHECKED[0] += 1
        if got is None or got[1] != cells[1] or (task != 'global' and got[2] != cells[2]):
            MISMATCH.append(('4.4', 'RESULT', got, 'MINE', cells))
    # whitened range claim: all three matrices between 0.044 and 0.090 in every SGD cell except three
    rng = []
    for task in TASKS:
        for did in SGD_ORDER:
            nets = [Dd.net[('sgd', task, did, s)] for s in FINAL]
            v = [float(np.mean([n['layers'][l][k] for n in nets for l in HIDDEN])) for k in ('rerank_kdW', 'rerank_kR', 'rerank_kW')]
            rng.append((task, did, [round(x, 3) for x in v]))
    excl = {('planted', 'wd0.03'), ('global', 'wd0.01'), ('global', 'wd0.03')}
    inside = [x for t, d, v in rng if (t, d) not in excl for x in v]
    p(f'whitened rel erank90 (hidden means) outside the three excluded cells: min {min(inside):.3f} max {max(inside):.3f}')
    for t, d, v in rng:
        if (t, d) not in excl and (max(v) > 0.090 or min(v) < 0.044):
            p('   outside [0.044, 0.090]:', t, d, v)
    # R stays as low rank as dW at decay 0 or lower (plain), in every SGD cell except global wd0.03
    for task in TASKS:
        base = np.mean([Dd.net[('sgd', task, 'wd0', s)]['layers'][l]['rerank_dW'] for s in FINAL for l in HIDDEN])
        for did in SGD_ORDER:
            r = np.mean([Dd.net[('sgd', task, did, s)]['layers'][l]['rerank_R'] for s in FINAL for l in HIDDEN])
            if r > base + 1e-12:
                p('   R plain erank above decay-0 dW:', task, did, round(float(r), 3), '>', round(float(base), 3))
    for task in TASKS:
        p('rel_R', task, [round(float(np.mean([Dd.net[('sgd', task, d, s)]['layers'][l]['rel_R'] for s in FINAL
                                               for l in HIDDEN if Dd.net[('sgd', task, d, s)]['layers'][l]['rel_R'] is not None])), 3)
                          for d in SGD_ORDER])


def costs(Dd):
    p('\n## 5 costs, 6 failures')
    for prot in ('values', 'bytes_int8'):
        rows = [r for r in Dd.comp.values() if r['protocol'] == prot]
        lo = [r['leftover'] for r in rows]
        p(prot, 'rows', len(rows), 'leftover mean', round(float(np.mean(lo)), 2), 'max', max(lo))
    nets = list(Dd.net.values()) + list(Dd.tune_net.values())
    p('nets', len(nets), 'SGD', sum(n['opt'] == 'sgd' for n in nets), 'Adam grid',
      sum(n['opt'] == 'adamw' for n in Dd.net.values()), 'Adam tune', len(Dd.tune_net), 'steps', sum(n['steps'] for n in nets))
    p('CPU minutes', round(sum(n.get('total_s', n['train_s']) for n in nets) / 60, 1))
    allrows = [r for f in ('e8a_sgd_a.jsonl', 'e8a_sgd_b.jsonl', 'e8a_adam_a.jsonl', 'e8a_adamtune.jsonl') for r in Dd.files[f]]
    ts = sorted(r['t'] for r in allrows)
    p('first', ts[0], 'last', ts[-1])
    div = [k for k, n in list(Dd.net.items()) + list(Dd.tune_net.items()) if n['diverged']]
    p('diverged', len(div))
    col = [(k[0], k[1], k[2], k[3]) for k, n in Dd.net.items() if k[3] in FINAL and n['test'] < CHANCE[k[1]] + 0.10]
    p('collapsed final', len(col), col)
    tcol = [(k[0], k[1], k[2], k[3]) for k, n in list(Dd.net.items()) if k[3] in TUNE and n['val'] < CHANCE[k[1]] + 0.10]
    tcol += [k for k, n in Dd.tune_net.items() if n['val'] < CHANCE[k[1]] + 0.10]
    p('collapsed tune (val)', len(tcol), tcol)
    # W ~ 0 in global wd0.03?
    g = [max(l['norm_W'] for l in Dd.net[('sgd', 'global', 'wd0.03', s)]['layers']) for s in FINAL]
    p('global wd0.03 max layer |W|_F over seeds', max(g))


def main(argc: int, *argv: str) -> int:
    Dd = D()
    integrity(Dd)
    check1_tab(Dd)
    check2(Dd)
    check3(Dd)
    grids(Dd)
    he1(Dd)
    he2(Dd)
    he3(Dd)
    he4(Dd)
    he5(Dd)
    sec41(Dd)
    sec42(Dd)
    sec43(Dd)
    sec44(Dd)
    costs(Dd)
    p('\n## EDGE cases (a mark statistic within 1e-9 of a threshold):', EDGE if EDGE else 'none')
    p(f'\n## MISMATCHES: {len(MISMATCH)} (rows / items compared: {CHECKED[0]})')
    for m in MISMATCH:
        p('  ', m)
    with open(os.path.join(HERE, 'recompute_tables.md'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
