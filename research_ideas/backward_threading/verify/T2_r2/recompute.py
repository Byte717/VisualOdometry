"""Review round 2 of RESULT_T2.md: independent recomputation of the RESULT's numbers from the T2 JSONL files.

Own code: no t2_* module is imported. Picks use exact fractions (accuracy x split size), so ties are exact.
Bootstrap: common.paired_ci (frozen shared test bed), the SPEC's statistic. Parameters and MACs are counted with
my own closed formulas. Every check prints one line; mismatches are marked 'MISMATCH'. A summary is printed last.

Symbols. d = per-seed paired difference in accuracy points (100 x accuracy); CI string 'mean [lo, hi] w/n'.

Usage: cd verify/T2_r2 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py > recompute.log
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # backward_threading
RES = os.path.join(ROOT, 'results')
SUP = os.path.join(RES, 'superseded')
PG = os.path.join(os.path.dirname(ROOT), 'partition_gradient', 'code')
sys.path.insert(0, PG)
import common as C  # noqa: E402

TASKS = ['planted', 'global', 'digits2', 'digits10']
TUNE = [100, 101, 102]
FINAL = list(range(10))
FRESH = list(range(10, 20))
ARMS = ['loop', 'plain-same', 'plain-param', 'plain-flop', 'plain-train']
W = {'mlp64': 64, 'mlp32': 32}
D_IN = {'planted': 20, 'global': 20, 'digits2': 64, 'digits10': 64}
N_OUT = {'planted': 1, 'global': 1, 'digits2': 1, 'digits10': 10}
N_VAL = {'planted': 3000, 'global': 3000, 'digits2': 359, 'digits10': 359}
N_TR = {'planted': 6000, 'global': 6000, 'digits2': 1078, 'digits10': 1078}
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}

N_CHECK = 0
N_NUM = 0
BAD = []


def chk(label, claimed, got, nnum=1):
    """claimed and got are compared as given (strings or numbers)."""
    global N_CHECK, N_NUM
    N_CHECK += 1
    N_NUM += nnum
    ok = claimed == got
    if not ok:
        BAD.append((label, claimed, got))
    print(f"{'ok      ' if ok else 'MISMATCH'} {label}: RESULT {claimed!r} | recomputed {got!r}")
    return ok


def note(s):
    print('  ' + s)


def load(pattern, folder=RES):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


# ----------------------------------------------------------------------------- my own cost formulas

def pairs(v):
    lo = 2 if v in ('rep', 'add') else 1
    return [(i, j) for i in range(lo, 6) for j in range(i + 1, 6)]


CONFIGS = [(v, i, j, T) for v in ('rep', 'add', 'lin', 'mlp') for (i, j) in pairs(v) for T in (2, 3, 4)]


def key(c):
    return f'{c[0]}_{c[1]}{c[2]}_T{c[3]}'


def parse(k):
    v, ij, t = k.split('_')
    return (v, int(ij[0]), int(ij[1]), int(t[1:]))


def plain_cost(d, w, k, o):
    params = d * w + w + (k - 1) * (w * w + w) + w * o + o
    macs = d * w + (k - 1) * w * w + w * o
    return params, macs


def path_params(d, w, c):
    v, i, j, T = c
    du = d if i == 1 else w
    return {'rep': 0, 'add': 1, 'lin': w * du, 'mlp': (w * w + w) + (w * du + du)}[v]


def loop_cost(d, w, c, o):
    v, i, j, T = c
    du = d if i == 1 else w
    base_p, _ = plain_cost(d, w, 5, o)
    ins = [d] + [w] * 4
    lay = [ins[k] * w for k in range(5)]                 # hidden layer k+1 MACs
    pre = sum(lay[:i - 1])
    blk = sum(lay[i - 1:j])
    post = sum(lay[j:])
    path = {'rep': 0, 'add': 0, 'lin': w * du, 'mlp': w * w + w * du}[v]
    return base_p + path_params(d, w, c), pre + T * blk + (T - 1) * path + post + w * o


def n_extra(d, w, c):
    return int(round(path_params(d, w, c) / (w * w + w)))


def flop_formula(c):
    v, i, j, T = c
    return 5 + (T - 1) * (j - i + 1 + P_PATH[v])


def flop_closest(d, w, c, o):
    if c[1] >= 2:
        return flop_formula(c)
    tgt = loop_cost(d, w, c, o)[1]
    return min(range(1, 80), key=lambda k: (abs(plain_cost(d, w, k, o)[1] - tgt), plain_cost(d, w, k, o)[1]))


def ctl_depth(task, w, c, arm):
    d = D_IN[task]
    if arm == 'plain-same':
        return 5
    if arm in ('plain-param', 'plain-train'):
        return 5 + n_extra(d, w, c)
    if arm == 'plain-flop':
        return flop_closest(d, w, c, N_OUT[task])
    raise ValueError(arm)


# ----------------------------------------------------------------------------- exact picks

def frac(acc, n):
    x = acc * n
    if abs(x - round(x)) < 1e-3:
        return Fraction(int(round(x)), n)
    for ch in (Fraction(1, 10), Fraction(1, 2)):
        if abs(acc - float(ch)) < 1e-7:
            return ch
    raise ValueError((acc, n))


def chance(task):
    return Fraction(1, 10) if task == 'digits10' else Fraction(1, 2)


def pick_recipe(rows, task, metric='val', n=None):
    n = n or (N_VAL[task] if metric == 'val' else N_TR[task])
    by = defaultdict(dict)
    for r in rows:
        by[(r['lr'], r['steps'])][r['seed']] = r
    tab = {}
    for k, rs in by.items():
        tab[k] = sum((frac(rs[s][metric], n) if s in rs else chance(task)) for s in TUNE) / 3
    m = max(tab.values())
    best = min([k for k in tab if tab[k] == m], key=lambda k: (k[1], k[0]))
    return best, tab


def pick_stage1(rows, task, metric='val', n=None):
    n = n or N_VAL[task]
    by = defaultdict(dict)
    for r in rows:
        by[r['cfg']][r['seed']] = r
    order = {key(c): k for k, c in enumerate(CONFIGS)}
    tab, macs = {}, {}
    for k in order:
        rs = by.get(k, {})
        tab[k] = sum((frac(rs[s][metric], n) if s in rs else chance(task)) for s in TUNE) / 3
        macs[k] = next(iter(rs.values()))['macs'] if rs else 0
    m = max(tab.values())
    best = min([k for k in tab if tab[k] == m], key=lambda k: (macs[k], order[k]))
    return best, tab


def pct(x, nd=2):
    return f'{100 * float(x):.{nd}f}'


# ----------------------------------------------------------------------------- statistics

def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def pdiff(A, B, seeds=None):
    """A, B: dict seed -> accuracy. d = 100 (A - B)."""
    ss = sorted(set(A) & set(B))
    if seeds is not None:
        ss = [s for s in ss if s in seeds]
    return C.paired_ci([100 * (A[s] - B[s]) for s in ss]), ss


def chk_ci(label, claimed, ci):
    chk(label, claimed, fmt(ci), nnum=5)


def chk_mark(label, claimed, ci):
    chk(label + ' mark', claimed, mark(ci))


# ----------------------------------------------------------------------------- data

ALL = [r for r in load('t2_*.jsonl') if 'phase' in r]
CHECKROWS = load('t2_check.jsonl')


def ph(phase, arch=None):
    return [r for r in ALL if r['phase'] == phase and (arch is None or r['arch'] == arch)]


def by_seed(rows, task, arm, metric='test', field='task'):
    return {r['seed']: r[metric] for r in rows if r[field] == task and r['arm'] == arm}


def runs(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg'), r['lr'], r['seed'], r.get('run_steps'),
           r.get('width'), r.get('depth'))].append(r)
    out = []
    for k, q in g.items():
        last = max(q, key=lambda r: r['steps'])
        div = any(r['diverged'] for r in q)
        ch = 0.1 if r_task(last) == 'digits10' else 0.5
        out.append(dict(k=k, phase=k[0], arch=k[1], task=k[2], arm=k[3], lr=k[5], seed=k[6], rows=q, div=div,
                        col=(not div) and last['train'] < ch + 0.05, last=last,
                        div_step=max((r.get('diverged_step') or 0) for r in q)))
    return out


def r_task(r):
    return r['task']


# ============================================================================= checks

def s_integrity():
    print('\n## Integrity: errors, duplicates, test reads, seeds, finite flags')
    chk('error rows in current T2 files', 0, sum('error' in r for r in ALL))
    tune = [r for r in ALL if r['phase'] in ('recipe', 'stage1', 'stage2', 'cap-recipe', 'cap-stage1', 'cap-stage2',
                                             'xstage2')]
    chk('tuning rows with a test value (must be 0)', 0, sum(r['test'] is not None for r in tune))
    chk('tuning rows with a seed outside 100-102', 0, sum(r['seed'] not in TUNE for r in tune))
    for phase, seeds in (('final', FINAL), ('fresh', FRESH), ('cap-final', FINAL), ('frontier', list(range(5))),
                         ('xfinal', FINAL + FRESH)):
        q = ph(phase)
        chk(f'{phase}: rows with a seed outside the phase set', 0, sum(r['seed'] not in seeds for r in q))
        chk(f'{phase}: rows without test', 0, sum(r['test'] is None for r in q))
        k = Counter((r['arch'], r['task'], r['arm'], r.get('width'), r.get('depth') if r['arm'] == 'plain' else None,
                     r['seed']) for r in q)
        chk(f'{phase}: duplicate (arch, task, arm, net, seed) rows', 0, sum(v > 1 for v in k.values()))
    for phase in ('stage1', 'stage2', 'recipe', 'xstage2', 'cap-stage1', 'cap-stage2', 'cap-recipe'):
        q = ph(phase)
        k = Counter((r['arch'], r['task'], r['arm'], r.get('cfg'), r['lr'], r['seed'], r['steps']) for r in q)
        chk(f'{phase}: duplicate rows', 0, sum(v > 1 for v in k.values()))
    div = [r for r in ALL if r['diverged']]
    chk('diverged rows (RESULT: 239)', 239, len(div))
    chk('diverged rows with finite predictions (RESULT: none)', 0, sum(bool(r['finite']) for r in div))
    chk('non-diverged rows with non-finite predictions', 0, sum((not r['finite']) for r in ALL if not r['diverged']))
    bad_ch = [r for r in div if abs(r['val'] - (0.1 if r['task'] == 'digits10' else 0.5)) > 1e-9
              or (r['test'] is not None and abs(r['test'] - (0.1 if r['task'] == 'digits10' else 0.5)) > 1e-9)]
    chk('diverged rows not scored at chance', 0, len(bad_ch))
    # row counts in use (section 1)
    for lab, n, phase, arch in [('stage 1 mlp64', 1152, 'stage1', 'mlp64'), ('stage 1 mlp32', 1152, 'stage1', 'mlp32'),
                                ('stage 2 mlp64', 288, 'stage2', 'mlp64'), ('stage 2 mlp32', 288, 'stage2', 'mlp32'),
                                ('final mlp64', 200, 'final', 'mlp64'), ('final mlp32', 200, 'final', 'mlp32'),
                                ('fresh mlp64', 100, 'fresh', 'mlp64'), ('fresh mlp32', 150, 'fresh', 'mlp32'),
                                ('frontier', 760, 'frontier', None), ('cap-recipe', 18, 'cap-recipe', None),
                                ('cap-stage1', 576, 'cap-stage1', None), ('cap-stage2', 54, 'cap-stage2', None),
                                ('cap-final', 60, 'cap-final', None), ('recipe mlp64', 18, 'recipe', 'mlp64'),
                                ('recipe mlp32', 72, 'recipe', 'mlp32'), ('xstage2', 18, 'xstage2', None),
                                ('xfinal', 20, 'xfinal', None)]:
        chk(f'rows in use: {lab}', n, len(ph(phase, arch)))
    chk('rows in use: checks', 586, len(CHECKROWS))
    codes = Counter(r.get('code') for r in ALL + CHECKROWS)
    note(f'code identities over run and check rows: {dict(codes)}')
    # code identity of the r1 rows equals the current code
    r1 = [r for r in ALL if r['code'] == 'a9fb252814f7e06d']
    note(f'r1 rows (a9fb...): {len(r1)} by phase/arch/task/arm: '
         + str(dict(Counter((r['phase'], r['arch'], r['task'], r['arm']) for r in r1))))


def s_logs():
    print('\n## Shard logs (section 1: 64 shard logs end with EXIT=0, 46 v0 + 18 r1)')
    logs = sorted(glob.glob(os.path.join(ROOT, 'logs', 't2_*_s[01].log')))
    ex = {}
    for p in logs:
        with open(p) as f:
            lines = [l.strip() for l in f if l.strip()]
        ex[os.path.basename(p)] = lines[-1] if lines else ''
    chk('number of T2 shard logs', 64, len(ex))
    chk('shard logs whose last line is EXIT=0', 64, sum(v == 'EXIT=0' for v in ex.values()))
    r1 = [k for k in ex if 'r1' in k]
    chk('r1 shard logs', 18, len(r1))
    for p in ('t2_pipeline_repair1.log', 't2_pipeline_repair1x.log'):
        with open(os.path.join(ROOT, 'logs', p)) as f:
            txt = f.read()
        note(f'{p}: tail {txt.strip().splitlines()[-1]!r}; PHASE FAILED present: {"PHASE FAILED" in txt}')


def s_checks():
    print('\n## Section 2: built-in checks and matching')
    ss = [r for r in CHECKROWS if r['check'] == 'step_sharing']
    chk('step-sharing cases ok', '4/4', f"{sum(r['ok'] for r in ss)}/{len(ss)}")
    chk('a step-sharing case diverged at step 54 in both', True,
        any(r['diverged_step_shared'] == 54 and r['diverged_step_separate'] == 54 for r in ss))
    chk('a step-sharing case diverged at step 2181 after the 2000 point', True,
        any(r['diverged_step_shared'] == 2181 and r['diverged_step_separate'] is None for r in ss))
    chk('pairing check ok', True, all(r['ok'] for r in CHECKROWS if r['check'] == 'pairing_init'))
    # THEORY costs with my formulas
    chk('THEORY mlp_25_T3 params/MACs', (26369, 66880), loop_cost(20, 64, ('mlp', 2, 5, 3), 1))
    chk('THEORY rep_25_T3 params/MACs', (18049, 50496), loop_cost(20, 64, ('rep', 2, 5, 3), 1))
    chk('THEORY 13-layer FLOP control params/MACs', (51329, 50496), plain_cost(20, 64, 13, 1))
    # i >= 2 exact matching over all archs / input sizes (432)
    n = ok = 0
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        for task in ('planted', 'digits2', 'digits10'):
            for c in CONFIGS:
                if c[1] >= 2:
                    n += 1
                    ok += plain_cost(D_IN[task], w, flop_formula(c), N_OUT[task])[1] == loop_cost(D_IN[task], w, c,
                                                                                                    N_OUT[task])[1]
    chk('formula depth exactly MAC-matched for i >= 2 (count)', '432/432', f'{ok}/{n}')
    # check rows agree with my formulas
    m = [r for r in CHECKROWS if r['check'] == 'matching']
    dis = 0
    for r in m:
        c = parse(r['cfg'])
        d, w, o = D_IN[r['task']], W[r['arch']], N_OUT[r['task']]
        lp = loop_cost(d, w, c, o)
        dis += (r['loop_params'], r['loop_macs']) != lp
        dis += r['plain-param_params'] != plain_cost(d, w, 5 + n_extra(d, w, c), o)[0]
        dis += r['depth_flop_used'] != flop_closest(d, w, c, o)
        dis += r['plain-flop_macs'] != plain_cost(d, w, flop_closest(d, w, c, o), o)[1]
    chk('check-file matching rows that disagree with my formulas', 0, dis)
    # 5% failures on 20-input tasks
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        bad = [c for c in CONFIGS if abs(plain_cost(20, w, 5 + n_extra(20, w, c), 1)[0] / loop_cost(20, w, c, 1)[0] - 1)
               > 0.05]
        chk(f'{arch} 20-input configs failing 5% (all i = 1 lin/mlp)', 24, len(bad))
        chk(f'{arch} 20-input 5% failures are exactly i = 1 lin/mlp', True,
            all(c[1] == 1 and c[0] in ('lin', 'mlp') for c in bad))
        bad64 = [(t, c) for t in ('digits2', 'digits10') for c in CONFIGS
                 if abs(plain_cost(64, w, 5 + n_extra(64, w, c), N_OUT[t])[0] / loop_cost(64, w, c, N_OUT[t])[0] - 1)
                 > 0.05]
        chk(f'{arch} 64-input configs failing 5%', 0, len(bad64))
    # ratio ranges
    def rng(vals):
        return f'{min(vals):.3f}-{max(vals):.3f}'
    for arch, claim in (('mlp64', '0.934-1.003'), ('mlp32', '1.000-1.075')):
        w = W[arch]
        v = [plain_cost(D_IN[t], w, 5 + n_extra(D_IN[t], w, c), N_OUT[t])[0] / loop_cost(D_IN[t], w, c, N_OUT[t])[0]
             for t in ('planted', 'digits2', 'digits10') for c in CONFIGS]
        chk(f'{arch} plain-param/loop param ratio range', claim, rng(v), 2)
    for arch, din, closest, formula in (('mlp64', 20, '0.967-1.063', '1.138-1.448'),
                                        ('mlp64', 64, '1.000-1.000', '1.000-1.000'),
                                        ('mlp32', 20, '0.945-1.022', '1.069-1.197'),
                                        ('mlp32', 64, '1.000-1.000', '0.715-0.869')):
        w = W[arch]
        tasks = ('planted',) if din == 20 else ('digits2', 'digits10')
        c1 = [c for c in CONFIGS if c[1] == 1]
        vc = [plain_cost(din, w, flop_closest(din, w, c, N_OUT[t]), N_OUT[t])[1] / loop_cost(din, w, c, N_OUT[t])[1]
              for t in tasks for c in c1]
        vf = [plain_cost(din, w, flop_formula(c), N_OUT[t])[1] / loop_cost(din, w, c, N_OUT[t])[1]
              for t in tasks for c in c1]
        chk(f'{arch} d_in {din} i = 1 MAC ratio, MAC-closest', closest, rng(vc), 2)
        chk(f'{arch} d_in {din} i = 1 MAC ratio, formula (v0)', formula, rng(vf), 2)
    # global (20 inputs) not in the check file: make sure it equals planted (same d_in, n_out)
    note('global has d_in 20 and n_out 1 like planted, so its matching equals planted')


SEC2 = {('mlp64', 'planted'): ('mlp_12_T4', 23509, 22209, '0.945', 'no', 49984, 13, 51329, 50496, '1.010'),
        ('mlp64', 'global'): ('rep_35_T2', 18049, 18049, '1.000', 'yes', 30016, 8, 30529, 30016, '1.000'),
        ('mlp64', 'digits2'): ('rep_25_T2', 20865, 20865, '1.000', 'yes', 36928, 9, 37505, 36928, '1.000'),
        ('mlp64', 'digits10'): ('lin_13_T2', 25546, 25610, '1.003', 'yes', 37504, 9, 38090, 37504, '1.000'),
        ('mlp32', 'planted'): ('mlp_35_T2', 7041, 7041, '1.000', 'yes', 9888, 10, 10209, 9888, '1.000'),
        ('mlp32', 'global'): ('add_34_T4', 4930, 4929, '1.000', 'yes', 10912, 11, 11265, 10912, '1.000'),
        ('mlp32', 'digits2'): ('rep_25_T2', 6337, 6337, '1.000', 'yes', 10272, 9, 10561, 10272, '1.000'),
        ('mlp32', 'digits10'): ('lin_13_T2', 8682, 8746, '1.007', 'yes', 12608, 11, 12970, 12608, '1.000')}


def s_picks():
    print('\n## Section 3: selection (exact fractions)')
    import e6c_kfac
    e6 = e6c_kfac.picked_recipes()
    for t, rec in (('planted', (0.03, 4000)), ('global', (0.1, 2000)), ('digits10', (0.03, 4000))):
        chk(f'mlp64 {t} base recipe = E6a pick', rec, tuple(e6[t][:2]), 2)
    picks = {}
    for arch in ('mlp64', 'mlp32'):
        rr = ph('recipe', arch)
        s1 = ph('stage1', arch)
        s2 = ph('stage2', arch)
        for t in TASKS:
            q = [r for r in rr if r['task'] == t]
            if q:
                best, tab = pick_recipe(q, t)
                picks[('base', arch, t)] = best
            s1t = [r for r in s1 if r['task'] == t]
            base = picks.get(('base', arch, t), tuple(e6[t][:2]) if arch == 'mlp64' and t != 'digits2' else None)
            chk(f'{arch} {t} stage-1 rows all at the base recipe {base}', True,
                all((r['lr'], r['steps']) == base for r in s1t))
            chk(f'{arch} {t} stage-1 rows complete (96 x 3)', 288, len({(r['cfg'], r['seed']) for r in s1t}))
            best, tab = pick_stage1(s1t, t)
            picks[('s1', arch, t)] = (best, tab[best])
            for arm in ARMS[:4]:
                q = [r for r in s2 if r['task'] == t and r['arm'] == arm]
                grid = sorted({(r['lr'], r['steps'], r['seed']) for r in q})
                chk(f'{arch} {t} {arm} stage-2 grid is lr x steps x tuning seeds', 18, len(grid))
                chk(f'{arch} {t} {arm} stage-2 rows use the stage-1 pick', {best}, {r['cfg'] for r in q})
                b2, tab2 = pick_recipe(q, t)
                picks[('s2', arch, t, arm)] = (b2, tab2)
    # base recipe mlp64 digits2 with tie
    b, tab = pick_recipe([r for r in ph('recipe', 'mlp64') if r['task'] == 'digits2'], 'digits2')
    chk('mlp64 digits2 base recipe', (0.03, 2000), b, 2)
    tie = {k for k, v in tab.items() if v == max(tab.values())}
    chk('mlp64 digits2: tied cells at the max (lr 0.03 and 0.1 tie)', {(0.03, 2000), (0.03, 4000), (0.1, 2000),
                                                                      (0.1, 4000)}, tie)
    chk('mlp64 digits2 tied mean val %', '97.77', pct(max(tab.values())))
    for t, (pk, v) in (('planted', ('mlp_12_T4', '90.90')), ('global', ('rep_35_T2', '89.82')),
                       ('digits2', ('rep_25_T2', '98.24')), ('digits10', ('lin_13_T2', '97.49'))):
        chk(f'mlp64 {t} stage-1 pick', pk, picks[('s1', 'mlp64', t)][0])
        chk(f'mlp64 {t} stage-1 pick mean val %', v, pct(picks[('s1', 'mlp64', t)][1]))
    for t, pk in (('planted', 'mlp_35_T2'), ('global', 'add_34_T4'), ('digits2', 'rep_25_T2'),
                  ('digits10', 'lin_13_T2')):
        chk(f'mlp32 {t} stage-1 pick', pk, picks[('s1', 'mlp32', t)][0])
    for t, rec in (('planted', (0.01, 2000)), ('global', (0.03, 2000)), ('digits2', (0.03, 4000)),
                   ('digits10', (0.03, 2000))):
        chk(f'mlp32 {t} base recipe', rec, picks[('base', 'mlp32', t)], 2)
    # repaired controls' picks (repair section)
    b, tab = picks[('s2', 'mlp64', 'planted', 'plain-flop')]
    chk('r1 13 x 64 stage-2 pick', (0.01, 4000), b, 2)
    chk('r1 13 x 64 pick mean val %', '88.30', pct(tab[b]))
    note('13 x 64 grid exact: ' + ', '.join(f'{k}: {float(100 * v):.4f}' for k, v in sorted(tab.items())))
    b, tab = picks[('s2', 'mlp32', 'digits10', 'plain-flop')]
    chk('r1 11 x 32 stage-2 pick', (0.01, 2000), b, 2)
    chk('r1 11 x 32 pick mean val %', '93.96', pct(tab[b]))
    chk('r1 11 x 32 val at lr 0.03 / 2000 %', '77.3', pct(tab[(0.03, 2000)], 1))
    chk('r1 11 x 32 val at lr 0.03 / 4000 %', '65.4', pct(tab[(0.03, 4000)], 1))
    note('11 x 32 grid exact: ' + ', '.join(f'{k}: {float(100 * v):.4f}' for k, v in sorted(tab.items())))
    return picks


def s_final(picks):
    print('\n## Final and fresh rows: nets, recipes and costs follow the picks (section 5)')
    tables = {}
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        for phase in ('final', 'fresh'):
            q = ph(phase, arch)
            for t in sorted({r['task'] for r in q}, key=TASKS.index):
                c = parse(picks[('s1', arch, t)][0])
                d, o = D_IN[t], N_OUT[t]
                lr_l, st_l = picks[('s2', arch, t, 'loop')][0]
                lmacs = loop_cost(d, w, c, o)[1]
                pmacs = plain_cost(d, w, ctl_depth(t, w, c, 'plain-param'), o)[1]
                want = {a: picks[('s2', arch, t, a)][0] for a in ARMS[:4]}
                want['plain-train'] = (lr_l, int(round(st_l * lmacs / pmacs)))
                for a in ARMS:
                    rr = [r for r in q if r['task'] == t and r['arm'] == a]
                    seeds = sorted(r['seed'] for r in rr)
                    exp_seeds = FINAL if phase == 'final' else FRESH
                    ok = seeds == exp_seeds
                    ok &= all((r['lr'], r['steps']) == want[a] for r in rr)
                    ok &= all(r['cfg'] == key(c) for r in rr)
                    if a == 'loop':
                        ok &= all((r['params'], r['macs']) == loop_cost(d, w, c, o) for r in rr)
                    else:
                        dep = ctl_depth(t, w, c, a)
                        ok &= all(r['depth'] == dep and (r['params'], r['macs']) == plain_cost(d, w, dep, o) for r in rr)
                    ok &= all(r['train_macs'] == 3 * r['macs'] * 64 * r['steps'] for r in rr)
                    chk(f'{phase} {arch} {t} {a}: seeds, recipe {want[a]}, net and costs follow the picks', True, ok)
                    tables[(phase, arch, t, a)] = rr
    return tables


def fmt_e(x):
    s = f'{x:.2e}'
    m, e = s.split('e')
    return f'{m}e{int(e)}'


SEC5 = """mlp64 planted loop mlp_12_T4 0.03 4000 23509 49984 3.84e10 90.55 1.80 0
mlp64 planted plain-same 5 0.03 4000 18049 17728 1.36e10 88.20 1.52 0
mlp64 planted plain-param 6 0.03 4000 22209 21824 1.68e10 88.72 1.61 0
mlp64 planted plain-flop 13 0.01 4000 51329 50496 3.88e10 88.00 1.27 0
mlp64 planted plain-train 6 0.03 9161 22209 21824 3.84e10 87.38 2.06 0
mlp64 global loop rep_35_T2 0.1 2000 18049 30016 1.15e10 89.35 0.65 0
mlp64 global plain-same 5 0.1 2000 18049 17728 6.81e9 88.73 0.59 0
mlp64 global plain-param 5 0.1 2000 18049 17728 6.81e9 88.73 0.59 0
mlp64 global plain-flop 8 0.1 2000 30529 30016 1.15e10 89.08 0.73 0
mlp64 global plain-train 5 0.1 3386 18049 17728 1.15e10 88.51 0.68 0
mlp64 digits2 loop rep_25_T2 0.03 2000 20865 36928 1.42e10 96.78 0.95 0
mlp64 digits2 plain-same 5 0.03 2000 20865 20544 7.89e9 96.56 0.80 0
mlp64 digits2 plain-param 5 0.03 2000 20865 20544 7.89e9 96.56 0.80 0
mlp64 digits2 plain-flop 9 0.03 2000 37505 36928 1.42e10 96.94 0.56 0
mlp64 digits2 plain-train 5 0.03 3595 20865 20544 1.42e10 96.64 0.76 0
mlp64 digits10 loop lin_13_T2 0.03 4000 25546 37504 2.88e10 96.47 0.80 0
mlp64 digits10 plain-same 5 0.03 4000 21450 21120 1.62e10 96.28 0.89 0
mlp64 digits10 plain-param 6 0.03 2000 25610 25216 9.68e9 96.83 0.89 0
mlp64 digits10 plain-flop 9 0.03 2000 38090 37504 1.44e10 96.33 0.93 0
mlp64 digits10 plain-train 6 0.03 5949 25610 25216 2.88e10 96.75 1.00 0
mlp32 planted loop mlp_35_T2 0.01 2000 7041 9888 3.80e9 89.48 1.48 0
mlp32 planted plain-same 5 0.01 2000 4929 4768 1.83e9 88.85 1.67 0
mlp32 planted plain-param 7 0.03 4000 7041 6816 5.23e9 89.36 1.81 0
mlp32 planted plain-flop 10 0.01 4000 10209 9888 7.59e9 89.05 2.29 0
mlp32 planted plain-train 7 0.01 2901 7041 6816 3.80e9 88.88 1.43 0
mlp32 global loop add_34_T4 0.03 2000 4930 10912 4.19e9 90.12 0.52 0
mlp32 global plain-same 5 0.03 2000 4929 4768 1.83e9 89.69 0.74 0
mlp32 global plain-param 5 0.03 2000 4929 4768 1.83e9 89.69 0.74 0
mlp32 global plain-flop 11 0.1 4000 11265 10912 8.38e9 70.03 21.14 4
mlp32 global plain-train 5 0.03 4577 4929 4768 4.19e9 89.43 0.47 0
mlp32 digits2 loop rep_25_T2 0.03 2000 6337 10272 3.94e9 96.28 1.14 0
mlp32 digits2 plain-same 5 0.03 4000 6337 6176 4.74e9 96.42 0.56 0
mlp32 digits2 plain-param 5 0.03 4000 6337 6176 4.74e9 96.42 0.56 0
mlp32 digits2 plain-flop 9 0.03 2000 10561 10272 3.94e9 96.89 1.02 0
mlp32 digits2 plain-train 5 0.03 3326 6337 6176 3.94e9 96.42 0.56 0
mlp32 digits10 loop lin_13_T2 0.03 4000 8682 12608 9.68e9 96.56 0.94 0
mlp32 digits10 plain-same 5 0.03 2000 6634 6464 2.48e9 96.14 0.82 0
mlp32 digits10 plain-param 7 0.03 4000 8746 8512 6.54e9 95.61 1.21 0
mlp32 digits10 plain-flop 11 0.01 2000 12970 12608 4.84e9 93.67 1.22 0
mlp32 digits10 plain-train 7 0.03 5925 8746 8512 9.68e9 95.58 1.20 0"""


def ms(xs):
    a = np.asarray(xs, float)
    return f'{100 * a.mean():.2f}', f'{100 * a.std(ddof=1):.2f}'


def s_sec5(tables, picks):
    print('\n## Section 5 cost table (40 rows) and section 2 matching table')
    for line in SEC5.splitlines():
        arch, t, a, net, lr, st, p, m, tm, mean, sd, nd = line.split()
        rr = tables[('final', arch, t, a)]
        r0 = rr[0]
        got_net = r0['cfg'] if a == 'loop' else str(r0['depth'])
        got = (got_net, str(r0['lr']), str(r0['steps']), str(r0['params']), str(r0['macs']), fmt_e(r0['train_macs']),
               *ms([r['test'] for r in rr]), str(sum(r['diverged'] for r in rr)))
        chk(f'sec5 {arch} {t} {a}', (net, lr, st, p, m, tm, mean, sd, nd), got, 10)
    for (arch, t), cl in SEC2.items():
        w = W[arch]
        c = parse(picks[('s1', arch, t)][0])
        d, o = D_IN[t], N_OUT[t]
        lp, lm = loop_cost(d, w, c, o)
        pp = plain_cost(d, w, ctl_depth(t, w, c, 'plain-param'), o)[0]
        fd = ctl_depth(t, w, c, 'plain-flop')
        fp, fm = plain_cost(d, w, fd, o)
        got = (key(c), lp, pp, f'{pp / lp:.3f}', 'yes' if abs(pp / lp - 1) <= 0.05 else 'no', lm, fd, fp, fm,
               f'{fm / lm:.3f}')
        chk(f'sec2 matching {arch} {t}', cl, got, 10)
    chk('planted plain-param shortfall (params)', 1300, 23509 - 22209)
    chk('planted plain-param shortfall %', '5.5', f'{100 * 1300 / 23509:.1f}')
    # plain-train vs plain-param on global (HT6b text)
    pt = tables[('final', 'mlp64', 'global', 'plain-train')]
    pp = tables[('final', 'mlp64', 'global', 'plain-param')]
    chk('HT6b text: global plain-train steps / train % / test %', ('3,386', '96.81', '88.51'),
        (f"{pt[0]['steps']:,}", f"{100 * np.mean([r['train'] for r in pt]):.2f}", ms([r['test'] for r in pt])[0]), 3)
    chk('HT6b text: global plain-param steps / train % / test %', ('2,000', '95.23', '88.73'),
        (f"{pp[0]['steps']:,}", f"{100 * np.mean([r['train'] for r in pp]):.2f}", ms([r['test'] for r in pp])[0]), 3)
    # mlp32 digits10 11 x 32 text
    f11 = tables[('final', 'mlp32', 'digits10', 'plain-flop')]
    lp = tables[('final', 'mlp32', 'digits10', 'loop')]
    chk('4b: 11 x 32 digits10 train % / test % / loop test %', ('100', '93.67', '96.56'),
        (f"{100 * np.mean([r['train'] for r in f11]):.0f}", ms([r['test'] for r in f11])[0],
         ms([r['test'] for r in lp])[0]), 3)


HT = {  # (arch, phase, comparison control): {task: (claimed CI string, mark)}
    ('mlp64', 'final', 'plain-param'): {'planted': ('+1.82 [+1.19, +2.47] 10/10', 'WORKS'),
                                        'global': ('+0.62 [+0.18, +1.01] 9/10', 'WORKS'),
                                        'digits2': ('+0.22 [-0.50, +1.00] 5/10', 'UNCLEAR'),
                                        'digits10': ('-0.36 [-0.78, +0.11] 2/10', 'FAILS')},
    ('mlp64', 'fresh', 'plain-param'): {'planted': ('-2.83 [-10.90, +1.76] 6/10', 'UNCLEAR'),
                                        'global': ('+0.19 [-0.13, +0.50] 6/10', 'UNCLEAR')},
    ('mlp64', 'final', 'plain-flop'): {'planted': ('+2.55 [+1.53, +3.50] 9/10', 'WORKS'),
                                       'global': ('+0.27 [-0.36, +0.90] 6/10', 'UNCLEAR'),
                                       'digits2': ('-0.17 [-0.56, +0.22] 4/10', 'FAILS'),
                                       'digits10': ('+0.14 [-0.08, +0.39] 4/10', 'FAILS')},
    ('mlp64', 'fresh', 'plain-flop'): {'planted': ('-2.76 [-11.05, +1.88] 8/10', 'UNCLEAR'),
                                       'global': ('-0.16 [-0.72, +0.42] 4/10', 'FAILS')},
    ('mlp64', 'final', 'plain-train'): {'planted': ('+3.16 [+2.17, +4.15] 10/10', 'WORKS'),
                                        'global': ('+0.84 [+0.39, +1.28] 9/10', 'WORKS'),
                                        'digits2': ('+0.14 [-0.58, +0.89] 5/10', 'UNCLEAR'),
                                        'digits10': ('-0.28 [-0.75, +0.25] 3/10', 'FAILS')},
    ('mlp64', 'fresh', 'plain-train'): {'planted': ('-1.96 [-10.16, +2.66] 8/10', 'UNCLEAR'),
                                        'global': ('+0.66 [+0.10, +1.11] 9/10', 'WORKS')},
    ('mlp64', 'final', 'plain-same'): {'planted': ('+2.35 [+1.49, +3.30] 10/10', 'WORKS'),
                                       'global': ('+0.62 [+0.18, +1.01] 9/10', 'WORKS'),
                                       'digits2': ('+0.22 [-0.50, +1.00] 5/10', 'UNCLEAR'),
                                       'digits10': ('+0.19 [-0.19, +0.58] 5/10', 'UNCLEAR')},
    ('mlp64', 'fresh', 'plain-same'): {'planted': ('-2.37 [-10.61, +2.47] 7/10', 'UNCLEAR'),
                                       'global': ('+0.19 [-0.13, +0.50] 6/10', 'UNCLEAR')},
    ('mlp32', 'final', 'plain-param'): {'planted': ('+0.11 [-0.68, +0.93] 6/10', 'UNCLEAR'),
                                        'global': ('+0.43 [+0.12, +0.78] 7/10', 'UNCLEAR'),
                                        'digits2': ('-0.14 [-0.94, +0.64] 5/10', 'UNCLEAR'),
                                        'digits10': ('+0.94 [+0.44, +1.44] 9/10', 'WORKS')},
    ('mlp32', 'fresh', 'plain-param'): {'planted': ('-0.26 [-1.29, +0.75] 5/10', 'UNCLEAR'),
                                        'global': ('+0.33 [-0.08, +0.72] 8/10', 'UNCLEAR'),
                                        'digits10': ('+0.06 [-0.50, +0.58] 4/10', 'UNCLEAR')},
    ('mlp32', 'final', 'plain-flop'): {'planted': ('+0.42 [-0.62, +1.42] 6/10', 'UNCLEAR'),
                                       'global': ('+20.08 [+7.92, +32.21] 7/10', 'WORKS'),
                                       'digits2': ('-0.61 [-1.08, -0.11] 2/10', 'FAILS'),
                                       'digits10': ('+2.89 [+1.92, +3.78] 10/10', 'WORKS')},
    ('mlp32', 'fresh', 'plain-flop'): {'planted': ('-0.18 [-1.22, +0.88] 5/10', 'UNCLEAR'),
                                       'global': ('+12.07 [+0.10, +24.36] 6/10', 'WORKS'),
                                       'digits10': ('+1.69 [+0.97, +2.36] 9/10', 'WORKS')},
    ('mlp32', 'final', 'plain-train'): {'planted': ('+0.59 [-0.33, +1.47] 7/10', 'UNCLEAR'),
                                        'global': ('+0.69 [+0.44, +0.95] 10/10', 'WORKS'),
                                        'digits2': ('-0.14 [-0.94, +0.64] 5/10', 'UNCLEAR'),
                                        'digits10': ('+0.97 [+0.47, +1.47] 9/10', 'WORKS')},
    ('mlp32', 'fresh', 'plain-train'): {'planted': ('+0.31 [-0.57, +1.33] 5/10', 'UNCLEAR'),
                                        'global': ('+0.97 [+0.45, +1.48] 9/10', 'WORKS'),
                                        'digits10': ('+0.03 [-0.53, +0.58] 4/10', 'UNCLEAR')},
    ('mlp32', 'final', 'plain-same'): {'planted': ('+0.62 [+0.27, +1.00] 8/10', 'WORKS'),
                                       'global': ('+0.43 [+0.12, +0.78] 7/10', 'UNCLEAR'),
                                       'digits2': ('-0.14 [-0.94, +0.64] 5/10', 'UNCLEAR'),
                                       'digits10': ('+0.42 [-0.03, +0.83] 7/10', 'UNCLEAR')},
    ('mlp32', 'fresh', 'plain-same'): {'planted': ('+0.07 [-0.49, +0.64] 4/10', 'UNCLEAR'),
                                       'global': ('+0.33 [-0.08, +0.72] 8/10', 'UNCLEAR'),
                                       'digits10': ('+0.28 [-0.14, +0.69] 6/10', 'UNCLEAR')},
}


def s_hyp(tables):
    print('\n## Sections 3, 4a, 4b: paired comparisons and marks')
    for (arch, phase, ctl), cells in HT.items():
        for t, (cl, mk) in cells.items():
            A = {r['seed']: r['test'] for r in tables[(phase, arch, t, 'loop')]}
            B = {r['seed']: r['test'] for r in tables[(phase, arch, t, ctl)]}
            ci, ss = pdiff(A, B)
            chk_ci(f'{arch} {phase} {t} loop - {ctl}', cl, ci)
            chk_mark(f'{arch} {phase} {t} loop - {ctl}', mk, ci)
    # fresh-seed trigger: every WORKS on seeds 0-9 has a complete fresh run of both arms
    trig = []
    for (arch, phase, ctl), cells in HT.items():
        if phase != 'final':
            continue
        for t in cells:
            A = {r['seed']: r['test'] for r in tables[('final', arch, t, 'loop')]}
            B = {r['seed']: r['test'] for r in tables[('final', arch, t, ctl)]}
            if mark(pdiff(A, B)[0]) == 'WORKS':
                trig.append((arch, t, ctl))
    chk('triggered cells (WORKS on seeds 0-9, any marked comparison)', 13, len(trig))
    chk('triggered cells mlp64 / mlp32', (7, 6), (sum(a == 'mlp64' for a, _, _ in trig),
                                                  sum(a == 'mlp32' for a, _, _ in trig)), 2)
    miss = [x for x in trig if ('fresh', x[0], x[1], x[2]) not in tables or
            sorted(r['seed'] for r in tables[('fresh', x[0], x[1], x[2])]) != FRESH]
    chk('triggered cells without complete fresh runs', [], miss)
    note('triggered: ' + ', '.join(f'{a} {t} loop-{c}' for a, t, c in trig))


def s_sens(tables):
    print('\n## Section 4e: sensitivity and pooled lines; section 3 planted fresh text')
    def drop(arch, phase, t, ctl, drop_seeds):
        A = {r['seed']: r['test'] for r in tables[(phase, arch, t, 'loop')] if r['seed'] not in drop_seeds}
        B = {r['seed']: r['test'] for r in tables[(phase, arch, t, ctl)] if r['seed'] not in drop_seeds}
        return pdiff(A, B)[0]
    lp = {r['seed']: r for r in tables[('fresh', 'mlp64', 'planted', 'loop')]}
    chk('fresh planted loop seed 16 diverged at step 17, test 50%', (True, 17, '50.0'),
        (lp[16]['diverged'], lp[16]['diverged_step'], f"{100 * lp[16]['test']:.1f}"), 3)
    chk('fresh planted: only seed 16 diverged among planted fresh runs', [16],
        sorted({r['seed'] for a in ARMS for r in tables[('fresh', 'mlp64', 'planted', a)] if r['diverged']}))
    for ctl, cl in (('plain-param', '+1.04 [+0.08, +2.05] 6/9'), ('plain-flop', '+1.23 [+0.28, +2.12] 8/9'),
                    ('plain-train', '+1.98 [+0.91, +2.93] 8/9')):
        chk_ci(f'4e mlp64 fresh planted loop - {ctl}, seed 16 dropped', cl, drop('mlp64', 'fresh', 'planted', ctl, {16}))
    fl = {r['seed']: r for r in tables[('final', 'mlp32', 'global', 'plain-flop')]}
    divs = sorted(s for s, r in fl.items() if r['diverged'])
    cols = sorted(s for s, r in fl.items() if not r['diverged'] and r['train'] < 0.55)
    chk('mlp32 global 11 x 32 seeds 0-9 diverged seeds', [0, 1, 3, 5], divs)
    chk('mlp32 global 11 x 32 seeds 0-9 diverged steps', [3719, 2123, 3793, 2319], [fl[s]['diverged_step'] for s in divs])
    chk('mlp32 global 11 x 32 seeds 0-9 collapsed seeds', [9], cols)
    chk('seed 9 collapse train / test %', ('50.6', '49.9'), (f"{100 * fl[9]['train']:.1f}", f"{100 * fl[9]['test']:.1f}"), 2)
    ff = {r['seed']: r for r in tables[('fresh', 'mlp32', 'global', 'plain-flop')]}
    divf = sorted(s for s, r in ff.items() if r['diverged'])
    colf = sorted(s for s, r in ff.items() if not r['diverged'] and r['train'] < 0.55)
    chk('mlp32 global 11 x 32 fresh diverged seeds', [11, 19], divf)
    chk('mlp32 global 11 x 32 fresh collapsed seeds', [15], colf)
    chk('seed 15 collapse train / test %', ('50.9', '49.7'), (f"{100 * ff[15]['train']:.1f}", f"{100 * ff[15]['test']:.1f}"), 2)
    chk_ci('4e mlp32 HT6 global seeds 0-9 without diverged', '+6.66 [-0.60, +20.13] 3/6',
           drop('mlp32', 'final', 'global', 'plain-flop', set(divs)))
    chk_ci('4e mlp32 HT6 global fresh without diverged', '+4.93 [-0.54, +15.34] 4/8',
           drop('mlp32', 'fresh', 'global', 'plain-flop', set(divf)))
    chk_ci('4e mlp32 HT6 global seeds 0-9 without failed', '+0.02 [-0.86, +0.90] 2/5',
           drop('mlp32', 'final', 'global', 'plain-flop', set(divs + cols)))
    chk_ci('4e mlp32 HT6 global fresh without failed', '-0.19 [-0.70, +0.32] 3/7',
           drop('mlp32', 'fresh', 'global', 'plain-flop', set(divf + colf)))
    for t, ctl, cl in (('planted', 'plain-param', '-0.50 [-4.71, +1.91] 16/20'),
                       ('global', 'plain-param', '+0.41 [+0.13, +0.68] 15/20'),
                       ('global', 'plain-train', '+0.75 [+0.39, +1.07] 18/20')):
        A = {r['seed']: r['test'] for ph_ in ('final', 'fresh') for r in tables[(ph_, 'mlp64', t, 'loop')]}
        B = {r['seed']: r['test'] for ph_ in ('final', 'fresh') for r in tables[(ph_, 'mlp64', t, ctl)]}
        chk_ci(f'4e pooled 0-19 mlp64 {t} loop - {ctl}', cl, pdiff(A, B)[0])
    # 4a plain-same is checked in s_hyp; 4b fresh-runs count for mlp32 planted
    n = sum(len(tables[('fresh', 'mlp32', 'planted', a)]) for a in ARMS)
    nf = sum(r['diverged'] or r['train'] < 0.55 for a in ARMS for r in tables[('fresh', 'mlp32', 'planted', a)])
    chk('B2: mlp32 planted fresh runs / failed', (50, 0), (n, nf), 2)


def s_stage1_tables():
    print('\n## Section 4d: stage-1 landscape')
    claims = {'rep': ('0/72', '15/72', '18/72'), 'add': ('0/72', '16/72', '23/72'),
              'lin': ('5/120', '15/120', '23/120'), 'mlp': ('0/120', '11/120', '5/120')}
    s1 = ph('stage1', 'mlp64')
    for v, cl in claims.items():
        got = tuple(f"{sum(r['diverged'] for r in s1 if r['variant'] == v and r['T'] == T)}/"
                    f"{sum(1 for r in s1 if r['variant'] == v and r['T'] == T)}" for T in (2, 3, 4))
        chk(f'4d stage-1 divergences {v}', cl, got, 6)
    chk('stage-1 mlp64 divergences total', '131/1152', f"{sum(r['diverged'] for r in s1)}/{len(s1)}", 2)
    chk('stage-1 mlp64 by T (main findings)', ('5/384', '57/384', '69/384'),
        tuple(f"{sum(r['diverged'] for r in s1 if r['T'] == T)}/{sum(1 for r in s1 if r['T'] == T)}" for T in (2, 3, 4)), 6)
    chk('stage-1 mlp64 per task', (30, 83, 0, 18), tuple(sum(r['diverged'] for r in s1 if r['task'] == t) for t in TASKS), 4)
    claims_T = {'planted': ('88.10', '83.91', '78.76'), 'global': ('83.16', '70.25', '70.25'),
                'digits10': ('96.39', '90.98', '81.03'), 'digits2': ('97.44', '97.39', '97.35')}
    for t, cl in claims_T.items():
        q = [r for r in s1 if r['task'] == t]
        _, tab = pick_stage1(q, t)
        got = tuple(f"{100 * np.mean([float(tab[k]) for k in tab if k.endswith(f'T{T}')]):.2f}" for T in (2, 3, 4))
        chk(f'4d mean val by T {t}', cl, got, 3)
    s1b = ph('stage1', 'mlp32')
    chk('stage-1 mlp32 divergences', '28/1152', f"{sum(r['diverged'] for r in s1b)}/{len(s1b)}", 2)
    chk('stage-1 mlp32 digits10 divergences', 23, sum(r['diverged'] for r in s1b if r['task'] == 'digits10'))


def s_capacity():
    print('\n## HT7 capacity')
    rr = ph('cap-recipe')
    for N, cl_lr, cl_tab in ((2000, 0.01, None), (4000, 0.01, '95.42')):
        q = [r for r in rr if r['N'] == N]
        b, tab = pick_recipe(q, 'randlabel', metric='train', n=N)
        chk(f'cap N={N} stage-1 lr', cl_lr, b[0])
        if N == 2000:
            chk('cap N=2000 lr 0.01 and 0.03 tie at 100%', (1, 1), (tab[(0.01, 10000)], tab[(0.03, 10000)]), 2)
        else:
            chk('cap N=4000 lr 0.01 mean train %', cl_tab, pct(tab[b]))
        chk(f'cap N={N} stage-1 rows at that lr', True,
            all(r['lr'] == b[0] for r in ph('cap-stage1') if r['N'] == N))
    s1 = ph('cap-stage1')
    for N, cl, v in ((2000, 'rep_23_T2', '100.00'), (4000, 'add_34_T4', '95.85')):
        q = [r for r in s1 if r['N'] == N]
        b, tab = pick_stage1(q, 'randlabel', metric='train', n=N)
        chk(f'cap N={N} stage-1 pick', cl, b)
        chk(f'cap N={N} pick mean train %', v, pct(tab[b]))
    s2 = ph('cap-stage2')
    fin = ph('cap-final')
    claims = {(2000, 'loop'): ('rep_23_T2', 0.01, 4929, 6816, '1.31e10', '100.00', '0.00', 0),
              (2000, 'plain-param'): ('5', 0.01, 4929, 4768, '9.15e9', '100.00', '0.00', 0),
              (2000, 'plain-flop'): ('7', 0.01, 7041, 6816, '1.31e10', '100.00', '0.00', 0),
              (4000, 'loop'): ('add_34_T4', 0.01, 4930, 10912, '2.10e10', '92.74', '1.99', 0),
              (4000, 'plain-param'): ('5', 0.01, 4929, 4768, '9.15e9', '96.18', '1.82', 0),
              (4000, 'plain-flop'): ('11', 0.03, 11265, 10912, '2.10e10', '94.41', '1.38', 0)}
    vals = []
    for (N, a), cl in claims.items():
        q2 = [r for r in s2 if r['N'] == N and r['arm'] == a]
        b, _ = pick_recipe(q2, 'randlabel', metric='train', n=N)
        q = [r for r in fin if r['N'] == N and r['arm'] == a]
        chk(f'cap-final N={N} {a} seeds 0-9 at the stage-2 pick lr', True,
            sorted(r['seed'] for r in q) == FINAL and all(r['lr'] == b[0] and r['steps'] == 10000 for r in q))
        r0 = q[0]
        got = (r0['cfg'] if a == 'loop' else str(r0['depth']), r0['lr'], r0['params'], r0['macs'],
               fmt_e(r0['train_macs']), *ms([r['train'] for r in q]), sum(r['diverged'] for r in q))
        chk(f'cap table N={N} {a}', cl, got, 8)
        vals.append(100 * np.mean([r['val'] for r in q]))
    chk('cap fresh-label val range over arms %', '49.3-50.2', f'{min(vals):.1f}-{max(vals):.1f}', 2)
    for N, cl, mk in ((2000, '+0.00 [+0.00, +0.00] 0/10', 'FAILS'), (4000, '-3.44 [-4.94, -1.93] 2/10', 'FAILS')):
        A = {r['seed']: r['train'] for r in fin if r['N'] == N and r['arm'] == 'loop'}
        B = {r['seed']: r['train'] for r in fin if r['N'] == N and r['arm'] == 'plain-param'}
        ci = pdiff(A, B)[0]
        chk_ci(f'HT7 N={N}', cl, ci)
        chk_mark(f'HT7 N={N}', mk, ci)
    chk('HT7 N=2000: every arm 100% on every seed', True, all(r['train'] == 1.0 for r in fin if r['N'] == 2000))


FRONT = """planted mlp_12_T4 16 2053 4816 92.86 0.84 90.34 +2.52 90.34 +2.52
planted mlp_12_T4 32 6645 14752 91.54 1.40 90.34 +1.20 90.34 +1.20
planted mlp_12_T4 64 23509 49984 90.59 1.30 90.34 +0.25 90.34 +0.25
global rep_35_T2 16 1441 2128 90.20 1.40 90.88 -0.68 90.88 -0.68
global rep_35_T2 32 4929 7840 89.86 0.59 90.88 -1.02 90.88 -1.02
global rep_35_T2 64 18049 30016 89.25 0.60 90.88 -1.62 90.88 -1.62
digits2 rep_25_T2 16 2145 3088 95.94 1.05 97.11 -1.17 97.11 -1.17
digits2 rep_25_T2 32 6337 10272 96.17 1.08 97.39 -1.22 97.39 -1.22
digits2 rep_25_T2 64 20865 36928 96.39 0.71 97.39 -1.00 97.44 -1.06
digits10 lin_13_T2 16 3322 4768 77.94 38.45 97.50 -19.56 97.94 -20.00
digits10 lin_13_T2 32 8682 12608 96.67 0.81 97.94 -1.28 97.94 -1.28
digits10 lin_13_T2 64 25546 37504 96.61 1.10 97.94 -1.33 97.94 -1.33"""


def s_frontier(picks):
    print('\n## Section 4c: frontier')
    fr = ph('frontier')
    agg = defaultdict(list)
    for r in fr:
        agg[(r['task'], r['arm'], r['width'], r['depth'])].append(r)
    chk('frontier: every net has seeds 0-4', True, all(sorted(r['seed'] for r in q) == [0, 1, 2, 3, 4]
                                                        for q in agg.values()))
    import e6c_kfac
    e6 = e6c_kfac.picked_recipes()
    rec = {t: tuple(e6[t][:2]) for t in ('planted', 'global', 'digits10')}
    rec['digits2'] = picks[('base', 'mlp64', 'digits2')]
    chk('frontier: every run at the task base recipe', True, all((r['lr'], r['steps']) == rec[r['task']] for r in fr))
    chk('frontier: loops use the mlp64 stage-1 pick', True,
        all(r['cfg'] == picks[('s1', 'mlp64', r['task'])][0] for r in fr if r['arm'] == 'loop'))
    tab = {k: (q[0]['params'], q[0]['macs'], np.mean([r['test'] for r in q]), np.std([r['test'] for r in q], ddof=1))
           for k, q in agg.items()}
    above_p = above_m = 0
    for line in FRONT.splitlines():
        t, cfg, w, p, m, mean, sd, fp, dp, fm, dm = line.split()
        lp = tab[(t, 'loop', int(w), None)]
        plain = [v for k, v in tab.items() if k[0] == t and k[1] == 'plain']
        bp = max(v[2] for v in plain if v[0] <= lp[0])
        bm = max(v[2] for v in plain if v[1] <= lp[1])
        got = (cfg, str(lp[0]), str(lp[1]), f'{100 * lp[2]:.2f}', f'{100 * lp[3]:.2f}', f'{100 * bp:.2f}',
               f'{100 * (lp[2] - bp):+.2f}', f'{100 * bm:.2f}', f'{100 * (lp[2] - bm):+.2f}')
        chk(f'frontier {t} width {w}', (cfg, p, m, mean, sd, fp, dp, fm, dm), got, 9)
        above_p += lp[2] > bp
        above_m += lp[2] > bm
    chk('loop points above the frontier at params / MACs', (3, 3), (above_p, above_m), 2)
    for t, (w, dp, p, v) in {'planted': (16, 3, 897, '90.34'), 'global': (16, 5, 1441, '90.88'),
                              'digits2': (128, 2, 24961, '97.44'), 'digits10': (64, 1, 4810, '97.94')}.items():
        b = max((k for k in tab if k[0] == t and k[1] == 'plain'), key=lambda k: tab[k][2])
        chk(f'best plain net of the grid, {t}', (w, dp, p, v), (b[2], b[3], tab[b][0], f'{100 * tab[b][2]:.2f}'), 4)
    for t, v in zip(TASKS, ('87.79', '88.72', '96.56', '96.39')):
        chk(f'5 x 64 base on the frontier, {t}', v, f"{100 * tab[(t, 'plain', 64, 5)][2]:.2f}")
    b64 = max((k for k in tab if k[0] == 'planted' and k[1] == 'plain' and k[2] == 64), key=lambda k: tab[k][2])
    chk('best 64-wide plain net on planted', ('64 x 8', '87.96'), (f'{b64[2]} x {b64[3]}', f'{100 * tab[b64][2]:.2f}'), 2)
    s4 = [r for r in agg[('digits10', 'loop', 16, None)] if r['seed'] == 4][0]
    chk('digits10 width-16 loop seed 4: collapsed, test %', (False, '9.2'), (s4['diverged'], f"{100 * s4['test']:.1f}"), 2)
    # reproducibility: frontier width-64 rows vs final rows
    fin = ph('final', 'mlp64')
    n = same = 0
    for r in fr:
        if r['width'] != 64:
            continue
        for f in fin:
            if (f['task'], f['seed'], f['lr'], f['steps']) == (r['task'], r['seed'], r['lr'], r['steps']) and (
                    (r['arm'] == 'loop' and f['arm'] == 'loop' and f['cfg'] == r['cfg'])
                    or (r['arm'] == 'plain' and f['arm'] != 'loop' and f['depth'] == r['depth'])):
                n += 1
                same += (f['test'], f['val']) == (r['test'], r['val'])
    chk('frontier width-64 vs final identical', '55/55', f'{same}/{n}')
    s1 = ph('stage1', 'mlp64')
    s2 = ph('stage2', 'mlp64')
    m = k = 0
    for r in s2:
        if r['arm'] != 'loop':
            continue
        for q in s1:
            if (q['task'], q['cfg'], q['seed'], q['lr'], q['steps']) == (r['task'], r['cfg'], r['seed'], r['lr'], r['steps']):
                m += 1
                k += q['val'] == r['val']
    chk('stage-2 loop rows equal stage-1 rows', '12/12', f'{k}/{m}')


def s_div():
    print('\n## Section 6: divergences and collapses (per run)')
    ru = runs(ALL)
    st2 = [u for u in ru if u['phase'] == 'stage2']
    for arm, cl in (('loop', (6, 7)), ('plain-flop', (5, 5)), ('plain-param', (3, 1)), ('plain-same', (2, 1))):
        got = tuple(sum(u['div'] for u in st2 if u['arch'] == a and u['arm'] == arm) for a in ('mlp64', 'mlp32'))
        chk(f'stage-2 diverged runs {arm} mlp64/mlp32', cl, got, 2)
        chk(f'stage-2 runs {arm} per arch', (36, 36), tuple(sum(1 for u in st2 if u['arch'] == a and u['arm'] == arm)
                                                           for a in ('mlp64', 'mlp32')), 2)
    chk('stage-2 diverged runs total', 30, sum(u['div'] for u in st2))
    chk('stage-2 diverged runs all at lr 0.1', {0.1}, {u['lr'] for u in st2 if u['div']})
    late = [(u['arch'], u['task'], u['arm'], u['lr'], u['seed'], u['div_step']) for u in st2
            if u['div'] and not all(r['diverged'] for r in u['rows'])]
    chk('stage-2 runs that diverged after the 2000-step row', [('mlp64', 'global', 'loop', 0.1, 100, 3487)], late)
    chk('stage-1 divergences mlp64 / mlp32 (runs)', (131, 28),
        tuple(sum(u['div'] for u in ru if u['phase'] == 'stage1' and u['arch'] == a) for a in ('mlp64', 'mlp32')), 2)
    chk('capacity stage-1 divergences', '4/576',
        f"{sum(u['div'] for u in ru if u['phase'] == 'cap-stage1')}/{sum(1 for u in ru if u['phase'] == 'cap-stage1')}")
    chk('capacity stage-2 loop divergences', '2/18',
        f"{sum(u['div'] for u in ru if u['phase'] == 'cap-stage2' and u['arm'] == 'loop')}/"
        f"{sum(1 for u in ru if u['phase'] == 'cap-stage2' and u['arm'] == 'loop')}")
    xs = [u for u in ru if u['phase'] == 'xstage2']
    chk('exploratory stage-2 divergences', ('3/9', {0.1}), (f"{sum(u['div'] for u in xs)}/{len(xs)}",
                                                           {u['lr'] for u in xs if u['div']}), 2)
    col = Counter(u['phase'] for u in ru if u['col'])
    chk('collapses stage 1 (mlp64, mlp32)', (45, 32, 13), (col['stage1'], sum(u['col'] for u in ru if u['phase'] ==
                                                                               'stage1' and u['arch'] == 'mlp64'),
                                                          sum(u['col'] for u in ru if u['phase'] == 'stage1' and
                                                              u['arch'] == 'mlp32')), 3)
    chk('collapses stage 2', 20, col['stage2'])
    chk('collapses recipe grids (all mlp32)', (3, 3), (col['recipe'], sum(u['col'] for u in ru if u['phase'] == 'recipe'
                                                                          and u['arch'] == 'mlp32')), 2)
    capc = [u for u in ru if u['col'] and u['phase'] in ('cap-recipe', 'cap-stage1', 'cap-stage2')]
    chk('capacity tuning collapses total / by phase', (20, 3, 1, 16),
        (len(capc), col['cap-recipe'], col['cap-stage1'], col['cap-stage2']), 4)
    chk('capacity tuning collapses by lr 0.01/0.03/0.1', (1, 3, 16),
        tuple(sum(u['lr'] == lr for u in capc) for lr in (0.01, 0.03, 0.1)), 3)
    chk('collapses final / fresh / frontier', (1, 1, 1), (col['final'], col['fresh'], col['frontier']), 3)
    fin_fail = sorted((u['arch'], u['task'], u['arm'], u['seed']) for u in ru if u['phase'] == 'final' and
                      (u['div'] or u['col']))
    chk('final failed runs (mlp32 global plain-flop seeds 0,1,3,5,9 only)',
        [('mlp32', 'global', 'plain-flop', s) for s in (0, 1, 3, 5, 9)], fin_fail)
    fr_fail = sorted((u['arch'], u['task'], u['arm'], u['seed']) for u in ru if u['phase'] == 'fresh' and
                     (u['div'] or u['col']))
    chk('fresh failed runs', [('mlp32', 'global', 'plain-flop', 11), ('mlp32', 'global', 'plain-flop', 15),
                              ('mlp32', 'global', 'plain-flop', 19), ('mlp64', 'planted', 'loop', 16)], fr_fail)
    chk('fresh runs mlp64 / mlp32', (100, 150), (sum(1 for u in ru if u['phase'] == 'fresh' and u['arch'] == 'mlp64'),
                                                 sum(1 for u in ru if u['phase'] == 'fresh' and u['arch'] == 'mlp32')), 2)
    chk('final mlp64 failed runs', 0, sum(u['div'] or u['col'] for u in ru if u['phase'] == 'final' and
                                          u['arch'] == 'mlp64'))


def s_explor(tables):
    print('\n## Section 4f: exploratory plain-param+1')
    x2 = ph('xstage2')
    b, tab = pick_recipe(x2, 'planted')
    chk('xstage2 pick and val %', ((0.01, 4000), '88.12'), (b, pct(tab[b])), 3)
    chk('xstage2 grid complete', 18, len({(r['lr'], r['steps'], r['seed']) for r in x2}))
    xf = ph('xfinal')
    chk('xfinal net, params, MACs', (7, 26369, 25920), (xf[0]['depth'], *plain_cost(20, 64, 7, 1)), 3)
    chk('xfinal rows all 7 x 64, at 0.01/4000', True, all(r['depth'] == 7 and (r['lr'], r['steps']) == (0.01, 4000)
                                                          and r['params'] == 26369 for r in xf))
    chk('plain-param+1 has 12% more params than the loop', '12', f'{100 * (26369 / 23509 - 1):.0f}')
    for seeds, mean_cl, cl, mk in ((FINAL, '87.73', '+2.81 [+2.35, +3.28] 10/10', 'WORKS'),
                                   (FRESH, '88.84', '-2.43 [-10.52, +2.04] 8/10', 'UNCLEAR')):
        X = {r['seed']: r['test'] for r in xf if r['seed'] in seeds}
        phase = 'final' if seeds == FINAL else 'fresh'
        A = {r['seed']: r['test'] for r in tables[(phase, 'mlp64', 'planted', 'loop')]}
        ci = pdiff(A, X)[0]
        chk(f'xfinal control test mean seeds {seeds[0]}-{seeds[-1]}', mean_cl, f'{100 * np.mean(list(X.values())):.2f}')
        chk(f'xfinal failed runs seeds {seeds[0]}-{seeds[-1]}', 0,
            sum(r['diverged'] or r['train'] < 0.55 for r in xf if r['seed'] in seeds))
        chk_ci(f'4f loop - plain-param+1 seeds {seeds[0]}-{seeds[-1]}', cl, ci)
        chk_mark(f'4f loop - plain-param+1 seeds {seeds[0]}-{seeds[-1]}', mk, ci)
        if seeds == FRESH:
            A.pop(16)
            chk_ci('4f fresh without seed 16', '+1.46 [+0.56, +2.29] 8/9', pdiff(A, X)[0])


def s_repair(tables):
    print('\n## Repair section B1: before / after, from the superseded r1 files')
    for arch, t, cells in (('mlp64', 'planted', (('final', '+2.01 [+1.21, +2.75] 8/10', 'WORKS', '-0.53 [-1.49, +0.35] 4/10'),
                                                 ('fresh', '-2.78 [-10.82, +1.77] 7/10', 'UNCLEAR', None))),
                           ('mlp32', 'digits10', (('final', '+0.78 [+0.14, +1.53] 7/10', 'WORKS', '-2.11 [-3.06, -1.14] 1/10'),
                                                  ('fresh', '+0.14 [-0.50, +0.83] 5/10', 'UNCLEAR', '-1.56 [-2.45, -0.72] 2/10')))):
        for phase, cl_old, mk_old, cl_diff in cells:
            old = [r for r in load(f't2_{phase}_{arch}_s*_r1_flopdepth.jsonl', SUP) if r['task'] == t and r['arm'] == 'plain-flop']
            chk(f'superseded {phase} {arch} {t} plain-flop rows are the formula depth', True,
                len(old) == 10 and all(r['depth'] == flop_formula(parse(r['cfg'])) for r in old))
            O = {r['seed']: r['test'] for r in old}
            A = {r['seed']: r['test'] for r in tables[(phase, arch, t, 'loop')]}
            N = {r['seed']: r['test'] for r in tables[(phase, arch, t, 'plain-flop')]}
            ci = pdiff(A, O)[0]
            chk_ci(f'v0 HT6 {arch} {t} {phase}', cl_old, ci)
            chk_mark(f'v0 HT6 {arch} {t} {phase}', mk_old, ci)
            if cl_diff:
                chk_ci(f'r1 control - v0 control {arch} {t} {phase}', cl_diff, pdiff(N, O)[0])
            # loop rows used for v0 are the same rows as now
            oldloop = [r for r in load(f't2_{phase}_{arch}_s*_r1_flopdepth.jsonl', SUP) if r['task'] == t and r['arm'] == 'loop']
            chk(f'loop rows in the superseded {phase} {arch} file equal the current ones', True,
                {r['seed']: r['test'] for r in oldloop} == A)
    # v0 13x64 vs 17x64 sensitivity seed 16 dropped
    old = {r['seed']: r['test'] for r in load('t2_fresh_mlp64_s*_r1_flopdepth.jsonl', SUP)
           if r['task'] == 'planted' and r['arm'] == 'plain-flop' and r['seed'] != 16}
    A = {r['seed']: r['test'] for r in tables[('fresh', 'mlp64', 'planted', 'loop')] if r['seed'] != 16}
    chk_ci('repair table: v0 HT6 fresh planted without seed 16', '+1.07 [+0.13, +2.07] 7/9', pdiff(A, old)[0])
    old2 = [r for r in load('t2_stage2_mlp64_s*_r1_flopdepth.jsonl', SUP) if r['task'] == 'planted' and r['arm'] == 'plain-flop']
    b, tab = pick_recipe(old2, 'planted')
    chk('v0 17 x 64 stage-2 pick (val %)', ((0.01, 4000), '88.23'), (b, pct(tab[b])), 3)
    old3 = [r for r in load('t2_stage2_mlp32_s*_r1_flopdepth.jsonl', SUP) if r['task'] == 'digits10' and r['arm'] == 'plain-flop']
    b, tab = pick_recipe(old3, 'digits10')
    chk('v0 9 x 32 stage-2 pick (val %)', ((0.03, 4000), '96.29'), (b, pct(tab[b])), 3)
    # B3: v0 rows, divergences per run; the lr 0.03 one
    v0 = [r for r in load('t2_stage2_*_r1_flopdepth.jsonl', SUP)]
    ru = runs(v0)
    chk('v0 stage-2 rows: diverged runs total (RESULT: 28)', 28, sum(u['div'] for u in ru))
    lr03 = [(u['arch'], u['task'], u['arm'], u['seed'], u['last']['depth']) for u in ru if u['div'] and u['lr'] == 0.03]
    chk('v0 lr-0.03 stage-2 divergence was the superseded 17 x 64 control', [('mlp64', 'planted', 'plain-flop', lr03[0][3]
                                                                                if lr03 else None, 17)], lr03)


def s_supersede():
    print('\n## Repair record keeping: r1 supersede counts and byte-identical carry-back')
    files = sorted(glob.glob(os.path.join(SUP, 't2_*_r1_flopdepth.jsonl')))
    chk('r1 superseded files', 14, len(files))
    tot = kept = 0
    sup_by = Counter()
    bad_carry = 0
    for p in files:
        base = os.path.basename(p)[:-len('_r1_flopdepth.jsonl')]
        cur = os.path.join(RES, base + '.jsonl')
        with open(p) as f:
            old = [l for l in f if l.strip()]
        with open(cur) as f:
            now = [l for l in f if l.strip()]
        tot += len(old)
        nowset = set(now)
        carried = [l for l in old if l in nowset]
        kept += len(carried)
        # carried-back lines must be the first lines of the current file, in order
        bad_carry += now[:len(carried)] != carried
        for l in old:
            if l not in nowset:
                r = json.loads(l)
                sup_by[r.get('phase') or ('check' if 'check' in r else 'pick')] += 1
        # every superseded run row is a plain-flop row of an i = 1 cell whose depth changed (or a check/pick row)
        for l in old:
            if l in nowset:
                continue
            r = json.loads(l)
            if 'phase' in r:
                ok = r['arm'] == 'plain-flop' and (r['arch'], r['task']) in (('mlp64', 'planted'), ('mlp32', 'digits10'))
                if not ok:
                    print('UNEXPECTED superseded row', r)
    chk('r1 rows moved / carried back / superseded', (1816, 1154, 662), (tot, kept, tot - kept), 3)
    chk('r1 superseded by kind: check, stage2, final, fresh, pick', (584, 36, 20, 20, 2),
        (sup_by['check'], sup_by['stage2'], sup_by['final'], sup_by['fresh'], sup_by['pick']), 5)
    chk('carried-back lines are the leading lines of each current file (files violating)', 0, bad_carry)
    # v1 counts
    v1 = sorted(glob.glob(os.path.join(SUP, 't2_*_v1_tiebug.jsonl')))
    n1 = sum(sum(1 for l in open(p) if l.strip()) for p in v1)
    chk('v1 tie-rule files / rows', (15, 3119), (len(v1), n1), 2)
    carried = 0
    picks_sup = run_sup = 0
    for p in v1:
        base = os.path.basename(p)[:-len('_v1_tiebug.jsonl')]
        succ = os.path.join(SUP, base + '_r1_flopdepth.jsonl')
        if not os.path.exists(succ):
            succ = os.path.join(RES, base + '.jsonl')
        with open(p) as f:
            old = [l for l in f if l.strip()]
        with open(succ) as f:
            nowset = set(l for l in f if l.strip())
        c = sum(l in nowset for l in old)
        carried += c
        if 'picks' in base:
            picks_sup += len(old) - c
        else:
            run_sup += len(old) - c
    chk('v1 rows carried back / superseded (run, pick)', (2256, 863, 782, 81), (carried, n1 - carried, run_sup, picks_sup), 4)


def s_v1_flips():
    print('\n## Deviation 1: picks the v1 rule (means rounded to 1e-9) would flip on the current rows')
    def v1_best(tab_float, cost):
        m = max(round(v, 9) for v in tab_float.values())
        return min([k for k in tab_float if round(tab_float[k], 9) == m], key=cost)

    def fmean(rs_by_seed, metric, task):
        return float(np.mean([rs_by_seed[s][metric] if s in rs_by_seed else float(chance(task)) for s in TUNE]))
    flips = []
    for arch in ('mlp64', 'mlp32'):
        for t in TASKS:
            groups = []
            q = [r for r in ph('recipe', arch) if r['task'] == t]
            if q:
                groups.append(('base', q))
            for arm in ARMS[:4]:
                groups.append((arm, [r for r in ph('stage2', arch) if r['task'] == t and r['arm'] == arm]))
            for lab, q in groups:
                by = defaultdict(dict)
                for r in q:
                    by[(r['lr'], r['steps'])][r['seed']] = r
                tf = {k: fmean(v, 'val', t) for k, v in by.items()}
                cur = pick_recipe(q, t)[0]
                old = v1_best(tf, lambda k: (k[1], k[0]))
                if cur != old:
                    flips.append((arch, t, lab, cur, old))
            s1 = [r for r in ph('stage1', arch) if r['task'] == t]
            by = defaultdict(dict)
            for r in s1:
                by[r['cfg']][r['seed']] = r
            order = {key(c): k for k, c in enumerate(CONFIGS)}
            tf = {k: fmean(by[k], 'val', t) for k in order}
            macs = {k: next(iter(by[k].values()))['macs'] for k in order}
            cur = pick_stage1(s1, t)[0]
            old = v1_best(tf, lambda k: (macs[k], order[k]))
            if cur != old:
                flips.append((arch, t, 'stage1', cur, old))
    for f in flips:
        note(f'flip: {f}')
    chk('v1 rule flips on the current rows', 5, len(flips))
    chk('flipped picks', {('mlp64', 'digits2', 'base'), ('mlp64', 'digits2', 'plain-same'),
                          ('mlp64', 'digits2', 'plain-param'), ('mlp64', 'digits10', 'plain-param'),
                          ('mlp32', 'digits2', 'stage1')}, {f[:3] for f in flips})
    old = [r for r in load('t2_picks_v1_tiebug.jsonl', SUP) if r['kind'] == 'stage1_pick'
           and r['arch'] == 'mlp64' and r['task'] == 'digits2']
    chk('v1 mlp64 digits2 stage-1 pick', {'mlp_24_T2'}, {r['cfg'] for r in old})


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    s_integrity()
    s_logs()
    s_checks()
    picks = s_picks()
    tables = s_final(picks)
    s_sec5(tables, picks)
    s_hyp(tables)
    s_sens(tables)
    s_stage1_tables()
    s_capacity()
    s_frontier(picks)
    s_div()
    s_explor(tables)
    s_repair(tables)
    s_supersede()
    s_v1_flips()
    print(f'\n## Summary\nchecks: {N_CHECK}; numbers covered: {N_NUM}; mismatches: {len(BAD)}')
    for b in BAD:
        print('  MISMATCH', b)
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
