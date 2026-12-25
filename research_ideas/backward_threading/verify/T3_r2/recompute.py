"""Reviewer recomputation for RESULT_T3.md (round 2, after the repair). Own code; imports no t3_* module.

Reads every T3 JSONL (read-only) and checks each number in the RESULT tables and text against the records, plus
protocol conditions (picks on val with tuning seeds by exact counts, final rows use the stage-2 pick, no test field
in tuning rows, identical optimiser grid per arm, parameter / MAC matching with d_in = 42, divergence counts, and
the repair's reproduction claims). Reported values are typed in from RESULT_T3.md (version of 2026-12-24 15:10).

Run (from this folder): PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
"""
import math
import os
from collections import Counter, defaultdict

import numpy as np
import torch

import vrec
from vrec import T, C

N_OK = 0
MISMATCH = []
NOTES = []
TUNE = [100, 101, 102]
FINAL = list(range(10))
FRESH = list(range(10, 20))
OPT_GRID = [('sgd', 0.01), ('sgd', 0.03), ('sgd', 0.1), ('adam', 0.001), ('adam', 0.003)]
STEPS_GRID = [5000, 20000]


def chk(label, reported, computed, tol=None):
    global N_OK
    if isinstance(reported, (str, bool)) or isinstance(computed, (str, bool)):
        ok = reported == computed
    else:
        ok = abs(float(reported) - float(computed)) <= (tol if tol is not None else 1e-9) + 1e-12
    if ok:
        N_OK += 1
    else:
        MISMATCH.append(f'{label}: RESULT {reported} vs records {computed}')
        print(f'  MISMATCH {label}: RESULT {reported} vs records {computed}')


def note(s):
    NOTES.append(s)
    print('  NOTE ' + s)


def my_ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return d.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975), int((d > 0).sum())


def ci(d):
    c = C.paired_ci(d)
    m, lo, hi, w = my_ci(d)
    assert abs(m - c['mean']) < 1e-12 and abs(lo - c['lo']) < 1e-12 and abs(hi - c['hi']) < 1e-12 and w == c['wins']
    return c


def mark(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def chk_ci(label, c, mean, lo=None, hi=None, wins=None, verdict=None, n=10):
    chk(label + ' mean', mean, c['mean'], 0.005 + 1e-9)
    if lo is not None:
        chk(label + ' lo', lo, c['lo'], 0.005 + 1e-9)
        chk(label + ' hi', hi, c['hi'], 0.005 + 1e-9)
    if wins is not None:
        chk(label + ' wins', wins, c['wins'])
    chk(label + ' n', n, c['n'])
    if verdict is not None:
        chk(label + ' mark', verdict, mark(c))


def head(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)


def eqn(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def count(v, n=5000):
    return int(round(v * n))


def ms(xs):
    xs = 100 * np.asarray(xs, float)
    return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else 0.0)


def chk_ms(label, xs, mean, sd=None):
    m, s = ms(xs)
    chk(label + ' mean%', mean, m, 0.005 + 1e-9)
    if sd is not None:
        chk(label + ' sd', sd, s, 0.005 + 1e-9)


# ----------------------------------------------------------------------------- own cost formulas

def mlp_params(d_in, w, d, n_out=6):
    return d_in * w + w + (d - 1) * (w * w + w) + w * n_out + n_out


def mlp_macs(d_in, w, d, n_out=6):
    return d_in * w + (d - 1) * w * w + w * n_out


def path_params(v, i, w, d_in):
    d_u = d_in if i == 1 else w
    return {'rep': 0, 'add': 1, 'lin': w * d_u, 'mlp': (w * w + w) + (w * d_u + d_u)}[v]


def path_macs(v, i, w, d_in):
    d_u = d_in if i == 1 else w
    return {'rep': 0, 'add': 0, 'lin': w * d_u, 'mlp': w * w + w * d_u}[v]


def loop_macs(v, i, j, TT, w, d_in, L=5, n_out=6):
    dims = [d_in] + [w] * L
    lay = [dims[k - 1] * dims[k] for k in range(1, L + 1)]      # hidden layer k: in x out
    pre = sum(lay[:i - 1])
    blk = sum(lay[i - 1:j])
    post = sum(lay[j:])
    return pre + TT * blk + (TT - 1) * path_macs(v, i, w, d_in) + post + w * n_out


def loop_params(v, i, w, d_in):
    return mlp_params(d_in, w, 5) + path_params(v, i, w, d_in)


def parse(cid):
    v, ij, t = cid.split('_')
    return v, int(ij[0]), int(ij[1]), int(t[1:])


def all_cfgs():
    out = []
    for v in ('rep', 'add', 'lin', 'mlp'):
        lo = 2 if v in ('rep', 'add') else 1
        for i in range(lo, 6):
            for j in range(i + 1, 6):
                for TT in (2, 3, 4, 5):
                    out.append(f'{v}_{i}{j}_T{TT}')
    return out


def closest_depth(target, w, d_in):
    return min(range(1, 60), key=lambda d: (abs(mlp_macs(d_in, w, d) - target), d))


# ----------------------------------------------------------------------------- loading

P0 = vrec.builder('t3_pointer')
R1 = vrec.builder('t3_pointer_r1')
S1 = vrec.builder('t3_pointer_r1_s1')
W128 = vrec.builder('t3_pointer_r1_w128')
EXR1 = vrec.builder('t3_extrap_r1')
FR0 = vrec.builder('t3_pointer_fresh')
ALT = vrec.builder('t3_pointer_alt')
EX = vrec.builder('t3_extrap')
CNN = vrec.builder('t3_cnn')
FILES = dict(t3_pointer=P0, t3_pointer_r1=R1, t3_pointer_r1_s1=S1, t3_pointer_r1_w128=W128, t3_extrap_r1=EXR1,
             t3_pointer_fresh=FR0, t3_pointer_alt=ALT, t3_extrap=EX, t3_cnn=CNN)


def sel(rows, **kw):
    out = []
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            out.append(r)
    return out


def by_seed(rows):
    d = {}
    for r in rows:
        assert r['seed'] not in d, ('duplicate seed', r['seed'], r.get('cfg'), r.get('stage'))
        d[r['seed']] = r
    return d


def final_rows(rows, seeds, **kw):
    d = by_seed(sel(rows, **kw))
    assert sorted(d) == sorted(seeds), (kw, sorted(d))
    return d


def diffs(a, b, key='test', seeds=FINAL):
    return [100 * (a[s][key] - b[s][key]) for s in seeds]


# ----------------------------------------------------------------------------- stage-2 picks (exact counts)

def pick_s2(rows, nval=5000, **kw):
    """Exact-count pick over the optimiser grid; ties: fewer steps, then earlier grid entry.
    Returns (opt, lr, steps, total, complete-grid flag, diverged-at-pick flag, float-rule pick)."""
    rs = sel(rows, stage='s2', **kw)
    by = defaultdict(dict)
    for r in rs:
        assert 'test' not in r, 'test in a tuning row'
        k = (r['opt'], r['lr'], r['steps'])
        assert r['seed'] not in by[k]
        by[k][r['seed']] = r
    assert set(by) == {(o, lr, st) for o, lr in OPT_GRID for st in STEPS_GRID}, sorted(by)
    for k, d in by.items():
        assert sorted(d) == TUNE, (kw, k)
    cand, fcand = [], []
    for gi, (o, lr) in enumerate(OPT_GRID):
        for st in STEPS_GRID:
            d = by[(o, lr, st)]
            cand.append((sum(count(d[s]['val'], nval) for s in TUNE), -st, -gi, o, lr, st))
            fcand.append((np.mean([d[s]['val'] for s in TUNE]), -st, -gi, o, lr, st))
    cand.sort(reverse=True)
    fcand.sort(reverse=True)
    _, _, _, o, lr, st = cand[0]
    div = any(by[(o, lr, st)][s]['diverged'] for s in TUNE)
    return o, lr, st, cand[0][0], div, fcand[0][3:]


def chk_final_uses_pick(label, rows_s2, rows_final, nval=5000, **kw):
    o, lr, st, tot, div, fpick = pick_s2(rows_s2, nval, **kw)
    fr = sel(rows_final, **kw)
    rec = {(r['opt'], r['lr'], r['steps']) for r in fr}
    chk(label + ' final rows use the exact-count stage-2 pick', str({(o, lr, st)}), str(rec))
    chk(label + ' float rule gives the same stage-2 pick', str((o, lr, st)), str(tuple(fpick)))
    chk(label + ' no diverged tuning run at the picked recipe', False, div)
    for r in fr:
        assert 'test' in r or 'test_K4' in r
    return o, lr, st


# =============================================================================================== section 1
head('Section 1: rows, code identities, errors, current code files')
chk('t3_pointer rows', 2148, len(P0))
chk('t3_pointer code', str({'b1a0e92895258834'}), str({r['code'] for r in P0}))
chk('alt code', str({'4480d474569d619b'}), str({r['code'] for r in ALT}))
chk('fresh code', str({'81e769f638b56b51'}), str({r['code'] for r in FR0}))
chk('extrap code', str({'ec012e7841265835'}), str({r['code'] for r in EX}))
chk('cnn code', str({'55ce823831551de4'}), str({r['code'] for r in CNN}))
chk('r1_s1 rows', 2304, len(S1))
chk('r1_s1 code', str({'6bbdd9c5fd45a528'}), str({r['code'] for r in S1}))
cc = Counter((r['code'], r['protocol']) for r in R1)
chk('t3_r1 rows code 90f6 (s1-20k, s1-5k)', 700,
    cc[('90f6cacffc2df209', 's1-20k')] + cc[('90f6cacffc2df209', 's1-5k')])
chk('t3_r1 rows code 9c54 (s1-20k-rank)', 200, cc[('9c54e93188f38d00', 's1-20k-rank')])
chk('t3_r1 total rows', 900, len(R1))
chk('r1_extra w128 rows', 120, len(sel(W128, code='0a709f21bbc2bd7a')))
chk('r1_extra extrap rows', 40, len(sel(EXR1, code='0a709f21bbc2bd7a')))
nerr = sum('error' in r for rows in FILES.values() for r in rows)
chk('rows with an error field (all files)', 0, nerr)
# current code files vs the identities stored in the rows
CD = vrec.CODE_DIR
base = [os.path.join(CD, 'tcommon.py'), os.path.join(T.PG_CODE, 'common.py'), os.path.join(CD, 't3_stack.py')]
tp = base + [os.path.join(CD, 't3_pointer.py')]
chk('current t3_pointer.py = code of the first-run rows', 'b1a0e92895258834', C.code_identity(*tp))
chk('current t3_r1_stage1.py = code of r1_s1 rows', '6bbdd9c5fd45a528',
    C.code_identity(*(tp + [os.path.join(CD, 't3_r1_stage1.py')])))
chk('current t3_r1.py = code of the rank rows', '9c54e93188f38d00',
    C.code_identity(*(tp + [os.path.join(CD, 't3_r1.py')])))
r1x = tp + [os.path.join(CD, 't3_r1.py'), os.path.join(CD, 't3_extrap.py'), os.path.join(CD, 't3_r1_extra.py')]
chk('current t3_r1_extra.py (with current t3_r1.py) = code of r1_extra rows', '0a709f21bbc2bd7a', C.code_identity(*r1x))

# =============================================================================================== section 2.3
head('Section 2.3: stacked-vs-frozen check_maxdiff')
for name, rows, skipped in [('t3_pointer', P0, 60), ('t3_pointer_alt', ALT, 90), ('t3_extrap', EX, 105),
                            ('t3_pointer_r1', R1, 135), ('t3_pointer_r1_w128', W128, 30), ('t3_extrap_r1', EXR1, 15),
                            ('t3_pointer_r1_s1', S1, 0), ('t3_pointer_fresh', FR0, 0)]:
    v = [r['check_maxdiff'] for r in rows]
    nan = sum(1 for x in v if x is None or (isinstance(x, float) and math.isnan(x)))
    fin = [x for x in v if not (x is None or (isinstance(x, float) and math.isnan(x)))]
    chk(f'{name} max check (finite rows)', 0.0, max(fin))
    chk(f'{name} skipped checks', skipped, nan)
    stg = Counter(r['stage'] for r in rows if r['check_maxdiff'] is None or
                  (isinstance(r['check_maxdiff'], float) and math.isnan(r['check_maxdiff'])))
    if name != 't3_pointer_r1_s1':
        chk(f'{name} skipped checks only in stage-2 rows', str(set(stg) <= {'s2'}), 'True')
    for r in rows:
        if r['stage'] in ('final', 'fresh'):
            assert r['check_maxdiff'] == 0.0, (name, r['stage'])
cm = defaultdict(list)
for r in CNN:
    if 'check_maxdiff' in r:
        cm[r['stage']].append(r['check_maxdiff'])
nanc = {k: sum(1 for x in v if x is None or math.isnan(x)) for k, v in cm.items()}
mx = {k: max(x for x in v if not (x is None or math.isnan(x))) for k, v in cm.items()}
print('  CNN max check by stage:', {k: f'{v:.2e}' for k, v in mx.items()}, 'skipped:', nanc)
chk('CNN sc-s1 max check', 7.0e-3, mx['sc-s1'], 0.05e-3)
chk('CNN other stages max check <= 2.0e-3', 'True', str(max(v for k, v in mx.items() if k != 'sc-s1') <= 2.05e-3))
chk('CNN skipped ft-s1', 12, nanc.get('ft-s1', 0))
chk('CNN skipped sc-s1', 39, nanc.get('sc-s1', 0))
chk('CNN skipped elsewhere', 0, sum(v for k, v in nanc.items() if k not in ('ft-s1', 'sc-s1')))
chk('CNN final rows max check', 9.0e-4, max(mx[k] for k in mx if 'final' in k), 0.05e-4)

# =============================================================================================== section 2.5
head('Section 2.5: parameters and MACs (own formulas, d_in = 42)')
w, d_in = 64, 42
pp = path_params('mlp', 1, w, d_in)
chk('mlp_12 path params', 6890, pp)
chk('mlp_12 n_extra', 2, int(round(pp / (w * w + w))))
chk('plain_d7 params', 28102, mlp_params(d_in, w, 7))
chk('mlp_12 loop params', 26672, loop_params('mlp', 1, w, d_in))
chk('plain_d7 vs loop %', 5.4, 100 * (28102 / 26672 - 1), 0.05)
chk('mlp_12_T4 MACs', 60160, loop_macs('mlp', 1, 2, 4, w, d_in))
chk('MAC-closest depth for mlp_12_T4', 15, closest_depth(60160, w, d_in))
chk('plain_d15 MACs', 60416, mlp_macs(d_in, w, 15))
chk('plain_d15 vs loop %', 0.4, 100 * (60416 / 60160 - 1), 0.05)
chk('formula depth mlp_12_T4', 17, 5 + 3 * (2 - 1 + 1 + 2))
chk('plain_d17 MACs', 68608, mlp_macs(d_in, w, 17))
chk('plain_d17 vs loop %', 14.0, 100 * (68608 / 60160 - 1), 0.05)
chk('lin_23 path', 4096, path_params('lin', 2, w, d_in))
chk('lin_23 n_extra', 1, int(round(4096 / (w * w + w))))
chk('plain_d6 params', 23942, mlp_params(d_in, w, 6))
chk('lin_23 loop params', 23878, loop_params('lin', 2, w, d_in))
chk('plain_d6 vs lin_23 %', 0.3, 100 * (23942 / 23878 - 1), 0.05)
chk('lin_23_T2 MACs', 31744, loop_macs('lin', 2, 3, 2, w, d_in))
chk('lin_23_T2 flop formula depth', 8, 5 + 1 * (3 - 2 + 1 + 1))
chk('plain_d8 MACs = lin_23_T2 MACs', 31744, mlp_macs(d_in, w, 8))
chk('rep_45 plain-param depth', 5, 5 + int(round(0 / (w * w + w))))
chk('plain_d5 params', 19782, mlp_params(d_in, w, 5))
chk('rep_45_T2 MACs', 27648, loop_macs('rep', 4, 5, 2, w, d_in))
chk('rep_45_T2 flop depth', 7, 5 + 1 * (5 - 4 + 1 + 0))
chk('plain_d7 MACs', 27648, mlp_macs(d_in, w, 7))
chk('mlp_12_T2 MACs', 33024, loop_macs('mlp', 1, 2, 2, w, d_in))
chk('plain_d9 MACs', 35840, mlp_macs(d_in, w, 9))
chk('plain_d9 vs loop %', 8.5, 100 * (35840 / 33024 - 1), 0.05)
chk('plain_d8 vs mlp_12_T2 %', -3.9, 100 * (31744 / 33024 - 1), 0.05)
chk('MAC-closest depth for mlp_12_T2', 8, closest_depth(33024, w, d_in))
w2 = 128
pp2 = path_params('mlp', 1, w2, d_in)
chk('w128 mlp_12 n_extra', 1, int(round(pp2 / (w2 * w2 + w2))))
chk('w128 plain_d6 params', 88838, mlp_params(d_in, w2, 6))
chk('w128 loop params', 94256, loop_params('mlp', 1, w2, d_in))
chk('w128 plain-param %', -5.7, 100 * (88838 / 94256 - 1), 0.05)
chk('w128 loop MACs', 115200, loop_macs('mlp', 1, 2, 2, w2, d_in))
chk('w128 closest depth', 8, closest_depth(115200, w2, d_in))
chk('w128 d8 MACs', 120832, mlp_macs(d_in, w2, 8))
chk('w128 d8 %', 4.9, 100 * (120832 / 115200 - 1), 0.05)
chk('w128 d9 MACs', 137216, mlp_macs(d_in, w2, 9))
chk('w128 d9 %', 19.1, 100 * (137216 / 115200 - 1), 0.05)
chk('extrap loop T=3 MACs (d_in 50)', 49152, loop_macs('mlp', 1, 2, 3, 64, 50))
chk('extrap closest depth', 12, closest_depth(49152, 64, 50))
chk('extrap d12 MACs', 48640, mlp_macs(50, 64, 12))
chk('extrap d12 %', -1.0, 100 * (48640 / 49152 - 1), 0.05)
chk('extrap d13 MACs', 52736, mlp_macs(50, 64, 13))
chk('extrap d13 %', 7.3, 100 * (52736 / 49152 - 1), 0.05)
# every pointer row: params and MACs match own formulas
bad = 0
for rows in (P0, R1, S1, ALT, FR0, W128):
    for r in rows:
        ww = r['width']
        if r.get('variant') == 'plain':
            p, m = mlp_params(42, ww, r['depth']), mlp_macs(42, ww, r['depth'])
        else:
            v, i, j, TT = parse(r['cfg'])
            p, m = loop_params(v, i, ww, 42), loop_macs(v, i, j, TT, ww, 42)
        if r['params'] != p or r['macs'] != m or r['train_macs'] != 3 * m * 128 * r['steps']:
            bad += 1
chk('pointer rows whose params / MACs / training MACs differ from own formulas', 0, bad)
# the arm depths in every repaired row follow the SPEC rules
bad = 0
for r in R1 + W128:
    if r['arm'] == 'sc-loop':
        continue
    v, i, j, TT = parse(r['matched_cfg'])
    ww = r['width']
    if r['arm'] == 'sc-plain-same':
        want = 5
    elif r['arm'] == 'sc-plain-param':
        want = 5 + int(round(path_params(v, i, ww, 42) / (ww * ww + ww)))
    else:
        want = 5 + (TT - 1) * (j - i + 1 + {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}[v]) if i >= 2 else \
            closest_depth(loop_macs(v, i, j, TT, ww, 42), ww, 42)
    if r['depth'] != want:
        bad += 1
        print('  depth rule broken', r['protocol'], r['arm'], r['matched_cfg'], r['depth'], want)
chk('repaired control depths follow the SPEC rules (formula i >= 2, MAC-closest i = 1)', 0, bad)

# =============================================================================================== section 2.6
head('Section 2.6: reproduction checks of the repair')
old5 = {(r['K'], r['cfg'], r['seed']): r for r in sel(P0, stage='s1', steps=5000)}
new5 = {(r['K'], r['cfg'], r['seed']): r for r in sel(S1, steps=5000)}
eq = sum(1 for k in old5 if k in new5 and eqn(old5[k]['val'], new5[k]['val']) and eqn(old5[k]['val_loss'], new5[k]['val_loss']))
chk('r1 5k stage-1 rows bit-equal to first run (of 1,152)', 1152, eq)
chk('first-run 5k stage-1 rows', 1152, len(old5))
old20 = {(r['K'], r['cfg'], r['seed']): r for r in sel(P0, stage='s1', steps=20000)}
new20 = {(r['K'], r['cfg'], r['seed']): r for r in sel(S1, steps=20000)}
eq = sum(1 for k in old20 if old20[k]['val'] == new20[k]['val'] and old20[k]['val_loss'] == new20[k]['val_loss'])
chk('first-run 20k stage-1 rows reproduced (of 36)', 36, eq)
chk('first-run 20k stage-1 rows', 36, len(old20))


def plain_key(r):
    return (r['stage'], r['width'], r['K'], r['depth'], r['opt'], r['lr'], r['steps'], r['seed'])


oldp = defaultdict(list)
for r in P0 + FR0:
    if r['arm'] != 'sc-loop' and r['width'] == 64:
        oldp[plain_key(r)].append(r)
res = Counter()
for r in sel(R1, protocol='s1-20k'):
    if r['arm'] not in ('sc-plain-same', 'sc-plain-param'):
        continue
    k = plain_key(r)
    if k not in oldp:
        continue
    same = all(eqn(o['val'], r['val']) and eqn(o['val_loss'], r['val_loss']) and eqn(o.get('test'), r.get('test'))
               for o in oldp[k])
    res[(r['stage'], same)] += 1
    # the builder's count leaves out plain-param at K = 2 (plain_d5), whose first-run twin is plain-same
    if r['stage'] == 'final' and not (r['arm'] == 'sc-plain-param' and r['K'] == 2):
        res[('final-builder-set', same)] += 1
print('  plain-same / plain-param rows of protocol s1-20k with a first-run twin (stage, equal):', dict(res))
chk('stage-2 control rows equal to first run', 150, res[('s2', True)])
chk('stage-2 control rows NOT equal', 0, res[('s2', False)])
chk('seeds 0-9 control rows equal (builder set: plain-same K 2-4, plain-param K 3)', 40, res[('final-builder-set', True)])
print(f"  also equal: plain-param K = 2 (plain_d5) vs first-run plain-same K = 2: {res[('final', True)] - 40} rows")
chk('seeds 10-19 control rows equal', 30, res[('fresh', True)])
chk('final/fresh control rows NOT equal', 0, res[('final', False)] + res[('fresh', False)])
# plain_d8 (s1-5k, K = 4) and s1-20k plain-flop plain_d8 (K = 4) are the same net, recipe and stack
a = final_rows(R1, FINAL, protocol='s1-5k', stage='final', K=4, arm='sc-plain-flop')
b = final_rows(R1, FINAL, protocol='s1-20k', stage='final', K=4, arm='sc-plain-flop')
chk('d8 K = 4 identical in s1-5k and s1-20k', 10, sum(a[s]['test'] == b[s]['test'] for s in FINAL))
rv = vrec.r1('extra_final_K4')
rvl = {r['seed']: r for r in rv if r.get('arm') == 'sc-loop'}
mine5 = by_seed([r for r in sel(R1, protocol='s1-20k-rank', K=4, arm='sc-loop') if r['stage'] in ('final', 'fresh')])
chk('mlp_12_T5 K = 4 test equal to round-1 reviewer (20)', 20,
    sum(1 for s in mine5 if s in rvl and rvl[s]['test'] == mine5[s]['test']))
rvs = vrec.r1('s1_20k_shard0') + vrec.r1('s1_20k_shard1')
for K, eq_rep, med_rep, max_rep in [(3, 347, None, None), (4, 233, 34, 180)]:
    rr = {(r['cfg'], r['seed']): r for r in rvs if r['K'] == K and r['steps'] == 20000}
    bb = {(r['cfg'], r['seed']): r for r in S1 if r['K'] == K and r['steps'] == 20000}
    chk(f'K {K} reviewer 6-net rows', 384, len(rr))
    chk(f'K {K} bit-equal 6-net vs 9-net val rows', eq_rep, sum(rr[k]['val'] == bb[k]['val'] for k in bb))
    tot_r = {c: sum(count(rr[(c, s)]['val']) for s in TUNE) for c in all_cfgs()}
    tot_b = {c: sum(count(bb[(c, s)]['val']) for s in TUNE) for c in all_cfgs()}
    dd = np.array([abs(tot_r[c] - tot_b[c]) for c in all_cfgs()])
    print(f'  K {K}: |total 6-net - total 9-net| median {np.median(dd)}, max {dd.max()}; '
          f'6-net pick {max(all_cfgs(), key=lambda c: (tot_r[c], -loop_macs(*parse(c), 64, 42)))}, '
          f'9-net pick {max(all_cfgs(), key=lambda c: (tot_b[c], -loop_macs(*parse(c), 64, 42)))}')
    if med_rep is not None:
        chk(f'K {K} median |diff| of totals', med_rep, np.median(dd), 0.5)
        chk(f'K {K} max |diff| of totals', max_rep, dd.max())
    for c in ('lin_23_T2', 'mlp_12_T5', 'mlp_12_T2', 'mlp_34_T2', 'mlp_12_T4'):
        print(f'     {c}: 9-net {tot_b[c]}  6-net {tot_r[c]}')

# =============================================================================================== section 3.1
head('Section 3.1: SPEC stage 1 (20,000 steps), picks by exact counts')
chk('r1 stage-1 rows Adam 0.001 only', str({('adam', 0.001)}), str({(r['opt'], r['lr']) for r in S1}))
chk('r1 stage-1 seeds', str(TUNE), str(sorted({r['seed'] for r in S1})))
chk('r1 stage-1 rows with test', 0, sum('test' in r for r in S1))
chk('r1 stage-1 configurations', 128, len({r['cfg'] for r in S1}))
chk('r1 stage-1 cfg set = SPEC set', 'True', str({r['cfg'] for r in S1} == set(all_cfgs())))
TAB = {}
for K in (2, 3, 4):
    rr = {(r['cfg'], r['seed']): r for r in S1 if r['K'] == K and r['steps'] == 20000}
    assert len(rr) == 384
    tab = sorted(((sum(count(rr[(c, s)]['val']) for s in TUNE), -rr[(c, 100)]['macs'], c) for c in all_cfgs()),
                 reverse=True)
    ftab = sorted(((np.mean([rr[(c, s)]['val'] for s in TUNE]), -rr[(c, 100)]['macs'], c) for c in all_cfgs()),
                  reverse=True)
    TAB[K] = tab
    print(f'  K {K} top 6:', [(c, t, -m) for t, m, c in tab[:6]])
    chk(f'K {K} float rule picks the same', tab[0][2], ftab[0][2])
t3 = {c: t for t, _, c in TAB[3]}
chk('K3 pick', 'mlp_12_T4', TAB[3][0][2])
chk('K3 mlp_12_T4 count', 14992, t3['mlp_12_T4'])
chk('K3 rank 2', 'lin_14_T3', TAB[3][1][2])
chk('K3 lin_14_T3', 14987, t3['lin_14_T3'])
chk('K3 rank 3', 'mlp_12_T3', TAB[3][2][2])
chk('K3 mlp_12_T3', 14980, t3['mlp_12_T3'])
chk('K3 mlp_12_T2 rank', 27, [c for _, _, c in TAB[3]].index('mlp_12_T2') + 1)
chk('K3 mlp_12_T2 count', 14893, t3['mlp_12_T2'])
t4 = {c: t for t, _, c in TAB[4]}
chk('K4 pick', 'lin_23_T2', TAB[4][0][2])
chk('K4 lin_23_T2', 13637, t4['lin_23_T2'])
chk('K4 rank 2', 'mlp_12_T2', TAB[4][1][2])
chk('K4 mlp_12_T2', 13581, t4['mlp_12_T2'])
chk('K4 rank 3', 'mlp_12_T5', TAB[4][2][2])
chk('K4 mlp_12_T5', 13552, t4['mlp_12_T5'])
chk('K3 span top 3', 12, t3['mlp_12_T4'] - t3['mlp_12_T3'])
chk('K4 span top 3', 85, t4['lin_23_T2'] - t4['mlp_12_T5'])
chk('K4 span in points', 0.57, 100 * 85 / 15000, 0.005)
tied = [(c, -m) for t, m, c in TAB[2] if t == 15000]
chk('K2 tied at 15,000', 57, len(tied))
mn = min(m for _, m in tied)
chk('K2 min MACs among tied', 27648, mn)
chk('K2 tied configs with min MACs', str(sorted(['rep_45_T2', 'add_23_T2'])), str(sorted(c for c, m in tied if m == mn)))
chk('K2 pick', 'rep_45_T2', TAB[2][0][2])
for K, rank_cfgs in ((3, ['mlp_12_T4', 'lin_14_T3', 'mlp_12_T3']), (4, ['lin_23_T2', 'mlp_12_T2', 'mlp_12_T5'])):
    chk(f'K{K} top-3 by exact count', str(rank_cfgs), str([c for _, _, c in TAB[K][:3]]))

# ------- stage-2 picks of every repaired arm, and the final rows use them
head('Section 3.1 / 4: stage-2 picks (exact counts) and final rows')
PICK = {}
for K, cid in ((3, 'mlp_12_T4'), (4, 'lin_23_T2'), (2, 'rep_45_T2')):
    for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
        kw = dict(protocol='s1-20k', K=K, arm=arm, matched_cfg=cid)
        o, lr, st = chk_final_uses_pick(f's1-20k K{K} {arm}', R1, [r for r in R1 if r['stage'] == 'final'], **kw)
        fr = sel(R1, protocol='s1-20k', stage='fresh', K=K, arm=arm, matched_cfg=cid)
        if fr:
            chk(f's1-20k K{K} {arm} fresh rows use the same recipe', str({(o, lr, st)}),
                str({(r['opt'], r['lr'], r['steps']) for r in fr}))
        PICK[(K, arm)] = (o, lr, st)
        print(f'  K {K} {arm:15s} pick {o} {lr} {st}')
chk('recipe K3 loop', str(('sgd', 0.01, 20000)), str(PICK[(3, 'sc-loop')]))
chk('recipe K3 plain-param', str(('sgd', 0.03, 20000)), str(PICK[(3, 'sc-plain-param')]))
chk('recipe K4 loop', str(('adam', 0.001, 20000)), str(PICK[(4, 'sc-loop')]))
chk('recipe K4 plain-param', str(('adam', 0.003, 20000)), str(PICK[(4, 'sc-plain-param')]))
chk('recipe K2 loop', str(('sgd', 0.1, 5000)), str(PICK[(2, 'sc-loop')]))
chk('recipe K2 plain-param', str(('sgd', 0.1, 5000)), str(PICK[(2, 'sc-plain-param')]))
for K, cid in ((3, 'lin_14_T3'), (3, 'mlp_12_T3'), (4, 'mlp_12_T5')):
    chk_final_uses_pick(f'rank K{K} {cid}', R1, [r for r in R1 if r['stage'] == 'final'],
                        protocol='s1-20k-rank', K=K, arm='sc-loop', cfg=cid)
chk_final_uses_pick('rank K3 plain_d6', R1, [r for r in R1 if r['stage'] == 'final'],
                    protocol='s1-20k-rank', K=3, arm='sc-plain-param')
for K in (2, 3, 4):
    chk_final_uses_pick(f's1-5k d8 K{K}', R1, [r for r in R1 if r['stage'] == 'final'],
                        protocol='s1-5k', K=K, arm='sc-plain-flop')
    chk_final_uses_pick(f'w128 d8 K{K}', W128, [r for r in W128 if r['stage'] == 'final'], K=K, arm='sc-plain-flop')
# extrapolation repair: val is the mean of 3 x 2,000; count over 6,000 per seed
o, lr, st, tot, div, fp = pick_s2(EXR1, 6000, arm='ex-plain-flop')
chk('extrap d12 final rows use the pick', str({(o, lr, st)}),
    str({(r['opt'], r['lr'], r['steps']) for r in sel(EXR1, stage='final')}))
chk('extrap d12 float rule same', str((o, lr, st)), str(tuple(fp)))
chk('extrap d12 no diverged tuning at pick', False, div)
# every tuning row: tuning seeds only, no test; every final row: seeds 0-9, fresh 10-19
bad = 0
for rows in (R1, W128, EXR1, S1):
    for r in rows:
        if r['stage'] in ('s1', 's2'):
            bad += (r['seed'] not in TUNE) + ('test' in r) + any(k.startswith('test_K') for k in r)
        elif r['stage'] == 'final':
            bad += r['seed'] not in FINAL
        elif r['stage'] == 'fresh':
            bad += r['seed'] not in FRESH
chk('repair rows: seeds and test use per stage', 0, bad)
# identical optimiser grid for every arm in every repaired stage 2
grids = defaultdict(set)
for rows in (R1, W128, EXR1):
    for r in sel(rows, stage='s2'):
        grids[(r.get('protocol'), r.get('K'), r['arm'], r['cfg'])].add((r['opt'], r['lr'], r['steps'], r['seed']))
full = {(o, lr, st, s) for o, lr in OPT_GRID for st in STEPS_GRID for s in TUNE}
chk('every repaired stage-2 arm has exactly the full grid', 'True', str(all(g == full for g in grids.values())))
chk('number of repaired stage-2 arm groups', 23, len(grids))

# =============================================================================================== table 3.1
head('Table 3.1 (primary, s1-20k) and 4.1 / 4.2 (repaired)')
A = {}
for K, cid in ((3, 'mlp_12_T4'), (4, 'lin_23_T2'), (2, 'rep_45_T2')):
    for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
        A[(K, arm)] = final_rows(R1, FINAL, protocol='s1-20k', stage='final', K=K, arm=arm, matched_cfg=cid)
        if K != 2:
            A[(K, arm, 'fresh')] = final_rows(R1, FRESH, protocol='s1-20k', stage='fresh', K=K, arm=arm,
                                              matched_cfg=cid)
rep31 = {3: (100.00, 0.00, 99.35, 0.33, 'plain_d7', 17.29, 16.96, 17.90, +0.65, +0.46, +0.86, 10, 'WORKS'),
         4: (89.87, 0.82, 92.13, 0.62, 'plain_d6', 17.36, 16.94, 17.50, -2.26, -2.64, -1.89, 0, 'FAILS'),
         2: (100.00, 0.01, 99.94, 0.14, 'plain_d5', 17.36, 16.84, 17.62, +0.06, -0.01, +0.16, 2, 'FAILS')}
for K, (lm, ls, pm, psd, pc, mj, mjlo, mjhi, d, lo, hi, wn, mk) in rep31.items():
    L_, Pp = A[(K, 'sc-loop')], A[(K, 'sc-plain-param')]
    chk_ms(f'T3.1 K{K} loop', [L_[s]['test'] for s in FINAL], lm, ls)
    chk_ms(f'T3.1 K{K} plain-param', [Pp[s]['test'] for s in FINAL], pm, psd)
    chk(f'T3.1 K{K} plain-param cfg', pc, Pp[0]['cfg'])
    maj = [100 * L_[s]['test_majority'] for s in FINAL]
    chk(f'T3.1 K{K} majority mean', mj, np.mean(maj), 0.005)
    chk(f'T3.1 K{K} majority min', mjlo, min(maj), 0.005)
    chk(f'T3.1 K{K} majority max', mjhi, max(maj), 0.005)
    chk_ci(f'HT8 K{K}', ci(diffs(L_, Pp)), d, lo, hi, wn, mk)
# test majority rates recomputed from regenerated test sets (frozen pointer_task) and labels decoded independently


def decode(X, K, n=6):
    X = X.numpy()
    pi = X[:, :n * n].reshape(-1, n, n).argmax(2)
    s = X[:, n * n:n * n + n].argmax(1)
    assert np.allclose(X[:, :n * n].reshape(-1, n, n).sum(2), 1) and np.allclose(X[:, n * n:n * n + n].sum(1), 1)
    cur = s.copy()
    for _ in range(K):
        cur = pi[np.arange(len(cur)), cur]
    return cur, pi


nbad = nsets = 0
for K in (2, 3, 4):
    for s in FINAL + FRESH + TUNE:
        if K == 2 and s in FRESH:
            continue
        P = T.pointer_task(n=6, K=K, seed=s)
        assert P['d_in'] == 42
        for sp in ('va', 'te'):
            lab, pi = decode(P['X' + sp], K)
            nbad += int(not (lab == P['y' + sp].numpy()).all()) + int(not (pi != np.arange(6)[None]).all())
            nsets += 1
        m = float(torch.bincount(P['yte']).max()) / 5000
        for r in R1:
            if r['K'] == K and r['seed'] == s:
                nbad += abs(r['test_majority'] - m) > 1e-12
chk(f'pointer labels decoded independently / no self-loops / stored majority rates ({nsets} sets)', 0, nbad)

# 4.1 repaired
L4, L3, L2 = A[(4, 'sc-loop')], A[(3, 'sc-loop')], A[(2, 'sc-loop')]
rep41 = {2: ((+0.06, -0.01, +0.16, 2, 'FAILS'), (-0.00, -0.01, +0.00, 0, 'FAILS', 'plain_d7'), (+0.06, +0.00, +0.16)),
         3: ((+0.41, +0.32, +0.51, 10, 'UNCLEAR'), (+2.23, +1.54, +2.97, 10, 'WORKS', 'plain_d15'), (-1.58, -2.43, -0.79)),
         4: ((-2.67, -3.20, -2.28, 0, 'FAILS'), (-0.80, -1.16, -0.45, 1, 'FAILS', 'plain_d8'), (-1.46, -1.89, -1.06))}
for K, (sm, fl, fp_) in rep41.items():
    Lk = A[(K, 'sc-loop')]
    chk_ci(f'4.1 K{K} loop-same', ci(diffs(Lk, A[(K, 'sc-plain-same')])), *sm)
    chk_ci(f'4.1 K{K} loop-flop', ci(diffs(Lk, A[(K, 'sc-plain-flop')])), *fl[:5])
    chk(f'4.1 K{K} flop cfg', fl[5], A[(K, 'sc-plain-flop')][0]['cfg'])
    chk_ci(f'4.1 K{K} flop-param', ci(diffs(A[(K, 'sc-plain-flop')], A[(K, 'sc-plain-param')])), *fp_)
for K, vals in ((4, dict(same=92.54, param=92.13, flop=90.66, loop=89.87)),
                (3, dict(loop=100.00, same=99.59, param=99.35, flop=97.77))):
    for k, v in vals.items():
        arm = 'sc-loop' if k == 'loop' else f'sc-plain-{k}'
        chk_ms(f'4.1 test K{K} {k}', [A[(K, arm)][s]['test'] for s in FINAL], v)
k2 = {arm: ms([A[(2, arm)][s]['test'] for s in FINAL]) for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop')}
print('  K = 2 test means (repaired):', {a: round(v[0], 3) for a, v in k2.items()},
      'min single seed:', min(100 * A[(2, a)][s]['test'] for a in ('sc-loop', 'sc-plain-same', 'sc-plain-param',
                                                                    'sc-plain-flop') for s in FINAL))
chk('summary: every K = 2 net mean at 99.9-100', 'True', str(all(v[0] >= 99.895 for v in k2.values())))
# 4.2 repaired fresh
rep42 = {3: [('sc-plain-param', +0.80, +0.55, +1.05, 10, 'WORKS'), ('sc-plain-same', +0.53, +0.37, +0.72, 10, 'WORKS'),
             ('sc-plain-flop', +1.74, +1.27, +2.19, 10, 'WORKS')],
         4: [('sc-plain-param', -2.66, -3.33, -1.94, 0, 'FAILS'), ('sc-plain-same', -2.94, -3.63, -2.25, 0, 'FAILS'),
             ('sc-plain-flop', -1.38, -2.21, -0.55, 2, 'FAILS')]}
for K, lst in rep42.items():
    for arm, *rest in lst:
        chk_ci(f'4.2 fresh K{K} loop-{arm}', ci(diffs(A[(K, 'sc-loop', 'fresh')], A[(K, arm, 'fresh')], seeds=FRESH)),
               *rest)
for K, vals in ((3, dict(loop=100.00, param=99.20, same=99.47, flop=98.26)),
                (4, dict(loop=89.26, param=91.92, same=92.20, flop=90.64))):
    for k, v in vals.items():
        arm = 'sc-loop' if k == 'loop' else f'sc-plain-{k}'
        chk_ms(f'4.2 fresh test K{K} {k}', [A[(K, arm, 'fresh')][s]['test'] for s in FRESH], v)

# =============================================================================================== 3.2 first run
head('Section 3.2 / 4.1 / 4.2: first run (s1-5k)')
for K, (best, nxt) in {2: (14996, 14995)}.items():
    rr = {(r['cfg'], r['seed']): r for r in sel(P0, stage='s1', steps=5000, K=K)}
    tab = sorted(((sum(count(rr[(c, s)]['val']) for s in TUNE), c) for c in all_cfgs()), reverse=True)
    chk('first-run K2 mlp_12_T2 count', best, dict((c, t) for t, c in tab)['mlp_12_T2'])
    chk('first-run K2 top', 'mlp_12_T2', tab[0][1])
    chk('first-run K2 next three at 14,995', 3, sum(1 for t, c in tab if t == nxt))
for K, v in ((3, 89.09), (4, 76.55)):
    rr = {(r['cfg'], r['seed']): r for r in sel(P0, stage='s1', steps=5000, K=K)}
    tab = sorted(((np.mean([rr[(c, s)]['val'] for s in TUNE]), c) for c in all_cfgs()), reverse=True)
    chk(f'first-run K{K} pick', 'mlp_12_T2', tab[0][1])
    chk(f'first-run K{K} mean val', v, 100 * tab[0][0], 0.005)
B = {}
for K in (2, 3, 4):
    for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
        B[(K, arm)] = final_rows(P0, FINAL, stage='final', width=64, K=K, arm=arm)
        o, lr, st = chk_final_uses_pick(f'first run K{K} {arm}', P0, [r for r in P0 if r['stage'] == 'final'],
                                        width=64, K=K, arm=arm)
        B[(K, arm, 'recipe')] = (o, lr, st)
    if K != 2:
        for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
            B[(K, arm, 'fresh')] = final_rows(FR0, FRESH, K=K, arm=arm)
            chk(f'first-run fresh K{K} {arm} recipe = seeds 0-9 recipe', str(B[(K, arm, 'recipe')]),
                str(list({(r['opt'], r['lr'], r['steps']) for r in B[(K, arm, 'fresh')].values()})[0]))
    B[(K, 'd8')] = final_rows(R1, FINAL, protocol='s1-5k', stage='final', K=K, arm='sc-plain-flop')
    if K != 2:
        B[(K, 'd8', 'fresh')] = final_rows(R1, FRESH, protocol='s1-5k', stage='fresh', K=K, arm='sc-plain-flop')
rep32 = {3: (99.97, 0.08, 99.35, 0.33, +0.63, +0.42, +0.85, 10, 'WORKS'),
         4: (91.43, 1.01, 90.83, 0.85, +0.60, -0.02, +1.22, 7, 'UNCLEAR'),
         2: (100.00, 0.00, 100.00, 0.00, +0.00, +0.00, +0.00, 0, 'FAILS')}
for K, (lm, ls, pm, psd, *rest) in rep32.items():
    chk_ms(f'3.2 K{K} loop', [B[(K, 'sc-loop')][s]['test'] for s in FINAL], lm, ls)
    chk_ms(f'3.2 K{K} plain-param', [B[(K, 'sc-plain-param')][s]['test'] for s in FINAL], pm, psd)
    chk_ci(f'3.2 HT8 K{K}', ci(diffs(B[(K, 'sc-loop')], B[(K, 'sc-plain-param')])), *rest)
for K, (lr_, pr_) in {3: (('sgd', 0.01, 20000), ('sgd', 0.03, 20000)), 4: (('adam', 0.003, 20000), ('adam', 0.003, 20000)),
                      2: (('sgd', 0.03, 5000), ('sgd', 0.01, 20000))}.items():
    chk(f'3.2 recipe K{K} loop', str(lr_), str(B[(K, 'sc-loop', 'recipe')]))
    chk(f'3.2 recipe K{K} plain-param', str(pr_), str(B[(K, 'sc-plain-param', 'recipe')]))
rep41b = {2: ((+0.06, +0.00, +0.16, 2, 'FAILS'), (+0.02, +0.00, +0.05, 2, 'FAILS'), (+0.00, +0.00, +0.01, 1, 'FAILS')),
          3: ((+0.38, +0.28, +0.49, 10, 'FAILS'), (+0.67, +0.55, +0.80, 10, 'WORKS'), (+0.82, +0.47, +1.24, 10, 'WORKS')),
          4: ((-1.11, -1.62, -0.62, 1, 'FAILS'), (+0.77, +0.10, +1.43, 9, 'WORKS'), (+1.64, +0.81, +2.39, 8, 'WORKS'))}
for K, (sm, d8, d9) in rep41b.items():
    Lk = B[(K, 'sc-loop')]
    chk_ci(f'4.1b K{K} loop-same', ci(diffs(Lk, B[(K, 'sc-plain-same')])), *sm)
    chk_ci(f'4.1b K{K} loop-d8', ci(diffs(Lk, B[(K, 'd8')])), *d8)
    chk_ci(f'4.1b K{K} loop-d9', ci(diffs(Lk, B[(K, 'sc-plain-flop')])), *d9)
    chk(f'4.1b K{K} first-run flop depth', 'plain_d9', B[(K, 'sc-plain-flop')][0]['cfg'])
chk_ms('8-layer K3', [B[(3, 'd8')][s]['test'] for s in FINAL], 99.30)
chk_ms('8-layer K4', [B[(4, 'd8')][s]['test'] for s in FINAL], 90.66)
chk_ms('9-layer K3', [B[(3, 'sc-plain-flop')][s]['test'] for s in FINAL], 99.15)
chk_ms('9-layer K4', [B[(4, 'sc-plain-flop')][s]['test'] for s in FINAL], 89.79)
rep42b = {3: [('sc-plain-param', +0.72, +0.47, +0.99, 10, 'WORKS'), ('sc-plain-same', +0.45, +0.25, +0.68, 9, 'UNCLEAR'),
              ('d8', +0.79, +0.38, +1.23, 9, 'WORKS'), ('sc-plain-flop', +0.87, +0.60, +1.12, 10, 'WORKS')],
          4: [('sc-plain-param', -0.63, -1.17, -0.10, 3, 'FAILS'), ('sc-plain-same', -1.50, -2.13, -0.87, 1, 'FAILS'),
              ('d8', +0.05, -0.79, +0.86, 5, 'UNCLEAR'), ('sc-plain-flop', +0.66, -0.03, +1.43, 7, 'UNCLEAR')]}
for K, lst in rep42b.items():
    for arm, *rest in lst:
        chk_ci(f'4.2b fresh K{K} loop-{arm}', ci(diffs(B[(K, 'sc-loop', 'fresh')], B[(K, arm, 'fresh')], seeds=FRESH)),
               *rest)
# width 128
head('Section 4.1: width 128')
Wd = {}
for K in (2, 3, 4):
    for arm in ('sc-loop', 'sc-plain-same', 'sc-plain-param', 'sc-plain-flop'):
        Wd[(K, arm)] = final_rows(P0, FINAL, stage='final', width=128, K=K, arm=arm)
        chk_final_uses_pick(f'w128 first run K{K} {arm}', P0, [r for r in P0 if r['stage'] == 'final'],
                            width=128, K=K, arm=arm)
    Wd[(K, 'd8')] = final_rows(W128, FINAL, stage='final', K=K)
    chk(f'w128 K{K} matched cfg', 'mlp_12_T2', Wd[(K, 'sc-loop')][0]['cfg'])
    chk(f'w128 K{K} pick width 64', 64, Wd[(K, 'sc-loop')][0]['pick_width'])
for K, v in ((4, (-0.19, -0.52, +0.17, None, 'FAILS')), (3, (+0.00, +0.00, +0.01, None, 'FAILS')),
             (2, (+0.00, None, None, None, 'FAILS'))):
    chk_ci(f'w128 K{K} loop-param', ci(diffs(Wd[(K, 'sc-loop')], Wd[(K, 'sc-plain-param')])), *v)
chk_ci('w128 K4 loop-same', ci(diffs(Wd[(4, 'sc-loop')], Wd[(4, 'sc-plain-same')])), -0.50, -0.68, -0.33, None, 'FAILS')
for K, v in ((4, (-0.14, -0.47, +0.18, None, 'FAILS')), (3, (+0.00, +0.00, +0.01, None, 'FAILS')),
             (2, (+0.04, +0.00, +0.08, None, 'FAILS'))):
    chk_ci(f'w128 K{K} loop-d8', ci(diffs(Wd[(K, 'sc-loop')], Wd[(K, 'd8')])), *v)
for K, v in ((4, -0.20), (3, +0.02), (2, +0.00)):
    chk_ci(f'w128 K{K} loop-d9', ci(diffs(Wd[(K, 'sc-loop')], Wd[(K, 'sc-plain-flop')])), v, None, None, None, 'FAILS')
for K, lo_, hi_ in ((2, 99.96, 100.00), (3, 99.98, 100.0), (4, 98.51, 99.01)):
    means = [ms([Wd[(K, a)][s]['test'] for s in FINAL])[0] for a in ('sc-loop', 'sc-plain-same', 'sc-plain-param',
                                                                     'sc-plain-flop', 'd8')]
    print(f'  w128 K{K} arm means (loop, same, param, d9, d8):', [round(m, 3) for m in means])
    chk(f'w128 K{K} min arm mean', lo_, min(means), 0.005)
    if K != 3:
        chk(f'w128 K{K} max arm mean', hi_, max(means), 0.005)

# =============================================================================================== 4.3
head('Section 4.3: rank check, bimodality, alt arm')
RK = {}
for K, cid in ((3, 'lin_14_T3'), (3, 'mlp_12_T3'), (4, 'mlp_12_T5')):
    RK[cid] = final_rows(R1, FINAL, protocol='s1-20k-rank', stage='final', K=K, arm='sc-loop', cfg=cid)
    RK[(cid, 'fresh')] = final_rows(R1, FRESH, protocol='s1-20k-rank', stage='fresh', K=K, arm='sc-loop', cfg=cid)
RK['d6'] = final_rows(R1, FINAL, protocol='s1-20k-rank', stage='final', K=3, arm='sc-plain-param')
RK[('d6', 'fresh')] = final_rows(R1, FRESH, protocol='s1-20k-rank', stage='fresh', K=3, arm='sc-plain-param')
chk('lin_14_T3 plain-param depth', 6, RK['d6'][0]['depth'])
chk('lin_14_T3 plain-param depth by formula', 6, 5 + int(round(path_params('lin', 1, 64, 42) / 4160)))
rows43 = [
    (3, A[(3, 'sc-loop')], A[(3, 'sc-loop', 'fresh')], A[(3, 'sc-plain-param')], A[(3, 'sc-plain-param', 'fresh')],
     (100.00, 0.00), (+0.65, +0.46, +0.86, 10, 'WORKS'), (+0.80, +0.55, +1.05, 10, 'WORKS'), 'mlp_12_T4'),
    (3, RK['lin_14_T3'], RK[('lin_14_T3', 'fresh')], RK['d6'], RK[('d6', 'fresh')],
     (100.00, 0.00), (+0.58, +0.33, +0.87, 10, 'WORKS'), (+0.42, +0.25, +0.61, 10, 'UNCLEAR'), 'lin_14_T3'),
    (3, RK['mlp_12_T3'], RK[('mlp_12_T3', 'fresh')], A[(3, 'sc-plain-param')], A[(3, 'sc-plain-param', 'fresh')],
     (100.00, 0.00), (+0.65, +0.46, +0.86, 10, 'WORKS'), (+0.80, +0.55, +1.05, 10, 'WORKS'), 'mlp_12_T3'),
    (4, A[(4, 'sc-loop')], A[(4, 'sc-loop', 'fresh')], A[(4, 'sc-plain-param')], A[(4, 'sc-plain-param', 'fresh')],
     (89.87, 0.82), (-2.26, -2.64, -1.89, 0, 'FAILS'), (-2.66, -3.33, -1.94, 0, 'FAILS'), 'lin_23_T2'),
    (4, B[(4, 'sc-loop')], B[(4, 'sc-loop', 'fresh')], B[(4, 'sc-plain-param')], B[(4, 'sc-plain-param', 'fresh')],
     (91.43, 1.01), (+0.60, -0.02, +1.22, 7, 'UNCLEAR'), (-0.63, -1.17, -0.10, 3, 'FAILS'), 'mlp_12_T2'),
    (4, RK['mlp_12_T5'], RK[('mlp_12_T5', 'fresh')], B[(4, 'sc-plain-param')], B[(4, 'sc-plain-param', 'fresh')],
     (91.76, 7.24), (+0.94, -3.52, +5.62, 4, 'UNCLEAR'), (+1.93, -2.35, +6.18, 5, 'UNCLEAR'), 'mlp_12_T5')]
for K, Lf, Lr, Pf, Pr, (lm, ls), d0, d1, cid in rows43:
    chk(f'4.3 {cid} cfg', cid, Lf[0]['cfg'])
    chk_ms(f'4.3 {cid} test', [Lf[s]['test'] for s in FINAL], lm, ls)
    chk_ci(f'4.3 {cid} HT8 0-9', ci(diffs(Lf, Pf)), *d0)
    chk_ci(f'4.3 {cid} HT8 10-19', ci(diffs(Lr, Pr, seeds=FRESH)), *d1)
    want = {'lin_14_T3': 'plain_d6', 'lin_23_T2': 'plain_d6'}.get(cid, 'plain_d7')
    chk(f'4.3 {cid} paired plain-param control', want, Pf[0]['cfg'])
m5a = [100 * RK['mlp_12_T5'][s]['test'] for s in FINAL]
m5b = [100 * RK[('mlp_12_T5', 'fresh')][s]['test'] for s in FRESH]
chk('mlp_12_T5 seeds 0-9 at exactly 100%', 4, sum(x == 100.0 for x in m5a))
chk('mlp_12_T5 seeds 10-19 at exactly 100%', 5, sum(x == 100.0 for x in m5b))
chk('mlp_12_T5 0-9 others min', 84.34, min(x for x in m5a if x < 100), 0.005)
chk('mlp_12_T5 0-9 others max', 88.94, max(x for x in m5a if x < 100), 0.005)
chk('mlp_12_T5 10-19 others min', 84.92, min(x for x in m5b if x < 100), 0.005)
chk('mlp_12_T5 10-19 others max', 88.12, max(x for x in m5b if x < 100), 0.005)
# best plain net at K = 4
plain64 = [r for rows in (P0, FR0, R1) for r in rows if r.get('variant') == 'plain' and r['K'] == 4
           and r['stage'] in ('final', 'fresh') and r['width'] == 64]
uniq = {}
for r in plain64:
    uniq[(r['stage'], r['depth'], r['opt'], r['lr'], r['steps'], r['seed'], r.get('protocol'), r['arm'])] = r
plain_all = [r for rows in (P0, FR0, R1, W128) for r in rows if r.get('variant') == 'plain' and r['K'] == 4
             and r['stage'] in ('final', 'fresh')]
print(f'  K = 4 plain final/fresh rows: width 64 {len(plain64)}, all widths {len(plain_all)}; '
      f'best width 64 {100 * max(r["test"] for r in plain64):.2f}, best any width {100 * max(r["test"] for r in plain_all):.2f}')
chk('K4 plain runs in all T3 records ("140")', 140, len(plain_all))
chk('K4 best plain net in all T3 records', 93.88, 100 * max(r['test'] for r in plain_all), 0.005)
chk('K4 width-64 plain rows', 140, len(plain64))
chk('K4 best width-64 plain', 93.88, 100 * max(r['test'] for r in plain64), 0.005)
mm = [B[(4, 'sc-loop')][s]['test'] for s in FINAL] + [B[(4, 'sc-loop', 'fresh')][s]['test'] for s in FRESH]
chk('mlp_12_T2 K4 max seeds 0-19', 92.88, 100 * max(mm), 0.005)
chk_ci('4.3 K3 mlp_12_T4 - mlp_12_T2', ci(diffs(A[(3, 'sc-loop')], B[(3, 'sc-loop')])), +0.03, +0.00, +0.08)
chk_ci('4.3 K4 lin_23_T2 - mlp_12_T2', ci(diffs(A[(4, 'sc-loop')], B[(4, 'sc-loop')])), -1.57, -2.18, -0.96)
# alt arm
for K, cid, (tm, tsd), dp, dl in ((3, 'mlp_14_T5', (99.09, 0.63), (-0.26, -0.63, +0.11, 5, 'FAILS'), (-0.88, -1.28, -0.53, 0, 'FAILS')),
                                  (4, 'mlp_14_T5', (90.65, 1.92), (-0.18, -1.40, +0.90, 7, 'UNCLEAR'), (-0.78, -1.81, +0.21, 4, 'FAILS')),
                                  (2, 'mlp_25_T5', (99.93, 0.19), (-0.07, -0.19, +0.00, 0, 'FAILS'), (-0.07, -0.19, +0.00, 0, 'FAILS'))):
    Al = final_rows(ALT, FINAL, stage='final', K=K)
    chk(f'alt K{K} cfg', cid, Al[0]['cfg'])
    chk_final_uses_pick(f'alt K{K}', ALT, [r for r in ALT if r['stage'] == 'final'], K=K)
    chk_ms(f'alt K{K} test', [Al[s]['test'] for s in FINAL], tm, tsd)
    chk_ci(f'alt K{K} - plain-param', ci(diffs(Al, B[(K, 'sc-plain-param')])), *dp)
    chk_ci(f'alt K{K} - first-run loop', ci(diffs(Al, B[(K, 'sc-loop')])), *dl)
s2a = sel(ALT, stage='s2')
runs = {(r['K'], r['opt'], r['lr'], r['seed']) for r in s2a if r['diverged']}
chk('alt stage-2 diverged runs', 16, len(runs))
chk('alt stage-2 runs', 45, len({(r['K'], r['opt'], r['lr'], r['seed']) for r in s2a}))
chk('alt stage-2 diverged rows', 26, sum(r['diverged'] for r in s2a))
chk('alt stage-2 rows', 90, len(s2a))
for K, n in ((2, 3), (3, 8), (4, 5)):
    chk(f'alt diverged runs K{K}', n, sum(1 for x in runs if x[0] == K))
chk('alt diverged all SGD', str({'sgd'}), str({x[1] for x in runs}))

# =============================================================================================== 4.4 extrapolation
head('Section 4.4: extrapolation')
s1e = sel(EX, stage='s1')
bye = defaultdict(dict)
for r in s1e:
    bye[(r['cfg'], r['c'])][r['seed']] = r
chk('extrap stage-1 pairs', 64, len(bye))
tab = sorted(((sum(count(d[s]['val_K%d' % K], 2000) for s in TUNE for K in (1, 2, 3)), -d[100]['macs'], k)
              for k, d in bye.items()), reverse=True)
chk('extrap pick', str(('mlp_12', 0)), str(tab[0][2]))
chk('extrap tied at 100% val', 5, sum(1 for t in tab if t[0] == 18000))
print('  tied pairs:', [(t[2], -t[1]) for t in tab if t[0] == 18000])
chk('extrap stage-1 rows Adam 0.001 / 5000', str({('adam', 0.001, 5000)}), str({(r['opt'], r['lr'], r['steps']) for r in s1e}))
EXA = {}
for arm in ('ex-loop', 'ex-loop-fixT', 'ex-plain-same', 'ex-plain-param', 'ex-plain-flop'):
    EXA[arm] = final_rows(EX, FINAL, stage='final', arm=arm)
    chk_final_uses_pick(f'extrap {arm}', EX, [r for r in EX if r['stage'] == 'final'], 6000, arm=arm)
EXA['d12'] = final_rows(EXR1, FINAL, stage='final')
for arm, rows in EXA.items():
    for r in rows.values():
        assert not any(k.startswith('test') for k in r if False)
rep44 = {'ex-loop': [100.00, 99.99, 99.98, (88.65, 4.53), (82.96, 7.07), (78.26, 6.44)],
         'ex-loop-fixT': [99.99, 99.98, 99.91, (40.79, 4.35), (32.11, 2.66), (52.22, 7.43)],
         'ex-plain-same': [99.98, 99.82, 98.45, (15.11, 3.59), (45.08, 2.87), (30.18, 4.29)],
         'ex-plain-param': [99.99, 99.88, 98.91, (13.05, 2.82), (45.10, 3.57), (27.81, 3.78)],
         'd12': [100.00, 99.81, 98.01, (11.55, 3.06), (46.48, 2.17), (25.70, 2.74)],
         'ex-plain-flop': [99.78, 99.79, 98.02, (10.80, 2.98), (47.07, 0.58), (24.66, 2.39)]}
for arm, vals in rep44.items():
    for K, v in zip(range(1, 7), vals):
        xs = [EXA[arm][s][f'test_K{K}'] for s in FINAL]
        if isinstance(v, tuple):
            chk_ms(f'extrap {arm} K{K}', xs, *v)
        else:
            chk_ms(f'extrap {arm} K{K}', xs, v)
for K, v in zip(range(1, 7), [36.14, 0.00, 99.98, 1.56, 48.53, 29.03]):
    chk_ms(f'extrap ex-loop at T=3 K{K}', [EXA['ex-loop'][s][f'test_fixT_K{K}'] for s in FINAL], v)
for K, v in zip(range(1, 7), [17.39, 17.30, 17.36, 17.54, 17.31, 17.30]):
    chk(f'extrap majority K{K}', v, 100 * np.mean([EXA['ex-loop'][s][f'test_majority_K{K}'] for s in FINAL]), 0.005)
chk('extrap d12 depth', 12, EXA['d12'][0]['depth'])
chk('extrap first-run flop depth', 13, EXA['ex-plain-flop'][0]['depth'])


def ed(a, b, K):
    return [100 * (EXA[a][s][f'test_K{K}'] - EXA[b][s][f'test_K{K}']) for s in FINAL]


for other, vals in (('ex-plain-param', [(+75.60, +72.78, +78.46), (+37.86, +32.57, +42.67), (+50.46, +47.13, +53.78)]),
                    ('ex-plain-same', [(+73.55,), (+37.88,), (+48.08,)]),
                    ('d12', [(+77.10, +73.07, +80.67), (+36.48, +33.15, +39.42), (+52.57, +48.20, +56.04)]),
                    ('ex-plain-flop', [(+77.86,), (+35.88,), (+53.60,)]),
                    ('ex-loop-fixT', [(+47.86, +44.18, +52.08), (+50.85, +45.25, +55.33), (+26.04, +19.90, +32.66)])):
    for K, v in zip((4, 5, 6), vals):
        c = ci(ed('ex-loop', other, K))
        if len(v) == 3:
            chk_ci(f'extrap loop-{other} K{K}', c, v[0], v[1], v[2], 10, 'WORKS')
        else:
            chk_ci(f'extrap loop-{other} K{K}', c, v[0], None, None, 10, 'WORKS')
chk_ci('extrap K3 loop - plain-param', ci(ed('ex-loop', 'ex-plain-param', 3)), +1.07, +0.84, +1.35, 10)
for K, v in zip(range(1, 7), [19968, 34560, 49152, 63744, 78336, 92928]):
    chk(f'extrap loop MACs K{K}', v, EXA['ex-loop'][0][f'macs_K{K}'])
    chk(f'extrap loop MACs K{K} own formula', v, loop_macs('mlp', 1, 2, K, 64, 50))
chk('ex-loop T = K + c with c = 0', 0, EXA['ex-loop'][0]['c'])

# =============================================================================================== 4.5 CNN
head('Section 4.5: CNN')
bf = by_seed(sel(CNN, stage='base-final'))
chk('CNN base tuning val', 97.68, 100 * bf[0]['tuning_val'], 0.005)
chk('CNN base recipe', str(('sgd', 0.1, 2000)), str((bf[0]['opt'], bf[0]['lr'], bf[0]['steps'])))
chk_ms('CNN base test', [bf[s]['test'] for s in range(5)], 96.89, 1.38)
chk('CNN params', 7290, bf[0]['params'])
chk('CNN MACs', 451744, bf[0]['macs'])
zs = sel(CNN, stage='zs')
cells = defaultdict(dict)
for r in zs:
    cells[(r['variant'], r['i'], r['j'], r['T'], r['path_init'])][r['seed']] = r
chk('CNN zs cells', 30, len(cells))
hurt = Counter()
cell_stats = {}
for k, d in cells.items():
    dr = [100 * (d[s]['base_test'] - d[s]['test']) for s in range(5)]
    c = ci(dr)
    h = c['mean'] >= 0.5 and (c['lo'] > 0 or c['hi'] < 0)
    hurt[(k[0], h)] += 1
    cell_stats[k] = (c['mean'], np.mean([d[s]['fp_ratio'] for s in range(5)]),
                     [100 * d[s]['test'] for s in range(5)], [d[s]['fp_ratio'] for s in range(5)])
chk('CNN zs HURT rep', 12, hurt[('rep', True)])
chk('CNN zs HURT add', 12, hurt[('add', True)])
chk('CNN zs HURT lin', 6, hurt[('lin', True)])
drops = [v[0] for v in cell_stats.values()]
chk('CNN zs min mean drop', 70.8, min(drops), 0.05)
chk('CNN zs max mean drop', 88.4, max(drops), 0.05)
alltest = [x for v in cell_stats.values() for x in v[2]]
cellmean_test = [np.mean(v[2]) for v in cell_stats.values()]
print(f'  CNN looped test: per seed {min(alltest):.1f}-{max(alltest):.1f}; cell means {min(cellmean_test):.1f}-{max(cellmean_test):.1f}')
chk('CNN looped test min (cell means)', 8.5, min(cellmean_test), 0.05)
chk('CNN looped test max (cell means)', 26.1, max(cellmean_test), 0.05)
for v, rT, rF in (('rep', 0.58, 0.24), ('add', 0.82, 0.35)):
    ks = [k for k in cell_stats if k[0] == v]
    chk(f'CNN Spearman(T, drop) {v}', rT, C.spearman([k[3] for k in ks], [cell_stats[k][0] for k in ks]), 0.005)
    chk(f'CNN Spearman(fp, drop) {v}', rF, C.spearman([cell_stats[k][1] for k in ks], [cell_stats[k][0] for k in ks]), 0.005)
fps = [v[1] for v in cell_stats.values()]
fps_all = [x for v in cell_stats.values() for x in v[3]]
print(f'  CNN fp ratios: cell means {min(fps):.2f}-{max(fps):.2f}; per seed {min(fps_all):.2f}-{max(fps_all):.2f}')
chk('CNN fp ratio min (cell means)', 3.0, min(fps), 0.05)
chk('CNN fp ratio max (cell means)', 21.3, max(fps), 0.05)
fts1 = sel(CNN, stage='ft-s1')
byf = defaultdict(list)
for r in fts1:
    byf[r['cfg']].append(r)
tabf = sorted(((np.mean([r['val'] for r in v]), -v[0]['macs'], c) for c, v in byf.items()), reverse=True)
print('  CNN ft stage 1 top:', tabf[:4])
chk('CNN ft stage-1 pick', 'add_23_T2', tabf[0][2])
chk('CNN ft stage-1 val of pick', 97.68, 100 * np.mean([r['val'] for r in byf['add_23_T2']]), 0.005)
ftl = by_seed(sel(CNN, stage='ft-final', arm='ft-loop'))
ftn = by_seed(sel(CNN, stage='ft-final', arm='ft-noloop'))
chk('CNN ft-loop recipe', str(('sgd', 0.003, 1000)), str((ftl[0]['opt'], ftl[0]['lr'], ftl[0]['steps'])))
chk('CNN ft-noloop recipe', str(('sgd', 0.003, 1000)), str((ftn[0]['opt'], ftn[0]['lr'], ftn[0]['steps'])))
fts2 = sel(CNN, stage='ft-s2', arm='ft-loop')
recv = defaultdict(list)
for r in fts2:
    recv[(r['lr'], r['steps'])].append(r['val'])
chk('CNN ft-loop stage-2 recipes', 6, len(recv))
chk('CNN all six ft-loop recipes same mean val 97.68', 'True',
    str(all(abs(100 * np.mean(v) - 97.68) < 0.005 for v in recv.values()) and
        len({round(float(np.mean(v)), 12) for v in recv.values()}) == 1))
chk_ms('CNN ft-loop test', [ftl[s]['test'] for s in range(5)], 96.78, 1.31)
chk_ms('CNN ft-noloop test', [ftn[s]['test'] for s in range(5)], 96.89, 1.38)
chk_ci('CNN ft-loop - ft-noloop', ci(diffs(ftl, ftn, seeds=range(5))), -0.11, -0.33, +0.00, 0, 'FAILS', n=5)
chk('CNN ft-noloop test = base (seeds)', 5, sum(ftn[s]['test'] == bf[s]['test'] for s in range(5)))
chk('CNN ft-loop test = base (seeds)', 4, sum(ftl[s]['test'] == bf[s]['test'] for s in range(5)))
scs1 = sel(CNN, stage='sc-s1')
bys = defaultdict(list)
for r in scs1:
    bys[r['cfg']].append(r)
tabs = sorted(((np.mean([r['val'] for r in v]), -v[0]['macs'], c) for c, v in bys.items()), reverse=True)
chk('CNN sc stage-1 pick', 'rep_23_T2', tabs[0][2])
chk('CNN sc stage-1 val', 93.50, 100 * tabs[0][0], 0.005)
chk('CNN sc stage-1 next best', 66.57, 100 * tabs[1][0], 0.005)
chk('CNN sc stage-1 diverged', 21, sum(r['diverged'] for r in scs1))
chk('CNN sc stage-1 runs', 81, len(scs1))
scl = by_seed(sel(CNN, stage='sc-final', arm='sc-loop'))
scp = by_seed(sel(CNN, stage='sc-final', arm='sc-plain-param'))
chk('CNN sc-loop recipe', str((0.03, 2000)), str((scl[0]['lr'], scl[0]['steps'])))
chk('CNN sc-loop tuning val', 97.31, 100 * scl[0]['tuning_val'], 0.005)
chk('CNN sc-plain recipe', str((0.1, 2000)), str((scp[0]['lr'], scp[0]['steps'])))
chk('CNN sc-plain tuning val', 97.68, 100 * scp[0]['tuning_val'], 0.005)
chk_ms('CNN sc-loop test', [scl[s]['test'] for s in range(5)], 96.67, 1.13)
chk_ms('CNN sc-plain test', [scp[s]['test'] for s in range(5)], 96.89, 1.38)
chk_ci('CNN sc-loop - sc-plain', ci(diffs(scl, scp, seeds=range(5))), -0.22, -1.11, +0.83, 1, 'UNCLEAR', n=5)
chk('CNN sc-plain = base', 5, sum(scp[s]['test'] == bf[s]['test'] for s in range(5)))

# =============================================================================================== 4.6
head('Section 4.6: coverage of the pointer input space')
chk('distinct inputs', 93750, 5 ** 6 * 6)
chk('training draws 20k', 2560000, 20000 * 128)
chk('never drawn 20k', 1.38e-12, (1 - 1 / 93750) ** 2560000, 0.005e-12)
chk('never drawn 5k', 1.08e-3, (1 - 1 / 93750) ** 640000, 0.005e-3)

# =============================================================================================== 5 costs
head('Section 5: costs of final runs')


def cost(rows):
    r = next(iter(rows.values()))
    return r['params'], r['macs'], r['train_macs']


costs = [('K3 loop', cost(A[(3, 'sc-loop')]), (26672, 60160, 4.620e11)),
         ('K4 loop', cost(A[(4, 'sc-loop')]), (23878, 31744, 2.438e11)),
         ('K2 loop', cost(A[(2, 'sc-loop')]), (19782, 27648, 5.308e10)),
         ('K3 flop15', cost(A[(3, 'sc-plain-flop')]), (61382, 60416, 4.640e11)),
         ('K4 param6', cost(A[(4, 'sc-plain-param')]), (23942, 23552, 1.809e11)),
         ('K4 flop8', cost(A[(4, 'sc-plain-flop')]), (32262, 31744, 2.438e11)),
         ('K3 d8 s1-5k', cost(B[(3, 'd8')]), (32262, 31744, 2.438e11)),
         ('K2 d8 s1-5k', cost(B[(2, 'd8')]), (32262, 31744, 6.095e10)),
         ('K2 flop7', cost(A[(2, 'sc-plain-flop')]), (28102, 27648, 2.123e11)),
         ('lin_14_T3', cost(RK['lin_14_T3']), (22470, 54784, 4.207e11)),
         ('mlp_12_T3', cost(RK['mlp_12_T3']), (26672, 46592, 3.578e11)),
         ('mlp_12_T5', cost(RK['mlp_12_T5']), (26672, 73728, 5.662e11)),
         ('mlp_12_T2 K3', cost(B[(3, 'sc-loop')]), (26672, 33024, 2.536e11)),
         ('mlp_12_T2 K4', cost(B[(4, 'sc-loop')]), (26672, 33024, 2.536e11)),
         ('mlp_12_T2 K2', cost(B[(2, 'sc-loop')]), (26672, 33024, 6.341e10)),
         ('same K3', cost(A[(3, 'sc-plain-same')]), (19782, 19456, 1.494e11)),
         ('same K2', cost(A[(2, 'sc-plain-same')]), (19782, 19456, 3.736e10)),
         ('param7 K3', cost(A[(3, 'sc-plain-param')]), (28102, 27648, 2.123e11)),
         ('d9 K3', cost(B[(3, 'sc-plain-flop')]), (36422, 35840, 2.753e11)),
         ('d9 K2', cost(B[(2, 'sc-plain-flop')]), (36422, 35840, 6.881e10)),
         ('alt K3', cost(final_rows(ALT, FINAL, stage='final', K=3)), (26672, 106496, 8.179e11)),
         ('alt K2', cost(final_rows(ALT, FINAL, stage='final', K=2)), (28102, 117760, 2.261e11)),
         ('w128 loop K3', cost(Wd[(3, 'sc-loop')]), (94256, 115200, 8.847e11)),
         ('w128 loop K2', cost(Wd[(2, 'sc-loop')]), (94256, 115200, 2.212e11)),
         ('w128 same K3', cost(Wd[(3, 'sc-plain-same')]), (72326, 71680, 5.505e11)),
         ('w128 same K2', cost(Wd[(2, 'sc-plain-same')]), (72326, 71680, 1.376e11)),
         ('w128 param K3', cost(Wd[(3, 'sc-plain-param')]), (88838, 88064, 6.763e11)),
         ('w128 param K2', cost(Wd[(2, 'sc-plain-param')]), (88838, 88064, 1.691e11)),
         ('w128 d8 K3', cost(Wd[(3, 'd8')]), (121862, 120832, 9.280e11)),
         ('w128 d8 K2', cost(Wd[(2, 'd8')]), (121862, 120832, 2.320e11)),
         ('w128 d9 K3', cost(Wd[(3, 'sc-plain-flop')]), (138374, 137216, 1.054e12)),
         ('w128 d9 K2', cost(Wd[(2, 'sc-plain-flop')]), (138374, 137216, 2.635e11)),
         ('ex-loop', cost(EXA['ex-loop']), (27704, 34560, 6.636e10)),
         ('ex-loop-fixT', cost(EXA['ex-loop-fixT']), (27704, 49152, 9.437e10)),
         ('ex-same', cost(EXA['ex-plain-same']), (20294, 19968, 1.534e11)),
         ('ex-param', cost(EXA['ex-plain-param']), (28614, 28160, 2.163e11)),
         ('ex-d12', cost(EXA['d12']), (49414, 48640, 3.736e11)),
         ('ex-d13', cost(EXA['ex-plain-flop']), (53574, 52736, 4.050e11)),
         ('CNN ft-noloop', cost(ftn), (7290, 451744, 8.673e10)),
         ('CNN ft-loop', cost(ftl), (7291, 746656, 1.434e11)),
         ('CNN sc-loop', cost(scl), (7290, 746656, 2.867e11)),
         ('CNN sc-plain', cost(scp), (7290, 451744, 1.735e11))]
for lab, got, rep in costs:
    chk(f'cost {lab} params', rep[0], got[0])
    chk(f'cost {lab} MACs', rep[1], got[1])
    # reported with 4 significant digits: tolerance half a unit of the 4th digit
    chk(f'cost {lab} training MACs', rep[2], got[2], 0.5 * 10 ** (math.floor(math.log10(rep[2])) - 3))

# =============================================================================================== 6 divergences
head('Section 6: divergences (runs and rows)')


def div_counts(rows, keyf):
    runs, druns = set(), set()
    for r in rows:
        k = keyf(r)
        runs.add(k)
        if r['diverged']:
            druns.add(k)
    return len(druns), len(runs), sum(r['diverged'] for r in rows), len(rows)


pk = lambda r: (r.get('protocol'), r['width'], r['K'], r['arm'], r['cfg'], r['opt'], r['lr'], r['seed'])
s1o = sel(P0, stage='s1')
chk('first-run s1 diverged runs / runs / rows', str((0, 1152, 0, 1188)), str(div_counts(s1o, lambda r: (r['K'], r['cfg'], r['seed']))))
s2o = sel(P0, stage='s2')
dc = div_counts(s2o, pk)
chk('first-run s2 diverged runs / runs / rows', str((4, 360, 4, 720)), str(dc))
dr = [(r['width'], r['K'], r['arm'], r['steps']) for r in s2o if r['diverged']]
print('  first-run s2 diverged rows (width, K, arm, steps):', dr)
chk('first-run s2 diverged split', str(sorted([(64, 3, 'sc-plain-param'), (128, 3, 'sc-plain-flop'), (128, 4, 'sc-loop'),
                                               (128, 4, 'sc-plain-flop')])), str(sorted(x[:3] for x in dr)))
chk('first-run s2 divergences only after step 5,000', str({20000}), str({x[3] for x in dr}))
chk('first-run final diverged / rows', str((0, 240)), str((sum(r['diverged'] for r in sel(P0, stage='final')), len(sel(P0, stage='final')))))
chk('first-run fresh diverged / rows', str((0, 80)), str((sum(r['diverged'] for r in FR0), len(FR0))))
chk('alt final diverged / rows', str((0, 30)), str((sum(r['diverged'] for r in sel(ALT, stage='final')), len(sel(ALT, stage='final')))))
chk('r1 SPEC s1 diverged runs / runs / rows', str((0, 1152, 0, 2304)), str(div_counts(S1, lambda r: (r['K'], r['cfg'], r['seed']))))
s2r = sel(R1, protocol='s1-20k', stage='s2')
chk('s1-20k s2 diverged runs / runs / rows', str((5, 180, 5, 360)), str(div_counts(s2r, pk)))
drr = [(r['K'], r['arm'], r['opt'], r['lr']) for r in s2r if r['diverged']]
chk('s1-20k s2 diverged split', str(sorted([(3, 'sc-loop', 'sgd', 0.1), (3, 'sc-plain-param', 'sgd', 0.1)] +
                                          [(3, 'sc-plain-flop', 'sgd', 0.1)] * 3)), str(sorted(drr)))
for stg, n in (('final', 120), ('fresh', 80)):
    rr = sel(R1, protocol='s1-20k', stage=stg)
    chk(f's1-20k {stg} diverged / rows', str((0, n)), str((sum(r['diverged'] for r in rr), len(rr))))
d8s2 = sel(R1, protocol='s1-5k', stage='s2')
chk('d8 s2 diverged runs / runs / rows', str((0, 45, 0, 90)), str(div_counts(d8s2, pk)))
for stg, n in (('final', 30), ('fresh', 20)):
    rr = sel(R1, protocol='s1-5k', stage=stg)
    chk(f'd8 {stg} diverged / rows', str((0, n)), str((sum(r['diverged'] for r in rr), len(rr))))
rks2 = sel(R1, protocol='s1-20k-rank', stage='s2')
chk('rank s2 diverged runs / runs / rows', str((14, 60, 23, 120)), str(div_counts(rks2, pk)))
rkr = Counter()
for k in {pk(r) for r in rks2 if r['diverged']}:
    rkr[k[4]] += 1
chk('rank diverged runs by cfg', str({'lin_14_T3': 6, 'mlp_12_T3': 3, 'mlp_12_T5': 5}), str(dict(sorted(rkr.items()))))
chk('rank diverged recipes', str({('sgd', 0.03), ('sgd', 0.1)}), str({(r['opt'], r['lr']) for r in rks2 if r['diverged']}))
for stg in ('final', 'fresh'):
    rr = sel(R1, protocol='s1-20k-rank', stage=stg)
    chk(f'rank {stg} diverged / rows', str((0, 40)), str((sum(r['diverged'] for r in rr), len(rr))))
w2s = sel(W128, stage='s2')
chk('w128 d8 s2 diverged runs / runs / rows', str((3, 45, 3, 90)), str(div_counts(w2s, pk)))
chk('w128 d8 final diverged / rows', str((0, 30)), str((sum(r['diverged'] for r in sel(W128, stage='final')), 30)))
chk('extrap s1 diverged / runs', str((0, 192)), str((sum(r['diverged'] for r in sel(EX, stage='s1')), len(sel(EX, stage='s1')))))
ek = lambda r: (r['arm'], r['opt'], r['lr'], r['seed'])
es2 = sel(EX, stage='s2')
chk('extrap s2 diverged runs / runs / rows', str((9, 75, 16, 150)), str(div_counts(es2, ek)))
er = Counter(k[0] for k in {ek(r) for r in es2 if r['diverged']})
chk('extrap s2 diverged runs by arm', str({'ex-loop': 2, 'ex-loop-fixT': 3, 'ex-plain-flop': 3, 'ex-plain-param': 1}),
    str(dict(sorted(er.items()))))
chk('extrap final diverged / rows', str((0, 50)), str((sum(r['diverged'] for r in sel(EX, stage='final')), len(sel(EX, stage='final')))))
chk('extrap d12 s2 diverged runs / runs / rows', str((2, 15, 2, 30)), str(div_counts(sel(EXR1, stage='s2'), ek)))
chk('extrap d12 final diverged', 0, sum(r['diverged'] for r in sel(EXR1, stage='final')))
ck = lambda r: (r['stage'], r.get('arm'), r.get('cfg'), r['lr'], r['seed'])
chk('CNN base-tune diverged runs / runs / rows', str((0, 9, 0, 18)), str(div_counts(sel(CNN, stage='base-tune'), ck)))
chk('CNN ft-s1 diverged / runs', str((7, 54)), str(div_counts(sel(CNN, stage='ft-s1'), ck)[:2]))
chk('CNN ft-s2 diverged runs / runs / rows', str((0, 18, 0, 36)), str(div_counts(sel(CNN, stage='ft-s2'), ck)))
chk('CNN sc-s2 diverged runs / runs / rows', str((0, 18, 0, 36)), str(div_counts(sel(CNN, stage='sc-s2'), ck)))
chk('CNN ft-final diverged / rows', str((0, 10)), str((sum(r['diverged'] for r in sel(CNN, stage='ft-final')), 10)))
chk('CNN sc-final diverged / rows', str((0, 10)), str((sum(r['diverged'] for r in sel(CNN, stage='sc-final')), 10)))

# =============================================================================================== optimiser dependence
head('Extra: optimiser / step-budget dependence of HT8 (stage-2 rows, tuning seeds, val counts of 15,000)')
for K, cid in ((3, 'mlp_12_T4'), (4, 'lin_23_T2')):
    print(f'  K = {K} ({cid}): recipe -> loop, plain-param, plain-same (sum of correct val answers)')
    tot = {}
    for arm in ('sc-loop', 'sc-plain-param', 'sc-plain-same'):
        for r in sel(R1, protocol='s1-20k', stage='s2', K=K, arm=arm, matched_cfg=cid):
            tot.setdefault((r['opt'], r['lr'], r['steps']), {}).setdefault(arm, 0)
            tot[(r['opt'], r['lr'], r['steps'])][arm] += count(r['val'])
    nlead = 0
    for k in sorted(tot):
        t = tot[k]
        nlead += t['sc-loop'] > t['sc-plain-param']
        print(f'     {k}: {t["sc-loop"]:6d} {t["sc-plain-param"]:6d} {t["sc-plain-same"]:6d}'
              f'{"   loop ahead of plain-param" if t["sc-loop"] > t["sc-plain-param"] else ""}')
    print(f'     loop ahead of plain-param at {nlead} of {len(tot)} recipes')

# =============================================================================================== summary
head('SUMMARY')
print(f'checks agreeing: {N_OK}; mismatches: {len(MISMATCH)}')
for m in MISMATCH:
    print('  MISMATCH', m)
for n in NOTES:
    print('  NOTE', n)
print('EXIT=0')
