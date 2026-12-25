"""Independent recomputation of every number in RESULT_T2.md from the T2 JSONL records (reviewer, round 1).

Does not import t2_lib / t2_run / t2_analyze. Picks, parameter and MAC counts, paired CIs, marks, divergence
counts and the frontier are recomputed from the raw rows with this file's own code. Accuracies are turned
into exact integer counts (accuracy x split size) so that ties are decided exactly (fractions), not with a
float tolerance. The bootstrap CI is reimplemented (same algorithm and seed as common.paired_ci) and checked
against common.paired_ci.

Run (from this folder): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
Prints a report and a final list of mismatches against the numbers hard-coded from RESULT_T2.md.
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # backward_threading/
RES = os.path.join(ROOT, 'results')
PG = os.path.join(os.path.dirname(ROOT), 'partition_gradient')

TASKS = ['planted', 'global', 'digits2', 'digits10']
D_IN = {'planted': 20, 'global': 20, 'digits2': 64, 'digits10': 64}
N_OUT = {'planted': 1, 'global': 1, 'digits2': 1, 'digits10': 10}
# split sizes: planted/global 6000/3000/20000; digits 1797 -> int(.6n)=1078, int(.2n)=359, rest 360
N_SPLIT = {'planted': (6000, 3000, 20000), 'global': (6000, 3000, 20000),
           'digits2': (1078, 359, 360), 'digits10': (1078, 359, 360)}
VARIANTS = ['rep', 'add', 'lin', 'mlp']
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}
TUNE = [100, 101, 102]
LRS = [0.01, 0.03, 0.1]
STEPS = [2000, 4000]

MISMATCH = []
N_CHECKED = [0]


def chk(label, got, want, tol=0.0):
    """Record a mismatch if |got - want| > tol (numbers) or got != want (other)."""
    N_CHECKED[0] += 1
    if isinstance(want, (int, float)) and not isinstance(want, bool) and isinstance(got, (int, float)):
        bad = abs(got - want) > tol + 1e-12
    else:
        bad = got != want
    if bad:
        MISMATCH.append(f'{label}: recomputed {got!r}, RESULT {want!r}')


def chk_ci(label, ci, want):
    """want = (mean, lo, hi, wins[, n]) as printed in RESULT (2 decimals)."""
    m, lo, hi, w = want[:4]
    chk(label + ' mean', round(ci['mean'], 2), m, 0.0051)
    chk(label + ' lo', round(ci['lo'], 2), lo, 0.0051)
    chk(label + ' hi', round(ci['hi'], 2), hi, 0.0051)
    chk(label + ' wins', ci['wins'], w)
    if len(want) > 4:
        chk(label + ' n', ci['n'], want[4])


def load(pattern, folder=RES):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


# ----------------------------------------------------------------------------- own cost formulas

def plain_cost(d_in, w, depth, n_out):
    params = d_in * w + w + (depth - 1) * (w * w + w) + w * n_out + n_out
    macs = d_in * w + (depth - 1) * w * w + w * n_out
    return params, macs


def layer_in(k, d_in, w):
    return d_in if k == 1 else w


def loop_cost(d_in, w, cfg, n_out, L=5):
    v, i, j, T = cfg
    bp, bm = plain_cost(d_in, w, L, n_out)
    d_u = layer_in(i, d_in, w)
    path_p = {'rep': 0, 'add': 1, 'lin': w * d_u, 'mlp': (w * w + w) + (w * d_u + d_u)}[v]
    path_m = {'rep': 0, 'add': 0, 'lin': w * d_u, 'mlp': w * w + w * d_u}[v]
    blk = sum(layer_in(k, d_in, w) * w for k in range(i, j + 1))
    return bp + path_p, bm + (T - 1) * (blk + path_m), path_p


def parse_cfg(key):
    v, ij, t = key.split('_')
    return (v, int(ij[0]), int(ij[1]), int(t[1:]))


def all_cfgs():
    out = []
    for v in VARIANTS:
        lo = 2 if v in ('rep', 'add') else 1
        for i in range(lo, 6):
            for j in range(i + 1, 6):
                for T in (2, 3, 4):
                    out.append((v, i, j, T))
    return out


def key(cfg):
    v, i, j, T = cfg
    return f'{v}_{i}{j}_T{T}'


def n_extra(d_in, w, cfg):
    return int(round(loop_cost(d_in, w, cfg, 1)[2] / (w * w + w)))


def depth_flop(cfg):
    v, i, j, T = cfg
    return 5 + (T - 1) * (j - i + 1 + P_PATH[v])


# ----------------------------------------------------------------------------- exact accuracy

def frac(acc, n, n_out):
    """Exact accuracy as a Fraction: a count / n, or the chance value used for non-finite predictions."""
    if acc is None:
        return None
    c = round(acc * n)
    if abs(acc - c / n) < 2e-7:
        return Fraction(c, n)
    ch = 0.5 if n_out == 1 else 0.1
    if acc == ch:
        return Fraction(1, 2) if n_out == 1 else Fraction(1, 10)
    raise ValueError(f'accuracy {acc} is not a count over {n}')


def chance(n_out):
    return Fraction(1, 2) if n_out == 1 else Fraction(1, 10)


# ----------------------------------------------------------------------------- statistics

def paired_ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), n=len(d), wins=int((d > 0).sum()))


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}] {ci['wins']}/{ci['n']}"


def paired(rows, a, b, metric='test', field='task', value=None, seeds=None):
    A = {r['seed']: r[metric] for r in rows if r['arm'] == a and r[field] == value}
    B = {r['seed']: r[metric] for r in rows if r['arm'] == b and r[field] == value}
    ss = sorted(set(A) & set(B))
    if seeds is not None:
        ss = [s for s in ss if s in seeds]
    if set(A) != set(B):
        MISMATCH.append(f'unpaired seeds {a} vs {b} {value}: {sorted(set(A) ^ set(B))}')
    return paired_ci([100 * (A[s] - B[s]) for s in ss]), ss


# ----------------------------------------------------------------------------- selection (own rules)

def pick(keys, score, cost, rule='exact'):
    """Max score; ties (exact Fractions) -> min cost. rule='v1' imitates the v1 defect (float means
    rounded to 1e-9)."""
    if rule == 'exact':
        m = max(score(k) for k in keys)
        return min([k for k in keys if score(k) == m], key=cost)
    sc = {k: round(float(np.mean(score(k, raw=True))), 9) for k in keys}
    m = max(sc.values())
    return min([k for k in keys if sc[k] == m], key=cost)


def recipe_pick(rows, task, metric='val', n=None, n_out=1, rule='exact'):
    by = defaultdict(dict)
    for r in rows:
        by[(r['lr'], r['steps'])][r['seed']] = r
    nn_ = n if n is not None else N_SPLIT[task][1 if metric == 'val' else 0]

    def score(k, raw=False):
        vals = []
        for s in TUNE:
            r = by[k].get(s)
            v = None if r is None else r.get(metric)
            if raw:
                vals.append(chance(n_out) if v is None else v)
            else:
                vals.append(chance(n_out) if v is None else frac(v, nn_, n_out))
        return [float(x) for x in vals] if raw else sum(vals) / 3
    keys = sorted(by)
    for k in keys:
        if sorted(by[k]) != TUNE:
            MISMATCH.append(f'recipe grid point {k} has seeds {sorted(by[k])}')
    best = pick(keys, score, lambda k: (k[1], k[0]), rule)
    return best, {k: score(k) for k in keys}


def stage1_pick(rows, task, d_in, w, n_out, metric='val', n=None, rule='exact'):
    order = {key(c): q for q, c in enumerate(all_cfgs())}
    by = defaultdict(dict)
    for r in rows:
        by[r['cfg']][r['seed']] = r
    nn_ = n if n is not None else N_SPLIT[task][1]

    def score(k, raw=False):
        vals = []
        for s in TUNE:
            r = by[k].get(s)
            v = None if r is None else r.get(metric)
            if raw:
                vals.append(float(chance(n_out)) if v is None else v)
            else:
                vals.append(chance(n_out) if v is None else frac(v, nn_, n_out))
        return vals if raw else sum(vals) / 3
    for k in order:
        if sorted(by[k]) != TUNE:
            MISMATCH.append(f'stage-1 {task} {k}: seeds {sorted(by[k])}')
    macs = {k: loop_cost(d_in, w, parse_cfg(k), n_out)[1] for k in order}
    best = pick(list(order), score, lambda k: (macs[k], order[k]), rule)
    return best, {k: score(k) for k in order}, macs


# ----------------------------------------------------------------------------- main

def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, os.path.join(PG, 'code'))
    import common as C  # frozen; used only to confirm the reimplemented bootstrap

    def P(*a):
        print(*a, flush=True)

    # ------------------------------------------------------------- 0. inventory
    P('# T2 recomputation (reviewer round 1)\n')
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RES, 't2_*.jsonl'))):
        b = os.path.basename(p)[:-6]
        g = b.rsplit('_s', 1)[0] if b[-3:-1] == '_s' else b
        with open(p) as f:
            groups[g] += [json.loads(l) for l in f if l.strip()]
    P('## 0. Inventory')
    for g, rs in groups.items():
        P(f'- {g}: {len(rs)} rows; errors {sum("error" in r for r in rs)}; codes '
          f'{dict(Counter(r.get("code") for r in rs))}')
    want_rows = {'t2_stage1_mlp64': 1152, 't2_stage1_mlp32': 1152, 't2_stage2_mlp64': 288, 't2_stage2_mlp32': 288,
                 't2_final_mlp64': 200, 't2_final_mlp32': 200, 't2_fresh_mlp64': 100, 't2_fresh_mlp32': 100,
                 't2_frontier_mlp64': 760, 't2_cap-recipe_mlp32': 18, 't2_cap-stage1_mlp32': 576,
                 't2_cap-stage2_mlp32': 54, 't2_cap-final_mlp32': 60, 't2_recipe_mlp64': 18,
                 't2_recipe_mlp32': 72, 't2_check': 584}
    for g, n in want_rows.items():
        chk(f'rows {g}', len(groups[g]), n)
    allrun = [r for g, rs in groups.items() if g not in ('t2_check', 't2_picks') for r in rs]
    chk('error rows (all)', sum('error' in r for r in allrun), 0)
    # tuning rows never read test; tuning seeds only; final/fresh seeds
    for g, rs in groups.items():
        if g in ('t2_check', 't2_picks'):
            continue
        ph = rs[0]['phase']
        seeds = sorted({r['seed'] for r in rs})
        tuning = ph in ('recipe', 'stage1', 'stage2', 'cap-recipe', 'cap-stage1', 'cap-stage2')
        if tuning:
            chk(f'{g} seeds are tuning seeds', seeds, TUNE)
            chk(f'{g} test is null in every row', sum(r.get('test') is not None for r in rs), 0)
        elif ph in ('final', 'cap-final'):
            chk(f'{g} seeds 0-9', seeds, list(range(10)))
        elif ph == 'fresh':
            chk(f'{g} seeds 10-19', seeds, list(range(10, 20)))
        elif ph == 'frontier':
            chk(f'{g} seeds 0-4', seeds, list(range(5)))
    # one row per (arm, seed) in test-reading phases
    for g in ('t2_final_mlp64', 't2_final_mlp32', 't2_fresh_mlp64', 't2_fresh_mlp32', 't2_cap-final_mlp32'):
        c = Counter((r['task'], r['arm'], r['seed']) for r in groups[g])
        chk(f'{g}: one test read per (task, arm, seed)', max(c.values()), 1)
    # diverged rows: predictions non-finite -> chance
    div_rows = [r for r in allrun if r.get('diverged')]
    P(f'- diverged rows: {len(div_rows)}; with finite predictions: {sum(bool(r.get("finite")) for r in div_rows)}')
    chk('diverged rows', len(div_rows), 229)
    chk('diverged rows with finite predictions', sum(bool(r.get('finite')) for r in div_rows), 0)
    nonfin_nodiv = [r for r in allrun if not r.get('diverged') and r.get('finite') is False]
    P(f'- rows NOT diverged but with non-finite predictions: {len(nonfin_nodiv)}')
    for r in div_rows:
        ch = 0.5 if r['task'] != 'digits10' else 0.1
        for m in ('val', 'train', 'test'):
            if r.get(m) is not None and r[m] != ch:
                MISMATCH.append(f'diverged row not at chance: {r["phase"]} {r["task"]} {r["arm"]} {m}={r[m]}')

    # ------------------------------------------------------------- 1. picks (own rules, exact ties)
    P('\n## 1. Picks recomputed (exact ties)')
    e6 = [json.loads(l) for l in open(os.path.join(PG, 'results', 'e6_lead_a.jsonl')) if l.strip()]
    e6 = [r for r in e6 if r.get('kind') == 'tune']
    recipes = {'mlp64': {}, 'mlp32': {}}
    for t in ('planted', 'global', 'digits10'):
        q = [r for r in e6 if r['task'] == t]
        b = max(q, key=lambda r: r['val'])
        recipes['mlp64'][t] = (b['lr'], b['steps'])
    v1_diff = []
    for arch in ('mlp64', 'mlp32'):
        rr = groups[f't2_recipe_{arch}']
        for t in (['digits2'] if arch == 'mlp64' else TASKS):
            q = [r for r in rr if r['task'] == t]
            best, tab = recipe_pick(q, t, n_out=N_OUT[t])
            v1, _ = recipe_pick(q, t, n_out=N_OUT[t], rule='v1')
            if v1 != best:
                v1_diff.append(f'{arch} recipe {t}: v1 {v1} -> exact {best}')
            recipes[arch][t] = best
            P(f'- {arch} {t} recipe {best}; grid ' + ', '.join(f'{k[0]}/{k[1]}: {100 * float(v):.2f}'
                                                         for k, v in sorted(tab.items())))
    P(f'- base recipes: {recipes}')
    chk('recipe mlp64', recipes['mlp64'], {'planted': (0.03, 4000), 'global': (0.1, 2000), 'digits10': (0.03, 4000),
                                           'digits2': (0.03, 2000)})
    chk('recipe mlp32', recipes['mlp32'], {'planted': (0.01, 2000), 'global': (0.03, 2000), 'digits2': (0.03, 4000),
                                           'digits10': (0.03, 2000)})
    W = {'mlp64': 64, 'mlp32': 32}
    s1picks, s1tab = {}, {}
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        rs = groups[f't2_stage1_{arch}']
        for t in TASKS:
            q = [r for r in rs if r['task'] == t]
            lrst = {(r['lr'], r['steps'], r['run_steps']) for r in q}
            chk(f'stage1 {arch} {t} at base recipe', lrst, {recipes[arch][t] + (recipes[arch][t][1],)})
            best, tab, macs = stage1_pick(q, t, D_IN[t], w, N_OUT[t])
            v1 = stage1_pick(q, t, D_IN[t], w, N_OUT[t], rule='v1')[0]
            if v1 != best:
                v1_diff.append(f'{arch} stage1 {t}: v1 {v1} -> exact {best}')
            s1picks[(arch, t)] = best
            s1tab[(arch, t)] = tab
            for r in q:   # recorded costs = own formula
                p_, m_, _ = loop_cost(D_IN[t], w, parse_cfg(r['cfg']), N_OUT[t])
                if (r['params'], r['macs']) != (p_, m_):
                    MISMATCH.append(f'stage1 cost {arch} {t} {r["cfg"]}: {(r["params"], r["macs"])} vs {(p_, m_)}')
            top = sorted(tab, key=lambda k: -tab[k])[:3]
            ties = [k for k in tab if tab[k] == tab[best]]
            P(f'- {arch} {t}: stage-1 pick {best} ({100 * float(tab[best]):.2f}); top3 '
              + ', '.join(f'{k} {100 * float(tab[k]):.2f}' for k in top) + f'; exact ties with pick: {ties}')
    want_s1 = {('mlp64', 'planted'): ('mlp_12_T4', 90.90), ('mlp64', 'global'): ('rep_35_T2', 89.82),
               ('mlp64', 'digits2'): ('rep_25_T2', 98.24), ('mlp64', 'digits10'): ('lin_13_T2', 97.49),
               ('mlp32', 'planted'): ('mlp_35_T2', None), ('mlp32', 'global'): ('add_34_T4', None),
               ('mlp32', 'digits2'): ('rep_25_T2', None), ('mlp32', 'digits10'): ('lin_13_T2', None)}
    for k, (c, v) in want_s1.items():
        chk(f'stage1 pick {k}', s1picks[k], c)
        if v is not None:
            chk(f'stage1 pick val {k}', round(100 * float(s1tab[k][s1picks[k]]), 2), v, 0.0051)
    # stage-1 landscape (mlp64)
    for arch in ('mlp64', 'mlp32'):
        rs = groups[f't2_stage1_{arch}']
        tab = {}
        for v in VARIANTS:
            for T in (2, 3, 4):
                q = [r for r in rs if r['variant'] == v and r['T'] == T]
                tab[(v, T)] = (sum(r['diverged'] for r in q), len(q))
        P(f'- {arch} stage-1 divergences by (variant, T): {tab}; total {sum(r["diverged"] for r in rs)}/{len(rs)}; per task '
          + str({t: sum(r['diverged'] for r in rs if r['task'] == t) for t in TASKS}))
        if arch == 'mlp64':
            want = {('rep', 2): 0, ('rep', 3): 15, ('rep', 4): 18, ('add', 2): 0, ('add', 3): 16, ('add', 4): 23,
                    ('lin', 2): 5, ('lin', 3): 15, ('lin', 4): 23, ('mlp', 2): 0, ('mlp', 3): 11, ('mlp', 4): 5}
            for k, n in want.items():
                chk(f'stage1 mlp64 diverged {k}', tab[k][0], n)
            chk('stage1 mlp64 diverged total', sum(r['diverged'] for r in rs), 131)
            for T, n in ((2, 5), (3, 57), (4, 69)):
                chk(f'stage1 mlp64 diverged T={T}', sum(r['diverged'] for r in rs if r['T'] == T), n)
                chk(f'stage1 mlp64 runs T={T}', sum(1 for r in rs if r['T'] == T), 384)
            for t, n in (('planted', 30), ('global', 83), ('digits2', 0), ('digits10', 18)):
                chk(f'stage1 mlp64 diverged {t}', sum(r['diverged'] for r in rs if r['task'] == t), n)
            wantT = {'planted': (88.10, 83.91, 78.76), 'global': (83.16, 70.25, 70.25), 'digits10': (96.39, 90.98, 81.03),
                     'digits2': (97.44, 97.39, 97.35)}
            for t, vals in wantT.items():
                for T, v in zip((2, 3, 4), vals):
                    m = np.mean([float(x) for k, x in s1tab[('mlp64', t)].items() if k.endswith(f'T{T}')])
                    chk(f'stage1 mlp64 {t} mean val T={T}', round(100 * m, 2), v, 0.0051)
        else:
            chk('stage1 mlp32 diverged total', sum(r['diverged'] for r in rs), 28)
            chk('stage1 mlp32 diverged digits10', sum(r['diverged'] for r in rs if r['task'] == 'digits10'), 23)

    # stage 2: identical grids; picks
    s2picks = {}
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        rs = groups[f't2_stage2_{arch}']
        for t in TASKS:
            cfg = parse_cfg(s1picks[(arch, t)])
            for arm in ('loop', 'plain-same', 'plain-param', 'plain-flop'):
                q = [r for r in rs if r['task'] == t and r['arm'] == arm]
                grid = sorted({(r['lr'], r['steps'], r['seed']) for r in q})
                chk(f'stage2 grid {arch} {t} {arm}', grid,
                    sorted((lr, st, s) for lr in LRS for st in STEPS for s in TUNE))
                chk(f'stage2 cfg {arch} {t} {arm}', {r['cfg'] for r in q}, {s1picks[(arch, t)]})
                best, tab = recipe_pick(q, t, n_out=N_OUT[t])
                v1 = recipe_pick(q, t, n_out=N_OUT[t], rule='v1')[0]
                if v1 != best:
                    v1_diff.append(f'{arch} stage2 {t} {arm}: v1 {v1} -> exact {best}')
                s2picks[(arch, t, arm)] = best
                ndiv = len({(r['lr'], r['seed']) for r in q if r['diverged']})
                s2picks[(arch, t, arm, 'ndiv')] = ndiv
                # costs of the controls
                if arm == 'loop':
                    pc = loop_cost(D_IN[t], w, cfg, N_OUT[t])[:2]
                else:
                    dep = {'plain-same': 5, 'plain-param': 5 + n_extra(D_IN[t], w, cfg),
                           'plain-flop': depth_flop(cfg)}[arm]
                    pc = plain_cost(D_IN[t], w, dep, N_OUT[t])
                    chk(f'stage2 depth {arch} {t} {arm}', {r['depth'] for r in q}, {dep})
                chk(f'stage2 cost {arch} {t} {arm}', {(r['params'], r['macs']) for r in q}, {pc})
    P('- stage-2 picks: ' + ', '.join(f'{k[0]} {k[1]} {k[2]}: {v}' for k, v in s2picks.items() if len(k) == 3))
    # stage-2 diverged runs per arm (counted per run, any row diverged)
    for arch, want in (('mlp64', {'loop': 5, 'plain-flop': 5, 'plain-param': 3, 'plain-same': 2}),
                       ('mlp32', {'loop': 7, 'plain-flop': 3, 'plain-param': 1, 'plain-same': 1})):
        for arm, n in want.items():
            got = sum(s2picks[(arch, t, arm, 'ndiv')] for t in TASKS)
            chk(f'RESULT s6: stage-2 diverged runs {arch} {arm}', got, n)
    s2div = defaultdict(set)
    for arch in ('mlp64', 'mlp32'):
        for r in groups[f't2_stage2_{arch}']:
            if r['diverged']:
                s2div[r['lr']].add((arch, r['task'], r['arm'], r['seed']))
    P(f'- stage-2 diverged runs by lr: { {k: len(v) for k, v in s2div.items()} }')
    chk('stage-2 diverged total (28 = 27 at lr 0.1 + 1 at 0.03)', sum(len(v) for v in s2div.values()), 28)
    chk('stage-2 diverged at lr 0.1', len(s2div[0.1]), 27)

    # ------------------------------------------------------------- 2. final / fresh arms follow the picks
    P('\n## 2. Final and fresh arms: recipes, depths, costs')
    want5 = {  # RESULT section 5: arch, task, arm -> (net, lr, steps, params, macs, train_macs, test, sd, div)
        ('mlp64', 'planted', 'loop'): ('mlp_12_T4', 0.03, 4000, 23509, 49984, '3.84e10', 90.55, 1.80, 0),
        ('mlp64', 'planted', 'plain-same'): (5, 0.03, 4000, 18049, 17728, '1.36e10', 88.20, 1.52, 0),
        ('mlp64', 'planted', 'plain-param'): (6, 0.03, 4000, 22209, 21824, '1.68e10', 88.72, 1.61, 0),
        ('mlp64', 'planted', 'plain-flop'): (17, 0.01, 4000, 67969, 66880, '5.14e10', 88.54, 1.67, 0),
        ('mlp64', 'planted', 'plain-train'): (6, 0.03, 9161, 22209, 21824, '3.84e10', 87.38, 2.06, 0),
        ('mlp64', 'global', 'loop'): ('rep_35_T2', 0.1, 2000, 18049, 30016, '1.15e10', 89.35, 0.65, 0),
        ('mlp64', 'global', 'plain-same'): (5, 0.1, 2000, 18049, 17728, '6.81e9', 88.73, 0.59, 0),
        ('mlp64', 'global', 'plain-param'): (5, 0.1, 2000, 18049, 17728, '6.81e9', 88.73, 0.59, 0),
        ('mlp64', 'global', 'plain-flop'): (8, 0.1, 2000, 30529, 30016, '1.15e10', 89.08, 0.73, 0),
        ('mlp64', 'global', 'plain-train'): (5, 0.1, 3386, 18049, 17728, '1.15e10', 88.51, 0.68, 0),
        ('mlp64', 'digits2', 'loop'): ('rep_25_T2', 0.03, 2000, 20865, 36928, '1.42e10', 96.78, 0.95, 0),
        ('mlp64', 'digits2', 'plain-same'): (5, 0.03, 2000, 20865, 20544, '7.89e9', 96.56, 0.80, 0),
        ('mlp64', 'digits2', 'plain-param'): (5, 0.03, 2000, 20865, 20544, '7.89e9', 96.56, 0.80, 0),
        ('mlp64', 'digits2', 'plain-flop'): (9, 0.03, 2000, 37505, 36928, '1.42e10', 96.94, 0.56, 0),
        ('mlp64', 'digits2', 'plain-train'): (5, 0.03, 3595, 20865, 20544, '1.42e10', 96.64, 0.76, 0),
        ('mlp64', 'digits10', 'loop'): ('lin_13_T2', 0.03, 4000, 25546, 37504, '2.88e10', 96.47, 0.80, 0),
        ('mlp64', 'digits10', 'plain-same'): (5, 0.03, 4000, 21450, 21120, '1.62e10', 96.28, 0.89, 0),
        ('mlp64', 'digits10', 'plain-param'): (6, 0.03, 2000, 25610, 25216, '9.68e9', 96.83, 0.89, 0),
        ('mlp64', 'digits10', 'plain-flop'): (9, 0.03, 2000, 38090, 37504, '1.44e10', 96.33, 0.93, 0),
        ('mlp64', 'digits10', 'plain-train'): (6, 0.03, 5949, 25610, 25216, '2.88e10', 96.75, 1.00, 0),
        ('mlp32', 'planted', 'loop'): ('mlp_35_T2', 0.01, 2000, 7041, 9888, '3.80e9', 89.48, 1.48, 0),
        ('mlp32', 'planted', 'plain-same'): (5, 0.01, 2000, 4929, 4768, '1.83e9', 88.85, 1.67, 0),
        ('mlp32', 'planted', 'plain-param'): (7, 0.03, 4000, 7041, 6816, '5.23e9', 89.36, 1.81, 0),
        ('mlp32', 'planted', 'plain-flop'): (10, 0.01, 4000, 10209, 9888, '7.59e9', 89.05, 2.29, 0),
        ('mlp32', 'planted', 'plain-train'): (7, 0.01, 2901, 7041, 6816, '3.80e9', 88.88, 1.43, 0),
        ('mlp32', 'global', 'loop'): ('add_34_T4', 0.03, 2000, 4930, 10912, '4.19e9', 90.12, 0.52, 0),
        ('mlp32', 'global', 'plain-same'): (5, 0.03, 2000, 4929, 4768, '1.83e9', 89.69, 0.74, 0),
        ('mlp32', 'global', 'plain-param'): (5, 0.03, 2000, 4929, 4768, '1.83e9', 89.69, 0.74, 0),
        ('mlp32', 'global', 'plain-flop'): (11, 0.1, 4000, 11265, 10912, '8.38e9', 70.03, 21.14, 4),
        ('mlp32', 'global', 'plain-train'): (5, 0.03, 4577, 4929, 4768, '4.19e9', 89.43, 0.47, 0),
        ('mlp32', 'digits2', 'loop'): ('rep_25_T2', 0.03, 2000, 6337, 10272, '3.94e9', 96.28, 1.14, 0),
        ('mlp32', 'digits2', 'plain-same'): (5, 0.03, 4000, 6337, 6176, '4.74e9', 96.42, 0.56, 0),
        ('mlp32', 'digits2', 'plain-param'): (5, 0.03, 4000, 6337, 6176, '4.74e9', 96.42, 0.56, 0),
        ('mlp32', 'digits2', 'plain-flop'): (9, 0.03, 2000, 10561, 10272, '3.94e9', 96.89, 1.02, 0),
        ('mlp32', 'digits2', 'plain-train'): (5, 0.03, 3326, 6337, 6176, '3.94e9', 96.42, 0.56, 0),
        ('mlp32', 'digits10', 'loop'): ('lin_13_T2', 0.03, 4000, 8682, 12608, '9.68e9', 96.56, 0.94, 0),
        ('mlp32', 'digits10', 'plain-same'): (5, 0.03, 2000, 6634, 6464, '2.48e9', 96.14, 0.82, 0),
        ('mlp32', 'digits10', 'plain-param'): (7, 0.03, 4000, 8746, 8512, '6.54e9', 95.61, 1.21, 0),
        ('mlp32', 'digits10', 'plain-flop'): (9, 0.03, 4000, 10858, 10560, '8.11e9', 95.78, 1.19, 0),
        ('mlp32', 'digits10', 'plain-train'): (7, 0.03, 5925, 8746, 8512, '9.68e9', 95.58, 1.20, 0),
    }
    expected_recipe = {}
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        for t in TASKS:
            cfg = parse_cfg(s1picks[(arch, t)])
            lp, lm, _ = loop_cost(D_IN[t], w, cfg, N_OUT[t])
            dpp = 5 + n_extra(D_IN[t], w, cfg)
            pp, pm = plain_cost(D_IN[t], w, dpp, N_OUT[t])
            for arm in ('loop', 'plain-same', 'plain-param', 'plain-flop'):
                expected_recipe[(arch, t, arm)] = s2picks[(arch, t, arm)]
            llr, lst = s2picks[(arch, t, 'loop')]
            expected_recipe[(arch, t, 'plain-train')] = (llr, int(round(lst * lm / pm)))
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        for phase in ('final', 'fresh'):
            rs = groups[f't2_{phase}_{arch}']
            for t in TASKS:
                cfg = parse_cfg(s1picks[(arch, t)])
                for arm in ('loop', 'plain-same', 'plain-param', 'plain-flop', 'plain-train'):
                    q = [r for r in rs if r['task'] == t and r['arm'] == arm]
                    if not q:
                        continue
                    chk(f'{phase} {arch} {t} {arm} cfg', {r['cfg'] for r in q}, {s1picks[(arch, t)]})
                    chk(f'{phase} {arch} {t} {arm} recipe', {(r['lr'], r['steps']) for r in q},
                        {expected_recipe[(arch, t, arm)]})
                    if arm == 'loop':
                        pc = loop_cost(D_IN[t], w, cfg, N_OUT[t])[:2]
                        dep = None
                    else:
                        dep = {'plain-same': 5, 'plain-param': 5 + n_extra(D_IN[t], w, cfg),
                               'plain-train': 5 + n_extra(D_IN[t], w, cfg), 'plain-flop': depth_flop(cfg)}[arm]
                        pc = plain_cost(D_IN[t], w, dep, N_OUT[t])
                        chk(f'{phase} {arch} {t} {arm} depth', {r['depth'] for r in q}, {dep})
                    chk(f'{phase} {arch} {t} {arm} cost', {(r['params'], r['macs']) for r in q}, {pc})
                    tm = 3 * pc[1] * 64 * q[0]['steps']
                    chk(f'{phase} {arch} {t} {arm} train MACs', {r['train_macs'] for r in q}, {tm})
                    if phase == 'final':
                        wv = want5[(arch, t, arm)]
                        te = np.array([100 * r['test'] for r in q])
                        net = s1picks[(arch, t)] if arm == 'loop' else dep
                        chk(f's5 {arch} {t} {arm} net', net, wv[0])
                        chk(f's5 {arch} {t} {arm} lr/steps', (q[0]['lr'], q[0]['steps']), (wv[1], wv[2]))
                        chk(f's5 {arch} {t} {arm} params/MACs', pc, (wv[3], wv[4]))
                        chk(f's5 {arch} {t} {arm} train MACs', f'{tm:.3g}'.replace('e+', 'e').replace('e0', 'e'),
                            wv[5].replace('3.80e9', '3.8e9'))
                        chk(f's5 {arch} {t} {arm} test mean', round(te.mean(), 2), wv[6], 0.0051)
                        chk(f's5 {arch} {t} {arm} test sd', round(te.std(ddof=1), 2), wv[7], 0.0051)
                        chk(f's5 {arch} {t} {arm} diverged', sum(r['diverged'] for r in q), wv[8])
                        chk(f's5 {arch} {t} {arm} n', len(q), 10)

    # ------------------------------------------------------------- 3. hypotheses
    P('\n## 3. Paired differences and marks (recomputed)')
    # bootstrap reimplementation == common.paired_ci
    dd = [1.3, -0.2, 0.7, 2.1, 0.0, -1.1, 0.4, 0.9, 1.6, -0.3]
    a, b = paired_ci(dd), C.paired_ci(dd)
    chk('bootstrap reimplementation == common.paired_ci', (a['mean'], a['lo'], a['hi']), (b['mean'], b['lo'], b['hi']))
    W_HYP = {  # (arch, phase, control) -> task -> (mean, lo, hi, wins, mark)
        ('mlp64', 'final', 'plain-param'): {'planted': (1.82, 1.19, 2.47, 10, 'WORKS'), 'global': (0.62, 0.18, 1.01, 9, 'WORKS'),
                                            'digits2': (0.22, -0.50, 1.00, 5, 'UNCLEAR'), 'digits10': (-0.36, -0.78, 0.11, 2, 'FAILS')},
        ('mlp64', 'fresh', 'plain-param'): {'planted': (-2.83, -10.90, 1.76, 6, 'UNCLEAR'), 'global': (0.19, -0.13, 0.50, 6, 'UNCLEAR')},
        ('mlp64', 'final', 'plain-flop'): {'planted': (2.01, 1.21, 2.75, 8, 'WORKS'), 'global': (0.27, -0.36, 0.90, 6, 'UNCLEAR'),
                                           'digits2': (-0.17, -0.56, 0.22, 4, 'FAILS'), 'digits10': (0.14, -0.08, 0.39, 4, 'FAILS')},
        ('mlp64', 'fresh', 'plain-flop'): {'planted': (-2.78, -10.82, 1.77, 7, 'UNCLEAR'), 'global': (-0.16, -0.72, 0.42, 4, 'FAILS')},
        ('mlp64', 'final', 'plain-train'): {'planted': (3.16, 2.17, 4.15, 10, 'WORKS'), 'global': (0.84, 0.39, 1.28, 9, 'WORKS'),
                                            'digits2': (0.14, -0.58, 0.89, 5, 'UNCLEAR'), 'digits10': (-0.28, -0.75, 0.25, 3, 'FAILS')},
        ('mlp64', 'fresh', 'plain-train'): {'planted': (-1.96, -10.16, 2.66, 8, 'UNCLEAR'), 'global': (0.66, 0.10, 1.11, 9, 'WORKS')},
        ('mlp64', 'final', 'plain-same'): {'planted': (2.35, 1.49, 3.30, 10, 'WORKS'), 'global': (0.62, 0.18, 1.01, 9, 'WORKS'),
                                           'digits2': (0.22, -0.50, 1.00, 5, 'UNCLEAR'), 'digits10': (0.19, -0.19, 0.58, 5, 'UNCLEAR')},
        ('mlp64', 'fresh', 'plain-same'): {'planted': (-2.37, -10.61, 2.47, None, 'UNCLEAR'), 'global': (0.19, -0.13, 0.50, None, 'UNCLEAR')},
        ('mlp32', 'final', 'plain-param'): {'planted': (0.11, -0.68, 0.93, None, 'UNCLEAR'), 'global': (0.43, 0.12, 0.78, None, 'UNCLEAR'),
                                            'digits2': (-0.14, -0.94, 0.64, None, 'UNCLEAR'), 'digits10': (0.94, 0.44, 1.44, None, 'WORKS')},
        ('mlp32', 'fresh', 'plain-param'): {'global': (0.33, -0.08, 0.72, None, 'UNCLEAR'), 'digits10': (0.06, -0.50, 0.58, None, 'UNCLEAR')},
        ('mlp32', 'final', 'plain-flop'): {'planted': (0.42, -0.62, 1.42, None, 'UNCLEAR'), 'global': (20.08, 7.92, 32.21, None, 'WORKS'),
                                           'digits2': (-0.61, -1.08, -0.11, None, 'FAILS'), 'digits10': (0.78, 0.14, 1.53, None, 'WORKS')},
        ('mlp32', 'fresh', 'plain-flop'): {'global': (12.07, 0.10, 24.36, None, 'WORKS'), 'digits10': (0.14, -0.50, 0.83, None, 'UNCLEAR')},
        ('mlp32', 'final', 'plain-train'): {'planted': (0.59, -0.33, 1.47, None, 'UNCLEAR'), 'global': (0.69, 0.44, 0.95, None, 'WORKS'),
                                            'digits2': (-0.14, -0.94, 0.64, None, 'UNCLEAR'), 'digits10': (0.97, 0.47, 1.47, None, 'WORKS')},
        ('mlp32', 'fresh', 'plain-train'): {'global': (0.97, 0.45, 1.48, None, 'WORKS'), 'digits10': (0.03, -0.53, 0.58, None, 'UNCLEAR')},
        ('mlp32', 'final', 'plain-same'): {'planted': (0.62, 0.27, 1.00, None, 'WORKS'), 'global': (0.43, 0.12, 0.78, None, 'UNCLEAR'),
                                           'digits2': (-0.14, -0.94, 0.64, None, 'UNCLEAR'), 'digits10': (0.42, -0.03, 0.83, None, 'UNCLEAR')},
    }
    HYP = {}
    for (arch, phase, ctl), wt in W_HYP.items():
        rs = groups[f't2_{phase}_{arch}']
        for t in TASKS:
            if not any(r['task'] == t for r in rs):
                continue
            ci, ss = paired(rs, 'loop', ctl, value=t)
            HYP[(arch, phase, ctl, t)] = ci
            P(f'- {arch} {phase} loop - {ctl} {t}: {fmt(ci)} {mark(ci)} (seeds {ss[0]}-{ss[-1]})')
            if t in wt:
                m, lo, hi, wn, mk = wt[t]
                lab = f'{arch} {phase} loop-{ctl} {t}'
                chk_ci(lab, ci, (m, lo, hi, ci['wins'] if wn is None else wn, 10))
                chk(lab + ' mark', mark(ci), mk)
            else:
                MISMATCH.append(f'{arch} {phase} loop-{ctl} {t}: computed but not reported')
    # which fresh comparisons were triggered (WORKS on seeds 0-9) and run
    for arch in ('mlp64', 'mlp32'):
        trig = sorted({t for (a, ph, ctl, t), ci in HYP.items() if a == arch and ph == 'final'
                       and ctl != 'plain-same' and mark(ci) == 'WORKS'})
        ran = sorted({r['task'] for r in groups[f't2_fresh_{arch}']})
        P(f'- {arch}: tasks with a WORKS (HT5/HT6/HT6b) on seeds 0-9: {trig}; fresh tasks run: {ran}')
        chk(f'{arch} fresh tasks == triggered tasks', ran, trig)
    # HT6b text
    fr = groups['t2_final_mlp64']
    g = lambda t, a, m: 100 * np.mean([r[m] for r in fr if r['task'] == t and r['arm'] == a])
    chk('HT6b text global plain-train train %', round(g('global', 'plain-train', 'train'), 2), 96.81, 0.0051)
    chk('HT6b text global plain-train test %', round(g('global', 'plain-train', 'test'), 2), 88.51, 0.0051)
    chk('HT6b text global plain-param train %', round(g('global', 'plain-param', 'train'), 2), 95.23, 0.0051)
    chk('HT6b text global plain-param test %', round(g('global', 'plain-param', 'test'), 2), 88.73, 0.0051)
    P(f"- global loop train % (seeds 0-9): {g('global', 'loop', 'train'):.2f}; planted loop / plain-train train %: "
      f"{g('planted', 'loop', 'train'):.2f} / {g('planted', 'plain-train', 'train'):.2f}")
    # fresh divergence
    fd = [r for r in groups['t2_fresh_mlp64'] if r['diverged']]
    chk('fresh mlp64 diverged runs', [(r['task'], r['arm'], r['seed'], r['diverged_step']) for r in fd],
        [('planted', 'loop', 16, 17)])
    # sensitivity and pooled (labelled extras)
    rs = groups['t2_fresh_mlp64']
    for ctl, want in (('plain-param', (1.04, 0.08, 2.05, 6, 9)), ('plain-flop', (1.07, 0.13, 2.07, 7, 9)),
                      ('plain-train', (1.98, 0.91, 2.93, 8, 9))):
        ci, _ = paired(rs, 'loop', ctl, value='planted', seeds=[s for s in range(10, 20) if s != 16])
        chk_ci(f'sensitivity fresh planted loop-{ctl}', ci, want)
    rs = groups['t2_final_mlp32']
    dv = sorted({r['seed'] for r in rs if r['task'] == 'global' and r['arm'] in ('loop', 'plain-flop') and r['diverged']})
    ci, _ = paired(rs, 'loop', 'plain-flop', value='global', seeds=[s for s in range(10) if s not in dv])
    chk_ci('sensitivity mlp32 HT6 global 0-9', ci, (6.66, -0.60, 20.13, 3, 6))
    rs = groups['t2_fresh_mlp32']
    dv = sorted({r['seed'] for r in rs if r['task'] == 'global' and r['arm'] in ('loop', 'plain-flop') and r['diverged']})
    ci, _ = paired(rs, 'loop', 'plain-flop', value='global', seeds=[s for s in range(10, 20) if s not in dv])
    chk_ci('sensitivity mlp32 HT6 global fresh', ci, (4.93, -0.54, 15.34, 4, 8))
    both = groups['t2_final_mlp64'] + groups['t2_fresh_mlp64']
    for t, ctl, want in (('planted', 'plain-param', (-0.50, -4.71, 1.91, 16, 20)),
                         ('global', 'plain-param', (0.41, 0.13, 0.68, 15, 20)),
                         ('global', 'plain-train', (0.75, 0.39, 1.07, 18, 20))):
        ci, _ = paired(both, 'loop', ctl, value=t)
        chk_ci(f'pooled 0-19 {t} loop-{ctl}', ci, want)
    # mlp32 plain-flop global divergences
    chk('mlp32 global plain-flop diverged seeds 0-9',
        sum(r['diverged'] for r in groups['t2_final_mlp32'] if r['task'] == 'global' and r['arm'] == 'plain-flop'), 4)
    chk('mlp32 global plain-flop diverged seeds 10-19',
        sum(r['diverged'] for r in groups['t2_fresh_mlp32'] if r['task'] == 'global' and r['arm'] == 'plain-flop'), 2)

    # ------------------------------------------------------------- 4. matching (section 2)
    P('\n## 4. Parameter and MAC matching, all 96 configurations (own formulas)')
    for arch in ('mlp64', 'mlp32'):
        w = W[arch]
        for d_in, n_out, lab in ((20, 1, '20 inputs'), (64, 1, '64 inputs binary'), (64, 10, '64 inputs 10-class')):
            pr, f1, f2, bad = [], [], [], []
            for cfg in all_cfgs():
                lp, lm, _ = loop_cost(d_in, w, cfg, n_out)
                pp = plain_cost(d_in, w, 5 + n_extra(d_in, w, cfg), n_out)[0]
                fm = plain_cost(d_in, w, depth_flop(cfg), n_out)[1]
                pr.append(pp / lp)
                (f1 if cfg[1] == 1 else f2).append(fm / lm)
                if abs(pp / lp - 1) > 0.05:
                    bad.append(key(cfg))
            P(f'- {arch} {lab}: param ratio {min(pr):.3f}-{max(pr):.3f}; >5%: {len(bad)}; flop MAC ratio i>=2 '
              f'{min(f2):.3f}-{max(f2):.3f}; i=1 {min(f1):.3f}-{max(f1):.3f}')
            if d_in == 20:
                chk(f'{arch} 20-input configs failing 5%', len(bad), 24)
                chk(f'{arch} 20-input param ratio range', (round(min(pr), 3), round(max(pr), 3)),
                    (0.934, 1.003) if arch == 'mlp64' else (1.000, 1.075))
                if arch == 'mlp64':
                    chk('mlp64 20-input i=1 flop MAC ratio range', (round(min(f1), 3), round(max(f1), 3)), (1.138, 1.448))
            else:
                chk(f'{arch} {lab} configs failing 5%', len(bad), 0)
                if arch == 'mlp64':
                    chk(f'mlp64 {lab} i=1 flop ratio', (round(min(f1), 3), round(max(f1), 3)), (1.0, 1.0))
                elif n_out == 10:
                    chk('mlp32 64-input i=1 flop ratio (10-class)', (round(min(f1), 3), round(max(f1), 3)), (0.718, 0.869))
            chk(f'{arch} {lab} flop MAC ratio i>=2 exact', (round(min(f2), 6), round(max(f2), 6)), (1.0, 1.0))
    # THEORY cost table
    chk('THEORY mlp_25_T3', loop_cost(20, 64, ('mlp', 2, 5, 3), 1)[:2], (26369, 66880))
    chk('THEORY rep_25_T3', loop_cost(20, 64, ('rep', 2, 5, 3), 1)[:2], (18049, 50496))
    chk('THEORY flop 13 layers', plain_cost(20, 64, 13, 1), (51329, 50496))
    # picked-configuration table + "closest depth" for i = 1
    want_m = {('mlp64', 'planted'): (23509, 22209, 0.945, 49984, 66880, 1.338),
              ('mlp64', 'global'): (18049, 18049, 1.000, 30016, 30016, 1.000),
              ('mlp64', 'digits2'): (20865, 20865, 1.000, 36928, 36928, 1.000),
              ('mlp64', 'digits10'): (25546, 25610, 1.003, 37504, 37504, 1.000),
              ('mlp32', 'planted'): (7041, 7041, 1.000, 9888, 9888, 1.000),
              ('mlp32', 'global'): (4930, 4929, 1.000, 10912, 10912, 1.000),
              ('mlp32', 'digits2'): (6337, 6337, 1.000, 10272, 10272, 1.000),
              ('mlp32', 'digits10'): (8682, 8746, 1.007, 12608, 10560, 0.838)}
    for (arch, t), wv in want_m.items():
        w = W[arch]
        cfg = parse_cfg(s1picks[(arch, t)])
        lp, lm, _ = loop_cost(D_IN[t], w, cfg, N_OUT[t])
        pp = plain_cost(D_IN[t], w, 5 + n_extra(D_IN[t], w, cfg), N_OUT[t])[0]
        fm = plain_cost(D_IN[t], w, depth_flop(cfg), N_OUT[t])[1]
        got = (lp, pp, round(pp / lp, 3), lm, fm, round(fm / lm, 3))
        chk(f'matching table {arch} {t}', got, wv)
        # MAC-closest depth (the SPEC's "for i = 1 the closest depth")
        best_d = min(range(1, 40), key=lambda d: abs(plain_cost(D_IN[t], w, d, N_OUT[t])[1] - lm))
        bm = plain_cost(D_IN[t], w, best_d, N_OUT[t])[1]
        P(f'- {arch} {t} {key(cfg)}: loop {lp} params / {lm} MACs; plain-param {pp} ({pp / lp:.3f}); formula flop depth '
          f'{depth_flop(cfg)} -> {fm} MACs ({fm / lm:.3f}); MAC-closest depth {best_d} -> {bm} MACs ({bm / lm:.3f})')

    # ------------------------------------------------------------- 5. capacity
    P('\n## 5. Capacity (random labels, mlp32)')
    cr = groups['t2_cap-recipe_mlp32']
    s1c = groups['t2_cap-stage1_mlp32']
    s2c = groups['t2_cap-stage2_mlp32']
    fc = groups['t2_cap-final_mlp32']
    cap_pick = {}
    for N in (2000, 4000):
        q = [r for r in cr if r['N'] == N]
        chk(f'cap-recipe N={N} steps', {r['steps'] for r in q}, {10000})
        best, tab = recipe_pick(q, None, metric='train', n=N)
        P(f'- N={N} plain lr pick {best}: ' + ', '.join(f'{k[0]}: {100 * float(v):.2f}' for k, v in sorted(tab.items())))
        chk(f'cap lr N={N}', best[0], 0.01)
        q = [r for r in s1c if r['N'] == N]
        chk(f'cap-stage1 N={N} lr', {r['lr'] for r in q}, {best[0]})
        b1, tab1, _ = stage1_pick(q, None, 20, 32, 1, metric='train', n=N)
        cap_pick[N] = b1
        top = sorted(tab1, key=lambda k: -tab1[k])[:3]
        P(f'- N={N} stage-1 pick {b1} ({100 * float(tab1[b1]):.2f}); top3 '
          + ', '.join(f'{k} {100 * float(tab1[k]):.2f}' for k in top)
          + f'; diverged {sum(r["diverged"] for r in q)}/{len(q)}')
        chk(f'cap stage1 pick N={N}', b1, {2000: 'rep_23_T2', 4000: 'add_34_T4'}[N])
        if N == 4000:
            chk('cap stage1 pick train N=4000', round(100 * float(tab1[b1]), 2), 95.85, 0.0051)
        cfg = parse_cfg(b1)
        for arm in ('loop', 'plain-param', 'plain-flop'):
            q = [r for r in s2c if r['N'] == N and r['arm'] == arm]
            chk(f'cap-stage2 grid N={N} {arm}', sorted((r['lr'], r['seed']) for r in q),
                sorted((lr, s) for lr in LRS for s in TUNE))
            b2, tab2 = recipe_pick(q, None, metric='train', n=N)
            P(f'  - {arm}: lr {b2[0]} (' + ', '.join(f'{k[0]}: {100 * float(v):.2f}' for k, v in sorted(tab2.items())) + ')')
            qf = [r for r in fc if r['N'] == N and r['arm'] == arm]
            chk(f'cap-final N={N} {arm} lr', {r['lr'] for r in qf}, {b2[0]})
            chk(f'cap-final N={N} {arm} cfg', {r['cfg'] for r in qf}, {b1})
            dep = None if arm == 'loop' else (5 + n_extra(20, 32, cfg) if arm == 'plain-param' else depth_flop(cfg))
            pc = loop_cost(20, 32, cfg, 1)[:2] if arm == 'loop' else plain_cost(20, 32, dep, 1)
            chk(f'cap-final N={N} {arm} cost', {(r['params'], r['macs']) for r in qf}, {pc})
    want_cap = {(2000, 'loop'): ('rep_23_T2', 0.01, 4929, 6816, 100.00, 0.00), (2000, 'plain-param'): (5, 0.01, 4929, 4768, 100.00, 0.00),
                (2000, 'plain-flop'): (7, 0.01, 7041, 6816, 100.00, 0.00), (4000, 'loop'): ('add_34_T4', 0.01, 4930, 10912, 92.74, 1.99),
                (4000, 'plain-param'): (5, 0.01, 4929, 4768, 96.18, 1.82), (4000, 'plain-flop'): (11, 0.03, 11265, 10912, 94.41, 1.38)}
    vals_fresh = []
    for (N, arm), wv in want_cap.items():
        qf = [r for r in fc if r['N'] == N and r['arm'] == arm]
        tr = np.array([100 * r['train'] for r in qf])
        net = qf[0]['cfg'] if arm == 'loop' else qf[0]['depth']
        chk(f'cap table N={N} {arm}', (net, qf[0]['lr'], qf[0]['params'], qf[0]['macs'], round(tr.mean(), 2),
                                        round(tr.std(ddof=1), 2)), wv)
        chk(f'cap table N={N} {arm} diverged', sum(r['diverged'] for r in qf), 0)
        vals_fresh.append(round(100 * np.mean([r['val'] for r in qf]), 1))
        P(f'  - final N={N} {arm}: train per seed ' + ' '.join(f'{x:.1f}' for x in tr))
    chk('fresh-label accuracy range', (min(vals_fresh), max(vals_fresh)), (49.3, 50.2))
    for N, want in ((2000, (0.0, 0.0, 0.0, 0, 'FAILS')), (4000, (-3.44, -4.94, -1.93, 2, 'FAILS'))):
        ci, _ = paired(fc, 'loop', 'plain-param', metric='train', field='N', value=N)
        P(f'- HT7 N={N}: {fmt(ci)} {mark(ci)}')
        chk_ci(f'HT7 N={N}', ci, want[:4] + (10,))
        chk(f'HT7 N={N} mark', mark(ci), want[4])
        ci, _ = paired(fc, 'loop', 'plain-flop', metric='train', field='N', value=N)
        P(f'- capacity loop - plain-flop N={N}: {fmt(ci)} {mark(ci)}')

    # ------------------------------------------------------------- 6. frontier
    P('\n## 6. Frontier (descriptive)')
    fr = groups['t2_frontier_mlp64']
    for r in fr:
        if r['arm'] == 'plain':
            pc = plain_cost(D_IN[r['task']], r['width'], r['depth'], N_OUT[r['task']])
        else:
            pc = loop_cost(D_IN[r['task']], r['width'], parse_cfg(r['cfg']), N_OUT[r['task']])[:2]
            chk(f"frontier loop cfg {r['task']}", r['cfg'], s1picks[('mlp64', r['task'])])
        if (r['params'], r['macs']) != pc:
            MISMATCH.append(f"frontier cost {r['task']} {r['arch']}: {(r['params'], r['macs'])} vs {pc}")
        if (r['lr'], r['steps']) != recipes['mlp64'][r['task']]:
            MISMATCH.append(f"frontier recipe {r['task']} {r['arch']}: {(r['lr'], r['steps'])}")
    cnt = Counter((r['task'], r['arm'], r['width'], r['depth']) for r in fr)
    chk('frontier: 5 seeds per net', set(cnt.values()), {5})
    chk('frontier plain nets per task', len([k for k in cnt if k[1] == 'plain']) // 4, 35)
    agg = defaultdict(list)
    for r in fr:
        agg[(r['task'], r['arm'], r['width'], r['depth'])].append(r)
    want_fr = {('planted', 16): (2053, 4816, 92.86, 0.84, 90.34, 2.52, 90.34, 2.52),
               ('planted', 32): (6645, 14752, 91.54, 1.40, 90.34, 1.20, 90.34, 1.20),
               ('planted', 64): (23509, 49984, 90.59, 1.30, 90.34, 0.25, 90.34, 0.25),
               ('global', 16): (1441, 2128, 90.20, 1.40, 90.88, -0.68, 90.88, -0.68),
               ('global', 32): (4929, 7840, 89.86, 0.59, 90.88, -1.02, 90.88, -1.02),
               ('global', 64): (18049, 30016, 89.25, 0.60, 90.88, -1.62, 90.88, -1.62),
               ('digits2', 16): (2145, 3088, 95.94, 1.05, 97.11, -1.17, 97.11, -1.17),
               ('digits2', 32): (6337, 10272, 96.17, 1.08, 97.39, -1.22, 97.39, -1.22),
               ('digits2', 64): (20865, 36928, 96.39, 0.71, 97.39, -1.00, 97.44, -1.06),
               ('digits10', 16): (3322, 4768, 77.94, 38.45, 97.50, -19.56, 97.94, -20.00),
               ('digits10', 32): (8682, 12608, 96.67, 0.81, 97.94, -1.28, 97.94, -1.28),
               ('digits10', 64): (25546, 37504, 96.61, 1.10, 97.94, -1.33, 97.94, -1.33)}
    above_p = above_m = 0
    for t in TASKS:
        plain = [(q[0]['params'], q[0]['macs'], 100 * np.mean([r['test'] for r in q]), k)
                 for k, q in agg.items() if k[0] == t and k[1] == 'plain']
        for wd in (16, 32, 64):
            q = agg[(t, 'loop', wd, None)]
            te = np.array([100 * r['test'] for r in q])
            lp, lm = q[0]['params'], q[0]['macs']
            bp = max(m for p_, _, m, _ in plain if p_ <= lp)
            bmc = max(m for _, mc, m, _ in plain if mc <= lm)
            got = (lp, lm, round(te.mean(), 2), round(te.std(ddof=1), 2), round(bp, 2), round(te.mean() - bp, 2),
                   round(bmc, 2), round(te.mean() - bmc, 2))
            wv = want_fr[(t, wd)]
            for nm, x, y in zip(('params', 'macs', 'loop', 'sd', 'bestP', 'dP', 'bestM', 'dM'), got, wv):
                chk(f'frontier {t} w{wd} {nm}', x, y, 0.0051)
            above_p += te.mean() > bp
            above_m += te.mean() > bmc
            if t == 'digits10' and wd == 16:
                low = [(r['seed'], round(100 * r['test'], 1), r['diverged'], round(100 * r['train'], 1)) for r in q
                       if r['test'] < 0.5]
                P(f'- digits10 w16 loop low runs (seed, test, diverged, train): {low}')
                chk('digits10 w16 collapsed run', low, [(4, 9.2, False, low[0][3] if low else None)])
        best = max(plain, key=lambda x: x[2])
        b64 = [m for p_, _, m, k in plain if k[2] == 64 and k[3] == 5][0]
        P(f'- {t}: best plain {best[3][2]} x {best[3][3]} ({best[0]} params) {best[2]:.2f}; 5x64 {b64:.2f}')
        wb = {'planted': ((16, 3), 897, 90.34, 87.79), 'global': ((16, 5), 1441, 90.88, 88.72),
              'digits2': ((128, 2), 24961, 97.44, 96.56), 'digits10': ((64, 1), 4810, 97.94, 96.39)}[t]
        chk(f'frontier best plain {t}', ((best[3][2], best[3][3]), best[0], round(best[2], 2), round(b64, 2)), wb)
    chk('frontier loop points above plain frontier (params)', above_p, 3)
    chk('frontier loop points above plain frontier (MACs)', above_m, 3)

    # ------------------------------------------------------------- 7. divergences and collapses (per run)
    P('\n## 7. Divergences and collapses, counted per training run (any row of the run)')
    runs = {}
    for r in allrun:
        k = (r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg'), r['lr'], r['seed'], r.get('run_steps'),
             r.get('width'), r.get('depth'))
        prev = runs.get(k)
        if prev is None or r['steps'] > prev['steps']:
            runs[k] = dict(r, any_div=(prev or {}).get('any_div', False) or bool(r.get('diverged')))
        else:
            prev['any_div'] = prev['any_div'] or bool(r.get('diverged'))
    tab = defaultdict(lambda: [0, 0, 0])
    for k, r in runs.items():
        arch = r['arch'] if r['arch'] in ('mlp64', 'mlp32') else 'frontier'
        c = tab[(r['phase'], arch, r['arm'])]
        c[0] += 1
        c[1] += r['any_div']
        ch = 0.1 if r['task'] == 'digits10' else 0.5
        c[2] += (not r['any_div']) and r['train'] < ch + 0.05
    for k in sorted(tab):
        P(f'- {k}: runs {tab[k][0]}, diverged {tab[k][1]}, collapsed (final train < chance + 5) {tab[k][2]}')
    chk('RESULT s6 collapses mlp64 stage 1', tab[('stage1', 'mlp64', 'loop')][2], 32)
    chk('RESULT s6 collapses mlp32 stage 1', tab[('stage1', 'mlp32', 'loop')][2], 13)
    chk('RESULT s6 collapses frontier loop', tab[('frontier', 'frontier', 'loop')][2], 1)
    capc = sum(tab[(ph, 'mlp32', a)][2] for ph in ('cap-recipe', 'cap-stage1', 'cap-stage2')
               for a in ('plain-same', 'loop', 'plain-param', 'plain-flop') if (ph, 'mlp32', a) in tab)
    P(f'- capacity tuning collapses incl. cap-stage1: {capc}')
    chk('RESULT s6 capacity tuning collapses (19)', capc, 19)
    chk('RESULT s6 cap stage1 diverged', tab[('cap-stage1', 'mlp32', 'loop')][1], 4)
    chk('RESULT s6 cap stage2 loop diverged', tab[('cap-stage2', 'mlp32', 'loop')][1], 2)
    chk('final mlp32 plain-flop collapses (RESULT s6 mentions none for seeds 0-9)',
        tab[('final', 'mlp32', 'plain-flop')][2], 0)

    # ------------------------------------------------------------- 8. supersede bookkeeping
    P('\n## 8. Superseded v1 files')
    sup = sorted(glob.glob(os.path.join(RES, 'superseded', '*_v1_tiebug.jsonl')))
    n_sup = 0
    carried = 0
    for p in sup:
        lines = [l for l in open(p) if l.strip()]
        n_sup += len(lines)
        cur = os.path.join(RES, os.path.basename(p).replace('_v1_tiebug', ''))
        cur_lines = [l for l in open(cur) if l.strip()] if os.path.exists(cur) else []
        old = set(lines)
        n_v1_in_cur = sum(1 for l in cur_lines if json.loads(l).get('code') == '023fa22ef2898e6a')
        n_carried = sum(1 for l in cur_lines if l in old)
        carried += n_carried
        if n_v1_in_cur != n_carried:
            MISMATCH.append(f'{os.path.basename(cur)}: {n_v1_in_cur} v1-code rows but only {n_carried} are byte-identical '
                            f'carried lines')
    P(f'- v1 files {len(sup)}, rows {n_sup}, carried back byte-identical {carried}')
    chk('superseded v1 files', len(sup), 15)
    chk('superseded v1 rows', n_sup, 3119)
    chk('carried back rows', carried, 2256)
    chk('superseded rows', n_sup - carried, 863)
    P(f'- picks that differ between the v1 rule (round 1e-9) and exact ties, on the CURRENT rows: {v1_diff}')
    # v1 picks on the superseded rows (to confirm the 4 changed picks)
    v1rows = defaultdict(list)
    for p in sup:
        b = os.path.basename(p).replace('_v1_tiebug.jsonl', '')
        g = b.rsplit('_s', 1)[0] if b[-3:-1] == '_s' else b
        v1rows[g] += [json.loads(l) for l in open(p) if l.strip()]
    v1p = [r for r in v1rows['t2_picks']]
    P('- v1 pick rows (kind, arch, task, arm, cfg, lr, steps) that differ from the corrected picks:')
    cur_p = [json.loads(l) for l in open(os.path.join(RES, 't2_picks.jsonl')) if l.strip()]
    cur_index = {(r['kind'], r.get('arch'), r.get('task'), r.get('arm'), r.get('N')): r for r in cur_p}
    for r in v1p:
        k = (r['kind'], r.get('arch'), r.get('task'), r.get('arm'), r.get('N'))
        c = cur_index.get(k)
        if c is None:
            P(f'  - {k}: no corrected counterpart')
        elif (c.get('cfg'), c.get('lr'), c.get('steps')) != (r.get('cfg'), r.get('lr'), r.get('steps')):
            P(f'  - {k}: v1 {(r.get("cfg"), r.get("lr"), r.get("steps"))} -> now {(c.get("cfg"), c.get("lr"), c.get("steps"))}')

    # ------------------------------------------------------------- summary
    P(f'\n## Summary: {N_CHECKED[0]} checks against RESULT_T2.md / SPEC; {len(MISMATCH)} mismatches')
    for m in MISMATCH:
        P(f'- MISMATCH {m}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
