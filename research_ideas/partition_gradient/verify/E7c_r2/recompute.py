"""Review E7c round 2: recompute every number in RESULT_E7c.md from the JSONL records.

Independent of the builder's analysis script: own loader (json), own picks, own bootstrap (a re-implementation of
common.paired_ci, checked against it), own formatting. The RESULT tables are parsed from the markdown and every
numeric cell is compared with the recomputed value (tolerance: half a unit of the last printed digit). Inline
numbers are checked from a hand-typed list (CLAIMS below).

Usage: cd verify/E7c_r2 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
"""
import itertools
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402  (only paired_ci, to check my re-implementation)

TASKS = ['digits10', 'planted', 'global']
BETAS = [0.05, 0.1]
TUNE, FINAL, FRESH = [100, 101, 102], list(range(10)), list(range(10, 20))
LG = [(lr, st) for lr in [0.003, 0.01, 0.03, 0.1] for st in [4000, 8000]]
SDG = [(lr, st) for lr in [0.01, 0.03, 0.1] for st in [2000, 4000, 8000]]
SDXG = [(lr, st) for lr in [0.003, 0.01, 0.03, 0.1] for st in [2000, 4000, 8000, 16000]]
EXG = [(lr, st) for lr in [0.001, 0.003, 0.01, 0.03, 0.1] for st in [4000, 8000, 16000] if not (lr == 0.1 and st > 8000)]
GRIDS = defaultdict(lambda: LG, {'small-dense': SDG, 'small-dense-ext': SDXG, 'small-dense-tot': SDXG})
REF = 'ref-seed+kfac-dW'


def rd(*names):
    out = []
    for n in names:
        with open(os.path.join(RES, n + '.jsonl')) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r['_f'] = n
                    out.append(r)
    return out


def boot(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), wins=int((d > 0).sum()), n=len(d))


def mark(c):
    if c['mean'] >= 0.5 and c['lo'] > 0:
        return 'WORKS'
    if c['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


N_BOOT_CHECKS = [0, 0]


def pdiff(A, B, seeds):
    s = [x for x in seeds if x in A and x in B]
    assert len(s) == len(seeds), (len(s), len(seeds))
    d = [100 * (A[x] - B[x]) for x in s]
    c = boot(d)
    ref = C.paired_ci(d)
    N_BOOT_CHECKS[0] += 1
    N_BOOT_CHECKS[1] += (ref['mean'] == c['mean'] and ref['lo'] == c['lo'] and ref['hi'] == c['hi'] and ref['wins'] == c['wins'])
    c['mark'] = mark(c)
    return c


# ------------------------------------------------------------------ load
tune = rd('e7c_tune_primary_s0', 'e7c_tune_primary_s1', 'e7c_tune_expl_s0', 'e7c_tune_expl_s1')
sdx = rd('e7c_sdext_s0', 'e7c_sdext_s1')
tune += [r for r in sdx if r['kind'] == 'tune']
fin = rd('e7c_final_primary_s0', 'e7c_final_primary_s1', 'e7c_final_expl_s0', 'e7c_final_expl_s1')
fin += [r for r in sdx if r['kind'] == 'final']
refrows = rd('e7c_ref')
rerun = rd('e7c_ref_rerun')
checks = rd('e7c_check')
fresh = rd('e7c_fresh')
ftune = rd('e7c_fill_tune_s0', 'e7c_fill_tune_s1')
ffin = rd('e7c_fill_final_s0', 'e7c_fill_final_s1')
ffresh = rd('e7c_fill_fresh_s0', 'e7c_fill_fresh_s1')
fext = rd('e7c_fill_ext_s0', 'e7c_fill_ext_s1')
fin += [r for r in refrows if r['kind'] == 'final']

T = defaultdict(dict)  # (task, beta, arm) -> seed -> test (seeds 0-9)
M = defaultdict(list)
for r in fin + ffin:
    assert not r.get('error'), r
    k = (r['task'], r['beta'], r['arm'])
    assert r['seed'] not in T[k], ('dup', k, r['seed'])
    T[k][r['seed']] = r['test']
    M[k].append(r)
for k, v in T.items():
    assert sorted(v) == FINAL, (k, sorted(v))
FULL = defaultdict(dict)
for r in refrows:
    if r['kind'] == 'final':
        FULL[r['task']][r['seed']] = r['full_test']


def pick(rows, grid):
    best, bv = None, -1.0
    for lr, st in grid:
        v = [r['val'] for r in rows if r['lr'] == lr and r['steps'] == st]
        assert sorted(r['seed'] for r in rows if r['lr'] == lr and r['steps'] == st) == TUNE, (lr, st, len(v))
        mv = float(np.mean([x if x is not None else 0.0 for x in v]))
        if mv > bv:
            best, bv = (lr, st), mv
    return best[0], best[1], bv


PK = {}
for t, b in itertools.product(TASKS, BETAS):
    for a in sorted(set(r['arm'] for r in tune)):
        rows = [r for r in tune if r['task'] == t and r['beta'] == b and r['arm'] == a]
        if rows:
            PK[(t, b, a)] = pick(rows, GRIDS[a])
    for a in ['lora-ufill', 'lora-ginit-fill']:
        PK[(t, b, a)] = pick([r for r in ftune if r['task'] == t and r['beta'] == b and r['arm'] == a], LG)
pick_ok = 0
for k, (lr, st, v) in PK.items():
    rr = M[k]
    assert rr, k
    ok = all(r['lr'] == lr and r['steps'] == st and abs(r['tune_val'] - v) < 1e-12 for r in rr)
    pick_ok += ok
    if not ok:
        print('PICK MISMATCH', k, (lr, st, v), set((r['lr'], r['steps']) for r in rr))
print(f'picks recomputed: {len(PK)}; final rows agree with the pick (lr, steps, tune_val): {pick_ok}/{len(PK)}')
assert all('test' not in r for r in tune + ftune) and all('test' not in r for r in fext if r['kind'] == 'tune')
print('tuning rows carry no test field: ok')
GRAD = ['lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']


def best_grad(t, b, arms=GRAD):
    c = [(PK[(t, b, a)][2], -i, a) for i, a in enumerate(arms)]
    return max(c)[2]


def D(t, b, a1, a2):
    return pdiff(T[(t, b, a1)], T[(t, b, a2)], FINAL)


# fresh seeds
FZ = defaultdict(dict)
for r in ffresh:
    assert not r.get('error')
    FZ[(r['task'], r['arm'])][r['seed']] = r['test']
FW = defaultdict(dict)
for r in fresh:
    FW[r['arm']][r['seed']] = r['test']

# extended grid
XT = [r for r in fext if r['kind'] == 'tune']
XP = {}
XF = defaultdict(dict)
for t in ['planted', 'global']:
    for a in ['lora-u', 'lora-galloc', 'lora-gboth', 'lora-ufill', 'lora-ginit-fill']:
        rows = [r for r in XT if r['task'] == t and r['arm'] == a]
        XP[(t, a)] = (pick(rows, LG), pick(rows, EXG))
        nf = [r for r in fext if r['kind'] == 'final' and r['task'] == t and r['arm'] == a]
        if XP[(t, a)][0][:2] != XP[(t, a)][1][:2]:
            assert len(nf) == 10 and all(r['lr'] == XP[(t, a)][1][0] and r['steps'] == XP[(t, a)][1][1] for r in nf)
            XF[(t, a)] = {r['seed']: r['test'] for r in nf}
        else:
            assert not nf
            XF[(t, a)] = dict(T[(t, 0.1, a)])
        # extended rows equal the pre-registered tuning rows at the common grid points
for t in ['planted', 'global']:
    XF[(t, 'lora-u-pre')] = T[(t, 0.1, 'lora-u')]

# ------------------------------------------------------------------ table parser


def md_tables(text):
    lines = text.split('\n')
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith('|') and i + 1 < len(lines) and re.match(r'^\|[-|: ]+\|$', lines[i + 1].strip()):
            sp = lambda s: [c.strip() for c in s.strip().strip('|').split('|')]
            hdr, rows, j = sp(lines[i]), [], i + 2
            while j < len(lines) and lines[j].startswith('|'):
                rows.append((j + 1, sp(lines[j])))
                j += 1
            out.append(dict(line=i + 1, header=hdr, rows=rows))
            i = j
        else:
            i += 1
    return out


NUM = re.compile(r'(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?![\w])')
WORD = re.compile(r'\b(WORKS|FAILS|UNCLEAR)\b|(lora-[a-z]+(?:-[a-z]+)*|warm-proj(?:-bal)?|small-dense(?:-ext|-tot)?)')

stats = Counter()
mismatches = []


def nums_of(s):
    out = []
    for m in NUM.findall(s):
        x = m.replace(',', '')
        dec = len(x.split('.')[1]) if '.' in x else 0
        out.append((float(x), dec, m))
    return out


def words_of(s):
    return [a or b for a, b in WORD.findall(s)]


def cmp(where, claimed, expected_nums, expected_words=None):
    """claimed: text; expected_nums: list of raw numbers (same order)."""
    cn = nums_of(claimed)
    stats['cells'] += 1
    if len(cn) != len(expected_nums):
        mismatches.append(f'{where}: count differs: claimed "{claimed}" expected {expected_nums}')
        return
    for (c, dec, raw), e in zip(cn, expected_nums):
        stats['numbers'] += 1
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if e is None or not (abs(abs(c) - abs(e)) <= tol and (c == 0 or e == 0 or np.sign(c) == np.sign(e) or abs(e) <= tol)):
            mismatches.append(f'{where}: claimed {raw} expected {e} (cell "{claimed}")')
    if expected_words is not None:
        cw = [w for w in words_of(claimed)]
        if cw != expected_words:
            mismatches.append(f'{where}: words claimed {cw} expected {expected_words} (cell "{claimed}")')
        stats['words'] += len(expected_words)


def ci_nums(c):
    return [c['mean'], c['lo'], c['hi'], c['wins'], c['n']]


def ci_txt(c):
    return f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']} {c['mark']}"


md = open(os.path.join(ROOT, 'RESULT_E7c.md')).read()
TABS = md_tables(md)


def find(header_start, nth=0):
    hits = [t for t in TABS if ' | '.join(t['header']).startswith(header_start)]
    return hits[nth]


mean = lambda d: float(np.mean(list(d.values())))

# 1. verdicts table
tb = find('hypothesis | digits10')
for ln, row in tb['rows']:
    for j, t in enumerate(TASKS):
        cell = row[j + 1]
        if row[0].startswith('**HC1'):
            c = D(t, 0.1, 'lora-gboth', 'lora-u')
            cmp(f'L{ln} HC1 {t}', cell, ci_nums(c), [c['mark']])
        elif row[0].startswith('HC2'):
            a = best_grad(t, 0.1)
            c = D(t, 0.1, a, 'small-dense')
            cmp(f'L{ln} HC2 {t}', cell, ci_nums(c), [c['mark'], a])
        elif row[0].startswith('HC3'):
            c = D(t, 0.1, 'warm-proj', 'lora-u')
            cmp(f'L{ln} HC3 {t}', cell, ci_nums(c), [c['mark']])

# HC1, HC2, HC3 detail tables
for hdr, a1f, a2 in [('task | lora-u | lora-gboth', lambda t: 'lora-gboth', 'lora-u'),
                     ('task | lora-u | warm-proj', lambda t: 'warm-proj', 'lora-u')]:
    tb = find(hdr)
    for ln, row in tb['rows']:
        t = row[0]
        a1 = a1f(t)
        c = D(t, 0.1, a1, a2)
        cmp(f'L{ln} {hdr} {t} means', row[1] + ' ' + row[2], [mean(T[(t, 0.1, a2)]), mean(T[(t, 0.1, a1)])])
        cmp(f'L{ln} {hdr} {t} d', row[3] + ' ' + row[4], ci_nums(c), [c['mark']])
tb = find('task | picked arm')
for ln, row in tb['rows']:
    t = row[0]
    a = best_grad(t, 0.1)
    c = D(t, 0.1, a, 'small-dense')
    cmp(f'L{ln} HC2 table {t}', ' | '.join(row[1:]), [mean(T[(t, 0.1, a)]), mean(T[(t, 0.1, 'small-dense')])] + ci_nums(c),
        [a, c['mark']])

# secondary mean table
tb = find('arm | digits10 b0.05')
cols = [(t, b) for b in BETAS for t in TASKS]
for ln, row in tb['rows']:
    lab = row[0]
    if lab.startswith('reference'):
        a = REF
    elif lab.startswith('full'):
        a = None
    else:
        a = lab
    exp = []
    for t, b in cols:
        exp.append(mean(FULL[t]) if a is None else mean(T[(t, b, a)]))
    cmp(f'L{ln} mean-test {lab}', ' | '.join(row[1:]), exp)

# HC1-HC3 at beta 0.05
tb = find('test | digits10 | planted | global', 0)
for ln, row in tb['rows']:
    for j, t in enumerate(TASKS):
        if row[0].startswith('lora-gboth - lora-u'):
            c, w = D(t, 0.05, 'lora-gboth', 'lora-u'), []
        elif row[0].startswith('best gradient'):
            a = best_grad(t, 0.05)
            c, w = D(t, 0.05, a, 'small-dense'), []
        else:
            c, w = D(t, 0.05, 'warm-proj', 'lora-u'), []
        cmp(f'L{ln} b0.05 {row[0][:20]} {t}', row[j + 1], ci_nums(c), [c['mark']])
picks05 = [best_grad(t, 0.05) for t in TASKS]
print('HC2 picks at beta 0.05:', picks05)

# lora-u-beta / arm 3 / arm 4 table and the exploratory table (both "test | beta | ...")
for nth in (0, 1):
    tb = find('test | beta | digits10', nth)
    cur = None
    for ln, row in tb['rows']:
        if row[0]:
            cur = row[0]
        b = float(row[1])
        name = cur.split(' (')[0]
        a1, a2 = [x.strip() for x in name.split(' - ')]
        for j, t in enumerate(TASKS):
            c = D(t, b, a1, a2)
            cmp(f'L{ln} {name} b{b} {t}', row[j + 2], ci_nums(c), [c['mark']])

# ranks table
tb = find('task, beta | lora-u | lora-galloc / gboth')
for ln, row in tb['rows']:
    t, b = row[0].split(', ')
    b = float(b)
    exp = []
    for a in ['lora-u', 'lora-galloc', 'warm-proj', REF]:
        exp += list(np.mean([r['ranks'] for r in M[(t, b, a)]], 0))
    cmp(f'L{ln} ranks {t} {b}', ' | '.join(row[1:]), exp)
    same = all(ra['ranks'] == rb['ranks'] for ra in M[(t, b, 'lora-galloc')] for rb in M[(t, b, 'lora-gboth')]
               if ra['seed'] == rb['seed'])
    stats['galloc_gboth_rank_cells'] += 1
    if not same:
        mismatches.append(f'L{ln} galloc and gboth ranks differ {t} {b}')

# costs table
tb = find('task, beta | small-dense: width')
LORA_PRIM = ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
for ln, row in tb['rows']:
    tt, b = row[0].split(', ')
    b = float(b)
    ts = ['digits10'] if tt == 'digits10' else ['planted', 'global']
    sd = [r for t in ts for r in M[(t, b, 'small-dense')]]
    lo = [r for t in ts for a in LORA_PRIM for r in M[(t, b, a)]]
    exp = [sd[0]['width'], sd[0]['stored'], sd[0]['n_bias'], min(r['stored'] for r in lo), max(r['stored'] for r in lo),
           lo[0]['n_bias'], 21120 if tt == 'digits10' else 17728]
    assert len(set((r['width'], r['stored'], r['n_bias']) for r in sd)) == 1
    assert len(set(r['n_bias'] for r in lo)) == 1
    cmp(f'L{ln} costs {tt} {b}', ' | '.join(row[1:]), exp)

# 10.2 fill ranks table
tb = find('task, beta | fill ranks')
for ln, row in tb['rows']:
    tt, b = row[0].split(', ')
    b = float(b)
    ts = ['digits10'] if tt == 'digits10' else ['planted', 'global']
    uf = [r for t in ts for r in M[(t, b, 'lora-ufill')]]
    gf = [r for t in ts for r in M[(t, b, 'lora-ginit-fill')]]
    assert len(set(tuple(r['ranks']) for r in uf + gf)) == 1 and len(set(r['stored'] for r in uf + gf)) == 1
    lu = [r for t in ts for r in M[(t, b, 'lora-u')]]
    assert len(set(r['stored'] for r in lu)) == 1
    bud = uf[0]['budget']
    exp = list(uf[0]['ranks']) + [uf[0]['stored'], 100 * uf[0]['stored'] / bud, lu[0]['stored'], 100 * lu[0]['stored'] / bud]
    if tt == 'digits10':
        g = [r['stored'] for a in ('lora-galloc', 'lora-gboth') for r in M[(tt, b, a)]]
        exp += [min(g), max(g)]
    else:
        for t in ts:
            g = [r['stored'] for a in ('lora-galloc', 'lora-gboth') for r in M[(t, b, a)]]
            exp += [min(g), max(g)] if min(g) != max(g) else [min(g)]
        exp = exp[:-1] if b == 0.05 and exp[-1] == exp[-2] else exp  # planted and global both 789 at beta 0.05: printed once
    cmp(f'L{ln} fill ranks {tt} {b}', ' | '.join(row[1:]), exp)

# 10.2 mean test of the six LoRA arms (rows task, beta)
tb = find('task, beta | lora-u | lora-galloc | lora-ginit')
A6 = ['lora-u', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'lora-ufill', 'lora-ginit-fill']
for ln, row in tb['rows']:
    t, b = row[0].split(', ')
    b = float(b)
    cmp(f'L{ln} 6-arm means {t} {b}', ' | '.join(row[1:]), [mean(T[(t, b, a)]) for a in A6])

# decomposition tables
for hdr, nth, seeds_kind, b in [('difference | what it isolates | digits10', 0, 'final', 0.1),
                                ('difference | digits10 | planted', 0, 'final', 0.05),
                                ('difference | what it isolates | digits10', 1, 'fresh', 0.1)]:
    tb = find(hdr, nth)
    off = 2 if 'what it isolates' in hdr else 1
    for ln, row in tb['rows']:
        a1, a2 = [x.strip() for x in row[0].split(' - ')]
        for j, t in enumerate(TASKS):
            cell = row[j + off]
            if seeds_kind == 'final':
                c = D(t, b, a1, a2)
            else:
                c = pdiff(FZ[(t, a1)], FZ[(t, a2)], FRESH)
            if cell.startswith('0 (identical'):
                stats['cells'] += 1
                stats['numbers'] += 1
                if not (c['mean'] == 0 and c['lo'] == 0 and c['hi'] == 0):
                    mismatches.append(f'L{ln} {a1}-{a2} {t}: claimed identical, got {c}')
                continue
            cmp(f'L{ln} {seeds_kind} b{b} {a1}-{a2} {t}', cell, ci_nums(c), [c['mark']])

# extended grid picks table
tb = find('task | arm | pre-registered-grid pick')
for ln, row in tb['rows']:
    t, a = row[0], row[1]
    pre, ext = XP[(t, a)]
    cmp(f'L{ln} ext pick {t} {a} pre', row[2], [pre[0], pre[1], pre[2], mean(T[(t, 0.1, a)])])
    if row[3] == 'same':
        stats['cells'] += 1
        if pre[:2] != ext[:2]:
            mismatches.append(f'L{ln} ext pick {t} {a}: claimed same, got {ext}')
    else:
        cmp(f'L{ln} ext pick {t} {a} ext', row[3], [ext[0], ext[1], ext[2], mean(XF[(t, a)])])
# extended diffs
tb = find('difference (extended-grid picks)')
for ln, row in tb['rows']:
    a1, a2 = [x.strip() for x in row[0].split(' - ')]
    for j, t in enumerate(['planted', 'global']):
        c = pdiff(XF[(t, a1)], XF[(t, a2)], FINAL)
        cmp(f'L{ln} ext {a1}-{a2} {t}', row[j + 2], ci_nums(c), [c['mark']])

# 10.5 verdict table (words only)
tb = find('item | before | after')
VER = {
    'HC1': [D(t, 0.1, 'lora-gboth', 'lora-u')['mark'] for t in TASKS],
    'HC2': [D(t, 0.1, best_grad(t, 0.1), 'small-dense')['mark'] for t in TASKS],
    'HC3': [D(t, 0.1, 'warm-proj', 'lora-u')['mark'] for t in TASKS],
    'beta 0.05: lora-gboth': [D(t, 0.05, 'lora-gboth', 'lora-u')['mark'] for t in TASKS],
    'beta 0.05: best': [D(t, 0.05, best_grad(t, 0.05), 'small-dense')['mark'] for t in TASKS],
    'beta 0.05: warm-proj': [D(t, 0.05, 'warm-proj', 'lora-u')['mark'] for t in TASKS],
    'lora-u-beta': [D(t, b, 'lora-u-beta', 'lora-u')['mark'] for b in BETAS for t in TASKS],
    'lora-galloc': [D(t, b, 'lora-galloc', 'lora-u')['mark'] for b in BETAS for t in TASKS],
    'lora-ginit': [D(t, b, 'lora-ginit', 'lora-u')['mark'] for b in BETAS for t in TASKS],
}
for ln, row in tb['rows']:
    key = [k for k in VER if row[0].startswith(k)]
    assert len(key) == 1, row[0]
    cw = re.findall(r'WORKS|FAILS|UNCLEAR', row[1])
    stats['words'] += len(cw)
    if cw != VER[key[0]]:
        mismatches.append(f'L{ln} 10.5 {row[0]}: claimed {cw} expected {VER[key[0]]}')
    if not (row[2].startswith('unchanged') or re.findall(r'WORKS|FAILS|UNCLEAR', row[2]) == VER[key[0]]):
        mismatches.append(f'L{ln} 10.5 after column {row[2]}')

# commands table: row counts
tb = find('step | command | records')
cnt_files = 0
for ln, row in tb['rows']:
    files = re.findall(r'`results/([\w{},]+)\.jsonl`', row[2])
    cm = re.findall(r'\(([\d, +]+)(?: rows)?\)', row[2])
    counts = [int(x.replace(',', '')) for x in cm[0].split('+')] if cm else []
    names = []
    for f in files:
        m = re.match(r'(.*)\{(.*)\}(.*)', f)
        names += [m.group(1) + x + m.group(3) for x in m.group(2).split(',')] if m else [f]
    for n, k in zip(names, counts):
        got = len(rd(n))
        cnt_files += 1
        stats['numbers'] += 1
        if got != k:
            mismatches.append(f'L{ln} {n}: claimed {k} rows, file has {got}')
    ids = re.findall(r'\b[0-9a-f]{16}\b', row[3])
    for n in names:
        codes = set(r['code'] for r in rd(n))
        if ids and not codes <= set(ids):
            mismatches.append(f'L{ln} {n}: code ids {codes} vs claimed {ids}')
print(f'record-count cells checked: {cnt_files}')

# ------------------------------------------------------------------ inline claims (hand-typed from RESULT_E7c.md)
CL = []


def claim(where, text, exp, words=None):
    CL.append((where, text, exp, words))


g = lambda t, b, a1, a2: D(t, b, a1, a2)
fz = lambda t, a1, a2: pdiff(FZ[(t, a1)], FZ[(t, a2)], FRESH)
wpf = pdiff(FW['warm-proj'], FW['small-dense'], FRESH)
claim('verdict para fresh', '+0.6 [-0.1, +1.3] 7/10', ci_nums(wpf))
claim('kf1', '+1.2 +1.1 +2.5', [g(t, 0.1, 'lora-gboth', 'lora-u')['mean'] for t in TASKS])
claim('kf2', '+3.7 [+3.0, +4.4] -1.2 [-2.0, -0.4]',
      ci_nums(g('global', 0.1, 'lora-ufill', 'lora-u'))[:3] + ci_nums(g('global', 0.1, 'lora-gboth', 'lora-ufill'))[:3])
claim('kf3', '+0.8 [+0.1, +1.3] +0.4 [-0.7, +1.3]',
      ci_nums(g('planted', 0.1, 'lora-ufill', 'lora-u'))[:3] + ci_nums(g('planted', 0.1, 'lora-gboth', 'lora-ufill'))[:3])
claim('kf4', '+0.2, +0.1 -0.1', [g(t, 0.1, 'lora-galloc', 'lora-ufill')['mean'] for t in TASKS],
      None)
kf4m = [g(t, 0.1, 'lora-galloc', 'lora-ufill')['mark'] for t in TASKS]
claim('kf5', '99% +0.9 [+0.4, +1.6] +0.6 [-0.2, +1.3]',
      [100 * M[('digits10', 0.1, 'lora-u')][0]['stored'] / M[('digits10', 0.1, 'lora-u')][0]['budget']]
      + ci_nums(g('digits10', 0.1, 'lora-ginit', 'lora-u'))[:3] + ci_nums(fz('digits10', 'lora-gboth', 'lora-u'))[:3])
claim('kf6', '+0.7 +0.6', [g('global', 0.1, 'warm-proj', 'small-dense')['mean'], wpf['mean']])
claim('kf8', '+1.0 [+0.2, +1.7] +1.3 [+0.8, +1.8] -1.5',
      ci_nums(pdiff(XF[('global', 'lora-gboth')], XF[('global', 'lora-ufill')], FINAL))[:3]
      + ci_nums(pdiff(XF[('global', 'lora-ginit-fill')], XF[('global', 'lora-ufill')], FINAL))[:3]
      + [g('global', 0.1, 'lora-ginit-fill', 'lora-ufill')['mean']])


# set-up numbers
def dims(din, w, nout):
    return [din] + [w] * 5 + [nout]


wv = lambda d: sum(a * b for a, b in zip(d[:-1], d[1:]))
sw = {}
for (t, din, nout) in [('digits10', 64, 10), ('planted', 20, 1)]:
    for b in BETAS:
        cap = b * wv(dims(din, 64, nout))
        w = 1
        while wv(dims(din, w + 1, nout)) <= cap:
            w += 1
        sw[(t, b)] = (w, wv(dims(din, w, nout)))
claim('sec0 dense', '21,120 17,728', [wv(dims(64, 64, 10)), wv(dims(20, 64, 1))])
claim('sec0 budgets', '990 (w_s 9) 828 (w_s 12) 2,010 (w_s 15) 1,674 (w_s 18)',
      [sw[('digits10', 0.05)][1], sw[('digits10', 0.05)][0], sw[('planted', 0.05)][1], sw[('planted', 0.05)][0],
       sw[('digits10', 0.1)][1], sw[('digits10', 0.1)][0], sw[('planted', 0.1)][1], sw[('planted', 0.1)][0]])
for (t, b) in [('digits10', 0.05), ('planted', 0.05), ('global', 0.05), ('digits10', 0.1), ('planted', 0.1), ('global', 0.1)]:
    for r in M[(t, b, 'lora-u')]:
        assert r['budget'] == sw[('digits10' if t == 'digits10' else 'planted', b)][1]
uni = {}
for t, din, nout in [('digits10', 64, 10), ('planted', 20, 1)]:
    shapes = [(b_, a_) for a_, b_ in zip(dims(din, 64, nout)[:-1], dims(din, 64, nout)[1:])]
    for b in BETAS:
        bud = sw[(t, b)][1]
        best = None
        for k in range(1, 201):
            rho = round(0.005 * k, 3)
            rk = [max(1, round(rho * min(m, n))) for m, n in shapes]
            cost = sum(r * (m + n) for r, (m, n) in zip(rk, shapes))
            if cost <= bud:
                best = (rho, rk, cost)
        uni[(t, b)] = best
claim('sec0 uniform', 'rho 0.02 [1, 1, 1, 1, 1, 1] 714 661 rho 0.05 [3, 3, 3, 3, 3, 1] 1,994 rho 0.035 [1, 2, 2, 2, 2, 1] 1,173 70%',
      [uni[('digits10', 0.05)][0]] + uni[('digits10', 0.05)][1] + [uni[('digits10', 0.05)][2], uni[('planted', 0.05)][2],
       uni[('digits10', 0.1)][0]] + uni[('digits10', 0.1)][1] + [uni[('digits10', 0.1)][2], uni[('planted', 0.1)][0]]
      + uni[('planted', 0.1)][1] + [uni[('planted', 0.1)][2], 100 * uni[('planted', 0.1)][2] / sw[('planted', 0.1)][1]])
assert uni[('planted', 0.05)][0] == 0.02 and uni[('planted', 0.05)][1] == [1] * 6
for (t, b), (rho, rk, cost) in [((t, b), uni[('digits10' if t == 'digits10' else 'planted', b)]) for t in TASKS for b in BETAS]:
    assert all(r['ranks'] == rk and r['stored'] == cost for r in M[(t, b, 'lora-u')] + M[(t, b, 'lora-ginit')])
# warm-proj tie on digits10
for b in BETAS:
    rows = [r for r in tune if r['task'] == 'digits10' and r['beta'] == b and r['arm'] == 'warm-proj']
    mv = {(lr, st): np.mean([r['val'] or 0 for r in rows if r['lr'] == lr and r['steps'] == st]) for lr, st in LG}
    top = max(mv.values())
    print(f'warm-proj digits10 beta {b}: grid points tied at the max val {top:.4f}:',
          sorted(k for k, v in mv.items() if v == top))
# other ties
nt = 0
for k in PK:
    t, b, a = k
    rows = [r for r in (ftune if a in ('lora-ufill', 'lora-ginit-fill') else tune) if r['task'] == t and r['beta'] == b and r['arm'] == a]
    mv = [np.mean([r['val'] or 0 for r in rows if r['lr'] == lr and r['steps'] == st]) for lr, st in GRIDS[a]]
    if sum(1 for v in mv if v == max(mv)) > 1:
        nt += 1
        print('tie:', k, sum(1 for v in mv if v == max(mv)))
print('picks with a tie at the top:', nt)

# section 2 checks
cc = Counter((r['name'], r['ok']) for r in checks + refrows + rerun if r['kind'] == 'check')
print('built-in check rows:', dict(cc))
a = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in refrows if r['kind'] == 'final'}
bb = {(r['task'], r['beta'], r['seed']): (r['test'], r['val'], r['ranks']) for r in rerun if r['kind'] == 'final'}
claim('sec1 ref rerun 60', '60', [sum(a[k] == bb.get(k) for k in a)])
e7b = rd('e7b_small')
mt = {(r['task'], r['beta'], r['lr'], r['steps'], r['seed']): r for r in tune if r['arm'] == 'small-dense'}
mf = {(r['task'], r['beta'], r['seed']): r for r in fin if r['arm'] == 'small-dense'}
ts_ = [r for r in e7b if r.get('kind') == 'tune_seed' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
fs_ = [r for r in e7b if r.get('kind') == 'final' and r.get('arm') == 'small-dense' and r.get('beta') in BETAS]
eqt = sum(1 for r in ts_ if (k := (r['task'], r['beta'], r['lr'], r['steps'], r['seed'])) in mt and mt[k]['val'] == r['val']
          and mt[k]['width'] == r['width'])
eqf = sum(1 for r in fs_ if (k := (r['task'], r['beta'], r['seed'])) in mf and all(mf[k][x] == r[x] for x in ('test', 'val', 'lr', 'steps', 'width')))
claim('sec2 e7b', '162/162 60/60', [eqt, len(ts_), eqf, len(fs_)])
# repair checks
pt = {(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']): r for r in tune}
ftk = {(r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']): r for r in ftune}
same_f = lambda x, y: x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
ex = []
for af, ap in (('lora-ufill', 'lora-u'), ('lora-ginit-fill', 'lora-ginit')):
    rows = [r for r in ftune if r['task'] == 'digits10' and r['beta'] == 0.1 and r['arm'] == af]
    ex += [sum(1 for r in rows if (k := ('digits10', 0.1, ap, r['lr'], r['steps'], r['seed'])) in pt and pt[k]['val'] == r['val']
               and same_f(pt[k]['val_loss'], r['val_loss']) and pt[k]['ranks'] == r['ranks']), len(rows)]
for af, ap in (('lora-ufill', 'lora-u'), ('lora-ginit-fill', 'lora-ginit')):
    ex += [sum(1 for s in FINAL if T[('digits10', 0.1, af)][s] == T[('digits10', 0.1, ap)][s]), 10]
claim('sec2 repair identical', '24/24 24/24 10/10 10/10', ex)
ex = []
for a_ in ['lora-u', 'lora-galloc', 'lora-gboth', 'lora-ufill', 'lora-ginit-fill']:
    src = ftk if a_ in ('lora-ufill', 'lora-ginit-fill') else pt
    rows = [r for r in XT if r['arm'] == a_ and (r['lr'], r['steps']) in LG]
    ex += [sum(1 for r in rows if (k := (r['task'], r['beta'], a_, r['lr'], r['steps'], r['seed'])) in src
               and src[k]['val'] == r['val'] and same_f(src[k]['val_loss'], r['val_loss'])), len(rows)]
claim('sec2 ext reproduces', '48/48 48/48 48/48 48/48 48/48', ex)
pkr = [r for r in fext if r['kind'] == 'pick']
claim('sec2 ext pick agrees', '10/10', [sum(1 for r in pkr if tuple(r['pre'][:2]) == PK[(r['task'], 0.1, r['arm'])][:2]), len(pkr)])
cb = [json.loads(x) for x in open(os.path.join(ROOT, 'verify/E7c_r1/conf_budget.jsonl')) if x.strip()]
cbf = {(r['task'], r['seed']): r['test'] for r in cb if r['kind'] == 'final' and r['arm'] == 'lora-ufill' and r.get('pick') == 'pre'}
cx = {(r['task'], r['arm'], r['seed']): r['test'] for r in (json.loads(x) for x in open(os.path.join(ROOT, 'verify/E7c_r1/conf_extra.jsonl')) if x.strip())
      if r['kind'] == 'fresh_hc1'}
claim('sec2 cross-check review', '20/20 80/80', [sum(1 for k in cbf if T[(k[0], 0.1, 'lora-ufill')].get(k[1]) == cbf[k]), len(cbf),
                                                 sum(1 for k in cx if FZ[(k[0], k[1])].get(k[2]) == cx[k]), len(cx)])

# section 3
gb = [r['stored'] for t in ('planted', 'global') for r in M[(t, 0.1, 'lora-gboth')]]
claim('sec3 caveat spend', '1,173 1,674 1,597-1,641 1,641', [M[('planted', 0.1, 'lora-u')][0]['stored'], 1674, min(gb), max(gb),
                                                            M[('global', 0.1, 'lora-ufill')][0]['stored']])
claim('sec3 caveat global', '+3.7 [+3.0, +4.4] 10/10 -1.2 [-2.0, -0.4] 2/10',
      ci_nums(g('global', 0.1, 'lora-ufill', 'lora-u'))[:4] + [10] + ci_nums(g('global', 0.1, 'lora-gboth', 'lora-ufill'))[:4] + [10])
claim('sec3 caveat planted', '+0.8 [+0.1, +1.3] 8/10 +0.4 [-0.7, +1.3] 8/10',
      ci_nums(g('planted', 0.1, 'lora-ufill', 'lora-u'))[:4] + [10] + ci_nums(g('planted', 0.1, 'lora-gboth', 'lora-ufill'))[:4] + [10])
gbd = [r['stored'] for r in M[('digits10', 0.1, 'lora-gboth')]]
claim('sec3 digits10 spend', '1,940-1,960 1,994', [min(gbd), max(gbd), M[('digits10', 0.1, 'lora-u')][0]['stored']])
claim('sec3 HC2 val picks',
      '0.9452 0.9396 0.9369 0.1049 0.8920 0.8888 0.8879 0.8821 0.9126 0.8602 0.8573 0.8476',
      [PK[('digits10', 0.1, a)][2] for a in ('lora-galloc', 'lora-gboth', 'lora-ginit', 'warm-proj')]
      + [PK[('planted', 0.1, a)][2] for a in ('lora-ginit', 'lora-gboth', 'lora-galloc', 'warm-proj')]
      + [PK[('global', 0.1, a)][2] for a in ('warm-proj', 'lora-galloc', 'lora-gboth', 'lora-ginit')])
wpg = [r for r in tune if r['arm'] == 'warm-proj' and r['task'] == 'global']
v8 = sorted([r for r in wpg if r['beta'] == 0.1 and r['lr'] == 0.03 and r['steps'] == 8000], key=lambda r: r['seed'])
nd8 = sum(1 for r in v8 if r.get('diverged') or r.get('error'))
dvl = lambda lr: sum(1 for r in wpg if r['lr'] == lr and (r.get('diverged') or r.get('error')))
f20 = [r for r in fin if r['arm'] == 'warm-proj' and r['task'] == 'global' and r['beta'] == 0.1] + [r for r in fresh if r['arm'] == 'warm-proj']
claim('sec3 HC2 bullets', '+0.6 [-0.1, +1.3] 7/10 0.03 4000 8,000 2 3 0.508 0.495 3/12 7/12 0/20',
      ci_nums(wpf) + [PK[('global', 0.1, 'warm-proj')][0], PK[('global', 0.1, 'warm-proj')][1], 8000, nd8, 3]
      + [x['val'] for x in v8 if x.get('diverged')] + [dvl(0.03), 12, dvl(0.1), 12,
                                                       sum(1 for r in f20 if r.get('diverged')), len(f20)])
claim('sec3 HC2 bal', '0.905 -0.6 [-0.8, -0.4] 1/10', [mean(T[('global', 0.1, 'warm-proj-bal')])]
      + ci_nums(g('global', 0.1, 'warm-proj-bal', 'small-dense')))
claim('sec3 HC2 tot', '321 91 19 0.904 +1.5 [+1.0, +2.1] 10/10',
      [M[('global', 0.1, 'warm-proj')][0]['n_bias'], M[('global', 0.1, 'small-dense')][0]['n_bias'],
       M[('global', 0.1, 'small-dense-tot')][0]['width'], mean(T[('global', 0.1, 'small-dense-tot')])]
      + ci_nums(g('global', 0.1, 'warm-proj', 'small-dense-tot')))
claim('sec3 HC2 sd corner', '0.01 8000', list(PK[('global', 0.1, 'small-dense')][:2]))
claim('sec3 HC2 sdext same', 'same', [], None)
stats['numbers'] += 0
if PK[('global', 0.1, 'small-dense-ext')][:2] != PK[('global', 0.1, 'small-dense')][:2]:
    mismatches.append('sdext pick on global 0.1 differs from small-dense pick')
claim('sec3 HC2 warm steps', '400', [M[('global', 0.1, 'warm-proj')][0]['dense_steps']])
# HC3 text
wpd = M[('digits10', 0.1, 'warm-proj')]
claim('sec3 HC3 digits10', '9 of 10 seed 9 0.944', [sum(1 for r in wpd if r.get('diverged')), 10, [r['seed'] for r in wpd if not r.get('diverged')][0],
                                                    [r['test'] for r in wpd if not r.get('diverged')][0]])
wt = [r for r in tune if r['arm'] == 'warm-proj' and r['task'] == 'digits10' and r['beta'] == 0.1]
print('warm-proj digits10 beta 0.1 tuning diverged per lr:',
      {lr: sum(1 for r in wt if r['lr'] == lr and (r.get('diverged') or r.get('error'))) for lr in (0.003, 0.01, 0.03, 0.1)},
      'non-diverged rows:', [(r['lr'], r['steps'], r['seed'], round(r['val'], 3)) for r in wt if not (r.get('diverged') or r.get('error'))])
fn = [r for r in wt if r['lr'] == 0.003 and 'factor_norms' in r]
us = [u for r in fn for u, _ in r['factor_norms']]
vs = [v for r in fn for _, v in r['factor_norms']]
rat = [u / v for r in fn for u, v in r['factor_norms']]
r0 = [u / v for u, v in sorted(fn, key=lambda r: (r['steps'], r['seed']))[0]['factor_norms']]
claim('sec3 HC3 norms', '6 0.003 6.2-61.1 0.042-0.347 20 1,469 20 187',
      [len(fn), 0.003, min(us), max(us), min(vs), max(vs), min(rat), max(rat), min(r0), max(r0)])
claim('sec3 HC3 bal digits10', '0.934', [mean(T[('digits10', 0.1, 'warm-proj-bal')])])

# section 4 text
dvs = [r['seed'] for r in M[('digits10', 0.05, 'lora-u')] if r.get('diverged')]
dvg = [r['seed'] for r in M[('digits10', 0.05, 'lora-ginit')] if r.get('diverged')]
s9 = [x for x in FINAL if x not in dvs]
c9 = pdiff({x: T[('digits10', 0.05, 'lora-gboth')][x] for x in s9}, {x: T[('digits10', 0.05, 'lora-u')][x] for x in s9}, s9)
claim('sec4 b0.05 diverged', 'seed 6 seed 5 0.03 +1.5 [+0.6, +2.3] 8/9',
      dvs + dvg + [PK[('digits10', 0.05, 'lora-u')][0]] + ci_nums(c9))
assert PK[('digits10', 0.05, 'lora-ginit')][0] == 0.03
g05 = lambda t: [r['stored'] for a in ('lora-galloc', 'lora-gboth') for r in M[(t, 0.05, a)]]
claim('sec4 b0.05 spend', '714 990 72% 661 828 80% 970-990 789',
      [M[('digits10', 0.05, 'lora-u')][0]['stored'], 990, 100 * 714 / 990, M[('planted', 0.05, 'lora-u')][0]['stored'], 828, 100 * 661 / 828,
       min(g05('digits10')), max(g05('digits10')), max(g05('planted') + g05('global'))])
assert min(g05('planted') + g05('global')) == 789
claim('sec4 b0.05 control', '-0.3 -0.2 -2.0', [g(t, 0.05, 'lora-gboth', 'lora-ufill')['mean'] for t in TASKS])
claim('sec4 b0.05 control marks', '', [], [g(t, 0.05, 'lora-gboth', 'lora-ufill')['mark'] for t in TASKS])
claim('sec4 arms34 text', '[2, 3, 3, 3, 2, 1] 1,641 +0.8 +3.7 +0.1 -0.1',
      M[('planted', 0.1, 'lora-ufill')][0]['ranks'] + [M[('planted', 0.1, 'lora-ufill')][0]['stored'],
                                                       g('planted', 0.1, 'lora-galloc', 'lora-u')['mean'], g('global', 0.1, 'lora-galloc', 'lora-u')['mean'],
                                                       g('planted', 0.1, 'lora-galloc', 'lora-ufill')['mean'], g('global', 0.1, 'lora-galloc', 'lora-ufill')['mean']])
# lora-u-beta collapses
col = []
for t, b in itertools.product(TASKS, BETAS):
    for r in M[(t, b, 'lora-u-beta')]:
        if r['test'] < (0.2 if t == 'digits10' else 0.55) and not r.get('diverged'):
            col.append((t, b, r['seed'], round(r['val_loss'], 4)))
print('lora-u-beta collapsed finals (task, beta, seed, val loss):', col, 'ln10', round(math.log(10), 4), 'ln2', round(math.log(2), 4))
claim('sec4 u-beta collapse', '5', [len(col)])
if sorted((t, b, s) for t, b, s, _ in col) != sorted([('digits10', 0.05, 0), ('digits10', 0.1, 0), ('planted', 0.05, 2), ('planted', 0.05, 9), ('planted', 0.1, 8)]):
    mismatches.append(f'lora-u-beta collapse list differs: {col}')
# other secondary
claim('sec4 lora-u - sd', '-10.5 -2.6 -12.1 -1.3 -2.3 -8.9', [g(t, b, 'lora-u', 'small-dense')['mean'] for b in BETAS for t in TASKS])
claim('sec4 lora-u - sd marks', '', [], [g(t, b, 'lora-u', 'small-dense')['mark'] for b in BETAS for t in TASKS])
claim('sec4 ref - sd', '-30.9 -8.4 -3.4', [g(t, 0.1, REF, 'small-dense')['mean'] for t in TASKS])
print('ref - small-dense marks:', [g(t, b, REF, 'small-dense')['mark'] for b in BETAS for t in TASKS])
print('ref - lora-u marks/means:', [(g(t, b, REF, 'lora-u')['mark'], round(g(t, b, REF, 'lora-u')['mean'], 1)) for b in BETAS for t in TASKS])
claim('sec4 ref - lora-u global', '+5.6 [+4.7, +6.5]', ci_nums(g('global', 0.1, REF, 'lora-u'))[:3])
oth = []
for a_ in GRAD:
    for b in BETAS:
        for t in TASKS:
            c = g(t, b, a_, 'small-dense')
            if c['mark'] != 'FAILS':
                oth.append((a_, t, b, ci_txt(c)))
print('gradient arms vs small-dense, cells that are not FAILS:', oth)
claim('sec4 gboth-sd digits10', '-0.1 [-0.9, +0.7] 4/10', ci_nums(g('digits10', 0.1, 'lora-gboth', 'small-dense')))

# section 5 costs text
cv = lambda t, b, a: M[(t, b, a)][0]['stored']
claim('sec5 control values', '970 1,994 745 1,641', [cv('digits10', 0.05, 'lora-ufill'), cv('digits10', 0.1, 'lora-ufill'),
                                                      cv('planted', 0.05, 'lora-ufill'), cv('planted', 0.1, 'lora-ufill')])
claim('sec5 u-beta values', '6 720 667 2,000 1,179', [6, cv('digits10', 0.05, 'lora-u-beta'), cv('planted', 0.05, 'lora-u-beta'),
                                                       cv('digits10', 0.1, 'lora-u-beta'), cv('planted', 0.1, 'lora-u-beta')])
ex = [sum(1 for r in M[('digits10', 0.05, a_)] if r['stored'] == r['budget']) for a_ in ('warm-proj', 'lora-galloc', 'lora-gboth', REF, 'warm-proj-bal', 'lora-gboth-nat')]
claim('sec5 seed bytes', '990 10/10 5/10 9/10 10/10 1/10 3,968 3,960 +0.2%',
      [990, ex[0], 10, ex[1], 10, ex[3], 10, ex[4], 10, ex[5], 10, 4 * 990 + 8, 4 * 990, 100 * 8 / 3960])
if ex[1] != ex[2]:
    mismatches.append(f'galloc/gboth exact-budget counts differ: {ex}')
ratios = [21120 / 990, 21120 / 2010, 17728 / 828, 17728 / 1674]
print('compute ratios LoRA / small-dense:', [round(x, 2) for x in ratios], '("about 10-21")')
claim('sec5 compute', '828-2,010 17,728 21,120', [828, 2010, 17728, 21120])
allf = fin
mw = {a_: np.mean([r['wall_s'] for r in allf if r['arm'] == a_]) for a_ in set(r['arm'] for r in allf)}
lk = ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj', 'warm-proj-bal', 'lora-gboth-nat']
claim('sec5 wall', '2.4-3.7 2.3 2.9 2.2', [min(mw[a_] for a_ in lk), max(mw[a_] for a_ in lk), mw['small-dense'], mw['small-dense-ext'], mw['small-dense-tot']])
tw = sum(r.get('wall_s', 0) for r in tune if r['steps'] == max(st for _, st in GRIDS[r['arm']]) or r['arm'].startswith('warm-proj'))
tw_rep = sum(r['wall_s'] for r in ftune + XT if r['steps'] == r['run_steps'])
fw_rep = sum(r['wall_s'] for r in ffin + ffresh + fext if r['kind'] in ('final', 'fresh'))
claim('sec5 hours', '1.0 0.28 0.22', [tw / 3600, tw_rep / 3600, fw_rep / 3600])

# section 6 divergences
dv, tot = Counter(), Counter()
for r in tune:
    if r['steps'] == max(st for _, st in GRIDS[r['arm']]) or r['arm'].startswith('warm-proj'):
        dv[(r['arm'], r['lr'])] += bool(r.get('diverged') or r.get('error'))
        tot[(r['arm'], r['lr'])] += 1
claim('sec6 tuning div', '0/54 8/18 15/18 10/18 1/18 11/18 14/18 12/36 18/36 27/36 22/36',
      [sum(dv[('small-dense', lr)] for lr in (0.01, 0.03, 0.1)), sum(tot[('small-dense', lr)] for lr in (0.01, 0.03, 0.1)),
       dv[('lora-u', 0.1)], tot[('lora-u', 0.1)], dv[('lora-u-beta', 0.1)], tot[('lora-u-beta', 0.1)],
       dv[('lora-galloc', 0.1)], tot[('lora-galloc', 0.1)], dv[('lora-ginit', 0.03)], tot[('lora-ginit', 0.03)],
       dv[('lora-ginit', 0.1)], tot[('lora-ginit', 0.1)], dv[('lora-gboth', 0.1)], tot[('lora-gboth', 0.1)]]
      + sum([[dv[('warm-proj', lr)], tot[('warm-proj', lr)]] for lr in (0.003, 0.01, 0.03, 0.1)], []))
z = sum(dv[(a_, lr)] for a_ in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth'] for lr in (0.003, 0.01))
z += sum(dv[(a_, 0.03)] for a_ in ['lora-u', 'lora-u-beta', 'lora-galloc', 'lora-gboth'])
claim('sec6 none 0.003/0.01, other lr 0.03 zero', '0', [z])
er = [r for r in tune if r.get('error')]
claim('sec6 errors', '16 8 8 102 400 800', [len(er), sum(1 for r in er if r['arm'] == 'warm-proj'), sum(1 for r in er if r['arm'] == 'warm-proj-bal'),
                                           sorted(set(r['seed'] for r in er))[0], 400, 800])
print('error rows (task, beta, arm, lr, steps, seed):', sorted(set((r['task'], r['beta'], r['arm'], r['lr'], r['steps'], r['seed']) for r in er)))
fnd = [r for r in fin if r['arm'] != REF]
claim('sec6 finals div', '19 660 17', [sum(1 for r in fnd if r.get('diverged')), len(fnd),
                                       sum(1 for r in fnd if r.get('diverged') and r['arm'] == 'warm-proj' and r['task'] == 'digits10')])
claim('sec6 repair', '11/18 15/18 47 288 28 420 0 120 0 180',
      [sum(1 for r in ftune if r['arm'] == 'lora-ufill' and r['lr'] == 0.1 and r['steps'] == 8000 and r.get('diverged')), 18,
       sum(1 for r in ftune if r['arm'] == 'lora-ginit-fill' and r['lr'] == 0.1 and r['steps'] == 8000 and r.get('diverged')), 18,
       sum(1 for r in ftune if r.get('diverged') or r.get('error')), len(ftune),
       sum(1 for r in XT if r.get('diverged') or r.get('error')), len(XT),
       sum(1 for r in ffin if r.get('diverged')), len(ffin), sum(1 for r in ffresh if r.get('diverged')), len(ffresh)])
assert not any(r.get('diverged') for r in ftune if r['lr'] != 0.1)
assert not any(r.get('diverged') for r in fext if r['kind'] == 'final') and not any(r.get('error') for r in ftune + ffin + ffresh + fext)

# section 7 text
claim('sec7 means', '0.912 0.879 0.840 0.934 0.893 0.905 0.916 0.879 0.804 0.925 0.886 0.877',
      [mean(T[(t, b, 'warm-proj-bal')]) for b in BETAS for t in TASKS] + [mean(T[(t, b, 'lora-gboth-nat')]) for b in BETAS for t in TASKS])
claim('sec7 bal vs wp global', '1.3', [-g('global', 0.1, 'warm-proj-bal', 'warm-proj')['mean']])
A8 = GRAD + ['warm-proj-bal', 'lora-gboth-nat']
pk8 = [best_grad(t, b, A8) for b in BETAS for t in TASKS]
claim('sec7 expl picks', '', [], pk8)
print('HC2-style picks with exploratory arms:', pk8, [g(t, b, best_grad(t, b, A8), 'small-dense')['mark'] for b in BETAS for t in TASKS])
same = sum(1 for t in TASKS for b in BETAS if PK[(t, b, 'small-dense-ext')][:2] == PK[(t, b, 'small-dense')][:2])
claim('sec7 sdext same', '3 6', [same, 6])
print('small-dense-ext picks:', {(t, b): PK[(t, b, 'small-dense-ext')][:2] for t in TASKS for b in BETAS},
      'small-dense picks:', {(t, b): PK[(t, b, 'small-dense')][:2] for t in TASKS for b in BETAS})
claim('sec7 sdext global 0.05', '16,000 +0.1 [-0.1, +0.3]', [PK[('global', 0.05, 'small-dense-ext')][1]] + ci_nums(g('global', 0.05, 'small-dense-ext', 'small-dense'))[:3])
claim('sec7 sdext planted', '0.003 16,000 +1.4 [+0.2, +2.8] +1.3 [+0.3, +2.4] -4.6 [-6.4, -2.9]',
      list(PK[('planted', 0.1, 'small-dense-ext')][:2]) + ci_nums(g('planted', 0.05, 'small-dense-ext', 'small-dense'))[:3]
      + ci_nums(g('planted', 0.1, 'small-dense-ext', 'small-dense'))[:3] + ci_nums(g('planted', 0.1, best_grad('planted', 0.1), 'small-dense-ext'))[:3])
assert PK[('planted', 0.05, 'small-dense-ext')][:2] == (0.003, 16000)
claim('sec7 sdtot widths', '10 14 14 16 19 19 0.932 0.918 0.921 0.948 0.911 0.904',
      [M[(t, b, 'small-dense-tot')][0]['width'] for b in BETAS for t in TASKS] + [mean(T[(t, b, 'small-dense-tot')]) for b in BETAS for t in TASKS])
claim('sec7 sdtot diffs', '-0.9 [-1.5, -0.2] -4.3 [-6.1, -2.8] +1.5 [+1.0, +2.1] +0.1 [-0.5, +0.8] -2.2 -5.6',
      sum([ci_nums(g(t, 0.1, best_grad(t, 0.1), 'small-dense-tot'))[:3] for t in TASKS], [])
      + ci_nums(g('digits10', 0.1, 'lora-gboth', 'small-dense-tot'))[:3]
      + [g('planted', 0.1, 'lora-gboth', 'small-dense-tot')['mean'], g('global', 0.1, 'lora-gboth', 'small-dense-tot')['mean']])
claim('sec7 fresh', '10-19 0.918 0.912 +0.6 [-0.1, +1.3] 7/10', [10, 19, mean(FW['warm-proj']), mean(FW['small-dense'])] + ci_nums(wpf))

# section 8
e6f = {}
for t, din, nout in [('digits10', 64, 10), ('planted', 20, 1)]:
    shapes = [(b_, a_) for a_, b_ in zip(dims(din, 64, nout)[:-1], dims(din, 64, nout)[1:])]
    e6f[t] = sum(max(1, round(0.1 * min(m, n))) * (m + n) for m, n in shapes)
e6fr = [json.loads(x) for x in open(os.path.join(RES, 'e6f_scratch.jsonl')) if x.strip()]
e6fb = {r['task']: r['budget'] for r in e6fr if 'budget' in r}
print('E6f budgets from its records:', e6fb, '; E6d formula gives', e6f)
claim('sec8 dev2', '3,914 3,304 18.5% 2,010 1,674 9.5% 9.4% 21,120',
      [e6fb['digits10'], e6fb['planted'], 100 * e6f['digits10'] / 21120, 2010, 1674, 100 * 2010 / 21120, 100 * 1674 / 17728, 21120])
print('E6f share planted:', round(100 * e6f['planted'] / 17728, 2))
ce = [json.loads(x) for x in open(os.path.join(ROOT, 'verify/E7c_r1/conf_extra.jsonl')) if x.strip()]
sdl = {r['seed']: r['test'] for r in ce if r['kind'] == 'sd_loragrid'}
claim('sec8 dev3 reviewer number', '-1.1 [-2.0, -0.1] 2/10', ci_nums(pdiff(T[('digits10', 0.1, 'lora-galloc')], sdl, FINAL)))
import csv
fc = list(csv.reader(open(os.path.join(ROOT, 'figures', 'e7c_fill_decomp.csv'))))
nfc = 0
for row in fc[1:]:
    kind, t, pair, what, n, mn, lo, hi, wins, mk = row
    a1, a2 = pair.split(' - ')
    if kind == 'seeds 0-9':
        c = D(t, 0.1, a1, a2)
    elif kind == 'seeds 10-19':
        c = pdiff(FZ[(t, a1)], FZ[(t, a2)], FRESH)
    else:
        c = pdiff(XF[(t, a1)], XF[(t, a2)], FINAL)
    nfc += 1
    if not (abs(float(mn) - c['mean']) < 1e-3 and abs(float(lo) - c['lo']) < 1e-3 and abs(float(hi) - c['hi']) < 1e-3
            and int(wins) == c['wins'] and mk == c['mark']):
        mismatches.append(f'figure csv row differs: {row} vs {c}')
print(f'figures/e7c_fill_decomp.csv rows checked: {nfc}')
print('conf_extra kinds:', Counter((r['kind'], r.get('arm'), r.get('task'), r.get('beta')) for r in ce))

# section 10.2 text: picks of the control arms (beta 0.1) and 10.4 text
claim('sec10.2 picks', '0.03 4000 0.9350 0.01 8000 0.8868 0.03 8000 0.8626 0.03 4000 0.9369 0.003 8000 0.8829 0.01 4000 0.8623',
      sum([list(PK[(t, 0.1, 'lora-ufill')]) for t in TASKS], []) + sum([list(PK[(t, 0.1, 'lora-ginit-fill')]) for t in TASKS], []))
claim('sec10.2 favour', '10/10', [min(sum(1 for r in M[(t, 0.1, 'lora-galloc')] if cv(t, 0.1, 'lora-ufill') >= r['stored']) for t in TASKS), 10])
claim('sec10.2 b0.05 fewer', '745 789', [cv('planted', 0.05, 'lora-ufill'), 789])
claim('sec10.3 fresh means',
      '0.943 0.937 0.942 0.949 0.943 0.942 0.873 0.893 0.878 0.896 0.888 0.895 0.828 0.863 0.828 0.858 0.865 0.854',
      [mean(FZ[(t, a_)]) for t in TASKS for a_ in A6])
claim('sec10.3 counts', '180 0 0', [len(ffresh), sum(1 for r in ffresh if r.get('diverged')), sum(1 for r in ffresh if r.get('error'))])
claim('sec10.4 gboth val', '0.8573 0.01 4000 0.8607 0.03 16000 2.2 0.847 0.869',
      [PK[('global', 0.1, 'lora-gboth')][2], 0.01, 4000, XP[('global', 'lora-gboth')][1][2], XP[('global', 'lora-gboth')][1][0],
       XP[('global', 'lora-gboth')][1][1], 100 * (mean(XF[('global', 'lora-gboth')]) - mean(T[('global', 0.1, 'lora-gboth')])),
       mean(T[('global', 0.1, 'lora-gboth')]), mean(XF[('global', 'lora-gboth')])])
xr = [pdiff(XF[(t, 'lora-galloc')], XF[(t, 'lora-ufill')], FINAL)['mean'] for t in ('planted', 'global')] + \
     [pdiff(XF[(t, 'lora-gboth')], XF[(t, 'lora-ginit-fill')], FINAL)['mean'] for t in ('planted', 'global')] + \
     [g(t, 0.1, 'lora-galloc', 'lora-ufill')['mean'] for t in TASKS] + [g(t, 0.1, 'lora-gboth', 'lora-ginit-fill')['mean'] for t in TASKS]
claim('sec10.4 ranks range', '-0.3 +0.6', [min(xr), max(xr)])
claim('sec10.4 robustness', '16,000 0.8891 0.8727 0.872 0.877 +1.6 [+0.4, +2.8] 0.003 8000',
      [XP[('planted', 'lora-u')][1][1], XP[('planted', 'lora-u')][1][2], XP[('planted', 'lora-u')][0][2], mean(XF[('planted', 'lora-u')]),
       mean(T[('planted', 0.1, 'lora-u')])] + ci_nums(pdiff(XF[('planted', 'lora-gboth')], XF[('planted', 'lora-u')], FINAL))[:3]
      + list(XP[('planted', 'lora-gboth')][1][:2]))

for where, text, exp, words in CL:
    if text or exp:
        cmp(f'claim {where}', text, exp)
    if words is not None:
        stats['words'] += len(words)
        print(f'  words {where}: {words}')
print('kf4 marks (galloc - ufill, beta 0.1):', kf4m)

# ------------------------------------------------------------------ report
print(f'\nbootstrap re-implementation identical to common.paired_ci: {N_BOOT_CHECKS[1]}/{N_BOOT_CHECKS[0]}')
print(f"tables parsed: {len(TABS)}; cells compared: {stats['cells']}; numbers compared: {stats['numbers']}; words: {stats['words']}")
print(f'MISMATCHES beyond rounding: {len(mismatches)}')
for m in mismatches:
    print('  -', m)
print('EXIT 0')
