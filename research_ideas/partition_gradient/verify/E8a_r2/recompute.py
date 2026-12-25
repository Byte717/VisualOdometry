"""Review E8a round 2: recompute every table and the checked text numbers of RESULT_E8a.md from the JSONL records.

Own loader, own marks, own table builders. Only common.paired_ci (the protocol's CI function) is imported.
Every RESULT table is parsed from the markdown; each cell is compared number by number with the value printed
in RESULT, within the rounding of the printed number (half a unit of its last printed digit), and the mark words
are compared exactly. Text numbers are checked one by one (the phrase must occur in RESULT and its numbers must
match my value).

Run from this folder:  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python recompute.py
Output: logs/recompute.log (stdout), recompute_out.json (counts and mismatches).
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402  (paired_ci only)

RESULT = os.path.join(ROOT, 'RESULT_E8a.md')
TASKS = ['digits10', 'planted', 'global']
FINAL = list(range(10))
TUNE = [100, 101, 102]
HID = [0, 1, 2, 3, 4]
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}
MARKS = ('WORKS', 'FAILS', 'UNCLEAR', 'HURTS')
ABBR = {'WORKS': 'W', 'FAILS': 'F', 'UNCLEAR': 'U', 'HURTS': 'H'}

N_CHECKED = 0
MISMATCH = []


def mark(ci):
    m, lo, hi = ci['mean'], ci['lo'], ci['hi']
    if m <= -0.5 and hi < 0:
        return 'HURTS'
    if m >= 0.5 and lo > 0:
        return 'WORKS'
    if hi < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


# ----------------------------------------------------------------------------- records

def jl(name):
    with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


STAGE = {'e8a_sgd_a': 'grid', 'e8a_sgd_b': 'grid', 'e8a_adam_a': 'grid', 'e8a_adamtune': 'tune',
         'e8a_r1_adamedge': 'edge'}
ROWS = {n: jl(n) for n in STAGE}
NET, COMP, ERR = {}, {}, []
for name, st in STAGE.items():
    for r in ROWS[name]:
        if r['kind'] == 'net':
            if 'error' in r:
                ERR.append((name, r))
                continue
            k = (st, r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'])
            assert k not in NET, k
            NET[k] = r
        else:
            k2 = r['rho'] if r['protocol'] == 'values' else r['beta']
            k = (st, r['opt'], r['task'], r['decay_id'], r['lr'], r['seed'], r['protocol'], r['arm'], k2)
            assert k not in COMP, k
            COMP[k] = r

CELLS = {}  # (opt, task) -> [(did, lam, aT, lr, target)] sorted by a_T descending
for (st, opt, task, did, lr, s), r in NET.items():
    if st == 'grid':
        CELLS.setdefault((opt, task), {})[did] = (r['lam'], r['a_T'], lr, r.get('a_T_target'))
for k in CELLS:
    CELLS[k] = sorted(((d, *v) for d, v in CELLS[k].items()), key=lambda x: -x[2])
EDGE_CELLS = {}
for (st, opt, task, did, lr, s), r in NET.items():
    if st == 'edge' and r.get('stage') == 'edge_grid':
        EDGE_CELLS.setdefault(task, {})[did] = (r['lam'], r['a_T'], lr)
for k in EDGE_CELLS:
    EDGE_CELLS[k] = sorted(((d, *v) for d, v in EDGE_CELLS[k].items()), key=lambda x: -x[2])


def glr(opt, task, stage='grid'):
    if stage == 'edge':
        return EDGE_CELLS[task][0][3]
    lrs = {c[3] for c in CELLS[(opt, task)]}
    assert len(lrs) == 1
    return lrs.pop()


def net(opt, task, did, s, stage='grid'):
    return NET.get((stage, opt, task, did, glr(opt, task, stage), s))


def okn(opt, task, did, s, stage='grid'):
    n = net(opt, task, did, s, stage)
    return n is not None and not n['diverged']


def acc(opt, task, did, s, arm, prot='values', k=0.1, field='test', stage='grid'):
    return COMP[(stage, opt, task, did, glr(opt, task, stage), s, prot, arm, k)][field]


def diffs(opt, task, did, a, b, prot='values', k=0.1, seeds=FINAL, stage='grid'):
    return [100 * (acc(opt, task, did, s, a, prot, k, stage=stage) - acc(opt, task, did, s, b, prot, k, stage=stage))
            for s in seeds if okn(opt, task, did, s, stage)]


def ci_of(*a, **kw):
    return C.paired_ci(diffs(*a, **kw))


def macc(opt, task, did, arm, prot='values', k=0.1, stage='grid'):
    return float(np.mean([acc(opt, task, did, s, arm, prot, k, stage=stage) for s in FINAL
                          if okn(opt, task, did, s, stage)]))


def dense(opt, task, did, stage='grid'):
    return float(np.mean([net(opt, task, did, s, stage)['test'] for s in FINAL if okn(opt, task, did, s, stage)]))


def lmean(opt, task, did, key, layers=HID, stage='grid'):
    v = [net(opt, task, did, s, stage)['layers'][l][key] for s in FINAL if okn(opt, task, did, s, stage)
         for l in layers]
    v = [x for x in v if x is not None]
    return float(np.mean(v))


def cmed(opt, task, did, layers=HID):
    cs, dev = [], []
    for s in FINAL:
        if okn(opt, task, did, s):
            n = net(opt, task, did, s)
            for l in layers:
                cs.append(n['c'][l])
                dev.append(abs(n['c'][l] - n['a_T']))
    return float(np.median(cs)), float(np.median(dev))


def collapsed(opt, task, did, s, stage='grid'):
    return net(opt, task, did, s, stage)['test'] < CHANCE[task] + 0.10


# ----------------------------------------------------------------------------- formatting of my cells (high precision)

def F(x, nd=6):
    return f'{x:+.{nd}f}'


def fci(ci):
    return f"{ci['mean']:+.6f} [{ci['lo']:+.6f}, {ci['hi']:+.6f}] {ci['wins']}/{ci['n']}"


def G(x):
    return f'{x:.8g}'


# ----------------------------------------------------------------------------- RESULT parsing and comparison

TEXT = open(RESULT).read()
LINES = TEXT.split('\n')


def cells(line):
    p = [c.strip() for c in line.strip().split('|')]
    return p[1:-1]


def tables():
    out, i = [], 0
    while i < len(LINES):
        if LINES[i].strip().startswith('|'):
            j = i
            blk = []
            while j < len(LINES) and LINES[j].strip().startswith('|'):
                blk.append(LINES[j])
                j += 1
            out.append((i + 1, cells(blk[0]), [cells(b) for b in blk[2:]]))
            i = j
        else:
            i += 1
    return out


TABLES = tables()


def find_table(hdr_sub, nth=0):
    hits = [t for t in TABLES if hdr_sub in ' | '.join(t[1])]
    return hits[nth]


ID_RE = re.compile(r'\b(?:wd|aT)\d[\d.]*(?:e-?\d+)?')
NUM_RE = re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')


def has_letters(g):
    return bool(re.search(r'[A-Za-z]', re.sub(r'\d[eE][-+]?\d', '', g)))


def clean(s):
    s = s.replace('**', '').replace('`', '')
    s = re.sub(r'\([^()]*\)', lambda m: '' if has_letters(m.group()) else m.group(), s)
    return s


def tol(tok):
    t = tok.lstrip('+-')
    mant, _, ex = t.partition('e') if 'e' in t else t.partition('E')
    dec = len(mant.split('.')[1]) if '.' in mant else 0
    scale = 10.0 ** int(ex) if ex else 1.0
    return 0.5 * 10.0 ** (-dec) * scale * (1 + 1e-6) + 1e-9 * scale


def parse(s, abbr=False):
    s = clean(s)
    ids = ID_RE.findall(s)
    s2 = ID_RE.sub(' ', s)
    if abbr:
        words = re.findall(r'(?<![A-Za-z])([WFUH])(?![A-Za-z])', s2)
    else:
        words = re.findall(r'\b(WORKS|FAILS|UNCLEAR|HURTS)\b', s2)
    s3 = re.sub(r'\b(WORKS|FAILS|UNCLEAR|HURTS)\b', ' ', s2)
    nums = [(float(m.group().replace(',', '')), tol(m.group().replace(',', '')), m.group()) for m in NUM_RE.finditer(s3)]
    return ids, words, nums


def cmp(where, theirs, mine, abbr=False):
    """Their printed cell vs my high-precision cell. Their numbers must match my first numbers in order."""
    global N_CHECKED
    ti, tw, tn = parse(theirs, abbr)
    mi, mw, mn = parse(mine, abbr)
    bad = []
    if ti != mi:
        bad.append(f'ids {ti} vs mine {mi}')
    if tw != mw:
        bad.append(f'marks {tw} vs mine {mw}')
    if len(tn) > len(mn):
        bad.append(f'{len(tn)} numbers vs mine {len(mn)}')
    for (tv, tt, tok), (mv, _, mtok) in zip(tn, mn):
        if abs(tv - mv) > tt:
            bad.append(f'{tok} vs mine {mtok}')
    N_CHECKED += len(tn) + len(tw)
    if bad:
        MISMATCH.append((where, theirs, mine, bad))
        print(f'  MISMATCH {where}: RESULT "{theirs}" | mine "{mine}" | {bad}')
    return not bad


def cmp_table(name, hdr_sub, keyfn, mine_rows, skip_cols=(), nth=0, abbr_cols=()):
    """mine_rows: dict key -> list of my cells (same length as the RESULT row)."""
    ln, hdr, rows = find_table(hdr_sub, nth)
    n_ok = n = 0
    seen = set()
    for row in rows:
        k = keyfn(row)
        if k not in mine_rows:
            MISMATCH.append((name, str(row), 'no row of mine', ['missing key ' + str(k)]))
            print(f'  MISMATCH {name}: no row of mine for key {k}')
            continue
        seen.add(k)
        mr = mine_rows[k]
        good = True
        for j, (tc, mc) in enumerate(zip(row, mr)):
            if j in skip_cols or mc is None:
                continue
            good &= cmp(f'{name} line~{ln} row {k} col {hdr[j]}', tc, mc, abbr=j in abbr_cols)
        n += 1
        n_ok += good
    missing = [k for k in mine_rows if k not in seen]
    print(f'[{name}] RESULT line {ln}: rows compared {n}, rows matching {n_ok}' +
          (f'; my rows absent from RESULT: {missing}' if missing else ''))
    return n, n_ok


def text_has(phrase):
    if phrase not in TEXT and phrase not in TEXT.replace('\n', ' '):
        # allow line wrapping: compare with whitespace collapsed
        t = re.sub(r'\s+', ' ', TEXT)
        if re.sub(r'\s+', ' ', phrase) not in t:
            return False
    return True


def tcheck(phrase, mine, abbr=False):
    """The phrase must occur in RESULT (whitespace-insensitive); its numbers must match my values."""
    global N_CHECKED
    if not text_has(phrase):
        MISMATCH.append(('text', phrase, mine, ['phrase not found in RESULT']))
        print(f'  TEXT NOT FOUND: "{phrase}"')
        return False
    return cmp(f'text "{phrase[:60]}"', phrase, mine, abbr)


def section(t):
    print('\n' + '=' * 110 + '\n' + t + '\n' + '=' * 110)


# ----------------------------------------------------------------------------- section 1: records

def sec1():
    section('Section 1: record counts, nets, errors, identities')
    counts = {n: len(ROWS[n]) for n in STAGE}
    for n in ('e8a_selftest', 'e8a_check1', 'e8a_grid', 'e8a_r1_proj'):
        counts[n] = len(jl(n))
    print('rows per file:', counts)
    want = {'e8a_selftest': 7, 'e8a_check1': 102, 'e8a_grid': 63, 'e8a_sgd_a': 3978, 'e8a_adamtune': 459,
            'e8a_adam_a': 2652, 'e8a_sgd_b': 1989, 'e8a_r1_adamedge': 1819, 'e8a_r1_proj': 270}
    for k, v in want.items():
        cmp(f'rows {k}', str(v), str(counts[k]))
    orig = [k for k in NET if k[0] in ('grid', 'tune')]
    compo = [k for k in COMP if k[0] in ('grid', 'tune')]
    nsgd = sum(1 for k in orig if k[1] == 'sgd')
    ntune = sum(1 for k in orig if k[0] == 'tune')
    nadam = sum(1 for k in orig if k[0] == 'grid' and k[1] == 'adamw')
    print(f'original nets {len(orig)} (sgd {nsgd}, adam lr-tune {ntune}, adam grid {nadam}); comp rows {len(compo)}; '
          f'errors {len(ERR)}')
    cmp('534 nets', '534', str(len(orig)))
    cmp('8544 comp rows', '8544', str(len(compo)))
    cmp('net split 351/27/156', '351 27 156', f'{nsgd} {ntune} {nadam}')
    codes = {}
    for n in STAGE:
        codes[n] = sorted({r['code'] for r in ROWS[n]})
    for n in ('e8a_selftest', 'e8a_check1', 'e8a_grid', 'e8a_r1_proj'):
        codes[n] = sorted({r['code'] for r in jl(n)})
    print('code identities per file:', codes)
    cur = C.code_identity(*[os.path.join(ROOT, 'code', f) for f in ('e8a_run.py', 'common.py', 'e6c_kfac.py',
                                                                       'e6d_alloc.py', 'e7a_sweep.py', 'e7b_lib.py')])
    cur_r1 = C.code_identity(*[os.path.join(ROOT, 'code', f) for f in ('e8a_run.py', 'common.py', 'e6c_kfac.py',
                                                                          'e6d_alloc.py', 'e7a_sweep.py', 'e7b_lib.py',
                                                                          'e8a_r1_run.py')])
    an = C.code_identity(os.path.join(ROOT, 'code', 'e8a_analyze.py'))
    an1 = C.code_identity(os.path.join(ROOT, 'code', 'e8a_r1_analyze.py'))
    print(f'current run identity {cur}; with e8a_r1_run.py {cur_r1}; e8a_analyze.py {an}; e8a_r1_analyze.py {an1}')
    for n in ('e8a_selftest', 'e8a_check1', 'e8a_grid', 'e8a_sgd_a', 'e8a_sgd_b', 'e8a_adam_a', 'e8a_adamtune'):
        cmp(f'code identity {n}', 'b4b6731d1ee23902 ok', ' '.join(codes[n]) + ' ok' if codes[n] == [cur] else 'DIFF')
    for n in ('e8a_r1_adamedge', 'e8a_r1_proj'):
        cmp(f'code identity {n}', 'e4d3e4a5bd824b92 ok', ' '.join(codes[n]) + ' ok' if codes[n] == [cur_r1] else 'DIFF')
    print('analysis identities as in RESULT (b6fa401744fab1ee, 9b1a75958caed10e):',
          an == 'b6fa401744fab1ee', an1 == '9b1a75958caed10e')
    # tuning rows carry no test
    for name in ('e8a_sgd_a', 'e8a_sgd_b', 'e8a_adam_a', 'e8a_adamtune', 'e8a_r1_adamedge'):
        tr = [r for r in ROWS[name] if r.get('seed') in TUNE]
        withtest = [r for r in tr if any(k.startswith('test') and k != 'test_removed' for k in r)]
        print(f'{name}: tuning-seed rows {len(tr)}, rows with a test field {len(withtest)}, all test_removed '
              f'{all(r.get("test_removed") for r in tr)}')
        cmp(f'{name} tuning rows w/o test', '0', str(len(withtest)))


# ----------------------------------------------------------------------------- section 2: checks and grids

def sec2():
    section('Section 2: built-in checks and decay grids')
    rows = jl('e8a_check1')
    mine = {}

    def put(key, sel, field):
        e = [r[field] for r in sel]
        mine[key] = [None, None, str(len(e)), G(max(e)), f'{sum(x < 1e-5 for x in e)}/{len(e)}']

    sg32 = [r for r in rows if r['opt'] == 'sgd' and r['dtype'] == 'float32']
    put(('SGD, float64', 'recurrence'), [r for r in rows if r['opt'] == 'sgd' and r['dtype'] == 'float64'],
        'max_rel_err')
    put(('SGD, float32', 'recurrence'), sg32, 'max_rel_err')
    put(("SGD, float32, E7a's decays 1e-3 and 1e-2 only", 'recurrence'),
        [r for r in sg32 if r['decay_id'] in ('wd0.001', 'wd0.01')], 'max_rel_err')
    ad64 = [r for r in rows if r['opt'] == 'adamw' and r['dtype'] == 'float64']
    ad32 = [r for r in rows if r['opt'] == 'adamw' and r['dtype'] == 'float32']
    put(('AdamW, float64', 'SPEC (1 - eta lambda)^T'), ad64, 'max_rel_err_spec')
    put(('AdamW, float32', 'SPEC (1 - eta lambda)^T'), ad32, 'max_rel_err_spec')
    put(('AdamW, float32', 'fl32(1 - eta lambda)^T'), ad32, 'max_rel_err_f32')
    cmp_table('check 1', 'optimiser, precision', lambda r: (r[0], r[1]), mine, skip_cols=(0, 1))
    bad = [(r['task'], r['decay_id'], r['a_T'], r['max_rel_err']) for r in sg32 if r['max_rel_err'] >= 1e-5]
    print('SGD float32 misses:', bad)
    tcheck('digits10 and planted: 1.33e-5, where a_T = 6.0e-18',
           f"digits10 and planted: {G(max(b[3] for b in bad if b[0] != 'global'))}, where a_T = "
           f"{G(bad[0][2])}")
    gb = [b for b in bad if b[0] == 'global'][0]
    tcheck('global: 98.4, where a_T = 4.5e-46', f'global: {G(gb[3])}, where a_T = {G(gb[2])}')
    print('bias max after pure decay:', max(max(r['bias_absmax']) for r in rows))
    cmp('bias stays 0', '0.0', str(max(max(r['bias_absmax']) for r in rows)))
    rel = max(abs(r['a_T_f32'] - r['a_T_spec']) / r['a_T_spec'] for r in ad32)
    tcheck('they differ by at most 1.1e-4 relative', f'they differ by at most {G(rel)} relative')

    # check 2: join with E7a
    e7 = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'results', 'e7a_runs_*.jsonl'))):
        e7 += [json.loads(l) for l in open(p) if l.strip()]
    n7 = {(r['task'], r['cfg'], r['seed']): r for r in e7 if r['kind'] == 'net' and 'error' not in r}
    c7 = {(r['task'], r['cfg'], r['seed'], r['rho'], r['arm']): r for r in e7
          if r['kind'] == 'comp' and r['alloc'] == 'greedy' and not r['explore']}
    cfg = {'wd0': 'recipe', 'wd0.001': 'wd0.001', 'wd0.01': 'wd0.01', 'wd0.03': 'wd0.03'}
    cnt = {}

    def tick(k, ok):
        a, b = cnt.get(k, (0, 0))
        cnt[k] = (a + bool(ok), b + 1)
    for task in TASKS:
        for did, cf in cfg.items():
            for s in FINAL:
                n = net('sgd', task, did, s)
                r7 = n7[(task, cf, s)]
                tick('dense test', n['test'] == r7['test'])
                tick('dense val', n['val'] == r7['val'])
                for arm, a7 in (('kfac-W', 'kfac-W'), ('seed', 'seed+kfac-dW')):
                    for rho in (0.05, 0.1, 0.2):
                        a = COMP[('grid', 'sgd', task, did, n['lr'], s, 'values', arm, rho)]
                        b = c7[(task, cf, s, rho, a7)]
                        tick(f'{arm} {rho} test', a['test'] == b['test'])
                        tick(f'{arm} {rho} ranks', a['ranks'] == b['ranks'])
                        tick(f'{arm} {rho} val', a['val'] == b['val'])
    print('check 2 (my join):', cnt)
    mine = {('dense test accuracy (required)',): [None, '{}/{}'.format(*cnt['dense test'])],
            ('`kfac-W` greedy rho 0.1 test (required)',): [None, '{}/{}'.format(*cnt['kfac-W 0.1 test'])],
            ('`seed` greedy rho 0.1 test (required)',): [None, '{}/{}'.format(*cnt['seed 0.1 test'])]}
    further = [k for k in cnt if k not in ('dense test', 'kfac-W 0.1 test', 'seed 0.1 test')]
    allf = all(cnt[k][0] == cnt[k][1] == 120 for k in further)
    print(f'further items {len(further)} (RESULT groups ranks+val as one item: 1 dense val + 4 test + 6 ranks/val '
          f'= 11), all 120/120: {allf}')
    mine[('dense val; both arms at rho 0.05 and 0.2 (test); ranks and val at all three rho',)] = \
        [None, '120/120 in each of 11 further items' if allf else 'NOT ALL']
    cmp_table('check 2', '| equal', lambda r: (r[0],), mine, skip_cols=(0,))

    # check 3
    tot = eq = 0
    for k, r in COMP.items():
        st, opt, task, did, lr, s, prot, arm, k2 = k
        if st != 'grid' or arm != 'seedA' or not ((opt == 'sgd' and did == 'wd0') or (opt == 'adamw' and did == 'aT1')):
            continue
        o = COMP[(st, opt, task, did, lr, s, prot, 'seed', k2)]
        tot += 1
        eq += r['ranks'] == o['ranks'] and r['val'] == o['val'] and r.get('test') == o.get('test')
    tcheck('equal in 312/312 rows', f'equal in {eq}/{tot} rows')
    # extra E7b
    e7b = {(r['task'], r['seed']): r for r in jl('e7b_posthoc_final') if r['kind'] == 'posthoc'
           and r['arm'] == 'seed+kfac-dW-q8' and r['beta'] == 0.05}
    a = sum(acc('sgd', t, 'wd0', s, 'seed', 'bytes_int8', 0.05) == e7b[(t, s)]['test'] and
            COMP[('grid', 'sgd', t, 'wd0', glr('sgd', t), s, 'bytes_int8', 'seed', 0.05)]['ranks'] == e7b[(t, s)]['ranks']
            and COMP[('grid', 'sgd', t, 'wd0', glr('sgd', t), s, 'bytes_int8', 'seed', 0.05)]['bytes'] == e7b[(t, s)]['bytes']
            for t in TASKS for s in FINAL)
    tcheck("rows (test, ranks, bytes) in 30/30 nets", f'rows (test, ranks, bytes) in {a}/30 nets')

    # grids
    for nth, task in ((0, 'digits10'), (1, 'global')):
        mine = {}
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            mine[(did,)] = [None, G(lam), G(aT)]
        cmp_table(f'SGD grid {task}', 'decay id | lambda | a_T', lambda r: (r[0],), mine, skip_cols=(0,), nth=nth)
    same = [(c1[0], c1[1], c2[1], c1[2] == c2[2]) for c1, c2 in zip(CELLS[('sgd', 'digits10')], CELLS[('sgd', 'planted')])]
    print('planted grid equals digits10 grid:', all(c[1] == c[2] and c[3] for c in same))
    cmp('planted grid = digits10 grid', '1', str(int(all(c[1] == c[2] and c[3] for c in same))))
    # AdamW lr pick
    mine = {}
    for task in TASKS:
        v = {lr: np.mean([NET[('tune', 'adamw', task, 'aT1', lr, s)]['val'] for s in TUNE]) for lr in (3e-4, 1e-3, 3e-3)}
        best = max(v, key=lambda x: (v[x], -x))
        mine[(task,)] = [None, ' / '.join(f'{v[x]:.6f}' for x in (3e-4, 1e-3, 3e-3)), f'{best:g}']
        cmp(f'adam picked lr = grid lr {task}', G(best), G(glr('adamw', task)))
    cmp_table('AdamW lr pick', 'mean val at 3e-4', lambda r: (r[0],), mine, skip_cols=(0,))
    mine = {}
    for task in TASKS:
        cs = [c for c in CELLS[('adamw', task)] if c[0] != 'aT1']
        mine[(task,)] = [None, ' / '.join(G(c[1]) for c in cs), ' / '.join(G(c[2]) for c in cs)]
    cmp_table('AdamW lambda', 'task | lambda | a_T', lambda r: (r[0],), mine, skip_cols=(0,), nth=0)


# ----------------------------------------------------------------------------- section 3

def sec3():
    section('Section 3: HE1-HE5')
    # HE1
    mine = {}
    he1 = {}
    for task in TASKS:
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            ci = ci_of('sgd', task, did, 'seedA', 'kfac-W')
            he1[(task, did)] = (ci, tg if tg is not None else aT)
            mine[(task, did)] = [None, None, G(aT), F(dense('sgd', task, did)), F(macc('sgd', task, did, 'seedA')),
                                 F(macc('sgd', task, did, 'kfac-W')), fci(ci), mark(ci)]
    cmp_table('HE1', 'Adv_A mean [CI]', lambda r: (r[0], r[1]), mine, skip_cols=(0, 1))
    for task in TASKS:
        cs = {d: v for (t, d), v in he1.items() if t == task}
        hurts = [d for d, v in cs.items() if mark(v[0]) == 'HURTS']
        sup = not hurts
        if task == 'digits10':
            need = [d for d, v in cs.items() if v[1] >= 0.3]
            needx = [d for d, v in cs.items() if net('sgd', task, d, 0)['a_T'] >= 0.3]
            print('digits10 (b) cells nominal', need, 'literal', needx)
            sup &= all(mark(cs[d][0]) == 'WORKS' for d in need)
        print(f'HE1 {task}: HURTS {hurts} -> {"supported" if sup else "not supported"}')
        cmp(f'HE1 verdict {task}', 'WORKS', 'WORKS' if sup else 'FAILS')
    near = {f'{t} {d}': v[0]['mean'] for (t, d), v in he1.items() if v[0]['mean'] < 0 and v[0]['hi'] < 0}
    print('negative mean with CI upper < 0:', near)
    tcheck('planted wd0.001: -0.143;', f"planted wd0.001: {near['planted wd0.001']:+.6f};")
    tcheck('global aT0.9: -0.437;', f"global aT0.9: {near['global aT0.9']:+.6f};")
    tcheck('global aT0.7: -0.214;', f"global aT0.7: {near['global aT0.7']:+.6f};")
    tcheck('global aT0.5: -0.139.', f"global aT0.5: {near['global aT0.5']:+.6f}.")
    cmp('number of near cells', '4', str(len(near)))
    te = rk = n = 0
    for task in TASKS:
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            if aT < 1e-3:
                for s in FINAL:
                    a = COMP[('grid', 'sgd', task, did, lr, s, 'values', 'seedA', 0.1)]
                    b = COMP[('grid', 'sgd', task, did, lr, s, 'values', 'kfac-W', 0.1)]
                    n += 1
                    te += a['test'] == b['test']
                    rk += a['ranks'] == b['ranks']
    tcheck('identical test accuracy in 60/60 nets, with identical ranks in 56/60',
           f'identical test accuracy in {te}/{n} nets, with identical ranks in {rk}/{n}')
    tcheck("`seed` 0.527, `seedA` 0.952", f"`seed` {macc('sgd', 'digits10', 'wd0.03', 'seed'):.6f}, `seedA` "
           f"{macc('sgd', 'digits10', 'wd0.03', 'seedA'):.6f}")

    # HE2
    rows = {}
    for i, (did, lam, aT, lr, tg) in enumerate(CELLS[('sgd', 'digits10')]):
        aTg = net('sgd', 'global', did, 0)['a_T']
        cellsm = [None, f'{G(aT)} / {G(aTg)}']
        for task in TASKS:
            ci = ci_of('sgd', task, did, 'seedA', 'seed')
            cellsm.append(f'{fci(ci)} {mark(ci)}')
        rows[(did,)] = cellsm
    cmp_table('HE2', 'a_T (digits10, planted / global)', lambda r: (r[0],), rows, skip_cols=(0,))
    for task in TASKS:
        notw = []
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            nom = tg if tg is not None else aT
            if nom <= 0.7:
                m = mark(ci_of('sgd', task, did, 'seedA', 'seed'))
                if m != 'WORKS':
                    notw.append((did, m))
        print(f'HE2 {task}: cells a_T <= 0.7 not WORKS: {notw}')
        want = {'digits10': "[('aT0.7', 'HURTS'), ('aT0.5', 'HURTS'), ('wd0.001', 'UNCLEAR')]",
                'planted': '[]', 'global': "[('aT0.7', 'FAILS'), ('aT0.5', 'UNCLEAR'), ('wd0.03', 'FAILS')]"}
        cmp(f'HE2 failing cells {task}', '1', '1' if str(notw) == want[task] else '0')
    tcheck('- digits10 at aT0.7: 0.894 / 0.938;', f"- digits10 at aT0.7: {macc('sgd', 'digits10', 'aT0.7', 'seedA'):.6f}"
           f" / {macc('sgd', 'digits10', 'aT0.7', 'seed'):.6f};")
    tcheck('- digits10 at aT0.5: 0.881 / 0.926.', f"- digits10 at aT0.5: {macc('sgd', 'digits10', 'aT0.5', 'seedA'):.6f}"
           f" / {macc('sgd', 'digits10', 'aT0.5', 'seed'):.6f}.")
    # N1
    for task, did, n_col in (('planted', 'wd0.03', 4), ('global', 'wd0.01', 2)):
        col = [s for s in FINAL if collapsed('sgd', task, did, s)]
        cmp(f'collapsed count {task} {did}', str(n_col), str(len(col)))
        d = diffs('sgd', task, did, 'seedA', 'seed', seeds=[s for s in FINAL if s not in col])
        ci = C.paired_ci(d)
        print(f'HE2 {task} {did} without collapsed {col}: {fci(ci)} {mark(ci)}')
        if task == 'planted':
            tcheck('that cell is +2.2 [-0.5, +5.0] 3/6, UNCLEAR', f'that cell is {fci(ci)}, {mark(ci)}')
            d7 = diffs('sgd', task, did, 'seedA', 'seed', seeds=[7])[0]
            tcheck('One collapsed net (seed 7) contributes +9.8', f'One collapsed net (seed 7) contributes {d7:+.6f}')
        else:
            tcheck('stays WORKS without its 2 collapsed nets: +4.7 [+1.1, +10.1] 6/8',
                   f'stays {mark(ci)} without its {len(col)} collapsed nets: {fci(ci)}')
    # HE3
    rows = {}
    pooled = {}
    fails = 0
    for i, (did, lam, aT, lr, tg) in enumerate(CELLS[('sgd', 'digits10')]):
        cellsm = [None]
        for task in TASKS:
            mc, md = cmed('sgd', task, did)
            fails += md > 0.1
            cellsm.append(f'{mc:.6f} / {md:.6f}')
            for s in FINAL:
                if okn('sgd', task, did, s):
                    n_ = net('sgd', task, did, s)
                    pooled.setdefault(did, []).extend(abs(n_['c'][l] - n_['a_T']) for l in HID)
        rows[(did,)] = cellsm
    cmp_table('HE3', 'median c_l / median abs', lambda r: (r[0].split()[0],), rows, skip_cols=(0,))
    tcheck('The median exceeds 0.1 in 26 of 27 cells', f'The median exceeds 0.1 in {fails} of 27 cells')
    pm = [float(np.median(v)) for v in pooled.values()]
    tcheck('the median is 0.41 to 0.94', f'the median is {min(pm):.6f} to {max(pm):.6f}')
    devs = [cmed('sgd', t, d)[1] for t in TASKS for d, *_ in CELLS[('sgd', t)] if not (t == 'global' and d == 'wd0.03')]
    tcheck('|c_l - a_T| is 0.31 to 1.27 in every SGD cell', f'|c_l - a_T| is {min(devs):.6f} to {max(devs):.6f} in every SGD cell')
    tcheck('The median c_l at decay 0 is 1.31 (digits10), 1.41 (planted) and 2.24 (global)',
           'The median c_l at decay 0 is ' + ', '.join(f'{cmed("sgd", t, "wd0")[0]:.6f}' for t in TASKS))
    tcheck('median c_l 1.07 at aT0.7, 0.99 at aT0.5', f"median c_l {cmed('sgd', 'digits10', 'aT0.7')[0]:.6f} at aT0.7, "
           f"{cmed('sgd', 'digits10', 'aT0.5')[0]:.6f} at aT0.5")
    tcheck('a_T 6e-18 and median c_l 1.017', f"a_T {net('sgd', 'digits10', 'wd0.03', 0)['a_T']:.6g} and median c_l "
           f"{cmed('sgd', 'digits10', 'wd0.03')[0]:.6f}")
    for name, layers in (('1-4', [1, 2, 3, 4]), ('0-5', list(range(6)))):
        ok = sum(cmed('sgd', t, d, layers)[1] <= 0.1 for t in TASKS for d, *_ in CELLS[('sgd', t)])
        print(f'HE3 with layers {name}: {ok}/27 cells pass')
        cmp(f'HE3 layers {name}', '1', str(ok))
    # seedC - seedA
    sc = {}
    for task in TASKS:
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            ci = ci_of('sgd', task, did, 'seedC', 'seedA')
            sc[(task, did)] = (ci['mean'], mark(ci), tg if tg is not None else aT)
    d10w = [v[0] for (t, d), v in sc.items() if t == 'digits10' and v[2] >= 0.3]
    print('seedC - seedA:', {k: (round(v[0], 2), v[1]) for k, v in sc.items()})
    tcheck('digits10: WORKS at a_T >= 0.3 (+1.9 to +5.6)', f'digits10: WORKS at a_T >= 0.3 ({min(d10w):+.6f} to {max(d10w):+.6f})')
    cmp('seedC d10 marks a_T>=0.3 all WORKS', 'WORKS', 'WORKS' if all(v[1] == 'WORKS' for (t, d), v in sc.items()
                                                                     if t == 'digits10' and v[2] >= 0.3) else 'FAILS')
    cmp('seedC d10 aT0.1/aT0.03 UNCLEAR', 'UNCLEAR UNCLEAR', f"{sc[('digits10', 'aT0.1')][1]} {sc[('digits10', 'aT0.03')][1]}")
    tcheck('HURTS at wd0.01 (-15.8) and wd0.03 (-41.6)', f"HURTS at wd0.01 ({sc[('digits10', 'wd0.01')][0]:+.6f}) and "
           f"wd0.03 ({sc[('digits10', 'wd0.03')][0]:+.6f})" if sc[('digits10', 'wd0.01')][1] == 'HURTS' ==
           sc[('digits10', 'wd0.03')][1] else 'x')
    pl = [v for (t, d), v in sc.items() if t == 'planted']
    tcheck('planted: HURTS in all 9 cells (-3.7 to -11.1)', f'planted: HURTS in all {sum(v[1] == "HURTS" for v in pl)} cells '
           f'({max(v[0] for v in pl):+.6f} to {min(v[0] for v in pl):+.6f})')
    gl = [v for (t, d), v in sc.items() if t == 'global' and d != 'wd0.03']
    tcheck('global: HURTS in 8 cells (-6.0 to -14.4)', f'global: HURTS in {sum(v[1] == "HURTS" for v in gl)} cells '
           f'({max(v[0] for v in gl):+.6f} to {min(v[0] for v in gl):+.6f})')
    cmp('seedC global wd0.03', 'FAILS', sc[('global', 'wd0.03')][1])

    # HE4
    order = {'kfac-W': 0, 'seed': 1, 'seedA': 2}

    def pick(task, tune=TUNE):
        cand = []
        for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
            for arm in order:
                v = [acc('sgd', task, did, s, arm, field='val') for s in tune if okn('sgd', task, did, s)]
                if len(v) == len(tune):
                    cand.append((-float(np.mean(v)), lam, order[arm], did, arm, float(np.mean(v))))
        cand.sort()
        return cand
    ln, hdr, trows = find_table('pick (val)')
    for row in trows:
        task = row[0]
        cand = pick(task)
        did, arm, v = cand[0][3], cand[0][4], cand[0][5]
        tie = [c for c in cand if c[5] == v]
        dv = [c for c in cand if c[3] == 'wd0' and c[4] == 'seed'][0][5]
        d = [100 * (acc('sgd', task, did, s, arm) - acc('sgd', task, 'wd0', s, 'seed')) for s in FINAL
             if okn('sgd', task, did, s)]
        ci = C.paired_ci(d)
        tp = macc('sgd', task, did, arm)
        tdft = macc('sgd', task, 'wd0', 'seed')
        print(f'HE4 {task}: pick ({did}, {arm}) val {v:.6f}; ties {[(c[3], c[4]) for c in tie]}; default val {dv:.6f}; '
              f'test {tp:.6f} / {tdft:.6f}; {fci(ci)} {mark(ci)}')
        cmp(f'HE4 {task} pick ids', row[1].split(')')[0].replace('`', '').replace('(', '').replace(' ', ''),
            f'{did},{arm}')
        cmp(f'HE4 {task} pick val', clean(row[1]).split(')')[-1].split(';')[0] if ';' in row[1] else row[1].split(')')[-1],
            f'{v:.6f}')
        cmp(f'HE4 {task} default val', row[2], f'{dv:.6f}')
        cmp(f'HE4 {task} test pick/default', row[3], f'{tp:.6f} / {tdft:.6f}')
        cmp(f'HE4 {task} diff', row[4], fci(ci))
        cmp(f'HE4 {task} mark', row[5], mark(ci))
        for drop in TUNE:
            c2 = pick(task, [s for s in TUNE if s != drop])
            print(f'   without tuning seed {drop}: ({c2[0][3]}, {c2[0][4]}) {c2[0][5]:.6f}')
            if drop == 100 and task in ('digits10', 'global'):
                want = {'digits10': ('wd0.01', 'kfac-W', 0.9596), 'global': ('wd0', 'kfac-W', 0.9058)}[task]
                cmp(f'HE4 drop100 {task}', f'{want[2]:.4f} 1', f'{c2[0][5]:.6f} ' +
                    ('1' if (c2[0][3], c2[0][4]) == want[:2] else '0'))
            if task == 'planted':
                cmp(f'HE4 planted drop {drop}', 'wd0 seed', f'{c2[0][3]} {c2[0][4]}')
        if task == 'digits10':
            cmp('HE4 d10 tie with seedA', '2', str(len(tie)))
    # HE5
    rows = {}
    he5 = {}
    for task in TASKS:
        x = diffs('sgd', task, 'wd0', 'seed', 'kfac-W')
        y = diffs('adamw', task, 'aT1', 'seed', 'kfac-W')
        d = [a - b for a, b in zip(x, y)]
        ci = C.paired_ci(d)
        he5[task] = ci
        rows[(task,)] = [None, f"{dense('sgd', task, 'wd0'):.6f} / {dense('adamw', task, 'aT1'):.6f}",
                         F(np.mean(x)), F(np.mean(y)), fci(ci), mark(ci)]
    cmp_table('HE5', 'Adv_SGD - Adv_Adam | mark', lambda r: (r[0],), rows, skip_cols=(0,))
    rows = {}
    er = {}
    for task in TASKS:
        for opt, did, lab in (('sgd', 'wd0', 'SGD'), ('adamw', 'aT1', 'Adam')):
            v = {}
            for key in ('rerank_dW', 'rerank_kdW', 'rerank_W', 'rerank_kW'):
                v[key] = (lmean(opt, task, did, key), lmean(opt, task, did, key, list(range(6))))
            er[(task, lab)] = v
            Q = np.mean([net(opt, task, did, s)['R'] for s in FINAL if okn(opt, task, did, s)])
            rows[(task, lab)] = [None, None] + [f'{v[k][0]:.6f} [{v[k][1]:.6f}]' for k in
                                                ('rerank_dW', 'rerank_kdW', 'rerank_W', 'rerank_kW')] + [G(Q)]
    cmp_table('HE5 erank', 'Delta W plain | Delta W whitened', lambda r: (r[0], r[1]), rows, skip_cols=(0, 1))
    tcheck('0.232 vs 0.198, 0.329 vs 0.294 and 0.426 vs 0.314',
           ', '.join(f"{er[(t, 'Adam')]['rerank_dW'][0]:.6f} vs {er[(t, 'SGD')]['rerank_dW'][0]:.6f}" for t in TASKS))
    w = [abs(er[(t, 'Adam')]['rerank_kdW'][0] - er[(t, 'SGD')]['rerank_kdW'][0]) for t in TASKS]
    print('whitened dW differences SGD vs Adam:', w)
    cmp('within 0.004 on digits10', '1', '1' if w[0] <= 0.004 else '0')
    cmp('within 0.025 on others', '1', '1' if max(w[1:]) <= 0.025 else '0')
    return he5


# ----------------------------------------------------------------------------- section 4

def sec4():
    section('Section 4: secondary tables')
    rows = {}
    for task in TASKS:
        for did, lam, aT, lr, tg in CELLS[('adamw', task)]:
            a = ci_of('adamw', task, did, 'seedA', 'kfac-W')
            b = ci_of('adamw', task, did, 'seedA', 'seed')
            c = ci_of('adamw', task, did, 'seed', 'kfac-W')
            md = cmed('adamw', task, did)[1]
            rows[(task, did)] = [None, f'({G(aT)})', F(dense('adamw', task, did)), f'{fci(a)} {mark(a)}',
                                 f'{fci(b)} {mark(b)}', f'{fci(c)} {mark(c)}', F(md)]
    ln, hdr, trows = find_table('decay (a_T) | dense')
    for row in trows:
        k = (row[0], row[1].split()[0])
        mr = rows[k]
        for j in range(2, 7):
            cmp(f'4.1 {k} {hdr[j]}', row[j], mr[j])
        m = re.search(r'\(([\d.e-]+)\)', row[1])
        if m:
            cmp(f'4.1 {k} a_T', m.group(1), mr[1].strip('()'))
    print(f'[4.1 AdamW] RESULT line {ln}: rows {len(trows)}')
    # verdict readings under AdamW
    for task in TASKS:
        h1 = [d for d, *_ in CELLS[('adamw', task)] if mark(ci_of('adamw', task, d, 'seedA', 'kfac-W')) == 'HURTS']
        h2 = [d for d, lam, aT, lr, tg in CELLS[('adamw', task)] if tg <= 0.7 and
              mark(ci_of('adamw', task, d, 'seedA', 'seed')) != 'WORKS']
        h3 = sum(cmed('adamw', task, d)[1] > 0.1 for d, *_ in CELLS[('adamw', task)])
        print(f'AdamW {task}: HE1 HURTS {h1}; HE2 not WORKS {h2}; HE3 cells > 0.1: {h3}/4')
    tcheck('planted at a_T 0.3 scores 0.667 against `seedA` 0.907',
           f"planted at a_T 0.3 scores {macc('adamw', 'planted', 'aT0.3', 'seed'):.6f} against `seedA` "
           f"{macc('adamw', 'planted', 'aT0.3', 'seedA'):.6f}")
    tcheck('(digits10 0.981 at a_T 0.03; planted 0.908 at a_T 0.3)',
           f"(digits10 {dense('adamw', 'digits10', 'aT0.03'):.6f} at a_T 0.03; planted "
           f"{dense('adamw', 'planted', 'aT0.3'):.6f} at a_T 0.3)")
    # 4.2
    rows = {}
    for did, *_ in CELLS[('sgd', 'digits10')]:
        cs = [None]
        for a, b, rho in (('seedA', 'kfac-W', 0.05), ('seedA', 'kfac-W', 0.2), ('seedA', 'seed', 0.05),
                          ('seedA', 'seed', 0.2)):
            parts = []
            for task in TASKS:
                ci = ci_of('sgd', task, did, a, b, k=rho)
                parts.append(f"{ci['mean']:+.6f} {ABBR[mark(ci)]}")
            cs.append(' / '.join(parts))
        rows[(did,)] = cs
    cmp_table('4.2', 'Adv_A rho 0.05: d10', lambda r: (r[0],), rows, skip_cols=(0,), abbr_cols=(1, 2, 3, 4))
    g = [ci_of('sgd', 'global', d, 'seedA', 'kfac-W', k=0.05) for d in ('wd0', 'aT0.9', 'aT0.7', 'aT0.5')]
    tcheck('the four cells with a_T >= 0.5 (-1.1 to -2.7)', f"the four cells with a_T >= 0.5 ({max(c['mean'] for c in g):+.6f}"
           f" to {min(c['mean'] for c in g):+.6f})" if all(mark(c) == 'HURTS' for c in g) else 'x')
    m24 = min(ci_of('sgd', 'digits10', d, 'seedA', 'seed', k=0.05)['mean'] for d, *_ in CELLS[('sgd', 'digits10')])
    tcheck('by up to 24.0 points at a_T 0.5', f'by up to {-m24:.6f} points at a_T 0.5')
    mx = max(abs(ci_of('sgd', t, d, a, b, k=0.2)['mean']) for t in ('planted', 'global') for d, *_ in CELLS[('sgd', t)]
             for a, b in (('seedA', 'kfac-W'), ('seedA', 'seed'), ('seed', 'kfac-W')))
    mk = {mark(ci_of('sgd', t, d, a, b, k=0.2)) for t in ('planted', 'global') for d, *_ in CELLS[('sgd', t)]
          for a, b in (('seedA', 'kfac-W'), ('seedA', 'seed'), ('seed', 'kfac-W'))}
    print(f'rho 0.2 planted+global: max |mean| {mx:.4f}, marks {mk}')
    cmp('rho 0.2 |mean| < 0.5', '1', '1' if mx < 0.5 and mk <= {'FAILS', 'UNCLEAR'} else '0')
    # 4.3
    rows = {}
    for did, *_ in CELLS[('sgd', 'digits10')]:
        cs = [None]
        for task in TASKS:
            cs.append('/'.join(f"{macc('sgd', task, did, a, 'bytes_int8', 0.05):.6f}" for a in
                               ('kfac-W', 'seed', 'seedA', 'seedC')))
            a = ci_of('sgd', task, did, 'seedA', 'kfac-W', 'bytes_int8', 0.05)
            b = ci_of('sgd', task, did, 'seedA', 'seed', 'bytes_int8', 0.05)
            cs.append(f"{a['mean']:+.6f} {ABBR[mark(a)]}, {b['mean']:+.6f} {ABBR[mark(b)]}")
        rows[(did,)] = cs
    cmp_table('4.3 int8', 'Adv_A, `seedA`-`seed` (digits10)', lambda r: (r[0],), rows, skip_cols=(0,),
              abbr_cols=(2, 4, 6))
    agree = []
    for did in ('wd0.01', 'wd0.03'):
        agree.append(sum(COMP[('grid', 'sgd', 'digits10', did, 0.03, s, 'bytes_int8', 'seedA', 0.05)]['ranks'] ==
                         COMP[('grid', 'sgd', 'digits10', did, 0.03, s, 'bytes_int8', 'kfac-W', 0.05)]['ranks']
                         for s in FINAL))
    tcheck('agree in only 2/10 and 0/10', f'agree in only {agree[0]}/10 and {agree[1]}/10')
    a = COMP[('grid', 'sgd', 'digits10', 'wd0.01', 0.03, 0, 'bytes_int8', 'kfac-W', 0.05)]
    b = COMP[('grid', 'sgd', 'digits10', 'wd0.01', 0.03, 0, 'bytes_int8', 'seedA', 0.05)]
    print('example d10 wd0.01 seed0 int8: kfac-W', a['bytes'], a['ranks'], a['budget'], '| seedA', b['bytes'], b['ranks'])
    tcheck('`kfac-W` uses 4218 bytes. `seedA` may use only 4224 - 8 = 4216, so it takes [7, 5, 5, 5, 5, 6] instead of '
           '[8, 5, 5, 5, 5, 5]', f"`kfac-W` uses {a['bytes']} bytes. `seedA` may use only {b['budget']} - "
           f"{b['seed_bytes']} = {b['budget'] - b['seed_bytes']}, so it takes {b['ranks']} instead of {a['ranks']}")
    rows = {}
    for task in TASKS:
        p1, p2 = [], []
        for did, *_ in CELLS[('adamw', task)]:
            a = ci_of('adamw', task, did, 'seedA', 'kfac-W', 'bytes_int8', 0.05)
            b = ci_of('adamw', task, did, 'seedA', 'seed', 'bytes_int8', 0.05)
            p1.append(f"{a['mean']:+.6f} {ABBR[mark(a)]}")
            p2.append(f"{b['mean']:+.6f} {ABBR[mark(b)]}")
        rows[(task,)] = [None, ', '.join(p1), ', '.join(p2)]
    cmp_table('4.3 AdamW int8', 'task | Adv_A | `seedA` - `seed`', lambda r: (r[0],), rows, skip_cols=(0,),
              abbr_cols=(1, 2))
    # 4.4
    rows = {}
    for task in TASKS:
        c0 = ' / '.join(f"{lmean('sgd', task, 'wd0', k):.6f}" for k in ('rerank_dW', 'rerank_R', 'rerank_W'))
        c3 = ' / '.join(f"{lmean('sgd', task, 'wd0.03', k):.6f}" for k in ('rerank_dW', 'rerank_R', 'rerank_W'))
        rows[(task,)] = [None, c0, c3 if task != 'global' else '']
    cmp_table('4.4', 'task | decay 0 | decay 3e-2', lambda r: (r[0],), rows, skip_cols=(0,))
    excl = {('planted', 'wd0.03'), ('global', 'wd0.01'), ('global', 'wd0.03')}
    keep, ex = [], []
    for task in TASKS:
        for did, *_ in CELLS[('sgd', task)]:
            for k in ('rerank_kdW', 'rerank_kR', 'rerank_kW'):
                (ex if (task, did) in excl else keep).append((lmean('sgd', task, did, k), task, did, k))
    print('whitened range kept:', min(keep), max(keep))
    tcheck('between 0.047 and 0.093 in every SGD cell except three', f'between {min(keep)[0]:.6f} and {max(keep)[0]:.6f} '
           f'in every SGD cell except three')
    col = [x for x in ex if (x[1], x[2]) != ('global', 'wd0.03')]
    tcheck('which contain collapsed nets (0.044 to 0.183)', f'which contain collapsed nets ({min(col)[0]:.6f} to '
           f'{max(col)[0]:.6f})')
    tcheck('|R|/|W| rises from 0.23 at decay 0 to 1.00 at decays 1e-2 and 3e-2',
           f"|R|/|W| rises from {lmean('sgd', 'digits10', 'wd0', 'rel_R'):.6f} at decay 0 to "
           f"{lmean('sgd', 'digits10', 'wd0.01', 'rel_R'):.6f} at decays 1e-2 and 3e-2")
    cmp('rel_R d10 wd0.03', '1.00', f"{lmean('sgd', 'digits10', 'wd0.03', 'rel_R'):.6f}")
    for task in TASKS:
        ref = lmean('sgd', task, 'wd0', 'rerank_dW')
        bad = [d for d, *_ in CELLS[('sgd', task)] if lmean('sgd', task, d, 'rerank_R') > ref + 1e-12]
        print(f'plain R above decay-0 dW in {task}: {bad}')
        cmp(f'R low rank {task}', '[]' if task != 'global' else "['wd0.03']", str(bad))


# ----------------------------------------------------------------------------- sections 5, 6

def sec56():
    section('Sections 5 and 6: costs, divergence, collapse')
    for task, want in (('digits10', '1994 / 3914 / 8468 values at rho 0.05 / 0.1 / 0.2, out of 21120'),
                       ('planted', '1685 / 3305 / 7057, out of 17728')):
        b = [COMP[('grid', 'sgd', task, 'wd0', glr('sgd', task), 0, 'values', 'kfac-W', r)]['budget']
             for r in (0.05, 0.1, 0.2)]
        nw = net('sgd', task, 'wd0', 0)['n_weights']
        mine = (f'{b[0]} / {b[1]} / {b[2]} values at rho 0.05 / 0.1 / 0.2, out of {nw}' if task == 'digits10'
                else f'{b[0]} / {b[1]} / {b[2]}, out of {nw}')
        tcheck(want, mine)
    bg = {COMP[k]['budget'] for k in COMP if k[0] == 'grid' and k[2] == 'global' and k[6] == 'values' and k[8] == 0.1}
    bp = {COMP[k]['budget'] for k in COMP if k[0] == 'grid' and k[2] == 'planted' and k[6] == 'values' and k[8] == 0.1}
    cmp('global budget = planted budget', '1', '1' if bg == bp else '0')
    ib = {t: COMP[('grid', 'sgd', t, 'wd0', glr('sgd', t), 0, 'bytes_int8', 'kfac-W', 0.05)]['budget'] for t in TASKS}
    tcheck('int8 budgets: 4224 bytes (digits10) and 3545 bytes (planted, global)',
           f"int8 budgets: {ib['digits10']} bytes (digits10) and {ib['planted']} bytes (planted, global)")
    cmp('global int8 budget', '3545', str(ib['global']))
    ex = {a: COMP[('grid', 'sgd', 'digits10', 'wd0', 0.03, 0, 'bytes_int8', a, 0.05)] for a in
          ('kfac-W', 'seed', 'seedA', 'seedC')}
    tcheck('`kfac-W` 4192 bytes, `seed` and `seedA` 4172 (incl. 8 seed bytes), `seedC` 4196 (incl. 32)',
           f"`kfac-W` {ex['kfac-W']['bytes']} bytes, `seed` and `seedA` {ex['seed']['bytes']} (incl. "
           f"{ex['seed']['seed_bytes']} seed bytes), `seedC` {ex['seedC']['bytes']} (incl. {ex['seedC']['seed_bytes']})")
    cmp('seedA bytes = seed bytes', str(ex['seed']['bytes']), str(ex['seedA']['bytes']))
    for prot, want in (('values', 'values protocol: 6084 rows, mean 37.04, max 68 values'),
                       ('bytes_int8', 'int8 protocol: 2028 rows, mean 46.73, max 128 bytes')):
        lo = [r['leftover'] for k, r in COMP.items() if k[0] == 'grid' and k[6] == prot]
        over = sum(x < 0 for x in lo)
        mine = (f'values protocol: {len(lo)} rows, mean {np.mean(lo):.6f}, max {max(lo)} values' if prot == 'values'
                else f'int8 protocol: {len(lo)} rows, mean {np.mean(lo):.6f}, max {max(lo)} bytes')
        tcheck(want, mine)
        cmp(f'over budget {prot}', '0', str(over))
    # independent budget and stored-value recomputation
    bad = 0
    for k, r in COMP.items():
        task = k[2]
        shapes = [(64, 64 if task == 'digits10' else 20)] + [(64, 64)] * 4 + [(10 if task == 'digits10' else 1, 64)]
        if r['protocol'] == 'values':
            costs = [a + b for a, b in shapes]
            caps = [min(a, b) for a, b in shapes]
            bud = sum(max(1, round(r['rho'] * c)) * cc for c, cc in zip(caps, costs))
            st = sum(x * c for x, c in zip(r['ranks'], costs))
            bad += not (bud == r['budget'] and st == r['stored'] and r['leftover'] == bud - st and st <= bud)
        else:
            import math
            bud = int(math.floor(0.05 * 4 * sum(a * b for a, b in shapes) + 1e-9))
            used = sum(x * (a + b + 8) for x, (a, b) in zip(r['ranks'], shapes))
            sb = {'kfac-W': 0, 'seed': 8, 'seedA': 8, 'seedC': 8 + 4 * 6}[r['arm']]
            bad += not (bud == r['budget'] and r['bytes'] == used + sb and r['seed_bytes'] == sb and r['bytes'] <= bud
                        and r['leftover'] == bud - used - sb)
    print(f'budget/stored/bytes recomputed from shapes: rows with a discrepancy {bad} of {len(COMP)}')
    cmp('budget recompute', '0', str(bad))
    orig = [r for k, r in NET.items() if k[0] in ('grid', 'tune')]
    tcheck('534 nets (351 SGD, 27 AdamW lr-tuning, 156 AdamW grid), 1,780,000 optimiser steps',
           f"{len(orig)} nets ({sum(r['opt'] == 'sgd' for r in orig)} SGD, "
           f"{sum(r.get('stage') == 'lr_tune' for r in orig)} AdamW lr-tuning, "
           f"{sum(r.get('stage') == 'grid' for r in orig)} AdamW grid), {sum(r['steps'] for r in orig):,} optimiser steps")
    cpu = sum(r.get('total_s', r.get('train_s')) for r in orig) / 60
    tcheck('12.8 CPU-minutes', f'{cpu:.6f} CPU-minutes')
    ts = sorted(r['t'] for n in ('e8a_sgd_a', 'e8a_sgd_b', 'e8a_adam_a', 'e8a_adamtune') for r in ROWS[n])
    print('run rows written', ts[0], '..', ts[-1])
    cmp('wall clock', '15:45:31 15:52:23', f'{ts[0][11:]} {ts[-1][11:]}')
    edge = [r for k, r in NET.items() if k[0] == 'edge']
    proj = [r for r in jl('e8a_r1_proj') if 'error' not in r]
    tcheck('107 AdamW nets (324,000 steps, 2.3 CPU-minutes) and 270 retrained SGD nets (900,000 steps, 4.9 CPU-minutes)',
           f"{len(edge)} AdamW nets ({sum(r['steps'] for r in edge):,} steps, "
           f"{sum(r['total_s'] for r in edge) / 60:.6f} CPU-minutes) and {len(proj)} retrained SGD nets "
           f"({sum(r['steps'] for r in proj):,} steps, {sum(r['total_s'] for r in proj) / 60:.6f} CPU-minutes)")
    # section 6
    div = sum(r['diverged'] for r in NET.values())
    cmp('diverged', '0', str(div))
    col = {}
    for task in TASKS:
        for did, *_ in CELLS[('sgd', task)]:
            c = [s for s in FINAL if collapsed('sgd', task, did, s)]
            if c:
                col[(task, did)] = c
    print('collapsed final nets (SGD):', col, 'total', sum(len(v) for v in col.values()))
    cmp('collapsed final', '16', str(sum(len(v) for v in col.values())))
    want_col = {('planted', 'wd0.03'): [2, 6, 7, 9], ('global', 'wd0.01'): [0, 8], ('global', 'wd0.03'): list(FINAL)}
    cmp('collapsed lists', '1', '1' if col == want_col else '0')
    acol = [k for k, r in NET.items() if k[1] == 'adamw' and k[5] in FINAL and r['test'] < CHANCE[k[2]] + 0.1]
    cmp('AdamW collapsed final', '0', str(len(acol)))
    tcol = sorted((k[2], k[3], k[5]) for k, r in NET.items() if k[5] in TUNE and k[0] != 'edge'
                  and r['val'] < CHANCE[k[2]] + 0.1)
    print('tuning seeds collapsed on val:', tcol)
    cmp('tuning collapsed', '6', str(len(tcol)))
    want = [('global', 'wd0.01', 100), ('global', 'wd0.03', 100), ('global', 'wd0.03', 101), ('global', 'wd0.03', 102),
            ('planted', 'wd0.03', 100), ('planted', 'wd0.03', 102)]
    cmp('tuning collapsed list', '1', '1' if tcol == want else '0')
    gl = {r['test'] for s in FINAL for r in [net('sgd', 'global', 'wd0.03', s)]}
    print('global wd0.03 dense test values:', gl, 'arms rho 0.1:', {acc('sgd', 'global', 'wd0.03', s, a) for s in FINAL
                                                                      for a in ('kfac-W', 'seed', 'seedA')})


# ----------------------------------------------------------------------------- repair section

def repair():
    section('Repair section (R1, R2 table, R6 table, R7 table, N-items) and closing paragraph')
    lab = {('sgd', 'values', 0.1): 'SGD, rho 0.1 (primary)', ('sgd', 'values', 0.05): 'SGD, rho 0.05',
           ('sgd', 'values', 0.2): 'SGD, rho 0.2', ('sgd', 'bytes_int8', 0.05): 'SGD, int8',
           ('adamw', 'values', 0.1): 'AdamW, rho 0.1', ('adamw', 'values', 0.05): 'AdamW, rho 0.05',
           ('adamw', 'values', 0.2): 'AdamW, rho 0.2', ('adamw', 'bytes_int8', 0.05): 'AdamW, int8'}
    rows = {}
    for (opt, prot, k), name in lab.items():
        hurts, worst = [], None
        for task in TASKS:
            for did, *_ in CELLS[(opt, task)]:
                ci = ci_of(opt, task, did, 'seedA', 'kfac-W', prot, k)
                if mark(ci) == 'HURTS':
                    hurts.append((task, did, ci['mean']))
                if worst is None or ci['mean'] < worst[0]:
                    worst = (ci['mean'], task, did)
        if hurts:
            by = {}
            for t, d, m in hurts:
                by.setdefault(t, []).append(f'{d} {m:+.6f}')
            cell = '; '.join(f"{t} " + ', '.join(v) for t, v in by.items())
        else:
            cell = f'none; lowest mean {worst[0]:+.6f}'
        rows[(name,)] = [None, cell]
        print(f'{name}: {hurts if hurts else "none"}; worst {worst}')
    ln, hdr, trows = find_table('setting | HURTS cells (mean)')
    for row in trows:
        theirs = row[1]
        mine = rows[(row[0],)][1]
        if theirs.startswith('none'):
            theirs = theirs.split(';')[0] + ';' + theirs.split(';')[1].split('(')[0]
        cmp(f'R1 table {row[0]}', theirs, mine)
    print(f'[R1 table] RESULT line {ln}: rows {len(trows)}')

    # R6 edge table
    ln, hdr, trows = find_table('task, a_T | dense')
    for row in trows:
        task, tg = row[0].split(', ')
        did = 'aT' + tg
        k = ('edge', 'adamw', task, did)
        a = ci_of('adamw', task, did, 'seedA', 'kfac-W', stage='edge')
        b = ci_of('adamw', task, did, 'seedA', 'seed', stage='edge')
        c = ci_of('adamw', task, did, 'seed', 'kfac-W', stage='edge')
        d = ci_of('adamw', task, did, 'seedA', 'kfac-W', 'bytes_int8', 0.05, stage='edge')
        mine = [None, f"{dense('adamw', task, did, 'edge'):.6f} ({dense('adamw', task, did):.6f})",
                f'{fci(a)} {mark(a)}', f'{fci(b)} {mark(b)}', f'{fci(c)} {mark(c)}', f'{fci(d)} {mark(d)}']
        for j in range(1, 6):
            cmp(f'R6 table {row[0]} {hdr[j]}', row[j], mine[j])
    print(f'[R6 table] RESULT line {ln}: rows {len(trows)}')
    # edge lr picks and HE5 at edge
    for task, lr in (('digits10', 0.01), ('global', 0.01), ('planted', 1e-4)):
        v = np.mean([NET[('edge', 'adamw', task, 'aT1', lr, s)]['val'] for s in TUNE])
        p = np.mean([NET[('tune', 'adamw', task, 'aT1', glr('adamw', task), s)]['val'] for s in TUNE])
        print(f'edge lr {task} {lr:g}: val {v:.6f} vs picked {p:.6f}')
    tcheck('digits10 lr 1e-2 0.9712 vs 3e-3 0.9601; global 0.8911 vs 0.8644; planted lr\n    1e-4 0.8770 vs 3e-4 0.8788',
           f"digits10 lr 1e-2 {np.mean([NET[('edge', 'adamw', 'digits10', 'aT1', 0.01, s)]['val'] for s in TUNE]):.6f} vs 3e-3 "
           f"{np.mean([NET[('tune', 'adamw', 'digits10', 'aT1', 0.003, s)]['val'] for s in TUNE]):.6f}; global "
           f"{np.mean([NET[('edge', 'adamw', 'global', 'aT1', 0.01, s)]['val'] for s in TUNE]):.6f} vs "
           f"{np.mean([NET[('tune', 'adamw', 'global', 'aT1', 0.003, s)]['val'] for s in TUNE]):.6f}; planted lr\n    1e-4 "
           f"{np.mean([NET[('edge', 'adamw', 'planted', 'aT1', 1e-4, s)]['val'] for s in TUNE]):.6f} vs 3e-4 "
           f"{np.mean([NET[('tune', 'adamw', 'planted', 'aT1', 3e-4, s)]['val'] for s in TUNE]):.6f}")
    for task in ('digits10', 'global'):
        x = diffs('sgd', task, 'wd0', 'seed', 'kfac-W')
        y = diffs('adamw', task, 'aT1', 'seed', 'kfac-W', stage='edge')
        ci = C.paired_ci([a - b for a, b in zip(x, y)])
        print(f'HE5 at edge lr {task}: Adv_Adam {np.mean(y):+.4f}; diff {fci(ci)} {mark(ci)}')
        if task == 'digits10':
            tcheck('digits10 Adv_Adam +28.6, Adv_SGD - Adv_Adam -5.0 [-11.8, +1.0] 4/10 UNCLEAR',
                   f'digits10 Adv_Adam {np.mean(y):+.6f}, Adv_SGD - Adv_Adam {fci(ci)} {mark(ci)}')
        else:
            tcheck('global Adv_Adam -0.5, +0.2 [+0.0, +0.5] 7/10 FAILS', f'global Adv_Adam {np.mean(y):+.6f}, {fci(ci)} {mark(ci)}')
    tcheck('Adam\'s dense test\n  rises to 0.971 on digits10 and 0.891 on global, from 0.965 and 0.859',
           f"Adam's dense test rises to {dense('adamw', 'digits10', 'aT1', 'edge'):.6f} on digits10 and "
           f"{dense('adamw', 'global', 'aT1', 'edge'):.6f} on global, from {dense('adamw', 'digits10', 'aT1'):.6f} and "
           f"{dense('adamw', 'global', 'aT1'):.6f}")
    tcheck('Dense test with decay is lower at lr 1e-2 than at 3e-3 on\ndigits10 (0.945 against 0.971 at a_T 0.3)',
           f"Dense test with decay is lower at lr 1e-2 than at 3e-3 on digits10 ({dense('adamw', 'digits10', 'aT0.3', 'edge'):.6f}"
           f" against {dense('adamw', 'digits10', 'aT0.3'):.6f} at a_T 0.3)")
    # edge-lr HURTS in every setting (closing paragraph claim)
    print('\nedge lr (1e-2): seedA - kfac-W cells marked HURTS in every setting (final seeds):')
    edge_hurts = []
    for prot, k in (('values', 0.05), ('values', 0.1), ('values', 0.2), ('bytes_int8', 0.05)):
        for task in ('digits10', 'global'):
            for did, *_ in EDGE_CELLS[task]:
                ci = ci_of('adamw', task, did, 'seedA', 'kfac-W', prot, k, stage='edge')
                if mark(ci) == 'HURTS':
                    edge_hurts.append((prot, k, task, did, round(ci['mean'], 2), round(ci['lo'], 2), round(ci['hi'], 2)))
    for h in edge_hurts:
        print('   ', h)
    gl_edge = [h for h in edge_hurts if h[2] == 'global']
    if gl_edge and text_has('At AdamW lr 1e-2 (exploratory, R6) the global AdamW cells are FAILS, not HURTS.'):
        MISMATCH.append(('closing paragraph (stated conclusion)',
                         'At AdamW lr 1e-2 (exploratory, R6) the global AdamW cells are FAILS, not HURTS.',
                         f'global edge-lr HURTS cells: {gl_edge}', ['conclusion contradicted by the records']))
        print('  MISMATCH closing paragraph: global AdamW cells at lr 1e-2 still HURTS at rho 0.05:', gl_edge)
    # R7
    proj = [r for r in jl('e8a_r1_proj') if 'error' not in r]
    print(f'proj rows {len(proj)}; equal test/val/c: {sum(r["equal_test"] for r in proj)}, '
          f'{sum(r["equal_val"] for r in proj)}, {sum(r["equal_c"] for r in proj)}')
    # verify the equal_* flags myself
    eq = 0
    for r in proj:
        n = net('sgd', r['task'], r['decay_id'], r['seed'])
        eq += n['test'] == r['test'] and n['val'] == r['val'] and n['c'] == r['c_kfac']
    cmp('proj equal 270/270 (my join)', '270', str(eq))

    def pmed(task, did, key):
        return float(np.median([r[key][l] for r in proj if r['task'] == task and r['decay_id'] == did for l in HID]))
    ln, hdr, trows = find_table('quantity (median over hidden layers')
    dids = ['wd0', 'aT0.5', 'aT0.1', 'wd0.03']
    mine = {'c_l, K-FAC metric, own W_0 (HE3)': ' / '.join(f"{pmed('digits10', d, 'c_kfac'):.6f}" for d in dids),
            'plain metric, own W_0: <W, W_0> / abs(W_0)^2': ' / '.join(f"{pmed('digits10', d, 'c_plain'):.6f}" for d in dids),
            "K-FAC metric, placebo W_0' (init of seed + 1000)": ' / '.join(f"{pmed('digits10', d, 'c_kfac_plc'):+.6f}"
                                                                          for d in dids)}
    for row in trows:
        cmp(f'R7 table {row[0]}', row[1], mine[row[0]])
    print(f'[R7 table] RESULT line {ln}: rows {len(trows)}')
    plc, plca = [], []
    for task in TASKS:
        for did, *_ in CELLS[('sgd', task)]:
            if task == 'global' and did == 'wd0.03':
                continue
            plc.append(pmed(task, did, 'c_kfac_plc'))
            plca.append(float(np.median([abs(r['c_kfac_plc'][l]) for r in proj if r['task'] == task
                                         and r['decay_id'] == did for l in HID])))
    tcheck('the median K-FAC projection is -0.14 to +0.14 in the 26 non-degenerate cells',
           f'the median K-FAC projection is {min(plc):+.6f} to {max(plc):+.6f} in the {len(plc)} non-degenerate cells')
    tcheck('the median of their absolute value is 0.11 to 1.77', f'the median of their absolute value is {min(plca):.6f} '
           f'to {max(plca):.6f}')
    exc = [r['c_plain'][l] - r['a_T'] for r in proj for l in HID]
    tcheck('median excess over a_T is +0.025', f'median excess over a_T is {np.median(exc):+.6f}')
    tcheck('(quartiles\n    +0.008, +0.072)', f'(quartiles {np.quantile(exc, 0.25):+.6f}, {np.quantile(exc, 0.75):+.6f})')
    pt = []
    for task in TASKS:
        e = [r['c_plain'][l] - r['a_T'] for r in proj if r['task'] == task and not (task == 'global' and
                                                                                    r['decay_id'] == 'wd0.03') for l in HID]
        pt.append(np.median(e))
    tcheck('Per task: digits10 +0.048, planted +0.015, global +0.020', f'Per task: digits10 {pt[0]:+.6f}, planted '
           f'{pt[1]:+.6f}, global {pt[2]:+.6f}')
    e_all_gl = np.median([r['c_plain'][l] - r['a_T'] for r in proj if r['task'] == 'global' for l in HID])
    print(f'note: global median excess including the degenerate wd0.03 cell: {e_all_gl:+.4f}')
    tcheck('(0.73 and 0.55; repair section, R7)', f"({pmed('digits10', 'aT0.7', 'c_plain'):.6f} and "
           f"{pmed('digits10', 'aT0.5', 'c_plain'):.6f}; repair section, R7)")
    tcheck('On digits10 it is\n  1.01 at a_T 1, 0.55 at a_T 0.5, 0.19 at a_T 0.1 and 0.05 at a_T 6e-18',
           f"On digits10 it is {pmed('digits10', 'wd0', 'c_plain'):.6f} at a_T 1, {pmed('digits10', 'aT0.5', 'c_plain'):.6f}"
           f" at a_T 0.5, {pmed('digits10', 'aT0.1', 'c_plain'):.6f} at a_T 0.1 and {pmed('digits10', 'wd0.03', 'c_plain'):.6f}"
           f" at a_T 6e-18")
    # R2
    tcheck('lies between **0.0473** (planted wd0.01, R; W also rounds to 0.047) and\n  **0.0931** (digits10 aT0.9, W)',
           f"lies between {lmean('sgd', 'planted', 'wd0.01', 'rerank_kR'):.6f} (planted wd0.01, R; W also rounds to "
           f"{lmean('sgd', 'planted', 'wd0.01', 'rerank_kW'):.6f}) and {lmean('sgd', 'digits10', 'aT0.9', 'rerank_kW'):.6f}"
           f" (digits10 aT0.9, W)")
    # closing paragraph numbers
    tcheck('Its worst cell is -0.44 points (global, a_T 0.9)', f"Its worst cell is "
           f"{ci_of('sgd', 'global', 'aT0.9', 'seedA', 'kfac-W')['mean']:+.6f} points (global, a_T 0.9)")
    tcheck('SGD at rho 0.05: global at a_T 1, 0.9, 0.7 and 0.5 (-2.3, -2.7, -1.6, -1.1)',
           'SGD at rho 0.05: global at a_T 1, 0.9, 0.7 and 0.5 (' + ', '.join(
               f"{ci_of('sgd', 'global', d, 'seedA', 'kfac-W', k=0.05)['mean']:+.6f}" for d in ('wd0', 'aT0.9', 'aT0.7', 'aT0.5')) + ')')
    tcheck('global at a_T 1 and 0.7 (-1.9, -1.4 at rho 0.1; -2.1, -1.4 in int8)', 'global at a_T 1 and 0.7 (' + ', '.join(
        f"{ci_of('adamw', 'global', d, 'seedA', 'kfac-W')['mean']:+.6f}" for d in ('aT1', 'aT0.7')) + ' at rho 0.1; ' + ', '.join(
        f"{ci_of('adamw', 'global', d, 'seedA', 'kfac-W', 'bytes_int8', 0.05)['mean']:+.6f}" for d in ('aT1', 'aT0.7')) + ' in int8)')
    tcheck('global at\n  a_T 0.7 and 0.3 at rho 0.05 (-2.2, -2.7)', 'global at a_T 0.7 and 0.3 at rho 0.05 (' + ', '.join(
        f"{ci_of('adamw', 'global', d, 'seedA', 'kfac-W', k=0.05)['mean']:+.6f}" for d in ('aT0.7', 'aT0.3')) + ')')
    tcheck('planted at a_T 1 at rho 0.2 (-0.5)', f"planted at a_T 1 at rho 0.2 "
           f"({ci_of('adamw', 'planted', 'aT1', 'seedA', 'kfac-W', k=0.2)['mean']:+.6f})")
    tcheck('digits10 at decays 1e-2 and 3e-2 (-1.2, -0.6), where the 8 seed bytes', 'digits10 at decays 1e-2 and 3e-2 (' +
           ', '.join(f"{ci_of('sgd', 'digits10', d, 'seedA', 'kfac-W', 'bytes_int8', 0.05)['mean']:+.6f}" for d in
                     ('wd0.01', 'wd0.03')) + '), where the 8 seed bytes')
    tcheck('But there the digits10 int8 cell\nat a_T 0.03 is HURTS (-1.1).',
           f"But there the digits10 int8 cell at a_T 0.03 is "
           f"{mark(ci_of('adamw', 'digits10', 'aT0.03', 'seedA', 'kfac-W', 'bytes_int8', 0.05, stage='edge'))} "
           f"({ci_of('adamw', 'digits10', 'aT0.03', 'seedA', 'kfac-W', 'bytes_int8', 0.05, stage='edge')['mean']:+.6f}).")
    tcheck('The size of the gain varies: +1.7 to +3.8 on global, +42.5 on\ndigits10 at decay 3e-2',
           'The size of the gain varies: ' + f"{min(ci_of('sgd', 'global', d, 'seedA', 'seed')['mean'] for d in ('aT0.1', 'aT0.03', 'wd0.01')):+.6f}"
           f" to {max(ci_of('sgd', 'global', d, 'seedA', 'seed')['mean'] for d in ('aT0.1', 'aT0.03', 'wd0.01')):+.6f} on global, "
           f"{ci_of('sgd', 'digits10', 'wd0.03', 'seedA', 'seed')['mean']:+.6f} on digits10 at decay 3e-2")
    tcheck('about +6 at a_T 0.3\n(+6.3 under SGD, +5.7 under AdamW), about +1 at a_T 0.03 (+1.1, +0.9)',
           f"about +6 at a_T 0.3 ({ci_of('sgd', 'digits10', 'wd0.001', 'seedA', 'kfac-W')['mean']:+.6f} under SGD, "
           f"{ci_of('adamw', 'digits10', 'aT0.3', 'seedA', 'kfac-W')['mean']:+.6f} under AdamW), about +1 at a_T 0.03 "
           f"({ci_of('sgd', 'digits10', 'aT0.03', 'seedA', 'kfac-W')['mean']:+.6f}, "
           f"{ci_of('adamw', 'digits10', 'aT0.03', 'seedA', 'kfac-W')['mean']:+.6f})")
    tcheck('On planted it is at most\n+0.7 under SGD and +1.0 under AdamW',
           f"On planted it is at most {max(ci_of('sgd', 'planted', d, 'seedA', 'kfac-W')['mean'] for d, *_ in CELLS[('sgd', 'planted')]):+.6f}"
           f" under SGD and {max(ci_of('adamw', 'planted', d, 'seedA', 'kfac-W')['mean'] for d, *_ in CELLS[('adamw', 'planted')]):+.6f} under AdamW")
    gmax = max(ci_of('sgd', 'global', d, 'seedA', 'kfac-W')['mean'] for d, *_ in CELLS[('sgd', 'global')])
    print(f'global SGD rho 0.1 best Adv_A {gmax:+.4f} ("On global there is no gain")')
    return edge_hurts


def robust():
    section('Robustness claims (R3, R5 / N1, N6) and the scope of the a_T <= 0.1 sentence of the closing paragraph')
    changed = []
    for a, b in (('seedA', 'kfac-W'), ('seedA', 'seed')):
        for task in TASKS:
            for did, *_ in CELLS[('sgd', task)]:
                d = diffs('sgd', task, did, a, b)
                ms = {mark(C.paired_ci(d, seed=bs)) for bs in range(20)}
                if len(ms) > 1:
                    changed.append((a, b, task, did, ms))
    print('HE1/HE2 cells whose mark changes over bootstrap seeds 0-19:', changed)
    cmp('R5 HE1/HE2 bootstrap', '0', str(len(changed)))
    he5 = {}
    for task in TASKS:
        x = diffs('sgd', task, 'wd0', 'seed', 'kfac-W')
        y = diffs('adamw', task, 'aT1', 'seed', 'kfac-W')
        cnt = {}
        for bs in range(20):
            m = mark(C.paired_ci([p - q for p, q in zip(x, y)], seed=bs))
            cnt[m] = cnt.get(m, 0) + 1
        he5[task] = cnt
    print('HE5 marks over bootstrap seeds:', he5)
    cmp('R5 HE5 planted UNCLEAR 18 FAILS 2', '18 2', f"{he5['planted'].get('UNCLEAR', 0)} {he5['planted'].get('FAILS', 0)}")
    cmp('R5 HE5 d10/global fixed', '1 1', f"{len(he5['digits10'])} {len(he5['global'])}")
    # HE4 marks over bootstrap seeds (picks as in sec3)
    for task, did, arm in (('digits10', 'wd0.03', 'kfac-W'), ('planted', 'wd0', 'seed'), ('global', 'aT0.7', 'kfac-W')):
        d = [100 * (acc('sgd', task, did, s, arm) - acc('sgd', task, 'wd0', s, 'seed')) for s in FINAL]
        cis = [C.paired_ci(d, seed=bs) for bs in range(20)]
        ms = {mark(c) for c in cis}
        print(f'HE4 {task}: marks over 20 bootstrap seeds {ms}; CI upper {min(c["hi"] for c in cis):.3f}..'
              f'{max(c["hi"] for c in cis):.3f}')
        cmp(f'R5 HE4 {task} fixed', '1', str(len(ms)))
    # R3: HE1 marks without collapsed nets
    for task, did in (('planted', 'wd0.03'), ('global', 'wd0.01')):
        col = [s for s in FINAL if collapsed('sgd', task, did, s)]
        ci = C.paired_ci(diffs('sgd', task, did, 'seedA', 'kfac-W', seeds=[s for s in FINAL if s not in col]))
        print(f'HE1 {task} {did} without collapsed: {fci(ci)} {mark(ci)}')
        cmp(f'R3 HE1 {task} {did}', 'FAILS', mark(ci))
    # scope of "seedA beats seed (WORKS) in every cell with a_T <= 0.1 on every task, except global wd0.03"
    print('seedA - seed in the cells with a_T <= 0.1, per setting (SGD):')
    for prot, k in (('values', 0.05), ('values', 0.1), ('values', 0.2), ('bytes_int8', 0.05)):
        notw = []
        for task in TASKS:
            for did, lam, aT, lr, tg in CELLS[('sgd', task)]:
                nom = tg if tg is not None else aT
                if nom <= 0.1 and not (task == 'global' and did == 'wd0.03'):
                    ci = ci_of('sgd', task, did, 'seedA', 'seed', prot, k)
                    if mark(ci) != 'WORKS':
                        notw.append((task, did, round(ci['mean'], 2), mark(ci)))
        print(f'   {prot} {k}: cells not WORKS: {notw if notw else "none"}')
    print('AdamW, a_T 0.03 cell, seedA - seed per setting:')
    for prot, k in (('values', 0.05), ('values', 0.1), ('values', 0.2), ('bytes_int8', 0.05)):
        print(f'   {prot} {k}: ' + ', '.join(f"{t} {ci_of('adamw', t, 'aT0.03', 'seedA', 'seed', prot, k)['mean']:+.2f} "
                                             f"{mark(ci_of('adamw', t, 'aT0.03', 'seedA', 'seed', prot, k))}" for t in TASKS))


def main(argc: int, *argv: str) -> int:
    sec1()
    sec2()
    sec3()
    sec4()
    sec56()
    eh = repair()
    robust()
    section('Summary')
    print(f'numbers and marks compared: {N_CHECKED}; mismatches: {len(MISMATCH)}')
    for m in MISMATCH:
        print('  -', m[0], '|', m[1][:120], '|', str(m[2])[:160], '|', m[3])
    with open(os.path.join(HERE, 'recompute_out.json'), 'w') as f:
        json.dump(dict(n_checked=N_CHECKED, mismatches=[list(map(str, m)) for m in MISMATCH], edge_hurts=eh), f, indent=1)
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
