"""Review round 1 of E9: recompute every number in RESULT_E9.md from the JSONL records, with my own code.

Independent of code/e9_analyze.py, e9_run.py and e9_lib.py (none is imported). It uses only common.paired_ci (the
protocol's CI function, frozen) and reads, read-only:
  results/e9_comp_tune.jsonl, e9_comp_final.jsonl, e9_small_tune_{a,b}.jsonl, e9_small_final_{f0,f1}.jsonl,
  and for the built-in checks results/e8a_sgd_{a,b}, e7a_runs_{recipe,a}, e8b_final, e8b_tune, e7b_small.

What it does
  A. record integrity: row counts, kinds, error rows, code identity (own sha256 over the listed files), timestamps
     (picks written before any final-seed row).
  B. bytes: every arm row's bytes re-derived from its ranks with my own byte formulas in both accountings; budgets;
     greedy maximality (no further component of any layer fits in the leftover); rival widths and bytes.
  C. a_T from my own implementation of the SGD-momentum recurrence; arm rows carry it; seedA-q at lambda 0 equals
     seed-q at lambda 0.
  D. every pick (compression and rival) re-made from the tuning rows with my own implementation of the SPEC's rule
     (counts, then smaller lambda, then fewer mean bytes, then SPEC order); runner-ups; near ties.
  E. the RESULT tables regenerated and compared cell by cell with the markdown rows of RESULT_E9.md.
  F. built-in checks 1, 2, 4 re-done directly against the reference records (not via the builder's flags).
  G. prose numbers (printed next to the RESULT's value).

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E9_r1/recompute.py
Output: verify/E9_r1/recompute_out.txt (also printed).
"""
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402  (paired_ci only)

OUT = []
MISMATCH = []
NCHECK = [0]
TASKS = ['digits10', 'planted', 'global']
BETAS = [1 / 32, 0.05, 0.1]
BN = {1 / 32: '1/32', 0.05: '0.05', 0.1: '0.1'}
BNR = {'1/32': 1 / 32, '0.05': 0.05, '0.1': 0.1}
ACCTS = ['all', 'weights']
LAMS = [0.0, 1e-3, 1e-2, 3e-2]
LAMSTR = {'0': 0.0, '1e-3': 1e-3, '1e-2': 1e-2, '3e-2': 3e-2}
ARMS = ['W-q', 'seed-q', 'seedA-q']
BITS = [3, 4, 8]
KINDS = ['small', 'small-q8']
LRS = [0.01, 0.03, 0.1]
STEPS = [2000, 4000, 8000]
FINAL = list(range(10))
TUNE = [100, 101, 102]
DIN = {'digits10': 64, 'planted': 20, 'global': 20}
NOUT = {'digits10': 10, 'planted': 1, 'global': 1}
RECIPE = {'digits10': (0.03, 4000), 'planted': (0.03, 4000), 'global': (0.1, 2000)}
CHANCE = {'digits10': 0.1, 'planted': 0.5, 'global': 0.5}


def say(*a):
    s = ' '.join(str(x) for x in a)
    OUT.append(s)
    print(s, flush=True)


def cmp(label, got, want):
    """Count a check; record a mismatch if got != want (both strings or numbers)."""
    NCHECK[0] += 1
    if got != want:
        MISMATCH.append(f'{label}: recomputed {got!r}, RESULT {want!r}')
        say(f'  MISMATCH {label}: recomputed {got!r}, RESULT {want!r}')
        return False
    return True


def rd(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def res(name):
    return rd(os.path.join(ROOT, 'results', name + '.jsonl'))


# ----------------------------------------------------------------------------- own formulas

def shapes_of(task, w=64):
    d = [DIN[task]] + [w] * 5 + [NOUT[task]]
    return [(d[i + 1], d[i]) for i in range(6)]


def budget(task, beta):
    return int(math.floor(beta * 4 * sum(m * n for m, n in shapes_of(task)) + 1e-9))


def comp_b(m, n, b):
    return -(-m * b // 8) + -(-n * b // 8) + 8


def arm_bytes_own(task, arm, ranks, b, acct):
    sh = shapes_of(task)
    f = sum(r * comp_b(m, n, b) for r, (m, n) in zip(ranks, sh))
    seed = 0 if arm == 'W-q' else 8
    if acct == 'weights':
        return seed + f
    return seed + f + 4 * sum(m for m, _ in sh) + 1 * len(sh)


def small_bytes_own(task, w, kind, acct):
    sh = shapes_of(task, w)
    nw = sum(m * n for m, n in sh)
    rows = sum(m for m, _ in sh)
    wb = 4 * nw if kind == 'small' else nw + 4 * rows
    return wb + (4 * rows if acct == 'all' else 0)


def small_width_own(task, beta, kind, acct):
    bud = budget(task, beta)
    w = 1
    while small_bytes_own(task, w + 1, kind, acct) <= bud:
        w += 1
    assert small_bytes_own(task, w, kind, acct) <= bud
    return w


def aT_own(eta, lam, T, mu=0.9):
    # coefficient of W_0: W_{t+1} = W_t - eta m_t, m_t = mu m_{t-1} + lam W_t (+ data part)
    a, m = 1.0, 0.0
    for _ in range(T):
        m = mu * m + lam * a
        a -= eta * m
    return a


def mark(ci):
    if ci['mean'] <= -0.5 and ci['hi'] < 0:
        return 'FAILS, HURTS'
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def word(m):
    return 'FAILS' if m.startswith('FAILS') else m


def fci(ci, wins=True):
    s = f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}]"
    return s + (f" {ci['wins']}/{ci['n']}" if wins else '')


def lamstr(l):
    return {0.0: '0', 1e-3: '1e-3', 1e-2: '1e-2', 3e-2: '3e-2'}[l]


# ----------------------------------------------------------------------------- data

ct = res('e9_comp_tune')
cf = res('e9_comp_final')
sta = res('e9_small_tune_a')
stb = res('e9_small_tune_b')
sf0 = res('e9_small_final_f0')
sf1 = res('e9_small_final_f1')
st = sta + stb
sfin = sf0 + sf1

ARM = {}
for r in ct + cf:
    if r['kind'] == 'arm':
        k = (r['task'], r['beta'], r['acct'], r['lam'], r['arm'], r['b'], r['seed'])
        assert k not in ARM, k
        ARM[k] = r
NET = {}
for r in ct + cf:
    if r['kind'] == 'net':
        k = (r['task'], r['lam'], r['seed'])
        assert k not in NET
        NET[k] = r
TS = {}
for r in st:
    if r['kind'] == 'tune_seed':
        k = (r['task'], r['width'], r['lr'], r['lam'], r['seed'], r['steps'])
        assert k not in TS, k
        TS[k] = r
SF = {}
for r in sfin:
    if r['kind'] == 'final':
        k = (r['task'], r['small_kind'], r['width'], r['lr'], r['steps'], r['lam'], r['seed'])
        assert k not in SF, k
        SF[k] = r
CPICK = {(r['task'], r['beta'], r['acct'], r['pick']): r for r in cf if r['kind'] == 'pick'}
SPICK = {(r['task'], r['beta'], r['acct'], r['pick']): r for r in sfin if r['kind'] == 'pick'}

# ============================================================================= A. integrity
say('# E9 review round 1: recompute (verify/E9_r1/recompute.py)\n')
say('## A. Records')
for name, rows in (('e9_comp_tune', ct), ('e9_comp_final', cf), ('e9_small_tune_a', sta), ('e9_small_tune_b', stb),
                   ('e9_small_final_f0', sf0), ('e9_small_final_f1', sf1)):
    say(f'- {name}: {len(rows)} rows, kinds {dict(Counter(r["kind"] for r in rows))}, codes '
        f'{dict(Counter(r["code"] for r in rows))}, error rows {sum("error" in r for r in rows)}')
tot = len(ct) + len(cf) + len(st) + len(sfin)
cmp('total rows', tot, 13457)
cmp('comp_tune rows', len(ct), 1980)
cmp('comp_final rows', len(cf), 6708)
cmp('small_tune_a rows', len(sta), 2737)
cmp('small_tune_b rows', len(stb), 1440)
cmp('small_final_f0 rows', len(sf0), 332)
cmp('small_final_f1 rows', len(sf1), 260)
cmp('error rows', sum('error' in r for r in ct + cf + st + sfin), 0)
files = ['e9_run.py', 'e9_lib.py', 'common.py', 'e7b_lib.py', 'e8b_lib.py', 'e6c_kfac.py', 'e7a_sweep.py', 'e8a_run.py',
         'e6d_alloc.py']
h = hashlib.sha256()
for p in sorted(os.path.join(ROOT, 'code', f) for f in files):
    h.update(open(p, 'rb').read())
cid = h.hexdigest()[:16]
cmp('code identity of current files', cid, 'fcf6a825e529f3e3')
cmp('all rows carry code fcf6a825e529f3e3', set(r['code'] for r in ct + cf + st + sfin), {'fcf6a825e529f3e3'})
# timestamps: comp picks written before the first final net row; rival picks before the first final rival row;
# tuning rows end before the picks.
tp = min(r['t'] for r in cf if r['kind'] == 'pick')
tpx = max(r['t'] for r in cf if r['kind'] == 'pick')
tf = min(r['t'] for r in cf if r['kind'] != 'pick')
tct = max(r['t'] for r in ct)
say(f'- comp: tuning rows end {tct}; picks {tp}..{tpx}; first final row {tf}')
cmp('comp picks before final rows (file order too)', all(r['kind'] == 'pick' for r in cf[:108]) and tpx <= tf, True)
sp_t = [r['t'] for r in sf0 if r['kind'] == 'pick']
stt = max(r['t'] for r in st)
sff = min(r['t'] for r in sfin if r['kind'] == 'final')
say(f'- small: tuning rows end {stt}; picks {min(sp_t)}..{max(sp_t)}; first final row {sff}; f1 picks '
    f'{sum(r["kind"] == "pick" for r in sf1)}')
cmp('small picks after tuning and before final rows', stt <= min(sp_t) and max(sp_t) <= sff
    and all(r['kind'] == 'pick' for r in sf0[:72]), True)

# ============================================================================= B. bytes
say('\n## B. Bytes, budgets, greedy maximality, rival widths')
nb = bad = over = nmax_bad = 0
left = defaultdict(list)
for k, r in ARM.items():
    task, beta, acct, lam, arm, b, seed = k
    sh = shapes_of(task)
    nb += 1
    if [tuple(x) for x in NET[(task, lam, seed)]['shapes']] != sh:
        bad += 1
    own_all = arm_bytes_own(task, arm, r['ranks'], b, 'all')
    own_w = arm_bytes_own(task, arm, r['ranks'], b, 'weights')
    own = own_all if acct == 'all' else own_w
    bud = budget(task, beta)
    if (r['bytes'], r['bytes_all'], r['bytes_weights'], r['budget']) != (own, own_all, own_w, bud):
        bad += 1
        if bad < 5:
            say('  byte mismatch', k, r['bytes'], own)
    if r['seed_bytes'] != (0 if arm == 'W-q' else 8):
        bad += 1
    if own > bud or not r['budget_ok']:
        over += 1
    left[acct].append(bud - own)
    # greedy maximality: for every layer below its cap, one more component does not fit
    lo = bud - own
    for (m, n), rr in zip(sh, r['ranks']):
        if rr < min(m, n) and comp_b(m, n, b) <= lo:
            nmax_bad += 1
            break
say(f'- arm rows checked: {nb}; byte / budget / seed-byte mismatches: {bad}; over budget: {over}; '
    f'rows where another component would still fit: {nmax_bad}')
cmp('arm rows', nb, 8424)
cmp('arm byte mismatches', bad, 0)
cmp('arm rows over budget', over, 0)
cmp('greedy not maximal', nmax_bad, 0)
for acct in ACCTS:
    say(f'- leftover {acct}: mean {np.mean(left[acct]):.1f}, max {max(left[acct])}')
cmp('leftover mean all', f"{np.mean(left['all']):.1f}", '29.7')
cmp('leftover mean weights', f"{np.mean(left['weights']):.1f}", '29.8')
cmp('leftover max all', max(left['all']), 90)
cmp('leftover max weights', max(left['weights']), 128)
cmp('max bytes - budget', max(r['bytes'] - r['budget'] for r in ARM.values()), 0)
# W-q truly stores no seed: its base is zero, so W-q at any lambda does not depend on W_0 (checked in the rerun);
# here: the seed bytes and the all-bytes overhead
say(f"- overheads: digits10 all W-q avail {budget('digits10', 0.05) - 1320 - 6}, seed-q "
    f"{budget('digits10', 0.05) - 8 - 1320 - 6}")
cmp('avail seed-q digits10 0.05 all', budget('digits10', 0.05) - 8 - 4 * 330 - 6, 2890)
cmp('rank-1 seed-q digits10 b4 all', arm_bytes_own('digits10', 'seed-q', [1] * 6, 4, 'all'), 1739)
cmp('rank-1 seed-q digits10 b4 weights', arm_bytes_own('digits10', 'seed-q', [1] * 6, 4, 'weights'), 413)
cmp('planted small w12 all', small_bytes_own('planted', 12, 'small', 'all'), 3556)
cmp('bias bytes digits10', 4 * sum(m for m, _ in shapes_of('digits10')), 1320)
cmp('bias bytes planted', 4 * sum(m for m, _ in shapes_of('planted')), 1284)
for task in TASKS:
    for beta in BETAS:
        say(f'- budget {task} {BN[beta]}: {budget(task, beta)}')
# rival widths: recomputed per (task, beta, acct, kind); vs pick rows
WID = {}
for task in TASKS:
    for beta in BETAS:
        for acct in ACCTS:
            for kind in KINDS:
                WID[(task, beta, acct, kind)] = small_width_own(task, beta, kind, acct)
nbad = 0
for (task, beta, acct, pk), p in SPICK.items():
    w = WID[(task, beta, acct, p['small_kind'])]
    if p['width'] != w or p['bytes'] != small_bytes_own(task, w, p['small_kind'], acct) or p['bytes'] > p['budget']:
        nbad += 1
cmp('rival pick widths / bytes / budget mismatches', nbad, 0)
nbad = 0
for k, r in SF.items():
    task, kind, w = k[0], k[1], k[2]
    if r['bytes_all'] != small_bytes_own(task, w, kind, 'all') or \
            r['bytes_weights'] != small_bytes_own(task, w, kind, 'weights'):
        nbad += 1
    sh = shapes_of(task, w)
    if r['params'] != sum(m * n for m, n in sh) + sum(m for m, _ in sh):
        nbad += 1
cmp('rival final rows bytes/params mismatches', nbad, 0)
# weights-accounting widths equal E7b's
e7bw = {}
for r in res('e7b_small'):
    if r.get('kind') == 'pick' and r['beta'] in BETAS:
        e7bw[(r['task'], r['beta'], 'small' if r['arm'] == 'small-dense' else 'small-q8')] = r['width']
cmp('weights-accounting widths equal E7b', all(WID[(t, b, 'weights', k)] == w for (t, b, k), w in e7bw.items())
    and len(e7bw) == 18, True)

# ============================================================================= C. a_T
say('\n## C. a_T and seedA-q at lambda 0')
nbad = 0
for (task, lam, seed), r in NET.items():
    eta, T = RECIPE[task]
    a = aT_own(eta, lam, T)
    if not (r['a_T'] == a or abs(r['a_T'] - a) <= 1e-12 * max(abs(a), 1e-300)):
        nbad += 1
    if (r['lr'], r['steps']) != (eta, T):
        nbad += 1
for r in ARM.values():
    eta, T = RECIPE[r['task']]
    a = aT_own(eta, r['lam'], T)
    if not (r['a_T'] == a or abs(r['a_T'] - a) <= 1e-12 * max(abs(a), 1e-300)):
        nbad += 1
cmp('a_T mismatches (nets and arm rows)', nbad, 0)
for task in ['digits10', 'global']:
    eta, T = RECIPE[task]
    say(f'- {task}: ' + ', '.join(f'lam {lamstr(l)}: a_T {aT_own(eta, l, T):.3g}' for l in LAMS))
cmp('a_T digits10 1e-3', f"{aT_own(0.03, 1e-3, 4000):.3f}", '0.301')
cmp('a_T digits10 1e-2', f"{aT_own(0.03, 1e-2, 4000):.1e}", '4.4e-06')
cmp('a_T digits10 3e-2', f"{aT_own(0.03, 3e-2, 4000):.1e}", '6.0e-18')
nbad = 0
for (task, beta, acct, lam, arm, b, seed), r in ARM.items():
    if arm == 'seedA-q' and lam == 0:
        q = ARM[(task, beta, acct, 0.0, 'seed-q', b, seed)]
        if (r['ranks'], r['val'], r.get('test'), r['bytes']) != (q['ranks'], q['val'], q.get('test'), q['bytes']):
            nbad += 1
cmp('seedA-q at lambda 0 differs from seed-q at lambda 0 (rows)', nbad, 0)

# ============================================================================= D. picks
say('\n## D. Picks re-made from the tuning rows (own rule)')
NV = {t: NET[(t, 0.0, 100)]['n_val'] for t in TASKS}


def cnt(v, nv):
    c = v * nv
    k = round(c)
    assert abs(c - k) < 1e-3, (v, nv)
    return int(k)


def comp_cands(task, beta, acct):
    out = []
    for lam in LAMS:
        for arm in ARMS:
            for b in BITS:
                rr = [ARM[(task, beta, acct, lam, arm, b, s)] for s in TUNE]
                c = sum(cnt(r['val'], NV[task]) for r in rr)
                out.append(dict(lam=lam, arm=arm, b=b, count=c, mval=c / (3 * NV[task]),
                                mbytes=float(np.mean([r['bytes'] for r in rr])), order=ARMS.index(arm) * 3 + BITS.index(b)))
    return out


def same_pipe(a, c):
    f = lambda x: ('seed-q' if (x['arm'] == 'seedA-q' and x['lam'] == 0) else x['arm'], x['lam'], x['b'])
    return f(a) == f(c)


def pick(cands, same=None):
    rk = sorted(cands, key=lambda c: (-c['count'], c['lam'], c['mbytes'], c['order']))
    p = rk[0]
    ru = next((c for c in rk[1:] if not (same and same(p, c))), None)
    gap = 100 * (p['mval'] - ru['mval']) if ru else None
    return p, ru, gap, (ru is not None and gap <= 0.1 + 1e-9)


def small_cands(task, beta, acct):
    out = []
    for kind in KINDS:
        w = WID[(task, beta, acct, kind)]
        nbytes = small_bytes_own(task, w, kind, acct)
        for lr in LRS:
            for stp in STEPS:
                for lam in LAMS:
                    rr = [TS[(task, w, lr, lam, s, stp)] for s in TUNE]
                    key = 'val_small' if kind == 'small' else 'val_q8'
                    c = sum(cnt(r[key], NV[task]) for r in rr)
                    out.append(dict(kind=kind, width=w, lr=lr, steps=stp, lam=lam, count=c, mval=c / (3 * NV[task]),
                                    mbytes=nbytes, order=(KINDS.index(kind) * 3 + LRS.index(lr)) * 3 + STEPS.index(stp)))
    return out


CFILT = {'best': lambda c: True, 'best_seed': lambda c: c['arm'] in ('seed-q', 'seedA-q'),
         'best_noseed': lambda c: c['arm'] == 'W-q', 'best_W-q': lambda c: c['arm'] == 'W-q',
         'best_seed-q': lambda c: c['arm'] == 'seed-q', 'best_seedA-q': lambda c: c['arm'] == 'seedA-q'}
SFILT = {'best': lambda c: True, 'best_lam0': lambda c: c['lam'] == 0, 'best_small': lambda c: c['kind'] == 'small',
         'best_small-q8': lambda c: c['kind'] == 'small-q8'}
MYC, MYS = {}, {}
agree_c = agree_s = 0
ties_c, ties_s = [], []
for task in TASKS:
    for beta in BETAS:
        for acct in ACCTS:
            cc = comp_cands(task, beta, acct)
            for name, f in CFILT.items():
                p, ru, gap, near = pick([c for c in cc if f(c)], same_pipe)
                MYC[(task, beta, acct, name)] = (p, ru, gap, near)
                rp = CPICK[(task, beta, acct, name)]
                ok = (rp['lam'], rp['arm'], rp['b'], rp['count'], rp['near_tie']) == (p['lam'], p['arm'], p['b'],
                                                                                    p['count'], near)
                ok = ok and ((rp['runner'] is None and ru is None) or (
                    (rp['runner']['lam'], rp['runner']['arm'], rp['runner']['b']) == (ru['lam'], ru['arm'], ru['b'])))
                agree_c += ok
                if ru is not None and ru['count'] == p['count']:
                    ties_c.append((task, BN[beta], acct, name, (p['lam'], p['arm'], p['b'], p['mbytes']),
                                   (ru['lam'], ru['arm'], ru['b'], ru['mbytes'])))
            sc = small_cands(task, beta, acct)
            for name, f in SFILT.items():
                p, ru, gap, near = pick([c for c in sc if f(c)])
                MYS[(task, beta, acct, name)] = (p, ru, gap, near)
                rp = SPICK[(task, beta, acct, name)]
                ok = (rp['small_kind'], rp['width'], rp['lr'], rp['steps'], rp['lam'], rp['count'], rp['near_tie']) == \
                    (p['kind'], p['width'], p['lr'], p['steps'], p['lam'], p['count'], near)
                ok = ok and ((rp['runner'] is None and ru is None) or (
                    tuple(rp['runner'][k] for k in ('kind', 'width', 'lr', 'steps', 'lam')) ==
                    tuple(ru[k] for k in ('kind', 'width', 'lr', 'steps', 'lam'))))
                agree_s += ok
                if ru is not None and ru['count'] == p['count']:
                    ties_s.append((task, BN[beta], acct, name, (p['kind'], p['lr'], p['steps'], p['lam']),
                                   (ru['kind'], ru['lr'], ru['steps'], ru['lam'])))
say(f'- compression picks (pick, count, runner-up, near-tie flag) agree: {agree_c}/{len(CPICK)}')
say(f'- rival picks agree: {agree_s}/{len(SPICK)}')
cmp('comp picks agree', agree_c, 108)
cmp('rival picks agree', agree_s, 72)
say(f'- exact count ties between pick and runner-up (decided by the tie rule): compression {len(ties_c)}, rival '
    f'{len(ties_s)}')
for t in ties_c:
    say('  comp tie', t)
for t in ties_s:
    say('  rival tie', t)
ntc = sum(v[3] for v in MYC.values())
nts = sum(v[3] for v in MYS.values())
cmp('near ties compression', ntc, 12)
cmp('near ties rival', nts, 17)
# float-rule alternative: does a float mean comparison ever pick something else? (E8b's audit)
alt = 0
for task in TASKS:
    for beta in BETAS:
        for acct in ACCTS:
            cc = comp_cands(task, beta, acct)
            for c in cc:
                rr = [ARM[(task, beta, acct, c['lam'], c['arm'], c['b'], s)] for s in TUNE]
                c['fmean'] = float(np.mean([r['val'] for r in rr]))
            for name, f in CFILT.items():
                sub = [c for c in cc if f(c)]
                fb = max(sub, key=lambda c: (c['fmean'], -c['lam'], -c['mbytes'], -c['order']))
                p = MYC[(task, beta, acct, name)][0]
                if (fb['lam'], fb['arm'], fb['b']) != (p['lam'], p['arm'], p['b']):
                    alt += 1
say(f'- compression picks that a float-mean rule (same tie order) would change: {alt}')

# ============================================================================= E. tables
say('\n## E. RESULT tables regenerated and compared')
TXT = open(os.path.join(ROOT, 'RESULT_E9.md')).read().splitlines()


def md_tables():
    tabs, cur = [], None
    for line in TXT:
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if cur is None:
                cur = [cells, []]
            elif set(''.join(cells)) <= set('-'):
                continue
            else:
                cur[1].append(cells)
        else:
            if cur is not None:
                tabs.append(cur)
            cur = None
    return tabs


TABS = md_tables()


def table(head_start):
    for h, rows in TABS:
        if ' | '.join(h).startswith(head_start):
            return h, rows
    raise KeyError(head_start)


def tests(rows):
    return np.array([r['test'] for r in rows])


def comp_rows(task, beta, acct, p):
    return [ARM[(task, beta, acct, p['lam'], p['arm'], p['b'], s)] for s in FINAL]


def small_rows(task, p):
    return [SF[(task, p['kind'], p['width'], p['lr'], p['steps'], p['lam'], s)] for s in FINAL]


def he(which, task, beta, acct):
    if which == 'HE9':
        pa, pb = MYC[(task, beta, acct, 'best')][0], MYS[(task, beta, acct, 'best')][0]
        return pa, comp_rows(task, beta, acct, pa), pb, small_rows(task, pb)
    if which == 'HE10':
        pa, pb = MYC[(task, beta, acct, 'best_seed')][0], MYC[(task, beta, acct, 'best_noseed')][0]
        return pa, comp_rows(task, beta, acct, pa), pb, comp_rows(task, beta, acct, pb)
    pa, pb = MYS[(task, beta, acct, 'best')][0], MYS[(task, beta, acct, 'best_lam0')][0]
    return pa, small_rows(task, pa), pb, small_rows(task, pb)


def dci(ra, rb):
    return C.paired_ci(list(100 * (tests(ra) - tests(rb))))


RE_COMP = re.compile(r'\(lambda ([0-9e.-]+), `([\w-]+)`, b (\d)\)')
RE_SMALL = re.compile(r'`(small(?:-q8)?)` w (\d+), lr ([0-9.]+), (\d+) steps(?:, lambda ([0-9e.-]+))?')
RE_DIFF = re.compile(r'([+-]\d+\.\d)(?: \[([+-]\d+\.\d), ([+-]\d+\.\d)\])?(?: (\d+/10))?')
RE_MARK = re.compile(r'(WORKS|UNCLEAR|FAILS, HURTS|FAILS)')
PRED = {'HE9': {'digits10': 'WORKS', 'planted': 'FAILS', 'global': 'FAILS'},
        'HE10': {'digits10': 'UNCLEAR', 'planted': 'FAILS', 'global': 'FAILS'},
        'HE11': {'digits10': 'UNCLEAR', 'planted': 'UNCLEAR', 'global': 'UNCLEAR'}}


def cfg_of_cell(cell, prev=None):
    m = RE_COMP.search(cell)
    if m:
        return ('comp', LAMSTR[m.group(1)], m.group(2), int(m.group(3)))
    m = RE_SMALL.search(cell)
    if m:
        return ('small', m.group(1), int(m.group(2)), float(m.group(3)), int(m.group(4)),
                LAMSTR[m.group(5)] if m.group(5) else 0.0)
    if 'same configuration' in cell:
        return prev
    raise ValueError(cell)


def my_cfg(p):
    if 'arm' in p:
        return ('comp', p['lam'], p['arm'], p['b'])
    return ('small', p['kind'], p['width'], p['lr'], p['steps'], p['lam'])


ntab = 0
PRIMARY = {}
for which, head in (('HE9', 'task | compression pick'), ('HE10', 'task | seed-using pick'),
                    ('HE11', 'task | rival with lambda search')):
    h, rows = table(head)
    for row in rows:
        task = row[0]
        pa, ra, pb, rb = he(which, task, 0.05, 'all')
        ci = dci(ra, rb)
        m = mark(ci)
        PRIMARY[(which, task)] = (ci, m)
        ca = cfg_of_cell(row[1])
        cb = cfg_of_cell(row[3], ca)
        cmp(f'{which} {task} pick A', ca, my_cfg(pa))
        cmp(f'{which} {task} pick B', cb, my_cfg(pb))
        cmp(f'{which} {task} test A', row[2], f'{tests(ra).mean():.3f}')
        cmp(f'{which} {task} test B', row[4], f'{tests(rb).mean():.3f}')
        cmp(f'{which} {task} diff', row[5], fci(ci))
        cmp(f'{which} {task} mark', row[6].strip('*'), m)
        cmp(f'{which} {task} met', row[7], 'yes' if word(m) == PRED[which][task] else 'no')
        say(f'- {which} {task}: {my_cfg(pa)} {tests(ra).mean():.4f} vs {my_cfg(pb)} {tests(rb).mean():.4f}: '
            f'{fci(ci)} {m} (pred {PRED[which][task]})')
        ntab += 7

# 4.1
h, rows = table('accounting | beta | task | HE9 | HE10')
seen = set()
for row in rows:
    acct, beta, task = row[0], BNR[row[1]], row[2]
    seen.add((acct, beta, task))
    for j, which in ((3, 'HE9'), (4, 'HE10'), (5, 'HE11')):
        pa, ra, pb, rb = he(which, task, beta, acct)
        ci = dci(ra, rb)
        m = mark(ci)
        cell = row[j]
        md = RE_DIFF.search(cell)
        mm = RE_MARK.search(cell)
        got_mean, got_lo, got_hi = md.group(1), md.group(2), md.group(3)
        cmp(f'4.1 {acct} {row[1]} {task} {which} mean', got_mean, f"{ci['mean']:+.1f}")
        if got_lo is not None:
            cmp(f'4.1 {acct} {row[1]} {task} {which} CI', (got_lo, got_hi), (f"{ci['lo']:+.1f}", f"{ci['hi']:+.1f}"))
        else:
            same = my_cfg(pa) == my_cfg(pb)
            cmp(f'4.1 {acct} {row[1]} {task} {which} "same pick"', ('same pick' in cell, same), (True, True))
        cmp(f'4.1 {acct} {row[1]} {task} {which} mark', mm.group(1), m)
        ntab += 3
cmp('4.1 rows', len(seen), 15)

# tallies over 18 cells
say('\n### Tallies over the 18 cells')
CELLS = [(a, b, t) for a in ACCTS for b in BETAS for t in TASKS]
for which in ('HE9', 'HE10', 'HE11'):
    bt = defaultdict(Counter)
    for acct, beta, task in CELLS:
        pa, ra, pb, rb = he(which, task, beta, acct)
        bt[task][mark(dci(ra, rb))] += 1
    say(f'- {which}: ' + '; '.join(f'{t} {dict(bt[t])}' for t in TASKS))
    if which == 'HE9':
        cmp('HE9 planted+global HURTS', bt['planted']['FAILS, HURTS'] + bt['global']['FAILS, HURTS'], 12)
        cmp('HE9 digits10 tally', dict(bt['digits10']), {'FAILS, HURTS': 1, 'UNCLEAR': 3, 'WORKS': 1, 'FAILS': 1})
    if which == 'HE10':
        tot = sum(bt.values(), Counter())
        cmp('HE10 WORKS', tot['WORKS'], 2)
        cmp('HE10 UNCLEAR', tot['UNCLEAR'], 2)
        cmp('HE10 FAILS word', tot['FAILS'] + tot['FAILS, HURTS'], 14)
        cmp('HE10 HURTS (all on global)', (tot['FAILS, HURTS'], bt['global']['FAILS, HURTS']), (2, 2))
    if which == 'HE11':
        cmp('HE11 digits10 WORKS', bt['digits10']['WORKS'], 4)
        same = sum(my_cfg(MYS[(t, b, a, 'best')][0]) == my_cfg(MYS[(t, b, a, 'best_lam0')][0]) for a, b, t in CELLS)
        cmp('HE11 cells where lambda search picks lambda 0', same, 7)
# near-tie mark-word changes
say('\n### Near-tie runner-ups that change the mark word')
changes = []
for which in ('HE9', 'HE10', 'HE11'):
    fam = {'HE9': ('comp', 'small'), 'HE10': ('comp', 'comp'), 'HE11': ('small', 'small')}[which]
    for acct, beta, task in CELLS:
        pa, ra, pb, rb = he(which, task, beta, acct)
        m = mark(dci(ra, rb))
        keys = {'HE9': ('best', 'best'), 'HE10': ('best_seed', 'best_noseed'), 'HE11': ('best', 'best_lam0')}[which]
        for side in (0, 1):
            tab = MYC if fam[side] == 'comp' else MYS
            p, ru, gap, near = tab[(task, beta, acct, keys[side])]
            if not near:
                continue
            rr = comp_rows(task, beta, acct, ru) if fam[side] == 'comp' else small_rows(task, ru)
            ci2 = dci(rr, rb) if side == 0 else dci(ra, rr)
            m2 = mark(ci2)
            say(f'- {which} {acct} {BN[beta]} {task} side {"AB"[side]}: {m} -> {m2} ({fci(ci2)})')
            if word(m2) != word(m):
                changes.append((which, acct, BN[beta], task, 'AB'[side], m, m2))
say(f'- mark-word changes: {len(changes)} readings in {len(set(c[:4] for c in changes))} cells')
cmp('near-tie mark-word change readings', len(changes), 5)
cmp('near-tie mark-word change cells', len(set(c[:4] for c in changes)), 4)
primary_changes = [c for c in changes if c[1] == 'all' and c[2] == '0.05']
cmp('primary-cell mark changes by a near tie', len(primary_changes), 0)

# 4.3 dense
h, rows = table('task | lambda 0 | 1e-3')
for row in rows:
    task = row[0]
    for j, lam in enumerate(LAMS):
        rr = [NET[(task, lam, s)] for s in FINAL]
        mt = np.mean([r['test'] for r in rr])
        col = sum(r['test'] < CHANCE[task] + 0.10 for r in rr)
        cell = row[j + 1]
        cmp(f'4.3 {task} {lamstr(lam)}', cell.split(' ')[0], f'{mt:.3f}')
        mm = re.search(r'\((\d+)/10 collapsed\)', cell)
        cmp(f'4.3 {task} {lamstr(lam)} collapsed', int(mm.group(1)) if mm else 0, col)
        ntab += 2

# 4.4
h, rows = table('task | beta | `W-q` | `seed-q`')
for row in rows:
    tasks = ['planted', 'global'] if row[0] == 'planted, global' else [row[0]]
    task, beta = row[0], BNR[row[1]]
    vals = []
    for a in ARMS:
        p = MYC[(task, beta, 'all', f'best_{a}')][0]
        vals.append(f'{tests(comp_rows(task, beta, "all", p)).mean():.3f}')
    for k in KINDS:
        p = MYS[(task, beta, 'all', f'best_{k}')][0]
        vals.append(f'{tests(small_rows(task, p)).mean():.3f}')
    vals.append(f"{np.mean([NET[(task, 0.0, s)]['test'] for s in FINAL]):.3f}")
    for j, v in enumerate(vals):
        cmp(f'4.4 {task} {row[1]} col {h[j + 2]}', row[j + 2], v)
        ntab += 1

# 4.5
h, rows = table('task | lambda | `W-q`')
for row in rows:
    task, lam = row[0], LAMSTR[row[1]]
    cc = comp_cands(task, 0.05, 'all')
    for j, a in enumerate(ARMS):
        p = sorted([c for c in cc if c['arm'] == a and c['lam'] == lam],
                   key=lambda c: (-c['count'], c['lam'], c['mbytes'], c['order']))[0]
        cmp(f'4.5 {task} {row[1]} {a}', row[j + 2], f'{tests(comp_rows(task, 0.05, "all", p)).mean():.3f}')
        ntab += 1
# planted/global at 3e-2 (omitted from the RESULT table, described as "near chance for every arm")
for task in ('planted', 'global'):
    cc = comp_cands(task, 0.05, 'all')
    v = []
    for a in ARMS:
        p = sorted([c for c in cc if c['arm'] == a and c['lam'] == 3e-2],
                   key=lambda c: (-c['count'], c['lam'], c['mbytes'], c['order']))[0]
        v.append(f'{a} {tests(comp_rows(task, 0.05, "all", p)).mean():.3f}')
    say(f'- 4.5 {task} lambda 3e-2 (not in the RESULT table; "near chance for every arm"): ' + ', '.join(v))
cc = comp_cands('digits10', 0.05, 'all')
wq = {lam: sorted([c for c in cc if c['arm'] == 'W-q' and c['lam'] == lam],
                  key=lambda c: (-c['count'], c['lam'], c['mbytes'], c['order']))[0] for lam in LAMS}
g = 100 * (tests(comp_rows('digits10', 0.05, 'all', wq[1e-2])).mean() - tests(comp_rows('digits10', 0.05, 'all', wq[0.0])).mean())
cmp('4.5 W-q digits10 gain 0 -> 1e-2', f'{g:.1f}', '11.9')

# 5 costs (primary cell)
h, rows = table('task | pick | bytes all-bytes')
lab = {('digits10', 0): ('comp', 'best'), ('digits10', 1): ('comp', 'best_seed'), ('digits10', 2): ('small', 'best'),
       ('digits10', 3): ('small', 'best_lam0'), ('planted', 0): ('comp', 'best'), ('planted', 1): ('comp', 'best_noseed'),
       ('planted', 2): ('small', 'best'), ('global', 0): ('comp', 'best'), ('global', 1): ('comp', 'best_seed'),
       ('global', 2): ('small', 'best')}
idx = Counter()
for row in rows:
    task = row[0]
    fam, name = lab[(task, idx[task])]
    idx[task] += 1
    if fam == 'comp':
        p = MYC[(task, 0.05, 'all', name)][0]
        m = re.search(r'\(([0-9e.-]+), `([\w-]+)`, b (\d)\)', row[1])
        cmp(f'5 {task} {name} cfg', (LAMSTR[m.group(1)], m.group(2), int(m.group(3))), (p['lam'], p['arm'], p['b']))
        rr = comp_rows(task, 0.05, 'all', p)
        cmp(f'5 {task} {name} bytes all', row[2], f"{np.mean([r['bytes_all'] for r in rr]):.1f}")
        cmp(f'5 {task} {name} bytes weights', row[3], f"{np.mean([r['bytes_weights'] for r in rr]):.1f}")
        mr = ', '.join(f'{x:.1f}' for x in np.mean([r['ranks'] for r in rr], axis=0))
        if row[5] != 'the same ranks':
            cmp(f'5 {task} {name} ranks', row[5], mr)
        else:
            pb = MYC[(task, 0.05, 'all', 'best')][0]
            rb = comp_rows(task, 0.05, 'all', pb)
            cmp(f'5 {task} {name} same ranks', all(x['ranks'] == y['ranks'] for x, y in zip(rr, rb)), True)
        cmp(f'5 {task} {name} steps', row[6].split(' ')[0], str(RECIPE[task][1]))
    else:
        p = MYS[(task, 0.05, 'all', name)][0]
        m = re.search(r'`(small(?:-q8)?)` w (\d+)', row[1])
        cmp(f'5 {task} {name} cfg', (m.group(1), int(m.group(2))), (p['kind'], p['width']))
        mp = re.search(r'\((\d+) parameters\)', row[1])
        sh = shapes_of(task, p['width'])
        if mp:
            cmp(f'5 {task} {name} params', int(mp.group(1)), sum(a * b for a, b in sh) + sum(a for a, _ in sh))
        cmp(f'5 {task} {name} bytes all', row[2], str(small_bytes_own(task, p['width'], p['kind'], 'all')))
        cmp(f'5 {task} {name} bytes weights', row[3], str(small_bytes_own(task, p['width'], p['kind'], 'weights')))
        cmp(f'5 {task} {name} steps', row[6], str(p['steps']))
    cmp(f'5 {task} budget', row[4], str(budget(task, 0.05)))
    ntab += 5

# widths table
h, rows = table('task | beta | `small` all')
for row in rows:
    tasks = ['planted', 'global'] if row[0].startswith('planted') else [row[0]]
    beta = BNR[row[1]]
    for task in tasks:
        cells = []
        for kind in KINDS:
            for acct in ACCTS:
                w = WID[(task, beta, acct, kind)]
                bts = small_bytes_own(task, w, kind, acct)
                cells.append((w, bts))
        for j, (w, bts) in enumerate(cells):
            cell = row[j + 2]
            m = re.match(r'(\d+) \((\d+)(?: / (\d+))?\)', cell)
            cmp(f'widths {task} {row[1]} col {h[j + 2]}', (int(m.group(1)), int(m.group(2))), (w, bts))
            if m.group(3):
                cmp(f'widths {task} {row[1]} budget', int(m.group(3)), budget(task, beta))
            ntab += 1
say(f'\n- table cells compared: {ntab}')

# ============================================================================= F. built-in checks against references
say('\n## F. Built-in checks re-done against the reference records')
e8b = {}
for f in ('e8b_final', 'e8b_tune'):
    for r in res(f):
        if r.get('kind') == 'arm' and r['mode'] == 'weights' and r['arm'] in ('q3-refit', 'q4-refit', 'q8-refit'):
            e8b[(r['task'], r['seed'], r['beta'], int(r['arm'][1]))] = r
n1 = ok1 = 0
for (task, beta, acct, lam, arm, b, seed), r in ARM.items():
    if lam == 0 and arm == 'seed-q' and acct == 'weights' and seed in FINAL:
        ref = e8b[(task, seed, beta, b)]
        n1 += 1
        ok1 += (r['ranks'], r['bytes'], r['val'], r['test']) == (ref['ranks'], ref['bytes'], ref['val'], ref['test'])
say(f'- check 1 (lambda 0 seed-q weights = E8b q{{b}}-refit, final seeds, all betas, b 3/4/8): {ok1}/{n1}')
cmp('check 1 all', (ok1, n1), (270, 270))
n1r = sum(1 for (t, beta, a, l, arm, b, s) in ARM if l == 0 and arm == 'seed-q' and a == 'weights' and s in FINAL
          and beta == 0.05 and b in (4, 8))
cmp('check 1 required rows', n1r, 60)
n1t = ok1t = 0
for (task, beta, acct, lam, arm, b, seed), r in ARM.items():
    if lam == 0 and arm == 'seed-q' and acct == 'weights' and seed in TUNE:
        ref = e8b[(task, seed, beta, b)]
        n1t += 1
        ok1t += (r['ranks'], r['bytes'], r['val']) == (ref['ranks'], ref['bytes'], ref['val'])
cmp('check 1 tuning', (ok1t, n1t), (81, 81))
e8a, e7a = {}, {}
for f in ('e8a_sgd_a', 'e8a_sgd_b'):
    for r in res(f):
        if r.get('kind') == 'net':
            e8a[(r['task'], r['lam'], r['seed'])] = r
for f in ('e7a_runs_recipe', 'e7a_runs_a'):
    for r in res(f):
        if r.get('kind') == 'net' and r['width'] == 64 and r['lr'] == RECIPE[r['task']][0] and \
                r['steps'] == RECIPE[r['task']][1]:
            e7a[(r['task'], r['wd'], r['seed'])] = r
ok8 = ok7 = okv = okvt = 0
for (task, lam, seed), r in NET.items():
    if seed in FINAL:
        ok8 += r['test'] == e8a[(task, lam, seed)]['test']
        ok7 += r['test'] == e7a[(task, lam, seed)]['test']
        okv += r['val'] == e8a[(task, lam, seed)]['val']
    else:
        okvt += r['val'] == e8a[(task, lam, seed)]['val']
cmp('check 2 E8a test', ok8, 120)
cmp('check 2 E7a test', ok7, 120)
cmp('check 2 E8a val final', okv, 120)
cmp('check 2 E8a val tuning', okvt, 36)
e7f, e7t = {}, {}
for r in res('e7b_small'):
    kind = 'small' if r.get('arm') == 'small-dense' else 'small-q8'
    if r.get('kind') == 'final' and r['beta'] == 0.05:
        e7f[(r['task'], kind, r['width'], r['lr'], r['steps'], r['seed'])] = r
    if r.get('kind') == 'tune_seed':
        e7t[(r['task'], kind, r['width'], r['lr'], r['steps'], r['seed'])] = r['val']
n4 = ok4 = 0
for (task, kind, w, lr, stp, lam, seed), r in SF.items():
    ref = e7f.get((task, kind, w, lr, stp, seed)) if lam == 0 else None
    if ref is not None:
        n4 += 1
        ok4 += (r['val'], r['test']) == (ref['val'], ref['test'])
cmp('check 4 final', (ok4, n4), (60, 60))
n4t = ok4t = 0
for (task, w, lr, lam, seed, stp), r in TS.items():
    if lam != 0:
        continue
    for kind, key in (('small', 'val_small'), ('small-q8', 'val_q8')):
        ref = e7t.get((task, kind, w, lr, stp, seed))
        if ref is not None:
            n4t += 1
            ok4t += ref == r[key]
cmp('check 4 tuning', (ok4t, n4t), (486, 486))
nest = [r for r in st if r['kind'] == 'nest_check']
cmp('nest check', [r['match'] for r in nest], [True])

# ============================================================================= G. prose
say('\n## G. Prose numbers')
p, ru, gap, near = MYC[('digits10', 0.05, 'all', 'best')]
cmp('HE9 d10 comp tie counts', (p['count'], ru['count']), (1047, 1047))
cmp('HE9 d10 comp tie bytes', (p['mbytes'], ru['mbytes']), (4194.0, 4202.0))
cmp('HE9 d10 comp runner-up', (ru['lam'], ru['arm'], ru['b']), (1e-2, 'seedA-q', 4))
rrA = comp_rows('digits10', 0.05, 'all', ru)
_, _, pb, rb = he('HE9', 'digits10', 0.05, 'all')
cmp('HE9 d10 with comp runner-up', fci(dci(rrA, rb)), '+0.1 [-0.5, +0.9] 4/10')
q, rq, gq, nq = MYS[('digits10', 0.05, 'all', 'best')]
cmp('HE9 d10 rival runner-up', (rq['kind'], rq['width'], rq['lr'], rq['steps'], rq['lam'], q['count'] - rq['count']),
    ('small-q8', 20, 0.01, 2000, 1e-2, 1))
pa, ra, _, _ = he('HE9', 'digits10', 0.05, 'all')
cmp('HE9 d10 with rival runner-up', fci(dci(ra, small_rows('digits10', rq))), '+0.0 [-0.8, +0.8] 7/10')
q0, rq0, _, _ = MYS[('digits10', 0.05, 'all', 'best_lam0')]
cmp('HE11 d10 runner-up A', fci(dci(small_rows('digits10', rq), small_rows('digits10', q0)))[:22], '+1.7 [+1.1, +2.4] 9/10')
cmp('HE11 d10 runner-up B', fci(dci(small_rows('digits10', q), small_rows('digits10', rq0)))[:22], '+1.4 [+0.7, +2.0] 9/10')
cmp('unused rival bytes planted/global 0.05', budget('planted', 0.05) - small_bytes_own('planted', 11, 'small', 'all'), 461)
pa, ra, pb, rb = he('HE10', 'digits10', 0.05, 'all')
cmp('HE10 d10 same ranks', sum(x['ranks'] == y['ranks'] for x, y in zip(ra, rb)), 10)
cmp('HE10 d10 mean ranks', ', '.join(f'{x:.1f}' for x in np.mean([r['ranks'] for r in ra], axis=0)),
    '14.2, 5.4, 5.3, 5.3, 5.3, 7.0')
cmp('HE10 near ties at primary cell', sum(MYC[(t, 0.05, 'all', k)][3] for t in TASKS
                                          for k in ('best_seed', 'best_noseed')), 0)
# 4.2 summary
cp = [MYC[(t, b, a, 'best')][0] for a, b, t in CELLS]
cmp('4.2 comp best lambda counts', dict(Counter(lamstr(p['lam']) for p in cp)), {'0': 12, '1e-2': 4, '1e-3': 2})
cmp('4.2 decay picked by task', dict(Counter(p_t for (a, b, p_t), p in zip(CELLS, cp) if p['lam'] > 0)),
    {'digits10': 5, 'planted': 1})
pl = [(a, BN[b]) for (a, b, t), p in zip(CELLS, cp) if t == 'planted' and p['lam'] > 0]
cmp('4.2 planted decay cell', pl, [('all', '1/32')])
cmp('4.2 arms', dict(Counter(p['arm'] for p in cp)), {'W-q': 13, 'seed-q': 4, 'seedA-q': 1})
cmp('4.2 bits', dict(Counter(p['b'] for p in cp)), {8: 10, 4: 7, 3: 1})
cs = [MYC[(t, b, a, 'best_seed')][0] for a, b, t in CELLS]
cmp('4.2 seed-q lam0', sum(p['arm'] == 'seed-q' and p['lam'] == 0 for p in cs), 11)
sA = [(a, BN[b], t) for (a, b, t), p in zip(CELLS, cs) if p['arm'] == 'seedA-q']
say(f'- seedA-q best_seed cells: {sA}')
cmp('4.2 seedA-q count', len(sA), 7)
sp = [MYS[(t, b, a, 'best')][0] for a, b, t in CELLS]
cmp('4.2 digits10 rivals small-q8 with decay', sum(p['kind'] == 'small-q8' and p['lam'] in (1e-3, 1e-2)
                                                  for (a, b, t), p in zip(CELLS, sp) if t == 'digits10'), 6)
pg = [p for (a, b, t), p in zip(CELLS, sp) if t != 'digits10']
cmp('4.2 pg rivals fp32', sum(p['kind'] == 'small' for p in pg), 12)
cmp('4.2 pg lambdas', dict(Counter(lamstr(p['lam']) for p in pg)), {'0': 7, '1e-3': 5})
cmp('4.2 steps 8000', sum(p['steps'] == 8000 for p in sp), 8)
cmp('4.2 corner', sum(p['steps'] == 8000 and p['lr'] == 0.01 for p in sp), 3)
# 4.6
for task, want_c, want_s in (('digits10', '+0.6 [+0.2, +1.1]', '+0.5 [-0.3, +1.2]'),
                             ('planted', '-2.1 [-3.3, -1.1]', '+3.1 [+2.0, +4.2]'),
                             ('global', '+2.3 [+1.6, +2.9]', '+3.5 [+3.1, +3.9]')):
    dense = [NET[(task, 0.0, s)] for s in FINAL]
    pa, ra, pb, rb = he('HE9', task, 0.05, 'all')
    cmp(f'4.6 {task} comp - dense', fci(dci(ra, dense), False), want_c)
    cmp(f'4.6 {task} rival - dense', fci(dci(rb, dense), False), want_s)
e8bp = {r['task']: r for r in res('e8b_final') if r.get('kind') == 'pick' and r['mode'] == 'weights' and r['beta'] == 0.05}
e8bt = {(r['task'], r['arm'], r['seed']): r['test'] for r in res('e8b_final')
        if r.get('kind') == 'arm' and r['mode'] == 'weights' and r['beta'] == 0.05}
for task, want in (('digits10', '+1.6 [+0.9, +2.3] 8/10'), ('planted', '+0.0'), ('global', '+0.2 [-0.0, +0.4]')):
    p = MYC[(task, 0.05, 'weights', 'best')][0]
    ra = comp_rows(task, 0.05, 'weights', p)
    rb = [{'test': e8bt[(task, e8bp[task]['he8_best'], s)]} for s in FINAL]
    ci = dci(ra, rb)
    got = fci(ci) if want.endswith('/10') else (fci(ci, False) if '[' in want else f"{ci['mean']:+.1f}")
    cmp(f'4.6 {task} E9 weights best - E8b HE8', got, want)
p = MYC[('global', 0.05, 'all', 'best')][0]
rr = comp_rows('global', 0.05, 'all', p)
cmp('4.6 global comp tuning/final val/test', (f"{p['mval']:.3f}", f"{np.mean([r['val'] for r in rr]):.3f}",
                                              f"{tests(rr).mean():.3f}"), ('0.922', '0.912', '0.910'))
q = MYS[('global', 0.05, 'all', 'best')][0]
rq = small_rows('global', q)
cmp('4.6 global rival tuning/final val', (f"{q['mval']:.3f}", f"{np.mean([r['val'] for r in rq]):.3f}"),
    ('0.922', '0.926'))
cmp('4.6 global answers apart', q['count'] - p['count'], 2)
# 4.1 prose: 1/32 d10 biases share; collapsed rival
q = MYS[('digits10', 0.1, 'all', 'best')][0]
rq = small_rows('digits10', q)
col = [r['seed'] for r in rq if r['test'] < 0.2]
cmp('digits10 all 0.1 rival collapsed seeds', col, [0, 2, 5, 7])
cmp('digits10 all 0.1 rival cfg', (q['kind'], q['width'], q['lr'], q['steps'], q['lam']), ('small-q8', 33, 0.1, 2000, 1e-3))
q = MYS[('global', 0.05, 'all', 'best_small-q8')][0]
rq = small_rows('global', q)
cmp('global all 0.05 small-q8 own pick collapsed seeds', (q['lr'], [r['seed'] for r in rq if r['test'] < 0.6]),
    (0.1, [1, 4, 9]))
# section 6
nets = list(NET.values())
cmp('non-finite base nets', sum(not r['finite'] for r in nets), 0)
tr = [r for r in st if r['kind'] == 'tune_run']
nf = [(r['task'], r['width'], r['lr'], r['lam'], r['seed']) for r in tr if not r['finite']]
say(f'- non-finite rival tuning runs: {nf}')
cmp('non-finite rival tuning runs', (len(nf), len(tr)), (1, 1044))
fr = [r for r in sfin if r['kind'] == 'final']
cmp('rival final rows / non-finite', (len(fr), sum(not r['finite'] for r in fr)), (520, 0))
col = sorted((r['task'], r['small_kind'], r['width'], r['lr'], r['steps'], r['lam'], r['seed']) for r in fr
             if r['test'] < CHANCE[r['task']] + 0.10)
say(f'- collapsed rival final rows: {len(col)} {col}')
cmp('collapsed rival final rows', len(col), 9)
coln = sorted((t, l, s) for (t, l, s), r in NET.items() if s in FINAL and r['test'] < CHANCE[t] + 0.10)
cmp('collapsed final nets', coln, sorted([('planted', 3e-2, s) for s in (2, 6, 7, 9)] + [('global', 1e-2, 0),
                                                                                    ('global', 1e-2, 8)] +
                                         [('global', 3e-2, s) for s in FINAL]))
colt = sorted((t, l, s) for (t, l, s), r in NET.items() if s in TUNE and r['val'] < CHANCE[t] + 0.10)
cmp('collapsed tuning nets', colt, sorted([('planted', 3e-2, 100), ('planted', 3e-2, 102), ('global', 1e-2, 100)] +
                                          [('global', 3e-2, s) for s in TUNE]))
# picks never use a collapsing lambda
cmp('picks at a collapsing lambda (planted 3e-2, global 1e-2 / 3e-2)',
    sum(1 for (t, b, a, n), v in MYC.items() if n in ('best', 'best_seed', 'best_noseed') and
        ((t == 'planted' and v[0]['lam'] == 3e-2) or (t == 'global' and v[0]['lam'] >= 1e-2))), 0)
# costs
cmp('compute: rival tuning CPU-min', f"{sum(r['secs'] for r in tr) / 60:.1f}", '24.1')
uniq = {(r['task'], r['width'], r['lr'], r['steps'], r['lam'], r['seed']): r for r in fr}
cmp('compute: rival final trainings', len(uniq), 500)
cmp('compute: rival final CPU-min', f"{sum(r['secs'] for r in uniq.values()) / 60:.1f}", '7.9')
cmp('compute: base-net CPU-min', f"{sum(r['train_s'] for r in nets) / 60:.1f}", '2.6')
cmp('compute: arm row median secs', f"{np.median([r['secs'] for r in ARM.values()]):.3f}", '0.003')
cmp('base nets', len(nets), 156)
nfj = len({(r['task'], r['width'], r['lr'], r['steps'], r['lam']) for r in fr})
cmp('final rival configurations', nfj, 50)

# HURTS consistency: every 'FAILS, HURTS' has CI upper < 0 and mean <= -0.5 (by construction), and every FAILS has
# upper < 0.5: re-derived above via mark().

say(f'\n## Summary\n- checks: {NCHECK[0]}; mismatches: {len(MISMATCH)}')
for m in MISMATCH:
    say('  -', m)
say('EXIT 0')
with open(os.path.join(HERE, 'recompute_out.txt'), 'w') as f:
    f.write('\n'.join(OUT) + '\n')
