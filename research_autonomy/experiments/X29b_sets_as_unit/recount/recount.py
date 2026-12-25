"""Blind recount of X29b (sets as the unit), written from research_autonomy/experiments/X29b_sets_as_unit/RULES.md v2 (commit 9f6e046) alone.
Imports read-only: x29_ledger (read_cut, read_whole, Ctx draws and refit) and e28_without_diode (best_const, FIXED8, OTHER). Writes only into recountb/."""
import gzip
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

T0 = time.process_time()
REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = REPO+'/research_autonomy'
SCR = '/private/tmp/claude-501/s/090657724405/scratchpad'
OUTD = SCR+'/recountb'
X22D, X25D = SCR+'/x22rec', SCR+'/x25rec'
sys.path.insert(0, RA+'/code/x12')
sys.path.insert(0, RA+'/experiments/X29_verdict_ledger/code')
import e28_without_diode as D   # noqa: E402
import x29_ledger as X          # noqa: E402

SEVEN = list(D.SEVEN); SEED, DRAWS, CONST = 20261223, 10000, .0407
M2, MA, UK, FG, UD, DPH, DP, DP1 = 'moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2', 'depthpro2_h', 'depthpro2', 'depth_pro'
OTHER = list(D.OTHER); FIXED8 = list(D.FIXED8); FIVE = [M2, MA, UK, FG, UD]; FOUR = [MA, UK, FG, UD]
AVG4 = [MA, FG, UD, UK]; AVG5 = [M2, FG, DP, UD, UK]; AVG5RUN = FIVE
assert len(OTHER) == 18 and M2 not in OTHER and len(FIXED8) == 8
from scipy import stats   # noqa: E402
T6 = float(stats.t.ppf(.975, 6))
CPU_MAX = 10*60
LOG = open(f'{OUTD}/run.log', 'w')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s+'\n'); LOG.flush()


def cpu(where):
    if time.process_time()-T0 > CPU_MAX: say(f'STOP: CPU limit at {where}'); raise SystemExit(3)


def sha(p):
    with open(p, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------------ inputs and checksums
def ref_sha(path):
    for ln in open(path):
        p = ln.split()
        if len(p) == 2 and p[1] == 'records.jsonl.gz' and len(p[0]) == 64: return p[0]
    return None


assert os.listdir(X22D) == ['records.jsonl.gz'] and os.listdir(X25D) == ['records.jsonl.gz']
h22, h25 = sha(X22D+'/records.jsonl.gz'), sha(X25D+'/records.jsonl.gz')
r22, r25 = ref_sha(RA+'/results/x22/SHA256.txt'), ref_sha(RA+'/results/x25/SHA256.txt')
say(f'x22 copy sha256 {h22} {"matches" if h22 == r22 else "DIFFERS"}; x25 copy sha256 {h25} {"matches" if h25 == r25 else "DIFFERS"}')
assert h22 == r22 and h25 == r25

e, ds, blk, fn = X.read_cut()
e.update(X.read_whole(X22D, ds, fn, e))
ctx = X.Ctx(ds, blk); W = ctx.w(SEED)
idx = {s: np.flatnonzero(ds == s) for s in SEVEN}; jj, P = {}, {}
for i, s in enumerate(SEVEN):
    _, j = np.unique(blk[idx[s]], return_inverse=True); jj[s] = j; P[s] = int(j.max())+1
    mine = np.random.default_rng([SEED, i]).multinomial(P[s], np.full(P[s], 1/P[s]), DRAWS)
    assert np.array_equal(mine, W[s][1:]) and (W[s][0] == 1).all() and W[s].shape == (DRAWS+1, P[s])
say('photos', len(ds), 'places', {s: P[s] for s in SEVEN})


# ------------------------------------------------------------------ scoring
def per_set(x, photos=False, keep=None):
    """(7, DRAWS+1): set mean of x, places equal (or photos equal), places redrawn with X22's draws; row 0 = data."""
    out = np.empty((7, DRAWS+1))
    for q, s in enumerate(SEVEN):
        v = x[idx[s]]; j = jj[s]
        if keep is not None: m = keep[idx[s]]; v, j = v[m], j[m]
        S = np.bincount(j, weights=v, minlength=P[s]); c = np.bincount(j, minlength=P[s]).astype(float)
        if photos: out[q] = (W[s]@S)/(W[s]@c)
        else: assert (c > 0).all(); out[q] = W[s]@(S/c)/P[s]
    return out


def place_mean(v, s):
    j = jj[s]; return float(np.mean(np.bincount(j, weights=v, minlength=P[s])/np.bincount(j, minlength=P[s])))


def col_abs(x, photos=False):
    ps = per_set(np.abs(x), photos); return ps.mean(0), ps[:, 0].copy()


OWN = {}; GATE_OWN = []


def col_own(fd, m, c):
    k = (fd, m, c)
    if k not in OWN:
        x = e[fd, m, c]; draws, first = ctx.refit(x, SEVEN, SEED, False)
        ks = {s: D.best_const(x, ds, blk, [t for t in SEVEN if t != s]) for s in SEVEN}
        per = np.array([place_mean(np.abs(x[idx[s]]+ks[s]), s) for s in SEVEN])
        GATE_OWN.append((fd, m, c, all(ks[s] == first[s] for s in SEVEN), abs(per.mean()-draws[0])))
        OWN[k] = (draws, per, ks); cpu('refit')
    return OWN[k][:2]


def cls_u(q): return 'ahead' if q[1] > 0 else 'behind' if q[2] < 0 else 'not shown'
def cls_d(lo, hi): return 'ahead' if hi < 0 else 'behind' if lo > 0 else 'not shown'
def pct(v): return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def compare(A, B):
    g = 100*(1-A[0]/B[0]); u = (float(g[0]), *pct(g[1:]))
    d = np.log(A[1]/B[1]); dm = d.mean(); sd = d.std(ddof=1); h = T6*sd/np.sqrt(7); hp = T6*sd*np.sqrt(1+1/7)
    st = (100*(1-np.exp(dm)), 100*(1-np.exp(dm+h)), 100*(1-np.exp(dm-h)))
    uc, sc, nc = cls_u(u), cls_d(dm-h, dm+h), cls_d(dm-hp, dm+hp)
    return dict(u=u, uc=uc, s=st, sc=sc, nc=nc, d=d, q7=uc in ('ahead', 'behind') and sc == 'not shown', con={uc, sc} == {'ahead', 'behind'},
                better=int((d < 0).sum()))


# ------------------------------------------------------------------ the 106 comparisons (R§3)
COL = {}


def ab(fd, m, c, photos=False):
    k = ('abs', fd, m, c, photos)
    if k not in COL: COL[k] = col_abs(e[fd, m, c], photos)
    return COL[k]


def pc(fd, c):
    k = ('pc', fd, c)
    if k not in COL: COL[k] = col_abs(e[fd, M2, c]+CONST)
    return COL[k]


def avg(fd, members, c, photos=False):
    k = ('avg', fd, tuple(members), c, photos)
    if k not in COL: COL[k] = col_abs(np.mean([e[fd, m, c] for m in members], 0), photos)
    return COL[k]


R = {}
for m in OTHER:
    R[f'cut/{m}/U'] = compare(ab('cut', m, 'U'), ab('cut', M2, 'U'))
    R[f'cut/{m}/U+c'] = compare(ab('cut', m, 'U'), pc('cut', 'U'))
    R[f'cut/{m}/own'] = compare(col_own('cut', m, 'U'), col_own('cut', M2, 'U'))
    R[f'cut/{m}/K'] = compare(ab('cut', m, 'K'), ab('cut', M2, 'K'))
R['cut/const/U'] = compare(pc('cut', 'U'), ab('cut', M2, 'U'))
R['cut/const/K'] = compare(pc('cut', 'K'), ab('cut', M2, 'K'))
R['cut/ownconst/U'] = compare(col_own('cut', M2, 'U'), ab('cut', M2, 'U'))
R['cut/avg4/U'] = compare(avg('cut', AVG4, 'U'), ab('cut', M2, 'U'))
R['cut/avg4/K'] = compare(avg('cut', AVG4, 'K'), ab('cut', M2, 'K'))
R['cut/avg4-MA/U'] = compare(avg('cut', AVG4, 'U'), ab('cut', MA, 'U'))
R['cut/avg5/U'] = compare(avg('cut', AVG5, 'U', True), ab('cut', M2, 'U', True))
R['cut/avg5/K'] = compare(avg('cut', AVG5, 'K', True), ab('cut', M2, 'K', True))
R['cut/avg5-MA/U'] = compare(avg('cut', AVG5, 'U', True), ab('cut', MA, 'U', True))
R['cut/avg5-DPH/U'] = compare(avg('cut', AVG5, 'U', True), ab('cut', DPH, 'U', True))
R['cut/avg5run-MA/U'] = compare(avg('cut', AVG5RUN, 'U'), ab('cut', MA, 'U'))
for m in FOUR:
    R[f'whole/{m}/U'] = compare(ab('whole', m, 'U'), ab('whole', M2, 'U'))
    R[f'whole/{m}/U+c'] = compare(ab('whole', m, 'U'), pc('whole', 'U'))
    R[f'whole/{m}/own'] = compare(col_own('whole', m, 'U'), col_own('whole', M2, 'U'))
    R[f'whole/{m}/K'] = compare(ab('whole', m, 'K'), ab('whole', M2, 'K'))
R['whole/const/U'] = compare(pc('whole', 'U'), ab('whole', M2, 'U'))
R['whole/const/K'] = compare(pc('whole', 'K'), ab('whole', M2, 'K'))
R['whole/ownconst/U'] = compare(col_own('whole', M2, 'U'), ab('whole', M2, 'U'))
R['whole/avg4/U'] = compare(avg('whole', AVG4, 'U'), ab('whole', M2, 'U'))
R['whole/avg4/K'] = compare(avg('whole', AVG4, 'K'), ab('whole', M2, 'K'))
R['whole/avg4-MA/U'] = compare(avg('whole', AVG4, 'U'), ab('whole', MA, 'U'))
R['whole/avg5run-MA/U'] = compare(avg('whole', AVG5RUN, 'U'), ab('whole', MA, 'U'))
assert len(R) == 106 and sum(k.startswith('cut/') for k in R) == 83
for m in OTHER: col_own('cut', m, 'U')   # all 19 cut runs refitted (already done above)
cpu('comparisons')

# ------------------------------------------------------------------ Gate S (R§7)
gate = []
MAP = {}
for m in OTHER: MAP[f'L01/{m}'] = f'cut/{m}/U'; MAP[f'L02/{m}'] = f'cut/{m}/U+c'; MAP[f'L03/{m}'] = f'cut/{m}/K'; MAP[f'L13/{m}'] = f'cut/{m}/own'
MAP.update({'L04/L04': 'cut/const/U', 'L05/L05': 'cut/ownconst/U', 'L06/L06': 'cut/const/K', 'L07/L07': 'whole/const/K', 'L12/L12': f'cut/{UK}/own',
            'L16/L16': f'whole/{MA}/U+c', 'L21/L21': f'whole/{UD}/U'})
for m in (MA, UK, FG): MAP[f'L08/{m}'] = f'whole/{m}/U'
for m in FOUR: MAP[f'L11/{m}'] = f'whole/{m}/K'
for m in (UD, UK, FG): MAP[f'L22/{m}'] = f'whole/{m}/U+c'
led = {}
for ln in open(RA+'/experiments/X29_verdict_ledger/ledger.csv'):
    p = ln.rstrip('\n').split(',')
    if len(p) >= 9 and p[3] == 'base' and p[0] in MAP and p[6] != '': led[p[0]] = tuple(map(float, p[6:9]))
assert set(led) == set(MAP), set(MAP)-set(led)
worst = max(max(abs(a-b) for a, b in zip(R[MAP[k]]['u'], led[k])) for k in MAP)
ok1 = worst <= 1e-4; gate.append(f'88 comparisons ({len(MAP)} ledger rows incl. L12=L13/unik3d) vs ledger.csv base: max diff {worst:.2e} -> {"ok" if ok1 else "FAIL"}')
S8 = {'cut/avg4/U': (29.7, 22.7, 36.4), 'whole/avg4/U': (24.4, 16.8, 31.5), 'cut/avg4/K': (7.3, -3.1, 15.8), 'whole/avg4/K': (11.4, 2.4, 18.9),
      'cut/avg4-MA/U': (11.5, 4.7, 17.5), 'whole/avg4-MA/U': (11.2, 3.9, 17.5), 'cut/avg5run-MA/U': (12.4, 7.4, 16.9), 'whole/avg5run-MA/U': (13.4, 8.2, 18.2)}
P51 = {'cut/avg5/U': 33.3, 'cut/avg5/K': 10.0, 'cut/avg5-MA/U': 15.6, 'cut/avg5-DPH/U': 12.8}
w2 = max(max(abs(a-b) for a, b in zip(R[k]['u'], v)) for k, v in S8.items()); w3 = max(abs(R[k]['u'][0]-v) for k, v in P51.items())
ok2 = w2 <= .1+1e-9 and w3 <= .1+1e-9
gate.append(f'S8 averages max diff {w2:.3f}; 5.1 photos-equal points max diff {w3:.3f} -> {"ok" if ok2 else "FAIL"}')
nc = len([g for g in GATE_OWN if g[0] == 'cut']); ok3 = nc == 19 and all(g[3] and g[4] <= 1e-12 for g in GATE_OWN if g[0] == 'cut')
gate.append(f'own constants: {nc} cut runs, best_const == refit constants exactly and per-set mean == row 0 within 1e-12 -> {"ok" if ok3 else "FAIL"} '
            f'(max diff {max(g[4] for g in GATE_OWN):.1e}; whole runs also {"ok" if all(g[3] and g[4] <= 1e-12 for g in GATE_OWN) else "FAIL"})')
GATE = ok1 and ok2 and ok3
for gl in gate: say('Gate S:', gl)
for k, v in S8.items(): say(' S8', k, tuple(round(x, 2) for x in R[k]['u']), v)
for k, v in P51.items(): say(' 5.1', k, round(R[k]['u'][0], 2), v)
if not GATE: say('Gate S FAILED: stop'); raise SystemExit(2)

# ------------------------------------------------------------------ cmp.csv
with open(f'{OUTD}/cmp.csv', 'w') as f:
    f.write('id,usual,u_low,u_high,usual_class,sets,s_low,s_high,sets_class,new_class,on_these_seven_sets,contradicts\n')
    for k, r in R.items():
        f.write(','.join([k, *(f'{x:.4f}' for x in r['u']), r['uc'], *(f'{x:.4f}' for x in r['s']), r['sc'], r['nc'], str(int(r['q7'])), str(int(r['con']))])+'\n')
with open(f'{OUTD}/d_per_set.csv', 'w') as f:
    f.write('id,'+','.join(SEVEN)+',sets_better\n')
    for k, r in R.items(): f.write(k+','+','.join(f'{x:.6f}' for x in r['d'])+f',{r["better"]}\n')
Q7 = [k for k, r in R.items() if r['q7']]; CON = [k for k, r in R.items() if r['con']]
say('on these seven sets:', len(Q7), Q7); say('contradicts:', CON)


def count(prefix, runs, col, key):
    return [m for m in runs if R[f'{prefix}/{m}/{col}'][key] == 'ahead']


cnt = {}
for fd, runs in (('cut', OTHER), ('whole', FOUR)):
    for col in ('U', 'U+c', 'own', 'K'):
        cnt[fd, col] = (count(fd, runs, col, 'uc'), count(fd, runs, col, 'sc'))
        say(fd, col, 'usual ahead', len(cnt[fd, col][0]), cnt[fd, col][0], '| over sets ahead', len(cnt[fd, col][1]), cnt[fd, col][1])
cpu('counts')

# ------------------------------------------------------------------ positive control and pairs (R§5)
SIZE = [(M2, 'moge2_vitb'), (M2, 'moge2_vits'), ('moge2_vitb', 'moge2_vits'), (UD, 'unidepth_v2_vitb'), (UD, 'unidepth_v2_vits'), ('unidepth_v2_vitb', 'unidepth_v2_vits'),
        (UK, 'unik3d_vitb'), (UK, 'unik3d_vits'), ('unik3d_vitb', 'unik3d_vits'), (DP, 'depthpro2_b'), (DP, 'depthpro2_s'), ('depthpro2_b', 'depthpro2_s'), ('moge3_vitg', 'moge3')]
LARGE = list(itertools.combinations(FIXED8, 2)); DPHP = [(DPH, DP), (DPH, 'depthpro2_b'), (DPH, 'depthpro2_s')]
assert len(SIZE) == 13 and len(LARGE) == 28
pcl = {}
for name, pairs in (('size13', SIZE), ('large28', LARGE), ('DPH3', DPHP)):
    for c in 'UK':
        rs = [compare(ab('cut', a, c), ab('cut', b, c)) for a, b in pairs]
        if name == 'large28':
            dp1 = [p for p, r in zip(pairs, rs) if r['sc'] != 'not shown']; pcl['dp1', c] = (len(dp1), sum(DP1 in p for p in dp1))
            pcl[name, c] = tuple(f'{sum(r[k] != "not shown" for r in rs)} ({sum(r[k] == "ahead" for r in rs)}a/{sum(r[k] == "behind" for r in rs)}b)' for k in ('sc', 'uc', 'nc'))
        else:
            pcl[name, c] = tuple(sum(r[k] == 'ahead' for r in rs) for k in ('sc', 'uc', 'nc'))
            wrong = tuple(sum(r[k] == 'behind' for r in rs) for k in ('sc', 'uc', 'nc'))
            if any(wrong): say(name, c, 'decided against the expected direction (sets, usual, new):', wrong)
        say('control', name, c, '(over sets, usual, new set):', pcl[name, c])
cpu('control')

# ------------------------------------------------------------------ leader on six (R§6)
SC = {}
for m in [M2]+OTHER:
    for c in 'UK': SC[m, c] = ab('cut', m, c)[1]


def leader(pairs, c):
    win = n = 0
    for a, b in pairs:
        for q in range(7):
            o = [i for i in range(7) if i != q]; ma, mb = SC[a, c][o].mean(), SC[b, c][o].mean()
            if ma == mb: continue
            L, F = (a, b) if ma < mb else (b, a); win += SC[L, c][q] < SC[F, c][q]; n += 1
    return win, n


NODP1 = [m for m in FIXED8 if m != DP1]
lead = {(nm, c): leader(pr, c) for nm, pr in (('FIXED8', LARGE), ('FIXED8-DP1', list(itertools.combinations(NODP1, 2))), ('size13', SIZE)) for c in 'UK'}
for k, (w, n) in lead.items(): say('leader on six', k, f'{w}/{n} = {100*w/n:.1f}%')


# ------------------------------------------------------------------ spread (R§6)
def place_spread(x, s, keep=None):
    v = x[idx[s]]; j = jj[s]
    if keep is not None: m = keep[idx[s]]; v, j = v[m], j[m]
    c = np.bincount(j, minlength=P[s]).astype(float); assert (c > 0).all()
    pm = np.bincount(j, weights=v, minlength=P[s])/c; off = (pm.sum()-pm)/(P[s]-1)
    return np.bincount(j, weights=np.abs(v-off[j]), minlength=P[s])/c, float(pm.mean())


def spread_ps(x, keep=None):
    return np.array([W[s]@place_spread(x, s, keep)[0]/P[s] for s in SEVEN])


SPR = {}
for m in [M2]+OTHER:
    for c in 'UK': ps = spread_ps(e['cut', m, c]); SPR[m, c] = (ps.mean(0), ps[:, 0].copy())
spr = {(m, c): compare(SPR[m, c], SPR[M2, c]) for m in OTHER for c in 'UK'}
sp_u = [k for k, r in spr.items() if r['uc'] == 'ahead']; sp_s = [k for k, r in spr.items() if r['sc'] == 'ahead']
sp_ub = [k for k, r in spr.items() if r['uc'] == 'behind']; sp_sb = [k for k, r in spr.items() if r['sc'] == 'behind']
dk = spr[DPH, 'K']
say('spread usual ahead', len(sp_u), sp_u, '| behind', len(sp_ub)); say('spread over sets ahead', len(sp_s), sp_s, '| behind', len(sp_sb))
say('spread DPH K usual', tuple(round(x, 2) for x in dk['u']), 'vs desk 20.2 [6.7, 31.6]; over sets', tuple(round(x, 2) for x in dk['s']), dk['sc'])
with open(f'{OUTD}/spread_cells.csv', 'w') as f:
    f.write('run,cam,usual,u_low,u_high,usual_class,sets,s_low,s_high,sets_class\n')
    for (m, c), r in spr.items(): f.write(f'{m},{c},'+','.join(f'{x:.4f}' for x in r['u'])+f',{r["uc"]},'+','.join(f'{x:.4f}' for x in r['s'])+f',{r["sc"]}\n')
cpu('spread')

# ------------------------------------------------------------------ token part (R§6, blind)
low = {}; dup = 0
for r in map(json.loads, gzip.open(X25D+'/records.jsonl.gz', 'rt')):
    if r['level'] != 'low' or r['cam'] not in ('U', 'K') or r['model'] not in FIVE: continue
    k = (r['model'], r['frame'], r['cam'], r['set'], r['id'])
    if k in low: dup += 1
    x = r['e']; low[k] = None if x is None or not np.isfinite(x) or r['n'] < .99*r['n_truth'] else float(x)
assert dup == 0, dup
tok = {}; tok_stop = None
for m in FIVE:
    for c in 'UK':
        for fd in ('cut', 'whole'):
            lo = np.zeros(len(ds)); ok = np.ones(len(ds), bool); absent = 0
            for i in range(len(ds)):
                fr = 'W' if (fd == 'whole' or ds[i] == 'DIODE') else 'L'; k = (m, fr, c, ds[i], fn[i])
                if k not in low: absent += 1; continue
                if low[k] is None: ok[i] = False
                else: lo[i] = low[k]
            if absent: tok_stop = f'{m} {c} {fd}: {absent} absent records'; break
            miss = {s: int((~ok[idx[s]]).sum()) for s in SEVEN}
            if any(miss[s] > .01*len(idx[s]) for s in SEVEN): tok_stop = f'{m} {c} {fd}: more than 1% missing {miss}'; break
            if any((np.bincount(jj[s][ok[idx[s]]], minlength=P[s]) == 0).any() for s in SEVEN): tok_stop = f'{m} {c} {fd}: a place lost all photos'; break
            top = e[fd, m, c]
            ce = per_set(np.abs(lo), keep=ok)-per_set(np.abs(top), keep=ok)
            cs = spread_ps(lo, ok)-spread_ps(top, ok)
            Dd = (np.abs(ce)-np.abs(cs)).mean(0); Dp = np.abs(ce.mean(0))-np.abs(cs.mean(0))
            q = (float(Dd[0]), *pct(Dd[1:])); qp = (float(Dp[0]), *pct(Dp[1:]))
            cl = 'less' if q[1] > 0 else 'more' if q[2] < 0 else 'not shown'
            tok[m, c, fd] = dict(q=q, cl=cl, qp=qp, miss=sum(miss.values()), ce=ce[:, 0], cs=cs[:, 0])
            cpu('token')
        if tok_stop: break
    if tok_stop: break
say('token part stop:', tok_stop)
with open(f'{OUTD}/token_cells.csv', 'w') as f:
    f.write('model,cam,feeding,D,D_low,D_high,class,Dpooled,Dp_low,Dp_high,missing_photos,'+','.join(f'dE_{s}' for s in SEVEN)+','+','.join(f'dSp_{s}' for s in SEVEN)+'\n')
    for (m, c, fd), v in tok.items():
        f.write(f'{m},{c},{fd},'+','.join(f'{x:.6f}' for x in v['q'])+f',{v["cl"]},'+','.join(f'{x:.6f}' for x in v['qp'])+f',{v["miss"]},'
                + ','.join(f'{x:.6f}' for x in v['ce'])+','+','.join(f'{x:.6f}' for x in v['cs'])+'\n')
for k, v in tok.items(): say('token', k, v['cl'], tuple(round(x, 4) for x in v['q']), 'pooled', tuple(round(x, 4) for x in v['qp']), 'missing', v['miss'])
cpu_min = (time.process_time()-T0)/60

# ------------------------------------------------------------------ summary.txt
SH = {M2: 'M2', MA: 'MA', UK: 'UK', FG: 'FG', UD: 'UD', DPH: 'DPH', DP: 'DP'}
L = []
L.append('X29b blind recount (recountb): ' + ('Gate S HOLDS' if GATE else 'Gate S FAILS') + f'; checksums x22/x25 match; t(.975,6)={T6:.4f}')
L.append(f'Gate S: 88 usual intervals vs ledger.csv max diff {worst:.1e}; S8 averages max {w2:.3f}, 5.1 points max {w3:.3f} (to .1); own constants 19/19 exact, means <=1e-12')
L.append(f'"on these seven sets" ({len(Q7)}): ' + ', '.join(Q7[:40]))
if len(Q7) > 40: L.append('  ... ' + ', '.join(Q7[40:]))
L.append(f'contradicts ({len(CON)}): ' + (', '.join(CON) if CON else 'none'))
L.append('R4 counts usual|over sets (ahead): cut of 18: ' + '; '.join(f'{col} {len(cnt["cut", col][0])}|{len(cnt["cut", col][1])}' for col in ('U', 'U+c', 'own', 'K'))
         + f' [U usual: {",".join(SH.get(m, m) for m in cnt["cut", "U"][0])}; U+c: {",".join(SH.get(m, m) for m in cnt["cut", "U+c"][0])}; own: {",".join(SH.get(m, m) for m in cnt["cut", "own"][0])}]')
L.append('  whole of 4 (MA,UK,FG,UD): ' + '; '.join(f'{col} {len(cnt["whole", col][0])}|{len(cnt["whole", col][1])}' for col in ('U', 'U+c', 'own', 'K'))
         + f'; re-run leads U usual: {",".join(SH.get(m, m) for m in cnt["whole", "U"][0])}; over sets: {",".join(SH.get(m, m) for m in cnt["whole", "U"][1]) or "none"}')
L.append('constant & averages (usual / over sets): ' + '; '.join(f'{k} {R[k]["uc"]}/{R[k]["sc"]}' for k in R if '/const' in k or '/ownconst' in k or '/avg' in k))
L.append(f'positive control 13 size pairs, expected direction (over sets, usual, new set): U {pcl["size13", "U"]}, K {pcl["size13", "K"]}')
L.append(f'28 large pairs decided (over sets, usual, new set): U {pcl["large28", "U"]}, K {pcl["large28", "K"]} (over-sets decided pairs holding the older Depth Pro: U {pcl["dp1", "U"][1]} of {pcl["dp1", "U"][0]}, K {pcl["dp1", "K"][1]} of {pcl["dp1", "K"][0]}); DPH vs 3 smaller DP2: U {pcl["DPH3", "U"]}, K {pcl["DPH3", "K"]}')
L.append('leader on six wins the seventh: ' + '; '.join(f'{k[0]} {k[1]} {w}/{n}={100*w/n:.1f}%' for k, (w, n) in lead.items()))
L.append(f'spread (36 cells): ahead usual {len(sp_u)} {[SH.get(m, m)+c for m, c in sp_u]}, over sets {len(sp_s)} {[SH.get(m, m)+c for m, c in sp_s]}; behind usual {len(sp_ub)}, over sets {len(sp_sb)}')
L.append(f'  DPH with K spread gain: usual {dk["u"][0]:.1f} [{dk["u"][1]:.1f}, {dk["u"][2]:.1f}] {dk["uc"]} (desk 20.2 [6.7, 31.6]: {"reproduced to .1" if max(abs(a-b) for a, b in zip(dk["u"], (20.2, 6.7, 31.6))) <= .1 + 1e-9 else "differs by %+.1f [%+.1f, %+.1f]" % tuple(a-b for a, b in zip(dk["u"], (20.2, 6.7, 31.6)))}); over sets {dk["s"][0]:.1f} [{dk["s"][1]:.1f}, {dk["s"][2]:.1f}] {dk["sc"]}')
if tok_stop: L.append(f'token part STOPPED: {tok_stop}')
L.append('token part (D set by set, x100 ln units = |chg|e|| - |chg spread|, mean of 7 sets; class): ' + ('' if tok else 'none'))
for m in FIVE:
    L.append(f'  {SH[m]}: ' + '; '.join(f'{c} {fd} {"%.2f [%.2f, %.2f]" % tuple(100*x for x in tok[m, c, fd]["q"])} {tok[m, c, fd]["cl"]}' for c in 'UK' for fd in ('cut', 'whole') if (m, c, fd) in tok))
tl = [v['cl'] for v in tok.values()]
L.append(f'  token cells: less {tl.count("less")}, more {tl.count("more")}, not shown {tl.count("not shown")} of {len(tl)}; missing low-level photos total {sum(v["miss"] for v in tok.values())}')
L.append(f'CPU {cpu_min:.1f} min')
assert len(L) <= 30, len(L)
open(f'{OUTD}/summary.txt', 'w').write('\n'.join(L)+'\n')
say('\n'.join(L))
