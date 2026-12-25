"""X29b: the set is the unit. Rules: experiments/X29b_sets_as_unit/RULES.md ("R§n"). A recount, no pass and no kill. Exposed sets only.
No model is run; stored per-photo size errors only. Readers, places and draws are X29's (code/x29_ledger.py, imported read-only).
usage (OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B):
  code/x29b_sets.py selftest                                     made-up numbers only
  code/x29b_sets.py run <x22 records folder> <x25 records folder>  the one run; each folder holds a byte-identical copy of its records.jsonl.gz alone
  code/x29b_sets.py dryrun <x22 folder> <x25 folder> <out folder outside X29b>   real structure, every error replaced by made-up numbers; no real value"""
import gzip
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); XB = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(XB)); REPO = os.path.dirname(RA)
sys.path.insert(0, f'{RA}/experiments/X29_verdict_ledger/code')
import x29_ledger as L29          # noqa: E402  (frozen at 31ab891; recounted)

D = L29.D; SEVEN, SIX, SEED, CONST = L29.SEVEN, L29.SIX, L29.SEED, L29.CONST
M2, MA, UK, FG, UD, DPH, DP = L29.M2, L29.MA, L29.UK, L29.FG, L29.UD, L29.DPH, L29.DP; OTHER, FIVE, FOUR = L29.OTHER, L29.FIVE, L29.FOUR
FIXED8 = list(D.FIXED8); AVG4 = [MA, FG, UD, UK]; AVG5 = [M2, FG, DP, UD, UK]; AVG5RUN = [M2, MA, UK, FG, UD]   # Table 1's four; section 5.1's five; the five run on whole photos (S8)
SIZE13 = [(M2, 'moge2_vitb'), (M2, 'moge2_vits'), ('moge2_vitb', 'moge2_vits'), (UD, 'unidepth_v2_vitb'), (UD, 'unidepth_v2_vits'), ('unidepth_v2_vitb', 'unidepth_v2_vits'),
          (UK, 'unik3d_vitb'), (UK, 'unik3d_vits'), ('unik3d_vitb', 'unik3d_vits'), (DP, 'depthpro2_b'), (DP, 'depthpro2_s'), ('depthpro2_b', 'depthpro2_s'), ('moge3_vitg', 'moge3')]
DPH3 = [(DPH, DP), (DPH, 'depthpro2_b'), (DPH, 'depthpro2_s')]
X25_SHA = f'{RA}/results/x25/SHA256.txt'; RULES = f'{XB}/RULES.md'; X29CSV = f'{RA}/experiments/X29_verdict_ledger/ledger.csv'
T6, T5 = stats.t.ppf(.975, 6), stats.t.ppf(.975, 5); CPU_LIMIT = 15*60
OUT = None; T0 = time.process_time()


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    if OUT is None: L29.PRE.append(s)
    else: OUT.write(s+'\n'); OUT.flush()


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'


def cpu_check(where):
    if time.process_time()-T0 > CPU_LIMIT: say(f'STOPPED: the CPU limit of X29b, of {CPU_LIMIT/60:.0f} min at {where}; a program error (R§10)'); raise SystemExit(3)
q3, cls = L29.q3, L29.cls
G = lambda d: 100*(1-math.exp(d))                                    # ln ratio -> gain in %


# ---------------------------------------------------------------- columns and scores (R§3)
class Data:
    """e[(feeding, run, cam)] per photo (npz order); columns are per-photo values whose places-equal set mean is the score."""
    def __init__(self, ctx, e, ds, blk):
        self.ctx, self.e, self.ds, self.blk = ctx, e, ds, blk; self.cache = {}; self.k0 = {}

    def col(self, spec, fd):
        kind = spec[0]; e = self.e
        if kind == 'abs': return np.abs(e[fd, spec[1], spec[2]])
        if kind == 'const': return np.abs(e[fd, M2, spec[1]]+CONST)
        if kind in ('avg4', 'avg5', 'avg5run'): return np.abs(np.mean([e[fd, m, spec[1]] for m in {'avg4': AVG4, 'avg5': AVG5, 'avg5run': AVG5RUN}[kind]], 0))
        raise ValueError(spec)

    def per_set(self, spec, fd, photos=False, sets=tuple(SEVEN)):
        """Row-0 score of each set of `sets` (places equal, or photos equal); for 'refit' the own constant of a set is fitted on the other sets of
        `sets` (best_const). Also keeps the constants (Gate S)."""
        k = ('ps', spec, fd, photos, tuple(sets))
        if k not in self.cache:
            if spec[0] == 'refit':
                x = self.e[fd, spec[1], spec[2]]; out = {}; ks = {}
                for s in sets:
                    c = D.best_const(x, self.ds, self.blk, [q for q in sets if q != s]); m = self.ds == s; ks[s] = c
                    out[s] = float(np.mean([np.abs(x[m & (self.blk == p)]+c).mean() for p in np.unique(self.blk[m])]))
                self.cache[k] = out; self.cache[('k',)+k] = ks
            else:
                v = self.col(spec, fd)
                self.cache[k] = {s: float(v[self.ds == s].mean() if photos else np.mean([v[(self.ds == s) & (self.blk == p)].mean() for p in np.unique(self.blk[self.ds == s])])) for s in sets}
        return self.cache[k]

    def draws(self, spec, fd, photos=False):
        """Seven-set score per draw (X22's draws), sets equal; photos equal within a set if `photos` (places still redrawn)."""
        k = ('dr', spec, fd, photos)
        if k not in self.cache:
            if spec[0] == 'refit': self.cache[k], first = self.ctx.refit(self.e[fd, spec[1], spec[2]], SEVEN, SEED, False); self.k0.setdefault(spec[1], first) if fd == 'cut' else None
            else: M = self.ctx.setmeans(self.col(spec, fd)[:, None], SEED, photos); self.cache[k] = np.mean([M[s][:, 0] for s in SEVEN], 0)
        return self.cache[k]


def over_sets(a, b, sets=SEVEN, tq=None):
    """d_s = ln(a_s / b_s): mean, t interval of the mean, prediction interval, Wilcoxon exact p, sets where a is better."""
    d = np.array([math.log(a[s]/b[s]) for s in sets]); n = len(d); m, sd = d.mean(), d.std(ddof=1); tq = tq or stats.t.ppf(.975, n-1)
    ci = (m, m-tq*sd/math.sqrt(n), m+tq*sd/math.sqrt(n)); pi = (m, m-tq*sd*math.sqrt(1+1/n), m+tq*sd*math.sqrt(1+1/n))
    return dict(d=d, ci=ci, pi=pi, p=wilcoxon_exact(d), better=int((d < 0).sum()))


def wilcoxon_exact(d):
    """Two-sided exact signed-rank p by enumerating all sign patterns (zeros dropped, average ranks for ties)."""
    d = d[d != 0]; n = len(d)
    if n == 0: return 1.0
    r = stats.rankdata(np.abs(d)); w = r[d > 0].sum(); tot = r.sum(); null = [sum(r[i] for i in range(n) if s >> i & 1) for s in range(2**n)]
    lo = sum(x <= w+1e-9 for x in null)/2**n; hi = sum(x >= w-1e-9 for x in null)/2**n; return min(1.0, 2*min(lo, hi))


def gain_q(ci): return (G(ci[0]), G(ci[2]), G(ci[1]))                # ln interval -> gain interval (decreasing map)


def comparisons():
    """R§3: (id, feeding, num spec, den spec, photos equal within a set?). avg5 rows are scored photos equal, as section 5.1 prints them."""
    out = []
    for m in OTHER:
        out += [(f'cut/{m}/U', 'cut', ('abs', m, 'U'), ('abs', M2, 'U'), False), (f'cut/{m}/U+c', 'cut', ('abs', m, 'U'), ('const', 'U'), False),
                (f'cut/{m}/own', 'cut', ('refit', m, 'U'), ('refit', M2, 'U'), False), (f'cut/{m}/K', 'cut', ('abs', m, 'K'), ('abs', M2, 'K'), False)]
    out += [('cut/const/U', 'cut', ('const', 'U'), ('abs', M2, 'U'), False), ('cut/const/K', 'cut', ('const', 'K'), ('abs', M2, 'K'), False), ('cut/ownconst/U', 'cut', ('refit', M2, 'U'), ('abs', M2, 'U'), False)]
    out += [('cut/avg4/U', 'cut', ('avg4', 'U'), ('abs', M2, 'U'), False), ('cut/avg4/K', 'cut', ('avg4', 'K'), ('abs', M2, 'K'), False), ('cut/avg4-MA/U', 'cut', ('avg4', 'U'), ('abs', MA, 'U'), False),
            ('cut/avg5/U', 'cut', ('avg5', 'U'), ('abs', M2, 'U'), True), ('cut/avg5/K', 'cut', ('avg5', 'K'), ('abs', M2, 'K'), True), ('cut/avg5-MA/U', 'cut', ('avg5', 'U'), ('abs', MA, 'U'), True),
            ('cut/avg5-DPH/U', 'cut', ('avg5', 'U'), ('abs', DPH, 'U'), True), ('cut/avg5run-MA/U', 'cut', ('avg5run', 'U'), ('abs', MA, 'U'), False)]
    for m in FOUR:
        out += [(f'whole/{m}/U', 'whole', ('abs', m, 'U'), ('abs', M2, 'U'), False), (f'whole/{m}/U+c', 'whole', ('abs', m, 'U'), ('const', 'U'), False),
                (f'whole/{m}/own', 'whole', ('refit', m, 'U'), ('refit', M2, 'U'), False), (f'whole/{m}/K', 'whole', ('abs', m, 'K'), ('abs', M2, 'K'), False)]
    out += [('whole/const/U', 'whole', ('const', 'U'), ('abs', M2, 'U'), False), ('whole/const/K', 'whole', ('const', 'K'), ('abs', M2, 'K'), False), ('whole/ownconst/U', 'whole', ('refit', M2, 'U'), ('abs', M2, 'U'), False),
            ('whole/avg4/U', 'whole', ('avg4', 'U'), ('abs', M2, 'U'), False), ('whole/avg4/K', 'whole', ('avg4', 'K'), ('abs', M2, 'K'), False), ('whole/avg4-MA/U', 'whole', ('avg4', 'U'), ('abs', MA, 'U'), False),
            ('whole/avg5run-MA/U', 'whole', ('avg5run', 'U'), ('abs', MA, 'U'), False)]
    assert len(out) == 106 and len({c[0] for c in out}) == 106
    return out


def where(cid):
    """The X29 row or paper place of a comparison (R§3), for mapping the qualifier to sentences."""
    fd, m, col = cid.split('/')
    x29 = {('cut', 'U'): 'L01', ('cut', 'U+c'): 'L02', ('cut', 'K'): 'L03', ('cut', 'own'): 'L13', ('whole', 'U'): 'L08' if m in (MA, UK, FG) else 'L21' if m == UD else '',
           ('whole', 'K'): 'L11', ('whole', 'U+c'): 'L16' if m == MA else 'L22'}.get((fd, col), '')
    fixed = {'cut/const/U': 'L04', 'cut/ownconst/U': 'L05', 'cut/const/K': 'L06', 'whole/const/K': 'L07', 'cut/avg5/U': 'paper 5.1, S2', 'cut/avg5/K': 'paper S2',
             'cut/avg5-MA/U': 'paper 5.1', 'cut/avg5-DPH/U': 'paper 5.1', 'cut/avg4-MA/U': 'paper S8', 'whole/avg4-MA/U': 'paper S8', 'cut/avg5run-MA/U': 'paper S8', 'whole/avg5run-MA/U': 'paper S8'}
    if cid in fixed: return fixed[cid]
    if m in (UK,) and col == 'own' and fd == 'cut': return 'L12, L13'
    if m == DPH and col == 'K' and fd == 'cut': return 'L03, L14'
    return x29 and (x29 if x29 in ('L16', 'L21') else f'{x29}/{m}') 


def evaluate(dt, c):
    cid, fd, num, den, ph = c; usual = q3(100*(1-dt.draws(num, fd, ph)/dt.draws(den, fd, ph))); a, b = dt.per_set(num, fd, ph), dt.per_set(den, fd, ph)
    a6, b6 = dt.per_set(num, fd, ph, tuple(SIX)), dt.per_set(den, fd, ph, tuple(SIX))                  # own constants refitted on the other five
    o7 = over_sets(a, b, SEVEN, T6); o6 = over_sets(a6, b6, SIX, T5); cs = cls(gain_q(o7['ci'])); cu = cls(usual)
    return dict(id=cid, where=where(cid), photos=ph, usual=usual, cu=cu, sets=gain_q(o7['ci']), cs=cs, new=gain_q(o7['pi']), cn=cls(gain_q(o7['pi'])), p=o7['p'], better=o7['better'],
                six=gain_q(o6['ci']), c6=cls(gain_q(o6['ci'])), qual=cu in ('ahead', 'behind') and cs == 'not shown',
                contra=(cu, cs) in (('ahead', 'behind'), ('behind', 'ahead')), d=o7['d'])


# ---------------------------------------------------------------- descriptions (R§5, R§6)
def size_pairs(dt, pairs, cam):
    res = []
    for big, small in pairs:
        a, b = dt.per_set(('abs', big, cam), 'cut'), dt.per_set(('abs', small, cam), 'cut'); o = over_sets(a, b, SEVEN, T6)
        u = q3(100*(1-dt.draws(('abs', big, cam), 'cut')/dt.draws(('abs', small, cam), 'cut'))); res.append((big, small, cls(gain_q(o['ci'])), cls(u), cls(gain_q(o['pi'])), gain_q(o['ci'])))
    return res


def leader_wins(dt, pool, cam, pairs=None):
    pairs = pairs or list(itertools.combinations(pool, 2)); win = n = 0
    for a, b in pairs:
        A, B = dt.per_set(('abs', a, cam), 'cut'), dt.per_set(('abs', b, cam), 'cut')
        for s in SEVEN:
            o = [q for q in SEVEN if q != s]; lead_a = np.mean([A[q] for q in o]) < np.mean([B[q] for q in o]); win += (A[s] < B[s]) == lead_a; n += 1
    return win, n


def spread_values(x, ds, blk):
    """Per photo |e - offset of the set's other places| (places equal); offsets use the truth: a diagnostic."""
    out = np.zeros(len(x))
    for s in SEVEN:
        m = np.flatnonzero(ds == s); labs = np.unique(blk[m]); pm = {p: x[m][blk[m] == p].mean() for p in labs}; tot = sum(pm.values()); P = len(labs)
        for p in labs: k = m[blk[m] == p]; out[k] = np.abs(x[k]-(tot-pm[p])/(P-1))
    return out


def spread_table(dt):
    res = []
    for cam in 'UK':
        base = spread_values(dt.e['cut', M2, cam], dt.ds, dt.blk)
        for m in OTHER:
            v = spread_values(dt.e['cut', m, cam], dt.ds, dt.blk); M = dt.ctx.setmeans(np.stack([v, base], 1), SEED, False)
            sa = np.mean([M[s][:, 0] for s in SEVEN], 0); sb = np.mean([M[s][:, 1] for s in SEVEN], 0); u = q3(100*(1-sa/sb))
            o = over_sets({s: M[s][0, 0] for s in SEVEN}, {s: M[s][0, 1] for s in SEVEN}, SEVEN, T6); res.append((m, cam, u, cls(u), gain_q(o['ci']), cls(gain_q(o['ci']))))
    return res


def read_x25(folder, ds, fn):
    files = sorted(os.listdir(folder)); assert files == ['records.jsonl.gz'], f'the X25 folder must hold records.jsonl.gz alone: {files}'
    p = f'{folder}/records.jsonl.gz'; h = L29.sha(p); ref = [ln.split()[0] for ln in open(X25_SHA) if ln.strip().endswith('records.jsonl.gz')][0]
    say(f'input {p} sha256 {h}; results/x25/SHA256.txt: {"matches" if h == ref else "DIFFERS"}'); assert h == ref
    at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; low = {}
    for r in map(json.loads, gzip.open(p, 'rt')):
        if r['level'] != 'low' or r['cam'] not in ('U', 'K') or r['model'] not in FIVE: continue
        j = at.get((r['set'], r['id'])); assert j is not None, ('X25 photo not in the npz', r['set'], r['id'])
        x = r['e']; v = None if x is None or not np.isfinite(x) or r['n'] < .99*r['n_truth'] else float(x)
        for fd in (('cut', 'whole') if (r['frame'] == 'W' and r['set'] == 'DIODE') else ('cut',) if r['frame'] == 'L' else ('whole',)):
            assert (fd, r['model'], r['cam'], j) not in low, 'twice'; low[fd, r['model'], r['cam'], j] = v
    return low


def token_part(dt, low):
    """R§6: per cell, the change low minus top of the set's mean |e| and of its spread; D_s = |change of |e|_s| - |change of spread_s| per set and
    draw, averaged over sets (primary); the same formed after averaging over sets (beside). Absent records and lost maps are counted apart."""
    res = []; miss = {}
    for fd in ('cut', 'whole'):
        for m in FIVE:
            for cam in 'UK':
                absent = sum((fd, m, cam, j) not in low for j in range(len(dt.ds))); assert absent == 0, f'absent X25 records: {fd} {m} {cam} {absent}'
                lo = np.array([np.nan if low[fd, m, cam, j] is None else low[fd, m, cam, j] for j in range(len(dt.ds))]); top = dt.e[fd, m, cam]
                bad = ~np.isfinite(lo); share = {s: bad[dt.ds == s].mean() for s in SEVEN}; miss[fd, m, cam] = int(bad.sum())
                if max(share.values()) > .01: return None, f'more than 1% lost in a set: {fd} {m} {cam} {share}'
                k = ~bad; ds_, blk_ = dt.ds[k], dt.blk[k]; ctx = dt.ctx
                if not k.all():
                    ctx = L29.Ctx(ds_, blk_); assert all(ctx.P[s] == dt.ctx.P[s] for s in SEVEN), 'a place lost all its photos: the draws would change'
                sl, st = spread_values(lo[k], ds_, blk_), spread_values(top[k], ds_, blk_)
                M = ctx.setmeans(np.stack([np.abs(lo[k]), np.abs(top[k]), sl, st], 1), SEED, False)
                Ds = np.mean([np.abs(M[s][:, 0]-M[s][:, 1])-np.abs(M[s][:, 2]-M[s][:, 3]) for s in SEVEN], 0); g = lambda i: np.mean([M[s][:, i] for s in SEVEN], 0)
                de, dsp = g(0)-g(1), g(2)-g(3); qd, qp = q3(Ds), q3(np.abs(de)-np.abs(dsp))
                res.append((fd, m, cam, q3(de), q3(dsp), qd, 'less' if qd[1] > 0 else 'more' if qd[2] < 0 else 'not shown', qp))
    return res, miss


# ---------------------------------------------------------------- Gate S (R§7)
GATE_IDS = ({'cut/const/U': 'L04', 'cut/ownconst/U': 'L05', 'cut/const/K': 'L06', 'whole/const/K': 'L07', f'cut/{UK}/own': 'L12', f'whole/{MA}/U+c': 'L16', f'whole/{UD}/U': 'L21'}
            | {f'cut/{m}/{c}': f'{r}/{m}' for m in OTHER for c, r in (('U', 'L01'), ('U+c', 'L02'), ('K', 'L03'), ('own', 'L13'))}
            | {f'whole/{m}/U': f'L08/{m}' for m in (MA, UK, FG)} | {f'whole/{m}/K': f'L11/{m}' for m in FOUR} | {f'whole/{m}/U+c': f'L22/{m}' for m in (UD, UK, FG)})
# printed with X22's draws (X22 shared.out.txt l.20-28; draft 10 S8 l.607): (point, low, high); section 5.1's photos-equal points (l.140, l.430; their ends used npz places)
GATE_AVG = {'cut/avg4/U': (29.7, 22.7, 36.4), 'whole/avg4/U': (24.4, 16.8, 31.5), 'cut/avg4-MA/U': (11.5, 4.7, 17.5), 'whole/avg4-MA/U': (11.2, 3.9, 17.5),
            'cut/avg4/K': (7.3, -3.1, 15.8), 'whole/avg4/K': (11.4, 2.4, 18.9), 'cut/avg5run-MA/U': (12.4, 7.4, 16.9), 'whole/avg5run-MA/U': (13.4, 8.2, 18.2)}
GATE_PTS = {'cut/avg5/U': 33.3, 'cut/avg5/K': 10.0, 'cut/avg5-MA/U': 15.6, 'cut/avg5-DPH/U': 12.8}


def gate_s(R, dt):
    import csv
    ref = {}
    for r in csv.DictReader(open(X29CSV)):
        if r['axis'] == 'base' and r['point']: ref[r['row'] if r['row'].split('/')[0] != r['row'].split('/')[-1] else r['row'].split('/')[0]] = tuple(float(r[k]) for k in ('point', 'low', 'high'))
    ok = True; say(f'GATE S (R§7): usual interval against X29 ledger.csv (base), {len(GATE_IDS)} comparisons, to 1e-4')
    for cid, rid in GATE_IDS.items():
        got = R[cid]['usual']; want = ref[rid]; good = max(abs(a-b) for a, b in zip(got, want)) <= 1e-4; ok &= good
        if not good or cid in ('cut/const/U', 'cut/ownconst/U', 'cut/const/K', 'whole/const/K'): say(f'  {cid} = X29 {rid}: {t(want, 4)} | {t(got, 4)} | {"holds" if good else "FAILS"}')
    say(f'  all {len(GATE_IDS)}: {"hold" if ok else "SOME FAIL"}')
    say(' averages printed with X22\'s draws, point and ends to .1; section 5.1\'s photos-equal points to .1')
    for cid, v in GATE_AVG.items(): got = R[cid]['usual']; good = max(abs(a-b) for a, b in zip(got, v)) <= .1+1e-9; ok &= good; say(f'  {cid}: {v} | {t(got, 2)} | {"holds" if good else "FAILS"}')
    for cid, v in GATE_PTS.items(): got = R[cid]['usual'][0]; good = abs(got-v) <= .1+1e-9; ok &= good; say(f'  {cid}: {v} | {got:.2f} | {"holds" if good else "FAILS"}')
    for m in [M2]+OTHER:
        ps = dt.per_set(('refit', m, 'U'), 'cut'); ks = dt.cache[('k', 'ps', ('refit', m, 'U'), 'cut', False, tuple(SEVEN))]
        r0 = dt.draws(('refit', m, 'U'), 'cut')[0]; good = abs(np.mean(list(ps.values()))-r0) <= 1e-12 and all(abs(ks[s]-dt.k0[m][s]) == 0 for s in SEVEN); ok &= good
        if not good: say(f'  own constants of {m}: per-set mean {np.mean(list(ps.values())):.10f} vs refit row 0 {r0:.10f}; constants equal to refit\'s: {all(ks[s] == dt.k0[m][s] for s in SEVEN)} | FAILS')
    say(f'  own constants per set (best_const on the other six) = Ctx.refit\'s constants and row 0, 19 runs: {"hold" if ok else "SEE ABOVE"}')
    say(f'GATE S {"HOLDS" if ok else "FAILS"}'); return ok


# ---------------------------------------------------------------- self test
def selftest():
    print('SELFTEST: made-up numbers only')
    d = np.array([-.3, -.2, -.25, -.1, -.4, -.15, -.35]); assert abs(wilcoxon_exact(d)-2/128) < 1e-12
    assert abs(wilcoxon_exact(np.array([-.3, .2, -.25, .1, -.4, .15, -.35]))-stats.wilcoxon([-.3, .2, -.25, .1, -.4, .15, -.35], method='exact').pvalue) < 1e-9
    a = {s: 1.0 for s in SEVEN}; b = {s: 1.0+.01*i for i, s in enumerate(SEVEN)}; o = over_sets(a, b, SEVEN, T6); assert o['ci'][2] < 0 and o['better'] == 6
    assert gain_q((0.0, -0.1, 0.1))[1] < 0 < gain_q((0.0, -0.1, 0.1))[2]
    g_ = np.random.default_rng(3); ds = np.repeat(SEVEN, 12); blk = np.tile(np.repeat(['a', 'b', 'c', 'd'], 3), 7); x = g_.normal(0, .1, len(ds)); v = spread_values(x, ds, blk)
    s0 = SEVEN[0]; m = ds == s0; pm = {p: x[m & (blk == p)].mean() for p in 'abcd'}; assert abs(v[np.flatnonzero(m & (blk == 'a'))[0]]-abs(x[np.flatnonzero(m & (blk == 'a'))[0]]-np.mean([pm[p] for p in 'bcd']))) < 1e-12
    y = x.copy(); y[ds == s0] += .5; assert np.allclose(spread_values(y, ds, blk), v)          # a pure per-set shift leaves the spread unchanged
    assert len(comparisons()) == 106 and len(SIZE13) == 13 and all(m in OTHER+[M2] for p in SIZE13+DPH3 for m in p)
    ctx = L29.Ctx(ds, blk); e = {('cut', m, c): g_.normal(.02, .1, len(ds)) for m in [M2]+OTHER for c in 'UK'}; dt = Data(ctx, e, ds, blk)
    for m in (M2, MA):
        ps = dt.per_set(('refit', m, 'U'), 'cut'); r0 = dt.draws(('refit', m, 'U'), 'cut')[0]; assert abs(np.mean(list(ps.values()))-r0) < 1e-12
        ks = dt.cache[('k', 'ps', ('refit', m, 'U'), 'cut', False, tuple(SEVEN))]; assert all(ks[s] == dt.k0[m][s] for s in SEVEN)
    e2 = dict(e); e2['whole', M2, 'U'] = e['cut', M2, 'U'].copy(); sh = {s: g_.normal(0, .1) for s in SEVEN}
    for s in SEVEN: e2['whole', M2, 'U'][ds == s] += sh[s]
    dt2 = Data(ctx, e2, ds, blk); M = ctx.setmeans(np.stack([np.abs(e2['whole', M2, 'U']), np.abs(e2['cut', M2, 'U']), spread_values(e2['whole', M2, 'U'], ds, blk), spread_values(e2['cut', M2, 'U'], ds, blk)], 1), SEED, False)
    Ds = np.mean([np.abs(M[s][:, 0]-M[s][:, 1])-np.abs(M[s][:, 2]-M[s][:, 3]) for s in SEVEN], 0); assert q3(Ds)[1] > 0 and np.allclose(M[SEVEN[0]][:, 2], M[SEVEN[0]][:, 3])
    print(' per-set refit = Ctx.refit (constants and row 0); a pure per-set shift gives D per set above 0 and an unchanged spread: holds')
    print('SELFTEST PASSES'); return 0


def main(argc: int, *argv: str) -> int:
    global OUT
    if argc > 1 and argv[1] == 'selftest': return selftest()
    if argc < 2 or argv[1] not in ('run', 'dryrun') or argc < (5 if argv[1] == 'dryrun' else 4): print(__doc__); return 2
    dry = argv[1] == 'dryrun'; dest = argv[4] if dry else XB
    if dry: assert os.path.realpath(dest) != os.path.realpath(XB), 'the dry run must not write into X29b'
    else:
        bad = [p for p in (RULES, os.path.abspath(__file__), f'{RA}/experiments/X29_verdict_ledger/code/x29_ledger.py', f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py') if not L29.committed(p)]
        if bad: print(f'STOP: not committed or changed since the commit: {bad}'); return 1
    assert not any(os.path.exists(f'{dest}/{n}') for n in ('sets.out.txt', 'sets.csv')), 'outputs exist: one run only'
    t0 = time.process_time(); e, ds, blk, fn = L29.read_cut(); e |= L29.read_whole(argv[2], ds, fn, e); low = read_x25(argv[3], ds, fn)
    if dry:
        e = L29.made_up(e, ds, blk); g_ = np.random.default_rng(7); low = {k: (None if v is None else float(e[k[0], k[1], k[2]][k[3]]+g_.normal(0, .02))) for k, v in low.items()}; say('DRY RUN: made-up numbers')
    OUT = open(f'{dest}/sets.out.txt', 'x'); OUT.write('\n'.join(L29.PRE)+'\n')
    say(f'X29b, {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {L29.git("rev-parse", "HEAD")}')
    for p in (RULES, os.path.abspath(__file__), f'{RA}/experiments/X29_verdict_ledger/code/x29_ledger.py', f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py', X29CSV, X25_SHA): say(f'input {os.path.relpath(p, REPO)} sha256 {L29.sha(p)}')
    ctx = L29.Ctx(ds, blk); dt = Data(ctx, e, ds, blk); C = comparisons(); R = {}
    for c in C: R[c[0]] = evaluate(dt, c); cpu_check(c[0])
    if not gate_s(R, dt) and not dry: say('GATE S FAILS: stop'); return 1
    with open(f'{dest}/sets.csv', 'x') as f:
        f.write('id,where,photos_equal,usual,u_low,u_high,usual_class,sets,s_low,s_high,sets_class,new_low,new_high,new_class,wilcoxon_p,sets_better,six_low,six_high,six_class,on_these_seven_sets,contradicts,d_per_set\n')
        for c in C:
            r = R[c[0]]; f.write(f'{r["id"]},"{r["where"]}",{int(r["photos"])},{r["usual"][0]:.4f},{r["usual"][1]:.4f},{r["usual"][2]:.4f},{r["cu"]},{r["sets"][0]:.4f},{r["sets"][1]:.4f},{r["sets"][2]:.4f},{r["cs"]},'
                                 f'{r["new"][1]:.4f},{r["new"][2]:.4f},{r["cn"]},{r["p"]:.4f},{r["better"]},{r["six"][1]:.4f},{r["six"][2]:.4f},{r["c6"]},{int(r["qual"])},{int(r["contra"])},"{" ".join(f"{x:.5f}" for x in r["d"])}"\n')
    say('\nCOMPARISONS (R§3, R§4): gain %, usual interval [E, P_cut or P_whole] | over sets (t, 6 df) | new set | Wilcoxon p | sets where A is better | six sets without DIODE | qualifier')
    for c in C:
        r = R[c[0]]; say(f'  {r["id"]}: {t(r["usual"])} {r["cu"]} | {t(r["sets"])} {r["cs"]} | [{r["new"][1]:.1f}, {r["new"][2]:.1f}] {r["cn"]} | p {r["p"]:.4f} | {r["better"]}/7 | [{r["six"][1]:.1f}, {r["six"][2]:.1f}] {r["c6"]}'+(' | ON THESE SEVEN SETS' if r['qual'] else ''))
    say('\nVERDICTS THAT GET "on these seven sets" (R§4 rule): '+', '.join(f'{r["id"]} ({r["where"]})' for r in R.values() if r['qual']))
    say('CONTRADICTIONS (usual and over sets decided in opposite directions; the two estimands differ): '+(', '.join(r['id'] for r in R.values() if r['contra']) or 'none'))
    for fd in ('cut', 'whole'):
        for col in ('U', 'U+c', 'own', 'K'):
            runs = OTHER if fd == 'cut' else FOUR; u = [m for m in runs if R[f'{fd}/{m}/{col}']['cu'] == 'ahead']; s = [m for m in runs if R[f'{fd}/{m}/{col}']['cs'] == 'ahead']; nw = [m for m in runs if R[f'{fd}/{m}/{col}']['cn'] == 'ahead']
            say(f' COUNT {fd} {col}: of {len(runs)} runs ahead of MoGe-2 (or +c / own): usual {len(u)} {u}; over sets {len(s)} {s}; new set {len(nw)}')
    say('\nPOSITIVE CONTROL (R§5): larger over smaller size of one model, cut')
    for cam in 'UK':
        r = size_pairs(dt, SIZE13, cam); ds_ = sum(x[2] == 'ahead' for x in r); du = sum(x[3] == 'ahead' for x in r); dn = sum(x[4] == 'ahead' for x in r); wrong = [f'{a}/{b}' for a, b, c_, *_ in r if c_ == 'behind']
        say(f'  {cam}: decided over sets {ds_} of 13; usual {du}; new set {dn}; against the larger: {wrong or "none"}'+('' if cam == 'K' else f' -> {"the over-sets column can see real gaps" if ds_ >= 7 else "UNDERPOWERED: the words come with that note"}'))
        say('    '+'; '.join(f'{a}/{b} {t(g_)} {c_}' for a, b, c_, u_, n_, g_ in r))
        lp = [(a, b) for a, b in itertools.combinations(FIXED8, 2)]; dec = sum(over_sets(dt.per_set(('abs', a, cam), 'cut'), dt.per_set(('abs', b, cam), 'cut'), SEVEN, T6)['ci'][2] < 0 or over_sets(dt.per_set(('abs', a, cam), 'cut'), dt.per_set(('abs', b, cam), 'cut'), SEVEN, T6)['ci'][1] > 0 for a, b in lp)
        say(f'    description: 28 pairs of the eight large models decided over sets: {dec}; largest Depth Pro 2 over the smaller Depth Pro 2 sizes: '+'; '.join(f'{b} {x[2]}' for (a, b), x in zip(DPH3, size_pairs(dt, DPH3, cam))))
    say('\nLEADER ON SIX WINS THE SEVENTH (R§6, description, cut)')
    for cam in 'UK':
        for name, pool in (('eight large (with the older Depth Pro)', FIXED8), ('seven large (without it)', [m for m in FIXED8 if m != 'depth_pro'])):
            w, n = leader_wins(dt, pool, cam); say(f'  {cam}, {name}: {w} of {n} = {100*w/n:.0f}%')
        w, n = leader_wins(dt, None, cam, SIZE13); say(f'  {cam}, the 13 size pairs: {w} of {n} = {100*w/n:.0f}%')
    say('\nSPREAD AROUND THE SET\'S OWN OFFSET (R§6, diagnostic: uses the truth; cut [E, P_cut]): gain of each run over MoGe-2 in spread')
    sp = spread_table(dt)
    for m, cam, u, cu, s_, cs in sp: say(f'  {m} {cam}: usual {t(u)} {cu} | over sets {t(s_)} {cs}')
    for cam in 'UK':
        say(f'  per set, {cam}: signed offset (places-equal mean of e) and spread, for MoGe-2 and the 18 runs')
        for m in [M2]+OTHER:
            x = dt.e['cut', m, cam]; v = spread_values(x, ds, blk); say(f'    {m}: '+'; '.join(f'{s} {np.mean([x[(ds == s) & (blk == p)].mean() for p in np.unique(blk[ds == s])]):+.3f} / {np.mean([v[(ds == s) & (blk == p)].mean() for p in np.unique(blk[ds == s])]):.3f}' for s in SEVEN))
    dk = [x for x in sp if x[0] == DPH and x[1] == 'K'][0]; say(f'  the paper\'s candidate sentence, largest Depth Pro 2 with K, desk 20.2 [6.7, 31.6]: {t(dk[2])} ({"reproduced to .1" if max(abs(a-b) for a, b in zip(dk[2], (20.2, 6.7, 31.6))) <= .1 else "differs from the desk"})')
    say(f'  cells ahead: usual {sum(x[3] == "ahead" for x in sp)} of 36; over sets {sum(x[5] == "ahead" for x in sp)} of 36; largest Depth Pro 2 with K: '+'; '.join(f'{t(x[2])} {x[3]}, over sets {t(x[4])} {x[5]}' for x in sp if x[0] == DPH and x[1] == 'K'))
    say('\nTOKEN PART (R§6, the blind part; [E, P_cut] and [E, P_whole]): low tokens minus top tokens, seven-set mean |e| and spread; D per set = mean over sets of |change of |e|_s| - |change of spread_s|')
    tok, info = token_part(dt, low)
    if tok is None: say(f'  STOPPED: {info}')
    else:
        say(f'  photos missing at the low level (left out): {sum(info.values())} in all')
        for fd, m, cam, de, dsp, qd, w, qp in tok: say(f'  {fd} {m} {cam}: |e| {t(de, 4)}; spread {t(dsp, 4)}; D per set {t(qd, 4)} -> spread moves {w}; D after averaging over sets {t(qp, 4)}')
        say(f'  cells where the spread moves less: {sum(x[6] == "less" for x in tok)} of 20; more: {sum(x[6] == "more" for x in tok)}; not shown: {sum(x[6] == "not shown" for x in tok)}')
    say(f'\nCPU {(time.process_time()-t0)/60:.1f} min; done'); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
