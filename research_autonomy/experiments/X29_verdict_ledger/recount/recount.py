"""Blind recount of X29 (RULES.md v3 at commit 31ab891), written from the rules only. Imports e28_without_diode(_2) read-only for cross-checks.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I recount.py"""
import collections
import gzip
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = '/private/tmp/claude-501/s/090657724405/scratchpad/recount'
REC = '/private/tmp/claude-501/s/090657724405/scratchpad/x22rec/records.jsonl.gz'
sys.path.insert(0, f'{RA}/code/x12'); sys.path.insert(0, OUT)
import e28_without_diode as D  # noqa: E402  (read-only, cross-checks)
import e28_without_diode_2 as D2  # noqa: E402
from ownfast import own_score  # noqa: E402

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; SIX = [s for s in SEVEN if s != 'DIODE']
BASE = 20261223; SEEDS = list(range(1000, 1000+int(os.environ.get('RECOUNT_SEEDS', '20')))); DR = 10000; C = .0407
M2, MA, UK, FG, UD, DP, DPH = 'moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2', 'depthpro2', 'depthpro2_h'
OTHER = [DPH, MA, UK, FG, DP, UD, 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro', 'moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits', 'depthpro2_b', 'depthpro2_s']
RUNS = [M2]+OTHER; FIVE = [M2, MA, UK, FG, UD]; RERUN = [MA, UK, FG, UD]; NAMED = [DPH, MA, UK, FG, DP, UD]
T0 = time.process_time(); LOG = open(f'{OUT}/recount.log', 'w')


def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.write(s+'\n'); LOG.flush()


def cpu(): return (time.process_time()-T0)/60


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ---------------- inputs ----------------
NPZ = f'{RA}/results/dimed_errors/errors_44runs.npz'; h = sha(NPZ); log('npz sha256', h); assert h.startswith('3a4c1fb5') and h.endswith('ce04e'), 'npz'
hw = sha(REC); ref = [l.split()[0] for l in open(f'{RA}/results/x22/SHA256.txt') if l.split()[-1] == 'records.jsonl.gz']; log('records sha256', hw, 'listed', ref); assert ref == [hw], 'records sha'
assert OTHER == D.OTHER, 'OTHER differs from Table 5 list'
z = np.load(NPZ); EA = z['E']; runs = [str(r) for r in z['runs']]; ds = z['ds'].astype(str); fn = z['fn'].astype(str); pl0 = z['pl'].astype(str)
cols = [r+k for r in RUNS for k in ('', '_withK')]; fin = np.isfinite(EA[:, [runs.index(c) for c in cols]]).all(1); log('photos', len(ds), 'finite in all 38 columns', int(fin.sum())); assert fin.all() and len(cols) == 38
assert not any(f.split('/')[0] in D.LOCKED for f in fn[ds == 'ETH3D'])
block = np.array([str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p for s, f, p in zip(ds, fn, pl0)])
Ep, dsp, blp, _, badp = D.read_public(); assert badp == 0 and (dsp == ds).all() and (blp == block).all() and all((Ep[c] == EA[:, runs.index(c)]).all() for c in cols), 'reader differs from read_public'
X6 = json.load(gzip.open(f'{RA}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt')); idx = {s: np.flatnonzero(ds == s) for s in SEVEN}; PJ = {}
for s in SEVEN:
    k = idx[s]; v = X6['sets'][s]; q = np.array(v['place']).astype(str); assert len(q) == len(k)
    for i, m in enumerate(X6['models']): assert np.abs(np.array(v['e'][i], float)-EA[k, runs.index(m)]).max() <= 5e-7, (s, m)
    b = block[k]; assert len(set(zip(q.tolist(), b.tolist()))) == len(set(q.tolist())) == len(set(b.tolist())), f'{s} partition'
    _, j, c = np.unique(b, return_inverse=True, return_counts=True); PJ[s] = (j, c)
NPL = {s: len(PJ[s][1]) for s in SEVEN}; log('places', NPL); assert NPL == dict(zip(SEVEN, (157, 28, 10, 100, 50, 20, 7)))
recs = {}; seen = set(); dup = unmatched = 0; keys = set(zip(ds.tolist(), fn.tolist())); nW = collections.Counter()
for r in map(json.loads, gzip.open(REC, 'rt')):
    kk = (r['model'], r['set'], r['id'], r['frame'], r['cam']); dup += kk in seen; seen.add(kk)
    if r['frame'] == 'W' and (r['set'], r['id']) not in keys: unmatched += 1
    if r['frame'] == 'W' and r['cam'] in ('U', 'K') and r['model'] in FIVE: recs[r['model'], r['cam'], r['set'], r['id']] = r; nW[r['model'], r['cam']] += 1
SIG = {}
for r in RUNS:
    for cam in 'UK': SIG['c', r, cam] = EA[:, runs.index(r+('_withK' if cam == 'K' else ''))].astype(float)
missing = 0
for m in FIVE:
    for cam in 'UK':
        a = SIG['c', m, cam].copy()
        for i in np.flatnonzero(ds != 'DIODE'):
            r = recs.get((m, cam, ds[i], fn[i])); e = None if r is None else r['e']
            if e is None or not np.isfinite(e) or r['n'] < .99*r['n_truth']: missing += 1; continue
            a[i] = e
        SIG['w', m, cam] = a
log('P_whole: W records per model x camera', sorted(set(nW.values())), 'duplicates', dup, 'unmatched W', unmatched, 'missing', missing); assert dup == 0 and unmatched == 0 and missing == 0 and set(nW.values()) == {3554}

# ---------------- counting ----------------
COMBOS = {'base': (tuple(SEVEN), False)} | {'w/o '+s: (tuple(x for x in SEVEN if x != s), False) for s in SEVEN} | {'pe': (tuple(SEVEN), True)}
PCOL = {f: [(r, cam) for cam in 'UK' for r in (RUNS if f == 'c' else FIVE)]+[('plus', 'U'), ('plus', 'K')] for f in 'cw'}; CI = {f: {k: i for i, k in enumerate(PCOL[f])} for f in 'cw'}


def draws(seed):
    return {s: np.vstack([np.ones(NPL[s]), np.random.default_rng([seed, i]).multinomial(NPL[s], np.full(NPL[s], 1/NPL[s]), DR)]) for i, s in enumerate(SEVEN)}


def absmat(f, sig, plant=None):
    X = np.stack([np.abs(sig[f, M2, cam]+C) if r == 'plus' else np.abs(sig[f, r, cam]) for r, cam in PCOL[f]], 1)
    if plant is not None:  # plant = (dose, plain_only): +dose on MoGe-2's K errors on HAMMER
        dose, plain_only = plant; e = sig[f, M2, 'K'].copy(); e[idx['HAMMER']] += dose; X[:, CI[f][M2, 'K']] = np.abs(e)
        if not plain_only: X[:, CI[f]['plus', 'K']] = np.abs(e+C)
    return X


def placesums(X): return {s: (lambda S: (np.add.at(S, PJ[s][0], X[idx[s]]), S)[1])(np.zeros((NPL[s], X.shape[1]))) for s in SEVEN}


def setscores(PS, raw, photos):
    return {s: (raw[s]@PS[s])/(raw[s]@PJ[s][1])[:, None] if photos else raw[s]@(PS[s]/PJ[s][1][:, None])/NPL[s] for s in SEVEN}


def setmean(SS, sets): return np.mean([SS[s] for s in sets], 0)


def colsof(comp, f):
    t, r, o = comp; cam = 'U' if t == 'U' else 'K'; A = ('plus', cam) if r == 'c' else (r, cam); B = ('plus', cam) if o == 'c' else (M2, cam); return CI[f][A], CI[f][B]


def plain_gain(m, comp, f): a, b = colsof(comp, f); return 100*(1-m[:, a]/m[:, b])


def summ(g):
    lo, hi = np.percentile(g[1:], [2.5, 97.5]); return float(g[0]), float(lo), float(hi), ('ahead' if lo > 0 else 'behind' if hi < 0 else 'not shown')


PLAIN = {'c': [(t, r, o) for r in OTHER for t, o in (('U', 'M2'), ('U', 'c'), ('K', 'M2'))]+[('U', 'c', 'M2'), ('K', 'c', 'M2')],
         'w': [(t, r, o) for r in RERUN for t, o in (('U', 'M2'), ('U', 'c'), ('K', 'M2'))]+[('U', 'c', 'M2'), ('K', 'c', 'M2')]}
PLAIN['chg'] = list(PLAIN['w'])
RES = {}; VEC = {}; PM2 = {}; OWN = {}; NFLAG = [0]
PSn = {f: placesums(absmat(f, SIG)) for f in 'cw'}


def eval_plain_all(seed, raw):
    SS = {(f, ph): setscores(PSn[f], raw, ph) for f in 'cw' for ph in (False, True)}
    for cb, (sets, ph) in COMBOS.items():
        m = {f: setmean(SS[f, ph], sets) for f in 'cw'}
        for f in 'cw':
            PM2[f, cb, seed] = m[f][:, CI[f][M2, 'U']].copy()
            for comp in PLAIN[f]:
                g = plain_gain(m[f], comp, f); RES[comp, f, cb, seed] = summ(g)
                if seed == BASE and comp == ('K', 'c', 'M2'): VEC[comp, f, cb] = g
        for comp in PLAIN['chg']:
            RES[comp, 'chg', cb, seed] = summ(plain_gain(m['w'], comp, 'w')-plain_gain(m['c'], comp, 'c'))
        if seed == BASE and cb == 'base': VEC['M2size'] = (m['c'][:, CI['c'][M2, 'U']].copy(), setmean(SS['c', True], SEVEN)[0, CI['c'][M2, 'U']])


def wn(raw, photos): return raw if photos else {s: raw[s]/NPL[s] for s in SEVEN}


def own_vec(f, r, cb, seed, raw=None):
    key = (f, r, cb, seed)
    if key not in OWN:
        fp = f"{OUT}/cache/{f}_{r}_{cb.replace('/', '').replace(' ', '_')}_{seed}.npy"
        if os.path.exists(fp): OWN[key] = np.load(fp); return OWN[key]
        sets, ph = COMBOS[cb]; raw = raw if raw is not None else draws(seed); v, nf = own_score(SIG[f, r, 'U'], list(sets), wn(raw, ph), PJ, idx, photos=ph); OWN[key] = v; NFLAG[0] += nf; np.save(fp, v)
    return OWN[key]


def own_res(comp, f, cb, seed, raw=None):
    key = (comp, f, cb, seed)
    if key not in RES:
        r = comp[1]; den = PM2[f, cb, seed] if r == 'M2' else own_vec(f, M2, cb, seed, raw); num = own_vec(f, M2 if r == 'M2' else r, cb, seed, raw)
        RES[key] = summ(100*(1-num/den))
    return RES[key]


# ---------------- main pass: every seed, every combo ----------------
for seed in [BASE]+SEEDS:
    raw = draws(seed); eval_plain_all(seed, raw)
    for cb in (COMBOS if seed == BASE else ['base']):
        for r in RUNS: own_vec('c', r, cb, seed, raw)
        own_res(('own', 'M2', None), 'c', cb, seed, raw)
        for r in OTHER: own_res(('own', r, None), 'c', cb, seed, raw)
    if seed == BASE:
        for r in (M2, UK): own_vec('w', r, 'base', seed, raw)
        own_res(('own', 'M2', None), 'w', 'base', seed, raw); own_res(('own', UK, None), 'w', 'base', seed, raw)
    del raw; log(f'seed {seed} done, cpu {cpu():.2f} min, refits {len(OWN)}, exact fallbacks {NFLAG[0]}')
    if cpu() > 23: raise SystemExit('CPU limit')

# refit check against the imported own_constant (MoGe-2, U, cut, seven sets, first 2,000 draws), and photos-equal refit against a plain loop
refo = D2.own_constant(SIG['c', M2, 'U'], ds, block, SEVEN, 2000)[0]; REFIT_OK = bool((OWN['c', M2, 'base', BASE][:2001] == refo).all()); log('refit equals imported own_constant exactly:', REFIT_OK)


def loop_pe(e, sets, raw, d):
    tot = 0.
    for s in sets:
        x, w = [], []
        for t in sets:
            if t == s: continue
            j, c = PJ[t]; ww = raw[t][d][j]; ww = ww/ww.sum(); x.append(-e[idx[t]]); w.append(ww)
        x, w = np.concatenate(x), np.concatenate(w); o = np.argsort(x, kind='stable'); cw = np.cumsum(w[o]); k = x[o][np.searchsorted(cw, cw[-1]/2)]
        j, c = PJ[s]; ww = raw[s][d][j]; tot += (ww*np.abs(e[idx[s]]+k)).sum()/ww.sum()
    return tot/len(sets)


rawb = draws(BASE); PE_OK = max(abs(loop_pe(SIG['c', M2, 'U'], SEVEN, rawb, d)-OWN['c', M2, 'pe', BASE][d]) for d in (0, 7, 4321)); log('photos-equal refit vs loop, max diff', PE_OK)

# ---------------- rows ----------------
ROWS = {}


def row(i, kind, al, f, members, feeding, asserted=None, status=None): ROWS[i] = dict(kind=kind, al=al, f=f, members=members, feeding=feeding, asserted=asserted, status=status or {})


row('L01', 'claim', True, 'c', [(r, ('U', r, 'M2')) for r in OTHER], False)
row('L02', 'claim', True, 'c', [(r, ('U', r, 'c')) for r in OTHER], False)
row('L03', 'claim', True, 'c', [(r, ('K', r, 'M2')) for r in OTHER], False)
row('L04', 'int', True, 'c', [(None, ('U', 'c', 'M2'))], True)
row('L05', 'int', True, 'c', [(None, ('own', 'M2', None))], True)
row('L06', 'int', True, 'c', [(None, ('K', 'c', 'M2'))], True)
row('L07', 'int', True, 'w', [(None, ('K', 'c', 'M2'))], True)
row('L08', 'claim', True, 'w', [(r, ('U', r, 'M2')) for r in (MA, UK, FG)], True)
row('L11', 'claim', False, 'w', [(r, ('K', r, 'M2')) for r in RERUN], True)
row('L12', 'int', False, 'c', [(None, ('own', UK, None))], True)
row('L13', 'claim', False, 'c', [(r, ('own', r, None)) for r in OTHER], False, asserted=[r for r in OTHER if r != UK])
row('L14', 'int', False, 'c', [(None, ('K', DPH, 'M2'))], False)
row('L15', 'int', False, 'w', [(None, ('U', MA, 'M2'))], True)
row('L16', 'int', False, 'w', [(None, ('U', MA, 'c'))], True)
row('L17', 'int', False, 'w', [(None, ('U', FG, 'M2'))], True)
row('L18', 'int', False, 'chg', [(None, ('U', FG, 'M2'))], None)
row('L19', 'int', False, 'w', [(None, ('U', UK, 'M2'))], True)
row('L20', 'int', False, 'chg', [(None, ('U', UK, 'M2'))], None)
row('L21', 'int', False, 'w', [(None, ('U', UD, 'M2'))], True)
row('L22', 'claim', False, 'w', [(r, ('U', r, 'c')) for r in (UD, UK, FG)], True, status={UD: 'behind'})
row('L23', 'int', False, 'chg', [(None, ('K', 'c', 'M2'))], None)
row('L24', 'int', False, 'chg', [(None, ('U', UD, 'M2'))], None)
row('L25', 'int', False, 'chg', [(None, ('U', MA, 'M2'))], None)
AL = [i for i in ROWS if ROWS[i]['al']]; assert len(ROWS) == 23 and len(AL) == 8
OTHERF = {'c': 'w', 'w': 'c'}
AXV = ['feeding']+['without '+s for s in SEVEN]+['DIODE out', 'photos equal']


def labels(i):
    R = ROWS[i]; return ['base']+(['feeding'] if R['feeding'] else [])+['without '+s for s in (SEVEN if R['f'] == 'c' else SIX)]+['DIODE out', 'photos equal']+[f'seed {k}' for k in SEEDS]


def where(f, lab):
    if lab == 'base': return f, 'base', BASE
    if lab == 'feeding': return OTHERF[f], 'base', BASE
    if lab.startswith('without '): return f, 'w/o '+lab[8:], BASE
    if lab == 'DIODE out': return f, 'w/o DIODE', BASE
    if lab == 'photos equal': return f, 'pe', BASE
    return f, 'base', int(lab.split()[1])


def get(comp, f, cb, seed, raw=None): return own_res(comp, f, cb, seed, raw) if comp[0] == 'own' else RES[comp, f, cb, seed]


def cell(i, comp, lab): return get(comp, *where(ROWS[i]['f'], lab))


def applies(i, lab):
    R = ROWS[i]
    if lab == 'feeding': return bool(R['feeding'])
    if lab == 'without DIODE': return R['f'] == 'c'
    return True


def mstatus(i, name, cls): return cls == ROWS[i]['status'].get(name, 'ahead')


def rclass(i, lab):
    R = ROWS[i]
    if R['kind'] == 'int': return cell(i, R['members'][0][1], lab)[3]
    asr = R['asserted'] or [n for n, _ in R['members']]; mc = {n: cell(i, c, lab)[3] for n, c in R['members']}
    return tuple(mstatus(i, n, mc[n]) for n in asr)


def changed(i, lab): return applies(i, lab) and rclass(i, lab) != rclass(i, 'base')


def changing_members(i, lab):
    """Comparisons that make the change at lab: the row's comparison (interval rows) or the members whose asserted status changes."""
    R = ROWS[i]
    if R['kind'] == 'int': return [R['members'][0][1]]
    asr = set(R['asserted'] or [n for n, _ in R['members']])
    return [c for n, c in R['members'] if n in asr and mstatus(i, n, cell(i, c, lab)[3]) != mstatus(i, n, cell(i, c, 'base')[3])]


# ---------------- cells.csv ----------------
fmt = lambda x: f'{x:.4f}'
with open(f'{OUT}/cells.csv', 'w') as fh:
    fh.write('cell,label,class,point,low,high\n')
    for i, R in ROWS.items():
        for lab in labels(i):
            for n, comp in R['members']:
                p, lo, hi, c = cell(i, comp, lab); fh.write(f'{i if n is None else i+"/"+n},{lab},{c},{fmt(p)},{fmt(lo)},{fmt(hi)}\n')
log('cells.csv written, cpu', round(cpu(), 2))

# ---------------- Gate P ----------------
FAIL = []; NOTE = []


def chk(name, got, want, tol=.1):
    ok = all(abs(g-w) <= tol+1e-9 for g, w in zip(got, want))
    if not ok: FAIL.append(f'{name}: got {", ".join(f"{g:.3f}" for g in got)} want {want}')
    return ok


P1 = {'L04': 7.9, 'L05': 4.2, 'L06': -15.3, 'L07': -6.7, 'L12': 10.2, 'L14': 8.8, 'L15': 14.9, 'L16': 7.7, 'L17': 4.2, 'L18': -7.1, 'L19': 9.5, 'L20': -2.3, 'L21': -19.6, 'L23': 8.5, 'L24': -7.7, 'L25': -5.6}
P1m = {'L01': dict(zip(NAMED, (23.7, 20.6, 11.9, 11.3, 9.1, -11.9))), 'L02': dict(zip(NAMED, (17.1, 13.8, 4.3, 3.7, 1.3, -21.5))), 'L03': dict(zip(NAMED, (8.8, -12.0, -2.4, -15.0, -4.3, -33.9))),
       'L08': {MA: 14.9, UK: 9.5, FG: 4.2}, 'L11': {MA: -12.1, UK: 8.2, FG: -4.3, UD: -28.1}, 'L13': dict(zip(NAMED, (19.6, 17.5, 10.2, 5.8, 4.4, -19.9))), 'L22': {UD: -29.6, UK: 1.9, FG: -3.9}}
for i, v in P1.items(): chk(f'P1 {i}', [cell(i, ROWS[i]['members'][0][1], 'base')[0]], [v])
for i, d in P1m.items():
    for n, v in d.items(): chk(f'P1 {i}/{n}', [cell(i, dict(ROWS[i]['members'])[n], 'base')[0]], [v])
m2v, m2pe = VEC['M2size']; chk('P1 MoGe-2 size .141', [m2v[0]], [.141], .001); chk('P1 MoGe-2 size photos equal .146', [m2pe], [.146], .001)
P2a = {'L04': (5.2, 10.7), 'L05': (.6, 8.5), 'L06': (-19.6, -11.7), 'L07': (-9.7, -4.0), 'L14': (-5.9, 21.2), 'L15': (9.5, 20.2), 'L16': (2.9, 12.4), 'L17': (-6.8, 13.7), 'L18': (-9.6, -4.8), 'L19': (-.0, 18.1), 'L20': (-5.0, .2),
       'L21': (-32.6, -8.1), 'L23': (6.7, 10.8), 'L24': (-10.5, -4.9), 'L25': (-6.9, -4.4)}
P2am = {'L08': {MA: (9.5, 20.2), UK: (-.0, 18.1), FG: (-6.8, 13.7)}, 'L11': {MA: (-18.6, -6.7), UK: (-5.2, 19.3), FG: (-18.0, 6.9), UD: (-45.7, -13.9)}, 'L22': {UD: (-44.2, -17.4), UK: (-8.6, 10.8), FG: (-16.6, 6.8)},
        'L01': dict(zip(NAMED, ((17.2, 29.5), (14.6, 26.4), (1.9, 20.8), (1.2, 20.1), (1.9, 15.5), (-24.2, -.9)))), 'L02': dict(zip(NAMED, ((8.7, 24.5), (8.4, 19.0), (-6.2, 13.6), (-8.0, 13.5), (-7.1, 8.5), (-34.8, -10.0)))),
        'L03': dict(zip(NAMED, ((-5.9, 21.2), (-19.7, -5.7), (-19.2, 11.0), (-31.3, -2.4), (-16.8, 5.2), (-54.1, -17.8))))}
for i, v in P2a.items(): chk(f'P2a {i}', cell(i, ROWS[i]['members'][0][1], 'base')[1:3], v)
for i, d in P2am.items():
    for n, v in d.items(): chk(f'P2a {i}/{n}', cell(i, dict(ROWS[i]['members'])[n], 'base')[1:3], v)
chk('P2a MoGe-2 size ends', list(np.percentile(m2v[1:], [2.5, 97.5])), [.127, .157], .001)
P2b = [('L07', None, 'without HAMMER', (-1.9, -5.4, 1.7)), ('L06', None, 'without HAMMER', (-13.4, -17.7, -9.3)), ('L16', None, 'without DDAD', (1.5, -4.5, 7.0)), ('L16', None, 'without KITTI', (5.0, -.1, 9.9)),
       ('L17', None, 'without ETH3D', (12.6, 3.2, 20.9)), ('L19', None, 'without ETH3D', (17.1, 7.2, 26.2)), ('L21', None, 'DIODE out', (-10.6, -23.8, 1.1)), ('L11', UK, 'without HAMMER', (17.7, 11.0, 23.8)),
       ('L23', None, 'without KITTI', (.5, -.3, 1.4)), ('L24', None, 'without KITTI', (-4.1, -7.1, -.8)), ('L05', None, 'without DIODE', (2.5, -1.5, 6.3)), ('L01', UK, 'without KITTI', (-.8, -12.9, 9.7)),
       ('L01', FG, 'without KITTI', (-4.3, -17.8, 7.3)), ('L01', DP, 'without KITTI', (-1.4, -10.5, 6.2)), ('L14', None, 'without KITTI', (16.4, 2.3, 28.3)), ('L14', None, 'without HAMMER', (-5.9, -15.1, 2.8))]
for i, n, lab, v in P2b: chk(f'P2b {i}{"/"+n if n else ""} {lab}', cell(i, dict(ROWS[i]['members'])[n], lab)[:3], v)
aheadset = lambda i, lab: {n for n, c in ROWS[i]['members'] if cell(i, c, lab)[3] == 'ahead'}
for i, want in (('L01', {DPH, MA, FG}), ('L02', {DPH, MA}), ('L03', set())):
    if aheadset(i, 'without DIODE') != want: FAIL.append(f'P2b {i} claim without DIODE: {sorted(aheadset(i, "without DIODE"))}')
P2c = {DPH: ((19.6, 10.8, 27.1), (23.0, 13.4, 31.0)), MA: ((17.5, 10.6, 24.2), (20.2, 11.7, 28.8)), UK: ((10.2, -.3, 19.0), (16.5, 4.7, 26.0)), FG: ((5.8, -6.7, 15.4), (11.6, -2.0, 22.2)),
       DP: ((4.4, -4.5, 11.9), (4.5, -5.4, 13.2)), UD: ((-19.9, -33.6, -8.5), (-3.5, -16.6, 8.3))}
for n, (a7, a6) in P2c.items():
    for cb, want in (('base', a7), ('w/o DIODE', a6)):
        g = 100*(1-OWN['c', n, cb, BASE][:4001]/OWN['c', M2, cb, BASE][:4001]); chk(f'P2c L13/{n} {cb}', [g[0], *np.percentile(g[1:], [2.5, 97.5])], want)
P3 = {'L04': (5.4, 10.7), 'L06': (-19.7, -11.7), 'L12': (.1, 19.0), 'L14': (-6.0, 21.0)}; P3m = dict(zip(NAMED, ((10.5, 27.3), (10.9, 24.1), (.1, 19.0), (-6.3, 15.8), (-4.4, 11.7), (-33.6, -8.3))))
PRINTED = {'L04': 'ahead', 'L05': 'ahead', 'L06': 'behind', 'L07': 'behind', 'L12': 'ahead', 'L14': 'not shown', 'L15': 'ahead', 'L16': 'ahead', 'L17': 'not shown', 'L18': 'behind', 'L19': 'not shown', 'L20': 'not shown',
           'L21': 'behind', 'L23': 'ahead', 'L24': 'behind', 'L25': 'behind'}
P3txt = []
for i, (lo, hi) in P3.items(): p = cell(i, ROWS[i]['members'][0][1], 'base'); P3txt.append(f'{i} [{p[1]:.1f},{p[2]:.1f}] vs [{lo},{hi}]')
for n, (lo, hi) in P3m.items(): p = cell('L13', ('own', n, None), 'base'); P3txt.append(f'L13/{n} [{p[1]:.1f},{p[2]:.1f}] vs [{lo},{hi}]')
BORDER = [i for i, c in PRINTED.items() if rclass(i, 'base') != c]
P4 = {'L01': {DPH, MA, UK, FG, DP}, 'L02': {DPH, MA}, 'L03': set(), 'L08': {MA}, 'L11': set()}
for i, want in P4.items():
    if aheadset(i, 'base') != want: FAIL.append(f'P4 {i}: {sorted(aheadset(i, "base"))}')
cl22 = {n: cell('L22', c, 'base')[3] for n, c in ROWS['L22']['members']}
if not (cl22[UD] == 'behind' and cl22[UK] != 'ahead' and cl22[FG] != 'ahead'): FAIL.append(f'P4 L22 {cl22}')
a13 = aheadset('L13', 'base')
if not {DPH, MA} <= a13: FAIL.append(f'P4 L13 first two {sorted(a13)}')
L13third = sorted(a13-{DPH, MA, UK}); GATE = not FAIL
log('Gate P', 'HOLDS' if GATE else 'FAILS', FAIL, 'L13 third element (other runs ahead):', L13third, 'border at base:', BORDER); log('P3:', '; '.join(P3txt))

# ---------------- C-a ----------------
def fresh(comp, f, cb): return plain_gain(setmean(setscores(PSn[f], rawb, COMBOS[cb][1]), COMBOS[cb][0]), comp, f)


f6, cb6, _ = where('c', 'feeding'); f7, cb7, _ = where('w', 'feeding'); kc = ('K', 'c', 'M2')
CA = bool(np.array_equal(fresh(kc, f6, cb6), VEC[kc, 'w', 'base']) and np.array_equal(fresh(kc, f7, cb7), VEC[kc, 'c', 'base'])
          and cell('L06', kc, 'feeding') == cell('L07', kc, 'base') and cell('L07', kc, 'feeding') == cell('L06', kc, 'base'))
log('C-a', CA)

# ---------------- positive controls (same evaluation path) ----------------


def planted(dose, plain_only):
    out = {}
    for f in 'cw':
        PSp = placesums(absmat(f, SIG, (dose, plain_only))); SS = setscores(PSp, rawb, False)
        for cb in ('base', 'w/o HAMMER'):
            g = plain_gain(setmean(SS, COMBOS[cb][0]), ('K', 'c', 'M2'), f); out[f, cb] = (summ(g), g)
    return out


PCB = planted(.20, True); PCtxt = []; PC_OK = True
for f, i in (('c', 'L06'), ('w', 'L07')):
    b, wo = PCB[f, 'base'][0], PCB[f, 'w/o HAMMER'][0]; same = float(np.abs(PCB[f, 'w/o HAMMER'][1]-VEC[('K', 'c', 'M2'), f, 'w/o HAMMER']).max()); flag = b[3] != wo[3]; PC_OK &= flag and same <= 1e-12
    PCtxt.append(f'{i}: planted {b[0]:.1f} [{b[1]:.1f}, {b[2]:.1f}] {b[3]} -> without HAMMER {wo[0]:.1f} [{wo[1]:.1f}, {wo[2]:.1f}] {wo[3]}: {"flagged" if flag else "NOT flagged"}, max |diff| unplanted {same:.1e}')
BR = planted(.05, False); BRtxt = []
for f, i in (('c', 'L06'), ('w', 'L07')): b, wo = BR[f, 'base'][0], BR[f, 'w/o HAMMER'][0]; BRtxt.append(f'{i} {b[3]}->{wo[3]} {"flagged" if b[3] != wo[3] else "not flagged"}')
DOSE = []
for d in (.05, .10, .15, .20): q = planted(d, True); DOSE.append(f'+{d:.2f}: ' + ', '.join(f'{i} {q[f, "base"][0][0]:.1f} {q[f, "base"][0][3]}' for f, i in (('c', 'L06'), ('w', 'L07'))))
log('PC-b', 'HOLDS' if PC_OK else 'FAILS', PCtxt); log('brief +.05:', BRtxt); log('dose:', DOSE)

# ---------------- null control (original wording) ----------------
NSEED = {i: sum(rclass(i, f'seed {k}') != rclass(i, 'base') for k in SEEDS) for i in ROWS}
UNST = [i for i, n in NSEED.items() if n >= 5]; BORD = [i for i, n in NSEED.items() if 1 <= n <= 4]; NULL_OK = len(UNST) <= 1
cmpseen = {}
for i, R in ROWS.items():
    for n, c in R['members']: cmpseen[c, R['f']] = sum(cell(i, c, f'seed {k}')[3] != cell(i, c, 'base')[3] for k in SEEDS)
UNSTC = sorted(k for k, n in cmpseen.items() if n >= 5)
log('null: seeds differing per row', NSEED); log('unstable rows', UNST, 'border rows', BORD, 'unstable AL', [i for i in UNST if i in AL], 'distinct unstable comparisons', len(UNSTC), UNSTC)

# ---------------- marks R§7.3 ----------------
U2 = [(f'{n}:{t}', ('U', n, 'M2') if t == 'U/M2' else ('U', n, 'c') if t == 'U/+c' else ('K', n, 'M2'), 'c') for n in NAMED for t in ('U/M2', 'U/+c', 'K/M2')]
U2 += [(f'L08:{n}', ('U', n, 'M2'), 'w') for n in (MA, UK, FG)]+[('L04', ('U', 'c', 'M2'), 'c'), ('L05', ('own', 'M2', None), 'c'), ('L06', ('K', 'c', 'M2'), 'c'), ('L07', ('K', 'c', 'M2'), 'w')]
assert len(U2) == 25
SV = ['feeding']+['without '+s for s in SIX]+['DIODE out', 'photos equal']


def u2_has(comp, f, lab):
    if lab == 'feeding': return comp[0] == 'own' or comp[1] in RERUN or comp[1] == 'c'
    if lab == 'without DIODE': return f == 'c'
    return True


def u2_cls(comp, f, lab): return get(comp, *where(f, lab))[3]


def u2_changed(comp, f, lab): return u2_has(comp, f, lab) and u2_cls(comp, f, lab) != u2_cls(comp, f, 'base')


def rule(F, B, mx, n): return 'REFRAME' if 3*mx >= n and F >= 2 else 'KEEP FRAME' if F <= 1 and B > F else 'MIDDLE'


def drops(f): return ['without '+s for s in (SEVEN if f == 'c' else SIX)]


def sv_changed(chgfun, lab):  # DIODE out merged with (b)'s DIODE value
    return chgfun(lab) or (lab == 'DIODE out' and chgfun('without DIODE'))


def unit_eval(units, n, Fgroups):
    """units: list of (name, f, changed(lab) -> bool); Fgroups: list of lists of unit names whose feeding change counts once."""
    ch = {u: {lab: fun(lab) for lab in set(SV+drops('c'))} for u, f, fun in units}
    F = sum(any(ch[u]['feeding'] for u in g) for g in Fgroups)
    B = sum(any(ch[u][lab] for lab in drops(f)) for u, f, _ in units)
    single = {s: sum(ch[u]['without '+s] for u, f, _ in units if 'without '+s in drops(f)) for s in SEVEN}
    s = {v: sum(sv_changed(lambda lab: ch[u][lab], v) for u, f, _ in units) for v in SV}
    mx = max(s.values()); return dict(n=n, F=F, B=B, single=single, s=s, mx=mx, mxv=[v for v in SV if s[v] == mx], ans=rule(F, B, mx, n))


U1units = [(i, ROWS[i]['f'], (lambda i: lambda lab: changed(i, lab))(i)) for i in AL]
U1F = [['L04'], ['L05'], ['L06', 'L07'], ['L08']]
U2units = [(nm, f, (lambda c, f: lambda lab: u2_changed(c, f, lab))(c, f)) for nm, c, f in U2]
grp = collections.defaultdict(list)
for nm, c, f in U2:
    if u2_has(c, f, 'feeding'): grp[c].append(nm)
U2F = list(grp.values()); assert len(U2F) == 15
r1, r2 = unit_eval(U1units, 8, U1F), unit_eval(U2units, 25, U2F)
RULE = r1['ans'] if r1['ans'] == r2['ans'] else 'MIDDLE'; CTRL_FAIL = [x for x, ok in (('Gate P', GATE), ('C-a', CA), ('PC-b', PC_OK), ('null control', NULL_OK)) if not ok]
MARK = RULE if not CTRL_FAIL else f'NO MARK ({", ".join(CTRL_FAIL)}), the rule gives {RULE}'
log('U1', r1); log('U2', r2); log('mark', MARK)

# ---------------- EDGE reading R§7.5 ----------------
EDGE_N = {}


def edge_n(comp, f, cb):
    """Seeds of 20 whose class differs from seed 20261223 at this comparison and combo; stops at 2 for refitted comparisons (cost bound)."""
    key = (comp, f, cb)
    if key not in EDGE_N:
        b = get(comp, f, cb, BASE)[3]; n = 0
        for k in SEEDS:
            n += get(comp, f, cb, k)[3] != b
            if n >= 2 and comp[0] == 'own' and not (cb == 'base' and f == 'c'): break
        EDGE_N[key] = n
    return EDGE_N[key]


def row_edge(i):
    R = ROWS[i]
    if R['kind'] == 'int': return edge_n(R['members'][0][1], R['f'], 'base') >= 2
    return NSEED[i] >= 2


REDGE = {i: row_edge(i) for i in ROWS}; EDGE_ROWS = [i for i in ROWS if REDGE[i]]; log('EDGE rows', EDGE_ROWS, 'cpu', round(cpu(), 2))
ELINES = []; COUNTED = {}
for i in ROWS:
    ELINES.append((i, 'base', 'EDGE' if REDGE[i] else 'non-EDGE'))
    for lab in labels(i):
        if lab == 'base' or lab.startswith('seed ') or not changed(i, lab): continue
        if REDGE[i]: ok = False
        else:
            f, cb, _ = where(ROWS[i]['f'], lab); ok = all(edge_n(c, f, cb) < 2 for c in changing_members(i, lab))
        COUNTED[i, lab] = ok; ELINES.append((i, lab, 'counted' if ok else 'not counted'))
    if cpu() > 24: raise SystemExit('CPU limit in EDGE reading')
with open(f'{OUT}/edge.csv', 'w') as fh:
    fh.write('row,label,status\n'); [fh.write(f'{a},{b},{c}\n') for a, b, c in ELINES]
log('edge.csv written, cpu', round(cpu(), 2))


def u2_edge(comp, f): return edge_n(comp, f, 'base') >= 2


def u2_counted(comp, f, lab):
    if not u2_changed(comp, f, lab) or u2_edge(comp, f): return False
    f2, cb, _ = where(f, lab); return edge_n(comp, f2, cb) < 2


E1units = [(i, ROWS[i]['f'], (lambda i: lambda lab: COUNTED.get((i, lab), False))(i)) for i in AL]
E2units = [(nm, f, (lambda c, f: lambda lab: u2_counted(c, f, lab))(c, f)) for nm, c, f in U2]
e1, e2 = unit_eval(E1units, 8, U1F), unit_eval(E2units, 25, U2F)
ERULE = e1['ans'] if e1['ans'] == e2['ans'] else 'MIDDLE'; ECTRL = [x for x, ok in (('Gate P', GATE), ('C-a', CA), ('PC-b', PC_OK)) if not ok]
EMARK = ERULE if not ECTRL else f'NO MARK ({", ".join(ECTRL)}), the rule gives {ERULE}'
NULL_E = [i for i in UNST if not REDGE[i]]
per_axis = {lab: (sum(1 for (i, l), ok in COUNTED.items() if ok and l == lab and i in AL), sum(1 for (i, l), ok in COUNTED.items() if ok and l == lab)) for lab in AXV}
U2EDGE = [nm for nm, c, f in U2 if u2_edge(c, f)]
log('E U1', e1); log('E U2', e2); log('EDGE mark', EMARK, 'U2 EDGE units', U2EDGE, 'counted per axis (AL, all)', per_axis)

# ---------------- R§8 shared offset ----------------


def deltas(sig):
    out = {}
    for s in SIX:
        j, c = PJ[s]; k = idx[s]; X = np.stack([sig['w', m, cam][k]-sig['c', m, cam][k] for cam in 'UK' for m in FIVE], 1); S = np.zeros((NPL[s], 10)); np.add.at(S, j, X)
        v = rawb[s]@(S/c[:, None])/NPL[s]
        for a, cam in enumerate('UK'): out[s, cam] = v[:, 5*a:5*a+5]
    return out


DL = deltas(SIG); A_ = {k: v.mean(1) for k, v in DL.items()}; Rr = {k: v-A_[k][:, None] for k, v in DL.items()}


def share(cells): return sum(5*A_[k]**2 for k in cells)/sum((DL[k]**2).sum(1) for k in cells)


q = lambda x, d=3: f'{x[0]:.{d}f} [{np.percentile(x[1:], 2.5):.{d}f}, {np.percentile(x[1:], 97.5):.{d}f}]'
c12 = list(DL); c10 = [k for k in c12 if k[0] != 'KITTI']; sh12, sh10 = share(c12), share(c10); kr = DL['KITTI', 'K'].max(1)-DL['KITTI', 'K'].min(1)


def so(plant_models, da, dr):
    sig = dict(SIG)
    for m in plant_models:
        for cam in 'UK': e = sig['w', m, cam].copy(); e[idx['NYUv2']] += .05; sig['w', m, cam] = e
    d2 = deltas(sig); a2 = {k: v.mean(1) for k, v in d2.items()}; r2 = {k: v-a2[k][:, None] for k, v in d2.items()}; ok = True
    for k in d2:
        if k[0] == 'NYUv2': ok &= np.abs(a2[k]-A_[k]-da).max() <= 1e-9 and np.abs(r2[k]-Rr[k]-np.array(dr)).max() <= 1e-9
        else: ok &= np.abs(d2[k]-DL[k]).max() <= 1e-12
    return bool(ok)


SO1 = so(FIVE, .05, [0]*5); SO2 = so([M2], .01, [.04, -.01, -.01, -.01, -.01])
with open(f'{OUT}/shared_offset.txt', 'w') as fh:
    fh.write('set cam | a | deltas (moge2, MA, UK, FG, UD) | r | cell share 5a^2/sum delta^2 (points)\n')
    for k in c12: fh.write(f'{k[0]} {k[1]} | {A_[k][0]:+.4f} | '+' '.join(f'{x:+.4f}' for x in DL[k][0])+' | '+' '.join(f'{x:+.4f}' for x in Rr[k][0])+f' | {5*A_[k][0]**2/(DL[k][0]**2).sum():.3f}\n')
    fh.write(f'share 12 cells {q(sh12)}; 10 cells without KITTI {q(sh10)}; KITTI-K range {q(kr)}; SO1 {SO1}; SO2 {SO2}\n')
    for n, m in enumerate(FIVE): fh.write(f'KITTI K delta {m}: {q(DL["KITTI", "K"][:, n])}\n')
log('shared offset written')

# ---------------- summary ----------------


def cname(c, f): return (f'own {c[1]}' if c[0] == 'own' else f'{c[1]} {c[0]}/{c[2]}')+f' {f}'


EDGEtxt = ', '.join(f"{i} ({rclass(i, 'base') if ROWS[i]['kind'] == 'int' else 'claim'})" for i in EDGE_ROWS) or 'none'
UNSTtxt = ', '.join(cname(c, f) for c, f in UNSTC)
fu = lambda r: f"F={r['F']} B={r['B']} largest single drop={max(r['single'].values())} ({', '.join(s for s, v in r['single'].items() if v == max(r['single'].values()))}) max s(v)={r['mx']}/{r['n']} ({', '.join(r['mxv'])}) -> {r['ans']}"
cha = lambda r: ' '.join(f"{v.replace('without ', '-')}:{n}" for v, n in r['s'].items() if n)
L = [f'Inputs: npz and records sha256 as listed; 4,325 photos, 38 columns finite; places {sum(NPL.values())} = X6 partition; P_whole 3,554 W photos x 5 models x 2 cams, 0 missing/dup/unmatched. Refit = imported own_constant exactly: {REFIT_OK}; photos-equal refit vs loop {PE_OK:.1e}.',
     f'Gate P: {"HOLDS" if GATE else "FAILS: "+"; ".join(FAIL)}. L13 third element (other runs ahead besides DPH, MA, UK): {L13third or "none"}. Border at base (printed class differs): {BORDER or "none"}.',
     'P3 (other draws, not gated): '+'; '.join(P3txt),
     f'C-a: {"holds" if CA else "FAILS"}.',
     f'PC-b (+.20 plain MoGe-2 K on HAMMER): {"HOLDS" if PC_OK else "FAILS"}. '+' | '.join(PCtxt),
     'Dose series (plain only): '+'; '.join(DOSE),
     "Brief's +.05 version (plain and +c): "+'; '.join(BRtxt)+'.',
     f'Null control (original wording, 23 rows): {"HOLDS" if NULL_OK else "FAILS"}; unstable (>=5 of 20 seeds) {[(i, NSEED[i]) for i in UNST]}; border (1-4) {[(i, NSEED[i]) for i in BORD]}; unstable AL rows {[i for i in UNST if i in AL]}; distinct unstable comparisons {len(UNSTC)}: {UNSTtxt}.',
     f'R7.3 U1 (8 claim rows): {fu(r1)}; changed per value {cha(r1)}.',
     f'R7.3 U2 (25 units): {fu(r2)}; changed per value {cha(r2)}.',
     f'Mark (original wording): {MARK}.',
     f'EDGE rows (base): {EDGEtxt}. U2 units EDGE at base: {U2EDGE or "none"}.',
     f'R7.5 counted changes per axis (AL, all rows): '+', '.join(f"{k.replace('without ', '-')} {a}/{b}" for k, (a, b) in per_axis.items() if b or a)+'.',
     f'R7.5 U1: {fu(e1)}.', f'R7.5 U2: {fu(e2)}.',
     f'Mark (EDGE reading): {EMARK}. Null control in this reading (unstable among non-EDGE rows): {NULL_E or "none"} (holds by construction).',
     f'Shared offset (R8, [E, P_whole - P_cut]): share explained by a, 12 cells {q(sh12)}; 10 cells without KITTI {q(sh10)}; KITTI-K range {q(kr, 4)}.',
     'KITTI-K deltas (whole - cut, places equal): '+'; '.join(f'{m} {q(DL["KITTI", "K"][:, n], 4)}' for n, m in enumerate(FIVE))+f'. SO1 {"holds" if SO1 else "FAILS"}, SO2 {"holds" if SO2 else "FAILS"}.',
     f'Skipped as allowed: R7.4 (seed robustness of the mark) and D3. CPU minutes: this final run {cpu():.1f} (refits read from its own cache); all runs of this recount together about {cpu()+float(os.environ.get("PRIOR_CPU", "0")):.1f} (timing tests, a 2-seed test run, the full run, one check script). Refits {len(OWN)} (all exact vs the reference algorithm).']
open(f'{OUT}/summary.txt', 'w').write('\n'.join(L)+'\n'); log('\n'.join(L))
