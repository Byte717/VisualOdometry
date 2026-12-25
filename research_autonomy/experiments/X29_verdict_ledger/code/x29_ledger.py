"""X29: one frozen verdict ledger for paper draft 10. Rules: experiments/X29_verdict_ledger/RULES.md ("R§n" below).
No model is run; no photo, depth map or laser file is opened: stored per-photo size errors only. Every set is exposed [E].
e = median over a photo of ln(predicted / true depth), as stored. Score = mean |x| with photos equal in a place and places equal in a set
(or photos equal in a set, axis d), sets equal. Gain of A over B = 100 (1 - score A / score B), > 0 = A better. Change = gain whole - gain cut.

usage (this Mac; the shared globalEnv does not exist here):
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B code/x29_ledger.py selftest        made-up numbers only; opens no error or record file
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B code/x29_ledger.py dryrun <records folder> <out folder outside X29>
        real structure (sets, places, joins); every error replaced by seeded made-up numbers before use; prints no real value; 2 of the 20 seeds
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B code/x29_ledger.py run <records folder>
        the one run (R§9). <records folder> holds a byte-identical copy of results/x22/records.jsonl.gz and nothing else.
        Writes ledger.out.txt, ledger.csv and shared_offset.out.txt into the X29 folder, refusing to overwrite; each row is flushed as it is done.
`run` stops unless RULES.md and this program are committed and unchanged."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); X29 = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(X29)); REPO = os.path.dirname(RA)
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D        # noqa: E402  (read-only: SEVEN, SEED, OTHER, the Table 5 places)
import e28_without_diode_2 as D2     # noqa: E402  (read-only: own_constant, the reference of the refit)

NPZ = f'{RA}/results/dimed_errors/errors_44runs.npz'; NPZ_SHA = '3a4c1fb53e95c1760082815d90206cfbd97475d31f8aa2656ad7504e863ce04e'
PLACES = f'{RA}/experiments/X6_claim1/odds_exposed_errors.json.gz'; X22_SHA = f'{RA}/results/x22/SHA256.txt'; RULES = f'{X29}/RULES.md'
SEVEN = list(D.SEVEN); SIX = [s for s in SEVEN if s != 'DIODE']; LOCKED = ('delivery_area', 'pipes', 'terrace')
SEED, DRAWS, CONST, PLANT_PC, PLANT_BRIEF, PLANT_SO = 20261223, 10000, .0407, .20, .05, .05; SEEDS_E = list(range(1000, 1020)); CPU_LIMIT = 55*60
DOSES = (.05, .10, .15, .20); TIP = np.round(np.arange(.005, .3001, .005), 3)
M2, MA, UK, FG, UD, DPH, DP = 'moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2', 'depthpro2_h', 'depthpro2'
OTHER = list(D.OTHER); FIVE = [M2, MA, UK, FG, UD]; FOUR = FIVE[1:]; LEADS3 = [MA, UK, FG]; NAMED6 = [DPH, MA, UK, FG, DP, UD]; RUNS19 = [M2]+OTHER
NOT_RERUN = [m for m in OTHER if m not in FIVE]
assert D.SEED == SEED and len(OTHER) == 18 and len(set(OTHER)) == 18 and M2 not in OTHER and all(m in OTHER for m in NAMED6) and len(NOT_RERUN) == 14
OUT = None; PRE = []; T0 = time.process_time(); DRY = False


# ---------------------------------------------------------------- printing
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    if OUT is None: PRE.append(s)
    else: OUT.write(s+'\n'); OUT.flush()


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'
def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def git(*a): return subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True).stdout.strip()
def committed(path): rel = os.path.relpath(path, REPO); return git('ls-files', '--', rel) != '' and git('status', '--porcelain', '--', rel) == ''


def cpu_check(where):
    if time.process_time()-T0 > CPU_LIMIT: say(f'STOPPED: CPU limit of {CPU_LIMIT/60:.0f} min reached at {where}; outputs so far are flushed; a program error (R§9)'); raise SystemExit(3)


# ---------------------------------------------------------------- data (R§3)
def table5_block(s, f, p):
    """Places of Table 5 (code/x12/e28_without_diode.py, read_public): NYUv2 photo number // 8, DDAD clip // 80, else the stored place."""
    return str(int(''.join(c if c.isdigit() else ' ' for c in f).split()[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p


def read_cut():
    """P_cut: {('cut', run, cam): e} for MoGe-2 and the 18 runs, npz order; ds, place labels (Table 5 blocks), fn."""
    assert sha(NPZ) == NPZ_SHA, 'another npz file'
    z = np.load(NPZ); E, ds, fn, pl = z['E'], z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str); runs = [str(r) for r in z['runs']]
    assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D']), 'a locked ETH3D scene'
    assert sorted(set(ds.tolist())) == sorted(SEVEN) and len(ds) == 4325
    blk = np.array([table5_block(s, f, p) for s, f, p in zip(ds, fn, pl)])
    X6 = json.load(gzip.open(PLACES, 'rt'))
    for s in SEVEN:
        k = np.flatnonzero(ds == s); v = X6['sets'][s]; q = np.array(v['place']); assert len(q) == len(k), s
        for i, m in enumerate(X6['models']): assert np.abs(np.array(v['e'][i])-E[k, runs.index(m)]).max() <= 5e-7, f'place file and npz disagree: {s} {m}'
        b = blk[k]; assert len(set(zip(q.tolist(), b.tolist()))) == len(set(q.tolist())) == len(set(b.tolist())), f'{s}: X6 places and Table 5 places differ'
    e = {}
    for m in RUNS19:
        for c in 'UK':
            x = E[:, runs.index(m+('_withK' if c == 'K' else ''))].astype(float); assert np.isfinite(x).all(), f'not finite: {m} {c}'; e['cut', m, c] = x
    return e, ds, blk, fn


def read_whole(folder, ds, fn, e):
    """P_whole: X22's records, frame W, cameras U and K, the five re-run models; DIODE keeps its published errors (R§3)."""
    files = sorted(os.listdir(folder)); assert files == ['records.jsonl.gz'], f'the records folder must hold records.jsonl.gz alone: {files}'
    p = f'{folder}/records.jsonl.gz'; h = sha(p); ref = {ln.split()[1]: ln.split()[0] for ln in open(X22_SHA) if len(ln.split()) == 2}['records.jsonl.gz']
    say(f'input {p} sha256 {h}; results/x22/SHA256.txt: {"matches" if h == ref else "DIFFERS"}'); assert h == ref, 'records.jsonl.gz differs from its committed checksum'
    at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; val = {}; stray = 0
    for r in map(json.loads, gzip.open(p, 'rt')):
        if r['model'] in FIVE and r['frame'] == 'W' and r['cam'] in ('U', 'K'):
            k = (r['set'], r['id'])
            if k not in at: stray += 1; continue
            key = (r['model'], r['cam'], at[k]); assert key not in val, ('twice', key)
            x = r['e']; val[key] = None if x is None or not np.isfinite(x) or r['n'] < .99*r['n_truth'] else float(x)
    assert stray == 0, f'{stray} W records match no npz photo'
    out = {}; need = np.flatnonzero(ds != 'DIODE')
    for m in FIVE:
        for c in 'UK':
            x = e['cut', m, c].copy(); miss = [j for j in need if val.get((m, c, j)) is None]; assert not miss, f'missing whole values: {m} {c} {len(miss)}'
            x[need] = [val[m, c, j] for j in need]; out['whole', m, c] = x
    say(f'P_whole: {len(need)} photos of six sets joined for 5 models x 2 cameras, none missing; DIODE {int((ds == "DIODE").sum())} photos keep the published errors')
    return out


def made_up(e, ds, blk):
    """Dry run: every error replaced by seeded made-up numbers (set offset, place offset, photo noise); no real value survives."""
    g = np.random.default_rng(99); out = {}; pl = {s: np.unique(blk[ds == s], return_inverse=True)[1] for s in SEVEN}
    for k in sorted(e):
        x = np.zeros(len(ds))
        for s in SEVEN:
            j = pl[s]; x[ds == s] = g.normal(0, .1)+g.normal(0, .05, j.max()+1)[j]+g.normal(0, .08, len(j))
        out[k] = x
    for m in FIVE:                                         # whole = cut + a made-up move per set and photo; DIODE unchanged
        for c in 'UK':
            if ('whole', m, c) in out:
                x = out['cut', m, c].copy()
                for s in SIX: x[ds == s] += g.normal(0, .03)+g.normal(0, .02, (ds == s).sum())
                out['whole', m, c] = x
    return out


# ---------------------------------------------------------------- counting (R§5)
class Ctx:
    """Sets, places and draws. W[seed][s]: (DRAWS + 1) x P counts, row 0 = the data; generator [seed, index of s in SEVEN] (X22's draws)."""
    def __init__(self, ds, blk):
        self.ds = ds; self.idx = {s: np.flatnonzero(ds == s) for s in SEVEN}; self.j, self.n, self.P = {}, {}, {}
        for s in SEVEN: _, j = np.unique(blk[self.idx[s]], return_inverse=True); self.j[s] = j; self.n[s] = np.bincount(j); self.P[s] = len(self.n[s])
        self.W = {}

    def w(self, seed):
        if seed not in self.W: self.W[seed] = {s: np.vstack([np.ones(self.P[s]), np.random.default_rng([seed, i]).multinomial(self.P[s], np.full(self.P[s], 1/self.P[s]), DRAWS)]) for i, s in enumerate(SEVEN)}
        return self.W[seed]

    def setmeans(self, X, seed, photos):
        """X: photos x columns (npz order). {s: (DRAWS + 1) x columns} of the set mean."""
        W = self.w(seed); out = {}
        for s in SEVEN:
            x = X[self.idx[s]]; S = np.zeros((self.P[s], X.shape[1])); np.add.at(S, self.j[s], x); c = self.n[s].astype(float)
            out[s] = (W[s]@S)/(W[s]@c)[:, None] if photos else W[s]@(S/c[:, None])/self.P[s]
        return out

    def refit(self, e, sets, seed, photos, chunk=1000):
        """Mean |e + k| over the sets of `sets`, k of a set fitted on the other sets of `sets` (weighted lower median of -e, sets equal), again in
        every draw with the draw's weights; places equal (as e28_without_diode_2.own_constant, same operations) or photos equal. Also row-0 constants."""
        W = self.w(seed); v = np.concatenate([-e[self.idx[s]] for s in sets]); lab = np.concatenate([np.full(len(self.idx[s]), q) for q, s in enumerate(sets)])
        o = np.argsort(v, kind='stable'); v, lab = v[o], lab[o]; out = np.zeros(DRAWS+1); first = {}
        Wn = {s: W[s]/self.P[s] for s in sets}; inv = {s: (1/self.n[s])[self.j[s]] for s in sets}
        for a in range(0, DRAWS+1, chunk):
            if photos: Wp = np.hstack([W[s][a:a+chunk][:, self.j[s]]/(W[s][a:a+chunk]@self.n[s])[:, None] for s in sets])[:, o]
            else: Wp = np.hstack([Wn[s][a:a+chunk][:, self.j[s]]*inv[s] for s in sets])[:, o]
            for q, s in enumerate(sets):
                c = np.cumsum(Wp*(lab != q), 1); k = v[(c >= c[:, -1:]/2).argmax(1)]; m = lab == q; out[a:a+chunk] += (Wp[:, m]*np.abs(k[:, None]-v[m])).sum(1)/len(sets)
                if a == 0: first[s] = float(k[0])
            cpu_check('a refit')
        return out, first


def q3(v): return (float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5)))
def cls(q): return 'ahead' if q[1] > 0 else 'behind' if q[2] < 0 else 'not shown'


class Counter:
    """All scores of one data state (feeding columns, plants). spec = ('abs', run, cam) | ('const', cam) | ('refit', run, cam).
    The '+c' column is |e + .0407| of e[fd, 'const_src', cam] if that key exists (the positive control), else of MoGe-2's e."""
    def __init__(self, ctx, e):
        self.ctx, self.e = ctx, e; self.M = {}; self.R = {}

    def cols(self, fd):
        names = [('abs', m, c) for m in RUNS19 for c in 'UK' if (fd, m, c) in self.e]+[('const', c) for c in 'UK']
        src = lambda c: self.e.get((fd, 'const_src', c), self.e[fd, M2, c])
        return names, np.stack([np.abs(self.e[fd, n[1], n[2]]) if n[0] == 'abs' else np.abs(src(n[1])+CONST) for n in names], 1)

    def means(self, fd, seed, photos):
        k = (fd, seed, photos)
        if k not in self.M: names, X = self.cols(fd); m = self.ctx.setmeans(X, seed, photos); self.M[k] = {n: {s: m[s][:, i] for s in SEVEN} for i, n in enumerate(names)}
        return self.M[k]

    def score(self, spec, fd, sets, seed, photos):
        if spec[0] == 'refit':
            k = (fd, spec[1], spec[2], tuple(sets), seed, photos)
            if k not in self.R: self.R[k] = self.ctx.refit(self.e[fd, spec[1], spec[2]], list(sets), seed, photos)[0]
            return self.R[k]
        M = self.means(fd, seed, photos)[spec]; return np.mean([M[s] for s in sets], 0)

    def gain(self, num, den, fd, sets, seed=SEED, photos=False):
        """Draws of the gain in %; fd 'change' = whole minus cut."""
        if fd == 'change': return self.gain(num, den, 'whole', sets, seed, photos)-self.gain(num, den, 'cut', sets, seed, photos)
        return 100*(1-self.score(num, fd, sets, seed, photos)/self.score(den, fd, sets, seed, photos))

    def drop_seed(self, seed):
        """Free the caches of one seed (R§9: memory)."""
        for k in [k for k in self.M if k[1] == seed]: del self.M[k]
        for k in [k for k in self.R if k[4] == seed]: del self.R[k]


# ---------------------------------------------------------------- rows (R§4.2)
A = lambda m, c: ('abs', m, c); C = lambda c: ('const', c); RF = lambda m, c: ('refit', m, c)


def g(id_, al, fd, num, den, printed): return dict(id=id_, al=al, kind='gain', fd=fd, num=num, den=den, printed=printed)
def claim(id_, al, fd, members, rule, printed, gate=None): return dict(id=id_, al=al, kind='claim', fd=fd, members=members, rule=rule, printed=printed, gate=gate)


ahead_set = lambda r: frozenset(m for m, q in r.items() if cls(q) == 'ahead')
ROWS = [
    claim('L01', True, 'cut', {m: (A(m, 'U'), A(M2, 'U')) for m in OTHER}, ahead_set, frozenset({DPH, MA, UK, FG, DP})),
    claim('L02', True, 'cut', {m: (A(m, 'U'), C('U')) for m in OTHER}, ahead_set, frozenset({DPH, MA})),
    claim('L03', True, 'cut', {m: (A(m, 'K'), A(M2, 'K')) for m in OTHER}, ahead_set, frozenset()),
    g('L04', True, 'cut', C('U'), A(M2, 'U'), 'ahead'),
    g('L05', True, 'cut', RF(M2, 'U'), A(M2, 'U'), 'ahead'),
    g('L06', True, 'cut', C('K'), A(M2, 'K'), 'behind'),
    g('L07', True, 'whole', C('K'), A(M2, 'K'), 'behind'),
    claim('L08', True, 'whole', {m: (A(m, 'U'), A(M2, 'U')) for m in LEADS3}, ahead_set, frozenset({MA})),
    claim('L11', False, 'whole', {m: (A(m, 'K'), A(M2, 'K')) for m in FOUR}, ahead_set, frozenset()),
    g('L12', False, 'cut', RF(UK, 'U'), RF(M2, 'U'), 'ahead'),
    claim('L13', False, 'cut', {m: (RF(m, 'U'), RF(M2, 'U')) for m in OTHER}, lambda r: (cls(r[DPH]) == 'ahead', cls(r[MA]) == 'ahead', ahead_set(r)-{DPH, MA, UK}),
          (True, True, frozenset()), gate=2),      # Gate P4 gates only the first two elements (R§6)
    g('L14', False, 'cut', A(DPH, 'K'), A(M2, 'K'), 'not shown'),
    g('L15', False, 'whole', A(MA, 'U'), A(M2, 'U'), 'ahead'),
    g('L16', False, 'whole', A(MA, 'U'), C('U'), 'ahead'),
    g('L17', False, 'whole', A(FG, 'U'), A(M2, 'U'), 'not shown'),
    g('L18', False, 'change', A(FG, 'U'), A(M2, 'U'), 'behind'),
    g('L19', False, 'whole', A(UK, 'U'), A(M2, 'U'), 'not shown'),
    g('L20', False, 'change', A(UK, 'U'), A(M2, 'U'), 'not shown'),
    g('L21', False, 'whole', A(UD, 'U'), A(M2, 'U'), 'behind'),
    claim('L22', False, 'whole', {m: (A(m, 'U'), C('U')) for m in (UD, UK, FG)}, lambda r: (cls(r[UD]) == 'behind', cls(r[UK]) != 'ahead', cls(r[FG]) != 'ahead'), (True, True, True)),
    g('L23', False, 'change', C('K'), A(M2, 'K'), 'ahead'),
    g('L24', False, 'change', A(UD, 'U'), A(M2, 'U'), 'behind'),
    g('L25', False, 'change', A(MA, 'U'), A(M2, 'U'), 'behind'),
]
NOT_COMPUTED = [('L09', True, '[F] average of four over MetricAnything, three later sets, cut', '16.5 [5.2, 27.6]', 'ahead', 'three later sets: not in P_cut or P_whole'),
                ('L10', True, '[P] average of four over UniK3D-L (best of five), three later sets, cut', '8.1 [-8.2, 21.1]', 'not shown', 'three later sets'),
                ('L26', True, 'our size network over MoGe-2 plus .0407, seven sets, our own MoGe-2 run, cut', '3.8 [-1.3, 8.4]', 'not shown', 'our own run (results/r4_C1), not in P_cut or P_whole'),
                ('L27', True, 'place part of the two lines shown on five of seven sets, cut and whole', '.46 to .78; five of seven', 'holds', 'a per-set count, not a gain; (b) and (c) do not apply; X22 shared count gave the same five on both feedings'),
                ('L28', False, '[P] UniK3D over MoGe-2, true camera, three later sets', '23.7 [12.8, 35.0]', 'ahead', 'three later sets'),
                ('L29', False, '[P] UniDepthV2 over MoGe-2, true camera, three later sets', '37.5 [27.8, 46.5]', 'ahead', 'three later sets'),
                ('L30', False, 'another model of the same line adds less over the pair mean than one of the other line (Table 3)', '5.8 [4.9, 7.0] vs 16.1 [14.2, 18.2]', 'holds', 'a pair statistic compared across two intervals, counted with every NYUv2 and DDAD photo as a place'),
                ('L31', False, 'on none of the ten sets does the average of the two lines clearly beat the better line', 'none of ten', 'holds', 'per set, ten sets, three of them later')]
BYID = {r['id']: r for r in ROWS}
SAME_AS = {('L08', MA): 'L15', ('L08', UK): 'L19', ('L08', FG): 'L17', ('L03', DPH): 'L14', ('L13', UK): 'L12'}


def whole_ok(spec): return spec[0] == 'const' or spec[1] in FIVE
def feeding_run(r):
    if r['fd'] == 'change': return 'n/a'
    specs = [r['num'], r['den']] if r['kind'] == 'gain' else [x for p in r['members'].values() for x in p]
    return 'run' if all(whole_ok(x) for x in specs) else 'not run'
def other(fd): return 'whole' if fd == 'cut' else 'cut'


def evaluate(cn, r, fd, sets, seed=SEED, photos=False):
    """(class or claim, {name: (point, low, high)})."""
    if r['kind'] == 'gain': q = q3(cn.gain(r['num'], r['den'], fd, sets, seed, photos)); return cls(q), {r['id']: q}
    res = {m: q3(cn.gain(n, d, fd, sets, seed, photos)) for m, (n, d) in r['members'].items()}; return r['rule'](res), res


def fmt_claim(x):
    if isinstance(x, frozenset): return 'ahead={'+','.join(sorted(x))+'}'
    if isinstance(x, tuple): return '('+', '.join(fmt_claim(y) if isinstance(y, frozenset) else str(y) for y in x)+')'
    return str(x)


def axis_values(r, seed=SEED, with_seeds=False):
    """[(axis, label, fd, sets, seed, photos)] of R§5 for a row; (a) only where run; (e) only with_seeds. `seed` keys (a)-(d) (seed robustness)."""
    fd = r['fd']; drops = SEVEN if fd == 'cut' else SIX; out = []
    if feeding_run(r) == 'run': out.append(('a', 'feeding', other(fd), SEVEN, seed, False))
    out += [('b', 'without '+s, fd, [x for x in SEVEN if x != s], seed, False) for s in drops]
    out += [('c', 'DIODE out', fd, SIX, seed, False), ('d', 'photos equal', fd, SEVEN, seed, True)]
    if with_seeds: out += [('e', f'seed {k}', fd, SEVEN, k, False) for k in SEEDS_E]
    return out


def axis_eval(cn, r, base_claim, values):
    """The one path that classes a row under axis values (ledger, positive control, second reading, seed robustness): [(axis, label, class, changed, values)]."""
    return [(ax, lab, *(lambda c, res: (c, int(c != base_claim), res))(*evaluate(cn, r, fd, sets, seed, photos))) for ax, lab, fd, sets, seed, photos in values]


# ---------------------------------------------------------------- Gate P (R§6)
P1 = {('L04', 'L04'): 7.9, ('L05', 'L05'): 4.2, ('L06', 'L06'): -15.3, ('L07', 'L07'): -6.7, ('L12', 'L12'): 10.2, ('L14', 'L14'): 8.8, ('L15', 'L15'): 14.9,
      ('L16', 'L16'): 7.7, ('L17', 'L17'): 4.2, ('L18', 'L18'): -7.1, ('L19', 'L19'): 9.5, ('L20', 'L20'): -2.3, ('L21', 'L21'): -19.6, ('L23', 'L23'): 8.5,
      ('L24', 'L24'): -7.7, ('L25', 'L25'): -5.6}
P1 |= {('L01', m): v for m, v in zip(NAMED6, (23.7, 20.6, 11.9, 11.3, 9.1, -11.9))} | {('L02', m): v for m, v in zip(NAMED6, (17.1, 13.8, 4.3, 3.7, 1.3, -21.5))}
P1 |= {('L03', m): v for m, v in zip(NAMED6, (8.8, -12.0, -2.4, -15.0, -4.3, -33.9))} | {('L13', m): v for m, v in zip(NAMED6, (19.6, 17.5, 10.2, 5.8, 4.4, -19.9))}
P1 |= {('L08', MA): 14.9, ('L08', UK): 9.5, ('L08', FG): 4.2, ('L11', MA): -12.1, ('L11', UK): 8.2, ('L11', FG): -4.3, ('L11', UD): -28.1, ('L22', UD): -29.6, ('L22', UK): 1.9, ('L22', FG): -3.9}
REF_SAME = {('L04', 'L04'): (7.9, 5.2, 10.7), ('L05', 'L05'): (4.2, .6, 8.5), ('L06', 'L06'): (-15.3, -19.6, -11.7), ('L07', 'L07'): (-6.7, -9.7, -4.0),
            ('L14', 'L14'): (8.8, -5.9, 21.2), ('L15', 'L15'): (14.9, 9.5, 20.2), ('L16', 'L16'): (7.7, 2.9, 12.4), ('L17', 'L17'): (4.2, -6.8, 13.7),
            ('L18', 'L18'): (-7.1, -9.6, -4.8), ('L19', 'L19'): (9.5, -0.0, 18.1), ('L20', 'L20'): (-2.3, -5.0, .2), ('L21', 'L21'): (-19.6, -32.6, -8.1),
            ('L23', 'L23'): (8.5, 6.7, 10.8), ('L24', 'L24'): (-7.7, -10.5, -4.9), ('L25', 'L25'): (-5.6, -6.9, -4.4),
            ('L08', MA): (14.9, 9.5, 20.2), ('L08', UK): (9.5, -0.0, 18.1), ('L08', FG): (4.2, -6.8, 13.7),
            ('L11', MA): (-12.1, -18.6, -6.7), ('L11', UK): (8.2, -5.2, 19.3), ('L11', FG): (-4.3, -18.0, 6.9), ('L11', UD): (-28.1, -45.7, -13.9),
            ('L22', UD): (-29.6, -44.2, -17.4), ('L22', UK): (1.9, -8.6, 10.8), ('L22', FG): (-3.9, -16.6, 6.8),
            ('L01', DPH): (23.7, 17.2, 29.5), ('L01', MA): (20.6, 14.6, 26.4), ('L01', UK): (11.9, 1.9, 20.8), ('L01', FG): (11.3, 1.2, 20.1), ('L01', DP): (9.1, 1.9, 15.5), ('L01', UD): (-11.9, -24.2, -.9),
            ('L02', DPH): (17.1, 8.7, 24.5), ('L02', MA): (13.8, 8.4, 19.0), ('L02', UK): (4.3, -6.2, 13.6), ('L02', FG): (3.7, -8.0, 13.5), ('L02', DP): (1.3, -7.1, 8.5), ('L02', UD): (-21.5, -34.8, -10.0),
            ('L03', DPH): (8.8, -5.9, 21.2), ('L03', MA): (-12.0, -19.7, -5.7), ('L03', UK): (-2.4, -19.2, 11.0), ('L03', FG): (-15.0, -31.3, -2.4), ('L03', DP): (-4.3, -16.8, 5.2), ('L03', UD): (-33.9, -54.1, -17.8)}
# P2b: printed cells from X22's draws: (row, member, left-out set, value); value = (point, low, high) or a claim
CELLS = [('L07', 'L07', 'HAMMER', (-1.9, -5.4, 1.7)), ('L06', 'L06', 'HAMMER', (-13.4, -17.7, -9.3)), ('L16', 'L16', 'DDAD', (1.5, -4.5, 7.0)), ('L16', 'L16', 'KITTI', (5.0, -.1, 9.9)),
         ('L17', 'L17', 'ETH3D', (12.6, 3.2, 20.9)), ('L19', 'L19', 'ETH3D', (17.1, 7.2, 26.2)), ('L21', 'L21', 'DIODE', (-10.6, -23.8, 1.1)), ('L11', UK, 'HAMMER', (17.7, 11.0, 23.8)),
         ('L23', 'L23', 'KITTI', (.5, -.3, 1.4)), ('L24', 'L24', 'KITTI', (-4.1, -7.1, -.8)), ('L05', 'L05', 'DIODE', (2.5, -1.5, 6.3)),
         ('L01', UK, 'KITTI', (-.8, -12.9, 9.7)), ('L01', FG, 'KITTI', (-4.3, -17.8, 7.3)), ('L01', DP, 'KITTI', (-1.4, -10.5, 6.2)), ('L14', 'L14', 'KITTI', (16.4, 2.3, 28.3)),
         ('L14', 'L14', 'HAMMER', (-5.9, -15.1, 2.8)),
         ('L01', None, 'DIODE', frozenset({DPH, MA, FG})), ('L02', None, 'DIODE', frozenset({DPH, MA})), ('L03', None, 'DIODE', frozenset())]
# P2c: L13's six named members on the first 4,000 of X22's draws (e28_without_diode_2.out.txt part 3): seven sets, six sets (DIODE out)
P2C = {DPH: ((19.6, 10.8, 27.1), (23.0, 13.4, 31.0)), MA: ((17.5, 10.6, 24.2), (20.2, 11.7, 28.8)), UK: ((10.2, -.3, 19.0), (16.5, 4.7, 26.0)),
       FG: ((5.8, -6.7, 15.4), (11.6, -2.0, 22.2)), DP: ((4.4, -4.5, 11.9), (4.5, -5.4, 13.2)), UD: ((-19.9, -33.6, -8.5), (-3.5, -16.6, 8.3))}
OTHER_DRAWS = {('L04', 'L04'): (7.9, 5.4, 10.7), ('L06', 'L06'): (-15.3, -19.7, -11.7), ('L12', 'L12'): (10.2, .1, 19.0), ('L14', 'L14'): (8.8, -6.0, 21.0),
               ('L13', DPH): (19.6, 10.5, 27.3), ('L13', MA): (17.5, 10.9, 24.1), ('L13', UK): (10.2, .1, 19.0), ('L13', FG): (5.8, -6.3, 15.8), ('L13', DP): (4.4, -4.4, 11.7), ('L13', UD): (-19.9, -33.6, -8.3)}
TOL = .1+1e-9


def gate_p(cn, base):
    ok = True; say('\nGATE P (R§6): printed | computed | holds')
    def chk(name, printed, got, tol=TOL):
        nonlocal ok; good = all(abs(a-b) <= tol for a, b in zip(np.atleast_1d(printed), np.atleast_1d(got))); ok &= good
        say(f'  {name}: {printed} | {tuple(round(x, 3) for x in np.atleast_1d(got))} | {"holds" if good else "FAILS"}')
    say(' P1, points (any draws)')
    for (rid, m), v in P1.items(): chk(f'{rid} {m}', v, base[rid][1][m][0])
    M2p = q3(np.mean([cn.means('cut', SEED, False)['abs', M2, 'U'][s] for s in SEVEN], 0)); M2f = q3(np.mean([cn.means('cut', SEED, True)['abs', M2, 'U'][s] for s in SEVEN], 0))
    chk('MoGe-2 own error, U, cut, photos equal (point; its printed ends .132, .161 used npz places, R§6)', .146, M2f[0], .001+1e-12)
    say(' P2a, interval ends printed from X22\'s draws (L04, L02 DPH and DP: e28 used .040744, R§6)')
    for (rid, m), v in REF_SAME.items(): chk(f'{rid} {m}', v, base[rid][1][m])
    chk('MoGe-2 own error, U, cut, places equal, with ends', (.141, .127, .157), M2p, .001+1e-12)
    say(' P2b, printed cells from X22\'s draws (the axes\' machinery)')
    for rid, m, s, v in CELLS:
        r = BYID[rid]; c, res = evaluate(cn, r, r['fd'], [x for x in SEVEN if x != s])
        if m is None: good = c == v; ok &= good; say(f'  {rid} without {s}: {fmt_claim(v)} | {fmt_claim(c)} | {"holds" if good else "FAILS"}')
        else: chk(f'{rid} {m} without {s}', v, res[m])
    say(' P2c, L13 members on the first 4,000 of X22\'s draws (e28_without_diode_2.out.txt part 3), seven sets and DIODE out')
    for m, (v7, v6) in P2C.items():
        for S, v in ((SEVEN, v7), (SIX, v6)): x = cn.gain(RF(m, 'U'), RF(M2, 'U'), 'cut', S)[:4001]; chk(f'L13 {m} {len(S)} sets, 4,000 draws', v, q3(x))
    say(' P3, ends printed from other draws (reported, not gated)')
    for (rid, m), v in OTHER_DRAWS.items():
        q = base[rid][1][m]; say(f'  {rid} {m}: printed {t(v)} | computed {t(q, 2)} | ends differ by {q[1]-v[1]:+.2f}, {q[2]-v[2]:+.2f}'+('' if cls(q) == cls(v) else f' | BORDER AT BASE: printed class {cls(v)}, base class {cls(q)}'))
    say(' P4, claims hold at base as printed (L13: its first two elements; the third is reported)')
    for r in ROWS:
        if r['kind'] != 'claim': continue
        b, p, n = base[r['id']][0], r['printed'], r['gate'] or len(r['printed']) if isinstance(r['printed'], tuple) else None
        good = (b[:n] == p[:n]) if n else b == p; ok &= good
        note = '' if b == p else f' | BORDER AT BASE (ungated part): printed {fmt_claim(p)}, base {fmt_claim(b)}'
        say(f'  {r["id"]}: printed {fmt_claim(p)} | computed {fmt_claim(b)} | {"holds" if good else "FAILS"}{note if good else ""}')
    say(' classes at base against the printed class (interval rows)')
    for r in ROWS:
        if r['kind'] == 'gain': say(f'  {r["id"]}: printed {r["printed"]}, base {base[r["id"]][0]}'+('' if base[r['id']][0] == r['printed'] else '  <- border at base (R§6 P3)'))
    say(f'GATE P {"HOLDS" if ok else "FAILS"}'); return ok


# ---------------------------------------------------------------- ledger (R§5)
def csv_lines(r, ax, lab, c, ch, res):
    out = [f'{r["id"]},{int(r["al"])},{r["fd"]},{ax},{lab},"{fmt_claim(c)}",,,,{"" if ch is None else ch},']
    for m, q in res.items(): out.append(f'{r["id"]}/{m},{int(r["al"])},{r["fd"]},{ax},{lab},{cls(q)},{q[0]:.4f},{q[1]:.4f},{q[2]:.4f},,{SAME_AS.get((r["id"], m), "")}')
    return out


def shown(r, res):
    """Values printed beside a class: a gain row's value; for claim rows the named runs (all members of short claims)."""
    return '; '.join(f'{m} {t(q)}' for m, q in res.items() if r['kind'] == 'gain' or len(res) <= 4 or m in NAMED6)


def ledger(cn, base, csv):
    """Pass 1: base and axes (a) to (d), row by row, each row written and flushed when done. {row: {label: (axis, class, changed, values)}}."""
    L = {}
    say('\nLEDGER (R§5): base, then each axis; "x" = changes class against base. Tags: cut rows [E, P_cut]; whole rows [E, P_whole]; change rows [E, P_whole - P_cut]')
    for r in ROWS:
        b, bres = base[r['id']]; L[r['id']] = {'base': ('base', b, 0, bres)}; lines = csv_lines(r, 'base', 'base', b, 0, bres)
        say(f'\n{r["id"]}{" [AL]" if r["al"] else ""} ({r["fd"]}): base {fmt_claim(b)} | {shown(r, bres)}')
        if feeding_run(r) != 'run': lines.append(f'{r["id"]},{int(r["al"])},{r["fd"]},a,feeding,{feeding_run(r)},,,,,'); say(f'  (a) feeding: {feeding_run(r)}')
        for ax, lab, c, ch, res in axis_eval(cn, r, b, axis_values(r)):
            L[r['id']][lab] = (ax, c, ch, res); lines += csv_lines(r, ax, lab, c, ch, res)
            say(f'  ({ax}) {lab}{", "+other(r["fd"]) if ax == "a" else ""}: {fmt_claim(c)}{" x" if ch else ""} | {shown(r, res)}')
        csv.write('\n'.join(lines)+'\n'); csv.flush(); cpu_check(f'row {r["id"]}')
    for rid, al, what, printed, c, why in NOT_COMPUTED: csv.write(f'{rid},{int(al)},,base,base,"{c} (printed {printed}; not computed: {why})",,,,,\n')
    csv.flush(); return L


# ---------------------------------------------------------------- the two units, marks and controls (R§7)
def u2_units():
    """R§7.4: the abstract's single comparisons x the feeding the abstract states them on (25 units). key = the comparison without its feeding."""
    out = []
    for rid in ('L01', 'L02', 'L03'):
        for m in NAMED6: n, d = BYID[rid]['members'][m]; out.append(g(f'{rid}/{m}', True, 'cut', n, d, None) | {'key': (n, d)})
    for m in LEADS3: n, d = BYID['L08']['members'][m]; out.append(g(f'L08/{m}', True, 'whole', n, d, None) | {'key': (n, d)})
    for rid in ('L04', 'L05', 'L06', 'L07'): r = BYID[rid]; out.append(dict(r) | {'key': (r['num'], r['den'])})
    return out


def unit_axes(cn, units, seed):
    """{unit id: {label: changed}}, base and axes (a) to (d) keyed by `seed`; and the classes on both feedings of every comparison key."""
    out, both = {}, {}
    for r in units:
        b, _ = evaluate(cn, r, r['fd'], SEVEN, seed); out[r['id']] = {lab: ch for ax, lab, c, ch, res in axis_eval(cn, r, b, axis_values(r, seed))}
        if feeding_run(r) == 'run': a = axis_eval(cn, r, b, [v for v in axis_values(r, seed) if v[0] == 'a'])[0]; both.setdefault(r['key'], {})[r['fd']] = b; both[r['key']][other(r['fd'])] = a[2]
    return out, both


def mark_rule(changed, F, n):
    """changed: {unit: {label: changed}}; F: feeding count (comparisons counted once); n: fixed denominator. Returns (mark, F, B, Bmax, s)."""
    labs = ['without '+s for s in SIX]+['DIODE out', 'photos equal']
    s = {lab: sum(d.get(lab, 0) for d in changed.values()) for lab in labs} | {'feeding': F}
    B = sum(any(v for k, v in d.items() if k.startswith('without ')) for d in changed.values()); Bmax = max(s['without '+x] for x in SIX)
    best = max(s.values()); mark = 'REFRAME' if 3*best >= n and F >= 2 else 'KEEP FRAME' if F <= 1 and B > F else 'MIDDLE'
    return mark, F, B, Bmax, s


def marks_for(cn, seed, L=None):
    """U1 (claim rows L01-L08) and U2 (25 single comparisons) under one seed; L: the ledger's pass-1 results at the base seed (reused)."""
    al = [r for r in ROWS if r['al']]
    if L is None: ch1 = {r['id']: {lab: ch for ax, lab, c, ch, res in axis_eval(cn, r, evaluate(cn, r, r['fd'], SEVEN, seed)[0], axis_values(r, seed))} for r in al}
    else: ch1 = {r['id']: {lab: v[2] for lab, v in L[r['id']].items() if v[0] in 'abcd'} for r in al}
    F1 = len({('L06' if i in ('L06', 'L07') else i) for i, d in ch1.items() if d.get('feeding')})            # L06 and L07 are one comparison
    U = u2_units(); ch2, both = unit_axes(cn, U, seed); F2 = sum(len(set(v.values())) > 1 for v in both.values() if len(v) == 2)
    r1, r2 = mark_rule(ch1, F1, len(al)), mark_rule(ch2, F2, len(U)); final = r1[0] if r1[0] == r2[0] else 'MIDDLE'
    return final, r1, r2, ch1, ch2, both


def say_rule(name, r, n):
    mark, F, B, Bmax, s = r
    say(f' {name}: F = {F}; B = {B} (largest single drop {Bmax}); s(v) of {n}: '+'; '.join(f'{k} {v}' for k, v in s.items())+f' -> the rule gives {mark}')


def seeds_pass(cn, base, L, csv, E):
    """Pass 2, seed by seed: (e) for every row; the marks of both units under the seed (description, R§7.4); the seed classes of the cells that the
    EDGE reading needs (R§7.5). Caches of a seed are freed after it."""
    per = {}
    for k in SEEDS_E:
        lines = []; nd = 0
        for r in ROWS:
            (ax, lab, c, ch, res), = axis_eval(cn, r, base[r['id']][0], [('e', f'seed {k}', r['fd'], SEVEN, k, False)]); L[r['id']][lab] = (ax, c, ch, res); nd += ch
            lines += csv_lines(r, ax, lab, c, ch, res); E.note_base(r, k, c, res)
        csv.write('\n'.join(lines)+'\n'); csv.flush(); fm = marks_for(cn, k); per[k] = fm; ne = E.fill(cn, k, L)
        say(f'  seed {k}: rows that differ from base {nd}; the rule under this seed: U1 {fm[1][0]} (F {fm[1][1]}, B {fm[1][2]}), U2 {fm[2][0]} (F {fm[2][1]}, B {fm[2][2]}) -> {fm[0]}; EDGE cells evaluated {ne}')
        cn.drop_seed(k); cn.ctx.W.pop(k, None); cpu_check(f'seed {k}')
    return per


# ---------------------------------------------------------------- the EDGE reading (R§7.5; D163, added at the team lead's request before the commit)
def ckey(num, den, fd, sets, photos): return (num, den, fd, tuple(sets), bool(photos))
def rel(rid, m, c): return c == 'behind' if (rid == 'L22' and m == UD) else c == 'ahead'      # the status a claim row asserts of a member


class Edge:
    """Seed classes of comparisons. ref[key]: the class with seed 20261223; seeds[key]: {seed: class}. A comparison is EDGE when fewer than 19 of
    the 20 seeds give its class (2 or more differ). cells[(unit, label)]: the comparisons that make a counted change at that axis value."""
    def __init__(self):
        self.ref, self.seeds, self.owners, self.cells, self.base_keys = {}, {}, {}, {}, {}

    def _add(self, key, c, owner):
        self.ref.setdefault(key, c); self.seeds.setdefault(key, {}); self.owners.setdefault(key, set()).add(owner)

    def register_rows(self, L):
        for r in ROWS:
            rid = r['id']; vals = {lab: (fd, sets, ph) for ax, lab, fd, sets, s_, ph in axis_values(r)}; b = L[rid]['base']
            if r['kind'] == 'gain':
                k0 = ckey(r['num'], r['den'], r['fd'], SEVEN, False); self._add(k0, b[1], ('key', k0)); self.base_keys[rid] = k0
                for lab, v in L[rid].items():
                    if v[0] in 'abcd' and v[2]: kv = ckey(r['num'], r['den'], *vals[lab]); self._add(kv, v[1], ('key', k0)); self.cells[rid, lab] = [kv]
            else:
                for m, (n, d) in r['members'].items(): self._add(ckey(n, d, r['fd'], SEVEN, False), cls(b[3][m]), ('member', rid))
                for lab, v in L[rid].items():
                    if v[0] in 'abcd' and v[2]:
                        ks = []
                        for m, (n, d) in r['members'].items():
                            if (rid, m) == ('L13', UK): continue
                            if rel(rid, m, cls(b[3][m])) != rel(rid, m, cls(v[3][m])): kv = ckey(n, d, *vals[lab]); self._add(kv, cls(v[3][m]), ('row', rid)); ks.append(kv)
                        self.cells[rid, lab] = ks

    def register_units(self, units, uc):
        """uc: {unit id: (base class, {label: (class, fd, sets, photos)})} at seed 20261223."""
        for r in units:
            b, d = uc[r['id']]; k0 = ckey(r['num'], r['den'], r['fd'], SEVEN, False); self._add(k0, b, ('key', k0)); self.base_keys['U2:'+r['id']] = k0
            for lab, (c, fd, sets, ph) in d.items():
                if c != b: kv = ckey(r['num'], r['den'], fd, sets, ph); self._add(kv, c, ('key', k0)); self.cells['U2:'+r['id'], lab] = [kv]

    def note_base(self, r, k, c, res):
        """(e) results of a row under seed k: the base comparisons' classes and the claim's."""
        if r['kind'] == 'gain': self.seeds[self.base_keys[r['id']]][k] = cls(res[r['id']])
        else:
            for m, (n, d) in r['members'].items():
                key = ckey(n, d, r['fd'], SEVEN, False)
                if key in self.seeds: self.seeds[key][k] = cls(res[m])

    def mis(self, key): return sum(c != self.ref[key] for c in self.seeds[key].values())

    def owner_edge(self, o, L):
        if o[0] == 'key': return self.mis(o[1]) >= 2
        if o[0] == 'row': return sum(v[0] == 'e' and v[2] for v in L[o[1]].values()) >= 2
        return False

    def fill(self, cn, k, L):
        """Evaluate, under seed k, every registered comparison not yet known for k, unless it is already EDGE or all its owners are EDGE (pruning)."""
        n = 0
        for key in self.seeds:
            if k in self.seeds[key] or self.mis(key) >= 2 or all(self.owner_edge(o, L) for o in self.owners[key] if o[0] != 'member') and any(o[0] != 'member' for o in self.owners[key]): continue
            num, den, fd, sets, ph = key; self.seeds[key][k] = cls(q3(cn.gain(num, den, fd, list(sets), k, ph))); n += 1
        return n

    def edge(self, key):
        """True (EDGE), False (non-EDGE, all 20 seeds seen) or None (not evaluated: pruned because its owners are EDGE)."""
        m = self.mis(key); return True if m >= 2 else False if len(self.seeds[key]) == len(SEEDS_E) else None

    def row_edge(self, rid, L):
        if rid in self.base_keys: return self.edge(self.base_keys[rid])
        return sum(v[0] == 'e' and v[2] for v in L[rid].values()) >= 2

    def counted(self, unit, lab, base_edge):
        """A change at (unit, label) counts when the unit is non-EDGE at base and every comparison that makes the change is non-EDGE there."""
        return (not base_edge) and all(self.edge(kv) is False for kv in self.cells.get((unit, lab), []))


def unit_cells(cn, units, seed=SEED):
    out = {}
    for r in units:
        b, _ = evaluate(cn, r, r['fd'], SEVEN, seed); out[r['id']] = (b, {lab: (c, fd, sets, ph) for (ax, lab, fd, sets, s_, ph), (_, _, c, _, _) in zip(axis_values(r, seed), axis_eval(cn, r, b, axis_values(r, seed)))})
    return out


def edge_reading(L, E, units, uc, pc_ok, mark_orig, csv):
    """R§7.5: EDGE rows, counts and both units' rule with changes counted only between non-EDGE sides; the null control in this reading."""
    say('\nTHE EDGE READING (R§7.5; D163, a paper-wide rule set independently of X29, adopted here after X29\'s forecast, before the commit)')
    redge = {r['id']: E.row_edge(r['id'], L) for r in ROWS}
    say(' EDGE rows (fewer than 19 of 20 seeds give the base class or claim): '+', '.join(f'{i} (base {fmt_claim(L[i]["base"][1])})' for i, v in redge.items() if v)+('' if any(redge.values()) else 'none'))
    lines = [f'{r["id"]},{int(r["al"])},{r["fd"]},edge,base,{"EDGE" if redge[r["id"]] else "non-EDGE"},,,,,' for r in ROWS]
    cnt = {}
    for r in ROWS:
        cnt[r['id']] = {}
        for lab, v in L[r['id']].items():
            if v[0] in 'abcd' and v[2]:
                ok = E.counted(r['id'], lab, redge[r['id']]); cnt[r['id']][lab] = int(ok)
                st = ['EDGE' if E.edge(k) else 'non-EDGE' if E.edge(k) is False else 'not evaluated' for k in E.cells.get((r['id'], lab), [])]
                lines.append(f'{r["id"]},{int(r["al"])},{r["fd"]},edge,{lab},"{"; ".join(st) or "no member changes"}",,,,{int(ok)},')
    csv.write('\n'.join(lines)+'\n'); csv.flush()
    al = [r['id'] for r in ROWS if r['al']]
    for name, ids in (('abstract-level', al), ('all 23 computed rows', [r['id'] for r in ROWS])):
        ch = lambda pref: [i for i in ids if any(k.startswith(pref) and v for k, v in cnt[i].items())]
        say(f' counted changes, {name}: (a) feeding {ch("feeding")}; (b) any set {ch("without ")}; (c) DIODE {ch("DIODE out")}; (d) photos equal {ch("photos equal")}')
    ch1 = {i: cnt[i] for i in al}; F1 = len({('L06' if i in ('L06', 'L07') else i) for i in al if cnt[i].get('feeding')})
    ue = {r['id']: E.edge(E.base_keys['U2:'+r['id']]) for r in units}; ch2 = {}; both = {}
    for r in units:
        ch2[r['id']] = {lab: int(E.counted('U2:'+r['id'], lab, bool(ue[r['id']]))) for lab, (c, *_) in uc[r['id']][1].items() if c != uc[r['id']][0]}
        if feeding_run(r) == 'run': both.setdefault((r['num'], r['den']), set()).add(r['id'] if ch2[r['id']].get('feeding') else None)
    F2 = sum(any(x is not None for x in v) for v in both.values())
    say(f' EDGE units of U2: {[i for i, v in ue.items() if v]}')
    r1, r2 = mark_rule(ch1, F1, len(al)), mark_rule(ch2, F2, len(units)); final = r1[0] if r1[0] == r2[0] else 'MIDDLE'
    say_rule('U1, EDGE reading (n = 8)', r1, 8); say_rule('U2, EDGE reading (n = 25)', r2, 25)
    say(f' both units: {"agree: "+final if r1[0] == r2[0] else f"differ ({r1[0]} | {r2[0]}) -> MIDDLE"}')
    un = [r['id'] for r in ROWS if not redge[r['id']] and sum(v[0] == 'e' and v[2] for v in L[r['id']].values()) >= 5]
    say(f' null control, EDGE reading (non-EDGE rows only): unstable {len(un)} {un}: holds by construction (a row unstable in 5 or more seeds is EDGE), so it is no test here')
    fails = [] if pc_ok else ['positive control PC-b failed']
    me = final if not fails else 'NO MARK ('+'; '.join(fails)+f'); the rule alone gives {final}'
    say(f'\nMARKS\n  original wording (R§7.3): {mark_orig}\n  EDGE reading (R§7.5): {me}')
    return me


def report_seeds(L):
    say('\nSEED AXIS (e) per row: seeds whose class differs from base (unstable >= 5 of 20, on the border 1 to 4; EDGE, R§7.5, from 2)')
    for r in ROWS:
        d = [lab[5:] for lab, v in L[r['id']].items() if v[0] == 'e' and v[2]]; n = len(d)
        say(f'  {r["id"]}{" [AL]" if r["al"] else ""}: {n} of {len(SEEDS_E)} -> {"unstable" if n >= 5 else "on the border" if n else "stable"}'+(f' ({", ".join(d)})' if n else ''))


def member_instability(L):
    """Distinct comparisons (num, den, feeding) whose class differs from base in >= 5 seeds, over all rows' members (description)."""
    key = lambda r, m: ((r['num'], r['den']) if r['kind'] == 'gain' else r['members'][m], r['fd']); bad = {}
    for r in ROWS:
        for m, q in L[r['id']]['base'][3].items():
            n = sum(cls(v[3][m]) != cls(q) for v in L[r['id']].values() if v[0] == 'e')
            if n >= 5: bad[key(r, m)] = f'{r["id"]}/{m}'
    return bad


def positive_controls(ctx, e, ds, cn):
    """R§7.1: planted copies classed through axis_eval, the same path as the ledger."""
    say('\nPOSITIVE CONTROLS (R§7.1), through the ledger\'s own path (axis_eval)'); noH = [s for s in SEVEN if s != 'HAMMER']; ok = True
    def planted(fd, x, plain_only):
        e2 = dict(e); y = e[fd, M2, 'K'].copy(); y[ds == 'HAMMER'] += x; e2[fd, M2, 'K'] = y
        if plain_only: e2[fd, 'const_src', 'K'] = e[fd, M2, 'K']
        return Counter(ctx, e2)
    def run(cp, r):
        b, bres = evaluate(cp, r, r['fd'], SEVEN); res = {lab: (c, ch, rr) for ax, lab, c, ch, rr in axis_eval(cp, r, b, [v for v in axis_values(r) if v[0] == 'b'])}; return b, bres, res
    for rid in ('L06', 'L07'):
        r = BYID[rid]; fd = r['fd']
        b, bres, res = run(planted(fd, PLANT_BRIEF, False), r); c, ch, rr = res['without HAMMER']
        say(f' brief\'s control as written, {rid} ({fd}): +.05 on MoGe-2\'s K errors on HAMMER, both columns: base {t(bres[rid])} {b}; without HAMMER {t(rr[rid])} {c}: {"flagged" if ch else "not flagged"}')
        cp = planted(fd, PLANT_PC, True); b, bres, res = run(cp, r); c, ch, rr = res['without HAMMER']
        same = np.max(np.abs(cp.gain(r['num'], r['den'], fd, noH)-cn.gain(r['num'], r['den'], fd, noH))) <= 1e-12; ok &= bool(ch and same)
        say(f' PC-b, {rid} ({fd}): +{PLANT_PC:.2f} on MoGe-2\'s K errors on HAMMER, plain column only: base {t(bres[rid])} {b}; without HAMMER {t(rr[rid])} {c}; '
            f'flagged at HAMMER: {"yes" if ch else "NO"}; without-HAMMER draws equal to the unplanted ones: {"yes" if same else "NO"}; other drops flagged: '
            +(', '.join(k[8:] for k, v in res.items() if v[1] and k != 'without HAMMER') or 'none'))
        dose = []
        for x in DOSES: b, bres, res = run(planted(fd, x, True), r); dose.append(f'+{x:.2f}: base {t(bres[rid])} {b}, flagged at HAMMER {"yes" if res["without HAMMER"][1] else "no"}')
        say('    dose series (description): '+'; '.join(dose))
    say(f' PC-b {"HOLDS" if ok else "FAILS"}'); return ok


def consistency_a(L):
    a6, a7 = L['L06']['feeding'], L['L07']['feeding']
    ok = a6[3]['L06'] == L['L07']['base'][3]['L07'] and a7[3]['L07'] == L['L06']['base'][3]['L06']
    say(f'\nCONSISTENCY C-a (R§7.1): L06 under (a) = L07 at base and L07 under (a) = L06 at base: {"holds" if ok else "FAILS: PROGRAM ERROR (R§9)"}'); return ok


def marks(cn, L, pc_ok, per_seed):
    say('\nCOUNTS PER AXIS, claim rows (U1)')
    al = [r['id'] for r in ROWS if r['al']]; allr = [r['id'] for r in ROWS]
    for name, ids in (('abstract-level (L01-L08)', al), ('all 23 computed rows', allr)):
        ch = lambda ax: [i for i in ids if any(v[0] == ax and v[2] for v in L[i].values())]
        un = [i for i in ids if sum(v[0] == 'e' and v[2] for v in L[i].values()) >= 5]; bo = [i for i in ids if 1 <= sum(v[0] == 'e' and v[2] for v in L[i].values()) <= 4]
        say(f' {name}: (a) feeding {ch("a")}; (b) any set {ch("b")}; (c) DIODE {ch("c")}; (d) photos equal {ch("d")}; (e) unstable {un}, on the border {bo}')
        for s in SEVEN:
            ids_s = [i for i in ids if f'without {s}' in L[i]]; say(f'    without {s}: {[i for i in ids_s if L[i][f"without {s}"][2]]} of {len(ids_s)}')
    say('\nMARKS (R§7.3), both units, fixed denominators, seeds excluded from s(v)')
    final, r1, r2, ch1, ch2, both = marks_for(cn, SEED, L)
    say_rule('U1, claim rows L01-L08 (n = 8)', r1, 8); say_rule('U2, single comparisons (n = 25)', r2, 25)
    say('  U2 comparisons on both feedings (cut | whole): '+'; '.join(f'{k[0][1] if k[0][0] != "const" else "+c"}/{k[1][1] if k[1][0] != "const" else "+c"} {k[0][2] if k[0][0] != "const" else k[0][1]}: {v.get("cut")} | {v.get("whole")}' for k, v in both.items()))
    say(f' both units: {"agree: "+final if r1[0] == r2[0] else f"differ ({r1[0]} | {r2[0]}) -> MIDDLE"}')
    unstable = [i for i in allr if sum(v[0] == 'e' and v[2] for v in L[i].values()) >= 5]; null_ok = len(unstable) <= 1
    say(f' null control (R§7.2, all 23 computed rows): unstable {len(unstable)} {unstable}: {"holds" if null_ok else "FAILS -> ledger too near the borders"}')
    un_al = [i for i in al if i in unstable]; mi = member_instability(L)
    say(f'   description: unstable abstract-level rows {un_al}; distinct comparisons unstable over all members {len(mi)}: {sorted(mi.values())}')
    say(f' positive control PC-b (R§7.1): {"holds" if pc_ok else "FAILS"}')
    rob = sum(per_seed[k][0] == final for k in per_seed); say(f' seed robustness (R§7.4, description): the rule gives {final} under {rob} of {len(per_seed)} other seeds; '+', '.join(f'{k} {v[0]}' for k, v in per_seed.items()))
    fails = ([] if null_ok else ['null control: ledger too near the borders'])+([] if pc_ok else ['positive control PC-b failed'])
    mo = final if not fails else 'NO MARK ('+'; '.join(fails)+f'); the rule alone gives {final}'
    say(f'\nMARK, ORIGINAL WORDING (R§7.3): {mo}'); return mo


# ---------------------------------------------------------------- description: the feeding's moves (R§8)
def shared_offset(ctx, e, ds, out, cn):
    def deltas(ee):
        X = np.stack([ee['whole', m, c]-ee['cut', m, c] for s in SIX for c in 'UK' for m in FIVE], 1); M = ctx.setmeans(X, SEED, False); d = {}; i = 0
        for s in SIX:
            for c in 'UK':
                for m in FIVE: d[s, c, m] = M[s][:, i]; i += 1
        return d
    def parts(d):
        a = {(s, c): np.mean([d[s, c, m] for m in FIVE], 0) for s in SIX for c in 'UK'}; r = {k: d[k]-a[k[:2]] for k in d}; return a, r
    def share(d, a, sets): return sum(5*a[s, c]**2 for s in sets for c in 'UK')/sum(d[s, c, m]**2 for s in sets for c in 'UK' for m in FIVE)
    w = lambda *x: (out.write(' '.join(str(y) for y in x)+'\n'), out.flush())
    d = deltas(e); a, r = parts(d)
    w('X29 description (R§8): how the feeding moves the signed errors of the five re-run models, whole minus cut, same photos, places equal [E, P_whole - P_cut].')
    w('delta(s, c, m) = mean signed e(whole) - e(cut); a(s, c) = mean of the five deltas; r = delta - a. Intervals: 10,000 redraws of places (drives on KITTI), X22\'s seed.\n')
    w('CONTROLS (identities: they check the wiring of sets and models)'); ok = True
    for name, models in (('SO1, +.05 on all five, NYUv2, U and K', FIVE), ('SO2, +.05 on MoGe-2 only, NYUv2, U and K', [M2])):
        ee = dict(e)
        for m in models:
            for c in 'UK': y = e['whole', m, c].copy(); y[ds == 'NYUv2'] += PLANT_SO; ee['whole', m, c] = y
        a2, r2 = parts(deltas(ee)); da = [float(a2['NYUv2', c][0]-a['NYUv2', c][0]) for c in 'UK']; dr = {(c, m): float(r2['NYUv2', c, m][0]-r['NYUv2', c, m][0]) for c in 'UK' for m in FIVE}
        other_cells = max(abs(float(a2[k][0]-a[k][0])) for k in a if k[0] != 'NYUv2')
        if len(models) == 5: good = all(abs(x-.05) <= 1e-9 and .045 <= x <= .055 for x in da) and all(abs(v) <= 1e-9 for v in dr.values())
        else: good = all(abs(x-.01) <= 1e-9 for x in da) and all(abs(v-(.04 if m == M2 else -.01)) <= 1e-9 for (c, m), v in dr.items())
        good &= other_cells <= 1e-12; ok &= good
        w(f'  {name}: change of a (U, K) {da[0]:+.6f}, {da[1]:+.6f}; change of r: '+', '.join(f'{c} {m} {v:+.6f}' for (c, m), v in dr.items())+f'; other cells move {other_cells:.1e}: {"holds" if good else "FAILS"}')
    w(f'  description {"valid" if ok else "VOID (a control failed)"}\n')
    w('TABLE: per set and camera: a [interval]; the five deltas [interval] (r, point); the cell\'s share 5a^2 / sum delta^2')
    for s in SIX:
        for c in 'UK':
            cell = 5*a[s, c][0]**2/sum(d[s, c, m][0]**2 for m in FIVE)
            w(f'  {s} {c}: a {t(q3(a[s, c]), 3)}; '+'; '.join(f'{m} {t(q3(d[s, c, m]), 3)} (r {r[s, c, m][0]:+.3f})' for m in FIVE)+f'; cell share {cell:.2f}')
    for name, sets in (('all six sets (12 cells)', SIX), ('without KITTI (10 cells)', [x for x in SIX if x != 'KITTI'])): w(f'\nshare of sum delta^2 explained by a, {name}: {t(q3(share(d, a, sets)), 3)}')
    rng = np.max([d['KITTI', 'K', m] for m in FIVE], 0)-np.min([d['KITTI', 'K', m] for m in FIVE], 0)
    w(f'KITTI, true camera: range of the five deltas (max - min) {t(q3(rng), 3)}; the five: '+'; '.join(f'{m} {t(q3(d["KITTI", "K", m]), 3)}' for m in FIVE))
    w('\nD3 (R§8, description only; not in the ledger, the counts or the marks): the 14 runs not re-run, if their errors had not moved with the feeding.')
    w('   gain of the run\'s cut errors over MoGe-2\'s measured whole-photo errors (and over measured whole MoGe-2 plus .0407), seven sets, places equal:')
    base = {c: (np.abs(e['whole', M2, c]), np.abs(e['whole', M2, c]+CONST)) for c in 'UK'}
    def score(X): M = ctx.setmeans(X[:, None], SEED, False); return np.mean([M[s][:, 0] for s in SEVEN], 0)
    den = {('U', 0): score(base['U'][0]), ('U', 1): score(base['U'][1]), ('K', 0): score(base['K'][0])}
    lo = {k: 0 for k in den}
    for m in NOT_RERUN:
        q = {k: q3(100*(1-score(np.abs(e['cut', m, k[0]]))/v)) for k, v in den.items()}
        for k in q: lo[k] += q[k][1] > 0
        w(f'   {m}: U over MoGe-2 {t(q["U", 0])}; U over +c {t(q["U", 1])}; K over MoGe-2 {t(q["K", 0])}')
    w(f'   runs of the 14 with the lower end above 0: U over MoGe-2 {lo["U", 0]}; U over +c {lo["U", 1]}; K over MoGe-2 {lo["K", 0]}')
    w('   the smallest uniform move t (added to the run\'s errors on the six re-run sets, DIODE unchanged) at which the class differs from t = 0:')
    for m in (DPH, DP):
        for k, v in den.items():
            mask = (ds != 'DIODE').astype(float); c0 = cls(q3(100*(1-score(np.abs(e['cut', m, k[0]]))/v))); hit = {}
            for sgn in (1, -1):
                for x in TIP:
                    c1 = cls(q3(100*(1-score(np.abs(e['cut', m, k[0]]+sgn*x*mask))/v)))
                    if c1 != c0: hit[sgn] = f'{sgn*x:+.3f} ({c1})'; break
                cpu_check('D3')
            w(f'   {m}, {"U over MoGe-2" if k == ("U", 0) else "U over +c" if k == ("U", 1) else "K over MoGe-2"}: at t = 0 {c0}; first change at t = {hit.get(1, "none up to +.300")} and t = {hit.get(-1, "none down to -.300")}')
    w('   for comparison: the five re-run models\' a(s, c) and deltas are in the table above')
    return ok


# ---------------------------------------------------------------- self test (made-up numbers only)
def selftest():
    say('SELFTEST: made-up numbers only')
    g_ = np.random.default_rng(5); n_pl = {'NYUv2': 9, 'KITTI': 6, 'ETH3D': 4, 'iBims-1': 12, 'DDAD': 5, 'DIODE': 4, 'HAMMER': 3}
    ds, blk = [], []
    for s in SEVEN:
        for p in range(n_pl[s]):
            for _ in range(g_.integers(1, 6)): ds.append(s); blk.append(f'{p:02d}')
    ds, blk = np.array(ds), np.array(blk); ctx = Ctx(ds, blk); e = {}
    for m in RUNS19:
        for c in 'UK': e['cut', m, c] = g_.normal(.02, .12, len(ds))
    for m in FIVE:
        for c in 'UK': y = e['cut', m, c].copy(); y[ds != 'DIODE'] += g_.normal(0, .02, (ds != 'DIODE').sum()); e['whole', m, c] = y
    x = e['cut', M2, 'U']
    for sets in (SEVEN, SIX):
        ref, k0 = D2.own_constant(x, ds, blk, sets, 2000); mine, k1 = ctx.refit(x, sets, SEED, False); assert np.array_equal(ref, mine[:2001]) and k0 == k1, 'refit differs from own_constant'
    say(' 1. refit = e28_without_diode_2.own_constant on made-up data (7 and 6 sets, 2,000 draws), exactly: holds')
    def lowmed(v, w): o = np.argsort(v, kind='stable'); q = np.cumsum(w[o]); return v[o][np.searchsorted(q, q[-1]/2)]
    mine_p, _ = ctx.refit(x, SEVEN, SEED, True); W = ctx.w(SEED)
    for b in (0, 7, 4321):
        wp = {s: W[s][b, ctx.j[s]]/(W[s][b]@ctx.n[s]) for s in SEVEN}
        fit = {s: lowmed(np.concatenate([-x[ds == q] for q in SEVEN if q != s]), np.concatenate([wp[q] for q in SEVEN if q != s])) for s in SEVEN}
        ref = np.mean([(wp[s]*np.abs(x[ds == s]+fit[s])).sum() for s in SEVEN]); assert abs(ref-mine_p[b]) < 1e-12, ('photos-equal refit', b)
    say(' 2. refit, photos equal, rows 0, 7 and 4,321 = plain loops (fit and score weighted by the draw): holds')
    M = ctx.setmeans(np.abs(x)[:, None], SEED, False); loop = np.mean([np.mean([np.abs(x[(ds == s) & (blk == p)]).mean() for p in np.unique(blk[ds == s])]) for s in SEVEN]); assert abs(np.mean([M[s][0, 0] for s in SEVEN])-loop) < 1e-12
    Mf = ctx.setmeans(np.abs(x)[:, None], SEED, True); assert abs(np.mean([Mf[s][0, 0] for s in SEVEN])-np.mean([np.abs(x[ds == s]).mean() for s in SEVEN])) < 1e-12
    Dm = D.means(np.abs(x)[:, None], ds, blk); assert all(np.array_equal(Dm[s], M[s]) for s in SEVEN)
    say(' 3. set means = plain loops (places and photos equal) and = e28_without_diode.means (same draws), exactly: holds')
    assert cls((1, .1, 2)) == 'ahead' and cls((-1, -2, -.1)) == 'behind' and cls((0, -.0001, 1)) == 'not shown'
    say(' 4. classes: holds')
    ee = dict(e); y = ee['cut', M2, 'U'].copy(); y[ds == 'KITTI'] *= .1; ee['cut', MA, 'U'] = y; cn = Counter(ctx, ee)       # MA = MoGe-2 except on KITTI, where it is 10x better
    r = g('T', False, 'cut', A(MA, 'U'), A(M2, 'U'), None); b, _ = evaluate(cn, r, 'cut', SEVEN); fl = {lab: ch for ax, lab, c, ch, res in axis_eval(cn, r, b, axis_values(r))}
    say(f' 5. planted lead on KITTI only, through axis_eval: base {b}; flagged at {[k for k, v in fl.items() if v]}'); assert fl['without KITTI'] and not fl['without NYUv2']
    ch = q3(cn.gain(A(MA, 'U'), A(M2, 'U'), 'change', SEVEN)); w_ = q3(cn.gain(A(MA, 'U'), A(M2, 'U'), 'whole', SEVEN)); c_ = q3(cn.gain(A(MA, 'U'), A(M2, 'U'), 'cut', SEVEN)); assert abs(ch[0]-(w_[0]-c_[0])) < 1e-9
    say(' 6. change = whole - cut, draw by draw: holds')
    assert feeding_run(BYID['L01']) == 'not run' and feeding_run(BYID['L08']) == 'run' and feeding_run(BYID['L18']) == 'n/a' and feeding_run(BYID['L12']) == 'run' and feeding_run(BYID['L14']) == 'not run'
    v4 = axis_values(BYID['L04']); assert len([v for v in v4 if v[0] == 'b']) == 7 and len([v for v in axis_values(BYID['L07']) if v[0] == 'b']) == 6 and [v[2] for v in v4 if v[0] == 'a'] == ['whole']
    say(' 7. axis values per row (a: run / not run / n/a; b: 7 cut, 6 whole): holds')
    e2 = dict(e); y = e['cut', M2, 'K'].copy(); y[ds == 'HAMMER'] += 5; e2['cut', M2, 'K'] = y; e2['cut', 'const_src', 'K'] = e['cut', M2, 'K']; cp = Counter(ctx, e2); r = BYID['L06']
    assert np.allclose(cp.score(C('K'), 'cut', SEVEN, SEED, False), Counter(ctx, e).score(C('K'), 'cut', SEVEN, SEED, False))
    b, _ = evaluate(cp, r, 'cut', SEVEN); fl = {lab: ch for ax, lab, c, ch, res in axis_eval(cp, r, b, axis_values(r))}; assert b == 'ahead' and fl['without HAMMER']
    say(' 8. plain-only plant: the +c column keeps the unplanted errors; a huge plant on HAMMER is flagged at HAMMER through axis_eval: holds')
    assert mark_rule({'x': {'feeding': 1, 'without KITTI': 1}, 'y': {'without KITTI': 1}, 'z': {}}, 1, 8)[0] == 'KEEP FRAME' and mark_rule({i: {'without KITTI': 1} for i in 'abc'}, 2, 8)[0] == 'REFRAME' and mark_rule({i: {'without KITTI': 1} for i in 'ab'}, 2, 8)[0] == 'MIDDLE'
    say(' 9. mark rule on made-up change tables (KEEP FRAME, REFRAME at 3 of 8, MIDDLE at 2 of 8 with F = 2): holds')
    Ed = Edge(); a, b_, c_ = ('x',), ('y',), ('z',)
    for key, ref, got in ((a, 'ahead', ['ahead']*19+['not shown']), (b_, 'ahead', ['ahead']*18+['not shown']*2), (c_, 'behind', ['behind']*20)):
        Ed.ref[key] = ref; Ed.seeds[key] = dict(zip(SEEDS_E, got)); Ed.owners[key] = {('key', key)}
    Ed.cells['u', 'without KITTI'] = [c_]; Ed.cells['u', 'DIODE out'] = [b_]; Ed.seeds[('w',)] = {1000: 'ahead'}; Ed.ref[('w',)] = 'ahead'
    assert Ed.edge(a) is False and Ed.edge(b_) is True and Ed.edge(c_) is False and Ed.edge(('w',)) is None
    assert Ed.counted('u', 'without KITTI', False) and not Ed.counted('u', 'DIODE out', False) and not Ed.counted('u', 'without KITTI', True)
    say('10. EDGE: 19 of 20 seeds give the class -> not EDGE; 18 of 20 -> EDGE; a change counts only between non-EDGE sides: holds')
    say('SELFTEST PASSES'); return 0


# ---------------------------------------------------------------- main
def main(argc: int, *argv: str) -> int:
    global OUT, DRY, SEEDS_E, DRAWS
    mode = argv[1] if argc > 1 else ''
    if mode == 'selftest': return selftest()
    if mode not in ('dryrun', 'run'): print(__doc__); return 2
    DRY = mode == 'dryrun'; folder = argv[2]; dest = argv[3] if DRY else X29
    if DRY:
        SEEDS_E = SEEDS_E[:2]; DRAWS = 1000                # the dry run checks the code path with 2 of the 20 seeds and 1,000 draws (CPU budget); the run uses 20 and 10,000
        if os.path.realpath(dest) == os.path.realpath(X29): print('STOP: the dry run must not write into the X29 folder'); return 1
    else:
        bad = [p for p in (RULES, os.path.abspath(__file__)) if not committed(p)]
        if bad: print(f'STOP: not committed or changed since the commit: {bad}'); return 1
    names = ('ledger.out.txt', 'ledger.csv', 'shared_offset.out.txt'); assert not any(os.path.exists(f'{dest}/{n}') for n in names), 'outputs exist: one run only'
    say(f'X29 verdict ledger, mode {mode}, {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {git("rev-parse", "HEAD")}; python {sys.version.split()[0]}, numpy {np.__version__}')
    for p in (NPZ, PLACES, X22_SHA, RULES, os.path.abspath(__file__), f'{RA}/code/x12/e28_without_diode.py', f'{RA}/code/x12/e28_without_diode_2.py'): say(f'input {os.path.relpath(p, REPO)} sha256 {sha(p)}')
    e, ds, blk, fn = read_cut(); e |= read_whole(folder, ds, fn, e); ctx = Ctx(ds, blk)          # inputs are checked before any output file is opened
    OUT = open(f'{dest}/ledger.out.txt', 'x'); OUT.write('\n'.join(PRE)+'\n'); OUT.flush()
    say('places: '+', '.join(f'{s} {ctx.P[s]}' for s in SEVEN)+f'; photos {len(ds)}; X6 place partition and values agree (R§3)')
    if DRY: e = made_up(e, ds, blk); say('DRY RUN: every error replaced by made-up numbers; no real value follows')
    nd = min(2000, DRAWS); ref, k0 = D2.own_constant(e['cut', M2, 'U'], ds, blk, SEVEN, nd); mine, k1 = ctx.refit(e['cut', M2, 'U'], SEVEN, SEED, False)
    good = np.array_equal(ref, mine[:nd+1]) and k0 == k1; say(f'check: refit = own_constant of e28_without_diode_2 (MoGe-2, U, cut, seven sets, 2,000 draws): {"exactly" if good else "DIFFERS"}')
    if not good: return 1
    cn = Counter(ctx, e); base = {r['id']: evaluate(cn, r, r['fd'], SEVEN) for r in ROWS}
    gp = gate_p(cn, base)
    if not gp and not DRY: say('\nGATE P FAILS: stop (R§6). No axis is computed.'); return 1
    csv = open(f'{dest}/ledger.csv', 'x'); csv.write('row,abstract_level,feeding,axis,value,class,point,low,high,changed,same_as\n'); csv.flush()
    L = ledger(cn, base, csv)
    if not consistency_a(L) and not DRY: say('PROGRAM ERROR (C-a): stop before the controls and marks (R§9)'); return 4
    pc = positive_controls(ctx, e, ds, cn)
    U = u2_units(); uc = unit_cells(cn, U); E = Edge(); E.register_rows(L); E.register_units(U, uc)
    say(f'\nSEED AXIS (e), the marks under each seed (R§7.4) and the seed classes of the {len(E.seeds)} comparisons the EDGE reading needs (R§7.5)')
    per = seeds_pass(cn, base, L, csv, E)
    report_seeds(L); mo = marks(cn, L, pc, per); edge_reading(L, E, U, uc, pc, mo, csv); csv.close()
    with open(f'{dest}/shared_offset.out.txt', 'x') as f: shared_offset(ctx, e, ds, f, cn)
    say(f'\nshared_offset.out.txt written; CPU {(time.process_time()-T0)/60:.1f} min; done')
    if DRY: say('DRY RUN ENDS: the numbers above are made up')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
