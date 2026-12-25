"""X18: what each extra piece of information buys (the information ladder), and a per-drive metric anchor on KITTI.
Rules: experiments/X18_information_ladder/RULES.md ("R§n" below). No model is run; no photo, depth map or laser file is opened:
stored per-photo size errors only. Every set is exposed [E]: scope input and explanation, never a method claim.

usage (only this interpreter on this Mac; the shared globalEnv does not exist here):
  ~/.venvs/orin/bin/python -I -B code/x18_ladder.py selftest        made-up numbers only; opens no data file
  ~/.venvs/orin/bin/python -I -B code/x18_ladder.py dryrun          real structure (sets, places, drives, frames), every error replaced by
                                                                 seeded made-up numbers before use; prints no real value (R§8)
  ~/.venvs/orin/bin/python -I -B code/x18_ladder.py cut   > out_cut.txt                                   feeding P_cut (R§2)
  ~/.venvs/orin/bin/python -I -B code/x18_ladder.py whole <X22 records folder> <X22 gain 1> <X22 gain 2> > out_whole.txt
        feeding P_whole (R§2.3); gain 1 = X22's committed "constant .0407 with the true camera over MoGe-2, seven sets",
        gain 2 = X22's committed "MetricAnything over MoGe-2, camera unknown, seven sets", both in % (Gate W, R§5.2).
`cut` and `whole` stop unless this program and RULES.md are committed and unchanged (R§10).
e = median over a photo of ln(predicted / true depth), as stored. Score = mean |e - c| for the offset c of a rung;
photos equal in a place, places equal in a set, sets equal. Gain of A over B = 100 (1 - score A / score B), > 0 = A better."""
import glob
import gzip
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); X18 = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(X18)); REPO = os.path.dirname(RA)
NPZ = f'{RA}/results/dimed_errors/errors_44runs.npz'; NPZ_SHA = '3a4c1fb53e95c176'
PLACES = f'{RA}/experiments/X6_claim1/odds_exposed_errors.json.gz'; X22_RESULT = f'{RA}/experiments/X22_table5_uncut/RESULT.md'
GATE1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}; NOCOMP = 'rellis_nocomp'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; LATER = list(GATE1); ALL = SEVEN+LATER
FIVE = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']; ARUNS = ['moge2', 'unidepth_v2', 'unik3d']
LOCKED = ('delivery_area', 'pipes', 'terrace')
CONST = .0407; SEED_B, SEED_MC = 20261223, 20261224; DRAWS, R_MC, ENUM_MAX = 10000, 2000, 5000
# first key after SEED_MC (R§3): 1 labels, 2 drawn anchor subsets, 3 other-day anchors, 4 plants of Test A, 5 day-group placebo anchors
NS_B = (1, 3, 5, 10); NS_A = (1, 3, 10); GAP, GAP_D = 100, 30; PLANTS = 200; POWER_D = (.04, .06, .08, .10); PLANT_B = -.080
GATE_L = (('MoGe-2, camera unknown, photos equal in a set', .146, .001), ('MoGe-2, camera unknown, places equal', .141, .001),
          ('MoGe-2 plus .0407 over MoGe-2, camera unknown (%)', 7.9, .1), ('MoGe-2 plus .0407 over MoGe-2, both with the true camera (%)', -15.3, .1))
TAG = ''


# ---------------------------------------------------------------- data (R§2)
class Set:
    """One set: e[(model, 'U' | 'K')] per photo; places 0..P-1 in sorted label order; group of each place (DIODE: its scene, else the place
    itself), used to keep labels out of the scored place's group (R§4.6); for KITTI the frame number and day of each photo. row: the photo's
    0-based row among the set's rows of the npz (Gate 1 sets: its row in id order); it keys the photo's draws, so they stay put when photos are lost."""
    def __init__(self, name, e, place, frame=None, day=None, ids=None, group_of=None, row=None):
        self.name, self.e = name, e; self.labels, self.place = np.unique(np.asarray(place), return_inverse=True); self.P = len(self.labels)
        self.n = np.bincount(self.place, minlength=self.P); self.members = [np.flatnonzero(self.place == p) for p in range(self.P)]
        self.group = np.unique([group_of(x) if group_of else x for x in self.labels], return_inverse=True)[1]
        self.others = [np.flatnonzero(self.group != self.group[p]) for p in range(self.P)]; self.nlab = min(map(len, self.others))
        self.frame, self.day, self.ids = frame, day, ids; self.labels_drawn = None; self.row = np.arange(len(self.place)) if row is None else np.asarray(row)

    def with_e(self, e):
        S = Set.__new__(Set); S.__dict__.update(self.__dict__); S.e = e; S.labels_drawn = None; return S


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def git(*a): return subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True).stdout.strip()


def committed(path):
    rel = os.path.relpath(path, REPO); return git('ls-files', '--', rel) != '' and git('status', '--porcelain', '--', rel) == ''


def scene_of(label): return '/'.join(label.split('/')[:2])


def table5_block(s, f, p):
    """The places of Table 5 (code/x12/e28_without_diode.py, read_public): NYUv2 photo number // 8, DDAD clip // 80, else the stored place."""
    return str(int(''.join(c if c.isdigit() else ' ' for c in f).split()[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p


def read_npz(made_up=False):
    """The seven DIMED sets from the npz, places = Table 5's blocks, checked against the place file of Table 4 (R§2.1)."""
    assert sha(NPZ).startswith(NPZ_SHA), 'another npz file'
    z = np.load(NPZ); E, ds, fn, pl = z['E'], z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str); runs = [str(r) for r in z['runs']]
    assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D']), 'a locked ETH3D scene'
    col = {(m, c): runs.index(m+('_withK' if c == 'K' else '')) for m in FIVE for c in 'UK'}
    X6 = json.load(gzip.open(PLACES, 'rt')); out, info = {}, {}
    for j, s in enumerate(SEVEN):
        k = np.flatnonzero(ds == s); v = X6['sets'][s]; q = np.array(v['place']); assert len(q) == len(k)
        for i, m in enumerate(X6['models']): assert np.abs(np.array(v['e'][i])-E[k, runs.index(m)]).max() <= 5e-7, f'place file and npz disagree: {s} {m}'
        b = np.array([table5_block(s, f, p) for f, p in zip(fn[k], pl[k])]); assert len(set(zip(q.tolist(), b.tolist()))) == len(set(q.tolist())) == len(set(b.tolist())), f'{s}: Table 4 and Table 5 places differ'
        ok = np.all([np.isfinite(E[k, col[c]]) for c in col], 0); info[s] = (len(k), int((~ok).sum())); k, b, row = k[ok], b[ok], np.flatnonzero(ok)
        e = {c: E[k, i].astype(float) for c, i in col.items()}
        fr = np.array([int(f.split('/')[-1]) for f in fn[k]]) if s == 'KITTI' else None; dy = np.array([p[:10] for p in pl[k]]) if s == 'KITTI' else None
        S = Set(s, e, b, fr, dy, fn[k], scene_of if s == 'DIODE' else None, row); out[s] = S.with_e(made_up_e(S, j)) if made_up else S
    return out, info


def read_gate1(name, made_up=False, j=0):
    """One later set: records of experiments/R2/gate1_records, arms <model>/U and <model>/K; only photos with all ten values (R§2.2)."""
    d, scene = {}, {}
    for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{name}.jsonl.gz', 'rt')):
        m, a = r['arm'].rsplit('/', 1)
        if m in FIVE and a in ('U', 'K') and r['e_med'] is not None and np.isfinite(r['e_med']): d.setdefault(r['id'], {})[m, a] = float(r['e_med']); scene[r['id']] = r['scene']
    ids = sorted(i for i, v in d.items() if len(v) == 10); dropped = len(d)-len(ids)
    S = Set({'zedd': 'ZEDD', 'rellis': 'RELLIS-3D', 'rellis_nocomp': 'RELLIS-3D', 'fiord': 'FIORD'}[name], {c: np.array([d[i][c] for i in ids]) for c in [(m, a) for m in FIVE for a in 'UK']}, [scene[i] for i in ids], ids=np.array(ids))
    return (S.with_e(made_up_e(S, j)) if made_up else S), dropped


def read_whole(folder, base):
    """P_whole: X22's records, frame 'W' (the whole photo as the benchmark stores it), cameras U and K, for the six sets that X22 ran; DIODE keeps
    its published errors (the loader changes nothing there). A value counts as missing when e is None or not finite, or when the map covers less
    than 99% of the measured points (n < .99 n_truth, X22's rule C4, code/x22/judge.py value()); a W record without n or n_truth stops the run.
    A photo with a missing value in one of the ten model x camera columns is left out of every arm and counted (R§2.3). Files: *.jsonl and
    *.jsonl.gz; the sha256 of each is printed before it is read and, where a *sha256*.txt list lies in the folder, checked against it.
    Field names: those of code/x22/run.py, with the names of D147 (6) accepted."""
    pick = lambda r, *names: next((r[n] for n in names if n in r), None); val = {}; nrec = 0
    files = sorted(glob.glob(f'{folder}/*.jsonl')+glob.glob(f'{folder}/*.jsonl.gz')); lists = sorted(glob.glob(f'{folder}/*sha256*.txt')); known = {}
    if not files: raise SystemExit(f'STOP: no X22 record file in {folder}')
    for q in lists:
        for line in open(q):
            w = line.split()
            if len(w) >= 2: known[os.path.basename(w[-1])] = w[0]
    for p in files:
        h = sha(p); ref = known.get(os.path.basename(p)); print(f'input {p} sha256 {h}; in a hash list of the folder: {"no list entry" if ref is None else "matches" if ref == h else "DIFFERS"}')
        if ref is not None and ref != h: raise SystemExit(f'STOP: {p} differs from the hash list')
    for p in files:
        for r in map(json.loads, (gzip.open(p, 'rt') if p.endswith('.gz') else open(p))):
            nrec += 1; m, s, i, fr, c, e = (pick(r, *x) for x in (('model',), ('set',), ('id', 'file'), ('frame',), ('cam', 'camera'), ('e', 'error')))
            if None in (m, s, i, fr, c): raise SystemExit(f'STOP: X22 record without a needed field: {sorted(r)}')
            if m in FIVE and fr == 'W' and c in ('U', 'K'):
                assert (s, i, m, c) not in val, ('twice', s, i, m, c); n, nt = r.get('n'), r.get('n_truth')
                if n is None or nt is None: raise SystemExit(f'STOP: a W record without n or n_truth: {s} {i} {m} {c}')
                val[s, i, m, c] = None if e is None or not np.isfinite(e) or n < .99*nt else float(e)
    known_ids = {(s, i) for s, S in base.items() for i in S.ids}; stray = sum((s, i) not in known_ids for s, i, _, _ in val)
    print(f'W records of the five models that match no photo of the npz: {stray}')
    out, info = {}, {}
    for s, S in base.items():
        if s == 'DIODE': out[s] = S; info[s] = (len(S.ids), 0); continue
        ok = np.array([all(val.get((s, i, m, c)) is not None for m in FIVE for c in 'UK') for i in S.ids]); info[s] = (len(S.ids), int((~ok).sum()))
        if not ok.any(): raise SystemExit(f'GATE W FAILS: no complete X22 photo in {s}')
        e = {(m, c): np.array([val[s, i, m, c] for i, o in zip(S.ids, ok) if o]) for m in FIVE for c in 'UK'}
        out[s] = Set(s, e, S.labels[S.place][ok], None if S.frame is None else S.frame[ok], None if S.day is None else S.day[ok], S.ids[ok], row=S.row[ok])
    return out, info, nrec, files


def made_up_e(S, j):
    """Dry run only: seeded made-up errors with a set offset, a place offset and photo noise; no real value survives."""
    g = np.random.default_rng([99, j]); out = {}
    for (m, c) in S.e:
        off = g.normal(0, .1); po = g.normal(0, .05, S.P); out[m, c] = off+po[S.place]+g.normal(0, .05, len(S.place))
    return out


# ---------------------------------------------------------------- counting (R§3)
BOOT = {}


def boot(name, P):
    """(DRAWS + 1) x P weights: row 0 the data, then 10,000 draws of P places with replacement, places in sorted label order; generator
    [SEED_B, index of the set in ALL] as in Table 5. A comparison that keeps P' < P places draws afresh with P' (not a restriction of the P draws)."""
    if (name, P) not in BOOT: BOOT[name, P] = np.vstack([np.ones(P), np.random.default_rng([SEED_B, ALL.index(name)]).multinomial(P, np.full(P, 1/P), DRAWS)])
    return BOOT[name, P]


def smean(S, x, keep=None):
    """Mean of x over a set, photos equal in a place, places equal: (DRAWS + 1,). keep: photos kept (whole places only)."""
    pl, x = (S.place, x) if keep is None else (S.place[keep], x[keep]); u, j = np.unique(pl, return_inverse=True); P = len(u)
    return boot(S.name, P)@(np.bincount(j, x, P)/np.bincount(j, minlength=P))/P


def score(parts):
    """parts: list of (Set, per-photo values, keep or None); sets equal."""
    return np.mean([smean(S, x, k) for S, x, k in parts], 0)


def avg(V, sets): return np.mean([V[s] for s in sets], 0)


def ends(v): return np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5)


def gain(a, b):
    g = 100*(1-a/b); return (g[0], *ends(g))


def drop(a, b):
    d = b-a; return (d[0], *ends(d))


def wmed(x, w):
    """Lower weighted median: the first sorted value at which the cumulative weight reaches half the total, the comparison with a relative
    tolerance of 1e-12 so that an exact half is not lost to rounding (R§3)."""
    o = np.argsort(x, kind='stable'); q = np.cumsum(w[o]); return float(x[o][np.searchsorted(q, q[-1]/2*(1-1e-12))])


def k_pool(pool, m, c):
    """Constant k for |e + k|: lower weighted median of -e over the sets of pool, photos equal in a place, places equal, sets equal."""
    return wmed(np.concatenate([-S.e[m, c] for S in pool]), np.concatenate([1/S.n[S.place]/S.P/len(pool) for S in pool]))


def k_set(S, e):
    """Lower weighted median of -e over one set (places equal)."""
    return wmed(-e, 1/S.n[S.place]/S.P)


def mu_sigma2(S, e):
    """Place-weighted mean of e, and the variance of one labelled photo (a uniform place, a uniform photo in it) around it."""
    w = 1/S.n[S.place]/S.P; mu = float((w*e).sum()); return mu, float((w*(e-mu)**2).sum())


# ---------------------------------------------------------------- rungs (R§4)
def labels(S):
    """R5 label draws, the same for every model, n and estimator: for each scored place p, R_MC rows of photo indices; row r holds one uniform photo
    from each of the first n_max places of one random order of the places outside p's group (n nested). Generator [SEED_MC, 1, set index, p]."""
    if S.labels_drawn is None:
        nmax = min(max(NS_B), S.nlab); order = np.argsort(S.place, kind='stable'); start = np.r_[0, np.cumsum(S.n)[:-1]]; out = []
        for p in range(S.P):
            g = np.random.default_rng([SEED_MC, 1, ALL.index(S.name), p]); o = S.others[p]
            ch = o[np.argsort(g.random((R_MC, len(o))), 1)[:, :nmax]]; u = g.random((R_MC, nmax)); out.append(order[start[ch]+(u*S.n[ch]).astype(int)])
        S.labels_drawn = out
    return S.labels_drawn


def shrink(Y, c0, s2, n):
    """Positive-part empirical-Bayes shrinkage toward c0 (R§4.6): c0 + max(0, 1 - s2 / (n (Y - c0)^2)) (Y - c0); Y = c0 gives c0."""
    d = Y-c0; w = np.zeros_like(d); nz = d != 0; w[nz] = np.clip(1-s2/(n*d[nz]**2), 0, None); return c0+w*d, w


def r5(S, e, n, c0, s2, est, rows=slice(None)):
    """Per photo: expected |e - c| over label draws; c = mean e of the n labelled photos (raw) or its shrunk value. Also the mean shrink weight."""
    L = labels(S); out = np.empty(len(e)); W = []
    for p in range(S.P):
        Y = e[L[p][rows, :n]].mean(1)
        if est == 'raw': C = Y
        else: C, w = shrink(Y, c0, s2, n); W.append(w.mean())
        i = S.members[p]; out[i] = np.abs(e[i][:, None]-C[None, :]).mean(1)
    return out, (float(np.mean(W)) if W else None)


def r7(S, e):
    """Per-place oracle offset: |e + lower weighted median of -e within the place| (photos equal)."""
    out = np.empty(len(e))
    for i in S.members: out[i] = np.abs(e[i]+wmed(-e[i], np.ones(len(i))))
    return out


def lodo(S, e):
    """R4c on KITTI, leave one drive out: k of each drive from the other drives (photos equal in a drive, drives equal)."""
    out = np.empty(len(e))
    for d, i in enumerate(S.members): o = S.place != d; out[i] = np.abs(e[i]+wmed(-e[o], (1/S.n[S.place]/(S.P-1))[o]))
    return out


def anchors(S, n, gap, nearest=False):
    """R6 anchor sets: a drive is kept only if every stored frame of it has at least n frames of the same drive at least gap frames away.
    For each photo of a kept drive, a matrix whose rows are anchor sets: nearest=True, one row, the n eligible frames nearest in frame number
    (ties to the earlier frame; R6n); else all n-subsets of the eligible frames when there are at most ENUM_MAX, else R_MC independent draws of
    n distinct eligible frames, generator [SEED_MC, 2, gap, n, npz row of the photo]. Returns (kept places, {photo: rows})."""
    kept, rows = [], {}
    for d, i in enumerate(S.members):
        el = {a: i[np.abs(S.frame[i]-S.frame[a]) >= gap] for a in i}
        if min(map(len, el.values())) < n: continue
        kept.append(d)
        for a, x in el.items():
            if nearest: rows[a] = x[np.lexsort((S.frame[x], np.abs(S.frame[x]-S.frame[a])))[:n]][None, :]
            elif math.comb(len(x), n) <= ENUM_MAX: rows[a] = np.array(list(itertools.combinations(x, n)), int).reshape(-1, n)
            else: rows[a] = x[np.argsort(np.random.default_rng([SEED_MC, 2, gap, n, int(S.row[a])]).random((R_MC, len(x))), 1)[:, :n]]
    return np.array(kept, int), rows


def far_anchors(S, mode, n=3):
    """Anchors from other drives. mode 'other': the brief's negative control, drives of the other day group (2011_09_26 against all other
    days), generator [SEED_MC, 3, npz row]; mode 'group': the placebo, other drives of the same day group, generator [SEED_MC, 5, npz row].
    n distinct drives drawn uniformly, one uniform frame in each, R_MC draws per photo. Photos with fewer than n such drives get none."""
    g26 = np.array([S.day[i[0]] == '2011_09_26' for i in S.members]); order = np.argsort(S.place, kind='stable'); start = np.r_[0, np.cumsum(S.n)[:-1]]; rows = {}
    for d, i in enumerate(S.members):
        O = np.flatnonzero((g26 == g26[d]) & (np.arange(S.P) != d)) if mode == 'group' else np.flatnonzero(g26 != g26[d])
        if len(O) < n: continue
        for a in i:
            g = np.random.default_rng([SEED_MC, 5 if mode == 'group' else 3, int(S.row[a])]); ch = O[np.argsort(g.random((R_MC, len(O))), 1)[:, :n]]; u = g.random((R_MC, n))
            rows[a] = order[start[ch]+(u*S.n[ch]).astype(int)]
    return rows


def r6(e, rows):
    """Per photo (only those in rows): expected |e - mean e of the anchor set| over the rows; others NaN."""
    out = np.full(len(e), np.nan)
    for a, R in rows.items(): out[a] = np.abs(e[a]-e[R].mean(1)).mean()
    return out


# ---------------------------------------------------------------- printing
def f3(v): return f'{v[0]:.4f} [{np.percentile(v[1:], 2.5):.4f}, {np.percentile(v[1:], 97.5):.4f}]'
def fg(q): return f'{q[0]:+.1f} [{q[1]:+.1f}, {q[2]:+.1f}]'
def fd(q): return f'{q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}]'
def say(text): print(f'{text} [E, {TAG}]' if TAG else text); sys.stdout.flush()


def header(argv):
    me = os.path.abspath(__file__); rules = f'{X18}/RULES.md'
    print(f'X18 information ladder, mode {argv[1]}, started {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; python {platform.python_version()}, numpy {np.__version__}')
    print(f'git HEAD {git("rev-parse", "HEAD")}; this program {os.path.relpath(me, REPO)} sha256 {sha(me)}, committed and unchanged: {committed(me)}')
    print(f'RULES.md sha256 {sha(rules) if os.path.exists(rules) else "missing"}, committed and unchanged: {os.path.exists(rules) and committed(rules)}')
    for p in [NPZ, PLACES]+[f'{RA}/experiments/R2/gate1_records/{g}.jsonl.gz' for g in list(GATE1.values())+[NOCOMP]]: print(f'input {os.path.relpath(p, REPO)} sha256 {sha(p)}')
    return committed(me) and os.path.exists(rules) and committed(rules)


# ---------------------------------------------------------------- Gate L and Gate W (R§5.1, R§5.2)
def gate_l(D):
    A = np.abs; m = 'moge2'
    v = [np.mean([A(D[s].e[m, 'U']).mean() for s in SEVEN]), score([(D[s], A(D[s].e[m, 'U']), None) for s in SEVEN])[0],
         gain(score([(D[s], A(D[s].e[m, 'U']+CONST), None) for s in SEVEN]), score([(D[s], A(D[s].e[m, 'U']), None) for s in SEVEN])),
         gain(score([(D[s], A(D[s].e[m, 'K']+CONST), None) for s in SEVEN]), score([(D[s], A(D[s].e[m, 'K']), None) for s in SEVEN]))]
    ok = True
    for (what, target, tol), x in zip(GATE_L, v):
        q = x if np.isscalar(x) else x[0]; good = abs(q-target) <= tol+1e-12; ok &= good
        print(f'Gate L: {what}: {q:.4f}' + ('' if np.isscalar(x) else f' [{x[1]:.1f}, {x[2]:.1f}]') + f'; paper {target}, allowed +-{tol}: {"holds" if good else "FAILS"} [E, P_cut]')
    return ok


def gate_w(W, g1, g2):
    A = np.abs; m = 'moge2'
    a = gain(score([(W[s], A(W[s].e[m, 'K']+CONST), None) for s in SEVEN]), score([(W[s], A(W[s].e[m, 'K']), None) for s in SEVEN]))
    b = gain(score([(W[s], A(W[s].e['metricanything_pointmap', 'U']), None) for s in SEVEN]), score([(W[s], A(W[s].e[m, 'U']), None) for s in SEVEN]))
    ok = abs(a[0]-g1) <= .1+1e-9 and abs(b[0]-g2) <= .1+1e-9
    print(f'Gate W: constant with the true camera over MoGe-2, seven sets {fg(a)} (X22 {g1}); MetricAnything over MoGe-2, camera unknown {fg(b)} (X22 {g2}); allowed +-0.1: {"holds" if ok else "FAILS"} [E, P_whole]')
    return ok


# ---------------------------------------------------------------- Test A (R§5.3)
def cmp(S, new, base, keep):
    """Paired comparison on the kept photos: (score new, score base, gain, drop with interval)."""
    x, c = score([(S, new, keep)]), score([(S, base, keep)]); return x, c, gain(x, c), drop(x, c)


def marks_a(g, d):
    """(passes, decisive non-pass): pass = gain >= 10 with lower end > 0 and drop >= .010; decisive non-pass = upper end of the gain < 10 or of the drop < .010."""
    return g[0] >= 10 and g[1] > 0 and d[0] >= .010, g[2] < 10 or d[2] < .010


def test_a(K, C):
    A = np.abs; say(f'\n== TEST A: per-drive metric anchor on KITTI, true camera; R6(3), gap {GAP} frames, against R4c-LODO (a constant fitted with laser truth on the other 27 drives of the same car) ==')
    kept, rows = anchors(K, 3, GAP); keep = np.isin(K.place, kept); _, near = anchors(K, 3, GAP, nearest=True)
    say(f'drives kept {len(kept)} of {K.P} ({sum(K.labels[d].startswith("2011_09_26") for d in kept)} of 2011_09_26), photos {keep.sum()} of {len(keep)}: {", ".join(K.labels[kept])}')
    say(f'dropped (some stored frame has < 3 anchors {GAP} frames away): {", ".join(K.labels[d] for d in range(K.P) if d not in kept)}')
    od = {a: R for a, R in far_anchors(K, 'other').items() if keep[a]}; sd = {a: R for a, R in far_anchors(K, 'group').items() if keep[a]}
    d26 = keep & (K.day == '2011_09_26'); dot = keep & (K.day != '2011_09_26'); k30, rows30 = anchors(K, 3, GAP_D); keep30 = np.isin(K.place, k30); res = {}
    for m in ARUNS:
        e = K.e[m, 'K']; L = lodo(K, e); R6 = r6(e, rows); RN = r6(e, near)
        x, c, g, d = cmp(K, R6, L, keep); ps, dn = marks_a(g, d); xn, _, gn, dnn = cmp(K, RN, L, keep); psn, dnn_ = marks_a(gn, dnn)
        say(f'{m}_withK: R4 {f3(score([(K, A(e), keep)]))}; R4c-LODO {f3(c)}; R6(3) {f3(x)}; gain {fg(g)}; drop {fd(d)} ln; passes {ps}; decisive non-pass {dn}')
        say(f'    R6n(3), the 3 nearest eligible frames: {f3(xn)}; gain over R4c-LODO {fg(gn)}; drop {fd(dnn)}; passes {psn}; decisive non-pass {dnn_}')
        for nm, base in (('R4 (the true camera alone)', A(e)), ('R4c-LOSO (a constant from the other six sets)', A(e+C['KITTI', m][2]))):
            _, _, gb, db = cmp(K, R6, base, keep); say(f'    R6(3) over {nm}: gain {fg(gb)}, drop {fd(db)}; marks of Test A: passes {marks_a(gb, db)[0]}')
        _, _, g7, d7 = cmp(K, r7(K, e), L, keep); say(f'    ceiling, R7 (per-drive oracle) over R4c-LODO: gain {fg(g7)}, drop {fd(d7)}')
        for nm, kk in (('2011_09_26', d26), ('other days', dot)):
            _, _, gd, dd = cmp(K, R6, L, kk); say(f'    {nm} only ({len(np.unique(K.place[kk]))} drives): R6(3) over R4c-LODO gain {fg(gd)}, drop {fd(dd)}')
        _, _, g30, d30 = cmp(K, r6(e, rows30), L, keep30); say(f'    gap {GAP_D} (description, {len(k30)} drives): R6(3) over R4c-LODO gain {fg(g30)}, drop {fd(d30)}')
        go = gain(score([(K, r6(e, od), keep)]), x); neg = go[1] > 0
        say(f'    brief\'s negative control: other-day anchors over same-drive anchors {fg(go)}; fails (lower end > 0): {neg}')
        _, _, gp, dp = cmp(K, r6(e, sd), L, keep); plc = gp[1] > 0 or (d[0] > 0 and dp[0] >= .5*d[0])
        say(f'    placebo, anchors from 3 other drives of the same day group, all kept drives: over R4c-LODO gain {fg(gp)}, drop {fd(dp)} (R6(3) {d[0]:+.4f}); raised: {plc}')
        res[m] = dict(ps=ps, dn=dn, psn=psn, dnn=dnn_, neg=neg, plc=plc, D=d, G=g)
    # controls with plants on moge2_withK (R§5.3.3)
    e = K.e['moge2', 'K']; L0, X0 = score([(K, lodo(K, e), keep)])[0], score([(K, r6(e, rows), keep)])[0]; power = {}
    for i, dd in enumerate(POWER_D):
        add, carry, alt, pw, rat = [], [], [], [], []
        for t in range(PLANTS):
            half = np.random.default_rng([SEED_MC, 4, i, t]).permutation(K.P)[:K.P//2]; ep = e+dd*np.isin(K.place, half)
            x, c, g, d = cmp(K, r6(ep, rows), lodo(K, ep), keep); add.append(c[0]-L0); carry.append(x[0]-X0); alt.append(c[0]-x[0]); pw.append(marks_a(g, d)[0]); rat.append((c[0]-x[0])/(c[0]-L0))
        power[dd] = float(np.mean(pw))
        if dd == .10: impl = 1-np.sum(carry)/np.sum(add); lit = np.sum(alt)/np.sum(add); litm = float(np.mean(rat))
        say(f'plants of +{dd:.2f} on {K.P//2} of {K.P} drives ({PLANTS}): error added to R4c-LODO {np.mean(add):.4f}; carried into R6(3) at most {np.max(np.abs(carry)):.1e}; share of plants in which the moge2 run passes {power[dd]:.3f}')
    say(f'implementation check (+.10): share of the added error not carried into R6(3) {impl:.3f}, needs >= .80: {"holds" if impl >= .80 else "FAILS"}; the brief\'s literal ratio (R4c planted - R6 planted)/added: mean of plants {litm:.3f}, ratio of sums {lit:.3f}')
    say(f'power control (+.10): {power[.10]:.3f} of plants pass, needs >= .80 to let a KILL be decisive: {"holds" if power[.10] >= .80 else "FAILS"}')
    npass = sum(r['ps'] for r in res.values()); brief = 'PASS' if npass >= 2 else 'KILL'; X = max(r['D'][2] for r in res.values())
    clean = sum(r['ps'] and not r['neg'] and not r['plc'] for r in res.values()); dec = sum(r['dn'] and r['dnn'] for r in res.values()); nearp = sum(r['psn'] for r in res.values())
    if impl < .80: q = 'NO VERDICT (the anchor code fails its check)'
    elif npass >= 2: q = 'PASS' if clean >= 2 else 'not shown (PASS by the brief\'s mark, but other-day anchors or the day-group placebo explain it)'
    elif dec >= 2 and power[.10] >= .80: q = 'KILL, decisive'
    else: q = 'not shown (KILL by the brief\'s mark, not decisive' + ('; nearest-frame anchors pass: depends on which frames anchor' if nearp >= 2 else '') + ('; power control fails' if power[.10] < .80 else '') + ')'
    lit_v = 'NO VERDICT (' + ', '.join(w for w, c in (('literal positive control below .80', litm < .80), ('other-day anchors beat same-drive anchors', any(r['neg'] for r in res.values()))) if c) + ')' if litm < .80 or any(r['neg'] for r in res.values()) else brief
    say(f'VERDICT A, brief\'s marks (no controls applied): {brief} ({npass} of 3 runs pass); the brief\'s procedure read literally: {lit_v}; qualified (R§5.3.5): {q}; '
        f'runs each a decisive non-pass for both anchor choices {dec} of 3; X = largest upper end of the drop {X:+.4f} ln')
    return dict(brief=brief, lit=lit_v, q=q, X=X)


# ---------------------------------------------------------------- Test B and the ladder (R§5.4, R§6)
def prepare(D, group, pool_of):
    """c0 (the R4c offset: -k), s2 and k for every set of group and model, true camera; pool_of(s) = the other sets."""
    C = {}
    for s in group:
        P = pool_of(s)
        for m in FIVE: k = k_pool(P, m, 'K'); C[s, m] = (-k, float(np.mean([mu_sigma2(S, S.e[m, 'K'])[1] for S in P])), k)
    return C


def per_set(D, group, C, m, n, e_of=None):
    """{arm: {set: (DRAWS + 1,)}} for R4, R4c, R5 shrunk (R5s), R5 raw (R5r), R5* on the sets of group that can give n labels; per-photo values in
    PH; mean shrink weights in W. e_of(s, e) may replace the errors (controls)."""
    V = {a: {} for a in ('R4', 'R4c', 'R5s', 'R5r', 'R5*')}; PH = {a: {} for a in V}; W = {}
    for s in group:
        S = D[s]
        if S.nlab < n: continue
        e = S.e[m, 'K'] if e_of is None else e_of(s, S.e[m, 'K']); c0, s2, k = C[s, m]; xs, W[s] = r5(S, e, n, c0, s2, 'shrunk')
        PH['R4'][s], PH['R4c'][s], PH['R5s'][s], PH['R5r'][s], PH['R5*'][s] = np.abs(e), np.abs(e+k), xs, r5(S, e, n, c0, s2, 'raw')[0], np.abs(e+k_set(S, e))
        for a in V: V[a][s] = smean(S, PH[a][s])
    return V, PH, W


def mark_b(g): return 'PASS' if g[0] >= 10 and g[1] > 0 else 'KILL' if g[2] < 5 else 'not shown'


def test_b(D, C):
    say('\n== TEST B: true camera + labels from 5 other places of the same set (R5(5), shrunk) against the true camera alone (R4), moge2_withK, seven sets ==')
    V, PH, W = per_set(D, SEVEN, C, 'moge2', 5); u = list(V['R4']); G = {(a, b): gain(avg(V[a], u), avg(V[b], u)) for a in ('R5s', 'R5r') for b in ('R4', 'R4c')}
    better = 'R4' if avg(V['R4'], u)[0] <= avg(V['R4c'], u)[0] else 'R4c'; brief = mark_b(G['R5s', 'R4'])
    half = [gain(score([(D[s], r5(D[s], D[s].e['moge2', 'K'], 5, *C[s, 'moge2'][:2], 'shrunk', rows=r)[0], None) for s in u]), avg(V['R4'], u))[0] for r in (slice(0, R_MC//2), slice(R_MC//2, None))]
    say(f'sets {len(u)}: R4 {f3(avg(V["R4"], u))}; R4c {f3(avg(V["R4c"], u))}; R5(5, shrunk) {f3(avg(V["R5s"], u))}; R5(5, raw) {f3(avg(V["R5r"], u))}; R5* {f3(avg(V["R5*"], u))}; the better baseline: {better}')
    for (a, b), g in G.items(): say(f'{"R5(5, shrunk)" if a == "R5s" else "R5(5, raw)"} over {b}: {fg(g)} ({mark_b(g)})')
    say(f'primary, R5(5, shrunk) over R4 for each half of the label draws: {half[0]:+.2f}, {half[1]:+.2f}')
    loo = {}
    for s in u:
        r = [q for q in u if q != s]; loo[s] = {(a, b): gain(avg(V[a], r), avg(V[b], r))[0] for a in ('R5s', 'R5r') for b in ('R4', 'R4c')}
        say(f'    without {s} (pools unchanged): over R4 shrunk {loo[s]["R5s", "R4"]:+.1f}, raw {loo[s]["R5r", "R4"]:+.1f}; over R4c shrunk {loo[s]["R5s", "R4c"]:+.1f}, raw {loo[s]["R5r", "R4c"]:+.1f}')
    for s in u: say(f'    {s} alone (description): R5(5, shrunk) over R4 {fg(gain(V["R5s"][s], V["R4"][s]))}, over R4c {fg(gain(V["R5s"][s], V["R4c"][s]))}; mean shrink weight {W[s]:.2f}')
    for nm, r in (('without DDAD and iBims-1 (where on whole photos the MoGe-like models get no principal point)', [s for s in u if s not in ('DDAD', 'iBims-1')]), ('without HAMMER', [s for s in u if s != 'HAMMER'])):
        g = gain(avg(V['R5s'], r), avg(V['R4'], r)); say(f'    {nm}: over R4 {fg(g)} ({mark_b(g)}), over R4c {fg(gain(avg(V["R5s"], r), avg(V["R4c"], r)))}')
    S = D['DIODE']; Sc = Set('DIODE', S.e, np.array([scene_of(x) for x in S.labels[S.place]])); dv = {a: dict(V[a]) for a in ('R4', 'R5s')}
    for a in dv: dv[a]['DIODE'] = smean(Sc, PH[a]['DIODE'])
    say(f'    DIODE with its {Sc.P} scenes as places (photos equal within a scene) instead of {S.P} scans (description): over R4 {fg(gain(avg(dv["R5s"], u), avg(dv["R4"], u)))}')
    # controls (R§5.4.3): every set centred with its own R5* constant, then a plant d; c0, s2 and the labels unchanged
    rec = {}
    for d in (PLANT_B, 0.):
        Vc = per_set(D, u, C, 'moge2', 5, lambda s, e: e+k_set(D[s], e)+d)[0]
        for nm, r in (('seven sets', u), ('KITTI', ['KITTI'])):
            r4, r5s, r5r, orc = (avg(Vc[a], r)[0] for a in ('R4', 'R5s', 'R5r', 'R5*'))
            if d: rec[nm] = ((r4-r5s)/(r4-orc), (r4-r5r)/(r4-orc)); say(f'positive control, plant {d:+.3f}, {nm} (centred): R4 {r4:.4f}, R5(5) shrunk {r5s:.4f}, raw {r5r:.4f}, oracle {orc:.4f}; share of the oracle reduction recovered: shrunk {rec[nm][0]:.3f}, raw {rec[nm][1]:.3f}')
            else: rec[nm, 0] = gain(avg(Vc['R5s'], r), avg(Vc['R4'], r)); say(f'leakage check, plant 0, {nm} (centred): R5(5, shrunk) over R4 {fg(rec[nm, 0])}')
    pos, leak = rec['seven sets'][0] >= .70, rec['seven sets', 0][0] <= .5
    say(f'positive control (seven sets, shrunk recovers >= .70; protects a KILL): {"holds" if pos else "FAILS"}; KITTI alone (centred): {"holds" if rec["KITTI"][0] >= .70 else "fails"} (description)')
    say(f'leakage check (seven sets, gain <= +0.5 with plant 0; protects a PASS): {"holds" if leak else "FAILS"}; on KITTI: {"holds" if rec["KITTI", 0][0] <= .5 else "fails"} (description)')
    # the brief's own controls read literally (description): KITTI alone, uncentred, plants -.080 and 0 on its raw errors
    K = D['KITTI']; e = K.e['moge2', 'K']; c0, s2, _ = C['KITTI', 'moge2']; lt = {}
    for d in (PLANT_B, 0.):
        ep = e+d; r4 = smean(K, np.abs(ep)); r5s_ = smean(K, r5(K, ep, 5, c0, s2, 'shrunk')[0]); orc = smean(K, np.abs(ep+k_set(K, ep)))
        lt[d] = (r4[0]-r5s_[0])/(r4[0]-orc[0]) if r4[0] != orc[0] else float('nan'), gain(r5s_, r4)
    lit_ok = lt[PLANT_B][0] >= .70 and lt[0.][1][0] <= .5
    say(f'the brief\'s controls read literally (KITTI alone, uncentred): plant -.080 recovers {lt[PLANT_B][0]:.3f} of the oracle reduction (needs >= .70); plant 0 gain {fg(lt[0.][1])} (needs <= +0.5): {"hold" if lit_ok else "fail"}')
    gb = [G['R5s', better], G['R5r', better]]; loo_pass = all(v['R5s', 'R4'] >= 10 and v['R5s', 'R4c'] >= 10 for v in loo.values())
    kill_better = all(g[2] < 5 for g in gb) and all(v['R5s', better] < 5 and v['R5r', better] < 5 for v in loo.values())
    pq = brief == 'PASS' and mark_b(G['R5s', 'R4c']) == 'PASS' and loo_pass and leak
    kq = brief == 'KILL' and kill_better and pos
    cases = (('over R4c it does not pass', brief == 'PASS' and mark_b(G['R5s', 'R4c']) != 'PASS'), ('one set carries it', brief == 'PASS' and not loo_pass),
             ('leakage check fails', brief == 'PASS' and not leak), ('labels add nothing beyond a constant from other sets', brief != 'KILL' and kill_better),
             ('positive control fails', brief == 'KILL' and kill_better and not pos), ('a KILL leans on one set, one estimator or one baseline', brief == 'KILL' and not kill_better))
    why = [] if pq or kq else [w for w, c in cases if c]
    q = 'PASS' if pq else 'KILL, decisive' if kq else 'not shown' + (f' ({"; ".join(why)})' if why else '')
    lo_s = min(loo, key=lambda s: loo[s]['R5s', 'R4']); hi_s = max(loo, key=lambda s: loo[s]['R5s', 'R4'])
    for nm, s0 in (('the set whose removal lowers the gain most', lo_s), ('the set whose removal raises the gain most', hi_s)):
        r = [x for x in u if x != s0]; g = gain(avg(V['R5s'], r), avg(V['R4'], r)); say(f'B without {s0} ({nm}): over R4 {fg(g)} ({mark_b(g)}), over R4c {fg(gain(avg(V["R5s"], r), avg(V["R4c"], r)))}')
    lit_v = brief if lit_ok else 'NO VERDICT (the brief\'s KITTI controls fail)'
    say(f'VERDICT B, brief\'s marks (no controls applied): {brief}; the brief\'s procedure read literally: {lit_v}; qualified (R§5.4.5): {q}')
    r = [x for x in u if x != lo_s]
    return dict(brief=brief, lit=lit_v, q=q, G=G, loo=loo, lo=(lo_s, gain(avg(V['R5s'], r), avg(V['R4'], r))))


def secondary_b(D, C, later, CL, nocomp, CN):
    say('\n-- Test B, secondary (description; marks printed beside, deciding nothing) --')
    for m in FIVE[1:]:
        V = per_set(D, SEVEN, C, m, 5)[0]; u = list(V['R4'])
        for a, nm in (('R5s', 'shrunk'), ('R5r', 'raw')): g, h = gain(avg(V[a], u), avg(V['R4'], u)), gain(avg(V[a], u), avg(V['R4c'], u)); say(f'{m}_withK, R5(5, {nm}): over R4 {fg(g)} ({mark_b(g)}); over R4c {fg(h)} ({mark_b(h)})')
    if later is None: say('three later sets: not available on this feeding (Gate 1 records exist on P_cut only)'); return
    for name, L, CC in (('ZEDD, RELLIS-3D, FIORD', later, CL), ('RELLIS-3D with its uncorrected truth (rellis_nocomp), in scoring and pools', nocomp, CN)):
        for grp, w in ((LATER, 'all three'), (['ZEDD', 'FIORD'], 'without RELLIS-3D, pools unchanged')):
            for n in NS_B:
                V = per_set(L, grp, CC, 'moge2', n)[0]; u = list(V['R4'])
                if u: g = gain(avg(V['R5s'], u), avg(V['R4'], u)); say(f'later sets ({name}; {w}), moge2_withK, R5({n}, shrunk) over R4 {fg(g)} ({mark_b(g)}), over R4c {fg(gain(avg(V["R5s"], u), avg(V["R4c"], u)))}; sets {", ".join(u)}')
    for m in FIVE[1:]:
        V = per_set(later, LATER, CL, m, 5)[0]; u = list(V['R4']); say(f'later sets, {m}_withK, R5(5, shrunk) over R4 {fg(gain(avg(V["R5s"], u), avg(V["R4"], u)))}; sets {", ".join(u)}')


def ladder(D, C, CU):
    """Description (R§6): every rung for every model on the seven sets, and the increments."""
    A = np.abs; say('\n== THE LADDER, seven sets (description): mean |e| [95%], and gain of each rung over the one before ==')
    say('R3 (pooled own lens) is not recomputed: K53, 7.0% [2.3, 11.5] over camera unknown for the average of four, ten sets, 330 photos (results/x10/K53/score.txt)')
    if TAG == 'P_cut': say('on P_cut the "camera unknown" photos were turned and cut with the true camera (X16): R4 over R2 here is not what the focal buys (R§6)')
    out = {}
    for m in FIVE:
        r1 = score([(D[s], A(D[s].e[m, 'U']), None) for s in SEVEN]); r2 = score([(D[s], A(D[s].e[m, 'U']+(CONST if m == 'moge2' else CU[s, m])), None) for s in SEVEN])
        V1 = per_set(D, SEVEN, C, m, 1)[0]; r4, r4c, r5x = avg(V1['R4'], SEVEN), avg(V1['R4c'], SEVEN), avg(V1['R5*'], SEVEN); r7v = score([(D[s], r7(D[s], D[s].e[m, 'K']), None) for s in SEVEN])
        out[m] = gain(r4, r2)
        say(f'{m}: R1 U {f3(r1)}; R2 U+{"const .0407" if m == "moge2" else "own LOSO const"} {f3(r2)} ({fg(gain(r2, r1))} over R1); R4 K {f3(r4)} ({fg(out[m])} over R2); '
            f'R4c K+LOSO const {f3(r4c)} ({fg(gain(r4c, r4))} over R4); R5* per-set oracle {f3(r5x)} ({fg(gain(r5x, r4))} over R4); R7 per-place oracle {f3(r7v)} ({fg(gain(r7v, r4))} over R4)')
        for n in NS_B:
            V = per_set(D, SEVEN, C, m, n)[0]; u = list(V['R4'])
            for a, nm in (('R5r', 'raw'), ('R5s', 'shrunk')): say(f'    R5({n}, {nm}) {f3(avg(V[a], u))}: over R4 {fg(gain(avg(V[a], u), avg(V["R4"], u)))}, over R4c {fg(gain(avg(V[a], u), avg(V["R4c"], u)))}' + ('' if len(u) == 7 else f'; sets {", ".join(u)} (the others have fewer than {n} places outside the scored group)'))
    u10 = [s for s in SEVEN if D[s].nlab >= 10]
    for n in NS_B:
        V = per_set(D, u10, C, 'moge2', n)[0]; say(f'moge2, the {len(u10)} sets of n = 10 only ({", ".join(u10)}): R5({n}, shrunk) over R4 {fg(gain(avg(V["R5s"], u10), avg(V["R4"], u10)))}')
    say('\n-- moge2_withK set by set (one set each; description) --')
    for s in SEVEN:
        S = D[s]; e = S.e['moge2', 'K']; c0, s2, k = C[s, 'moge2']; x, w = r5(S, e, 5, c0, s2, 'shrunk')
        say(f'{s}: places {S.P}, photos {len(e)}; place-weighted mean e U {mu_sigma2(S, S.e["moge2", "U"])[0]:+.4f}, K {mu_sigma2(S, e)[0]:+.4f}; c0 {c0:+.4f}, s2 {s2:.5f}, own s2 {mu_sigma2(S, e)[1]:.5f}; '
            f'mean |e| R4 {smean(S, A(e))[0]:.4f}, R4c {smean(S, A(e + k))[0]:.4f}, R5(5, shrunk) {smean(S, x)[0]:.4f} (mean shrink weight {w:.2f}), R5* {smean(S, A(e + k_set(S, e)))[0]:.4f}, R7 {smean(S, r7(S, e))[0]:.4f}')
    return out


def kitti_ladder(K, C):
    A = np.abs; say('\n== KITTI ladder, true camera (description): R6 at gaps of 100 (rule) and 30 frames (description only) ==')
    for n in NS_A:
        for gap in (GAP, GAP_D):
            kept, rows = anchors(K, n, gap); keep = np.isin(K.place, kept); say(f'n {n}, gap {gap}: drives kept {len(kept)} of {K.P}: {", ".join(K.labels[kept])}')
            for m in FIVE:
                e = K.e[m, 'K']; l4 = score([(K, A(e), keep)]); lo = score([(K, A(e+C['KITTI', m][2]), keep)]); ld = score([(K, lodo(K, e), keep)]); x = score([(K, r6(e, rows), keep)]); o = score([(K, r7(K, e), keep)])
                say(f'    {m}_withK: R4 {l4[0]:.4f}, R4c-LOSO {lo[0]:.4f}, R4c-LODO {ld[0]:.4f}, R6 {f3(x)}, R7 per-drive oracle {o[0]:.4f}; R6 over R4c-LODO {fg(gain(x, ld))}, over R4c-LOSO {fg(gain(x, lo))}, over R4 {fg(gain(x, l4))}')


# ---------------------------------------------------------------- one feeding
def run(D, later=None, nocomp=None):
    for s, S in D.items(): say(f'{s}: photos {len(S.place)}, places {S.P}' + (f' ({len(np.unique(S.group))} scenes; labels never from the scored scan\'s scene)' if s == 'DIODE' else ''))
    if later is not None:
        for nm, L in (('', later), ('rellis_nocomp ', {'RELLIS-3D': nocomp['RELLIS-3D']})):
            for s, S in L.items(): say(f'{nm}{s}: photos {len(S.place)}, places {S.P}')
    C = prepare(D, SEVEN, lambda s: [D[x] for x in SEVEN if x != s]); CU = {(s, m): k_pool([D[x] for x in SEVEN if x != s], m, 'U') for s in SEVEN for m in FIVE}
    say('R4c constants k (true camera, leave one set out), moge2: '+', '.join(f'{s} {C[s, "moge2"][2]:+.4f}' for s in SEVEN))
    va = test_a(D['KITTI'], C); vb = test_b(D, C)
    CL = CN = None
    if later is not None:
        whole = {**D, **later}; CL = prepare(whole, LATER, lambda s: [whole[x] for x in ALL if x != s])
        wn = {**D, **nocomp}; CN = prepare(wn, LATER, lambda s: [wn[x] for x in ALL if x != s])
    secondary_b(D, C, later, CL, nocomp, CN); r42 = ladder(D, C, CU); kitti_ladder(D['KITTI'], C)
    say(f'\nVERDICTS: A, brief\'s marks {va["brief"]}, read literally {va["lit"]}, qualified {va["q"]}; B, brief\'s marks {vb["brief"]}, read literally {vb["lit"]}, qualified {vb["q"]}')
    s0, g0 = vb['lo']
    say(f'NUMBERS FOR THE MEMO (R§12): (1) MoGe-2 R4 over R2 {fg(r42["moge2"])}; (3) X {va["X"]:+.4f} ln; (6) R5(5, shrunk) over R4 {fg(vb["G"]["R5s", "R4"])}; (7) over R4c {fg(vb["G"]["R5s", "R4c"])}; '
        f'(8) smallest gain over R4 with one set left out: without {s0} {fg(g0)}; (4), (5): the moge2 lines of Test A')


# ---------------------------------------------------------------- self test with made-up numbers (R§8)
def selftest():
    print('selftest: made-up numbers only')
    assert wmed(np.array([1., 2, 3, 4]), np.ones(4)) == 2. and wmed(np.array([3., 1, 2]), np.ones(3)) == 2.
    for P in (20, 50, 100): assert wmed(np.arange(P, dtype=float), np.full(P, 1/P)) == P//2-1, 'lower median under rounding'
    g = np.random.default_rng(5); P = 12; pl = np.repeat(np.arange(P), 4); fr = np.tile([0, 40, 120, 250], P)
    e = {(m, c): g.normal(0, .05, len(pl))+np.repeat(g.normal(0, .03, P), 4) for m in FIVE for c in 'UK'}
    S = Set('KITTI', e, pl, fr, np.array(['2011_09_26' if p < 8 else '2011_09_30' for p in pl]))
    x0 = smean(S, np.abs(e['moge2', 'K']))[0]; assert abs(x0-np.mean([np.abs(e['moge2', 'K'][pl == p]).mean() for p in range(P)])) < 1e-12
    kept, rows = anchors(S, 1, 100); assert len(kept) == P and all(len(r) >= 1 for r in rows.values())
    _, nr = anchors(S, 1, 100, nearest=True); assert all(abs(S.frame[R[0, 0]]-S.frame[a]) == min(abs(S.frame[j]-S.frame[a]) for j in S.members[S.place[a]] if abs(S.frame[j]-S.frame[a]) >= 100) for a, R in nr.items())
    ek = e['moge2', 'K']; ep = ek+.10*np.isin(pl, [0, 3, 5]); assert np.nanmax(np.abs(r6(ek, rows)-r6(ep, rows))) < 1e-12, 'R6 must ignore a per-drive plant'
    assert np.abs(lodo(S, ep)-lodo(S, ek)).max() > 0, 'R4c must feel the plant'
    for mode in ('other', 'group'):
        for a, R in far_anchors(S, mode).items():
            dr = S.place[R]; assert not (dr == S.place[a]).any() and all(len(set(r)) == 3 for r in dr[:50]); same = (S.day[R] == '2011_09_26') == (S.day[a] == '2011_09_26')
            assert (same if mode == 'group' else ~same).all(), 'anchors from the wrong day group'
    T = Set('KITTI', {('moge2', 'K'): np.zeros(5)}, np.zeros(5, int), np.array([0, 100, 200, 300, 400]))
    _, tr = anchors(T, 3, 100, nearest=True); assert T.frame[tr[2][0]].tolist() == [100, 300, 0], 'nearest anchors: ties go to the earlier frame'
    for d in (-.08, 0., .03): ec = ek+k_set(S, ek); assert abs(k_set(S, ec+d)+d) < 1e-12, 'centring'
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        B = {'KITTI': Set('KITTI', e, pl, fr, ids=np.array([f'p{i}' for i in range(len(pl))])), 'DIODE': Set('DIODE', e, pl, ids=np.array([f'd{i}' for i in range(len(pl))]))}
        rec = lambda i, m, c, n=1000: dict(model=m, set='KITTI', id=f'p{i}', frame='W', cam=c, e=.01, n=n, n_truth=1000)
        with open(f'{tmp}/a.jsonl', 'w') as f: f.write(''.join(json.dumps(rec(i, m, c, 989 if (i, m, c) == (3, 'unik3d', 'K') else 990))+'\n' for i in range(len(pl)) for m in FIVE for c in 'UK'))
        Wh, inf, _, _ = read_whole(tmp, B); assert inf['KITTI'] == (len(pl), 1) and len(Wh['KITTI'].place) == len(pl)-1 and Wh['KITTI'].row[3] == 4, '99% rule, rows carried'
    F = Set('KITTI', {(m, c): np.full(len(pl), .05) for m in FIVE for c in 'UK'}, pl, fr)
    x, _ = r5(F, F.e['moge2', 'K'], 5, 0., .01, 'raw'); assert np.abs(x).max() < 1e-12, 'R5 raw must remove a pure set offset'
    x, w = r5(F, F.e['moge2', 'K'], 5, 0., 0., 'shrunk'); assert np.abs(x).max() < 1e-12 and abs(w-1) < 1e-12, 'with s2 = 0 nothing is shrunk'
    y, w = r5(F, F.e['moge2', 'K'], 5, .05, .01, 'shrunk'); assert np.abs(y).max() < 1e-12, 'Y = c0 gives c0'
    for p, L in enumerate(labels(S)): assert not np.isin(S.place[L], [p]).any() and all(len(set(S.place[r])) == L.shape[1] for r in L[:50]), 'labels from the scored place or twice from one place'
    G = Set('DIODE', e, np.array([f'indoors/scene_{p//3}/scan_{p}' for p in pl]), group_of=scene_of)
    for p, L in enumerate(labels(G)): assert not np.isin(G.group[G.place[L]], [G.group[p]]).any(), 'a label from the scored scene'
    assert abs(gain(np.r_[1., np.ones(4)], np.r_[2., np.ones(4)*2])[0]-50) < 1e-12
    assert abs(k_pool([S], 'moge2', 'K')-k_set(S, ek)) < 1e-12
    print('selftest: all checks hold'); return 0


def main(argc: int, *argv: str) -> int:
    global TAG
    if argc < 2 or argv[1] not in ('selftest', 'dryrun', 'cut', 'whole'): print(__doc__); return 2
    if argv[1] == 'selftest': return selftest()
    t0 = time.time(); frozen = header(argv); made_up = argv[1] == 'dryrun'
    if not made_up and not frozen: print('STOP: this program and RULES.md must be committed and unchanged before any scoring (R§10).'); return 1
    D, info = read_npz(made_up); TAG = 'made-up' if made_up else 'P_cut'
    say('photos with a finite value in all ten model x camera columns, per set (left out): '+', '.join(f'{s} {n - b} ({b})' for s, (n, b) in info.items()))
    if made_up: print('DRY RUN: every error is made up; nothing below is a result')
    elif not gate_l(D): print('GATE L FAILS: stop (R§5.1). Nothing else is computed.'); return 1
    if argv[1] in ('cut', 'dryrun'):
        later, drop_ = {}, {}
        for j, (s, g) in enumerate(GATE1.items()): later[s], drop_[s] = read_gate1(g, made_up, 7+j)
        nocomp = dict(later); nocomp['RELLIS-3D'], drop_['rellis_nocomp'] = read_gate1(NOCOMP, made_up, 17)
        say('later sets, photos left out for a missing value: '+', '.join(f'{s} {b}' for s, b in drop_.items()))
        run(D, later, nocomp)
    else:
        if argc < 5: print(__doc__); return 2
        print(f'X22 RESULT.md sha256 {sha(X22_RESULT) if os.path.exists(X22_RESULT) else "missing"}, committed and unchanged: {os.path.exists(X22_RESULT) and committed(X22_RESULT)}; X22 last commit {git("log", "-1", "--format=%H", "--", os.path.relpath(X22_RESULT, REPO))}')
        if not (os.path.exists(X22_RESULT) and committed(X22_RESULT)): print('STOP: X22 RESULT.md is not committed (R§2.3).'); return 1
        W, info, nrec, files = read_whole(argv[2], D); TAG = 'P_whole'
        say(f'X22 records read: {nrec}; photos left out for a missing value, per set: '+', '.join(f'{s} {b} of {n}' for s, (n, b) in info.items()))
        bad = [s for s, (n, b) in info.items() if b > .01*n]
        if bad: print(f'STOP: more than 1% of the photos missing in {bad} (X22 control C4; R§2.3).'); return 1
        g1, g2 = (float(x.replace('\u2212', '-').replace('\u2013', '-').replace('%', '').strip()) for x in argv[3:5])
        if not gate_w(W, g1, g2): print('GATE W FAILS: stop (R§5.2).'); return 1
        run(W)
    print(f'\nruntime {time.time() - t0:.0f} s; EXIT 0'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
