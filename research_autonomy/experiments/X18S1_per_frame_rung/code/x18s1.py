"""X18-S1: the per-frame rung. How much a per-frame metric reading (taken from the truth: a truth-sampled ceiling) cuts MoGe-2's size error
beyond X18's rungs, and how many readings are needed. Rules: experiments/X18S1_per_frame_rung/RULES.md ("R§n").
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B code/x18s1.py selftest     made-up frames only
       OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B code/x18s1.py run > out.txt   the one run (stops unless committed)"""
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.special import roots_legendre
from scipy.stats import beta as BETA

HERE = os.path.dirname(os.path.abspath(__file__)); FOLDER = os.path.dirname(HERE); RA = os.path.dirname(os.path.dirname(FOLDER)); REPO = os.path.dirname(RA)
sys.path.insert(0, f'{RA}/experiments/X18_information_ladder/code'); import x18_ladder as X  # X18's committed program: places, redraws, rungs
DEV = '/private/tmp/claude-501/s/457653932754/scratchpad/x18s1/devpack'; MANIFEST = DEV+'/../sha_dst.txt'; MANIFEST_SHA = '20ba471658cffe6d6f5d131282343c8131cbb624863af4ff490c04f56e65d9b2'
X22 = '/private/tmp/claude-501/s/457653932754/scratchpad/x22_records'; X22_SHA = 'ea51f211e1df9ee66736a1b2a53c665c96d680c0e442d9f4a79bbc7cefa2277d'
FAMS = [('arkv', 'ARKit'), ('av2', 'AV2'), ('eth3d', 'ETH3D')]; LOCKED = ('delivery_area', 'pipes', 'terrace')
SEED, RD, BOOT, B1R = 20261226, 200, 2000, .03; CONST = .0407; KS = (1, 3, 5, 9, 17, 33, 65, 577); SIGMAS = (0., .02, .05, .10, .20, .30); PRIMARY = .02
X18_WHOLE = dict(R2=.1218, R4=.0980, R4c=.1029, R5s=.0851, R7=.0610)


# ---------------------------------------------------------------- frames (R§1)
class Frame:
    """Valid truth samples of one frame (z, and MoGe-2 pred with K and with U, all finite and > 0), positions in pixels of hw."""
    def __init__(self, z, place, sub, fid, idx):
        uvz = z['truth_uvz'].astype(np.float64); h, w = (int(v) for v in z['hw']); self.K = z['K'].astype(np.float64); self.h, self.w = h, w
        P = {}
        for c in 'KU':
            m = z[f'moge2_{c}'].astype(np.float64); hh, ww = m.shape
            P[c] = m[np.clip((uvz[:, 1]*hh).astype(int), 0, hh-1), np.clip((uvz[:, 0]*ww).astype(int), 0, ww-1)]
        ok = np.isfinite(uvz[:, 2]) & (uvz[:, 2] > 0) & np.isfinite(P['K']) & (P['K'] > 0) & np.isfinite(P['U']) & (P['U'] > 0)
        self.x, self.y, self.z = uvz[ok, 0]*w, uvz[ok, 1]*h, uvz[ok, 2]; self.pred = {c: P[c][ok] for c in 'KU'}
        self.r = {c: np.log(self.pred[c])-np.log(self.z) for c in 'KU'}; self.e = {c: float(np.median(self.r[c])) for c in 'KU'}
        self.place, self.sub, self.id, self.idx = place, sub, fid, idx

    def shifted(self, delta):
        """The same frame with MoGe-2's K map multiplied by exp(delta) (control C3/C4)."""
        F = Frame.__new__(Frame); F.__dict__.update(self.__dict__); F.pred = dict(self.pred); F.pred['K'] = self.pred['K']*np.exp(delta)
        F.r = dict(self.r); F.r['K'] = self.r['K']+delta; F.e = dict(self.e); F.e['K'] = self.e['K']+delta; return F


def load():
    root = os.path.dirname(DEV); bad = 0
    for line in open(MANIFEST):
        h, path = line.split(None, 1); bad += X.sha(os.path.join(DEV, path.strip())) != h
    assert bad == 0, f'{bad} devpack files differ from the manifest'
    fams = []
    for fi, (d, nm) in enumerate(FAMS):
        rows = [json.loads(x) for x in open(f'{DEV}/{d}/index.jsonl')]
        assert not any(r['scene'] in LOCKED for r in rows), 'a locked scene'
        fams.append([Frame(np.load(f'{DEV}/{d}/{r["file"]}'), r['scene'], r['family'], r['id'], k) for k, r in enumerate(rows)])
    assert [len(f) for f in fams] == [800, 799, 373] and [len(set(x.place for x in f)) for f in fams] == [20, 20, 10], 'frame or place counts'
    assert sorted(len(set(x.place for x in fams[2] if x.sub == s)) for s in ('ETH3D-indoor', 'ETH3D-outdoor')) == [5, 5], 'ETH3D split'
    return fams


# ---------------------------------------------------------------- readings (R§2): each returns (ratio per reading [n_read], or None)
def ratio(F, c, idx, q=50):
    return float(np.log(np.percentile(F.pred[c][idx], q))-np.log(np.percentile(F.z[idx], q)))


def read_b1(F, c, centre=None):
    cx, cy = centre if centre is not None else (F.w/2, F.h/2); d = np.hypot(F.x-cx, F.y-cy); j = int(np.argmin(d))
    return np.array([F.r[c][j]]) if d[j] <= B1R*F.w else None


def read_z1(F, c, q=50):
    idx = (np.abs(F.x-F.w/2) <= .075*F.w) & (np.abs(F.y-F.h/2) <= .075*F.w)
    return np.array([ratio(F, c, idx, q)]) if idx.sum() >= 5 else None


def zones(F, c, xe, ye, nmin):
    ix = np.searchsorted(xe, F.x, 'right')-1; iy = np.searchsorted(ye, F.y, 'right')-1; ok = (ix >= 0) & (ix < len(xe)-1) & (iy >= 0) & (iy < len(ye)-1)
    out = []
    for key in np.unique(iy[ok]*1000+ix[ok]):
        idx = ok & (iy*1000+ix == key)
        if idx.sum() >= nmin: out.append(ratio(F, c, idx))
    return np.array(out)


def read_z64(F, c):
    a = F.K[0, 0]*np.tan(np.radians(22.5)); xe = np.linspace(F.K[0, 2]-a, F.K[0, 2]+a, 9); ye = np.linspace(F.K[1, 2]-a, F.K[1, 2]+a, 9); r = zones(F, c, xe, ye, 3)
    return r if len(r) >= 8 else None


def read_g576(F, c):
    r = zones(F, c, np.linspace(0, F.w, 25)+np.r_[np.zeros(24), 1e-9], np.linspace(0, F.h, 25)+np.r_[np.zeros(24), 1e-9], 1); return r if len(r) else None


def score_reading(F, c, rho, sigma, rng, fallback, quant=None):
    """Expected |e - chat| over RD draws; chat = median over readings of (rho - eta), eta ~ N(0, sigma^2) per reading (or ln z rounded to `quant`)."""
    if rho is None: return fallback, True
    if quant: return float(abs(F.e[c]-np.median(rho))), False  # rounding enters through `rho` (see focus_rho)
    if sigma == 0: return float(abs(F.e[c]-np.median(rho))), False
    eta = rng.normal(0, sigma, (RD, len(rho))); return float(np.mean(np.abs(F.e[c]-np.median(rho[None, :]-eta, 1)))), False


def k_scores(F, c, sigma, order, rng):
    """Expected |e - median of k random readings| for every k in KS, nested in one random order per draw (R§2)."""
    out = {}
    for k in KS:
        if k > order.shape[1]: out[k] = np.nan; continue
        v = F.r[c][order[:, :k]]
        if sigma: v = v-rng.normal(0, sigma, v.shape)
        out[k] = float(np.mean(np.abs(F.e[c]-np.median(v, 1))))
    return out


def frame_scores(F, fi):
    """All arms of one frame: {arm: score}, no-return flags {arm: bool}."""
    S, NR = {}, {}; fb = {'K': abs(F.e['K']), 'U': abs(F.e['U']+CONST)}; g = lambda *k: np.random.default_rng([SEED, *k, fi, F.idx])
    for c in 'KU':
        S[f'R_{c}oracle'] = abs(F.e[c]-F.e[c])
        b1, z1 = read_b1(F, c), read_z1(F, c)
        for si, s in enumerate(SIGMAS):
            S[f'{c}+Z1@{s}'], NR[f'{c}+Z1'] = score_reading(F, c, z1, s, g(1, 10, si, c == 'K'), fb[c])
            S[f'{c}+B1@{s}'], NR[f'{c}+B1'] = score_reading(F, c, b1, s, g(1, 11, si, c == 'K'), fb[c])
        S[f'{c}+Z1echo'], _ = score_reading(F, c, read_z1(F, c, 10), PRIMARY, g(1, 12, c == 'K'), fb[c])
        for nm, rd in (('Z64', read_z64), ('G576', read_g576)):
            S[f'{c}+{nm}'], NR[f'{c}+{nm}'] = score_reading(F, c, rd(F, c), PRIMARY, g(1, 13, len(nm), c == 'K'), fb[c])
        rj = g(2, c == 'K'); jit = []
        for _ in range(RD):
            ang, rad = rj.uniform(0, 2*np.pi), .005*F.w*np.sqrt(rj.uniform()); b = read_b1(F, c, (F.w/2+rad*np.cos(ang), F.h/2+rad*np.sin(ang)))
            jit.append(fb[c] if b is None else abs(F.e[c]-b[0]))
        S[f'{c}+B1jitter'] = float(np.mean(jit))
        for st in (.05, .10, .20):
            idx = (np.abs(F.x-F.w/2) <= .075*F.w) & (np.abs(F.y-F.h/2) <= .075*F.w)
            S[f'{c}+Z1step{st}'] = fb[c] if idx.sum() < 5 else float(abs(F.e[c]-(np.log(np.median(F.pred[c][idx]))-np.round(np.log(np.median(F.z[idx]))/st)*st)))
        gz = read_g576(F, c)
        if gz is None: S[f'{c}+G576stereo'] = fb[c]
        else:
            xe = np.linspace(0, F.w, 25)+np.r_[np.zeros(24), 1e-9]; ye = np.linspace(0, F.h, 25)+np.r_[np.zeros(24), 1e-9]
            ix = np.searchsorted(xe, F.x, 'right')-1; iy = np.searchsorted(ye, F.y, 'right')-1; Zs = np.array([np.median(F.z[iy*1000+ix == key]) for key in np.unique(iy*1000+ix) if (iy*1000+ix == key).sum() >= 1])
            sig = .25*Zs/(F.K[0, 0]*.012); eta = g(1, 14, c == 'K').normal(0, 1, (RD, len(gz)))*sig[None, :len(gz)]
            S[f'{c}+G576stereo'] = float(np.mean(np.abs(F.e[c]-np.median(gz[None, :]-eta, 1))))
        order = np.argsort(g(1, 15).random((RD, len(F.r[c]))), 1)  # the same order for K and U (same samples)
        for k, v in k_scores(F, c, 0., order, None).items(): S[f'{c}+k{k}'] = v
        for k, v in k_scores(F, c, PRIMARY, order, g(1, 16, c == 'K')).items(): S[f'{c}+k{k}@{PRIMARY}'] = v
        S[f'{c}+kall'] = float(np.abs(F.e[c]-np.median(F.r[c][order[0]])))  # control C1: k = every sample, through the same reading
    return S, NR


# ---------------------------------------------------------------- counting (R§3, R§4)
def lwmed(x, w):
    o = np.argsort(x, kind='stable'); q = np.cumsum(w[o]); return float(x[o][np.searchsorted(q, q[-1]/2*(1-1e-12))])


class Fam:
    def __init__(self, frames, fi):
        self.fi = fi; self.F = frames; self.places = sorted(set(f.place for f in frames)); self.pi = np.array([self.places.index(f.place) for f in frames])
        self.P = len(self.places); self.n = np.bincount(self.pi, minlength=self.P); self.W = {}

    def boot(self, P):
        if P not in self.W: self.W[P] = np.vstack([np.ones(P), np.random.default_rng([SEED, 12, self.fi]).multinomial(P, np.full(P, 1/P), BOOT)])
        return self.W[P]

    def vec(self, x, keep=None):
        pi, x = (self.pi, x) if keep is None else (self.pi[keep], np.asarray(x)[keep]); u, j = np.unique(pi, return_inverse=True); P = len(u)
        return self.boot(P)@(np.bincount(j, x, P)/np.bincount(j, minlength=P))/P

    def rungs(self, eK, eU):
        w = 1/self.n[self.pi]/self.P; cf = lwmed(eK, w); cp = np.array([np.median(eK[self.pi == p]) for p in range(self.P)])
        return {'R2': np.abs(eU+CONST), 'R4': np.abs(eK), 'R5s': np.abs(eK-cf), 'R7': np.abs(eK-cp[self.pi])}


def ends(v): return float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))
def gain(a, b): g = 100*(1-a/b); return (float(g[0]), *ends(g))
def diff(a, b): d = a-b; return (float(d[0]), *ends(d))
def fg(q, n=1): return f'{q[0]:+.{n}f} [{q[1]:+.{n}f}, {q[2]:+.{n}f}]'


# ---------------------------------------------------------------- Arm W helpers (R§7)
TGL, WGL = roots_legendre(400); TGL = (TGL+1)/2; WGL = WGL/2


def qfun(p, q10, q25, e, q75, q90, tails):
    """Per-photo quantile function at levels p (photos x levels)."""
    P = np.array([.10, .25, .50, .75, .90]); V = np.stack([q10, q25, e, q75, q90], 1); out = np.empty((len(e), len(p)))
    for i in range(len(e)): out[i] = np.interp(p, P, V[i])
    if tails == 'fitted':
        lo, hi = p < .10, p > .90
        out[:, lo] = (q10[:, None]+(q25-q10)[:, None]*np.log(p[lo]/.10)[None, :]/np.log(2.5))
        out[:, hi] = (q90[:, None]-(q90-q75)[:, None]*np.log((1-p[hi])/.10)[None, :]/np.log(2.5))
    return out


def w_score(q10, q25, e, q75, q90, k, tails):
    """E|e - Q(B)|, B ~ Beta((k+1)/2, (k+1)/2), by Gauss-Legendre on the Beta quantile scale."""
    a = (k+1)/2; B = BETA.ppf(TGL, a, a); Q = qfun(B, q10, q25, e, q75, q90, tails); return np.abs(e[:, None]-Q)@WGL


# ---------------------------------------------------------------- the run
def git(*a): return subprocess.run(['git', '-C', REPO, *a], capture_output=True, text=True).stdout.strip()


def committed(p): rel = os.path.relpath(p, REPO); return git('ls-files', '--', rel) != '' and git('status', '--porcelain', '--', rel) == ''


def run(dry=False):
    t0 = time.time(); me = os.path.abspath(__file__); rules = f'{FOLDER}/RULES.md'
    print(f'X18-S1, started {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; git HEAD {git("rev-parse", "HEAD")}; program sha256 {X.sha(me)} committed {committed(me)}; RULES.md sha256 {X.sha(rules)} committed {committed(rules)}')
    x18 = f'{RA}/experiments/X18_information_ladder/code/x18_ladder.py'; print(f'imported X18 program sha256 {X.sha(x18)} committed {committed(x18)}')
    if not dry and not (committed(me) and committed(rules) and committed(x18)): print('STOP: programs and RULES.md must be committed (R§10)'); return 1
    ms = X.sha(MANIFEST); print(f'devpack manifest sha256 {ms}: {"as recorded" if ms == MANIFEST_SHA else "DIFFERENT, STOP"}')
    if ms != MANIFEST_SHA: return 1
    fams = load()
    if dry:
        print('DRY RUN: every error is made up; nothing below is a result')
        for fi, fr in enumerate(fams):
            for F in fr:
                g = np.random.default_rng([99, fi, F.idx])
                for c in 'KU': r = g.normal(g.normal(0, .1), .1, len(F.z)); F.r[c] = r; F.e[c] = float(np.median(r)); F.pred[c] = F.z*np.exp(r)
    A = [Fam(f, i) for i, f in enumerate(fams)]
    for a, (d, nm) in zip(A, FAMS):
        rec = {(r['id'], r['reg']): r['e_med'] for r in map(json.loads, open(f'{DEV}/records/{d}/moge2.jsonl'))}
        dk = [abs(f.e[c]-rec[f.id, c]) for f in a.F for c in 'KU' if rec.get((f.id, c)) is not None]
        print(f'{nm}: frames {len(a.F)}, places {a.P}, valid truth samples per frame median {int(np.median([len(f.z) for f in a.F]))}; e against R3 records (K, U): median |diff| {np.median(dk):.1e}, largest {max(dk):.1e}')
    SC, NR = [], []
    for a in A:
        rows = [frame_scores(f, a.fi) for f in a.F]; SC.append({k: np.array([r[0][k] for r in rows]) for k in rows[0][0]}); NR.append({k: np.array([r[1].get(k, False) for r in rows]) for k in rows[0][1]})
        R = a.rungs(np.array([f.e['K'] for f in a.F]), np.array([f.e['U'] for f in a.F])); SC[-1].update(R)
    pool = lambda arm, keep=None: np.mean([a.vec(SC[i][arm], None if keep is None else keep[i]) for i, a in enumerate(A)], 0)
    famv = lambda arm, i: A[i].vec(SC[i][arm])
    Z1, B1 = f'K+Z1@{PRIMARY}', f'K+B1@{PRIMARY}'
    print('\nno returns (frames falling back to the rung), per family ARKit / AV2 / ETH3D: '+'; '.join(f'{k} '+'/'.join(str(int(NR[i][k].sum())) for i in range(3)) for k in NR[0]))
    print('\n== RUNGS AND THE PRIMARY ARMS (MoGe-2, Arm P, pooled over 3 families; mean |e| [95%]) ==')
    for arm in ('R2', 'R4', 'R5s', 'R7', Z1, f'U+Z1@{PRIMARY}', B1, f'U+B1@{PRIMARY}'):
        v = pool(arm); print(f'  {arm}: {v[0]:.4f} [{ends(v)[0]:.4f}, {ends(v)[1]:.4f}]; per family '+', '.join(f'{nm} {famv(arm, i)[0]:.4f}' for i, (_, nm) in enumerate(FAMS)))
    # marks (R§5)
    d_i = diff(pool(Z1), pool('R5s')); fam_i = [gain(famv(Z1, i), famv('R5s', i))[0] for i in range(3)]; d_ii = diff(pool(f'U+Z1@{PRIMARY}'), pool('R4'))
    g_z, g_b = gain(pool(Z1), pool('R4')), gain(pool(B1), pool('R4'))
    PASS = d_i[2] < 0 and sum(g >= 10 for g in fam_i) >= 2 and d_ii[2] < 0; KILL = g_z[2] < 5 and g_b[2] < 5
    print(f'\n(i) K+Z1 against R5*: D {fg(d_i, 4)} ln; family gains {", ".join(f"{g:+.1f}" for g in fam_i)}; holds {d_i[2] < 0 and sum(g >= 10 for g in fam_i) >= 2}')
    print(f'(ii) U+Z1 against R4: D {fg(d_ii, 4)} ln; holds {d_ii[2] < 0}')
    print(f'KILL quantities: K+Z1 over R4 {fg(g_z)}; K+B1 over R4 {fg(g_b)}')
    # controls (R§6)
    c1 = (max(abs(SC[i][f'{c}+kall']).max() for i in range(3) for c in 'KU') <= 1e-12 and diff(pool('K+kall'), pool('R5s'))[2] < 0
          and sum(gain(famv('K+kall', i), famv('R5s', i))[0] >= 10 for i in range(3)) >= 2 and diff(pool('U+kall'), pool('R4'))[2] < 0)
    c2 = [gain(famv(f'K+Z1@0.3', i), famv('R4', i))[2] < 5 for i in range(3)]  # sigma .30 is in the grid; .50 below
    junk = []
    for i, a in enumerate(A):
        s = np.array([score_reading(f, 'K', read_z1(f, 'K'), .50, np.random.default_rng([SEED, 1, 17, i, f.idx]), abs(f.e['K']))[0] for f in a.F]); junk.append(gain(a.vec(s), famv('R4', i))[2] < 5)
    c3 = {}
    for sd in (.04, .06, .08, .10):
        c3[sd] = []
        for i, a in enumerate(A):
            fire = []
            for t in range(50):
                dlt = np.random.default_rng([SEED, 3, i, t]).normal(0, sd, len(a.F)); eK = np.array([f.e['K'] for f in a.F])+dlt; R = a.rungs(eK, np.zeros(len(eK)))
                z = np.where(NR[i]['K+Z1'], np.abs(eK), SC[i][Z1]); dd = diff(a.vec(z), a.vec(R['R5s'])); fire.append(dd[2] < 0 and gain(a.vec(z), a.vec(R['R5s']))[0] >= 10)
            c3[sd].append(float(np.mean(fire)))
    lofo = [all(gain(np.mean([famv(arm, j) for j in range(3) if j != i], 0), np.mean([famv('R4', j) for j in range(3) if j != i], 0))[2] < 5 for arm in (Z1, B1)) for i in range(3)]
    rho0 = [[read_z1(f, 'K') for f in a.F] for a in A]; plac = []
    for i, a in enumerate(A):
        s_ = np.empty(len(a.F))
        for j, f in enumerate(a.F):
            o = [rho0[i][k][0] for k in range(len(a.F)) if a.pi[k] == a.pi[j] and k != j and rho0[i][k] is not None]; s_[j] = np.mean([abs(f.e['K']-r) for r in o]) if o else abs(f.e['K'])
        plac.append(a.vec(s_))
    placebo = np.mean(plac, 0); d_pl = diff(pool('K+Z1@0.0'), placebo)
    eq = 0.
    for i, a in enumerate(A):
        dl = np.random.default_rng([SEED, 3, 99, i]).normal(0, .10, len(a.F))
        for f, d in zip(a.F[:60], dl[:60]):
            s0, n0 = frame_scores(f, i); s1, _ = frame_scores(f.shifted(d), i)
            eq = max(eq, *(abs(s0[k]-s1[k]) for k, cl in ((Z1, 'K+Z1'), (B1, 'K+B1'), ('K+k9', None)) if cl is None or not n0[cl]))  # frames with a return only
    c4 = eq <= 1e-9
    print(f'\nC1 oracle: {"holds" if c1 else "FAILS"}; C2 junk (Z1, sigma .50) kills in every family: {junk} -> {"holds" if all(junk) else "FAILS"} (at sigma .30: {c2})')
    print('C3 (description) planted per-frame offsets, 50 plants: share where (i) fires per family ARKit / AV2 / ETH3D: '+'; '.join(f'sd {sd} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}' for sd, v in c3.items()))
    print(f'KILL with each family left out (pooled over the other two, K+Z1 and K+B1 upper ends < 5): {lofo}')
    print(f'per-frame control: K+Z1 (sigma 0) against the other-frame placebo: D {fg(d_pl, 4)} ln; per frame shown: {d_pl[2] < 0}')
    gb = []
    for i, a in enumerate(A):
        keep = ~NR[i]['K+B1']; gb.append((a.vec(SC[i][B1], keep), a.vec(SC[i]['R4'], keep)))
    print(f'K+B1 on frames with a return only: over R4 {fg(gain(np.mean([x for x, _ in gb], 0), np.mean([y for _, y in gb], 0)))}')
    for i, (_, nm) in enumerate(FAMS):
        o = [j for j in range(3) if j != i]; po = lambda arm: np.mean([famv(arm, j) for j in o], 0)
        print(f'without {nm}: (i) D {fg(diff(po(Z1), po("R5s")), 4)}; (ii) D {fg(diff(po(f"U+Z1@{PRIMARY}"), po("R4")), 4)}; K+Z1 over R4 {fg(gain(po(Z1), po("R4")))}; K+B1 over R4 {fg(gain(po(B1), po("R4")))}')
    print(f'C4 equivariance (60 frames per family): largest change {eq:.1e}: {"holds" if c4 else "FAILS"}')
    signs = ', '.join(f'{nm} {g:+.1f}' for (_, nm), g in zip(FAMS, fam_i))
    if not (c1 and c4): v = 'NO VERDICT (implementation control fails)'
    elif PASS: v = ('PASS, per frame' if d_pl[2] < 0 else 'PASS, per place only (the other-frame placebo does as well)') if all(junk) else 'not shown (PASS, but the junk control fails)'
    elif KILL: v = 'KILL, decisive' if all(lofo) else 'KILL, not decisive (it rests on one family)'
    else: v = 'between: beats the camera' if g_z[1] > 0 else 'inconclusive'
    v += f' (family gains of K+Z1 over R5*: {signs})'
    print(f'VERDICT S1 (Arm P, MoGe-2, Z1 at sigma {PRIMARY}): {v}')
    # description (R§8)
    print('\n== DESCRIPTION ==')
    for c, base in (('K', 'R5s'), ('K', 'R4'), ('U', 'R4'), ('U', 'R2')):
        star = [s for s in SIGMAS if pool(f'{c}+Z1@{s}')[0] < pool(base)[0]]
        print(f'{c}+Z1 over {base} by sigma: '+', '.join(f'{s} {gain(pool(f"{c}+Z1@{s}"), pool(base))[0]:+.1f}' for s in SIGMAS)+f'; sigma* {max(star) if star else "none"}')
    for arm in ('K+Z1echo', 'K+Z64', 'K+G576', 'K+G576stereo', 'K+B1jitter', 'K+Z1step0.05', 'K+Z1step0.1', 'K+Z1step0.2', 'U+Z64', 'U+G576'):
        print(f'{arm}: over R4 {fg(gain(pool(arm), pool("R4")))}, over R5* {fg(gain(pool(arm), pool("R5s")))}')
    for c in 'KU':
        print(f'Arm P random k ({c}, sigma 0): '+', '.join(f'k{k} {pool(f"{c}+k{k}")[0]:.4f}' for k in KS))
        for base in ('R4', 'R5s', 'R7'):
            ks = [k for k in KS if diff(pool(f'{c}+k{k}'), pool(base))[2] < 0]; print(f'    k* against {base}: {min(ks) if ks else "none up to 577"}')
    for i, (_, nm) in enumerate(FAMS):
        print(f'{nm}: K+Z1 over R4 {fg(gain(famv(Z1, i), famv("R4", i)))}, over R5* {fg(gain(famv(Z1, i), famv("R5s", i)))}; U+Z1 over R4 {fg(gain(famv(f"U+Z1@{PRIMARY}", i), famv("R4", i)))}; K+B1 over R4 {fg(gain(famv(B1, i), famv("R4", i)))}')
    a = A[2]; sub = np.array([f.sub for f in a.F])
    for s in ('ETH3D-indoor', 'ETH3D-outdoor'): print(f'  {s}: K+Z1 over R4 {fg(gain(a.vec(SC[2][Z1], sub == s), a.vec(SC[2]["R4"], sub == s)))}')
    print(f'other-frame placebo (Z1 of another frame of the same place, K): {placebo[0]:.4f}; K+Z1 sigma 0 {pool("K+Z1@0.0")[0]:.4f}; placebo over R4 {fg(gain(placebo, pool("R4")))}')
    half = lambda S: {s: ('dev', 'judge')[k % 2] for k, s in enumerate(sorted(set(S), key=lambda s: hashlib.sha256(f'r3explore:{s}'.encode()).hexdigest()))}
    def halves_of(a):
        out = {}
        for sb in sorted(set(f.sub for f in a.F)): out.update({(sb, p): h for p, h in half([f.place for f in a.F if f.sub == sb]).items()})
        return np.array([out[f.sub, f.place] for f in a.F])
    H = [halves_of(a) for a in A]
    best = None
    for w in np.arange(0, 1.0001, .05):
        sc = []
        for i, a in enumerate(A):
            dev = H[i] == 'dev'; eK = np.array([f.e['K'] for f in a.F]); cdev = lwmed(eK[dev], (1/a.n[a.pi]/a.P)[dev]); rho = [read_z1(f, 'K') for f in a.F]
            eta = np.random.default_rng([SEED, 1, 18, i]).normal(0, PRIMARY, (len(a.F), RD))
            sc.append(np.array([abs(eK[j]) if rho[j] is None else np.mean(np.abs(eK[j]-(w*(rho[j][0]-eta[j])+(1-w)*cdev))) for j in range(len(a.F))]))
        dv = np.mean([A[i].vec(sc[i], H[i] == 'dev')[0] for i in range(3)])
        if best is None or dv < best[0]: best = (dv, w, sc)
    jd = np.mean([A[i].vec(best[2][i], H[i] == 'judge') for i in range(3)], 0); jr = np.mean([A[i].vec(SC[i]['R4'], H[i] == 'judge') for i in range(3)], 0); jz = np.mean([A[i].vec(SC[i][Z1], H[i] == 'judge') for i in range(3)], 0)
    print(f'fusion R8f: w fitted on the dev half {best[1]:.2f}; judge half: R8f {jd[0]:.4f}, K+Z1 {jz[0]:.4f}, R4 {jr[0]:.4f}; R8f over R4 {fg(gain(jd, jr))}, over K+Z1 {fg(gain(jd, jz))}')
    # Arm W (R§7) with C5 and C6
    print('\n== ARM W (X22 whole photos, MoGe-2) ==')
    c5 = {}
    for k in (9, 17, 33, 65, 577):
        wv = []
        for i, a in enumerate(A):
            q = np.array([np.percentile(f.r['K'], (10, 25, 75, 90)) for f in a.F]); e = np.array([f.e['K'] for f in a.F]); wv.append(a.vec(w_score(q[:, 0], q[:, 1], e, q[:, 2], q[:, 3], k, 'fitted')))
        wp = np.mean(wv, 0)[0]; pp = pool(f'K+k{k}')[0]; c5[k] = abs(wp-pp)/pp <= .15; print(f'C5 k {k}: Arm W method on Arm P frames {wp:.4f}, Arm P draws {pp:.4f}: {"holds" if c5[k] else "fails"}')
    xs = X.sha(f'{X22}/records.jsonl.gz'); print(f'X22 records sha256 {xs}: {"as committed" if xs == X22_SHA else "DIFFERENT"}')
    D7, _ = X.read_npz(); Wh, _, _, _ = X.read_whole(X22, D7); C7 = X.prepare(Wh, X.SEVEN, lambda s: [Wh[x] for x in X.SEVEN if x != s])
    sc7 = lambda f: X.score([(Wh[s], f(s), None) for s in X.SEVEN])
    got = dict(R2=sc7(lambda s: np.abs(Wh[s].e['moge2', 'U']+CONST)), R4=sc7(lambda s: np.abs(Wh[s].e['moge2', 'K'])), R4c=sc7(lambda s: np.abs(Wh[s].e['moge2', 'K']+C7[s, 'moge2'][2])),
               R5s=sc7(lambda s: np.abs(Wh[s].e['moge2', 'K']+X.k_set(Wh[s], Wh[s].e['moge2', 'K']))), R7=sc7(lambda s: X.r7(Wh[s], Wh[s].e['moge2', 'K'])))
    c6 = xs == X22_SHA and all(abs(got[k][0]-v) <= 1e-4 for k, v in X18_WHOLE.items()); print('C6 X18 rungs on whole photos, seven sets: '+', '.join(f'{k} {got[k][0]:.4f} (X18 {v})' for k, v in X18_WHOLE.items())+f': {"holds" if c6 else "FAILS, no Arm W"}')
    if c6:
        rec = {}
        for l in gzip.open(f'{X22}/records.jsonl.gz', 'rt'):
            r = json.loads(l)
            if r['model'] == 'moge2' and r['frame'] == 'W' and r['cam'] in ('U', 'K') and r.get('q'):
                if dry: g = np.random.default_rng([98, len(rec)]); m = g.normal(0, .1); rec[r['set'], r['id'], r['cam']] = (m, sorted(m+g.normal(0, .08, 4)))
                else: rec[r['set'], r['id'], r['cam']] = (r['e'], r['q'])
        SIX = [s for s in X.SEVEN if s != 'DIODE']
        for c in 'KU':
            sk = {}
            for k in KS:
                for tails in ('fitted', 'collapsed'):
                    parts = []
                    for s in SIX:
                        E = np.array([rec[s, i, c][0] for i in Wh[s].ids]); Q = np.array([rec[s, i, c][1] for i in Wh[s].ids]); parts.append((Wh[s], w_score(Q[:, 0], Q[:, 1], E, Q[:, 2], Q[:, 3], k, tails), None))
                    sk[k, tails] = X.score(parts)
            base = {'R4': X.score([(Wh[s], np.abs(Wh[s].e['moge2', 'K']), None) for s in SIX]), 'R5s': X.score([(Wh[s], np.abs(Wh[s].e['moge2', 'K']+X.k_set(Wh[s], Wh[s].e['moge2', 'K'])), None) for s in SIX]),
                    'R7': X.score([(Wh[s], X.r7(Wh[s], Wh[s].e['moge2', 'K']), None) for s in SIX]), 'R2': X.score([(Wh[s], np.abs(Wh[s].e['moge2', 'U']+CONST), None) for s in SIX])}
            print(f'Arm W, camera {c}, six sets: rungs '+', '.join(f'{b} {v[0]:.4f}' for b, v in base.items()))
            print('  k: '+'; '.join((f'k{k} {sk[k, "fitted"][0]:.4f}' if c5.get(k, False) else '-' if k >= 9 else f'k{k} lower bound {sk[k, "collapsed"][0]:.4f}, fitted {sk[k, "fitted"][0]:.4f}') if k >= 9 else f'k{k} lower bound {sk[k, "collapsed"][0]:.4f}, fitted {sk[k, "fitted"][0]:.4f}' for k in KS))
            for b in ('R4', 'R5s', 'R7'):
                ks = [k for k in KS if k >= 9 and c5.get(k, False) and diff(sk[k, 'fitted'], base[b])[2] < 0]
                print(f'  k* against {b} (k >= 9 passing C5 only): {min(ks) if ks else "none"}')
    print(f'\nruntime {time.time() - t0:.0f} s; EXIT 0'); return 0


# ---------------------------------------------------------------- self test (made-up frames)
def fake(e0, n=4000, seed=0, spread=.05):
    g = np.random.default_rng(seed); hh, ww = 120, 160; cell = g.choice(hh*ww, n, replace=False); iy, ix = np.divmod(cell, ww)
    uv = np.c_[(ix+.5)/ww, (iy+.5)/hh]; z = np.exp(g.normal(1, .5, n))
    zz = {'truth_uvz': np.c_[uv, z].astype(np.float32), 'hw': np.array([480, 640]), 'K': np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]], np.float32)}
    for c, off in (('K', e0), ('U', e0+.1)):
        mm = np.exp(np.full((hh, ww), 1.)); mm[iy, ix] = z*np.exp(off+g.normal(0, spread, n)); zz[f'moge2_{c}'] = mm.astype(np.float32)
    return zz


def selftest():
    print('selftest: made-up frames only')
    F = Frame(fake(.10), 'p0', 'fam', 'f0', 0); S, _ = frame_scores(F, 0)
    assert S['R_Koracle'] == 0, 'oracle'
    assert abs(F.e['K']-.10) < .01, ('e', F.e['K'])
    G = F.shifted(.2); T, _ = frame_scores(G, 0); assert max(abs(S[k]-T[k]) for k in (f'K+Z1@{PRIMARY}', f'K+B1@{PRIMARY}', 'K+k9', 'K+G576')) <= 1e-9, 'equivariance'
    frames = [Frame(fake(.15, seed=s, spread=0.), f'p{s // 3}', 'fam', f'f{s}', s) for s in range(9)]; a = Fam(frames, 0)
    R = a.rungs(np.array([f.e['K'] for f in frames]), np.array([f.e['U'] for f in frames])); assert np.abs(R['R5s']).max() < 1e-4, 'R5* removes a per-family offset'
    g = np.random.default_rng(3); r = g.standard_t(5, (300, 20001))*.05+g.normal(0, .03, (300, 1))
    q = np.percentile(r, (10, 25, 50, 75, 90), axis=1); e = q[2]
    for k in (9, 33, 65):
        mc = np.mean([np.mean(np.abs(e-np.median(r[:, g.integers(0, 20001, k)], 1))) for _ in range(400)]); ws = w_score(q[0], q[1], e, q[3], q[4], k, 'fitted').mean()
        print(f'  Arm W method against direct sampling, k {k}: {ws:.5f} vs {mc:.5f} ({100*(ws-mc)/mc:+.1f}%)'); assert abs(ws-mc)/mc < .10, ('Arm W quantile method against direct sampling', k, ws, mc)
    print('selftest: all checks hold'); return 0


def main(argc: int, *argv: str) -> int:
    if argc < 2 or argv[1] not in ('selftest', 'dryrun', 'run'): print(__doc__); return 2
    return selftest() if argv[1] == 'selftest' else run(argv[1] == 'dryrun')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
