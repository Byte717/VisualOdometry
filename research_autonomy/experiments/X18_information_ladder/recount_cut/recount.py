"""X18 independent recount on P_cut, written from RULES.md (version 3, sha256 8e2940af...) and the raw files only.
Not the builder's program; it has not been seen. Reads the npz, the X6 place file and the Gate 1 records; writes only to standard output.
usage: ~/.venvs/orin/bin/python -I -B /private/tmp/x18_recount/recount.py > /private/tmp/x18_recount/out_recount.txt
"""
import collections
import gzip
import hashlib
import itertools
import json
import math
import re
import subprocess
import time

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = ROOT + '/research_autonomy'
NPZ = RA + '/results/dimed_errors/errors_44runs.npz'
X6 = RA + '/experiments/X6_claim1/odds_exposed_errors.json.gz'
G1 = RA + '/experiments/R2/gate1_records/{}.jsonl.gz'
RULES = RA + '/experiments/X18_information_ladder/RULES.md'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LATER = ['ZEDD', 'RELLIS-3D', 'FIORD']
TEN = SEVEN + LATER
J = {s: i for i, s in enumerate(TEN)}
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
CONST = .0407
ND, NL = 10000, 2000
BSEED, GSEED = 20261223, 20261224
TAG = '[E, P_cut]'
DRY = False


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ---------------------------------------------------------------- counting (R§3)
_W = {}


def W(j, P):
    """(1 + 10000) x P place weights; first row the data. Fresh draws for every P (kept subsets too)."""
    if (j, P) not in _W:
        _W[j, P] = np.vstack([np.ones(P), np.random.default_rng([BSEED, j]).multinomial(P, [1 / P] * P, size=ND)])
    return _W[j, P]


def draws(j, pm):
    """Score draws of one set from its place means (sorted label order)."""
    pm = np.asarray(pm, float); P = len(pm); return W(j, P) @ pm / P


def ci(x): return float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def gain(a, b):
    g = 100 * (1 - a / b); lo, hi = ci(g); return float(g[0]), lo, hi


def drop(a, b):
    d = b - a; lo, hi = ci(d); return float(d[0]), lo, hi


def wmed(x, w):
    """Lower weighted median with the 1e-12 tolerance (R§3)."""
    x = np.asarray(x, float); w = np.asarray(w, float); o = np.argsort(x, kind='stable'); q = np.cumsum(w[o])
    return float(x[o][int(np.searchsorted(q, q[-1] / 2 * (1 - 1e-12)))])


def fg(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'
def fv(x, n=4): lo, hi = ci(x); return f'{x[0]:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]'


# ---------------------------------------------------------------- sets
class Set:
    def __init__(self, name, j, labels, U, K, groups=None, rows=None):
        self.name, self.j = name, j
        self.lab, self.pidx = np.unique(np.asarray(labels).astype(str), return_inverse=True)  # sorted as strings
        self.P = len(self.lab); self.cnt = np.bincount(self.pidx, minlength=self.P)
        self.order = np.argsort(self.pidx, kind='stable'); self.start = np.r_[0, np.cumsum(self.cnt)[:-1]]
        self.members = [self.order[self.start[p]:self.start[p] + self.cnt[p]] for p in range(self.P)]
        self.U, self.K = U, K; self.rows = rows
        if groups is None: self.grp = np.arange(self.P)
        else:
            g = {}
            for lab, gg in zip(np.asarray(labels).astype(str), groups): assert g.setdefault(lab, gg) == gg
            gl = [g[l] for l in self.lab]; _, self.grp = np.unique(gl, return_inverse=True)
        self.w = 1 / self.cnt[self.pidx] / self.P  # places equal, set total 1

    def pm(self, v): return np.bincount(self.pidx, v, self.P) / self.cnt
    def d(self, v): return draws(self.j, self.pm(v))
    def var1(self, e): m = self.pm(e).mean(); return float(self.pm((e - m) ** 2).mean())

    def kself(self, e): return wmed(-e, self.w)

    def r7(self, e):
        out = np.empty(len(e))
        for p, mem in enumerate(self.members): k = wmed(-e[mem], np.ones(len(mem))); out[mem] = np.abs(e[mem] + k)
        return out


def kpool(sets, cam, model, extra=None):
    """Weighted median of -e over the given sets (places equal, sets equal)."""
    x = np.concatenate([-getattr(s, cam)[model] for s in sets]); w = np.concatenate([s.w for s in sets]); return wmed(x, w)


def s2pool(sets, model): return float(np.mean([s.var1(s.K[model]) for s in sets]))


# ---------------------------------------------------------------- R5 (R§4.6)
def label_draws(s):
    """For every scored place: (Q, photo indices NL x min(10, Q)); generator [20261224, 1, j, p]; first n places of one random order."""
    out = []
    for p in range(s.P):
        elig = np.flatnonzero(s.grp != s.grp[p]); Q = len(elig); r = np.random.default_rng([GSEED, 1, s.j, p])
        order = np.argsort(r.random((NL, Q)), axis=1)[:, :min(10, Q)]; plc = elig[order]
        ph = np.floor(r.random(plc.shape) * s.cnt[plc]).astype(int); ph = np.minimum(ph, s.cnt[plc] - 1)
        idx = s.order[s.start[plc] + ph]
        assert all(s.pidx[idx[d, i]] == plc[d, i] for d in (0, NL - 1) for i in range(plc.shape[1]))
        assert not np.isin(s.grp[s.pidx[idx]], [s.grp[p]]).any()
        for d in (0, 1, NL - 1): assert len(set(plc[d])) == plc.shape[1]
        out.append((Q, idx))
    return out


def r5(s, L, e, n, c0, s2, half=None):
    """Per-photo expected |e - c| over label draws; returns photo vectors (shrunk, raw) and per-place mean shrink weight, or None if the set drops."""
    if any(Q < n for Q, _ in L): return None
    vs, vr, wm = np.empty(len(e)), np.empty(len(e)), np.empty(s.P)
    for p, (Q, idx) in enumerate(L):
        ii = idx if half is None else idx[half]
        Y = e[ii[:, :n]].mean(1); dY = Y - c0
        with np.errstate(divide='ignore', invalid='ignore'): w = np.where(dY == 0, 0., np.maximum(0., 1 - s2 / (n * dY ** 2)))
        cs = c0 + w * dY; mem = s.members[p]; ei = e[mem]
        vs[mem] = np.abs(ei[:, None] - cs[None, :]).mean(1); vr[mem] = np.abs(ei[:, None] - Y[None, :]).mean(1); wm[p] = w.mean()
    return vs, vr, wm


# ---------------------------------------------------------------- reading
def read():
    z = np.load(NPZ); E = z['E'] if not DRY else np.random.default_rng(7).normal(-.02, .15, z['E'].shape); runs = [str(r) for r in z['runs']]; ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str)
    assert sha(NPZ).startswith('3a4c1fb53e95c176')
    cols = MODELS + [m + '_withK' for m in MODELS]; ci_ = [runs.index(c) for c in cols]
    ok = np.isfinite(E[:, ci_]).all(1); print(f'photos without a finite value in one of the ten columns: {(~ok).sum()} (all 44 runs finite: {np.isfinite(E).all()})')
    assert ok.all()
    assert not any(f.split('/')[0] in ('delivery_area', 'pipes', 'terrace') for f in fn[ds == 'ETH3D'])
    place = np.array([str(int(re.findall(r'\d+', f)[-1]) // 8) if s == 'NYUv2' else str(int(f.split('/')[1]) // 80) if s == 'DDAD' else p for s, f, p in zip(ds, fn, pl)])
    x6 = json.load(gzip.open(X6, 'rt')); xm = x6['models']; sets = {}
    for s in SEVEN:
        k = np.flatnonzero(ds == s)
        # same partition as Table 4's place file
        a, b = place[k], np.array(x6['sets'][s]['place'])
        assert len(a) == len(b); m1, m2 = {}, {}
        for u, v in zip(a, b): assert m1.setdefault(u, v) == v and m2.setdefault(v, u) == u
        for mi, m in enumerate(xm): assert DRY or np.max(np.abs(np.array(x6['sets'][s]['e'][mi]) - E[k, runs.index(m)])) <= 5e-7, (s, m)
        U = {m: E[k, runs.index(m)] for m in MODELS}; K = {m: E[k, runs.index(m + '_withK')] for m in MODELS}
        groups = [p.rsplit('/', 1)[0] for p in pl[k]] if s == 'DIODE' else None
        if s == 'DIODE': assert all(re.search(r'scene_\d+$', g) for g in groups)
        sets[s] = Set(s, J[s], place[k], U, K, groups, rows=k)
        if s == 'KITTI': sets[s].fn = fn[k]; sets[s].drive = pl[k]
    print('places: ' + ', '.join(f'{s} {sets[s].P}' for s in SEVEN) + f'; DIODE scenes {sets["DIODE"].grp.max() + 1}; partition = X6 place file, X6 U errors = npz to 5e-7 (five models): yes')
    assert [sets[s].P for s in SEVEN] == [157, 28, 10, 100, 50, 20, 7]
    return sets


def read_later(fname, name):
    d = collections.defaultdict(dict); sc = {}
    for r in map(json.loads, gzip.open(G1.format(fname), 'rt')):
        m, a = r['arm'].rsplit('/', 1)
        if m in MODELS and a in ('U', 'K') and r['e_med'] is not None and np.isfinite(r['e_med']):
            d[r['id']][(m, a)] = r['e_med']; assert sc.setdefault(r['id'], r['scene']) == r['scene']
    ids = sorted(i for i, v in d.items() if len(v) == 10)
    if DRY: rr = np.random.default_rng(len(ids)); d = {i: {kk: rr.normal(-.05, .2) for kk in d[i]} for i in ids}
    U = {m: np.array([d[i][m, 'U'] for i in ids]) for m in MODELS}; K = {m: np.array([d[i][m, 'K'] for i in ids]) for m in MODELS}
    s = Set(name, J[name], [sc[i] for i in ids], U, K); print(f'{fname}: {len(ids)} photos with all ten values (of {len(d)}), {s.P} places'); return s


# ---------------------------------------------------------------- KITTI anchors (R§4.8)
def kitti_struct(s):
    fr = np.array([int(f.split('/')[-1]) for f in s.fn]); assert all('/image_02/' in f for f in s.fn)
    keys = list(zip(s.drive, fr)); assert keys == sorted(keys)
    assert (s.lab[s.pidx] == s.drive).all()
    s.fr = fr; s.day = np.array([d[:10] for d in s.lab]); return s


def anchors_same(s, g, n):
    """Kept drives (indices) and the anchor rows per photo of kept drives."""
    rows = {}; kept = []
    for p, mem in enumerate(s.members):
        el = {i: mem[np.abs(s.fr[mem] - s.fr[i]) >= g] for i in mem}
        if min(len(v) for v in el.values()) < n: continue
        kept.append(p)
        for i, e in el.items():
            m = len(e)
            if math.comb(m, n) <= 5000: A = np.array(list(itertools.combinations(e, n)))
            else:
                r = np.random.default_rng([GSEED, 2, g, n, int(i)]); A = e[np.argsort(r.random((NL, m)), axis=1)[:, :n]]
            rows[int(i)] = A
    return np.array(kept), rows


def anchors_nearest(s, g, n=3):
    rows = {}
    for p, mem in enumerate(s.members):
        for i in mem:
            e = mem[np.abs(s.fr[mem] - s.fr[i]) >= g]
            if len(e) < n: continue
            o = sorted(e, key=lambda j: (abs(int(s.fr[j]) - int(s.fr[i])), int(s.fr[j]))); rows[int(i)] = np.array([o[:n]])
    return rows


def anchors_far(s, key, mode):
    """mode 'otherday': 3 distinct drives of the other day group; 'placebo': 3 distinct other drives of the same day group; one uniform frame each."""
    rows = {}; is926 = s.day == '2011_09_26'
    for p, mem in enumerate(s.members):
        if mode == 'otherday': pool = np.flatnonzero(~is926) if is926[p] else np.flatnonzero(is926)
        else: pool = np.flatnonzero(is926 & (np.arange(s.P) != p)) if is926[p] else np.flatnonzero(~is926 & (np.arange(s.P) != p))
        assert len(pool) == ({True: 7, False: 21}[bool(is926[p])] if mode == 'otherday' else {True: 20, False: 6}[bool(is926[p])])
        for i in mem:
            r = np.random.default_rng([GSEED, key, int(i)]); dr = pool[np.argsort(r.random((NL, len(pool))), axis=1)[:, :3]]
            ph = np.minimum(np.floor(r.random(dr.shape) * s.cnt[dr]).astype(int), s.cnt[dr] - 1); rows[int(i)] = s.order[s.start[dr] + ph]
            assert not (s.pidx[rows[int(i)]] == p).any()
    return rows


def flat(rows):
    ii = sorted(rows); own = np.concatenate([np.full(len(rows[i]), i) for i in ii]); big = np.vstack([rows[i] for i in ii]); return own, big


def anchor_score(e, fl, N):
    own, big = fl; c = e[big].mean(1); v = np.abs(e[own] - c); n = np.bincount(own, minlength=N)
    with np.errstate(invalid='ignore', divide='ignore'): return np.bincount(own, v, N) / n


def lodo_k(s, e):
    return np.array([wmed(-e[s.pidx != p], (1 / s.cnt[s.pidx] / (s.P - 1))[s.pidx != p]) for p in range(s.P)])


def kdraws(s, kept, v):
    """Score draws over kept drives (sorted label order), fresh W with P'."""
    pm = s.pm(np.nan_to_num(v))[kept]; return draws(s.j, pm)


# ---------------------------------------------------------------- main
def main(argc: int, *argv: str) -> int:
    global DRY
    DRY = 'dryrun' in argv
    if DRY: print('DRY RUN: every error replaced by made-up numbers')
    t0 = time.time(); cpu0 = time.process_time()
    print('X18 independent recount, P_cut. Every number below is', TAG)
    print('RULES.md sha256', sha(RULES))
    try: print('git HEAD', subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip())
    except Exception as x: print('git HEAD unknown', x)
    for p in [NPZ, X6] + [G1.format(f) for f in ('zedd', 'rellis', 'fiord', 'rellis_nocomp')]: print('sha256', sha(p), p.replace(ROOT + '/', ''))
    S = read(); A = np.abs

    # ---------------- Gate L (R§5.1)
    m = 'moge2'
    pe = np.mean([A(S[s].U[m]).mean() for s in SEVEN]); pp = np.mean([S[s].pm(A(S[s].U[m])).mean() for s in SEVEN])
    gU = gain(np.mean([S[s].d(A(S[s].U[m] + CONST)) for s in SEVEN], 0), np.mean([S[s].d(A(S[s].U[m])) for s in SEVEN], 0))
    gK = gain(np.mean([S[s].d(A(S[s].K[m] + CONST)) for s in SEVEN], 0), np.mean([S[s].d(A(S[s].K[m])) for s in SEVEN], 0))
    okL = abs(pe - .146) <= .001 and abs(pp - .141) <= .001 and abs(gU[0] - 7.9) <= .1 and abs(gK[0] + 15.3) <= .1
    print(f'\nA. GATE L {TAG}: MoGe-2 U photos equal {pe:.4f} (.146); places equal {pp:.4f} (.141); +.0407 over MoGe-2, U {fg(gU, 2)} (7.9); K {fg(gK, 2)} (-15.3): {"holds" if okL else "FAILS"}')
    if not okL and not DRY: return 1

    # ---------------- constants and pools
    kLU = {(s, m): kpool([S[q] for q in SEVEN if q != s], 'U', m) for s in SEVEN for m in MODELS}
    kLK = {(s, m): kpool([S[q] for q in SEVEN if q != s], 'K', m) for s in SEVEN for m in MODELS}
    s2 = {(s, m): s2pool([S[q] for q in SEVEN if q != s], m) for s in SEVEN for m in MODELS}
    print(f'\nB. R4c-LOSO constant k (true camera), moge2, {TAG}: ' + '; '.join(f'{s} {kLK[s, "moge2"]:+.5f}' for s in SEVEN))
    print('   pooled s2 (moge2, K): ' + '; '.join(f'{s} {s2[s, "moge2"]:.5f}' for s in SEVEN) + '; own s2: ' + '; '.join(f'{s} {S[s].var1(S[s].K["moge2"]):.5f}' for s in SEVEN))
    print('   own constant k_s (R5*), moge2 K: ' + '; '.join(f'{s} {S[s].kself(S[s].K["moge2"]):+.5f}' for s in SEVEN))
    print('   R2 constants of the other models (U, LOSO): ' + '; '.join(f'{m} ' + ','.join(f'{kLU[s, m]:+.4f}' for s in SEVEN) for m in MODELS[1:]))

    # ---------------- label draws (shared by every model, n, estimate)
    L = {s: label_draws(S[s]) for s in SEVEN}
    print(f'   label draws built ({time.time() - t0:.1f} s); places outside the group, min: ' + ', '.join(f'{s} {min(q for q, _ in L[s])}' for s in SEVEN))

    def rungs(m):
        R = {}
        for s in SEVEN:
            x = S[s]; eU, eK = x.U[m], x.K[m]
            R[s, 'R1'] = A(eU); R[s, 'R2'] = A(eU + (CONST if m == 'moge2' else kLU[s, m])); R[s, 'R4'] = A(eK); R[s, 'R4c'] = A(eK + kLK[s, m])
            R[s, 'R5*'] = A(eK + x.kself(eK)); R[s, 'R7'] = x.r7(eK)
            for n in (1, 3, 5, 10):
                o = r5(x, L[s], eK, n, -kLK[s, m], s2[s, m])
                if o is not None: R[s, f'R5s{n}'], R[s, f'R5r{n}'], R[s, f'w{n}'] = o
        return R

    def agg(R, key, sets): return np.mean([S[s].d(R[s, key]) for s in sets], 0)

    RM = {m: rungs(m) for m in MODELS}; print(f'   rungs computed ({time.time() - t0:.1f} s)')

    # ---------------- Test B (R§5.4)
    R = RM['moge2']; ag = lambda k, sets=SEVEN: agg(R, k, sets)
    print(f'\nE. TEST B, moge2_withK, n = 5, seven sets {TAG}')
    for k in ('R4', 'R4c', 'R5s5', 'R5r5', 'R5*'): print(f'   mean |e| {k}: {fv(ag(k))}')
    G = {(a, b): gain(ag(a), ag(b)) for a in ('R5s5', 'R5r5') for b in ('R4', 'R4c')}
    for (a, b), q in G.items(): print(f'   {a} over {b}: {fg(q)}')
    better = 'R4' if ag('R4')[0] < ag('R4c')[0] else 'R4c'; print(f'   better baseline: {better} (R4 {ag("R4")[0]:.5f}, R4c {ag("R4c")[0]:.5f})')
    LO = {(a, b): {s: float(100 * (1 - np.mean([S[q].pm(R[q, a]).mean() for q in SEVEN if q != s]) / np.mean([S[q].pm(R[q, b]).mean() for q in SEVEN if q != s]))) for s in SEVEN} for a in ('R5s5', 'R5r5') for b in ('R4', 'R4c')}
    for (a, b), v in LO.items(): print(f'   leave-one-set-out point gains {a} over {b}: ' + '; '.join(f'-{s} {g:.1f}' for s, g in v.items()))
    lo_lo = min(LO['R5s5', 'R4'], key=LO['R5s5', 'R4'].get); lo_hi = max(LO['R5s5', 'R4'], key=LO['R5s5', 'R4'].get)
    for w, s0 in (('lowers', lo_lo), ('raises', lo_hi)):
        q = gain(ag('R5s5', [s for s in SEVEN if s != s0]), ag('R4', [s for s in SEVEN if s != s0])); print(f'   without the set whose removal {w} the gain most ({s0}): R5s5 over R4 {fg(q)}')
    for s in SEVEN:
        q = gain(S[s].d(R[s, 'R5s5']), S[s].d(R[s, 'R4'])); qc = gain(S[s].d(R[s, 'R5s5']), S[s].d(R[s, 'R4c'])); qr = gain(S[s].d(R[s, 'R5r5']), S[s].d(R[s, 'R4']))
        print(f'   {s} alone: R5s5 over R4 {fg(q)}; mean shrink weight {R[s, "w5"].mean():.3f}; (R5s5 over R4c {fg(qc)}; R5r5 over R4 {fg(qr)}; R4 {S[s].pm(R[s, "R4"]).mean():.4f}, R4c {S[s].pm(R[s, "R4c"]).mean():.4f}, R5s5 {S[s].pm(R[s, "R5s5"]).mean():.4f}, R5* {S[s].pm(R[s, "R5*"]).mean():.4f}, R7 {S[s].pm(R[s, "R7"]).mean():.4f})')
    for nm, sets in (('without DDAD and iBims-1', [s for s in SEVEN if s not in ('DDAD', 'iBims-1')]), ('without HAMMER', [s for s in SEVEN if s != 'HAMMER'])):
        print(f'   {nm}: R5s5 over R4 {fg(gain(ag("R5s5", sets), ag("R4", sets)))}; over R4c {fg(gain(ag("R5s5", sets), ag("R4c", sets)))}; R5r5 over R4 {fg(gain(ag("R5r5", sets), ag("R4", sets)))}')
    # DIODE with its 6 scenes as places (photos equal within a scene), per-photo values unchanged, fresh W(5, 6)
    xD = S['DIODE']; sc = xD.grp[xD.pidx]; nsc = sc.max() + 1; csc = np.bincount(sc, minlength=nsc)
    dd = lambda v: draws(xD.j, np.bincount(sc, v, nsc) / csc)
    agD = lambda k: np.mean([dd(R['DIODE', k]) if s == 'DIODE' else S[s].d(R[s, k]) for s in SEVEN], 0)
    print(f'   DIODE with scenes as places: R5s5 over R4 {fg(gain(agD("R5s5"), agD("R4")))}; over R4c {fg(gain(agD("R5s5"), agD("R4c")))}; R5r5 over R4 {fg(gain(agD("R5r5"), agD("R4")))}; R4 {agD("R4")[0]:.4f}, R5s5 {agD("R5s5")[0]:.4f}')
    for h, sl in (('first', slice(0, NL // 2)), ('second', slice(NL // 2, NL))):
        Rh = {s: r5(S[s], L[s], S[s].K['moge2'], 5, -kLK[s, 'moge2'], s2[s, 'moge2'], half=sl)[0] for s in SEVEN}
        print(f'   primary on the {h} half of the label draws: R5s5 over R4 {fg(gain(np.mean([S[s].d(Rh[s]) for s in SEVEN], 0), ag("R4")))}')

    # controls (R§5.4.3): centred with own R5* constant, plant d, c0, s2 and label draws of the main run
    def planted(d, centred, sets):
        out = {}
        for s in sets:
            x = S[s]; e = x.K['moge2'] + (x.kself(x.K['moge2']) if centred else 0) + d
            vs, vr, _ = r5(x, L[s], e, 5, -kLK[s, 'moge2'], s2[s, 'moge2'])
            out[s] = dict(R4=A(e), R5s=vs, R5r=vr, Rst=A(e + x.kself(e)))
        return out

    def share(o, sets, k):
        a = lambda key: np.mean([S[s].pm(o[s][key]).mean() for s in sets])
        return (a('R4') - a(k)) / (a('R4') - a('Rst'))

    def g0(o, sets, k='R5s'): return gain(np.mean([S[s].d(o[s][k]) for s in sets], 0), np.mean([S[s].d(o[s]['R4']) for s in sets], 0))
    pc = planted(-.080, True, SEVEN); nc = planted(0., True, SEVEN)
    pos = dict(s7=share(pc, SEVEN, 'R5s'), r7=share(pc, SEVEN, 'R5r'), sK=share(pc, ['KITTI'], 'R5s'), rK=share(pc, ['KITTI'], 'R5r'))
    leak7, leakK = g0(nc, SEVEN), g0(nc, ['KITTI'])
    print(f'   positive control (centred, -.080): recovered share, seven sets shrunk {pos["s7"]:.3f}, raw {pos["r7"]:.3f}; KITTI alone shrunk {pos["sK"]:.3f}, raw {pos["rK"]:.3f}: {"holds" if pos["s7"] >= .70 else "FAILS"} (>= .70)')
    print(f'   leakage check (centred, plant 0): R5s5 over R4 seven sets {fg(leak7, 2)}, KITTI alone {fg(leakK, 2)}: {"holds" if leak7[0] <= .5 else "FAILS"} (<= +0.5)')
    lpc = planted(-.080, False, ['KITTI']); lnc = planted(0., False, ['KITTI'])
    lit_rec = share(lpc, ['KITTI'], 'R5s'); lit_g0 = g0(lnc, ['KITTI'])
    lit_ok = lit_rec >= .70 and lit_g0[0] <= .5
    print(f'   brief\'s literal KITTI controls (uncentred): recovery at -.080 {lit_rec:.3f} (raw {share(lpc, ["KITTI"], "R5r"):.3f}); gain at 0 {fg(lit_g0, 2)}: {"hold" if lit_ok else "FAIL"}')
    # verdicts
    gs = G['R5s5', 'R4']
    brief = 'PASS' if gs[0] >= 10 and gs[1] > 0 else 'KILL' if gs[2] < 5 else 'not shown'
    lit = brief if lit_ok else 'NO VERDICT'
    gc = G['R5s5', 'R4c']; r4c_pass = gc[0] >= 10 and gc[1] > 0
    loso_ok = all(v >= 10 for v in LO['R5s5', 'R4'].values()) and all(v >= 10 for v in LO['R5s5', 'R4c'].values())
    leak_ok = leak7[0] <= .5; pos_ok = pos['s7'] >= .70
    kill_cond = G['R5s5', better][2] < 5 and G['R5r5', better][2] < 5 and all(v < 5 for v in LO['R5s5', better].values()) and all(v < 5 for v in LO['R5r5', better].values())
    if brief == 'PASS' and r4c_pass and loso_ok and leak_ok: q = 'PASS'
    elif brief == 'KILL' and kill_cond and pos_ok: q = 'KILL, decisive'
    else:
        why = []
        if brief == 'PASS':
            if not r4c_pass: why.append('over R4c it does not pass')
            if not loso_ok: why.append(f'one set carries it ({lo_lo})')
            if not leak_ok: why.append('leakage check fails')
        elif kill_cond and brief != 'KILL': why.append('labels add nothing beyond a constant from other sets')
        elif brief == 'KILL' and kill_cond and not pos_ok: why.append('positive control fails')
        elif brief == 'KILL': why.append('a KILL leans on one set, one estimator or one baseline')
        else: why.append('brief\'s mark not shown')
        q = 'not shown (' + '; '.join(why) + ')'
    print(f'   VERDICT B (i) brief\'s marks: {brief}; (ii) literal: {lit}; (iii) qualified: {q}')
    print(f'      (kill conditions over {better}: shrunk hi {G["R5s5", better][2]:.1f}, raw hi {G["R5r5", better][2]:.1f}, max LOSO shrunk {max(LO["R5s5", better].values()):.1f}, raw {max(LO["R5r5", better].values()):.1f}; R4c pass {r4c_pass}; LOSO >= 10 {loso_ok})')

    # ---------------- F. description: ladder
    print(f'\nF. LADDER, moge2, seven sets {TAG}')
    for k in ('R1', 'R2', 'R4', 'R4c', 'R5*', 'R7'): print(f'   {k}: {fv(ag(k))}')
    print(f'   R2 over R1 {fg(gain(ag("R2"), ag("R1")))}; R4 over R2 {fg(gain(ag("R4"), ag("R2")))}; R4c over R4 {fg(gain(ag("R4c"), ag("R4")))}; R5* over R4 {fg(gain(ag("R5*"), ag("R4")))}; R7 over R4 {fg(gain(ag("R7"), ag("R4")))}')
    FIVE10 = [s for s in SEVEN if (s, 'R5s10') in R]
    for n in (1, 3, 5):
        print(f'   R5({n}) seven sets: shrunk over R4 {fg(gain(ag(f"R5s{n}"), ag("R4")))}, over R4c {fg(gain(ag(f"R5s{n}"), ag("R4c")))}; raw over R4 {fg(gain(ag(f"R5r{n}"), ag("R4")))}, over R4c {fg(gain(ag(f"R5r{n}"), ag("R4c")))}; mean |e| shrunk {ag(f"R5s{n}")[0]:.4f}')
    print(f'   sets that give 10 labels: {FIVE10}')
    for n in (1, 3, 5, 10):
        print(f'   R5({n}) on those five: shrunk over R4 {fg(gain(ag(f"R5s{n}", FIVE10), ag("R4", FIVE10)))}; raw over R4 {fg(gain(ag(f"R5r{n}", FIVE10), ag("R4", FIVE10)))}; over R4c shrunk {fg(gain(ag(f"R5s{n}", FIVE10), ag("R4c", FIVE10)))}')
    for m in MODELS[1:]:
        Rm = RM[m]; a = lambda k: agg(Rm, k, SEVEN)
        print(f'   {m}: R4 {a("R4")[0]:.4f}, R4c {a("R4c")[0]:.4f}, R5s5 {a("R5s5")[0]:.4f}; R5(5, shrunk) over R4 {fg(gain(a("R5s5"), a("R4")))}, over R4c {fg(gain(a("R5s5"), a("R4c")))}; raw over R4 {fg(gain(a("R5r5"), a("R4")))}, over R4c {fg(gain(a("R5r5"), a("R4c")))}; R4 over R2 {fg(gain(a("R4"), a("R2")))}')

    # later sets (R§2.2)
    LS = {'ZEDD': read_later('zedd', 'ZEDD'), 'RELLIS-3D': read_later('rellis', 'RELLIS-3D'), 'FIORD': read_later('fiord', 'FIORD')}
    LSn = dict(LS); LSn['RELLIS-3D'] = read_later('rellis_nocomp', 'RELLIS-3D')
    for nm, ls in (('Gate 1 records', LS), ('with rellis_nocomp', LSn)):
        allS = {**{s: S[s] for s in SEVEN}, **ls}; out = {}
        for s in LATER:
            pool = [allS[q] for q in TEN if q != s]; x = ls[s]
            for m in MODELS:
                k = kpool(pool, 'K', m); v2 = s2pool(pool, m); Lx = label_draws(x) if m == 'moge2' else Lx
                out[s, m, 'R4'] = A(x.K[m]); out[s, m, 'R4c'] = A(x.K[m] + k); out[s, m, 'k'] = k
                for n in (1, 3, 5, 10):
                    o = r5(x, Lx, x.K[m], n, -k, v2)
                    if o is not None: out[s, m, f'R5s{n}'], out[s, m, f'R5r{n}'], _ = o
        print(f'   later sets, {nm}: moge2 R4c constants ' + ', '.join(f'{s} {out[s, "moge2", "k"]:+.4f}' for s in LATER))
        for n in (1, 3, 5, 10):
            for lab, sets in (('three', LATER), ('without RELLIS-3D', ['ZEDD', 'FIORD'])):
                ss = [s for s in sets if (s, 'moge2', f'R5s{n}') in out]
                if not ss: continue
                a = lambda k, m='moge2': np.mean([ls[s].d(out[s, m, k]) for s in ss], 0)
                print(f'     n = {n}, {lab} -> {ss}: moge2 R5s over R4 {fg(gain(a(f"R5s{n}"), a("R4")))}; over R4c {fg(gain(a(f"R5s{n}"), a("R4c")))}; raw over R4 {fg(gain(a(f"R5r{n}"), a("R4")))}' + (''.join(f'; {m} shrunk over R4 {fg(gain(a(f"R5s{n}", m), a("R4", m)))}' for m in MODELS[1:]) if n == 5 and lab == 'three' else ''))
        for s in LATER:
            if (s, 'moge2', 'R5s5') in out: print(f'     {s} alone n = 5: moge2 R5s over R4 {fg(gain(ls[s].d(out[s, "moge2", "R5s5"]), ls[s].d(out[s, "moge2", "R4"])))}')

    # ---------------- Test A (R§5.3)
    k = kitti_struct(S['KITTI']); N = len(k.fr)
    print(f'\nG. KITTI LADDER, moge2_withK {TAG}')
    AS = {}
    for g in (100, 30):
        for n in (1, 3, 10):
            kept, rows = anchors_same(k, g, n); AS[g, n] = (kept, flat(rows))
            v = anchor_score(k.K['moge2'], AS[g, n][1], N)
            dropped = [k.lab[p] for p in range(k.P) if p not in set(kept)]
            print(f'   g = {g}, n = {n}: kept {len(kept)} drives ({int(k.cnt[kept].sum())} photos); R6 mean |e| {fv(kdraws(k, kept, v))}; R4 on these {kdraws(k, kept, A(k.K["moge2"]))[0]:.4f}; dropped: {", ".join(dropped)}')
    print(f'   R6 rows drawn (n = 10, g = 100): photos with comb > 5000: {sum(1 for i in range(N) if (k.pidx[i] in set(AS[100, 10][0])) and math.comb(int((np.abs(k.fr[k.members[k.pidx[i]]] - k.fr[i]) >= 100).sum()), 10) > 5000)}')
    kept, F3 = AS[100, 3]; keptset = set(kept.tolist()); P19 = len(kept)
    NEAR = flat(anchors_nearest(k, 100)); OD = flat(anchors_far(k, 3, 'otherday')); PB = flat(anchors_far(k, 5, 'placebo'))
    print(f'   anchors built ({time.time() - t0:.1f} s)')
    d926 = [p for p in kept if k.day[p] == '2011_09_26']; doth = [p for p in kept if k.day[p] != '2011_09_26']
    runs = ['moge2', 'unidepth_v2', 'unik3d']; RES = {}
    print(f'\nC. TEST A, drives kept for R6(3) at g = 100: {P19} ({len(d926)} of 2011_09_26, {len(doth)} of other days) {TAG}')
    for m in runs:
        e = k.K[m]; kd = lodo_k(k, e); vL = A(e + kd[k.pidx]); v4 = A(e); vS = A(e + kLK['KITTI', m]); v6 = anchor_score(e, F3, N); vn = anchor_score(e, NEAR, N)
        vO = anchor_score(e, OD, N); vP = anchor_score(e, PB, N); v7 = k.r7(e)
        dr = lambda v, kk=kept: kdraws(k, np.array(kk), v)
        L_, R4_, S_, R6_, Rn_, O_, P_, R7_ = (dr(v) for v in (vL, v4, vS, v6, vn, vO, vP, v7))
        G6, D6, Gn, Dn = gain(R6_, L_), drop(R6_, L_), gain(Rn_, L_), drop(Rn_, L_)
        ps = lambda Gq, Dq: Gq[0] >= 10 and Gq[1] > 0 and Dq[0] >= .010
        dn = lambda Gq, Dq: Gq[2] < 10 or Dq[2] < .010
        GO = gain(O_, R6_); neg_fail = GO[1] > 0
        GP, DP = gain(P_, L_), drop(P_, L_); raised = GP[1] > 0 or (D6[0] > 0 and DP[0] >= D6[0] / 2)
        RES[m] = dict(pass6=ps(G6, D6), passn=ps(Gn, Dn), dn6=dn(G6, D6), dnn=dn(Gn, Dn), neg_fail=neg_fail, raised=raised, Dhi=D6[2])
        print(f'  {m}_withK: R4 {R4_[0]:.4f}, R4c-LODO {L_[0]:.4f}, R6(3) {R6_[0]:.4f}, R6n(3) {Rn_[0]:.4f}, R4c-LOSO {S_[0]:.4f}, R7 {R7_[0]:.4f}')
        print(f'     R6(3) over LODO: G {fg(G6)}; D {fg(D6, 4)}; passes {RES[m]["pass6"]}; decisive non-pass {RES[m]["dn6"]}')
        print(f'     R6n(3) over LODO: G {fg(Gn)}; D {fg(Dn, 4)}; passes {RES[m]["passn"]}; decisive non-pass {RES[m]["dnn"]}')
        g4, d4, gS, dS = gain(R6_, R4_), drop(R6_, R4_), gain(R6_, S_), drop(R6_, S_)
        print(f'     R6(3) over R4: G {fg(g4)}, D {fg(d4, 4)}, passes {ps(g4, d4)}; over R4c-LOSO: G {fg(gS)}, D {fg(dS, 4)}, passes {ps(gS, dS)}')
        print(f'     R7 over LODO: G {fg(gain(R7_, L_))}; D {fg(drop(R7_, L_), 4)}')
        print(f'     other-day anchors over R6(3): G {fg(GO)} -> brief\'s negative control {"FAILS" if neg_fail else "holds"}; (other-day mean |e| {O_[0]:.4f})')
        print(f'     day-group placebo over LODO: G {fg(GP)}, D {fg(DP, 4)} (placebo mean |e| {P_[0]:.4f}) -> {"RAISED" if raised else "not raised"}')
        for nm, kk in (('13 of 2011_09_26', d926), ('6 of other days', doth)):
            print(f'     {nm}: R6(3) over LODO G {fg(gain(dr(v6, kk), dr(vL, kk)))}, D {fg(drop(dr(v6, kk), dr(vL, kk)), 4)}')
        kept30, F30 = AS[30, 3]; v30 = anchor_score(e, F30, N)
        print(f'     g = 30 ({len(kept30)} drives): R6(3) over LODO G {fg(gain(dr(v30, kept30), dr(vL, kept30)))}, D {fg(drop(dr(v30, kept30), dr(vL, kept30)), 4)}')

    # controls (moge2): plants
    e = k.K['moge2']; v6u = anchor_score(e, F3, N); L0 = kdraws(k, kept, A(e + lodo_k(k, e)[k.pidx]))
    R60 = kdraws(k, kept, v6u); Wk = W(k.j, P19); PC = {}
    print(f'\nD. TEST A CONTROLS, moge2_withK, 200 plants per d {TAG}')
    for i_d, d in enumerate((.04, .06, .08, .10)):
        added, carried, num, npass, ratios = [], [], [], 0, []
        for t in range(200):
            sel = np.random.default_rng([GSEED, 4, i_d, t]).permutation(28)[:14]; delta = np.zeros(k.P); delta[sel] = d; ep = e + delta[k.pidx]
            Lp = kdraws(k, kept, A(ep + lodo_k(k, ep)[k.pidx]))
            R6p = kdraws(k, kept, anchor_score(ep, F3, N))  # recomputed on the planted errors
            ad = Lp[0] - L0[0]; ca = R6p[0] - R60[0]; added.append(ad); carried.append(ca); num.append(Lp[0] - R6p[0]); ratios.append((Lp[0] - R6p[0]) / ad)
            Gq, Dq = gain(R6p, Lp), drop(R6p, Lp)
            npass += Gq[0] >= 10 and Gq[1] > 0 and Dq[0] >= .010
        added, carried = np.array(added), np.array(carried)
        PC[d] = dict(added=added.mean(), share=npass / 200, impl=1 - carried.sum() / added.sum(), lit_mean=float(np.mean(ratios)), lit_sum=float(np.sum(num) / added.sum()), maxcarried=float(np.abs(carried).max()), minadded=float(added.min()))
        print(f'   d = {d:.2f}: mean added error {added.mean():.4f} (min {added.min():.4f}); share of plants passing {npass / 200:.3f}; literal ratio mean {PC[d]["lit_mean"]:.3f}, ratio of sums {PC[d]["lit_sum"]:.3f}' + f'; implementation check share {PC[d]["impl"]:.4f} (max |carried| {PC[d]["maxcarried"]:.2e})')
    impl_ok = PC[.10]['impl'] >= .80; power_ok = PC[.10]['share'] >= .80; litpos_ok = PC[.10]['lit_mean'] >= .80
    npass6 = sum(RES[m]['pass6'] for m in runs); briefA = 'PASS' if npass6 >= 2 else 'KILL'
    litA = 'NO VERDICT' if (not litpos_ok or any(RES[m]['neg_fail'] for m in runs)) else briefA
    if not impl_ok: qA = 'NO VERDICT'
    elif npass6 >= 2: qA = 'PASS' if sum(RES[m]['pass6'] and not RES[m]['neg_fail'] and not RES[m]['raised'] for m in runs) >= 2 else 'not shown (day-level calibration or truth would explain it)'
    elif sum(RES[m]['dn6'] and RES[m]['dnn'] for m in runs) >= 2 and power_ok: qA = 'KILL, decisive'
    else:
        qA = 'not shown (KILL by the brief\'s mark, not decisive' + ('; depends on which frames anchor' if sum(RES[m]['passn'] for m in runs) >= 2 else '') + ('; power control fails' if not power_ok else '') + ')'
    X = max(RES[m]['Dhi'] for m in runs)
    print(f'   implementation check {"holds" if impl_ok else "FAILS"}; power control {"holds" if power_ok else "FAILS"}; brief\'s literal positive control (mean ratio >= .80) {"holds" if litpos_ok else "FAILS"}')
    print(f'   runs passing (R6(3)): {npass6}; decisive non-pass R6(3) & R6n(3): ' + ', '.join(f'{m} {RES[m]["dn6"]}/{RES[m]["dnn"]}' for m in runs))
    print(f'   VERDICT A (i) brief\'s marks: {briefA}; (ii) literal: {litA}; (iii) qualified: {qA}; X = {X:.4f} ln')
    print(f'\nruntime {time.time() - t0:.1f} s wall, {time.process_time() - cpu0:.1f} s CPU')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
