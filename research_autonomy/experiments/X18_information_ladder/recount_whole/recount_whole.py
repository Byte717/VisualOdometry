"""X18 independent recount, feeding P_whole, written from RULES.md (3e80172) and the raw files only (no builder output or code seen).
usage: ~/.venvs/orin/bin/python -I -B recount_whole.py > out.txt     writes /private/tmp/x18_recount_whole/values.json too; nothing in the repo
R§n in comments = section n of research_autonomy/experiments/X18_information_ladder/RULES.md."""
import collections
import gzip
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import time

import numpy as np

REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = REPO+'/research_autonomy'
NPZ = RA+'/results/dimed_errors/errors_44runs.npz'
ODDS = RA+'/experiments/X6_claim1/odds_exposed_errors.json.gz'
REC = RA+'/results/x22/records.jsonl.gz'
RULES = RA+'/experiments/X18_information_ladder/RULES.md'
X22RES = RA+'/experiments/X22_table5_uncut/RESULT.md'
OUTDIR = '/private/tmp/x18_recount_whole'
ALL10 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']
SEVEN = ALL10[:7]
J = {s: i for i, s in enumerate(ALL10)}
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
CONST = .0407            # R§4.2, rounded as in X22
ND, NL, NA = 10000, 2000, 2000
GATE_W = (-6.7, 14.9)    # X22 RESULT.md, whole column: constant with true camera; MetricAnything over MoGe-2, U
T0 = time.time()
VAL = {}                 # every reported value, for values.json


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def say(*a): print(*a, flush=True)


def rec(key, v): VAL[key] = v; return v


# ---------------------------------------------------------------- counting, R§3
def wmed(x, w):
    """lower weighted median: first sorted value whose cumulative weight reaches half the total (half x (1 - 1e-12))"""
    x = np.asarray(x, float); w = np.asarray(w, float); o = np.argsort(x, kind='stable'); c = np.cumsum(w[o]); i = int(np.argmax(c >= c[-1]/2*(1-1e-12))); return float(x[o][i])


_W = {}


def Wmat(j, P):
    if (j, P) not in _W: _W[j, P] = np.vstack([np.ones(P), np.random.default_rng([20261223, j]).multinomial(P, [1/P]*P, size=ND)])
    return _W[j, P]


def dist(j, pm): pm = np.asarray(pm, float); return Wmat(j, len(pm)) @ pm/len(pm)


def iv(x): return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def gain(a, b): return iv(100*(1-a/b))


def drop(a, b): return iv(b-a)


def f1(q, n=2): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'


def f3(q): return f'{q[0]:.4f} [{q[1]:.4f}, {q[2]:.4f}]'


class Set:
    """a set (or a subset of KITTI drives): rows = npz rows in npz order; places indexed in sorted label order (as strings)"""
    def __init__(self, name, rows, lab, j=None):
        self.name = name; self.j = J[name] if j is None else j; self.rows = np.asarray(rows); self.lab = np.asarray(lab).astype(str)
        self.labels, self.pidx = np.unique(self.lab, return_inverse=True); self.P = len(self.labels); self.cnt = np.bincount(self.pidx, minlength=self.P)
        o = np.argsort(self.pidx, kind='stable'); self.prow = self.rows[o]; self.start = np.concatenate([[0], np.cumsum(self.cnt)[:-1]])
        self.w = 1.0/self.cnt[self.pidx]/self.P          # photos equal in a place, places equal, set total 1

    def pm(self, err_rows): return np.bincount(self.pidx, err_rows, minlength=self.P)/self.cnt     # place means of a per-row vector aligned with rows

    def score(self, v_full): return dist(self.j, self.pm(v_full[self.rows]))                      # v_full indexed by npz row


def avg(D, sets): return np.mean([D[s] for s in sets], 0)


def kfit(err, sets_):
    """weighted median of -err, places equal, sets equal"""
    return wmed(np.concatenate([-err[S.rows] for S in sets_]), np.concatenate([S.w for S in sets_]))


def s2fit(err, sets_):
    """mean over pool sets of the variance of one labelled photo (uniform place, uniform photo) around the set's place-weighted mean"""
    v = []
    for S in sets_:
        e = err[S.rows]; mu = S.pm(e).mean(); v.append(float((np.bincount(S.pidx, (e-mu)**2, minlength=S.P)/S.cnt).mean()))
    return float(np.mean(v))


def main(argc: int, *argv: str) -> int:
    # ------------------------------------------------------------ inputs
    head = subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    say('recount of X18 on P_whole; git HEAD', head, '; program sha256', sha(__file__))
    for p in (RULES, NPZ, ODDS, REC, X22RES, RA+'/results/r4_C1/verdict.json'): say('  sha256', p.replace(RA+'/', ''), sha(p))
    assert sha(RULES) == '8e2940af8f233e18a23bb4adfaba4f0353be53a270303b11cedbd86dc1c7f136', 'RULES.md changed'
    assert sha(REC) == 'ea51f211e1df9ee66736a1b2a53c665c96d680c0e442d9f4a79bbc7cefa2277d', 'records changed'
    assert sha(NPZ).startswith('3a4c1fb53e95c176')
    dirty = subprocess.run(['git', '-C', REPO, 'status', '--porcelain', '--', X22RES, REC], capture_output=True, text=True).stdout.strip()
    say('  X22 RESULT.md last commit', subprocess.run(['git', '-C', REPO, 'log', '-1', '--format=%h', '--', X22RES], capture_output=True, text=True).stdout.strip(), '; uncommitted changes to RESULT.md / records:', repr(dirty)); assert not dirty

    z = np.load(NPZ); runs = [str(r) for r in z['runs']]; ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str); N = len(ds)
    cols = MODELS+[m+'_withK' for m in MODELS]; npzE = {c: z['E'][:, runs.index(c)].astype(float) for c in cols}
    assert all(np.isfinite(v).all() for v in npzE.values())
    place = np.array([str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p for s, f, p in zip(ds, fn, pl)])   # R§2.1
    assert not any(f.split('/')[0] in ('delivery_area', 'pipes', 'terrace') for f in fn[ds == 'ETH3D'])
    # R§2.1 check against Table 4's place file
    odds = json.load(gzip.open(ODDS, 'rt')); worst = 0.0
    for s in SEVEN:
        r = np.flatnonzero(ds == s); o = odds['sets'][s]; assert len(o['place']) == len(r)
        pairs = set(zip(place[r].tolist(), o['place'])); assert len(pairs) == len(set(place[r])) == len(set(o['place'])), ('partition differs', s)
        for mi, m in enumerate(odds['models']): worst = max(worst, float(np.max(np.abs(np.array(o['e'][mi], float)-npzE[m][r]))))
    say(f'  places agree with Table 4 place file on all seven sets; largest |error difference| {worst:.2e} (bound 5e-7)'); assert worst <= 5e-7
    say('  places per set:', {s: len(set(place[ds == s])) for s in SEVEN}, '; DIODE scenes', len({p.rsplit("/", 1)[0] for p in pl[ds == "DIODE"]}))

    # ------------------------------------------------------------ P_whole reader, R§2.3
    at = {(s, f): i for i, (s, f) in enumerate(zip(ds, fn))}; R = {}; stray = 0
    for line in gzip.open(REC, 'rt'):
        r = json.loads(line)
        if r['frame'] != 'W' or r['cam'] not in ('U', 'K') or r['model'] not in MODELS: continue
        k = (r['model'], r['set'], r['id'], r['cam']); assert k not in R, k; R[k] = r
        if (r['set'], r['id']) not in at: stray += 1
    say(f'  W records of the five models, U and K: {len(R)}; matching no npz photo: {stray}')

    def value(r):
        if r is None: return None
        assert 'n' in r and 'n_truth' in r, 'W record without n or n_truth'
        e = r['e']
        if e is None or not np.isfinite(e) or r['n'] < .99*r['n_truth']: return None
        return float(e)
    W = {c: npzE[c].copy() for c in cols}; ok = np.ones(N, bool); filled = np.zeros(N, bool)
    for i in range(N):
        if ds[i] == 'DIODE': continue                    # DIODE keeps its npz errors
        for m in MODELS:
            for cam, c in (('U', m), ('K', m+'_withK')):
                v = value(R.get((m, ds[i], fn[i], cam)))
                if v is None: ok[i] = False
                else: W[c][i] = v
        filled[i] = True
    miss = {s: int((~ok[ds == s]).sum()) for s in SEVEN}; say('  photos missing per set [E, P_whole]:', miss); rec('missing_per_set', miss)
    assert all(miss[s] <= .01*(ds == s).sum() for s in SEVEN), 'more than 1% missing: no P_whole result'
    assert filled[(ds != 'DIODE')].all()
    # place labels in the records against ours (information only)
    dif = sum(1 for (m, s, i, c), r in R.items() if m == 'moge2' and c == 'U' and str(r.get('place')) != place[at[s, i]] and s not in ('NYUv2', 'DDAD'))
    say(f'  records whose stored place differs from the npz place (outside NYUv2/DDAD): {dif}')

    # ------------------------------------------------------------ sets
    def make_sets(okmask, diode_scene=False):
        D = {}
        for s in SEVEN:
            r = np.flatnonzero((ds == s) & okmask); lab = place[r]
            if s == 'DIODE' and diode_scene: lab = np.array([p.rsplit('/', 1)[0] for p in pl[r]])
            D[s] = Set(s, r, lab)
        return D
    cutS = make_sets(np.ones(N, bool))

    # ------------------------------------------------------------ Gate L on P_cut (sanity of the counting), R§5.1
    e = npzE['moge2']; pe = np.mean([np.abs(e[cutS[s].rows]).mean() for s in SEVEN]); pp = np.mean([cutS[s].pm(np.abs(e[cutS[s].rows])).mean() for s in SEVEN])
    gU = gain(avg({s: cutS[s].score(np.abs(npzE['moge2']+CONST)) for s in SEVEN}, SEVEN), avg({s: cutS[s].score(np.abs(npzE['moge2'])) for s in SEVEN}, SEVEN))
    gK = gain(avg({s: cutS[s].score(np.abs(npzE['moge2_withK']+CONST)) for s in SEVEN}, SEVEN), avg({s: cutS[s].score(np.abs(npzE['moge2_withK'])) for s in SEVEN}, SEVEN))
    say(f'Gate L [E, P_cut]: MoGe-2 U photos equal {pe:.4f} (.146), places equal {pp:.4f} (.141); +.0407 over MoGe-2 U {f1(gU)} (7.9), K {f1(gK)} (-15.3)')
    assert abs(pe-.146) <= .001 and abs(pp-.141) <= .001 and abs(gU[0]-7.9) <= .1 and abs(gK[0]+15.3) <= .1, 'Gate L fails'

    # ------------------------------------------------------------ the feeding
    E = W; S = make_sets(ok); TAG = '[E, P_whole]'
    DRY = len(argv) > 1 and argv[1] == 'dry'
    if DRY:                # made-up errors only, to exercise the code; no real P_whole value is computed
        rng = np.random.default_rng(7); E = {c: rng.normal(.03, .12, N)+np.repeat(rng.normal(0, .05, N//25+1), 25)[:N] for c in cols}; TAG = '[DRY, made-up]'
    def sc(v, sets_=SEVEN, SS=None): SS = SS or S; return {s: SS[s].score(v) for s in sets_}

    # Gate W, R§5.2
    gw1 = gain(avg(sc(np.abs(E['moge2_withK']+CONST)), SEVEN), avg(sc(np.abs(E['moge2_withK'])), SEVEN))
    gw2 = gain(avg(sc(np.abs(E['metricanything_pointmap'])), SEVEN), avg(sc(np.abs(E['moge2'])), SEVEN))
    gwok = abs(gw1[0]-GATE_W[0]) <= .1 and abs(gw2[0]-GATE_W[1]) <= .1
    say(f'\nA. Gate W {TAG}: MoGe-2 + .0407 over MoGe-2, true camera {f1(gw1)} (X22: -6.7); MetricAnything over MoGe-2, camera unknown {f1(gw2)} (X22: 14.9): {"holds" if gwok else "FAILS"}')
    rec('A', dict(gateW_const_K=gw1, gateW_MA_U=gw2, holds=gwok)); assert gwok or DRY, 'Gate W fails'

    # ------------------------------------------------------------ constants
    kU = {(m, s): kfit(E[m], [S[t] for t in SEVEN if t != s]) for m in MODELS for s in SEVEN}                  # R2 constants (other models)
    kK = {(m, s): kfit(E[m+'_withK'], [S[t] for t in SEVEN if t != s]) for m in MODELS for s in SEVEN}          # R4c-LOSO
    kS = {(m, s): kfit(E[m+'_withK'], [S[s]]) for m in MODELS for s in SEVEN}                                   # R5*
    s2 = {(m, s): s2fit(E[m+'_withK'], [S[t] for t in SEVEN if t != s]) for m in MODELS for s in SEVEN}

    def per_place_offset(err, SS):
        k = np.zeros(N)
        for p in range(SS.P): r = SS.rows[SS.pidx == p]; k[r] = wmed(-err[r], np.ones(len(r)))
        return k

    # ------------------------------------------------------------ R5 label draws, R§4.6
    def draws_for(SS, groups):
        """per place: (NL, m) npz rows of the labels in draw order (first n places of one random order), m = min(10, eligible places)"""
        out, nel = [], []
        for p in range(SS.P):
            el = np.flatnonzero(groups != groups[p]); rng = np.random.default_rng([20261224, 1, SS.j, p]); m = min(10, len(el))
            order = np.argsort(rng.random((NL, len(el))), axis=1)[:, :m]; ch = el[order]; ph = rng.integers(0, SS.cnt[ch])
            out.append(SS.prow[SS.start[ch]+ph]); nel.append(len(el))
        return out, min(nel)

    def groups_of(SS):
        if SS.name != 'DIODE': return np.arange(SS.P)
        sc_ = np.array([l.rsplit('/', 1)[0] if 'scan_' in l else l for l in SS.labels]); return np.unique(sc_, return_inverse=True)[1]
    LD, MINEL = {}, {}
    for s in SEVEN: LD[s], MINEL[s] = draws_for(S[s], groups_of(S[s]))
    say('  smallest number of eligible label places per set:', MINEL)

    def r5(SS, LDs, err, n, c0, s2_, est):
        """(place means (P,), per-place per-draw (P, NL), mean shrink weight)"""
        pv = np.zeros((SS.P, NL)); ws = []
        for p in range(SS.P):
            Y = err[LDs[p][:, :n]].mean(1)
            if est == 'raw': c = Y; ws.append(1.0)
            else:
                d = Y-c0
                with np.errstate(divide='ignore', invalid='ignore'): w = np.where(d == 0, 0.0, np.maximum(0.0, 1-s2_/(n*d*d)))
                c = c0+w*d; ws.append(float(w.mean()))
            ei = err[SS.rows[SS.pidx == p]]; pv[p] = np.abs(ei[:, None]-c[None, :]).mean(0)
        return pv.mean(1), pv, float(np.mean(ws))

    def nsets(n): return [s for s in SEVEN if MINEL[s] >= n]

    # ------------------------------------------------------------ ladder per model, R§4 and R§6
    L = {}
    for m in MODELS:
        eU, eK = E[m], E[m+'_withK']; d = {}
        d['R1'] = sc(np.abs(eU))
        if m == 'moge2': d['R2'] = sc(np.abs(eU+CONST))
        else: d['R2'] = {s: S[s].score(np.abs(eU+kU[m, s])) for s in SEVEN}
        d['R4'] = sc(np.abs(eK))
        d['R4c'] = {s: S[s].score(np.abs(eK+kK[m, s])) for s in SEVEN}
        d['R5s'] = {s: S[s].score(np.abs(eK+kS[m, s])) for s in SEVEN}
        kp = np.zeros(N)
        for s in SEVEN: kp += per_place_offset(eK, S[s])
        d['R7'] = sc(np.abs(eK+kp))
        for n in (1, 3, 5, 10):
            for est in ('shrunk', 'raw'):
                d[f'R5_{n}_{est}'] = {}; d[f'w_{n}_{est}'] = {}; d[f'pv_{n}_{est}'] = {}
                for s in nsets(n):
                    pm_, pv, w = r5(S[s], LD[s], eK, n, -kK[m, s], s2[m, s], est); d[f'R5_{n}_{est}'][s] = dist(S[s].j, pm_); d[f'w_{n}_{est}'][s] = w; d[f'pv_{n}_{est}'][s] = pv
        L[m] = d
        say(f'  ladder {m} done, {time.time()-T0:.0f} s')

    # ------------------------------------------------------------ B. R4c-LOSO constants
    say(f'\nB. R4c-LOSO constant k (true camera), moge2, per set {TAG}: ' + '; '.join(f'{s} {kK["moge2", s]:+.4f}' for s in SEVEN))
    rec('B', {s: kK['moge2', s] for s in SEVEN})

    # ------------------------------------------------------------ KITTI structure, R§2.4
    kr_all = np.flatnonzero(ds == 'KITTI'); kidx = {r: i for i, r in enumerate(kr_all)}           # photo index = row among the KITTI rows of the npz
    kr = kr_all[ok[kr_all]]; drive = pl; frame = np.array([int(f.rsplit('/', 1)[1]) if s == 'KITTI' else -1 for s, f in zip(ds, fn)])
    drives = sorted(set(pl[kr])); drows = {d_: kr[pl[kr] == d_] for d_ in drives}; day = {d_: d_[:10] for d_ in drives}
    D26 = [d_ for d_ in drives if day[d_] == '2011_09_26']; DOT = [d_ for d_ in drives if day[d_] != '2011_09_26']
    say(f'\n  KITTI: {len(kr)} photos, {len(drives)} drives, {len(D26)} of 2011_09_26, {len(DOT)} other days')

    def r6_struct(g, n):
        kept, A = [], {}; exact = 0
        for d_ in drives:
            r = drows[d_]; f = frame[r]; el = [r[np.abs(f-fi) >= g] for fi in f]
            if min(map(len, el)) < n: continue
            kept.append(d_)
            for ri, e_ in zip(r, el):
                mm = len(e_)
                if math.comb(mm, n) <= 5000: A[ri] = e_[np.array(list(itertools.combinations(range(mm), n)))]; exact += 1
                else: rng = np.random.default_rng([20261224, 2, g, n, kidx[ri]]); A[ri] = e_[np.argsort(rng.random((NA, mm)), axis=1)[:, :n]]
        EXACT[g, n] = exact
        return kept, A

    def r6n_struct(g, n=3):
        A = {}
        for d_ in drives:
            r = drows[d_]; f = frame[r]
            for ri, fi in zip(r, f):
                el = r[np.abs(f-fi) >= g]
                if len(el) < n: continue
                o = sorted(range(len(el)), key=lambda q: (abs(frame[el[q]]-fi), frame[el[q]])); A[ri] = el[o[:n]]
        return A

    EXACT = {}; R6 = {(g, n): r6_struct(g, n) for g in (100, 30) for n in (1, 3, 10)}
    R6N = r6n_struct(100)
    for (g, n), (kept, A) in R6.items():
        say(f'  R6 g={g} n={n}: {len(kept)} drives kept; dropped: {[d_ for d_ in drives if d_ not in kept]}; exact frames {EXACT[g, n]} of {len(A)}')

    def dm(v, dl):
        """drive means of per-row values v (dict row->value or full array) over drives dl (sorted)"""
        return np.array([np.mean([v[ri] for ri in drows[d_]]) for d_ in dl])

    def r6_vals(err, A, dl):
        out = {}
        for d_ in dl:
            for ri in drows[d_]: out[ri] = float(np.abs(err[ri]-err[A[ri]].mean(1)).mean())
        return out

    def lodo(err):
        k = {}
        for d_ in drives:
            o = [x for x in drives if x != d_]; rr = np.concatenate([drows[x] for x in o]); w = np.concatenate([np.full(len(drows[x]), 1.0/len(drows[x])) for x in o]); k[d_] = wmed(-err[rr], w)
        return k

    def KD(pm): return dist(1, pm)            # fresh draws with P' = number of drives given, generator [20261223, 1]

    # far anchors (other day, R§5.3.4) and day-group placebo
    allk = {d_: drows[d_] for d_ in drives}
    def far(key, pool_of):
        A = {}
        for ri in kr:
            pool = pool_of(pl[ri]); rng = np.random.default_rng([20261224, key, kidx[ri]])
            o = np.argsort(rng.random((NL, len(pool))), axis=1)[:, :3]; cnt = np.array([len(allk[x]) for x in pool]); ph = rng.integers(0, cnt[o])
            flat = np.concatenate([allk[x] for x in pool]); st = np.concatenate([[0], np.cumsum(cnt)[:-1]]); A[ri] = flat[st[o]+ph]
        return A
    OD = far(3, lambda d_: DOT if day[d_] == '2011_09_26' else D26)
    PL = far(5, lambda d_: [x for x in D26 if x != d_] if day[d_] == '2011_09_26' else [x for x in DOT if x != d_])
    # sanity: anchors from the right groups
    for ri in kr[:: 37]:
        assert all(day[pl[a]] != '2011_09_26' for a in OD[ri].ravel()) if day[pl[ri]] == '2011_09_26' else all(day[pl[a]] == '2011_09_26' for a in OD[ri].ravel())
        assert all(pl[a] != pl[ri] and ((day[pl[a]] == '2011_09_26') == (day[pl[ri]] == '2011_09_26')) for a in PL[ri].ravel())
        assert all(len(set(pl[x] for x in row)) == 3 for row in OD[ri][:50]) and all(len(set(pl[x] for x in row)) == 3 for row in PL[ri][:50])

    def far_vals(err, A): return {ri: float(np.abs(err[ri]-err[A[ri]].mean(1)).mean()) for ri in kr}

    # ------------------------------------------------------------ C. Test A, R§5.3
    K3, A3 = R6[100, 3]; say(f'\nC. Test A {TAG}: drives kept for R6(3), g=100: {len(K3)}; dropped {[d_ for d_ in drives if d_ not in K3]}')
    K26 = [d_ for d_ in K3 if d_ in D26]; KOT = [d_ for d_ in K3 if d_ in DOT]
    TA = {}
    for m in ('moge2', 'unidepth_v2', 'unik3d'):
        e_ = E[m+'_withK']; kl = lodo(e_); lodo_v = {ri: abs(e_[ri]+kl[pl[ri]]) for ri in kr}; r4 = {ri: abs(e_[ri]) for ri in kr}
        losok = kfit(e_, [S[t] for t in SEVEN if t != 'KITTI']); loso_v = {ri: abs(e_[ri]+losok) for ri in kr}
        r6 = r6_vals(e_, A3, K3); r6n = {ri: float(abs(e_[ri]-e_[R6N[ri]].mean())) for d_ in K3 for ri in drows[d_]}
        r7k = {}
        for d_ in drives: r_ = drows[d_]; kk = wmed(-e_[r_], np.ones(len(r_))); r7k.update({ri: abs(e_[ri]+kk) for ri in r_})
        od, plc = far_vals(e_, OD), far_vals(e_, PL)
        X = {nm: KD(dm(v, K3)) for nm, v in dict(R4=r4, LOSO=loso_v, LODO=lodo_v, R6=r6, R6n=r6n, R7=r7k, OD=od, PL=plc).items()}
        t = dict(n_drives=len(K3), mean={k: float(v[0]) for k, v in X.items()})
        t['G6'] = gain(X['R6'], X['LODO']); t['D6'] = drop(X['R6'], X['LODO']); t['G6n'] = gain(X['R6n'], X['LODO']); t['D6n'] = drop(X['R6n'], X['LODO'])
        t['G6_R4'] = gain(X['R6'], X['R4']); t['D6_R4'] = drop(X['R6'], X['R4']); t['G6_LOSO'] = gain(X['R6'], X['LOSO']); t['D6_LOSO'] = drop(X['R6'], X['LOSO'])
        t['G7'] = gain(X['R7'], X['LODO']); t['D7'] = drop(X['R7'], X['LODO'])
        t['OD_over_R6'] = gain(X['OD'], X['R6']); t['neg_fails'] = t['OD_over_R6'][1] > 0
        t['PL_G'] = gain(X['PL'], X['LODO']); t['PL_D'] = drop(X['PL'], X['LODO'])
        t['PL_raised'] = bool(t['PL_G'][1] > 0 or (t['D6'][0] > 0 and t['PL_D'][0] >= t['D6'][0]/2))
        mark = lambda G, D: bool(G[0] >= 10 and G[1] > 0 and D[0] >= .010)
        dnp = lambda G, D: bool(G[2] < 10 or D[2] < .010)
        t['pass6'] = mark(t['G6'], t['D6']); t['pass6n'] = mark(t['G6n'], t['D6n']); t['dnp6'] = dnp(t['G6'], t['D6']); t['dnp6n'] = dnp(t['G6n'], t['D6n'])
        t['pass6_R4'] = mark(t['G6_R4'], t['D6_R4']); t['pass6_LOSO'] = mark(t['G6_LOSO'], t['D6_LOSO'])
        for nm, dl in (('26', K26), ('other', KOT)):
            a, b = KD(dm(r6, dl)), KD(dm(lodo_v, dl)); t[f'G6_{nm}'] = gain(a, b); t[f'D6_{nm}'] = drop(a, b); t[f'n_{nm}'] = len(dl)
        K30, A30 = R6[30, 3]; r630 = r6_vals(e_, A30, K30); a, b = KD(dm(r630, K30)), KD(dm(lodo_v, K30)); t['G6_g30'] = gain(a, b); t['D6_g30'] = drop(a, b); t['n_g30'] = len(K30)
        t['LODO_k'] = kl; t['LOSO_k'] = losok
        TA[m] = t
        say(f' run {m}_withK, {len(K3)} drives: mean |e| R4 {X["R4"][0]:.4f}, R4c-LOSO {X["LOSO"][0]:.4f}, R4c-LODO {X["LODO"][0]:.4f}, R6(3) {X["R6"][0]:.4f}, R6n(3) {X["R6n"][0]:.4f}, R7 {X["R7"][0]:.4f}, other-day {X["OD"][0]:.4f}, placebo {X["PL"][0]:.4f}')
        say(f'   R6(3) over R4c-LODO: G {f1(t["G6"])}, D {f3(t["D6"])}; brief pass {t["pass6"]}, decisive non-pass {t["dnp6"]}')
        say(f'   R6n(3) over R4c-LODO: G {f1(t["G6n"])}, D {f3(t["D6n"])}; brief pass {t["pass6n"]}, decisive non-pass {t["dnp6n"]}')
        say(f'   R6(3) over R4: G {f1(t["G6_R4"])}, D {f3(t["D6_R4"])}, marks {t["pass6_R4"]}; over R4c-LOSO (k={losok:+.4f}): G {f1(t["G6_LOSO"])}, D {f3(t["D6_LOSO"])}, marks {t["pass6_LOSO"]}')
        say(f'   R7 over R4c-LODO: G {f1(t["G7"])}, D {f3(t["D7"])}')
        say(f'   brief negative control (other-day anchors) over R6(3): {f1(t["OD_over_R6"])} -> fails {t["neg_fails"]}')
        say(f'   day-group placebo over R4c-LODO: G {f1(t["PL_G"])}, D {f3(t["PL_D"])} -> raised {t["PL_raised"]}')
        say(f'   by day group: 2011_09_26 ({len(K26)}) G {f1(t["G6_26"])} D {f3(t["D6_26"])}; other days ({len(KOT)}) G {f1(t["G6_other"])} D {f3(t["D6_other"])}; g=30 ({len(K30)} drives) G {f1(t["G6_g30"])} D {f3(t["D6_g30"])}')
        say(f'   {time.time()-T0:.0f} s')

    # positive controls, moge2_withK, R§5.3.3
    e0 = E['moge2_withK']; kl0 = lodo(e0); clean_lodo = KD(dm({ri: abs(e0[ri]+kl0[pl[ri]]) for ri in kr}, K3)); r6c = {}
    DV = (.04, .06, .08, .10)
    for dv in (0.0,)+DV:      # R6(3) recomputed per drive on errors with that drive planted by dv (anchors come only from the same drive)
        for d_ in K3:
            ep = e0.copy(); ep[drows[d_]] += dv; r6c[d_, dv] = np.mean([float(np.abs(ep[ri]-ep[A3[ri]].mean(1)).mean()) for ri in drows[d_]])
    clean_r6 = KD(np.array([r6c[d_, 0.0] for d_ in K3]))
    PC = {}
    for i, dv in enumerate(DV):
        added, carried, lit, passes, num = [], [], [], [], []
        for t_ in range(200):
            pick = np.random.default_rng([20261224, 4, i, t_]).permutation(len(drives))[:14]; pd = {drives[q] for q in pick}
            ep = e0.copy()
            for d_ in pd: ep[drows[d_]] += dv
            kl = lodo(ep); lo = KD(dm({ri: abs(ep[ri]+kl[pl[ri]]) for ri in kr}, K3)); r6p = KD(np.array([r6c[d_, dv if d_ in pd else 0.0] for d_ in K3]))
            ad = lo[0]-clean_lodo[0]; ca = r6p[0]-clean_r6[0]; added.append(ad); carried.append(ca); num.append(lo[0]-r6p[0]); lit.append((lo[0]-r6p[0])/ad if ad != 0 else np.nan)
            G = gain(r6p, lo); Dd = lo[0]-r6p[0]; passes.append(G[0] >= 10 and G[1] > 0 and Dd >= .010)
        added, carried, lit = map(np.array, (added, carried, lit))
        PC[dv] = dict(mean_added=float(added.mean()), share_pass=float(np.mean(passes)), impl=float(1-carried.sum()/added.sum()), lit_mean=float(np.nanmean(lit)), lit_sums=float(np.sum(num)/added.sum()), max_abs_carried=float(np.abs(carried).max()), n_zero_added=int((added == 0).sum()))
        say(f'\nD. plants d={dv:.2f} {TAG}: mean added error {added.mean():.5f}; share of plants passing {np.mean(passes):.3f}; implementation share {PC[dv]["impl"]:.4f}; literal ratio mean of per-plant {PC[dv]["lit_mean"]:.3f}, ratio of sums {PC[dv]["lit_sums"]:.3f}; plants adding 0: {PC[dv]["n_zero_added"]}; largest |carried| {PC[dv]["max_abs_carried"]:.2e}')
    impl_ok = PC[.10]['impl'] >= .80; power_ok = PC[.10]['share_pass'] >= .80; lit_pos_ok = PC[.10]['lit_mean'] >= .80
    runs3 = ('moge2', 'unidepth_v2', 'unik3d'); npass = sum(TA[m]['pass6'] for m in runs3)
    briefA = 'PASS' if npass >= 2 else 'KILL'
    litA = 'NO VERDICT' if (not lit_pos_ok or any(TA[m]['neg_fails'] for m in runs3)) else briefA
    if not impl_ok: qualA = 'NO VERDICT'
    elif npass >= 2: qualA = 'PASS' if sum(TA[m]['pass6'] and not TA[m]['neg_fails'] and not TA[m]['PL_raised'] for m in runs3) >= 2 else 'not shown (day-level calibration or truth would explain it)'
    elif sum(TA[m]['dnp6'] and TA[m]['dnp6n'] for m in runs3) >= 2 and power_ok: qualA = 'KILL, decisive'
    else:
        notes = ['KILL by the brief\'s mark, not decisive']
        if sum(TA[m]['pass6n'] for m in runs3) >= 2: notes.append('depends on which frames anchor')
        if not power_ok: notes.append('power control fails')
        qualA = 'not shown (' + '; '.join(notes)+')'
    XA = max(TA[m]['D6'][2] for m in runs3)
    say(f'\nTest A verdicts {TAG}: (i) brief\'s marks: {briefA} ({npass} of 3 runs pass); (ii) literal: {litA} (literal positive control {PC[.10]["lit_mean"]:.3f} >= .80: {lit_pos_ok}; negative control fails: {[m for m in runs3 if TA[m]["neg_fails"]]}); (iii) qualified: {qualA} (implementation {impl_ok}, power {power_ok}); X = {XA:.4f}')
    rec('C', {m: {k: v for k, v in TA[m].items() if k != 'LODO_k'} for m in runs3}); rec('D', dict(plants={str(k): v for k, v in PC.items()}, verdict_brief=briefA, verdict_literal=litA, verdict_qualified=qualA, X=XA, impl_ok=impl_ok, power_ok=power_ok, literal_pos_ok=lit_pos_ok))

    # ------------------------------------------------------------ E. Test B, R§5.4
    m = 'moge2'; d = L[m]; eK = E['moge2_withK']
    sd = lambda key, sets_=SEVEN: avg(d[key], sets_)
    B = {nm: float(sd(k)[0]) for nm, k in (('R4', 'R4'), ('R4c', 'R4c'), ('R5_shrunk', 'R5_5_shrunk'), ('R5_raw', 'R5_5_raw'), ('R5star', 'R5s'))}
    gains = {f'{e_}_over_{b_}': gain(sd(f'R5_5_{e_}'), sd(b_)) for e_ in ('shrunk', 'raw') for b_ in ('R4', 'R4c')}
    better = 'R4' if B['R4'] <= B['R4c'] else 'R4c'
    say(f'\nE. Test B {TAG}, moge2_withK, n=5, seven sets: mean |e| R4 {B["R4"]:.4f}, R4c {B["R4c"]:.4f}, R5 shrunk {B["R5_shrunk"]:.4f}, R5 raw {B["R5_raw"]:.4f}, R5* {B["R5star"]:.4f}; better baseline {better}')
    for k, v in gains.items(): say(f'   {k}: {f1(v)}')
    loso = {}
    for s in SEVEN:
        o = [t for t in SEVEN if t != s]; loso[s] = {k: gain(sd(f'R5_5_{k.split("_")[0]}', o), sd(k.split('_over_')[1], o))[0] for k in gains}
        say(f'   without {s}: ' + ', '.join(f'{k} {v:.1f}' for k, v in loso[s].items()))
    alone = {s: dict(g=gain(d['R5_5_shrunk'][s], d['R4'][s]), w=d['w_5_shrunk'][s], g_R4c=gain(d['R5_5_shrunk'][s], d['R4c'][s]), raw=gain(d['R5_5_raw'][s], d['R4'][s])) for s in SEVEN}
    for s in SEVEN: say(f'   {s} alone: shrunk over R4 {f1(alone[s]["g"])}, mean shrink weight {alone[s]["w"]:.3f}; shrunk over R4c {f1(alone[s]["g_R4c"])}; raw over R4 {f1(alone[s]["raw"])}; c0 {-kK[m, s]:+.4f}, s2 {s2[m, s]:.5f}')
    def sub(sets_): return {k: gain(sd(f'R5_5_{k.split("_")[0]}', sets_), sd(k.split('_over_')[1], sets_)) for k in gains}
    mk = lambda q: 'PASS' if q[0] >= 10 and q[1] > 0 else 'KILL' if q[2] < 5 else 'not shown'
    noDI = sub([s for s in SEVEN if s not in ('DDAD', 'iBims-1')]); noH = sub([s for s in SEVEN if s != 'HAMMER'])
    say('   without DDAD and iBims-1: ' + '; '.join(f'{k} {f1(v)}' for k, v in noDI.items()) + f' -> mark {mk(noDI["shrunk_over_R4"])}')
    say('   without HAMMER: ' + '; '.join(f'{k} {f1(v)}' for k, v in noH.items()) + f' -> mark {mk(noH["shrunk_over_R4"])}')
    lo_s = min(SEVEN, key=lambda s: loso[s]['shrunk_over_R4']); hi_s = max(SEVEN, key=lambda s: loso[s]['shrunk_over_R4'])
    wlo, whi = sub([t for t in SEVEN if t != lo_s]), sub([t for t in SEVEN if t != hi_s])
    say(f'   without {lo_s} (removal lowers most): {f1(wlo["shrunk_over_R4"])} mark {mk(wlo["shrunk_over_R4"])}; without {hi_s} (raises most): {f1(whi["shrunk_over_R4"])} mark {mk(whi["shrunk_over_R4"])}')
    halves = []
    for h in (slice(0, NL//2), slice(NL//2, NL)):
        a = {s: dist(S[s].j, d['pv_5_shrunk'][s][:, h].mean(1)) for s in SEVEN}; halves.append(gain(avg(a, SEVEN), sd('R4')))
    say(f'   primary by halves of the label draws: {f1(halves[0])}; {f1(halves[1])}')
    # DIODE with scenes as places
    Sd = make_sets(ok, diode_scene=True)['DIODE']; LDd, mind = draws_for(Sd, np.arange(Sd.P))
    pmd = {e_: r5(Sd, LDd, eK, 5, -kK[m, 'DIODE'], s2[m, 'DIODE'], e_)[0] for e_ in ('shrunk', 'raw')}
    DD = dict(R4=Sd.score(np.abs(eK)), R4c=Sd.score(np.abs(eK+kK[m, 'DIODE'])), shrunk=dist(Sd.j, pmd['shrunk']), raw=dist(Sd.j, pmd['raw']))
    rep = lambda key, dk: avg({**{s: d[key][s] for s in SEVEN if s != 'DIODE'}, 'DIODE': DD[dk]}, SEVEN)
    dsc = {f'{e_}_over_{b_}': gain(rep(f'R5_5_{e_}', e_), rep(b_, b_)) for e_ in ('shrunk', 'raw') for b_ in ('R4', 'R4c')}
    say(f'   DIODE with its {Sd.P} scenes as places (min eligible {mind}): seven sets ' + '; '.join(f'{k} {f1(v)}' for k, v in dsc.items()) + f'; DIODE alone shrunk over R4 {f1(gain(DD["shrunk"], DD["R4"]))} (scan places: {f1(alone["DIODE"]["g"])})')

    # controls on centred sets, R§5.4.3
    def planted_r5(err, n=5, est='shrunk', sets_=SEVEN):
        return {s: dist(S[s].j, r5(S[s], LD[s], err, n, -kK[m, s], s2[m, s], est)[0]) for s in sets_}
    def centred(dv):
        ec = eK.copy()
        for s in SEVEN: ec[S[s].rows] += kS[m, s]+dv
        return ec
    ctrl = {}
    for dv in (-.080, 0.0):
        ec = centred(dv); r4p = sc(np.abs(ec)); ks = {s: kfit(ec, [S[s]]) for s in SEVEN}; r5sp = {s: S[s].score(np.abs(ec+ks[s])) for s in SEVEN}
        for est in ('shrunk', 'raw'):
            r5p = planted_r5(ec, est=est)
            sh7 = (avg(r4p, SEVEN)[0]-avg(r5p, SEVEN)[0])/(avg(r4p, SEVEN)[0]-avg(r5sp, SEVEN)[0]); shK = (r4p['KITTI'][0]-r5p['KITTI'][0])/(r4p['KITTI'][0]-r5sp['KITTI'][0])
            ctrl[dv, est] = dict(share7=float(sh7), shareK=float(shK), gain7=gain(avg(r5p, SEVEN), avg(r4p, SEVEN)), gainK=gain(r5p['KITTI'], r4p['KITTI']), centre_check=max(abs(v) for v in ks.values()) if dv == 0 else None)
    say(f'   centred positive control d=-.080: share recovered, seven sets: shrunk {ctrl[-.08, "shrunk"]["share7"]:.3f}, raw {ctrl[-.08, "raw"]["share7"]:.3f}; KITTI alone: shrunk {ctrl[-.08, "shrunk"]["shareK"]:.3f}, raw {ctrl[-.08, "raw"]["shareK"]:.3f}')
    say(f'   leakage check d=0 (centred): shrunk over R4 seven sets {f1(ctrl[0.0, "shrunk"]["gain7"])}, KITTI {f1(ctrl[0.0, "shrunk"]["gainK"])}; raw seven {f1(ctrl[0.0, "raw"]["gain7"])}; largest |own constant| after centring {ctrl[0.0, "shrunk"]["centre_check"]:.2e}')
    # brief's literal KITTI controls, uncentred
    eu = eK.copy(); eu[S['KITTI'].rows] += -.080
    r4u = S['KITTI'].score(np.abs(eu)); r5u = dist(1, r5(S['KITTI'], LD['KITTI'], eu, 5, -kK[m, 'KITTI'], s2[m, 'KITTI'], 'shrunk')[0]); ksu = kfit(eu, [S['KITTI']]); r5su = S['KITTI'].score(np.abs(eu+ksu))
    lit_rec = float((r4u[0]-r5u[0])/(r4u[0]-r5su[0])); lit_g0 = alone['KITTI']['g']
    say(f'   brief\'s literal KITTI controls (uncentred): recovery at -.080 {lit_rec:.3f} (>= .70: {lit_rec >= .70}); gain at 0 {f1(lit_g0)} (<= +0.5: {lit_g0[0] <= .5})')
    g = gains['shrunk_over_R4']; briefB = mk(g); litB = 'NO VERDICT' if (lit_rec < .70 or lit_g0[0] > .5) else briefB
    r4c_pass = mk(gains['shrunk_over_R4c']) == 'PASS'
    loso_ok = all(loso[s][k] >= 10 for s in SEVEN for k in ('shrunk_over_R4', 'shrunk_over_R4c'))
    leak_ok = ctrl[0.0, 'shrunk']['gain7'][0] <= .5; pos_ok = ctrl[-.08, 'shrunk']['share7'] >= .70
    kill_cond = all(gains[f'{e_}_over_{better}'][2] < 5 for e_ in ('shrunk', 'raw')) and all(loso[s][f'{e_}_over_{better}'] < 5 for s in SEVEN for e_ in ('shrunk', 'raw'))
    if briefB == 'PASS' and r4c_pass and loso_ok and leak_ok: qualB = 'PASS'
    elif briefB == 'KILL' and kill_cond and pos_ok: qualB = 'KILL, decisive'
    else:
        if briefB != 'KILL' and kill_cond: why = 'labels add nothing beyond a constant from other sets'
        elif briefB == 'PASS' and not r4c_pass: why = 'over R4c it does not pass'
        elif briefB == 'PASS' and not loso_ok: why = f'one set carries it ({lo_s}; B without it {f1(wlo["shrunk_over_R4"])})'
        elif briefB == 'PASS' and not leak_ok: why = 'leakage check fails'
        elif briefB == 'KILL' and not kill_cond: why = 'a KILL leans on one set, one estimator or one baseline'
        elif briefB == 'KILL' and not pos_ok: why = 'positive control fails'
        else: why = 'the brief\'s mark is not shown'
        qualB = f'not shown ({why})'
    say(f'\nTest B verdicts {TAG}: (i) brief\'s marks: {briefB} ({f1(g)}); (ii) literal: {litB}; (iii) qualified: {qualB}')
    say(f'   conditions: R4c passes {r4c_pass}; every LOSO gain (shrunk, R4 and R4c) >= 10 {loso_ok}; leakage holds {leak_ok}; positive control holds {pos_ok}; KILL conditions over {better} {kill_cond}')
    rec('E', dict(means=B, gains=gains, better=better, loso=loso, alone=alone, without_DDAD_iBims=noDI, without_HAMMER=noH, lowest=(lo_s, wlo), highest=(hi_s, whi), halves=halves, diode_scenes=dsc, controls={f'{k[0]}_{k[1]}': v for k, v in ctrl.items()}, literal=dict(recovery=lit_rec, gain0=lit_g0), verdicts=dict(brief=briefB, literal=litB, qualified=qualB), conditions=dict(r4c_pass=r4c_pass, loso_ok=loso_ok, leak_ok=leak_ok, pos_ok=pos_ok, kill_cond=kill_cond)))

    # ------------------------------------------------------------ F. description, R§6
    d = L['moge2']; lad = {k: iv(sd(k)) for k in ('R1', 'R2', 'R4', 'R4c', 'R5s', 'R7')}
    say(f'\nF. MoGe-2 ladder, seven sets {TAG}: ' + '; '.join(f'{k} {f3(v)}' for k, v in lad.items()))
    r42 = gain(sd('R4'), sd('R2')); say(f'   R4 over R2: {f1(r42)}')
    fn_ = {}
    for n in (1, 3, 5):
        q = gain(sd(f'R5_{n}_shrunk'), sd('R4')); fn_[f'seven_{n}'] = q; say(f'   R5({n}, shrunk) over R4, seven sets: {f1(q)}')
    five = nsets(10); say(f'   sets of n=10: {five}')
    for n in (1, 3, 5, 10):
        q = gain(avg(d[f'R5_{n}_shrunk'], five), avg(d['R4'], five)); fn_[f'five_{n}'] = q; say(f'   R5({n}, shrunk) over R4, five sets: {f1(q)}')
    oth = {}
    for mm in MODELS:
        dd = L[mm]; sdm = lambda k, sets_=SEVEN: avg(dd[k], sets_)
        oth[mm] = dict(R5_over_R4=gain(sdm('R5_5_shrunk'), sdm('R4')), R5_over_R4c=gain(sdm('R5_5_shrunk'), sdm('R4c')), R4_over_R2=gain(sdm('R4'), sdm('R2')), R5star_over_R4=gain(sdm('R5s'), sdm('R4')), raw_over_R4=gain(sdm('R5_5_raw'), sdm('R4')), raw_over_R4c=gain(sdm('R5_5_raw'), sdm('R4c')), means={k: float(sdm(k)[0]) for k in ('R1', 'R2', 'R4', 'R4c', 'R5s', 'R7', 'R5_5_shrunk', 'R5_5_raw')})
        say(f'   {mm}: R5(5, shrunk) over R4 {f1(oth[mm]["R5_over_R4"])}, over R4c {f1(oth[mm]["R5_over_R4c"])}; raw over R4 {f1(oth[mm]["raw_over_R4"])}, over R4c {f1(oth[mm]["raw_over_R4c"])}; R4 over R2 {f1(oth[mm]["R4_over_R2"])}; R5* over R4 {f1(oth[mm]["R5star_over_R4"])}; means ' + ', '.join(f'{k} {v:.4f}' for k, v in oth[mm]['means'].items()))
    say('   moge2 set by set: ' + '; '.join(f'{s}: signed U {S[s].pm(E["moge2"][S[s].rows]).mean():+.4f} K {S[s].pm(eK[S[s].rows]).mean():+.4f}, R4 {d["R4"][s][0]:.4f}, R4c {d["R4c"][s][0]:.4f}, R5(5,sh) {d["R5_5_shrunk"][s][0]:.4f}, R5* {d["R5s"][s][0]:.4f} (k_s {kS["moge2", s]:+.4f}), R7 {d["R7"][s][0]:.4f}' for s in SEVEN))
    rec('F', dict(ladder=lad, R4_over_R2=r42, R5n=fn_, five_sets=five, models=oth))

    # ------------------------------------------------------------ G. KITTI ladder
    GG = {}
    for g_ in (100, 30):
        for n in (1, 3, 10):
            kept, A = R6[g_, n]; v = r6_vals(eK, A, kept); GG[f'g{g_}_n{n}'] = dict(kept=len(kept), R6=float(np.mean(dm(v, kept))))
            say(f'G. KITTI {TAG} moge2_withK R6({n}) g={g_}: {len(kept)} drives, mean |e| {GG[f"g{g_}_n{n}"]["R6"]:.4f}')
    rec('G', GG)
    say(f'\nruntime {time.time()-T0:.1f} s')
    json.dump(VAL, open(OUTDIR+('/values_dry.json' if DRY else '/values.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
