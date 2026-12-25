"""Every number that the corrections in reports/draft_check/SUMMARY.md would newly print in reports/PAPER_DRAFT.md. Photos seen before and stored records only; no model is run, no photo or laser file is opened, nothing here comes from the main test.
usage: python code/paper_numbers_2.py <folder of the published per-photo results of [1]> [parts, for example A5 B5; default all; B5 and B5b take about half a minute each, so run them apart] > code/paper_numbers_2.out.txt
       the folder is written by: python code/dimed_store.py unpack results/dimed_errors/errors_44runs.npz <new folder>
Definitions, places and reading are those of code/paper_numbers.py. Every part starts its own generator with the seed used there, so a part gives the same lines alone or with others.
Intervals: 95%, whole places redrawn, sets kept fixed. "exact": every possible draw of the places is listed with its chance, no random numbers; for sets with at most 10 places. "check:" is what SUMMARY.md has."""
import csv
import functools
import gzip
import itertools
import json
import math
import os
import re
import sys
import time
import numpy as np
import c1_score as c1
import paper_numbers as P

ROOT, SEVEN, THREE, MA, FG, UD, UK, M2, t = P.ROOT, P.SEVEN, list(P.THREE), P.MA, P.FG, P.UD, P.UK, P.M2, P.t; DP, DPH, K, SEED, TEN = 'depthpro2', 'depthpro2_h', .0407, 20261223, P.SEVEN+list(P.THREE); FEW = ('ETH3D', 'HAMMER', 'FIORD')
SMALL = ['moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits', 'depthpro2_b', 'depthpro2_s']; RUNS = [M2, 'moge2_vitl_normal', 'moge3', 'moge3_vitg', MA, FG, UD, UK, 'depth_pro', DP, DPH]+SMALL
CAM = {'U': 'unknown camera', 'K': 'true camera'}; NAME = {M2: 'MoGe-2', MA: 'MetricAnything', FG: 'FoundationGeo-1.1', UD: 'UniDepthV2-L', UK: 'UniK3D-L', DP: 'Depth Pro 2 L', DPH: 'Depth Pro 2 largest'}; READ = functools.lru_cache(None)(P.published); P.published = lambda pub, run: dict(READ(pub, run))
ci = lambda q, n=1: P.ci([x+0. for x in q], n)


def table(pub, arm, models, sets, extra=lambda p: p):
    """P.table for the named sets only (for our five models P.table also holds the three later sets); extra may add columns to the photos x models array of a place."""
    T = P.table(pub, arm, models, any(s in SEVEN for s in sets)); assert all(T[s] for s in sets); return {s: [extra(p) for p in T[s]] for s in sets}


@functools.lru_cache(None)
def every(n):
    """All draws of n places out of n: weights (draws x places) and the chance of each."""
    C = np.array([np.diff((-1, *c, 2*n-1))-1 for c in itertools.combinations(range(2*n-1), n-1)]); f = np.array([math.factorial(i) for i in range(n+1)], float); return C/n, f[n]/f[C].prod(1)/float(n)**n


def draw(n, g, m=10000):
    return g.multinomial(n, np.full(n, 1/n), size=m)/n


def ends(v, p=None):
    """2.5 and 97.5% points of the rows of v; p: chance of each row. Rows without a value are skipped."""
    if p is None: return np.nanpercentile(v, [2.5, 97.5], 0)
    out = []
    for x in np.asarray(v).reshape(len(p), -1).T:
        k = np.isfinite(x); o = np.argsort(x[k]); q = np.cumsum(p[k][o]); out.append([x[k][o][np.searchsorted(q, z*q[-1])] for z in (.025, .975)])
    return np.array(out).T


def errors(T, g, m=10000):
    """{set: mean |e| per model, row 0 = the data, then one row per draw}. Photos equal in a place, places equal in a set."""
    A = {s: np.array([np.abs(p).mean(0) for p in v]) for s, v in T.items()}; return {s: np.vstack([a.mean(0), draw(len(a), g, m)@a]) for s, a in A.items()}


def cut(E, new, old, sets=None):
    """Gain of column new over column old, sets equal, with interval."""
    M = np.mean([E[s] for s in sets or E], 0); x = 100*(1-M[:, new]/M[:, old]); return (x[0], *ends(x[1:]))


def cut_exact(v, new, old):
    A = np.array([np.abs(p).mean(0) for p in v]); W, p = every(len(A)); f = lambda D: 100*(1-D[..., new]/D[..., old]); return (f(A.mean(0)), *ends(f(W@A), p).ravel())


def lines(X, W):
    """P.two_lines for many weightings of the places at once: c, c_place, rank correlation, cut against pooled error, better line, first line, second line. One place alone has no c_place and no rank correlation."""
    a, b = X.T; aa, bb, ab, ma, mb = W@(a*a), W@(b*b), W@(a*b), W@a, W@b; A, B, V = np.sqrt(aa), np.sqrt(bb), np.sqrt(W@(X.mean(1)**2)); R = lambda x: W@((x[None] < x[:, None])*1.+(x[None] <= x[:, None])).T
    ra, rb = R(a), R(b); m = lambda x: (W*x).sum(1, keepdims=True); ra, rb = ra-m(ra), rb-m(rb); rho = m(ra*rb)/np.sqrt(m(ra*ra)*m(rb*rb)); one = W.max(1) > 1-1e-9
    return np.c_[2*ab/(aa+bb), np.where(one, np.nan, 2*(ab-ma*mb)/(aa+bb-ma**2-mb**2)), np.where(one, np.nan, rho[:, 0]), 100*(1-V/np.sqrt((aa+bb)/2)), 100*(1-V/np.minimum(A, B)), 100*(1-V/A), 100*(1-V/B)]


def two(X, g, exact=False):
    """Seven values of P.two_lines with intervals and the state under the three conditions, without ruler correction."""
    v = P.two_lines(X); W, p = every(len(X)) if exact else (draw(len(X), g), None); d = ends(lines(X, W), p); return [(x, *y) for x, y in zip(v, d.T)], 'refuted' if min(d[1][:2]) < .25 else 'hold' if min(d[0][:3]) >= .15 else 'open'


def pair(T, a=(0, 1), b=(2, 3)):
    """{set: places x 2 lines}, a line = mean of its members (columns) over the photos of the place."""
    return {s: np.array([[p[:, list(a)].mean(), p[:, list(b)].mean()] for p in v]) for s, v in T.items()}


def A5(pub, g):
    print('A5. PAIRS OF MODELS BY THE GAIN OF SECTION 3.1. Seven benchmarks [E], unknown camera, 19 published runs = 171 pairs (eight small sizes and the old Depth Pro are in). Average of the pair in ln depth against its better member; better = lower size error over the seven sets, known only afterwards.')
    ij = lambda R: np.array(list(itertools.combinations(range(len(R)), 2))).T
    def show(R, what):
        n = len(R); i, j = ij(R); T = table(pub, 'U', R, SEVEN, lambda p: np.c_[p, (p[:, i]+p[:, j])/2]); E = errors(T, g, 4000); M = np.mean(list(E.values()), 0); lo = np.where(M[0, i] <= M[0, j], i, j); G = 100*(1-M[:, n:]/M[:, lo]); x = G.mean(1); H = 100*(1-M[:, n:]/np.minimum(M[:, i], M[:, j])).mean(1); up = (G > 0).sum(1)
        print(f'{what}: {len(i)} pairs, mean gain {ci((x[0], *ends(x[1:])))} (better member named once), {ci((H[0], *ends(H[1:])))} (named again in every draw); ahead of the better member {up[0]} [{", ".join(f"{q:.0f}" for q in ends(up[1:]))}] of {len(i)}; gain of a pair runs from {G[0].min():.1f} to {G[0].max():.1f}'); return T
    T = show(RUNS, 'all 19 runs'); show([r for r in RUNS if r not in SMALL], 'without the eight small sizes'); show([r for r in RUNS if r not in SMALL+['depth_pro']], 'and without the old Depth Pro'); show([M2, MA, FG, UD, UK], 'the five models of section 3.2')
    n = 19; i, j = ij(RUNS); F = {s: np.abs(np.concatenate(v)).mean(0) for s, v in T.items()}; f = np.mean(list(F.values()), 0); g1 = 100*(1-f[n:]/np.minimum(f[i], f[j])); old = np.mean([100*(1-x[n:]/np.minimum(x[i], x[j])) for x in F.values()], 0); L = {s: np.mean([np.abs(p).mean(0) for p in v], 0) for s, v in T.items()}; mix = np.mean([100*(1-x[n:]/np.minimum(x[i], x[j])) for x in L.values()], 0); l = np.mean(list(L.values()), 0)
    print(f'where the 9.5 comes from: photos equal within a set and the better member picked again on every set, ratios averaged over sets {old.mean():.2f} ({(old > 0).sum()} pairs ahead); places equal, still picked per set {mix.mean():.2f}; photos equal, picked once {g1.mean():.2f} ({(g1 > 0).sum()} pairs ahead). So the picking per set makes the 9.5, not the counting of places.\nmean size error: the old Depth Pro {t(l[RUNS.index("depth_pro")], 3)}, mean of the other 18 {t(np.delete(l[:n], RUNS.index("depth_pro")).mean(), 3)} (places equal, as in section 3.1)')
    print('check: .2 worse, 95 of 171 ahead; photos equal 1.2 worse, 91 ahead; ten pairs of the five models 6.0 better; .282 against .156. All agree')


def A8(pub, g):
    print('A8. OVER MOGE-2 WITH THE TRUE CAMERA FOR BOTH, set by set [P]')
    T = table(pub, 'K', [UK, UD, M2], THREE); E = errors(T, g)
    for i, m in enumerate((UK, UD)): print(f'{NAME[m]}: '+'; '.join(f'{s} ({len(T[s])} places) {ci(cut(E, i, 2, [s]))}' for s in ('ZEDD', 'RELLIS-3D'))+f'; FIORD (4 places) exact {ci(cut_exact(T["FIORD"], i, 2))}; ZEDD and FIORD together {ci(cut(E, i, 2, ["ZEDD", "FIORD"]))}')
    print('check: UniDepthV2-L ZEDD 10.4 [-18.6, 33.8], FIORD -54.1 [-95.0, -.8]; together UniK3D -17.2 [-46.1, 11.0], UniDepthV2 -2.4 [-28.5, 21.2]')


def A13(pub, g):
    R = [json.loads(l) for l in open(f'{ROOT}/EXPERIMENT_LEDGER.jsonl')]; X = [r for r in R if re.match(r'X\d', r['id'])]; no = [r['id'] for r in X if not r['registered']]; end = {}; [end.setdefault(r['status'].split(',')[0].split(':')[0], []).append(r['id']) for r in X]
    print(f'A13. LATER SEARCH. EXPERIMENT_LEDGER.jsonl holds {len(R)} rows; named X (the later search): {len(X)}; marked "registered" (rule fixed first): {len(X)-len(no)}; not: {", ".join(no)}. Stopped or not read: {", ".join(r["id"] for r in X if re.match("stopped|not read", r["status"], re.I))}. Description or number without a mark: {", ".join(r["id"] for r in X if r["status"] in ("described", "number only"))}.\ncheck: 22 of 23, only X7.CAMERA is not')


def A17(pub, g):
    print('A17. EXACT INTERVALS FOR THE SETS OF TABLE 4 WITH FEW PLACES. set (places), draws listed | c | c_place | rank correlation | cut against: pooled error | better line | MoGe line | Uni line | state')
    for arm in 'UK':
        print(CAM[arm]+', ETH3D and HAMMER [E], FIORD [P]'); D = pair(table(pub, arm, [M2, MA, UD, UK], TEN))
        for s in FEW: X = D[s]; q, z = two(X, g, True); r, _ = two(X, g); print(f'{s} ({len(X)}), {len(every(len(X))[1])} | '+' | '.join(ci(x, 2) for x in q[:3])+' | '+' | '.join(ci(x) for x in q[3:])+f' | {z}\n   the same with 10,000 random draws: c_place {ci(r[1], 2)}, better line {ci(r[4])}')
        if arm == 'U':
            Q = {s: two(X, g, s in FEW)[0][1] for s, X in D.items()}; print('A9. c_place, unknown camera: interval includes 0 on '+', '.join(s for s, q in Q.items() if q[1] <= 0 <= q[2])+'; lower end below the bar of .15 of section 4.2 (upper end not below .25) on '+', '.join(s for s, q in Q.items() if q[1] < .15 and q[2] >= .25))
    print('check: HAMMER c_place .77 [.04, .94]; against the better line HAMMER [-52.5, 19.5], FIORD [-66.4, 41.6], ETH3D [-97.3, 19.2]; A9: open on four sets, DIODE, ETH3D, RELLIS-3D, FIORD. That is right for "interval includes 0"; by the bar of .15 HAMMER is a fifth')


@functools.lru_cache(None)
def network():
    """Stored errors of the trained network: columns MoGe-2 (our run), MoGe-2 plus the constant, three random starts."""
    v = json.load(open(f'{ROOT}/results/r4_C1/verdict.json')); T = {}
    for s in SEVEN+THREE:
        d = {}; [d.setdefault(r['site'], []).append([r['old'], r['old']+v['shift'], *r['new']]) for r in c1.rows([f'{ROOT}/results/r4_C1/runs/b{i}/panel/{s}.jsonl' for i in range(3)], lambda r: True)[s]]; T[s] = [np.array(x) for x in d.values()]
    return T, v


def net_errors(g):
    return {s: np.c_[e[:, :2], e[:, 2:].mean(1)] for s, e in errors(network()[0], g).items()}


def A18(pub, g):
    T, v = network(); E = net_errors(g); print('A18. THE TRAINED NETWORK ON THE THREE LATER SETS [P], unknown camera, mean of three random starts. set (places) | over MoGe-2 | over MoGe-2 plus the constant .0407 | the constant alone over MoGe-2')
    for s in THREE:
        A = np.array([np.abs(p).mean(0) for p in T[s]]); A = np.c_[A[:, :2], A[:, 2:].mean(1)]; assert abs(cut(E, 2, 0, [s])[0]-v['fresh'][s]['gain'][0]) < 1e-9
        if s == 'FIORD': W, p = every(4); f = lambda D, a, b: 100*(1-D[..., a]/D[..., b]); q = [(f(A.mean(0), a, b), *ends(f(W@A, a, b), p).ravel()) for a, b in ((2, 0), (2, 1), (1, 0))]
        else: q = [cut(E, a, b, [s]) for a, b in ((2, 0), (2, 1), (1, 0))]
        print(f'{s} ({len(A)}{", exact" if s == "FIORD" else ""}) | '+' | '.join(map(ci, q))+f' | stored, over MoGe-2: {ci(v["fresh"][s]["gain"])}')
    print('check: RELLIS-3D 2.4 [-6.8, 11.3]; over the constant ZEDD 22.1 [13.4, 30.1], RELLIS-3D -17.9 [-28.9, -7.8], FIORD -38.5 [-76.1, -1.0]. The -1.0 comes from the constant cut to .0407 (-.96); the stored one, .040744, gives -.93')


def A19(pub, g):
    E = net_errors(g); six = [s for s in SEVEN if s != 'KITTI']; d = json.load(open(f'{ROOT}/reports/figures/c1_sets.json'))['averages']['Without KITTI']; print('A19. SIX BENCHMARKS WITHOUT KITTI [E], unknown camera, our run of MoGe-2')
    for n, a, b, k in (('trained network over MoGe-2', 2, 0, 'c1'), ('the constant alone over MoGe-2', 1, 0, 'constant_alone'), ('trained network over MoGe-2 plus the constant', 2, 1, 'over_constant')): q = cut(E, a, b, six); assert abs(q[0]-d[k][0]) < 1e-9; print(f'{n}: {ci(q)} | stored {ci(d[k])}')
    print('check: 3.4; 4.6; -1.2 [-7.0, 3.8]')


def A22(pub, g):
    R = open(f'{ROOT}/experiments/X6_claim1/REVIEW_code.md').read(); L = open(f'{ROOT}/experiments/X6_claim1/LEAD_RULING_settings.md').read(); a = re.search(r'UniK3D: cut 380 px wide mean (-\.\d+), rms (\.\d+); 816 px mean (-\.\d+), rms (\.\d+)', R); b = re.search(r'UniDepthV2: 380 px mean (-\.\d+), rms (\.\d+); 816 px mean (\+\.\d+), rms (\.\d+)', R)
    assert 'on 32 exposed photos (16 DDAD, 16 Argoverse 2), camera unknown' in R and f'UniK3D by {a[1][1:]} on average in ln depth, UniDepthV2 by {b[1][1:]}' in L
    print(f"A22. MAKERS' DEFAULTS MINUS OUR SETTINGS, ln depth. Stored record only (REVIEW_code.md, LEAD_RULING_settings.md); the errors per photo were not kept, so no interval and no recount. 32 exposed photos (16 DDAD, 16 Argoverse 2) [E], unknown camera. 380 pixels wide: UniK3D mean {a[1]}, root mean square {a[2]}; UniDepthV2 {b[1]}, {b[2]}. 816 pixels: UniK3D {a[3]}, {a[4]}; UniDepthV2 {b[3]}, {b[4]}. 1516 pixels: 0.\ncheck: .086 and .035 nearer")


def B3(pub, g):
    print('B3. TWO UNRELATED LINES WITH A COMMON OFFSET. Made-up numbers, no data set, no camera. c for endless places = offset^2 / (offset^2 + scatter^2); then the mean of c over 20,000 made-up sets of 75 places, with the range of the middle 95%')
    for r in (0, .5, 1.): x = g.standard_normal((20000, 2, 75))+r; c = 2*(x[:, 0]*x[:, 1]).mean(1)/(x**2).mean(2).sum(1); print(f'offset {r:.1f} x scatter: {t(r*r/(1+r*r))}; made-up {t(c.mean())} [{t(ends(c)[0])}, {t(ends(c)[1])}]')
    print('check: .20 and .50')


def fitted(E, idx, w):
    """Mean |e + k| per draw, k fitted on the other six sets in the same draw (weighted median). idx: set of each photo, w: draws x photos, every set sums to 1. Also the constants of row 0."""
    o = np.argsort(-E); W = w[:, o]; out = np.zeros(len(w)); k0 = []
    for j in range(7): c = np.cumsum(W*(idx[o] != j), 1); k = -E[o][(c >= c[:, -1:]/2).argmax(1)]; i = idx == j; out += (w[:, i]*np.abs(E[i]+k[:, None])).sum(1)/7; k0.append(k[0])
    return out, k0


def own(pub, g, runs, m):
    T = table(pub, 'U', runs, SEVEN); idx = np.concatenate([np.full(sum(map(len, v)), j) for j, v in enumerate(T.values())]); w = np.hstack([np.repeat(np.vstack([np.ones(len(v))/len(v), draw(len(v), g, m)])/[len(p) for p in v], [len(p) for p in v], 1) for v in T.values()])
    X = np.concatenate([np.concatenate(v) for v in T.values()]); raw = np.array([(w*np.abs(X[:, i])).sum(1)/7 for i in range(len(runs))]); return raw, *zip(*[fitted(X[:, i], idx, w) for i in range(len(runs))])


def B4(pub, g):
    print('B4. THE CONSTANT, seven benchmarks [E], published run of MoGe-2'); f = lambda p: np.c_[p, p+K]
    for arm in 'UK': E = errors(table(pub, arm, [M2], SEVEN, f), g); print(f'{CAM[arm]}, MoGe-2 plus .0407 over MoGe-2: {ci(cut(E, 1, 0))}; size error {t(np.mean([e[0, 0] for e in E.values()]), 3)} to {t(np.mean([e[0, 1] for e in E.values()]), 3)}')
    raw, fit, k = own(pub, g, [M2], 10000); x = 100*(1-fit[0]/raw[0]); print(f'unknown camera, constant fitted on the other six benchmarks ({min(k[0]):+.4f} to {max(k[0]):+.4f}), fitted again in every draw: {ci((x[0], *ends(x[1:])))}')
    v = network()[1]; S = c1.rows([f'{ROOT}/results/r4_C1/runs/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'stop'); T = [r for r in csv.DictReader(open(f'{ROOT}/reports/c1_training_data.csv')) if r['family'] == 'Total'][0]; assert abs(c1.shift(S)-v['shift']) < 1e-12
    print(f'where .0407 comes from: {c1.shift(S):.4f} fitted again on the {sum(len({r["site"] for r in R}) for R in S.values())} places used to stop the training of the network, {len(S)} families equal (record: {T["sites_stop"]} places); our own run of MoGe-2, unknown camera, over MoGe-2: {ci(v["shift_alone"]["gain"])} (stored)\ncheck: 7.9 [5.4, 10.7]; raised by 15.3; 4.2 [.8, 8.7]; 165 places')


def B5(pub, g):
    raw, fit, k = own(pub, g, RUNS, 4000); G = {}; print('B5. EVERY MODEL WITH ITS OWN CONSTANT, fitted on the other six benchmarks and again in every draw (4,000). Seven benchmarks [E], unknown camera. Gain over MoGe-2 with its own constant | over plain MoGe-2')
    for i, r in enumerate(RUNS[1:], 1): x = 100*(1-fit[i]/fit[0]); y = 100*(1-raw[i]/raw[0]); G[r] = (x[0], *ends(x[1:])); print(f'{NAME.get(r, r)}: {ci(G[r])} | {ci((y[0], *ends(y[1:])))} | own constants {min(k[i]):+.3f} to {max(k[i]):+.3f}')
    print(f'interval above 0: {", ".join(NAME.get(r, r) for r in G if G[r][1] > 0)} ({sum(q[1] > 0 for q in G.values())} of {len(G)})\ncheck: three do; UniK3D-L 10.2 [.4, 19.3] (record of K42, 2,000 draws). Its lower end lies at 0 within the noise of the draws, see B5b')


def B5b(pub, g):
    x = np.concatenate([(lambda f: 100*(1-f[1]/f[0]))(own(pub, g, [M2, UK], 5000)[1]) for _ in range(8)]).reshape(8, -1); d = x[:, 1:]; b = [ends(r)[0] for r in d.reshape(20, 2000)]
    print(f'B5b. THE EDGE CASE OF B5, many draws. UniK3D-L over MoGe-2, both with their own constant, seven benchmarks [E], unknown camera: {ci((x[0, 0], *ends(d.ravel())), 2).replace("[.", "[0.")} from {d.size:,} draws; {100*(d < 0).mean():.2f}% of the draws lie below 0 (the limit is 2.5). With 2,000 draws, as in the record, the lower end runs from {min(b):.1f} to {max(b):.1f} and is below 0 in {sum(q < 0 for q in b)} of 20 repeats')


def B6(pub, g):
    T = table(pub, 'U', [M2, MA, UD, UK], TEN); D = pair(T); R = {}; f = lambda q: ci((q[0], *ends(q[1:])))
    for s, X in D.items(): W = np.vstack([np.full(len(X), 1/len(X)), draw(len(X), g)]); R[s] = np.sqrt(np.c_[W@X**2, W@X.mean(1)**2])
    lead = lambda S, i: (lambda M: 100*(1-M[:, 2]/M[:, i]))(np.mean([R[s] for s in S], 0)); m = np.mean([R[s] for s in R], 0)[0]; print(f'B6. THE AVERAGE OF THE TWO LINES AGAINST ONE LINE. Ten exposed sets [E, P], unknown camera. Mean over sets of the root mean square error: average {t(m[2], 3)}, MoGe line {t(m[0], 3)}, Uni line {t(m[1], 3)}')
    print(f'lower than the MoGe line by {f(lead(R, 0))}, than the Uni line by {f(lead(R, 1))}\nby point value the MoGe line alone is better than the average on {sum(R[s][0, 0] < R[s][0, 2] for s in R)} of 10 sets ({", ".join(s for s in R if R[s][0, 0] < R[s][0, 2])}), the Uni line alone on {sum(R[s][0, 1] < R[s][0, 2] for s in R)} ({", ".join(s for s in R if R[s][0, 1] < R[s][0, 2])}); the MoGe line is better than the Uni line on {sum(R[s][0, 0] < R[s][0, 1] for s in R)}')
    [print(f'over the {n} line with one set left out: '+'; '.join(f'without {s} {f(lead([q for q in R if q != s], i))}' for s in R)) for i, n in enumerate(('MoGe', 'Uni'))]
    E = errors({s: [np.c_[p[:, :2].mean(1), p[:, 2:].mean(1), p.mean(1)] for p in v] for s, v in T.items()}, g); q = [cut(E, 2, 0, [r for r in E if r != s]) for s in E]; print(f'by the gain of section 3.1 (mean |e| per photo) the average gains {ci(cut(E, 2, 0))} over the MoGe line and {ci(cut(E, 2, 1))} over the Uni line; over the MoGe line with one set left out the lowest lower end is {min(x[1] for x in q):.1f}\ncheck: 9.8 [2.1, 19.2]; includes 0 without KITTI, ZEDD or iBims-1; six of ten')


def B7(pub, g):
    names = [UK, FG, UD, MA, M2, 'ensemble']; print('B7. THE FIXED AVERAGE OF FOUR AGAINST ITS OWN MEMBERS [P]. A minus sign = the average has more error'); E = {a: errors(table(pub, a, names, THREE), g) for a in 'UK'}
    print(f'true camera, ZEDD, RELLIS-3D and FIORD, over UniDepthV2-L: {ci(cut(E["K"], 5, 2))}'); [print(f'unknown camera, RELLIS-3D (20 places), over {NAME[m]}: {ci(cut(E["U"], 5, i, ["RELLIS-3D"]))}') for i, m in enumerate(names[:4])]
    block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{ROOT}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt'))}; order = list(dict.fromkeys(block[i] for i in sorted(block))); T = table(pub, 'U', names, THREE)['RELLIS-3D']; F = {}; assert len(order) == len(T) and [len(p) for p in T] == [list(block.values()).count(o) for o in order]
    [F.setdefault(o.split('_')[0], []).append(np.abs(p).mean(0)) for o, p in zip(order, T)]; M = np.array(list(F.values())).mean(1); W, p = every(len(F)); h = lambda D, i: 100*(1-D[..., 5]/D[..., i]); print(f'RELLIS-3D: {len(order)} blocks of time from {len(F)} drives')
    print('the same with the five drives redrawn instead of the 20 blocks, exact: '+'; '.join(f'over {NAME[m]} {ci((h(M.mean(0), i), *ends(h(W@M, i), p).ravel()))}' for i, m in enumerate(names[:4]))+'\ncheck: 26.7 [16.7, 39.4] worse; 23.5 [6.9, 43.9] and 27.9 [8.2, 50.2] more error; 20 blocks from 5 drives')


def B8(pub, g):
    print('B8. THE THREE CONDITIONS ON THE TEN EXPOSED SETS [E, P], as they are, without ruler correction; exact intervals for the three sets with few places. set | c | c_place | rank correlation | state')
    for arm in 'UK':
        print(CAM[arm]); S = {}
        for s, X in pair(table(pub, arm, [M2, MA, UD, UK], TEN)).items(): q, S[s] = two(X, g, s in FEW); print(f'{s} ({len(X)}) | '+' | '.join(ci(x, 2) for x in q[:3])+f' | {S[s]}')
        print('. '.join(f'{k} {sum(z == k for z in S.values())}: '+', '.join(s for s in S if S[s] == k) for k in ('hold', 'refuted', 'open')))
    print('check: true camera hold iBims-1, ZEDD, RELLIS-3D; refuted NYUv2, KITTI, DDAD, DIODE. Unknown camera four hold, two refuted')


def B9(pub, g):
    print('B9. ONE MEMBER LEFT OUT, unknown camera. Lines as in section 3.2, no ruler correction'); T = table(pub, 'U', [M2, MA, UD, UK], TEN); V = {'both members': ((0, 1), (2, 3)), 'without MoGe-2': ((1,), (2, 3)), 'without MetricAnything': ((0,), (2, 3)), 'without UniDepthV2-L': ((0, 1), (3,)), 'without UniK3D-L': ((0, 1), (2,))}; Z = {}
    print('mean error on RELLIS-3D, places equal: '+', '.join(f'{NAME[m]} {P.sign(np.mean([p[:, i].mean() for p in T["RELLIS-3D"]]), 2)}' for i, m in enumerate((M2, MA, UD, UK))))
    for n, (a, b) in V.items():
        D = pair(T, a, b); Q = {s: two(X, g, s in FEW) for s, X in D.items()}; Z[n] = {s: q[1] for s, q in Q.items()}; [print(f'{s} {k} ({len(D[s])} places), {n}: c {ci(Q[s][0][0], 2)}, c_place {ci(Q[s][0][1], 2)}, rank correlation {ci(Q[s][0][2], 2)}, state {Q[s][1]}') for s, k in (('RELLIS-3D', '[P]'), ('DDAD', '[E]'))]
    for n in list(V)[1:]: print(f'all ten sets [E, P], {n}: state changes on '+(', '.join(f'{s} ({Z["both members"][s]} to {Z[n][s]})' for s in T if Z[n][s] != Z['both members'][s]) or 'none'))
    print('check: c -.24; .90 [.75, .98] without MoGe-2; -.78 [-.89, -.65] without MetricAnything; c_place .35, .35, .34')


def B9b(pub, g):
    print('B9b. HOW CLOSE THE STATES OF B9 LIE TO THEIR LIMIT, unknown camera. Named are the cases of part B9 in which another state is less than .01 away; the sets with exact intervals are left out'); T = table(pub, 'U', [M2, MA, UD, UK], TEN); V = {'all four models': ((0, 1), (2, 3)), 'without MoGe-2': ((1,), (2, 3)), 'without MetricAnything': ((0,), (2, 3)), 'without UniDepthV2-L': ((0, 1), (3,)), 'without UniK3D-L': ((0, 1), (2,))}
    for n, (a, b) in V.items():
        for s, X in pair(T, a, b).items():
            if s in FEW: continue
            r = np.array([(lambda d: [d[0][:3].min(), d[1][:2].min()])(ends(lines(X, draw(len(X), g)))) for _ in range(2)]).mean(0)      # lowest of three lower ends (.15 needed to hold), lower of two upper ends (below .25 refutes)
            if abs(r[1]-.25) < .01 or r[1] >= .25 and abs(r[0]-.15) < .01: d = np.array([ends(lines(X, draw(len(X), g)))[:, :3] for _ in range(20)]); k = int(d[:, 0].mean(0).argmin()); print(f'{s} ({len(X)} places), {n}: lowest lower end {t(d[:, 0].min(1).mean(), 3)} ({("c", "c_place", "rank correlation")[k]}), mean of 20 repeats of 10,000 draws, {t(d[:, 0].min(), 3)} to {t(d[:, 0].min(1).max(), 3)}; below .15 in {int((d[:, 0].min(1) < .15).sum())} of 20; lower upper end of c and c_place {t(d[:, 1, :2].min(1).mean(), 3)}')


def B10(pub, g):
    print('B10. MODELS OF DIFFERENT LINES, IMAGE ENCODER OF THE SAME FAMILY OR NOT. Mean correlation of signed errors inside a set, photos equal, seven benchmarks [E]')
    enc = dict(moge2='v2', moge3='v2', metricanything_pointmap='v2', foundationgeo='v3', unidepth_v2='v2', unik3d='v2', depth_pro='v2', depthpro2='v3', metricanything_depthmap='v3', metric3d_v2='v2', da3_metric='v2', depthvlm='other'); line = dict(moge2='M', moge3='M', metricanything_pointmap='M', foundationgeo='F', unidepth_v2='U', unik3d='U', depth_pro='D', depthpro2='D', metricanything_depthmap='M', metric3d_v2='3', da3_metric='T', depthvlm='V'); always = ('metric3d_v2', 'metricanything_depthmap')
    for arm, few in ('U', 1), ('K', 0), ('K', 1):
        use = [m for m in enc if not few or m not in always+('da3_metric', 'depthvlm')]; E = [P.published(pub, m+('_withK' if arm == 'K' and m not in always else '')) for m in use]; T = {}; [T.setdefault(k[0], {}).setdefault(P.place(*k), []).append([e[k] for e in E]) for k in sorted(set.intersection(*map(set, E)))]; n = len(use); C = np.zeros((5001, n, n))
        for s, v in T.items():
            X = [np.array(x) for x in v.values()]; X = [x-np.concatenate(X).mean(0) for x in X]; w = np.vstack([np.full(len(X), 1/len(X)), draw(len(X), g, 5000)])*len(X); N, S, Q = w@[len(x) for x in X], w@np.array([x.sum(0) for x in X]), w@np.array([(x.T@x).ravel() for x in X]); Q = Q.reshape(-1, n, n)/N[:, None, None]-np.einsum('di,dj->dij', S, S)/N[:, None, None]**2; d = np.sqrt(np.einsum('dii->di', Q)); C += Q/d[:, :, None]/d[:, None, :]/7
        O = {k: [(i, j) for i, j in itertools.combinations(range(n), 2) if line[use[i]] != line[use[j]] and (enc[use[i]] == enc[use[j]]) == k] for k in (True, False)}; M = {k: np.mean([C[:, i, j] for i, j in v], 0) for k, v in O.items()}; q = lambda x: ci((x[0], *ends(x[1:])), 2); B = []
        for _ in range(4000):
            c = g.integers(n, size=n); z = {k: [C[0, i, j] for i, j in itertools.combinations(c, 2) if line[use[i]] != line[use[j]] and (enc[use[i]] == enc[use[j]]) == k] for k in O}; B.append(np.mean(z[True])-np.mean(z[False]) if z[True] and z[False] else np.nan)
        print(f'{CAM[arm]}, {n} models: same family {q(M[True])} over {len(O[True])} pairs, other family {q(M[False])} over {len(O[False])} pairs; difference {q(M[True]-M[False])} with places redrawn, [{", ".join(t(x) for x in ends(np.array(B)))}] with models redrawn')
    print('check: unknown .44 against .47, true .47 against .43, no interval. The order does not turn because of the camera: with the same eight models it stays; the four models added with the true camera turn it')


def B11(pub, g):
    ms = [M2, MA, UK, FG, DP, DPH]; E = {a: errors(table(pub, a, ms, SEVEN), g) for a in 'UK'}; no = lambda s: [q for q in SEVEN if q != s]; print('B11. THE FIVE LEADS OVER MOGE-2, benchmarks [E]. model | unknown camera, seven sets | unknown camera, without KITTI | true camera for both, seven sets | true camera for both, without KITTI')
    for i, m in enumerate(ms[1:], 1): print(f'{NAME[m]} | '+' | '.join(ci(cut(E[a], i, 0, s)) for a in 'UK' for s in (None, no('KITTI'))))
    print('Depth Pro 2 largest over MoGe-2, true camera for both, one set left out: '+'; '.join(f'without {s} {ci(cut(E["K"], 5, 0, no(s)))}' for s in SEVEN)+'\ncheck: without KITTI and without camera UniK3D -.8, FoundationGeo -4.3, Depth Pro 2 L -1.4; largest Depth Pro 2 with the true camera 16.4 [2.2, 28.1] without KITTI, -5.9 [-15.3, 2.8] without HAMMER')


def B12(pub, g):
    L = [[0, 1, 2], [3, 4], [5], [6, 7]]; ms = [M2, 'moge3', MA, UD, UK, FG, 'depth_pro', DP, DPH]; S = [c for k in range(1, 5) for c in itertools.combinations(range(4), k)]; f = lambda p: np.c_[p, np.stack([np.mean([p[:, L[l]].mean(1) for l in c], 0) for c in S], 1)]
    T = {s: [q for p in v for q in (np.split(p, len(p)) if s in ('NYUv2', 'DDAD') else [p])] for s, v in table(pub, 'U', ms, SEVEN, f).items()}; M = np.mean(list(errors(T, g, 4000).values()), 0); n = len(ms); N = {k: M[:, [n+i for i, c in enumerate(S) if len(c) == k]].mean(1) for k in range(1, 5)}; q = lambda x, d=3: ci((x[0], *ends(x[1:])), d)
    print('B12. TABLE 3 COUNTING (every photo of NYUv2 and DDAD is its own place), seven benchmarks [E], unknown camera\naverage of 1, 2, 3, 4 lines: '+', '.join(q(N[k]) for k in N)); [print(f'{NAME.get(m, m)} alone: {q(M[:, i])}; minus three averaged lines {q(M[:, i]-N[3])}') for i, m in enumerate(ms) if m in (DPH, MA)]
    print(f'gain of three averaged lines over Depth Pro 2 largest alone: {q(100*(1-N[3]/M[:, 8]), 1)}; of all four lines: {q(100*(1-N[4]/M[:, 8]), 1)}\ncheck: MetricAnything .112, largest Depth Pro 2 .108, three lines .107')


def STORED(pub, g):
    print('STORED. NUMBERS OF OTHER CORRECTIONS, copied from records, not recounted'); r = lambda f, p: re.search(p, open(f'{ROOT}/{f}').read())
    j = json.load(open(f'{ROOT}/results/r4_B/score/b2_qwen_stage1.json')); print(f'A20. second language model, 100 photos from ten sets [E, P], unknown camera: answered {100*j["coverage"]:.0f}%, spread {ci((j["ratio"], *j["ratio_ci"]), 2)}, correlation {ci((j["corr"], *j["corr_ci"]), 2)}')
    m = r('CURRENT_STATE.md', r'33 of 51 tested, 26 killed, 5 inconclusive, 1 invalid, 1 dropped after surviving'); print(f'B13. first round of ideas [E]: {m[0]}')
    m = r('experiments/X8/K50/RESULT.md', r'it held the true share in (\d+) to (\d+)% of made-up worlds'); print(f'B16. small network with another encoder, coverage of its interval in made-up worlds: {m[1]} to {m[2]}%')
    m = r('experiments/X6_claim1/PROTOCOL.md', r'all lasers 2% too long gave τ_total (\.\d+) against a true error of (\.\d+)'); k = r('experiments/X6_claim1/PROTOCOL.md', r'(\d+) of the (\d+) scored truck places have no ruler scene within 5 km'); w = r('experiments/X6_claim1/PROTOCOL.md', r'covers the true value in only about (\.\d+) of made-up worlds if a few places are bad'); print(f'B1, first part only. made-up trucks, all lasers 2% too long: bound {m[1]}, true error {m[2]}; {k[1]} of {k[2]} truck places without a ruler scene within 5 km; bounds held in about {w[1]} of made-up worlds with a few bad places. The second part of B1 waits.')
    print('B14 (20 runs, 12 with and 8 without the true camera; 90% of the pixels) and all of A7 stand in [1] and in no record of ours: not counted here.')


PARTS = {f.__name__: f for f in (A5, A8, A13, A17, A18, A19, A22, B3, B4, B5, B5b, B6, B7, B8, B9, B9b, B10, B11, B12, STORED)}


def main(argc: int, *argv: str) -> int:
    np.seterr(all='ignore'); g = np.random.default_rng(0); X = g.normal(.1, .2, (9, 2)); i = g.integers(9, size=(50, 9)); W = np.array([np.bincount(k, minlength=9)/9 for k in i]); assert np.allclose(lines(X, W), [P.two_lines(X[k]) for k in i], atol=1e-9); assert abs(every(7)[1].sum()-1) < 1e-12 and [len(every(n)[1]) for n in (4, 7, 10)] == [35, 1716, 92378]
    for k in argv[2:] or PARTS: s = time.time(); PARTS[k](argv[1], np.random.default_rng(SEED)); print(flush=True); print(k, f'{time.time()-s:.0f} s', file=sys.stderr)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
