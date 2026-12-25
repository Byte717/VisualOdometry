"""E28 (SPEC.md 4.4 of X12): numbers of reports/PAPER_DRAFT.md that contain DIODE, printed again without DIODE. Exposed photos, stored records only; no model is run, no depth is opened.
usage: python code/x12/e28_without_diode.py            under a minute, prints to the screen, writes nothing
Why: the right focal length of DIODE is not settled (886.81 or 1321.38 px). Published runs with the true camera most likely used 1321.38. This is no new test and no new mark: same photos, same definitions, one set left out.
Inputs: results/dimed_errors/errors_44runs.npz (per-photo errors of the 44 public runs of [1], three locked ETH3D scenes not in it; LOCAL FILE, not in git, sha256 checked), and, in git, experiments/R2/gate1_records/*.jsonl.gz,
experiments/R2/block_d.json, experiments/R4_final/A_lens/result_repaired.json, experiments/X4/K40/result.json, results/r4_C1/runs/b*/panel/*.jsonl, results/r4_C1/verdict.json.
e = median ln(predicted / true) of a photo, raw, nothing rescaled. Gain = cut in mean |e| in %. Interval: 95%, whole places redrawn 10,000 times, sets kept fixed; the same draws with and without DIODE.
Counting P: photos equal in a place, places equal in a set. Counting F: photos equal in a set. Counting T: as P, but every photo of NYUv2 and DDAD is its own place. Sets always equal."""
import collections
import gzip
import hashlib
import itertools
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); SHA = '3a4c1fb53e95c176'; SEED, DRAWS = 20261223, 10000
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; SIX = [s for s in SEVEN if s != 'DIODE']; THREE = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}; LOCKED = ('delivery_area', 'pipes', 'terrace')
M2, MA, FG, UD, UK, DP1, DP, DPH = 'moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depth_pro', 'depthpro2', 'depthpro2_h'; CONST = json.load(open(f'{ROOT}/results/r4_C1/verdict.json'))['shift']
OTHER = [DPH, MA, UK, FG, DP, UD, 'moge2_vitl_normal', 'moge3', 'moge3_vitg', DP1, 'moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits', 'depthpro2_b', 'depthpro2_s']; NAMED = OTHER[:6]
FIXED8 = [M2, 'moge3', FG, MA, DP1, DP, UD, UK]; FIVE = [M2, FG, DP, UD, UK]


def read_public():
    p = f'{ROOT}/results/dimed_errors/errors_44runs.npz'; assert hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith(SHA), 'another file'
    z = np.load(p); ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str); assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D']), 'locked scene'
    ok = np.isfinite(z['E']).all(1); block = np.array([str(int(re.findall(r'\d+', f)[-1])//8) if s == 'NYUv2' else str(int(f.split('/')[1])//80) if s == 'DDAD' else p for s, f, p in zip(ds, fn, pl)])
    return {str(r): z['E'][ok, j] for j, r in enumerate(z['runs'])}, ds[ok], block[ok], pl[ok], int((~ok).sum())


def read_three(arm):
    """{set: list of places, each {model: errors}} of the three later sets; only complete photos."""
    out = {}
    for s, g in THREE.items():
        d = collections.defaultdict(dict); pl = {}
        for r in map(json.loads, gzip.open(f'{ROOT}/experiments/R2/gate1_records/{g}.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == arm and r['e_med'] is not None: d[r['id']][m] = r['e_med']; pl[r['id']] = r['scene']
        full = set.union(*[set(v) for v in d.values()]); G = collections.defaultdict(list); [G[pl[i]].append(v) for i, v in d.items() if set(v) == full]; out[s] = [{m: np.array([x[m] for x in v]) for m in full} for v in G.values()]
    return out


def means(X, ds, pl, photos=False, sets=SEVEN):
    """{set: (draws + 1) x columns} of the mean of X; row 0 is the data as it is."""
    out = {}
    for i, s in enumerate(sets):
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); n = j.max()+1; S = np.zeros((n, X.shape[1])); np.add.at(S, j, X[k]); c = np.bincount(j).astype(float)
        W = np.vstack([np.ones(n), np.random.default_rng([SEED, i]).multinomial(n, np.full(n, 1/n), DRAWS)]); out[s] = (W@S)/(W@c)[:, None] if photos else W@(S/c[:, None])/n
    return out


def mean(M, sets): return np.mean([M[s] for s in sets], 0)


def gain(M, new, old, sets):
    m = mean(M, sets); g = 100*(1-m[:, new]/m[:, old]); return g[0], *np.percentile(g[1:], [2.5, 97.5])


def t(q, n=1): return f'{q[0]:.{n}f} [{q[1]:.{n}f}, {q[2]:.{n}f}]'
def value(x): return f'{x[0]:.3f} [{np.percentile(x[1:], 2.5):.3f}, {np.percentile(x[1:], 97.5):.3f}]'


def line(what, printed, a, b): print(f'{what} | {printed} | {a} | {b}')


def best_const(e, ds, pl, sets):
    """The constant with the lowest mean |e + k|, places equal, sets equal (weighted median of -e)."""
    x, w = [], []
    for s in sets:
        k = ds == s; _, j, c = np.unique(pl[k], return_inverse=True, return_counts=True); x.append(-e[k]); w.append(1/c[j]/len(c))
    x, w = np.concatenate(x), np.concatenate(w); o = np.argsort(x); q = np.cumsum(w[o]); return float(x[o][np.searchsorted(q, q[-1]/2)])


def by_lines(E, ds, pl, L):
    """Mean |e| when n lines are averaged. A line = the mean of its members in ln depth; mean over all choices of n lines, choices equal. Returns {choice of lines: column} and the bootstrap."""
    X = {a: np.mean([E[m] for m in v], 0) for a, v in L.items()}; ch = [c for n in range(1, len(L)+1) for c in itertools.combinations(L, n)]
    return ch, means(np.stack([np.abs(np.mean([X[a] for a in c], 0)) for c in ch], 1), ds, pl)


def line_table(B, sets):
    """{n: (error, gain over n - 1 lines)}, each with its draws."""
    ch, M = B; m = mean(M, sets); e = {n: np.mean([m[:, i] for i, c in enumerate(ch) if len(c) == n], 0) for n in range(1, max(map(len, ch))+1)}; return {n: (x, 100*(1-x/e[n-1]) if n > 1 else None) for n, x in e.items()}


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = read_public(); K = lambda m: E[m+'_withK']; A = np.abs; n = collections.Counter(ds); print(f'{len(ds)} photos with a value in all 44 runs, {bad} left out; places: '+', '.join(f'{s} {len(set(pl[ds == s]))}' for s in SEVEN))
    print('All numbers: raw size error or gain in %, exposed photos. "draft" = printed in reports/PAPER_DRAFT.md. Columns: what | draft | seven sets, computed here | six sets without DIODE\n')
    CU, CK = [M2, 'c']+OTHER, [M2, 'c']+OTHER; XU = np.stack([A(E[M2]), A(E[M2]+CONST)]+[A(E[m]) for m in OTHER], 1); XK = np.stack([A(K(M2)), A(K(M2)+CONST)]+[A(K(m)) for m in OTHER], 1); MU, MK = means(XU, ds, pl), means(XK, ds, pl)

    print('1. HANGS ON THE FOCAL: TRUE CAMERA FOR BOTH (Table 5 last column, sections 5.5, 7, S4, S3). Counting P')
    draft = {'c': '-15.3 [-19.7, -11.7]', DPH: '8.8 [-6.0, 21.0]', MA: '-12.0 [-19.7, -6.0]', UK: '-2.4 [-18.6, 11.0]', FG: '-15.0 [-31.8, -1.7]', DP: '-4.3 [-16.8, 5.2]', UD: '-33.9 [-54.0, -17.6]'}
    for m in ['c']+NAMED: j = CK.index(m); line(f'{"MoGe-2 plus the constant" if m == "c" else m} over MoGe-2, true camera', draft[m], *(t(gain(MK, j, 0, S)) for S in (SEVEN, SIX)))
    nk = lambda S: t(gain(MK, CK.index(DPH), 0, [s for s in S if s != 'KITTI'])); line('largest Depth Pro 2 over MoGe-2, true camera, without KITTI', '16.4 [2.2, 28.1]', nk(SEVEN), nk(SIX))
    for S, w in ((SEVEN, 'seven sets'), (SIX, 'without DIODE')):
        G = {m: gain(MK, CK.index(m), 0, S) for m in OTHER}; up = [m for m in OTHER if G[m][1] > 0]; best = max(G, key=lambda m: G[m][0]); print(f'   {w}: runs of the 18 above MoGe-2 with an interval above 0, true camera: {len(up)} {up}; highest point value {best} {t(G[best])}; point value above 0: {sum(g[0] > 0 for g in G.values())}')
    line('size error of MoGe-2, camera unknown', '.141', *(value(mean(MU, S)[:, 0]) for S in (SEVEN, SIX))); line('size error of MoGe-2, true camera', '.092', *(value(mean(MK, S)[:, 0]) for S in (SEVEN, SIX)))
    b = np.c_[MU['DIODE'][:, 0], MK['DIODE'][:, 0]]; print(f'   DIODE alone, MoGe-2: camera unknown {value(b[:, 0])}, true camera {value(b[:, 1])}')
    F = lambda X: means(X, ds, own, True); a5 = lambda f: np.mean([f(m) for m in FIVE], 0); R = F(np.stack([A(E[M2]), A(a5(lambda m: E[m])), A(K(M2)), A(a5(K))], 1))
    line('average of five models over MoGe-2, true camera (counting F)', '10.0 [.8, 17.4]', *(t(gain(R, 3, 2, S)) for S in (SEVEN, SIX)))
    T3 = means(np.stack([A(K(M2)), A(K(M2)+CONST)], 1), ds, pl); own10 = []
    for s in SEVEN: q = gain(T3, 1, 0, [s]); own10.append((s, q))
    for i, (s, G) in enumerate(read_three('K').items()):
        a = np.array([[A(p[M2]).mean(), A(p[M2]+CONST).mean()] for p in G]); W = np.vstack([np.ones(len(a)), np.random.default_rng([SEED, 7+i]).multinomial(len(a), np.full(len(a), 1/len(a)), DRAWS)]); m = W@a; g = 100*(1-m[:, 1]/m[:, 0]); own10.append((s, (g[0], *np.percentile(g[1:], [2.5, 97.5]))))
    print('   the constant alone over MoGe-2, true camera, set by set (below 0 = it hurts): '+'; '.join(f'{s} {t(q)}' for s, q in own10)); nine = [q for s, q in own10 if s != 'DIODE']
    line('sets on which the constant raises the error, true camera; with an interval that excludes 0', 'all ten; seven', f'{sum(q[0] < 0 for _, q in own10)} of 10; {sum(q[2] < 0 for _, q in own10)}', f'{sum(q[0] < 0 for q in nine)} of 9; {sum(q[2] < 0 for q in nine)}')
    LU = dict(M=[M2, 'moge3', MA], U=[UD, UK], F=[FG], D=[DP1, DP]); LK = dict(M=[M2+'_withK', 'moge3_withK', MA+'_withK', 'metricanything_depthmap'], U=[UD+'_withK', UK+'_withK'], F=[FG+'_withK'], D=[DP1+'_withK', DP+'_withK'], X=['metric3d_v2'], A=['da3_metric_withK'], V=['depthvlm_withK'])
    BK = by_lines(E, ds, np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl), LK); f7 = lambda S: (lambda g: t((g[0], *np.percentile(g[1:], [2.5, 97.5]))))(line_table(BK, S)[7][1]); noh = lambda S: [s for s in S if s != 'HAMMER']
    line('gain of the seventh line, true camera (counting T)', '1.5 [1.1, 2.0]', f7(SEVEN), f7(SIX)); line('the same without HAMMER', '2.5 [1.9, 3.2]', f7(noh(SEVEN)), f7(noh(SIX)))

    print('\n2. DOES NOT HANG ON THE FOCAL, BUT CONTAINS DIODE: CAMERA UNKNOWN (these hang on axis or ray, and on DIODE being a fair set)')
    du = {'c': '7.9 [5.4, 10.7]', DPH: '23.7 [17.2, 29.4]', MA: '20.6 [14.6, 26.8]', UK: '11.9 [2.4, 21.1]', FG: '11.3 [1.1, 20.2]', DP: '9.1 [1.9, 15.5]', UD: '-11.9 [-23.9, -.4]'}; dc = {DPH: '17.1 [8.8, 24.4]', MA: '13.8 [8.3, 19.2]', UK: '4.3 [-5.8, 13.6]', FG: '3.7 [-8.5, 13.7]', DP: '1.3 [-7.1, 8.4]', UD: '-21.5 [-34.6, -9.5]'}
    for m in ['c']+NAMED: j = CU.index(m); line(f'{"MoGe-2 plus the constant" if m == "c" else m} over MoGe-2', du[m], *(t(gain(MU, j, 0, S)) for S in (SEVEN, SIX)))
    for m in NAMED: line(f'{m} over MoGe-2 plus the constant', dc[m], *(t(gain(MU, CU.index(m), 1, S)) for S in (SEVEN, SIX)))
    for S, w in ((SEVEN, 'seven sets'), (SIX, 'without DIODE')): print(f'   {w}: runs of the 18 with an interval above 0 over MoGe-2: {[m for m in OTHER if gain(MU, CU.index(m), 0, S)[1] > 0]}; over MoGe-2 plus the constant: {[m for m in OTHER if gain(MU, CU.index(m), 1, S)[1] > 0]}')
    def chosen(S):
        """Error of the model chosen, for every set, on the other sets of S from the fixed list of eight; the choice is made once."""
        X = np.stack([A(E[m]) for m in FIXED8], 1); P = np.zeros(len(ds)); c = {}
        for s in S: c[s] = int(np.argmin([np.mean([X[ds == q, i].mean() for q in S if q != s]) for i in range(8)])); P[ds == s] = X[ds == s, c[s]]
        return P, {s: FIXED8[i] for s, i in c.items()}
    (P7, c7), (P6, c6) = chosen(SEVEN), chosen(SIX); Q = F(np.stack([A(E[M2]), P7, P6, A(a5(lambda m: E[m])), A(E[MA]), A(E[DPH])], 1)); two = lambda f: (f(SEVEN), f(SIX))
    line('section 5.1, counting F: size error of MoGe-2', '.146', *two(lambda S: value(mean(Q, S)[:, 0]))); line('model chosen on the other sets', '.126', value(mean(Q, SEVEN)[:, 1]), value(mean(Q, SIX)[:, 2])); line('average of five', '.097', *two(lambda S: value(mean(Q, S)[:, 3])))
    line('average of five over the chosen model', '22.7 [17.6, 27.1]', t(gain(Q, 3, 1, SEVEN)), t(gain(Q, 3, 2, SIX))); print(f'   chosen without DIODE: {c6}'); line('average of five over MetricAnything', '15.6 [9.6, 20.3]', *two(lambda S: t(gain(Q, 3, 4, S)))); line('average of five over the largest Depth Pro 2', '12.8 [2.9, 22.7]', *two(lambda S: t(gain(Q, 3, 5, S)))); line('average of five over MoGe-2 (S4)', '33.3 [27.2, 38.9]', *two(lambda S: t(gain(Q, 3, 0, S))))
    BU = by_lines(E, ds, np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl), LU); L7, L6 = line_table(BU, SEVEN), line_table(BU, SIX); d3 = {1: '.141 [.128, .155]', 2: '.118 [.105, .131]; 16.8 [14.6, 19.1]', 3: '.107 [.095, .120]; 9.0 [7.5, 10.8]', 4: '.101 [.089, .114]; 5.5 [4.4, 6.8]'}
    for k in (1, 2, 3, 4): line(f'Table 3, {k} line(s): size error; gain of the added line (counting T)', d3[k], *(value(L[k][0])+('' if L[k][1] is None else '; '+t((L[k][1][0], *np.percentile(L[k][1][1:], [2.5, 97.5])))) for L in (L7, L6)))
    ln = {m: a for a, v in LU.items() for m in v}; ms = list(ln); pr = list(itertools.combinations(range(8), 2)); X = np.stack([A(E[m]) for m in ms]+[A(E[ms[i]]+E[ms[j]])/2 for i, j in pr], 1); MP = means(X, ds, np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl))
    def pairs(S, same): m = mean(MP, S); g = np.mean([100*(1-m[:, 8+k]/((m[:, i]+m[:, j])/2)) for k, (i, j) in enumerate(pr) if (ln[ms[i]] == ln[ms[j]]) == same], 0); return t((g[0], *np.percentile(g[1:], [2.5, 97.5])))
    line('two models of one line over the mean of the pair', '5.8 [4.9, 7.0]', *two(lambda S: pairs(S, True))); line('two models of different lines', '16.1 [14.2, 18.2]', *two(lambda S: pairs(S, False)))
    al = [M2]+OTHER; f = {s: np.array([A(E[m][ds == s]).mean() for m in al]) for s in SEVEN}; pw = {s: np.mean([100*(1-A(E[al[i]]+E[al[j]])[ds == s].mean()/2/min(f[s][i], f[s][j])) for i, j in itertools.combinations(range(19), 2)]) for s in SEVEN}; line('an arbitrary pair of the 19 runs against its better member (point value, better member picked per set)', '-9.5', *two(lambda S: f'{np.mean([pw[s] for s in S]):.1f}'))
    U3 = read_three('U'); G = {s: np.array([[np.mean([p[M2], p[MA]]), np.mean([p[UD], p[UK]])] for p in v]) for s, v in U3.items()}
    for s in SEVEN: k = ds == s; G[s] = np.array([[np.mean([E[M2][k & (pl == q)], E[MA][k & (pl == q)]]), np.mean([E[UD][k & (pl == q)], E[UK][k & (pl == q)]])] for q in np.unique(pl[k])])
    r = {s: np.sqrt(np.mean(np.c_[x, x.mean(1)]**2, 0)) for s, x in G.items()}; nine = [s for s in r if s != 'DIODE']; q = lambda S: ', '.join(f'{x:.3f}' for x in np.mean([r[s] for s in S], 0))+f'; average ahead of the better line on {sum(r[s][2] < min(r[s][:2]) for s in S)} of {len(S)}'
    line('Table 4: root mean square error over the ten sets, MoGe line, Uni line, average', '.145, .163, .131; 1 of 10', q(list(r)), q(nine))
    enc = {M2: 'v2', 'moge3': 'v2', MA: 'v2', FG: 'v3', UD: 'v2', UK: 'v2', DP1: 'v2', DP: 'v3'}; c = {(a, b, s): np.corrcoef(E[a][ds == s], E[b][ds == s])[0, 1] for a, b in itertools.combinations(ms, 2) for s in SEVEN if ln[a] != ln[b]}; co = lambda S: ' and '.join(f'{np.mean([v for (a, b, s), v in c.items() if s in S and (enc[a] == enc[b]) == w]):.2f}' for w in (True, False))
    line('correlation of errors, different lines: same encoder family and other (section 3.2)', '.44 and .47', *two(co))
    en = 'ensemble'
    def over_const(k):
        d0 = {s: np.array([[A(p[en]).mean(), A(p[MA]+k).mean()] for p in v]) for s, v in U3.items()}; m = np.mean([np.vstack([np.ones(len(x)), np.random.default_rng([SEED, 7+i]).multinomial(len(x), np.full(len(x), 1/len(x)), DRAWS)])@x/len(x) for i, x in enumerate(d0.values())], 0); g = 100*(1-m[:, 0]/m[:, 1]); return t((g[0], *np.percentile(g[1:], [2.5, 97.5])))
    k7, k6 = (best_const(E[MA], ds, pl, S) for S in (SEVEN, SIX)); line(f'Table 1 photos: average of four over MetricAnything plus its own best constant ({k7:.4f} from seven sets, {k6:.4f} from six)', '15.6 [3.7, 26.5]', over_const(k7), over_const(k6))
    rows = {}
    for s in SEVEN:
        y = [{x['id']: x for x in map(json.loads, open(f'{ROOT}/results/r4_C1/runs/b{i}/panel/{s}.jsonl')) if x['v'] == 0 and x['scene'] not in LOCKED and x['id'].split('/')[0] not in LOCKED} for i in range(3)]
        for i, x in y[0].items(): p = i.split('/'); site = re.match(r'scene\d+', i)[0] if s == 'HAMMER' else '/'.join(p[1:4]) if s == 'DIODE' else str(int(i)//8) if s == 'NYUv2' else str(int(p[1])//80) if s == 'DDAD' else x['scene']; rows[s, i] = (site, abs(x['e_old']), abs(x['e_old']+CONST), np.mean([abs(z[i]['e_new']) for z in y]))
    d = np.array([k[0] for k in rows]); MC = means(np.array([v[1:] for v in rows.values()]), d, np.array([v[0] for v in rows.values()])); line('trained network over MoGe-2 (our own run, 5.4)', '11.1 [7.3, 14.9]', *two(lambda S: t(gain(MC, 2, 0, S)))); line('the constant alone over MoGe-2 (our own run)', '7.6 [5.0, 10.4]', *two(lambda S: t(gain(MC, 1, 0, S)))); line('trained network over MoGe-2 plus the constant', '3.8 [-1.3, 8.4]', *two(lambda S: t(gain(MC, 2, 1, S))))
    B = json.load(open(f'{ROOT}/experiments/R2/block_d.json')); line('small size network over MoGe-2 (S1; point value, places as in the old count)', '-40.1', *two(lambda S: f'{100*(1-np.mean([B[s]["new"] for s in S])/np.mean([B[s]["old"] for s in S])):.1f}'))

    print('\n3. TRUE CAMERA, POINT VALUES FROM COMMITTED RESULT FILES (narrow-lens check: only its verdict is in the draft, S1; K40: not in the draft)')
    L = json.load(open(f'{ROOT}/experiments/R4_final/A_lens/result_repaired.json'))
    for m, v in ((m, v) for m, v in L.items() if isinstance(v, dict)): x = {s: q[3]-q[1] for s, q in v['sets_n_full_mask_crop'].items()}; line(f'narrow-lens check, {m}: crop effect in ln units (bar .10)', f'stored {v["crop_effect"][0]:.3f}', *two(lambda S: f'{np.mean([x[s] for s in S]):.3f}'))
    x = json.load(open(f'{ROOT}/experiments/X4/K40/result.json')); line('K40, half step to the true focal, average of four', f'stored {x["true_focal"]["gain"][0]:.1f}', *two(lambda S: f'{100*(1-np.mean([x["true_focal"]["sets"][s][1] for s in S])/np.mean([x["true_focal"]["sets"][s][0] for s in S])):.1f}'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
