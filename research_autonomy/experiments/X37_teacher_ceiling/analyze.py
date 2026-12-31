"""X37: descriptive ceiling of an equal-weight log-space ensemble of the runnable teachers, on whole photos (W), camera unknown (U) and known (K).
[E] only: every photo is an exposed benchmark photo. Description for planning, never evidence for a method; no teacher is selected on these numbers.
Inputs (stored per-photo records, no model is run, no depth map is opened):
  results/x22/records.jsonl.gz  (moge2, metricanything_pointmap, foundationgeo, unik3d, unidepth_v2; frames W, L, R; cams U, K, X)
  results/x36/records.jsonl.gz  (depthpro2_h, the largest Depth Pro 2; frames W, L; cams U, K, X)
  results/x25/records.jsonl.gz  (token levels low/mid/top; mid and top on W only for the 179 control photos)
  experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz  (only for the empirical check of the averaging approximation)
Counting as code/x12/e28_without_diode.py and code/x22/judge.py: size error of a photo = |e|, e = median over measured pixels of ln(pred/truth);
places equal within a set, the six sets run again (no DIODE) equal; 95% intervals by redrawing places, 10,000 draws, seeds of e28.means.
Gain in % = 100*(1 - candidate/reference), positive = candidate better.
Ensemble: e_ens = mean over teachers of e (average of per-photo medians); this approximates the median of the averaged log map.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I analyze.py > analyze.out.txt"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D  # noqa: E402

SIX = D.SIX; CONST = .0407
T6 = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2', 'depthpro2_h']; T5 = T6[:5]
R2FOUR = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']                     # frozen R2 / Gate-1 ensemble (experiments/R2/A_RESULT.md l. 5)
MOGELIKE = ['moge2', 'metricanything_pointmap', 'foundationgeo']; UNI = ['unik3d', 'unidepth_v2']
NAME = dict(moge2='MoGe-2', metricanything_pointmap='MetricAnything', foundationgeo='FoundationGeo-1.1', unik3d='UniK3D-L', unidepth_v2='UniDepthV2-L', depthpro2_h='DepthPro2-largest')
ENS = {'a': ('(a) all 6 teachers', T6), 'b': ('(b) 5 without Depth Pro 2', T5), 'c': ('(c) R2/Gate-1 four (MA, FG, UD, UK)', R2FOUR)}


def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def value(r): return r['e'] if r and r['e'] is not None and r['n'] >= .99*r['n_truth'] else None     # as code/x22/judge.py


def read(path, level=False):
    R = {}
    for r in map(json.loads, gzip.open(path, 'rt')):
        k = (r['model'], r['set'], r['id'], r['frame'], r['cam']) + ((r['level'],) if level else ()); assert k not in R, k; R[k] = r
    return R


def ci(g): g = np.asarray(g); v = g[1:][np.isfinite(g[1:])]; return float(g[0]), *map(float, np.percentile(v, [2.5, 97.5]))
def tv(x): return f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]'


class Table:
    """Columns of per-photo values over one photo list; M = e28.means (places equal, draws), m = six-set mean, (draws+1) x columns."""
    def __init__(self, d, p):
        self.d, self.p, self.cols, self.at = d, p, [], {}

    def add(self, name, x):
        x = np.asarray(x, float); assert x.shape == self.d.shape and np.isfinite(x).all(), name; self.at[name] = len(self.cols); self.cols.append(x)

    def run(self):
        self.M = D.means(np.stack(self.cols, 1), self.d, self.p, sets=SIX); self.m = D.mean(self.M, SIX); return self

    def val(self, a, sets=SIX): return ci(D.mean(self.M, sets)[:, self.at[a]])
    def gain(self, a, b, sets=SIX): m = D.mean(self.M, sets); return ci(100*(1-m[:, self.at[a]]/m[:, self.at[b]]))
    def diff(self, a, b, sets=SIX): m = D.mean(self.M, sets); return ci(m[:, self.at[a]]-m[:, self.at[b]])
    def per_set(self, a): return ' '.join(f'{s} {self.M[s][0, self.at[a]]:.3f}' for s in SIX)


def point_means(x, d, p, sets):
    """{set: mean of x, places equal} without draws."""
    out = {}
    for s in sets:
        k = d == s; out[s] = float(np.mean([x[k][p[k] == q].mean() for q in np.unique(p[k])]))
    return out


def loso(cols, d, p):
    """Leave-one-set-out best single: for each set, the column with the lowest mean over the other five sets (points only). Returns composite column and choices."""
    P = {n: point_means(x, d, p, SIX) for n, x in cols.items()}; out = np.full(len(d), np.nan); pick = {}
    for s in SIX:
        best = min(cols, key=lambda n: np.mean([P[n][z] for z in SIX if z != s])); pick[s] = best; out[d == s] = cols[best][d == s]
    hind = min(cols, key=lambda n: np.mean([P[n][z] for z in SIX])); return out, pick, hind


def rankcorr(x, y, d, p, sets=SIX):
    """Per set: Pearson correlation of within-set ranks (ranks fixed from the full sample), places equal, same draws as e28.means; mean over sets."""
    out = []
    for i, s in enumerate(sets):
        k = d == s; _, j = np.unique(p[k], return_inverse=True); n = j.max()+1; c = np.bincount(j).astype(float); rx, ry = rankdata(x[k]), rankdata(y[k])
        S = np.zeros((n, 5)); np.add.at(S, j, np.c_[rx, ry, rx*rx, ry*ry, rx*ry]); S /= c[:, None]
        W = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)]); A = W@S/n
        with np.errstate(invalid='ignore', divide='ignore'): out.append((A[:, 4]-A[:, 0]*A[:, 1])/np.sqrt((A[:, 2]-A[:, 0]**2)*(A[:, 3]-A[:, 1]**2)))
    return ci(np.mean(out, 0))


def lnfocal(r): return np.log(np.tan(np.radians(r['fov_true'])/2)/np.tan(np.radians(r['fov'])/2))      # ln(f_pred / f_true), horizontal


def main(argc: int, *argv: str) -> int:
    paths = {k: f'{ROOT}/results/{k}/records.jsonl.gz' for k in ('x22', 'x36', 'x25')}
    print(__doc__.split('\n')[0]); print('inputs, sha256:'); [print(f'  {k} {sha(v)}') for k, v in paths.items()]
    R = read(paths['x22']); R36 = read(paths['x36']); assert not set(R) & set(R36); R.update(R36); R25 = read(paths['x25'], level=True)
    _, ds, block, _, lost = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); assert lost == 0 and len(fn) == len(ds)
    six = np.isin(ds, SIX); d0, f0, p0 = ds[six], fn[six], block[six]
    at = dict(zip(zip(d0.tolist(), f0.tolist()), p0.tolist())); bad = [k for k, r in list(R.items())+list(R25.items()) if k[1] in SIX and r['place'] != at[k[1], k[2]]]; assert not bad, bad[:3]
    print(f'photos of Table 5 in the six sets: {len(d0)}; every record place equals the Table 5 place (NYUv2 blocks of 8 ids, DDAD blocks of 80)')

    def E(m, c, frame='W'):
        return np.array([np.nan if value(R.get((m, s, i, frame, c))) is None else value(R[m, s, i, frame, c]) for s, i in zip(d0, f0)], float)

    print('\n== MISSING / LOST (lost = no usable map or < 99% of measured points), W frame, six sets ==')
    raw = {(m, c): E(m, c) for m in T6 for c in 'UK'}
    for (m, c), x in raw.items():
        miss = {s: int(np.isnan(x[d0 == s]).sum()) for s in SIX}; print(f'  {NAME[m]} {c}: lost {sum(miss.values())} of {len(x)}' + (f' {miss}' if sum(miss.values()) else ''))
    cov = {m: min(R[k]['n']/R[k]['n_truth'] for k in R if k[0] == m and k[3] == 'W' and k[4] in 'UK') for m in T6}; print('  smallest share of measured points with a prediction (W, U and K):', ', '.join(f'{NAME[m]} {v:.4f}' for m, v in cov.items()))
    keep = np.all([np.isfinite(x) for x in raw.values()], 0); print(f'  photos with a value for all six teachers, U and K: {keep.sum()} of {len(keep)}')
    d, p, f = d0[keep], p0[keep], f0[keep]; e = {k: v[keep] for k, v in raw.items()}
    print('  photos per set:', ', '.join(f'{s} {int((d == s).sum())} ({len(np.unique(p[d == s]))} places)' for s in SIX))

    rec = lambda m, c: [R[m, s, i, 'W', c] for s, i in zip(d, f)]
    phi = {m: np.array([lnfocal(r) for r in rec(m, 'U')]) for m in T6}
    ft = np.array([[r['fov_true'] for r in rec(m, 'U')] for m in T6]); print(f'  fov_true agrees between models: largest spread {np.ptp(ft, 0).max():.2e} deg')
    print('  stored fov with K (the model\'s output fov) minus fov_true, median | largest |.|, deg: ' + ', '.join(f'{NAME[m]} {np.median([abs(r["fov"]-r["fov_true"]) for r in rec(m, "K")]):.3f} | {max(abs(r["fov"]-r["fov_true"]) for r in rec(m, "K")):.3f}' for m in T6)
          + ' (K results use e only; the fov columns below are U only)')
    Q = {(m, c): np.array([r['q'] for r in rec(m, c)]) for m in R2FOUR for c in 'UK'}

    T = Table(d, p)
    for c in 'UK':
        for m in T6: T.add(f'{m}|{c}', np.abs(e[m, c]))
        for k, (_, mem) in ENS.items():
            T.add(f'ens{k}|{c}', np.abs(np.mean([e[m, c] for m in mem], 0)))
            for t in mem: T.add(f'ens{k}-{t}|{c}', np.abs(np.mean([e[m, c] for m in mem if m != t], 0)))
        T.add(f'moge2+const|{c}', np.abs(e['moge2', c]+CONST))
        # bound for (c), 4 teachers: with q = quantiles (.10, .25, .75, .90) of the per-pixel log ratio, median of the averaged map lies in [mean q10, mean q90]
        lo, hi = np.mean([Q[m, c][:, 0] for m in R2FOUR], 0), np.mean([Q[m, c][:, 3] for m in R2FOUR], 0)
        T.add(f'encC_lo|{c}', np.where((lo <= 0) & (hi >= 0), 0, np.minimum(np.abs(lo), np.abs(hi)))); T.add(f'encC_hi|{c}', np.maximum(np.abs(lo), np.abs(hi)))
    best = {}
    for c in 'UK':
        for pool, mem in (('6', T6), ('5', T5), ('4', R2FOUR)):
            col, pick, hind = loso({m: np.abs(e[m, c]) for m in mem}, d, p); T.add(f'best{pool}|{c}', col); best[pool, c] = (pick, hind)
    for m in T6: T.add(f'phi:{m}', np.abs(phi[m]))
    for k, (_, mem) in ENS.items(): T.add(f'phi:ens{k}', np.abs(np.mean([phi[m] for m in mem], 0)))
    for pool, mem in (('6', T6), ('5', T5), ('4', R2FOUR)):
        col, pick, hind = loso({m: np.abs(phi[m]) for m in mem}, d, p); T.add(f'phi:best{pool}', col); best['phi'+pool] = (pick, hind)
    T.run()

    print('\n== 1. SIZE ERROR PER MODEL, W, six sets (places equal, sets equal); per set points, then six-set mean [95%] ==')
    for c in 'UK':
        for m in T6: print(f'  {c} {NAME[m]:18s} {T.per_set(f"{m}|{c}")} | mean {tv(T.val(f"{m}|{c}"))}')
        print(f'  {c} {"MoGe-2 + .0407":18s} {T.per_set(f"moge2+const|{c}")} | mean {tv(T.val(f"moge2+const|{c}"))}' + ('   (description; the constant is meant for U)' if c == 'K' else ''))
    print(f'  reproduction check, six sets: MetricAnything over MoGe-2, U {D.t(T.gain("metricanything_pointmap|U", "moge2|U"))} (X25 RESULT: 15.4 [9.0, 22.1]); '
          f'Depth Pro 2 over MoGe-2, K {D.t(T.gain("depthpro2_h|K", "moge2|K"))} (X36 RESULT: 22.2 [8.4, 33.9])')

    print('\n== 2. ENSEMBLES (e_ens = mean of member e; approximation, see 2c) ==')
    print('  best single models chosen leave-one-set-out (on the other five sets), per held-out set; and in hindsight on all six (description):')
    for c in 'UK':
        for pool in '654': pick, hind = best[pool, c]; print(f'    {c} pool of {pool}: ' + ', '.join(f'{s}->{NAME[v]}' for s, v in pick.items()) + f' | hindsight {NAME[hind]}')
    for c in 'UK':
        for k, (lab, mem) in ENS.items():
            own = {'a': '6', 'b': '5', 'c': '4'}[k]; x = f'ens{k}|{c}'; hind = best[own, c][1]
            print(f'  {c} {lab}: size error {tv(T.val(x))}; per set {T.per_set(x)}')
            print(f'      gain over best single of its own members (LOSO): {D.t(T.gain(x, f"best{own}|{c}"))}  [best-LOSO size error {tv(T.val(f"best{own}|{c}"))}]')
            if own != '6': print(f'      gain over best single of all six (LOSO): {D.t(T.gain(x, f"best6|{c}"))}')
            print(f'      gain over hindsight-best own member {NAME[hind]} (description, chosen on the scored sets): {D.t(T.gain(x, f"{hind}|{c}"))}')
            print(f'      gain over MoGe-2: {D.t(T.gain(x, f"moge2|{c}"))}' + (f'; over MoGe-2 + .0407: {D.t(T.gain(x, "moge2+const|U"))}' if c == 'U' else ''))
            print('      per set gain over best LOSO: ' + '; '.join(f'{s} {D.t(T.gain(x, f"best{own}|{c}", [s]))}' for s in SIX))
            print('      per set gain over MoGe-2: ' + '; '.join(f'{s} {D.t(T.gain(x, f"moge2|{c}", [s]))}' for s in SIX))
            if k == 'a': print(f'HEADLINE {c} ens(a) {tv(T.val(x))} | vs bestLOSO {D.t(T.gain(x, f"best6|{c}"))} | vs MoGe-2 {D.t(T.gain(x, f"moge2|{c}"))}' + (f' | vs MoGe-2+.0407 {D.t(T.gain(x, "moge2+const|U"))}' if c == 'U' else ''))
            if k in 'bc': print(f'SENS {c} ens({k}) {tv(T.val(x))} | vs bestLOSO-own {D.t(T.gain(x, f"best{own}|{c}"))} | vs MoGe-2 {D.t(T.gain(x, f"moge2|{c}"))}' + (f' | vs MoGe-2+.0407 {D.t(T.gain(x, "moge2+const|U"))}' if c == 'U' else ''))
    print('  sensitivity: ensemble (a) and (b) leaving out DDAD and iBims-1 (axis far from the middle), gain over MoGe-2 | over best LOSO (choices as above):')
    near = [s for s in SIX if s not in ('DDAD', 'iBims-1')]
    for c in 'UK':
        for k, own in (('a', '6'), ('b', '5')): print(f'    {c} ({k}): {D.t(T.gain(f"ens{k}|{c}", f"moge2|{c}", near))} | {D.t(T.gain(f"ens{k}|{c}", f"best{own}|{c}", near))}')

    print('\n== 2c. THE AVERAGING APPROXIMATION ==')
    print('  e_ens = mean_t median(r_t) stands in for median(mean_t r_t), r_t the per-pixel ln(pred_t/truth). Exact when the maps r_t are comonotone (same pixel order),')
    print('  shifted copies being one case. Bound from stored fields: q = per-pixel quantiles (.10,.25,.75,.90) of r_t. For T teachers, mean_t r_t < mean_t q_t(.10) needs some r_t < q_t(.10),')
    print('  i.e. at most 10%*T of the pixels; for T = 4 that is < 50%, so median(mean r) lies in [mean q10, mean q90]. For T = 5 (50%) and T = 6 (60%) the stored quantiles give NO bound.')
    print('  Requires the same measured pixels for every member (share above). Bound on the size error of ensemble (c), six-set means:')
    for c in 'UK':
        print(f'    {c}: approximation {tv(T.val(f"ensc|{c}"))}; lowest possible {tv(T.val(f"encC_lo|{c}"))}; highest possible {tv(T.val(f"encC_hi|{c}"))}; MetricAnything {tv(T.val(f"metricanything_pointmap|{c}"))}')
        lo, hi = np.mean([Q[m, c][:, 0] for m in R2FOUR], 0), np.mean([Q[m, c][:, 3] for m in R2FOUR], 0); print(f'       per photo width mean q90 - mean q10: median {np.median(hi-lo):.3f}; interval contains 0 for {np.mean((lo <= 0) & (hi >= 0))*100:.1f}% of photos')
    print('  Empirical check on stored Gate-1 records (R2, fresh-then families ZEDD, RELLIS-3D, FIORD; four members MA, FG, UD, UK; arm "ensemble" = pixelwise geometric mean, e of the averaged map):')
    gate1(); print('  Not measured: the gap for five or six members, and on the six exposed sets.')

    print('\n== 3. LEAVE-ONE-TEACHER-OUT (sensitivity only; marginal value = gain of the full ensemble over the ensemble without the teacher) ==')
    for c in 'UK':
        for k in 'ab':
            for t in ENS[k][1]: print(f'  {c} ({k}) without {NAME[t]:18s}: size error {tv(T.val(f"ens{k}-{t}|{c}"))}; marginal value {D.t(T.gain(f"ens{k}|{c}", f"ens{k}-{t}|{c}"))}')

    print('\n== 4. FIELD OF VIEW, U only: focal error |ln(f_pred/f_true)| = |ln(tan(fov_true/2)/tan(fov/2))|, horizontal; ensemble focal = mean of ln focal ==')
    for m in T6: print(f'  {NAME[m]:18s} {T.per_set(f"phi:{m}")} | mean {tv(T.val(f"phi:{m}"))}')
    for k, (lab, mem) in ENS.items():
        own = {'a': '6', 'b': '5', 'c': '4'}[k]; x = f'phi:ens{k}'; print(f'  ensemble {lab}: {T.per_set(x)} | mean {tv(T.val(x))}')
        print(f'      gain over best single focal of its members (LOSO): {D.t(T.gain(x, f"phi:best{own}"))}; over each: ' + '; '.join(f'{NAME[m]} {D.t(T.gain(x, f"phi:{m}"))}' for m in mem))
        if k == 'a': print(f'HEADLINE focal ens(a) {tv(T.val(x))} | vs best LOSO {D.t(T.gain(x, "phi:best6"))} | ' + '; '.join(f'{NAME[m]} {tv(T.val(f"phi:{m}"))}' for m in T6))
    for pool in '654': pick, hind = best['phi'+pool]; print(f'    focal, pool of {pool}, LOSO best: ' + ', '.join(f'{s}->{NAME[v]}' for s, v in pick.items()) + f' | hindsight {NAME[hind]}')
    print('  mean signed ln(f_pred/f_true) per set (negative = view guessed too wide), places equal:')
    for m in T6: P = point_means(phi[m], d, p, SIX); print(f'    {NAME[m]:18s} ' + ' '.join(f'{s} {v:+.3f}' for s, v in P.items()))
    print('  rank correlation (within set, places equal, mean over six sets) of focal error and size error, U:')
    cols = [(NAME[m], phi[m], e[m, 'U']) for m in T6] + [(f'ensemble ({k})', np.mean([phi[m] for m in mem], 0), np.mean([e[m, 'U'] for m in mem], 0)) for k, (_, mem) in ENS.items()]
    for n, x, y in cols:
        a, b = rankcorr(x, y, d, p), rankcorr(np.abs(x), np.abs(y), d, p); print(f'    {n:18s} signed ln focal vs signed e: {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]; |focal| vs |e|: {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]')
        if n == 'ensemble (a)' or n == 'MoGe-2': print(f'CORR {n} signed {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] abs {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]')

    tokens(R, R25, d, f, p, e)
    cut(R, d0, f0, p0)
    return 0


def gate1():
    fams = (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord'))
    for c in 'UK':
        A = []
        for fam, g in fams:
            pth = f'{ROOT}/experiments/R2/gate1_records/{g}.jsonl.gz'; X = {}
            for r in map(json.loads, gzip.open(pth, 'rt')):
                m, a = r['arm'].rsplit('/', 1)
                if a == c and r.get('e_med') is not None: X.setdefault(r['id'], {})[m] = (r['e_med'], r['scene'])
            ok = [i for i, v in X.items() if all(m in v for m in R2FOUR+['ensemble'])]; ex = np.array([X[i]['ensemble'][0] for i in ok]); ap = np.array([np.mean([X[i][m][0] for m in R2FOUR]) for i in ok])
            ma = np.array([X[i]['metricanything_pointmap'][0] for i in ok]); sc = np.array([X[i]['ensemble'][1] for i in ok]); df = ex-ap
            per = lambda v: np.mean([np.abs(v[sc == q]).mean() for q in np.unique(sc)]); A.append([per(ex), per(ap), per(ma)])
            print(f'    {c} {fam}: {len(ok)} photos; exact minus approximation: median {np.median(df):+.4f}, mean |.| {np.abs(df).mean():.4f}, 90th pct |.| {np.percentile(np.abs(df), 90):.4f}, max |.| {np.abs(df).max():.4f}; '
                  f'size error exact {A[-1][0]:.4f} approx {A[-1][1]:.4f}')
        A = np.mean(A, 0); print(f'    {c} families equal: size error exact {A[0]:.4f}, approximation {A[1]:.4f} ({100*(A[1]/A[0]-1):+.1f}%); gain over MetricAnything exact {100*(1-A[0]/A[2]):.1f}, approximation {100*(1-A[1]/A[2]):.1f}')
        print(f'APPROX {c} gate1 exact {A[0]:.4f} approx {A[1]:.4f} gainMA exact {100*(1-A[0]/A[2]):.1f} approx {100*(1-A[1]/A[2]):.1f}')


def tokens(R, R25, d, f, p, e):
    print('\n== 5. TOKEN LEVELS (x25), W frame: averaging e over levels (test-time-augmentation proxy) vs the default (top) level ==')
    print('  MoGe-like: low/mid/top = 1200/1800/3600 tokens (FoundationGeo top 2500). mid and top exist on W only for the 179 control photos; low on all.')
    v25 = lambda m, s, i, lv, c: value(R25.get((m, s, i, 'W', c, lv)))
    sub = np.array([all(v25(m, s, i, lv, c) is not None for m in MOGELIKE+UNI for lv in ('low', 'mid', 'top') for c in 'UK') for s, i in zip(d, f)])
    print(f'  photos with all three levels for the five x22 models, U and K: {sub.sum()} (' + ', '.join(f'{s} {int((d[sub] == s).sum())}' for s in SIX) + ')')
    ds, fs, ps = d[sub], f[sub], p[sub]; L = {(m, lv, c): np.array([v25(m, s, i, lv, c) for s, i in zip(ds, fs)], float) for m in MOGELIKE+UNI for lv in ('low', 'mid', 'top') for c in 'UK'}
    print('  x25 top against x22 W on these photos, largest |difference|: ' + ', '.join(f'{NAME[m]} {max(np.abs(L[m, "top", c]-e[m, c][sub]).max() for c in "UK"):.4f}' for m in MOGELIKE+UNI))
    T = Table(ds, ps)
    for c in 'UK':
        for m in MOGELIKE+UNI:
            for lv in ('low', 'mid', 'top'): T.add(f'{m}:{lv}|{c}', np.abs(L[m, lv, c]))
            T.add(f'{m}:avg|{c}', np.abs(np.mean([L[m, lv, c] for lv in ('low', 'mid', 'top')], 0)))
        ea = lambda tta: np.mean([np.mean([L[m, lv, c] for lv in ('low', 'mid', 'top')], 0) if (m in MOGELIKE and tta) else L[m, 'top', c] if m in MOGELIKE+UNI else e[m, c][sub] for m in T6], 0)
        T.add(f'ensa|{c}', np.abs(ea(False))); T.add(f'ensa_tta|{c}', np.abs(ea(True)))
    T.run()
    for c in 'UK':
        for m in MOGELIKE+UNI:
            tag = '' if m in MOGELIKE else ' (Uni model: level sets image size; extra)'
            print(f'  {c} {NAME[m]}{tag}: low {tv(T.val(f"{m}:low|{c}"))}, mid {tv(T.val(f"{m}:mid|{c}"))}, top {tv(T.val(f"{m}:top|{c}"))}, average {tv(T.val(f"{m}:avg|{c}"))}')
            print(f'      gain of the average over top (default): {D.t(T.gain(f"{m}:avg|{c}", f"{m}:top|{c}"))}; over low: {D.t(T.gain(f"{m}:avg|{c}", f"{m}:low|{c}"))}')
            if m in MOGELIKE: print(f'TTA {c} {NAME[m]} 3-level avg vs top {D.t(T.gain(f"{m}:avg|{c}", f"{m}:top|{c}"))} (n={len(ds)})')
        print(f'  {c} ensemble (a) with the three MoGe-like members level-averaged vs ensemble (a) at default levels: {tv(T.val(f"ensa_tta|{c}"))} vs {tv(T.val(f"ensa|{c}"))}, gain {D.t(T.gain(f"ensa_tta|{c}", f"ensa|{c}"))}')
    # two levels (low from x25, top = x22 W) on all photos
    full = np.array([all(value(R25.get((m, s, i, 'W', c, 'low'))) is not None for m in MOGELIKE for c in 'UK') for s, i in zip(d, f)])
    print(f'  two levels (low + top), all photos with both: {full.sum()}')
    T2 = Table(d[full], p[full])
    for c in 'UK':
        for m in MOGELIKE:
            lo = np.array([value(R25[m, s, i, 'W', c, 'low']) for s, i in zip(d[full], f[full])], float); tp = e[m, c][full]
            T2.add(f'{m}:low|{c}', np.abs(lo)); T2.add(f'{m}:top|{c}', np.abs(tp)); T2.add(f'{m}:avg2|{c}', np.abs((lo+tp)/2))
    T2.run()
    for c in 'UK':
        for m in MOGELIKE:
            print(f'  {c} {NAME[m]}: low {tv(T2.val(f"{m}:low|{c}"))}, top {tv(T2.val(f"{m}:top|{c}"))}, average of the two {tv(T2.val(f"{m}:avg2|{c}"))}; gain over top {D.t(T2.gain(f"{m}:avg2|{c}", f"{m}:top|{c}"))}')
            print(f'TTA2 {c} {NAME[m]} low+top avg vs top {D.t(T2.gain(f"{m}:avg2|{c}", f"{m}:top|{c}"))} (n={int(full.sum())})')


def cut(R, d0, f0, p0):
    print('\n== 6. CUT (L, the loader\'s cut photo, scored on its own truth) vs WHOLE (W), same 179 photos ==')
    g = lambda m, s, i, fr, c: value(R.get((m, s, i, fr, c)))
    sub = np.array([all(g(m, s, i, fr, c) is not None for m in T6 for fr in 'LW' for c in 'UK') for s, i in zip(d0, f0)])
    print(f'  photos with L and W for all six teachers, U and K: {sub.sum()} (' + ', '.join(f'{s} {int((d0[sub] == s).sum())}' for s in SIX) + ')')
    d, f, p = d0[sub], f0[sub], p0[sub]; e = {(m, fr, c): np.array([g(m, s, i, fr, c) for s, i in zip(d, f)], float) for m in T6 for fr in 'LW' for c in 'UK'}
    T = Table(d, p)
    for c in 'UK':
        for fr in 'LW':
            for m in T6: T.add(f'{m}|{fr}{c}', np.abs(e[m, fr, c]))
            for k, (_, mem) in ENS.items(): T.add(f'ens{k}|{fr}{c}', np.abs(np.mean([e[m, fr, c] for m in mem], 0)))
    T.run()
    for c in 'UK':
        for n in [f'ens{k}' for k in ENS]+T6:
            lab = ENS[n[3]][0] if n.startswith('ens') else NAME[n]
            print(f'  {c} {lab}: L {tv(T.val(f"{n}|L{c}"))}, W {tv(T.val(f"{n}|W{c}"))}; gain of W over L {D.t(T.gain(f"{n}|W{c}", f"{n}|L{c}"))}' + (f'; per set W-L ' + ' '.join(f'{s} {T.M[s][0, T.at[f"{n}|W{c}"]]-T.M[s][0, T.at[f"{n}|L{c}"]]:+.3f}' for s in SIX) if n == 'ensa' else ''))
        for fr in 'LW': print(f'  {c} {fr}: ensemble (a) over MoGe-2 {D.t(T.gain(f"ensa|{fr}{c}", f"moge2|{fr}{c}"))}')
        print(f'CUT {c} ens(a) L {tv(T.val(f"ensa|L{c}"))} W {tv(T.val(f"ensa|W{c}"))} gain W over L {D.t(T.gain(f"ensa|W{c}", f"ensa|L{c}"))} | vs MoGe-2 L {D.t(T.gain(f"ensa|L{c}", f"moge2|L{c}"))} W {D.t(T.gain(f"ensa|W{c}", f"moge2|W{c}"))}')


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
