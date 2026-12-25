"""Second part of e28_without_diode.py: numbers of reports/PAPER_DRAFT.md that contain DIODE and that the first part left out, printed again without DIODE (asked for by reports/draft_check/review_diode.md).
Exposed photos, stored records only; no model is run, no depth is opened. No new test and no new mark: same photos, same definitions, one set left out.
usage: python code/x12/e28_without_diode_2.py > code/x12/e28_without_diode_2.out.txt            under a minute of computing, writes nothing itself
Input: results/dimed_errors/errors_44runs.npz (sha256 checked by the first part). Part 5 holds numbers typed in from the tables of [1], arXiv 2611.20518 (HTML version, read 2026-12-23).
Reading, places, draws and the countings P, F and T are those of the first part. An own constant = the number with the lowest mean |e + k| on the OTHER benchmarks of the list (places equal, sets equal), fitted again in every draw, as in code/paper_numbers_2.py, parts B4 and B5."""
import itertools

import numpy as np

import e28_without_diode as D

SEVEN, SIX, M2, MA, FG, UD, UK, DP, DPH, A = D.SEVEN, D.SIX, D.M2, D.MA, D.FG, D.UD, D.UK, D.DP, D.DPH, np.abs
NAME = {DPH: 'largest Depth Pro 2', MA: 'MetricAnything', UK: 'UniK3D-L', FG: 'FoundationGeo-1.1', DP: 'Depth Pro 2 L', UD: 'UniDepthV2-L'}
ends = lambda x: (x[0], *np.percentile(x[1:], [2.5, 97.5]))
both = lambda f: (f(SEVEN), f(SIX))


def without(sets, *out): return [s for s in sets if s not in out]


def own_constant(e, ds, pl, sets, draws, chunk=1000):
    """Mean |e + k| with k fitted on the other sets of the list: row 0 = the data, then one row per draw. The draws are those of D.means. Also the constants of row 0."""
    place, w = {}, {}
    for i, s in enumerate(SEVEN):
        if s in sets:
            _, j, c = np.unique(pl[ds == s], return_inverse=True, return_counts=True); n = len(c)
            place[s] = j, 1/c[j]; w[s] = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)[:draws]])/n
    v = np.concatenate([-e[ds == s] for s in sets]); lab = np.concatenate([np.full((ds == s).sum(), q) for q, s in enumerate(sets)]); o = np.argsort(v, kind='stable'); v, lab = v[o], lab[o]; out = np.zeros(draws+1); first = {}
    for a in range(0, draws+1, chunk):
        W = np.hstack([w[s][a:a+chunk][:, place[s][0]]*place[s][1] for s in sets])[:, o]
        for q, s in enumerate(sets):
            c = np.cumsum(W*(lab != q), 1); k = v[(c >= c[:, -1:]/2).argmax(1)]; m = lab == q; out[a:a+chunk] += (W[:, m]*A(k[:, None]-v[m])).sum(1)/len(sets)
            if a == 0: first[s] = k[0]
    return out, first


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, _ = D.read_public(); K = lambda m: E[m+'_withK']; line = D.line; t = D.t; P = lambda X: D.means(X, ds, pl); F = lambda X: D.means(X, ds, own, True); PT = np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl)
    print('Raw size error or gain in %, exposed photos. "draft" = printed in reports/PAPER_DRAFT.md. Columns: what | draft | seven sets, computed here | six sets without DIODE\n')

    print('1. TRUE CAMERA FOR BOTH, LARGEST DEPTH PRO 2 OVER MOGE-2, WITHOUT HAMMER (section 5.5)')
    seed = D.SEED
    for i in range(5):
        D.SEED = seed+i; f = lambda G, q: both(lambda S: t(D.gain(G, 1, 0, without(S, *q)))); X = np.stack([A(K(M2)), A(K(DPH))], 1); G = P(X)
        if i == 0: line('without HAMMER, counting P', '-5.9 [-15.2, 2.8]', *f(G, ['HAMMER'])); line('without KITTI, counting P', '16.4 [1.8, 28.5]', *f(G, ['KITTI'])); line('without HAMMER, photos equal in a set', '-', *f(F(X), ['HAMMER']))
        else: line(f'without HAMMER, counting P, other random draws, no. {i}', '-', *f(G, ['HAMMER']))
    D.SEED = seed

    print('\n2. CAMERA UNKNOWN: ONE CONSTANT FITTED ON THE OTHER BENCHMARKS, OVER MOGE-2 (section 5.4), 10,000 draws')
    raw = P(np.stack([A(E[M2]), A(E[M2]+D.CONST)], 1)); base = {len(S): own_constant(E[M2], ds, pl, S, D.DRAWS) for S in (SEVEN, SIX)}
    line('constant fitted on the other benchmarks', '4.2 [.6, 8.5]', *both(lambda S: t(ends(100*(1-base[len(S)][0]/D.mean(raw, S)[:, 0]))))); line('the fixed constant .0407', '7.9 [5.4, 10.7]', *both(lambda S: t(D.gain(raw, 1, 0, S))))
    for S in (SEVEN, SIX): print(f'   constants, {len(S)} sets: '+', '.join(f'{s} {k:+.4f}' for s, k in base[len(S)][1].items()))

    print('\n3. CAMERA UNKNOWN: EVERY MODEL WITH ITS OWN CONSTANT FROM THE OTHER BENCHMARKS, OVER MOGE-2 WITH ITS OWN (Table 5, third column), 4,000 draws')
    draft = {DPH: '19.6 [10.5, 27.3]', MA: '17.5 [10.9, 24.1]', UK: '10.2 [.1, 19.0]', FG: '5.8 [-6.3, 15.8]', DP: '4.4 [-4.4, 11.7]', UD: '-19.9 [-33.6, -8.3]'}
    for m, n in NAME.items(): line(f'{n}, own constants', draft[m], *both(lambda S: t(ends(100*(1-own_constant(E[m], ds, pl, S, 4000)[0]/base[len(S)][0][:4001])))))

    print('\n4. OTHER NUMBERS THAT THE FIRST PART LEFT OUT')
    enc = dict(moge2='v2', moge3='v2', metricanything_pointmap='v2', foundationgeo='v3', unidepth_v2='v2', unik3d='v2', depth_pro='v2', depthpro2='v3', metricanything_depthmap='v3', metric3d_v2='v2', da3_metric='v2', depthvlm='other')
    ln = dict(moge2='M', moge3='M', metricanything_pointmap='M', foundationgeo='F', unidepth_v2='U', unik3d='U', depth_pro='D', depthpro2='D', metricanything_depthmap='M', metric3d_v2='3', da3_metric='T', depthvlm='V')
    def alike(use, col, S):
        """Mean correlation inside a set, photos equal, models of different lines: encoder of the same family, of another; difference with models redrawn 4,000 times."""
        C = np.mean([np.corrcoef(np.stack([col(m)[ds == s] for m in use])) for s in S], 0); n = len(use); diff = np.array([[ln[a] != ln[b] for b in use] for a in use]); same = np.array([[enc[a] == enc[b] for b in use] for a in use]); up = np.triu(np.ones((n, n), bool), 1); g = np.random.default_rng([seed, 99]); d = []
        for _ in range(4000):
            c = np.ix_(*[g.integers(n, size=n)]*2); a, b = (C[c][up & diff[c] & (same[c] == w)] for w in (True, False)); d.append(a.mean()-b.mean() if len(a) and len(b) else np.nan)
        a, b = (C[up & diff & (same == w)].mean() for w in (True, False)); return f'{a:.2f} and {b:.2f}, difference {a-b:.2f} [{np.nanpercentile(d, 2.5):.2f}, {np.nanpercentile(d, 97.5):.2f}]'
    withk = lambda m: E[m] if m in ('metric3d_v2', 'metricanything_depthmap') else K(m)
    for what, use, col, old in (('camera unknown, 8 models', list(enc)[:8], lambda m: E[m], '.44 and .47'), ('true camera, 8 models', list(enc)[:8], withk, '.46 and .51'), ('true camera, 12 models', list(enc), withk, '.47 and .43')): line(f'section 3.2, correlation, same encoder family and other, {what}', old, *both(lambda S: alike(use, col, S)))
    Q = F(np.stack([A(E[m]) for m in D.FIXED8]+[A(np.mean([E[m] for m in D.FIVE], 0))], 1))
    def again(S):
        """Average of five over the model chosen on the other sets, the choice repeated in every draw."""
        x = sum(np.take_along_axis(Q[s][:, :8], np.mean([Q[q][:, :8] for q in S if q != s], 0).argmin(1)[:, None], 1)[:, 0] for s in S); return t(ends(100*(1-sum(Q[s][:, 8] for s in S)/x)))
    line('section 5.1, average of five over the chosen model, choice repeated in every draw, camera unknown', '22.7 [10.1, 33.2]', *both(again))
    one = D.means(np.stack([A(E[MA]), A(E[DPH])], 1), ds, PT); LU = dict(M=[M2, 'moge3', MA], U=[UD, UK], F=[FG], D=[D.DP1, DP]); B = D.by_lines(E, ds, PT, LU)
    line('note of Table 3, camera unknown (counting T): MetricAnything alone; largest Depth Pro 2 alone; three lines', '.112; .108; .107', *both(lambda S: '; '.join(f'{x:.3f}' for x in (*D.mean(one, S)[0], D.line_table(B, S)[3][0][0]))))
    L1 = D.by_lines(E, ds, PT, dict(M=[M2, 'moge3', MA, FG], U=[UD, UK], D=[D.DP1, DP])); line('S3, first count of lines, camera unknown (counting T): second line; third line', '17.6 [14.7, 20.7]; 9.5 [7.2, 12.1]', *both(lambda S: '; '.join(t(ends(D.line_table(L1, S)[n][1])) for n in (2, 3))))
    N = P(np.stack([A(E[m]) for m in (M2, UK, FG, DP)], 1))
    for i, (m, old) in enumerate(((UK, '-0.8 [-12.9, 9.6]'), (FG, '-4.3 [-18.0, 7.1]'), (DP, '-1.4 [-10.5, 6.3]')), 1): line(f'section 5.5, {NAME[m]} over MoGe-2, camera unknown, without KITTI', old, *both(lambda S: t(D.gain(N, i, 0, without(S, 'KITTI')))))
    G = P(np.stack([E[M2], K(M2)], 1)); line('mean signed error of MoGe-2 (counting P): camera unknown; true camera', '-', *both(lambda S: '; '.join(f'{x:+.3f}' for x in D.mean(G, S)[0])))

    print('\n5. SHARES QUOTED FROM [1], typed in from its tables; no photo of ours is counted here')
    n = dict(zip(SEVEN, (654, 652, 454, 100, 1000, 771, 775))); six = dict(zip(SEVEN, (3, 0, 7, 1, 3, 173, 221))); m = lambda S: f'{np.mean([100*six[s]/n[s] for s in S]):.2f}'
    line('Table 5 of [1], true camera: at least 6 of 12 models fail, sets equal; photos '+', '.join(f'{s} {six[s]} of {n[s]}' for s in SEVEN), '7.8', *both(m))
    h, d = 100*221/775, 100*113/771; low, high = (7*x-d-h for x in (6.35, 6.45)); line(f'Appendix G of [1], true camera: at least 4 of 6 families fail; HAMMER 209 + 12 = 221 photos, DIODE 113, the five others 6 together, which add {low:.1f} to {high:.1f} points because the mean is 6.4', '6.4', '6.4 (as given)', f'{(h+low)/6:.2f} to {(h+high)/6:.2f}')
    f = dict(zip(SEVEN, (259, 1086, 1477, 133, 2475, 5161, 5555))); q = dict(zip(SEVEN, (89.2, 94.8, 87.2, 92.5, 53.0, 77.2, 87.0))); line(f'Table F.1 of [1], 20 runs pooled, 12 with and 8 without the true camera: share of failures that are of size only; DIODE holds {f["DIODE"]:,} of the {sum(f.values()):,} failures', '79.3', *both(lambda S: f'{sum(f[s]*q[s] for s in S)/sum(f[s] for s in S):.1f}'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
