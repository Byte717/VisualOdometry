"""R1.0 numbers again with own code; test of the line label against shuffled labels; own version of the R2 lineage regression."""
import itertools as it, sys
from pathlib import Path
import numpy as np
from nums import places, cosm
H = Path(__file__).parent; SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
F5 = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']; A8 = ['moge2', 'moge3', 'foundationgeo', 'metricanything_pointmap', 'depth_pro', 'depthpro2', 'unidepth_v2', 'unik3d']

def main(argc, *argv):
    z = np.load(H/'dimed.npz'); R = list(z['runs']); ds, pl = z['ds'], z['pl']; X = lambda ms: z['E'][:, [R.index(m) for m in ms]].astype(float); rng = np.random.default_rng(1)
    E = X(F5); C = E.copy()
    for s in SETS: C[ds == s] -= C[ds == s].mean(0)
    V = np.cov(C.T, bias=True); o = ~np.eye(5, dtype=bool); L = [0, 0, 1, 2, 2]; same = np.array([[a == b for a in L] for b in L]) & o
    print('R1.0 five models, photos pooled, set means removed: shared share %.3f, mean correlation %.3f' % (V[o].mean()/np.diag(V).mean(), np.corrcoef(C.T)[o].mean()))
    print('   the same split by line (moge2+foundationgeo | depthpro2 | unidepth_v2+unik3d): inside %.3f, across %.3f' % (V[same].mean()/np.diag(V).mean(), V[o & ~same].mean()/np.diag(V).mean()))
    vs = [np.cov(E[ds == s].T, bias=True) for s in SETS]; print('   per set then mean: %.3f' % np.mean([v[o].mean()/np.diag(v).mean() for v in vs]), {s: round(float(v[o].mean()/np.diag(v).mean()), 2) for s, v in zip(SETS, vs)})
    W = np.array([1/(ds == s).sum()/7 for s in ds]); mac = lambda x: float((np.abs(x)*W).sum())
    per = lambda x: np.array([np.abs(x[ds == s]).mean() for s in SETS])
    print('single', {m: round(mac(E[:, i]), 4) for i, m in enumerate(F5)})
    S = {k: {c: per(E[:, c].mean(1)) for c in it.combinations(range(5), k)} for k in range(1, 6)}
    for k in S: v = sorted((p.mean(), c) for c, p in S[k].items()); print('  k=%d mean over subsets %.4f best %.4f %s worst %.4f' % (k, np.mean([a for a, _ in v]), v[0][0], '+'.join(F5[i] for i in v[0][1]), v[-1][0]))
    T = S[3]; h = []
    for j in range(7): c = min(T, key=lambda c: np.delete(T[c], j).mean()); h.append(T[c][j])
    print('  trio chosen on the other six sets, scored on the seventh: %.4f' % np.mean(h))
    E8 = X(A8); v = sorted((per(E8[:, c].mean(1)).mean(), c) for c in it.combinations(range(8), 3)); print('  best trio of all 8 models: %.4f %s; of trios with one model per line (MoGe, Uni, Depth Pro 2): mean %.4f, best %.4f' % (v[0][0], '+'.join(A8[i] for i in v[0][1]), *(lambda q: (np.mean(q), min(q)))([a for a, c in v if 5 in c and len(set(c) & {0, 1, 2, 3}) == 1 and len(set(c) & {6, 7}) == 1])))
    # bootstrap of best trio minus all five, places drawn in sets
    G = {s: [np.where((ds == s) & (pl == p))[0] for p in np.unique(pl[ds == s])] for s in SETS}; bt = list(min(T, key=lambda c: T[c].mean())); d = []
    a, b = np.abs(E[:, bt].mean(1)), np.abs(E.mean(1))
    for _ in range(1000):
        q = [np.concatenate([G[s][j] for j in rng.integers(0, len(G[s]), len(G[s]))]) for s in SETS]; d.append(np.mean([a[i].mean() for i in q])-np.mean([b[i].mean() for i in q]))
    print('  best trio minus five: %.4f [%.4f, %.4f]' % (mac(E[:, bt].mean(1))-mac(E.mean(1)), *np.percentile(d, [2.5, 97.5])))
    # label test
    LU = {'metricanything_pointmap': 'M', 'foundationgeo': 'M', 'moge2': 'M', 'moge3': 'M', 'unidepth_v2': 'U', 'unik3d': 'U', 'depth_pro': 'P', 'depthpro2': 'P'}
    LK = {'metricanything_pointmap_withK': 'M', 'foundationgeo_withK': 'M', 'moge2_withK': 'M', 'moge3_withK': 'M', 'unidepth_v2_withK': 'U', 'unik3d_withK': 'U', 'depth_pro_withK': 'P', 'depthpro2_withK': 'P', 'metricanything_depthmap': 'A', 'metric3d_v2_vitg_withK': '3', 'da3_metric_withK': 'D', 'depthvlm_withK': 'V'}
    LFG = lambda d: {k: ('F' if k.startswith('foundationgeo') else v) for k, v in d.items()}; LSP = {k: ('P' if k == 'metricanything_depthmap' else v) for k, v in LK.items()}
    for tag, Lb in (('no camera, FG in MoGe', LU), ('no camera, FG own line', LFG(LU)), ('true camera, FG in MoGe, MA depth map own line', LK), ('true camera, table as in the spec (MA depth map in Depth Pro)', LSP), ('true camera, FG own line, MA depth map own line', LFG(LK))):
        ms = list(Lb); D = places(ds, pl, X(ms)); P = np.mean([cosm(A) for s, (u, A) in D.items()], 0); Pc = np.mean([cosm(A, 1) for s, (u, A) in D.items()], 0); l = np.array(list(Lb.values())); iu = np.triu_indices(len(ms), 1)
        def st(l, P): q = (l[iu[0]] == l[iu[1]]); return P[iu][q].mean(), P[iu][~q].mean()
        for nm, Q in (('cosine', P), ('correlation about set means', Pc)):
            a, b = st(l, Q); n = [np.subtract(*st(rng.permutation(l), Q)) for _ in range(20000)]; print('%s, seven sets, %d models, %s: inside a line %.2f, across %.2f; shuffled labels as large or larger: p = %.4f' % (tag, len(ms), nm, a, b, np.mean(np.array(n) >= a-b-1e-12)))
        print('   ', '  '.join(f'{m[:16]}' for m in ms))
        for m, r in zip(ms, P): print('   %-30s' % m, ' '.join('%5.2f' % x for x in r))
    # R2 regression, own code: gain of a pair over its better member on: accuracy terms, label, error correlation
    FAM = {**{m: 'moge' for m in ('moge2', 'moge2_vitb', 'moge2_vits', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'metricanything_pointmap')}, 'foundationgeo': 'fg', **{m: 'ud' for m in ('unidepth_v2', 'unidepth_v2_vitb', 'unidepth_v2_vits')}, **{m: 'uk' for m in ('unik3d', 'unik3d_vitb', 'unik3d_vits')}, 'depth_pro': 'dp', **{m: 'dp2' for m in ('depthpro2', 'depthpro2_b', 'depthpro2_h', 'depthpro2_s')}}
    ms = list(FAM); E = X(ms); M = np.array([[np.abs(E[ds == s, i]).mean() for s in SETS] for i in range(len(ms))]); rho = np.mean([np.corrcoef(E[ds == s].T) for s in SETS], 0); pa = list(it.combinations(range(len(ms)), 2))
    g = np.array([100*np.mean([1-np.abs(E[ds == s][:, [i, j]].mean(1)).mean()/min(M[i, k], M[j, k]) for k, s in enumerate(SETS)]) for i, j in pa]); r = np.array([rho[p] for p in pa])
    acc = np.array([[np.mean(np.maximum(M[i], M[j])/np.minimum(M[i], M[j])), M[i].mean()+M[j].mean(), abs(M[i].mean()-M[j].mean())] for i, j in pa])
    for tag, mp in (('FoundationGeo separate', {}), ('FoundationGeo in MoGe', {'fg': 'moge'}), ('table of LINES_SPEC (FG in MoGe, UniDepth+UniK3D, Depth Pro 1+2)', {'fg': 'moge', 'ud': 'uni', 'uk': 'uni', 'dp2': 'dp'})):
        f = [mp.get(FAM[m], FAM[m]) for m in ms]; y = np.array([f[i] == f[j] for i, j in pa], float); sd = lambda A: (A-A.mean(0))/A.std(0)
        fit = lambda *c: np.linalg.lstsq(np.c_[np.ones(len(pa)), sd(np.column_stack(c))], g, rcond=None)[0][1:]
        # model bootstrap, as R2: draw 19 models with replacement, use the pairs of different models
        ix = {p: k for k, p in enumerate(pa)}; bs = []
        for _ in range(1500):
            c = rng.integers(0, len(ms), len(ms)); k = [ix[tuple(sorted(p))] for p in it.combinations(c, 2) if p[0] != p[1]]
            if 0 < y[k].mean() < 1: Z = lambda *q: np.linalg.lstsq(np.c_[np.ones(len(k)), sd(np.column_stack(q)[k])], g[k], rcond=None)[0][1:]; bs.append([Z(acc, y)[-1], *Z(acc, y, r)[-2:]])
        q = np.percentile(bs, [2.5, 97.5], axis=0); pt = [fit(acc, y)[-1], *fit(acc, y, r)[-2:]]
        print('R2 regression,', tag, '| same-line pairs %d, mean rho same %.2f cross %.2f |' % (y.sum(), r[y == 1].mean(), r[y == 0].mean()), 'label alone %.1f [%.1f, %.1f]; label with rho %.1f [%.1f, %.1f]; rho %.1f [%.1f, %.1f]' % sum(((pt[k], q[0, k], q[1, k]) for k in range(3)), ()))
    return 0

if __name__ == '__main__':
    a = sys.argv; exit(main(len(a), *a))
