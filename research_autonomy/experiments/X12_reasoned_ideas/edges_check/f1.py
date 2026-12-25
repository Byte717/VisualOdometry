import json, sys, numpy as np
PAN, MAPS, IDX = sys.argv[1:4]; TH = np.linspace(1.05, 1.25, 10); WT = TH/TH.sum(); M = ['foundationgeo', 'unik3d', 'metricanything_pointmap', 'unidepth_v2']
def edges(d, t):
    r = d[:, 1:]/d[:, :-1]; c = d[1:]/d[:-1]; return r > t, 1/r > t, c > t, 1/c > t
def f1(p, g):
    ok = (g > 0) & (p > 0); p = np.where(ok, p, np.nan); g = np.where(ok, g, np.nan); o = 0; n = 0
    with np.errstate(all='ignore'):
        for t, w in zip(TH, WT):
            P, G = edges(p, t), edges(g, t); hit = [(a & b).sum() for a, b in zip(P, G)]
            pr = np.mean([h/max(a.sum(), 1) for h, a in zip(hit, P)]); rc = np.mean([h/max(b.sum(), 1) for h, b in zip(hit, G)]); o += w*(2*pr*rc/(pr+rc) if pr+rc else 0); n += sum(b.sum() for b in G)
    return o, n/len(TH)
idx = [json.loads(x) for x in open(IDX)]; idx = [r for r in idx if 'infinigen' in r['family'].lower()]; rows = []; skip = 0
for r in idx:
    s = r['id'].replace('/', '__'); g = np.load(f'{PAN}/{s}.npz')['depth'].astype(np.float32); D = [np.load(f'{MAPS}/{m}_U/{s}.npy').astype(np.float32) for m in M]; h, w = D[0].shape
    if g.shape[0] != 2*h or g.shape[1] != 2*w: skip += 1; continue
    a = g[::2, ::2]; v = [f1(a, a)] + [f1(q, a) for q in (g[::2, 1::2], g[1::2, ::2], g[1::2, 1::2])] + [f1(d, a) for d in D]
    if v[0][1] < 200: continue
    b = np.zeros_like(a); b[:, 1:] = a[:, :-1]; rows.append([x[0] for x in v]+[f1(b, a)[0]]+['nature' in s])
A = np.array(rows, float); rng = np.random.default_rng(0); print('photos', len(idx), 'other size', skip, 'scored (200+ edge pairs)', len(A))
def ci(v): b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1); return '%.3f [%.3f, %.3f] median %.3f' % (v.mean(), *np.percentile(b, [2.5, 97.5]), np.median(v))
N = ['truth, same pixels', 'truth, half px right', 'truth, half px down', 'truth, half px both']+M+['truth, one px right']
for nm, m in (('all', slice(None)), ('indoor', A[:, -1] == 0), ('nature', A[:, -1] == 1)):
    print(nm, len(A[m])); [print('   %-26s %s' % (N[k], ci(A[m][:, k]))) for k in range(9)]
