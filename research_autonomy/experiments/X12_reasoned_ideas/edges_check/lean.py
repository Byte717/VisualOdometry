import glob, os, sys, json, numpy as np
W = sys.argv[1]; M = ['foundationgeo', 'unik3d', 'metricanything_pointmap', 'unidepth_v2']; P = 6
B = [(1.35, 2), (2, 3), (3, 1e9), (2, 1e9)]
files = sorted(f for f in os.listdir(f'{W}/members/maps/foundationgeo_U'))
full = {f[:-4]: f for f in os.listdir(f'{W}/panel/full')}
idx = [json.loads(x) for x in open(f'{W}/members/foundationgeo.jsonl')]
ids = [r['id'].replace('/', '__') for r in idx if 'infinigen' in r.get('family', '').lower()]
rec = []; miss = 0; n0 = n1 = 0
for i, s in enumerate(ids):
    if s not in full: miss += 1; continue
    g = np.load(f'{W}/panel/full/{full[s]}')['depth']; D = [np.load(f'{W}/members/maps/{m}_U/{s}.npy').astype(np.float32) for m in M]; h, w = D[0].shape
    ys = np.minimum((np.arange(h)*g.shape[0]/h).astype(int), g.shape[0]-1); xs = np.minimum((np.arange(w)*g.shape[1]/w).astype(int), g.shape[1]-1); t = g[ys][:, xs]
    for tr in (0, 1):
        T = t.T if tr else t; L = [(d.T if tr else d) for d in D]
        with np.errstate(all='ignore'):
            l = np.log(np.where(T > 0, T, np.nan)); q = [np.log(np.where(d > 0, d, np.nan)) for d in L]
        win = np.lib.stride_tricks.sliding_window_view(l, 2*P, 1)
        a, b = win[..., :P], win[..., P:]; j = b[..., 0]-a[..., -1]
        ok = np.isfinite(win).all(-1) & (np.abs(j) >= np.log(1.35)) & (np.ptp(a, -1) < .05) & (np.ptp(b, -1) < .05)
        y, x = np.nonzero(ok); n0 += len(y)
        if not len(y): continue
        J = j[y, x]; far_right = J > 0; out = []; good = np.ones(len(y), bool)
        for v in q:
            z = np.lib.stride_tricks.sliding_window_view(v, 2*P, 1)[y, x]; la, lb = np.median(z[:, :3], 1), np.median(z[:, -3:], 1); jj = lb-la
            good &= np.isfinite(z).all(1) & (jj*np.sign(J) >= .5*np.abs(J)); near = np.where(far_right[:, None], z < ((la+lb)/2)[:, None], z < ((la+lb)/2)[:, None])
            nn = near.sum(1); out.append(nn-P)                      # near pixels in the window minus the true count P
        n1 += good.sum(); R = np.exp(np.abs(J)); O = np.array(out)
        for k in np.nonzero(good)[0]: rec.append((i, R[k], *O[:, k], int(far_right[k]), tr))
A = np.array(rec, float); np.random.seed(0); print('photos', len(ids), 'without truth file', miss, 'clean edges', n0, 'kept in all four', n1, 'photos with edges', len(np.unique(A[:, 0])))
ph = np.unique(A[:, 0])
def stat(c, lo, hi, extra=None):
    m = (A[:, 1] >= lo) & (A[:, 1] < hi) if extra is None else (A[:, 1] >= lo) & (A[:, 1] < hi) & extra
    v = c(A[m]); p = A[m, 0]; u, inv = np.unique(p, return_inverse=True); e = np.bincount(inv, v)/np.bincount(inv); bs = [e[np.random.randint(0, len(e), len(e))].mean() for _ in range(2000)]
    return '%+.3f [%+.3f, %+.3f] n=%d/%d' % (e.mean(), *np.percentile(bs, [2.5, 97.5]), len(e), m.sum())
for lo, hi in B:
    print('R %.2f-%s' % (lo, hi if hi < 1e8 else 'inf'))
    for k, m in enumerate(M): print('   %-24s' % m, stat(lambda a: a[:, 2+k], lo, hi), ' sd per edge %.2f' % A[(A[:, 1] >= lo) & (A[:, 1] < hi), 2+k].std())
    for k in (2, 3, 0): 
        o = 1; print('   %-24s' % (M[k]+' - unik3d'), stat(lambda a: a[:, 2+k]-a[:, 3], lo, hi))
print('check by side and axis, R>=2, foundationgeo, unik3d')
for nm, c in (('far right', A[:, 6] == 1), ('far left', A[:, 6] == 0), ('rows', A[:, 7] == 0), ('columns', A[:, 7] == 1)): print('  ', nm, stat(lambda a: a[:, 2], 2, 1e9, c), stat(lambda a: a[:, 3], 2, 1e9, c))
