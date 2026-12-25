import json, os, sys, numpy as np
MODE, PAN, MAPS, IDX = sys.argv[1:5]; P = 6
M = ['foundationgeo', 'unik3d', 'metricanything_pointmap', 'unidepth_v2'] if MODE == 'pano' else ['moge2', 'unik3d', 'foundationgeo', 'metricanything_pointmap', 'unidepth_v2']
idx = [json.loads(x) for x in open(IDX)]; idx = [r for r in idx if r.get('reg', 'U') == 'U' and (MODE != 'pano' or 'infinigen' in r['family'].lower())]
rec = []; sc = []; seen = {}; n0 = 0
def near(n, m): return np.minimum((np.arange(n)*m/n).astype(int), m-1)
for i, r in enumerate(idx):
    s = r['id'].replace('/', '__'); f = f'{PAN}/{s}.npz'
    if not os.path.exists(f): print('missing', f.split('/')[-1]); continue
    g = np.load(f)['depth']; D = [np.load(f'{MAPS}/{m}_U/{s}.npy').astype(np.float32) for m in M]; h, w = D[0].shape; k = 384/max(h, w)
    if k < 1:
        hh, ww = round(h*k), round(w*k); D = [d[near(hh, d.shape[0])][:, near(ww, d.shape[1])] for d in D]; h, w = hh, ww
    t = g[near(h, g.shape[0])][:, near(w, g.shape[1])]; u = seen.setdefault(r['scene'] if MODE != 'pano' else s, len(seen))
    for tr in (0, 1):
        T = t.T if tr else t
        with np.errstate(all='ignore'):
            l = np.log(np.where(T > 0, T, np.nan)); q = [np.log(np.where((d.T if tr else d) > 0, d.T if tr else d, np.nan)) for d in D]
        win = np.lib.stride_tricks.sliding_window_view(l, 2*P, 1); a, b = win[..., :P], win[..., P:]; j = b[..., 0]-a[..., -1]
        y, x = np.nonzero(np.isfinite(win).all(-1) & (np.abs(j) >= np.log(1.35)) & (np.ptp(a, -1) < .05) & (np.ptp(b, -1) < .05)); n0 += len(y)
        if not len(y): continue
        J = j[y, x]; good = np.ones(len(y), bool); out = []
        for v in q:
            z = np.lib.stride_tricks.sliding_window_view(v, 2*P, 1)[y, x]; la, lb = np.median(z[:, :3], 1), np.median(z[:, -3:], 1)
            good &= np.isfinite(z).all(1) & ((lb-la)*np.sign(J) >= .5*np.abs(J)); ea, eb = np.exp(la), np.exp(lb)
            for c in ((la+lb)/2, np.log(2/(1/ea+1/eb)), np.log((ea+eb)/2)): out.append((z < c[:, None]).sum(1)-P)     # log, 1/depth, plain-depth midpoint
        R = np.exp(np.abs(J)); O = np.array(out)
        for k_ in np.nonzero(good)[0]: rec.append((u, R[k_], *O[:, k_]))
A = np.array(rec, float); rng = np.random.default_rng(0); print(MODE, 'photos', len(idx), 'groups', len(seen), 'clean edges', n0, 'kept in all', len(A), 'groups with edges', len(np.unique(A[:, 0])))
def stat(v, m):
    p = A[m, 0]; v = v[m]; q_, inv = np.unique(p, return_inverse=True)
    if len(q_) < 3: return 'too few'
    e = np.bincount(inv, v)/np.bincount(inv); bs = e[rng.integers(0, len(e), (2000, len(e)))].mean(1); return '%+.3f [%+.3f, %+.3f] n=%d/%d' % (e.mean(), *np.percentile(bs, [2.5, 97.5]), len(e), m.sum())
c = lambda k, mid: A[:, 2+3*k+mid]
for lo, hi in ((1.35, 1e9), (1.35, 2), (2, 3), (3, 1e9), (2, 1e9)):
    m = (A[:, 1] >= lo) & (A[:, 1] < hi); print('R %.2f-%s' % (lo, hi if hi < 1e8 else 'inf'), 'median R %.2f' % np.median(A[m, 1]) if m.any() else '')
    if not m.any(): continue
    for mid, nm in enumerate(('log mid', '1/depth mid', 'depth mid')):
        for k, n in enumerate(M): print('  %-12s %-24s %s   minus unik3d %s' % (nm, n, stat(c(k, mid), m), '' if k == 1 else stat(c(k, mid)-c(1, mid), m)))
if MODE == 'pano':
    m = A[:, 1] >= 2; S = {p: A[m & (A[:, 0] == p), 5].std() for p in np.unique(A[m, 0]) if (m & (A[:, 0] == p)).sum() >= 20}; v = sorted(S.values()); a, b = v[len(v)//3], v[2*len(v)//3]; g_ = np.array([S.get(p, -1) for p in A[:, 0]])
    for nm, z in (('surest third', (g_ >= 0) & (g_ < a)), ('middle', (g_ >= a) & (g_ < b)), ('least sure', g_ >= b)): print('control spread', nm, 'mean sd %.2f' % g_[z & m].mean(), 'foundationgeo', stat(c(0, 0), z & m), 'unik3d', stat(c(1, 0), z & m))
