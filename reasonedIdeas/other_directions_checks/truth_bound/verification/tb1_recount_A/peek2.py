import gzip, json, numpy as np, sys
R = sys.argv[1]
Z = np.load(f'{R}/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
print(list(Z['runs']))
E = Z['E']; print('nan count', np.isnan(E).sum(), 'per run', {r: int(n) for r, n in zip(Z['runs'], np.isnan(E).sum(0)) if n})
J = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
M = J['models']
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    m = Z['ds'] == s
    e = np.array(J['sets'][s]['e']); p = np.array(J['sets'][s]['place'])
    print(s, m.sum(), e.shape, 'places', len(np.unique(p)), 'pl match', np.all(Z['pl'][m] == p) if m.sum()==len(p) else 'len mismatch')
    for i, name in enumerate(M):
        cands = [r for r in Z['runs'] if r == name or r.startswith(name)]
        for r in cands:
            j = list(Z['runs']).index(r)
            d = np.nanmax(np.abs(E[m, j] - e[i]))
            if d < 1e-3: print('   ', name, '~', r, d)
for s in ['ZEDD','RELLIS-3D','FIORD']:
    p = np.array(J['sets'][s]['place']); print(s, 'places', len(np.unique(p)), list(np.unique(p))[:5])
