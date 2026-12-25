import json, gzip, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
Z = json.load(gzip.open(f'{R}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
z = np.load(f'{R}/results/dimed_errors/errors_44runs.npz', allow_pickle=True)
runs = list(z['runs']); E = z['E']; ds = z['ds']; pl = z['pl']; fn = z['fn']
for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
    e = np.array(Z['sets'][s]['e']); p = np.array(Z['sets'][s]['place'])
    m = ds == s
    print(s, e.shape, m.sum(), 'places dimed', len(set(pl[m])), 'stored', len(set(p)))
    for i, r in enumerate(Z['models']):
        d = E[m, runs.index(r)]
        # compare sorted values and in order
        same_order = np.allclose(d, e[i], atol=1e-9) if len(d) == e.shape[1] else None
        srt = np.allclose(np.sort(d), np.sort(e[i]), atol=1e-6) if len(d) == e.shape[1] else None
        print('   ', r, 'same order', same_order, 'same multiset', srt, 'max diff', np.abs(d - e[i]).max() if same_order is not None else None)
    # place mapping consistency
    if m.sum() == e.shape[1]:
        P = pl[m]; u = {}
        ok = all(u.setdefault(a, b) == b for a, b in zip(P, p))
        print('    place map consistent', ok, 'n distinct pairs', len(set(zip(P, p))))
