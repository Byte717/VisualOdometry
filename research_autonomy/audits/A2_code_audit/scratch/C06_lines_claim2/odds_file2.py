import gzip, json, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
J = json.load(gzip.open(R+'/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
Z = np.load(R+'/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['fn']
for s in ('NYUv2', 'DDAD', 'KITTI', 'DIODE'):
    e = np.array(J['sets'][s]['e']); i = ds == s
    for r in range(5):
        best = min(((np.abs(np.sort(e[r]) - np.sort(E[i, runs.index(m)])).max(), m) for m in runs))
        print(s, r, J['models'][r], '-> closest run', best[1], 'maxdiff %.2e' % best[0])
    # places check
    p = np.array(J['sets'][s]['place']); print('  place ids sample', p[:10], 'n per place min/max', np.bincount(p).min(), np.bincount(p).max())
