import gzip, json, numpy as np
R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
J = json.load(gzip.open(R+'/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))
print([k for k in J if k != 'sets'], {k: J[k] for k in J if k != 'sets'} if len(json.dumps({k: J[k] for k in J if k != 'sets'})) < 2000 else '')
Z = np.load(R+'/results/dimed_errors/errors_44runs.npz'); E, runs, ds, fn = Z['E'], Z['runs'].tolist(), Z['ds'], Z['fn']
for s, v in J['sets'].items():
    e = np.array(v['e']); p = np.array(v['place']); print(s, e.shape, 'places', len(set(p.tolist())), list(v.keys()))
    if s in ('NYUv2', 'DDAD', 'KITTI'):
        i = ds == s
        for m in ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo'):
            for sfx in ('', '_withK'):
                x = E[i, runs.index(m+sfx)]
                for r in range(e.shape[0]):
                    if e.shape[1] == len(x) and np.allclose(np.sort(e[r]), np.sort(x)): print('   row', r, '=', m+sfx)
