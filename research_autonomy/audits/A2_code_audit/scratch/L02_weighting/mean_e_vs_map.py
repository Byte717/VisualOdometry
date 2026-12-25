"""How close is 'average = mean of the members' e' (used for all seven-benchmark averages: 5.1, Table 3, S2, S5, S6) to the e of the averaged ln-depth map (Table 1)? Gate 1 records hold both."""
import gzip, json
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
for arm in 'UK':
    A = {}; G = {}
    for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
        d = {}
        for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == arm and (m in ENS or m == 'ensemble'): d.setdefault(r['id'], {})[m] = r['e_med']; d[r['id']]['scene'] = r['scene']
        ids = sorted(d); mp = np.array([d[i]['ensemble'] for i in ids]); me = np.array([np.mean([d[i][m] for m in ENS]) for i in ids]); ma = np.array([d[i]['metricanything_pointmap'] for i in ids]); sc = np.array([d[i]['scene'] for i in ids])
        pm = lambda x: np.mean([np.abs(x[sc == u]).mean() for u in np.unique(sc)])
        A[s] = (pm(mp), pm(me), pm(ma)); print(arm, s, 'median |map - mean of e| %.4f max %.4f; mean|e| map %.4f, mean-of-e %.4f, MA %.4f' % (np.median(np.abs(mp-me)), np.abs(mp-me).max(), *A[s]))
    m = np.mean(list(A.values()), 0); print(arm, 'gain over MA, sets equal: map %.2f%%, mean of e %.2f%%' % (100*(1-m[0]/m[2]), 100*(1-m[1]/m[2])))
