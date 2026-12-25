"""5.1: 'Over UniK3D, the best of the five models that we ran on these photos'. Which model is best on Gate 1 (unknown camera), sets equal with places equal (as Table 1) and with photos equal?"""
import gzip, json
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
M = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'ensemble']
for arm in 'UK':
    P, Q = {m: [] for m in M}, {m: [] for m in M}
    for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
        d = {}
        for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == arm and m in M: d.setdefault(m, {}).setdefault(r['scene'], []).append(abs(r['e_med']))
        for m in M: P[m].append(np.mean([np.mean(v) for v in d[m].values()])); Q[m].append(np.mean(np.concatenate(list(d[m].values()))))
    print(arm, 'places equal:', {m: round(float(np.mean(P[m])), 4) for m in M}); print(arm, 'photos equal:', {m: round(float(np.mean(Q[m])), 4) for m in M})
