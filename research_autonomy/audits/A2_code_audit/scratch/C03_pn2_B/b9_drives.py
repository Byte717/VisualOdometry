import sys, gzip, json, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import paper_numbers_2 as Q, paper_numbers as P
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
T = Q.table(pub, 'U', [P.M2, P.MA, P.UD, P.UK], Q.TEN)
# place order in table = sorted keys order of ids -> place keys inserted as first seen; rebuild scene names
ROOT = Q.ROOT
block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{ROOT}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt')) if r['arm'] == 'moge2/U'}
order = list(dict.fromkeys(block[i] for i in sorted(block)))
assert len(order) == len(T['RELLIS-3D'])
V = {'all': ((0, 1), (2, 3)), 'noM2': ((1,), (2, 3)), 'noMA': ((0,), (2, 3)), 'noUD': ((0, 1), (3,)), 'noUK': ((0, 1), (2,))}
for n, (a, b) in V.items():
    X = Q.pair({'R': T['RELLIS-3D']}, a, b)['R']
    drv = np.array([o.split('_')[0] for o in order]); D = sorted(set(drv))
    # drive-level: weights over blocks = weight of drive / blocks in drive
    W5, p = Q.every(len(D))
    Wb = np.array([[w[D.index(d)]/np.sum(drv == d) for d in drv] for w in W5])
    d = Q.ends(Q.lines(X, Wb), p)
    v = P.two_lines(X)
    print(n, 'c', round(v[0], 2), np.round(d[:, 0], 2), 'c_place', round(v[1], 2), np.round(d[:, 1], 2))
print('random 10,000 drive draws, seed', Q.SEED)
g = np.random.default_rng(Q.SEED)
for n, (a, b) in V.items():
    X = Q.pair({'R': T['RELLIS-3D']}, a, b)['R']
    w5 = Q.draw(5, g); Wb = np.array([[w[D.index(d)]/np.sum(drv == d) for d in drv] for w in w5])
    d = Q.ends(Q.lines(X, Wb)); print(n, 'c', np.round(d[:, 0], 2), 'c_place', np.round(d[:, 1], 2), 'share of draws with c_place<=0', round(float(np.mean(Q.lines(X, Wb)[:, 1] <= 0)), 4))
