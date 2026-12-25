"""L01 check: Table 4 RELLIS-3D with whole drives (5) redrawn instead of 20 blocks of time. Exact over all multisets of drives.
Two ways: (a) cluster draw: blocks kept as the units of c, each block weighted by how often its drive is drawn; (b) drive means as units."""
import sys, json, gzip, itertools, math
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import paper_numbers as P
import paper_numbers_2 as P2
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
np.seterr(all='ignore')
block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt'))}
order = list(dict.fromkeys(block[i] for i in sorted(block)))
drv = [o.split('_')[0] for o in order]; ud = sorted(set(drv)); di = np.array([ud.index(d) for d in drv])
print('blocks', len(order), 'drives', len(ud), 'blocks per drive', [int((di == k).sum()) for k in range(len(ud))])
for arm in 'UK':
    T = P2.table(PUB, arm, [P.M2, P.MA, P.UD, P.UK], ['RELLIS-3D'])
    X = P2.pair(T)['RELLIS-3D']; assert len(X) == len(order)
    v = P.two_lines(X)
    # 20 blocks exact is too many (C(39,19)); use bootstrap as in the paper
    g = np.random.default_rng(20261223); d20 = P2.ends(P2.lines(X, P2.draw(len(X), g)))
    # (a) cluster: drive weights -> block weights
    Wd, p = P2.every(len(ud)); Wb = Wd[:, di] / np.bincount(di)[di]   # each drive's weight spread equally over its blocks; rows sum to 1
    da = P2.ends(P2.lines(X, Wb), p)
    # (b) drive means as units
    Xd = np.array([X[di == k].mean(0) for k in range(len(ud))]); vb = P.two_lines(Xd); db = P2.ends(P2.lines(Xd, Wd), p)
    nm = ['c', 'c_place', 'rank', 'cut pooled', 'better line', 'MoGe line', 'Uni line']
    print(f'\n{arm}:')
    for i, n in enumerate(nm[:5]):
        print(f'  {n}: 20 blocks {v[i]:+.2f} [{d20[0][i]:+.2f}, {d20[1][i]:+.2f}] | drives, cluster exact {v[i]:+.2f} [{da[0][i]:+.2f}, {da[1][i]:+.2f}] | drive means exact {vb[i]:+.2f} [{db[0][i]:+.2f}, {db[1][i]:+.2f}]')
