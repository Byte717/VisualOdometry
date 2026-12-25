"""L01 check: 5.3 'each of these five intervals [c_place on RELLIS-3D, all four models and one member left out] includes 0' (PN2 B9, 20 blocks redrawn) with the 5 drives redrawn instead (exact): (a) blocks kept, drives drawn; (b) drive means."""
import sys, json, gzip
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import paper_numbers as P
import paper_numbers_2 as P2
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
np.seterr(all='ignore')
block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt'))}
order = list(dict.fromkeys(block[i] for i in sorted(block))); drv = [o.split('_')[0] for o in order]; ud = sorted(set(drv)); di = np.array([ud.index(d) for d in drv])
T = P2.table(PUB, 'U', [P.M2, P.MA, P.UD, P.UK], ['RELLIS-3D'])
V = {'all four': ((0, 1), (2, 3)), 'without MoGe-2': ((1,), (2, 3)), 'without MetricAnything': ((0,), (2, 3)), 'without UniDepthV2-L': ((0, 1), (3,)), 'without UniK3D-L': ((0, 1), (2,))}
Wd, p = P2.every(len(ud)); Wb = Wd[:, di]/np.bincount(di)[di]
for n, (a, b) in V.items():
    X = P2.pair(T, a, b)['RELLIS-3D']; v = P.two_lines(X); d20 = P2.ends(P2.lines(X, P2.draw(len(X), np.random.default_rng(20261223))))
    da = P2.ends(P2.lines(X, Wb), p); Xd = np.array([X[di == k].mean(0) for k in range(len(ud))]); vd = P.two_lines(Xd); db = P2.ends(P2.lines(Xd, Wd), p)
    print(f'{n}: c {v[0]:+.2f} [{d20[0][0]:+.2f}, {d20[1][0]:+.2f}] drives(a) [{da[0][0]:+.2f}, {da[1][0]:+.2f}] | c_place {v[1]:+.2f} 20 blocks [{d20[0][1]:+.2f}, {d20[1][1]:+.2f}]; drives (a) [{da[0][1]:+.2f}, {da[1][1]:+.2f}]; drive means (b) {vd[1]:+.2f} [{db[0][1]:+.2f}, {db[1][1]:+.2f}]')
