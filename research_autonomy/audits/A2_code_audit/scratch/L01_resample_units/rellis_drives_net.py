"""L01 check: Table S3 RELLIS-3D row (trained network) and 5.5 true-camera RELLIS numbers with the 5 drives redrawn (exact) instead of the 20 blocks."""
import sys, json, collections
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA + '/code')
import numpy as np
import c1_score as c1
import paper_numbers_2 as P2
v = json.load(open(f'{RA}/results/r4_C1/verdict.json'))
R = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/panel/RELLIS-3D.jsonl' for i in range(3)], lambda r: True)['RELLIS-3D']
site = collections.defaultdict(list)
for r in R: site[r['site']].append([abs(r['old']), abs(r['old']+v['shift']), np.abs(r['new']).mean()])
blocks = sorted(site); A = np.array([np.mean(site[b], 0) for b in blocks]); drv = sorted({b.split('_')[0] for b in blocks})
M = np.array([A[[i for i, b in enumerate(blocks) if b.split('_')[0] == d]].mean(0) for d in drv])
W, p = P2.every(len(drv)); f = lambda D, a, b: 100*(1-D[..., a]/D[..., b])
for name, a, b in (('network over MoGe-2', 2, 0), ('network over MoGe-2 plus .0407', 2, 1), ('constant alone over MoGe-2', 1, 0)):
    print(f'{name}: {f(A.mean(0), a, b):.1f}; drives exact [{P2.ends(f(W@M, a, b), p).ravel()[0]:.1f}, {P2.ends(f(W@M, a, b), p).ravel()[1]:.1f}]  ({len(blocks)} blocks, {len(drv)} drives)')
