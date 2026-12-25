import sys, time
sys.dont_write_bytecode = True
L = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/lines'
sys.path[:0] = [L+'/A', L+'/B']
import numpy as np, core, lines_lib as B
z = np.load('/private/tmp/claude-501/s/926784174036/scratchpad/lines_A/e.npz'); r = z['runs'].tolist(); E = z['E']
col = lambda rs: E[:, [r.index(q) for q in rs]].mean(1)
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
Lm = np.stack([col(v) for v in (['moge2', 'moge3', 'metricanything_pointmap'], ['unidepth_v2', 'unik3d'], ['depth_pro', 'depthpro2'], ['foundationgeo'])], 1)
t = time.time()
W = core.Weights(z['sets'], z['places'], 2000, 77, SETS); a = core.analyse(Lm, W, core.all_subsets(4))
D = B.Design(SETS, z['sets'], z['places'], 2000, 77)
Wb, k = B.subsets(4); b = B.curve_abs(D, Lm, Wb, k)
ca = a['1_with_set_averages']['all_sets']
print('A curve', [(round(q['value'], 5), round(q['lo'], 4), round(q['hi'], 4)) for q in ca['curve']])
print('B curve', [(round(p, 5), round(c[0], 4), round(c[1], 4)) for p, c in zip(b['point'], b['ci'])])
print('A gain', {k: (round(q['value'], 3), round(q['lo'], 3), round(q['hi'], 3)) for k, q in ca['gain_pct'].items()})
print('B gain', [(g['k'], round(g['point'], 3), [round(x, 3) for x in g['ci']]) for g in b['gain_pct']])
print(round(time.time()-t, 1), 's')
