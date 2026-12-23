"""Draw noise of the interval ends over 10 seeds with the driver's places; exact last digits; RELLIS-3D without the lens correction file."""
import re, sys, io, contextlib
import numpy as np
src = open('/private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/recount.py').read()
src = re.sub(r"json\.dump\(out.*", '', src).replace('np.percentile', 'np.nanpercentile').replace("BIG+SMALL", "BIG")
def go(seed, his=True, rellis='rellis'):
    s = src.replace("'RELLIS-3D': 'rellis'", f"'RELLIS-3D': '{rellis}'")
    if his: s = s.replace("pl = [place(s, i) for i in ids]", "pl = [j//8 for j in range(len(ids))] if s == 'NYUv2' else [j//20 for j in range(len(ids))] if s == 'DDAD' else [place(s, i) for i in ids]")
    sys.argv = ['x', str(seed)]; g = {}
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all='ignore'): exec(compile(s, 'r', 'exec'), g)
    return g['out']
R = [go(i) for i in range(10)]
for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'moge3', 'unidepth_v2'):
    x = np.array([r['gain'][m]['mean7']['K'] for r in R]); print(m, 'K point %.3f' % x[0, 0], 'low %.1f..%.1f high %.1f..%.1f' % (x[:, 1].min(), x[:, 1].max(), x[:, 2].min(), x[:, 2].max()))
for s, q, p in (('KITTI', 'U', 'c_place'), ('DIODE', 'U', 'c_place'), ('RELLIS-3D', 'U', 'c_place')):
    x = np.array([r['lines'][s][q][p] for r in R]); print(s, q, p, 'low %.3f..%.3f high %.3f..%.3f' % (x[:, 1].min(), x[:, 1].max(), x[:, 2].min(), x[:, 2].max()))
r = R[0]['lines']; print('digits', {k: r[k[0]][k[1]][k[2]][0] for k in (('NYUv2', 'K', 'avg_MoGe'), ('ETH3D', 'U', 'avg_Uni'), ('iBims-1', 'K', 'avg_Uni'), ('ZEDD', 'U', 'avg_MoGe'), ('NYUv2', 'U', 'avg_MoGe'), ('DDAD', 'U', 'avg_MoGe'))})
n = go(0, False, 'rellis_nocomp'); print('nocomp', {q: n['shift']['RELLIS-3D'][q] for q in 'UK'}, {q: {p: n['lines']['RELLIS-3D'][q][p][0] for p in ('avg_MoGe', 'avg_Uni', 'c', 'c_place')} for q in 'UK'}, {m: n['gain'][m]['mean3']['K'][0] for m in ('unik3d', 'unidepth_v2')})
