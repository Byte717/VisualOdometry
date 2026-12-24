"""After the freeze: my numbers against X7_ideas.md, then the same code with the driver's places for NYUv2 and DDAD (sorted position //8 and //20), one at a time and both."""
import re, sys, runpy, io, contextlib, json
import numpy as np
src = open('/private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/recount.py').read()
src = re.sub(r"json\.dump\(out.*", '', src)
def go(nyu, ddad, seed=0):
    s = src.replace("pl = [place(s, i) for i in ids]", f"pl = [j//8 for j in range(len(ids))] if s == 'NYUv2' and {nyu} else [j//20 for j in range(len(ids))] if s == 'DDAD' and {ddad} else [place(s, i) for i in ids]")
    s = s.replace("w@x for x in (a, b, a*a, b*b, a*b))", "w@x for x in (a, b, a*a, b*b, a*b))").replace("v[1:], [2.5, 97.5]", "v[1:], [2.5, 97.5]").replace('np.percentile', 'np.nanpercentile')
    sys.argv = ['x', str(seed)]; g = {}
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all='ignore'): exec(compile(s, 'r', 'exec'), g)
    return g['out']
V = {'mine': go(0, 0), 'NYU his': go(1, 0), 'DDAD his': go(0, 1), 'both his': go(1, 1)}
TEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER', 'ZEDD', 'RELLIS-3D', 'FIORD']
print({k: v['places'] for k, v in V.items()})
H = {'U': [-8, 20, -7, 12, 0, 11, 7, 8, 17, 14], 'K': [-16, -39, -11, -3, -25, -8, -19, -8, -8, -6]}
print('1.2')
for q in 'UK':
    for s, h in zip(TEN, H[q]): print(q, f'{s:10s} his {h:+4d}', ' '.join(f"{k} {v['shift'][s][q][0]:+7.2f}" for k, v in V.items()))
print('1.3 mean7')
T = {'metricanything_pointmap': (20.6, 13.8, 8.4, 19.3, -12.2, -19.8, -5.9), 'unik3d': (11.9, 4.3, -5.7, 13.8, -2.2, -19.5, 11.1), 'foundationgeo': (11.3, 3.7, -8.3, 13.7, -15.1, -30.8, -1.7), 'depthpro2': (9.1, 1.3, -7.1, 8.1, -4.1, -16.9, 5.6), 'moge3': (-5.4, -14.4, -24.4, -5.8, 4.2, -1.8, 9.6), 'unidepth_v2': (-11.9, -21.5, -35, -9.5, -33.7, -53.9, -17.8)}
for m, t in T.items():
    print(m, 'his', t)
    for k, v in V.items(): o = v['gain'][m]['mean7']; print('   %-9s U %+.2f | Ushift %+.2f [%+.1f %+.1f] | K %+.2f [%+.1f %+.1f] | K-U %+.1f [%+.1f %+.1f]' % (k, o['U'][0], *o['Ushift'], *o['K'], *o['K-U']))
print('no KITTI: his MA +10.9 to -10.2, FG -3.5, UniK3D -.2; mean3 K: UniK3D 24, UniD 38')
for m in ('metricanything_pointmap', 'foundationgeo', 'unik3d'):
    for k, v in V.items(): o = v['gain'][m]['no KITTI']; print('  %-24s %-9s U %+.2f [%+.1f %+.1f] K %+.2f [%+.1f %+.1f]' % (m, k, *o['U'], *o['K']))
for m in ('unik3d', 'unidepth_v2'): print('  mean3', m, V['mine']['gain'][m]['mean3']['K'])
print('2 lines')
L = {'NYUv2': (-.01, .07, .35, .84, -.05, .04, -.04, .85), 'KITTI': (-.13, .05, -.32, .69, -.02, .03, -.28, .66), 'ETH3D': (0, .10, .09, .20, 0, .07, .32, .51), 'iBims-1': (-.06, -.01, .69, .73, -.01, .01, .83, .84), 'DDAD': (-.03, -.04, .66, .55, .01, -.07, -.07, .55), 'DIODE': (-.11, -.04, .30, .14, .02, .08, -.26, -.52), 'HAMMER': (.05, .23, .60, .77, .20, .24, .92, .81), 'ZEDD': (-.30, -.02, .55, .71, .11, .15, .67, .61), 'RELLIS-3D': (-.04, .15, -.24, .35, .47, .20, .73, .62), 'FIORD': (-.08, -.08, .60, .41, -.07, -.06, .73, .55)}
P = ('avg_MoGe', 'avg_Uni', 'c', 'c_place')
for s in TEN:
    for k in ('mine', 'both his'):
        x = [V[k]['lines'][s][q][p][0] for q in 'UK' for p in P]; bad = [f'{q}:{p}' for (q, p), a, h in zip([(q, p) for q in 'UK' for p in P], x, L[s]) if abs(a-h) > .0051]
        print(f'{s:10s} {k:9s}', ' '.join('%+.3f' % a for a in x), '| his', L[s] if k == 'mine' else '', '| off', bad)
for s in ('FIORD',):
    for q in 'UK': print(s, q, 'nan-skipping intervals', V['mine']['lines'][s][q])
a = V['mine']; print('lines mean7', {q: {p: float(np.mean([a['lines'][s][q][p][0] for s in TEN[:7]])) for p in P} for q in 'UK'}, 'lens part MoGe line RELLIS', a['lines']['RELLIS-3D']['U']['avg_MoGe'][0]-a['lines']['RELLIS-3D']['K']['avg_MoGe'][0], 'KITTI moge2 bias', a['shift']['KITTI']['bias'])
for g_ in (.05, .10, .15): s2 = .07**2; print('rule', g_, (.6*s2-g_**2/4)/(s2+g_**2/4))
json.dump(V, open('/private/tmp/claude-501/s/926784174036/scratchpad/recount_x7/variants.json', 'w'))
