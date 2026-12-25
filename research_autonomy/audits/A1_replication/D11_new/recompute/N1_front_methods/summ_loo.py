import json, sys
import numpy as np
R = json.load(open(sys.argv[1]))
for k in ['K|moge2+c', 'KK|moge2_withK+c']:
    print(k, {s: round(v, 2) for s, v in R['comps'][k]['per_set'].items()})
    print('   M_set ref', {s: round(v, 4) for s, v in R['comps'][k]['M_set_ref'].items()})
    print('   M_set mod', {s: round(v, 4) for s, v in R['comps'][k]['M_set_model'].items()})
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
for comp in ['A', 'B', 'C']:
    full = [k.split('|')[1] for k, d in R['comps'].items() if k.startswith(comp + '|') and np.mean(d['lo']) > 0]
    print(comp, 'full', len(full), full)
    for s in SETS7:
        ahead = []; edge = []
        for k, d in R['loo'].items():
            if not k.startswith(comp + '|'): continue
            dd = d[s]; lo = np.array(dd['lo'])
            if lo.mean() > 0:
                ahead.append('%s %.1f[%.2f(%.2f),%.1f] %d/20' % (k.split('|')[1], dd['point'], lo.mean(), lo.std(ddof=1), np.mean(dd['hi']), (lo > 0).sum()))
        print('  without', s, len(ahead), ahead)
