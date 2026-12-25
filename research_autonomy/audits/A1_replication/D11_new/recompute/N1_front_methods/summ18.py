import json, sys
import numpy as np
for fname in sys.argv[1:]:
    R = json.load(open(fname))
    print('==', fname, R['place_counts'], R['photo_counts'])
    for comp in ['A', 'B', 'C', 'K', 'KK']:
        n_mean = 0; n_clear = 0; n_ts = 0; lines = []
        for k, d in R['comps'].items():
            c, r = k.split('|')
            if c != comp: continue
            lo = np.array(d['lo']); hi = np.array(d['hi'])
            frac = (lo > 0).sum()
            if lo.mean() > 0: n_mean += 1
            if frac >= 19: n_clear += 1
            if d['over_sets'][1] > 0: n_ts += 1
            lines.append('%-26s %6.2f [%6.2f(%.2f), %6.2f(%.2f)] seeds_lo>0=%2d/20 ts=[%.1f,%.1f,%.1f]' % (r, d['point'], lo.mean(), lo.std(ddof=1), hi.mean(), hi.std(ddof=1), frac, *d['over_sets']))
        print(comp, 'count mean-lo>0:', n_mean, 'clear(>=19/20):', n_clear, 'over-sets lo>0:', n_ts)
        for l in lines: print('   ', l)
