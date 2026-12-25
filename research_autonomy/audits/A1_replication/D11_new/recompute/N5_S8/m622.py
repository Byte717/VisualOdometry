"""M622.1 alternatives: our cut photos (X22 frame L, every 20th photo) vs published errors."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Data, SETS6, MODELS
D = Data(with_x25=False)
out = {}
for m in MODELS:
    for cam in ('U', 'K'):
        pub = m if cam == 'U' else m + '_withK'
        a_all, b_all, per = [], [], {}
        for s in SETS6:
            v = D.x22[(m, 'L', cam)][s]; ok = ~np.isnan(v)
            a, b = v[ok], D.pub[pub][s][ok]
            a_all.append(a); b_all.append(b)
            per[s] = {'n': int(ok.sum()), 'med_abs_diff': float(np.median(np.abs(a - b))), 'diff_of_medians': float(abs(np.median(a) - np.median(b)))}
        a = np.concatenate(a_all); b = np.concatenate(b_all)
        out['%s/%s' % (m, cam)] = {'n': int(a.size), 'pooled_med_abs_diff': float(np.median(np.abs(a - b))),
                                   'pooled_diff_of_medians': float(abs(np.median(a) - np.median(b))), 'per_set': per}
summ = {'max_pooled_med_abs_diff': max(v['pooled_med_abs_diff'] for v in out.values()),
        'max_pooled_diff_of_medians': max(v['pooled_diff_of_medians'] for v in out.values()),
        'max_perset_med_abs_diff': max(x['med_abs_diff'] for v in out.values() for x in v['per_set'].values()),
        'max_perset_diff_of_medians': max(x['diff_of_medians'] for v in out.values() for x in v['per_set'].values())}
json.dump({'cells': out, 'summary': summ}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'm622_out.json'), 'w'), indent=1)
print(summ)
