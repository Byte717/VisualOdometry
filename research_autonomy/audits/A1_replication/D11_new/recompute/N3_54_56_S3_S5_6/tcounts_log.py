"""Counts that use the benchmarks-as-sample t interval, under the alternative log-ratio reading."""
import sys, json, itertools as it
sys.path.insert(0, '.')
from lib import *
C = 0.0407
b, _ = load_npz(); O = ones(b, SEVEN)
o5 = json.load(open('out_t5.json')); o5b = json.load(open('out_t5b.json'))
def lt(x, cx, r, cr):
    q = np.array([float(M_set_fixed(b, x, s, O, cx)[0] / M_set_fixed(b, r, s, O, cr)[0]) for s in SEVEN])
    m, lo, hi = tint(np.log(q)); return [100 * (1 - np.exp(v)) for v in (m, hi, lo)]
dec = lambda t: t[1] > 0 or t[2] < 0
RUNS18 = list(o5['V7'].keys())
out = {}
out['M309.w1_log'] = sum(1 for x in RUNS18 if lt(x, 0, 'moge2', 0)[1] > 0)
pairs = [(p['large'], p['small'], p['fam']) for p in o5['size_pairs']]
out['pairs_all_log'] = (sum(dec(lt(l, 0, s, 0)) for l, s, f in pairs), len(pairs))
out['pairs_noMoGe2_log'] = (sum(dec(lt(l, 0, s, 0)) for l, s, f in pairs if f != 'moge2'), sum(1 for p in pairs if p[2] != 'moge2'))
T5 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2']
for k, ms in {'T5six+moge3_vitg': T5 + ['moge3_vitg'], 'T5six+moge3': T5 + ['moge3'], 'eight_minus_moge2': ['moge3', 'depth_pro', 'foundationgeo', 'metricanything_pointmap', 'unik3d', 'unidepth_v2', 'depthpro2']}.items():
    out['newer_' + k + '_log'] = sum(dec(lt(x, 0, y, 0)) for x, y in it.combinations(ms, 2))
# which pair decided under primary (mean of gains)
def gt(x, cx, r, cr):
    return tint([float(gain(M_set_fixed(b, x, s, O, cx), M_set_fixed(b, r, s, O, cr))[0]) for s in SEVEN])
out['newer_T5six+moge3_vitg_decided_pairs_primary'] = [(x, y, gt(x, 0, y, 0)) for x, y in it.combinations(T5 + ['moge3_vitg'], 2) if dec(gt(x, 0, y, 0))]
# M297.w1 under log reading (col3 own constants uses per-set own-constant M from t5b point fits: recompute here)
ent = []
ent.append(('const col1', o5b['entries'][0][2], lt('moge2', C, 'moge2', 0)))
ent.append(('const col4', o5b['entries'][1][2], lt('moge2_withK', C, 'moge2_withK', 0)))
for m in T5:
    ent.append((m + ' col1', o5['V7'][m]['ci'], lt(m, 0, 'moge2', 0)))
    ent.append((m + ' col2', o5['V7'][m]['plusc']['ci'], lt(m, 0, 'moge2', C)))
    ent.append((m + ' col4', o5['VK7'][m]['ci'], lt(m + '_withK', 0, 'moge2_withK', 0)))
out['M297.w1_log_cols124'] = [e[0] for e in ent if word(*e[1]) != 'not shown' and word(*e[1]) == word(e[2][1], e[2][2])]
json.dump(out, open('out_tcounts_log.json', 'w'), indent=1, default=float)
print(json.dumps(out, default=float))
