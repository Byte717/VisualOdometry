import sys, json, itertools as it
sys.path.insert(0, '.')
from lib import *
b, _ = load_npz(); O = ones(b, SEVEN)
def gt(x, y):
    return tint([float(gain(M_set_fixed(b, x, s, O, 0), M_set_fixed(b, y, s, O, 0))[0]) for s in SEVEN])
dec = lambda t: t[1] > 0 or t[2] < 0
S = {'distinct_largest_incl_moge2': ['moge2', 'moge3_vitg', 'depthpro2_h', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2'],
     'distinct_L_incl_moge2': ['moge2', 'moge3', 'depthpro2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']}
out = {k: [sum(dec(gt(x, y)) for x, y in it.combinations(v, 2)), 21] for k, v in S.items()}
json.dump(out, open('out_newer.json', 'w')); print(out)
