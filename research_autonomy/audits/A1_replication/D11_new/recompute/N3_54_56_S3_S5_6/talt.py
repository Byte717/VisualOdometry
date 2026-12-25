import sys, json
sys.path.insert(0, '.')
from lib import *
C = 0.0407
out = {}
for wname, wt in (('places', 'places'), ('photos', 'photos')):
    b, _ = load_npz(weight=wt)
    O = ones(b, SEVEN)
    def ratios(x, cx, r, cr):
        return np.array([float(M_set_fixed(b, x, s, O, cx)[0] / M_set_fixed(b, r, s, O, cr)[0]) for s in SEVEN])
    for name, args in (('M309.2', ('depthpro2_h', 0, 'moge2', 0)), ('M309.4', ('moge2', C, 'moge2', 0)), ('M309.5', ('moge2_withK', C, 'moge2_withK', 0)), ('MA', ('metricanything_pointmap', 0, 'moge2', 0))):
        q = ratios(*args)
        g = 100 * (1 - q)
        lt = tint(np.log(q))
        out[f'{name}|{wname}|gain_mean_t'] = tint(g)
        out[f'{name}|{wname}|logratio_t_as_gain'] = [100 * (1 - np.exp(v)) for v in (lt[0], lt[2], lt[1])]
        out[f'{name}|{wname}|per_set_gains'] = list(np.round(g, 2))
json.dump(out, open('out_talt.json', 'w'), indent=1)
for k, v in out.items(): print(k, np.round(v, 2).tolist())
