"""Robustness: LOSO choice and avg5 errors when places (Table 4 rule) are equal within a set."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
z = np.load(os.path.join(BASE, 'results', 'dimed_errors', 'errors_44runs.npz'))
E, runs, ds, pl = z['E'], list(z['runs']), z['ds'], z['pl']
col = {r: i for i, r in enumerate(runs)}
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LIST8 = ['moge2', 'moge3', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo', 'depth_pro', 'depthpro2']
FIVE = ['moge2', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'unik3d']
avg5 = E[:, [col[r] for r in FIVE]].mean(1)
def setval(x, s, rule):
    m = ds == s
    if rule == 'photos':
        return np.abs(x[m]).mean()
    if s == 'NYUv2': key = np.array([int(v) // 8 for v in pl[m]])
    elif s == 'DDAD': key = np.array([int(v.split('/')[1]) // 80 for v in pl[m]])
    else: key = pl[m]
    u, inv = np.unique(key, return_inverse=True)
    return np.mean([np.abs(x[m][inv == k]).mean() for k in range(len(u))])
out = {}
for rule in ['photos', 'places']:
    V = {r: np.array([setval(E[:, col[r]], s, rule) for s in SEVEN]) for r in LIST8 + ['depthpro2_h']}
    Va = np.array([setval(avg5, s, rule) for s in SEVEN])
    ch = []
    for k in range(7):
        o = [j for j in range(7) if j != k]
        ch.append(min(LIST8, key=lambda r: V[r][o].mean()))
    Mch = np.mean([V[ch[k]][k] for k in range(7)])
    out[rule] = dict(choice=ch, moge2=float(V['moge2'].mean()), avg5=float(Va.mean()), chosen=float(Mch),
                     gain_chosen=float(100 * (1 - Va.mean() / Mch)),
                     gain_MA=float(100 * (1 - Va.mean() / V['metricanything_pointmap'].mean())),
                     gain_dp2h=float(100 * (1 - Va.mean() / V['depthpro2_h'].mean())))
json.dump(out, open(os.path.join(HERE, 'check_choice_places.json'), 'w'), indent=1)
for k, v in out.items(): print(k, v)
