"""Robustness: exact 3-point quadratic interpolants in log-log (two stencils) and the residuals of the 4-point power-law smoother at the grid."""
import json
import math
import os

import numpy as np
from scipy.optimize import brentq

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))
P = np.array([1, 2, 4, 8, 16, 32, 64, 96], float)


def main(argc: int, *argv: str) -> int:
    size = {t['set']: t for t in json.load(open(f'{X14}/size.json'))}; out = {}
    for s in ['NYUv2', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'FIORD']:
        Y = np.array(size[s]['turn push']['up_down']); m = size[s]['matters']; k = int(np.argmax(Y >= m)); o = {}
        for name, st in (('quad_loglog_left', (k-2, k-1, k)), ('quad_loglog_right', (k-1, k, k+1))):
            st = [i for i in st if 0 <= i <= 7]
            if len(st) < 3:
                continue
            c = np.polyfit(np.log(P[st]), np.log(Y[st]), 2); f = lambda x: math.exp(np.polyval(c, math.log(x))) - m; o[name] = brentq(f, P[k-1], P[k])
            c2 = np.polyfit(P[st], Y[st], 2); o[name.replace('loglog', 'lin')] = brentq(lambda x: np.polyval(c2, x)-m, P[k-1], P[k])
        j = np.argsort(abs(np.log(P)-math.log(o.get('quad_loglog_right', o['quad_loglog_left']))))[:4]; b, a = np.polyfit(np.log(P[j]), np.log(Y[j]), 1)
        o['localpow_pts'] = P[j].tolist(); o['localpow_exponent'] = b; o['localpow_resid_at_bracket'] = {int(P[i]): math.exp(a)*P[i]**b/Y[i]-1 for i in (k-1, k)}
        out[s] = o; print(s, 'bracket', int(P[k-1]), int(P[k]), {q: (round(v, 3) if isinstance(v, float) else v) for q, v in o.items() if q != 'localpow_resid_at_bracket'}, 'smoother residual at bracket', {q: f'{v:+.3f}' for q, v in o['localpow_resid_at_bracket'].items()})
    json.dump(out, open(f'{OUT}/robust.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
