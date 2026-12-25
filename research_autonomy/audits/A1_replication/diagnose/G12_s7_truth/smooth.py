"""Per-set check of interpolation rules near each crossing (A1 diagnosis, G12_s7_truth).
Leave-one-out per set on grid points; crossing by smooth interpolants through all grid points."""
import json
import math
import os

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))
PX = np.array([1, 2, 4, 8, 16, 32, 64, 96], float)
SETS = ['NYUv2', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'FIORD']


def at(x, P, Y, rule):
    if rule == 'semilog':
        return float(np.interp(np.log(x), np.log(P), Y))
    if rule == 'linear':
        return float(np.interp(x, P, Y))
    return float(np.exp(np.interp(np.log(x), np.log(P), np.log(Y))))


def crossing(f, want):
    g = np.linspace(0, math.log(96), 400001); v = f(g); i = int(np.argmax(v >= want)); return float(math.exp(g[i])) if v[i] >= want else None


def main(argc: int, *argv: str) -> int:
    size = {t['set']: t for t in json.load(open(f'{X14}/size.json'))}
    out = {}
    for s in SETS:
        y = np.array(size[s]['turn push']['up_down']); S = size[s]['matters']; k = int(np.argmax(y >= S))
        loo = {}
        for r in ('semilog', 'linear', 'loglog'):
            loo[r] = {int(PX[i]): at(PX[i], [PX[i-1], PX[i+1]], [y[i-1], y[i+1]], r)/y[i]-1 for i in range(1, 7)}
        sm = {
            'pchip_loglog': crossing(lambda g: np.exp(PchipInterpolator(np.log(PX), np.log(y))(g)), S),
            'spline_loglog': crossing(lambda g: np.exp(CubicSpline(np.log(PX), np.log(y), bc_type='natural')(g)), S),
            'pchip_linear': crossing(lambda g: PchipInterpolator(PX, y)(np.exp(g)), S),
            'spline_semilog': crossing(lambda g: CubicSpline(np.log(PX), y, bc_type='natural')(g), S),
        }
        near = [int(PX[i]) for i in (k-1, k) if 1 <= i <= 6]
        out[s] = dict(bracket=[int(PX[k-1]), int(PX[k])], loo_near_bracket={r: {p: round(v[p], 4) for p in near} for r, v in loo.items()},
                      loo_median_abs={r: float(np.median(np.abs(list(v.values())))) for r, v in loo.items()}, smooth=sm)
        print(s, 'bracket', out[s]['bracket'], '| LOO at bracket ends', {r: {p: f'{v:+.3f}' for p, v in d.items()} for r, d in out[s]['loo_near_bracket'].items()},
              '| LOO median |err|', {r: round(v, 3) for r, v in out[s]['loo_median_abs'].items()}, '| smooth crossings', {r: round(v, 2) for r, v in sm.items()})
    json.dump(out, open(f'{OUT}/smooth.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
