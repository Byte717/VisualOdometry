"""Diagnosis of A1 rows L554.9 .. L563.9 (Table S4, 'Misfit that matters, pixels').

Reads only stored files of experiments/X14_old_truth (size.json, units.json, along.json, result/key.json,
answers/*.csv). Recomputes the crossing of the stored curve 'turn push' / 'up_down' with the target
'matters' under three interpolation rules, checks which rule the stored curve supports (leave-one-out on
grid points), and recomputes the RELLIS-3D share of S7 under the source's and a linear rule.
"""
import csv
import json
import math
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))
PX = [1, 2, 4, 8, 16, 32, 64, 96]
ROWS = {'NYUv2': ('L554.9', '55'), 'KITTI': ('L557.9', '5.9'), 'DDAD': ('L558.9', '5.5'),
        'RELLIS-3D': ('L559.9', '8.5'), 'ETH3D': ('L560.9', '36'), 'FIORD': ('L563.9', '50')}


def cross_source(px, y, want):
    """Copied from size.py::cross: straight line in log px (y linear)."""
    for k in range(len(px)):
        if y[k] >= want:
            return float(px[k]) if k == 0 else float(np.exp(np.interp(want, [y[k-1], y[k]], np.log([px[k-1], px[k]]))))


def cross_linear(px, y, want):
    for k in range(1, len(px)):
        if y[k] >= want:
            return float(np.interp(want, [y[k-1], y[k]], [px[k-1], px[k]]))


def cross_loglog(px, y, want):
    for k in range(1, len(px)):
        if y[k] >= want:
            return float(np.exp(np.interp(math.log(want), np.log([y[k-1], y[k]]), np.log([px[k-1], px[k]]))))


def cross_pchip_loglog(px, y, want):
    f = PchipInterpolator(np.log(px), np.log(y))
    g = np.linspace(math.log(px[0]), math.log(px[-1]), 200001)
    v = f(g)
    i = np.argmax(v >= math.log(want))
    return float(math.exp(g[i])) if v[i] >= math.log(want) else None


def at(x, px, y, rule):
    """Curve value at x px under a rule (as count.py: below the first px -> by rule from the first two; beyond -> last)."""
    if rule == 'semilog':
        return float(np.interp(np.log(x), np.log(px), y))
    if rule == 'linear':
        return float(np.interp(x, px, y))
    return float(np.exp(np.interp(np.log(x), np.log(px), np.log(y))))


def main(argc: int, *argv: str) -> int:
    size = {t['set']: t for t in json.load(open(f'{X14}/size.json'))}
    units = {t['set']: t for t in json.load(open(f'{X14}/units.json'))}
    out = {'rows': {}, 'loo': {}, 'rellis_share': {}}
    print('set | row | printed | units.json needed.turn | source rule (recomputed) | linear | loglog | pchip-loglog | bracket | y ratio over bracket | source/linear')
    for s, (rid, printed) in ROWS.items():
        t = size[s]; y = t['turn push']['up_down']; S = t['matters']
        a, b, c, d = (cross_source(PX, y, S), cross_linear(PX, y, S), cross_loglog(PX, y, S), cross_pchip_loglog(PX, y, S))
        k = next(i for i in range(len(PX)) if y[i] >= S)
        out['rows'][rid] = dict(set=s, printed=printed, matters=S, units_needed_turn=units[s]['needed']['turn'], source_rule=a, linear=b, loglog=c, pchip_loglog=d,
                                bracket=[PX[k-1], PX[k]], y_bracket=[y[k-1], y[k]], ratio=y[k]/y[k-1], source_over_linear=a/b)
        print(f"{s} | {rid} | {printed} | {units[s]['needed']['turn']} | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} | {PX[k-1]}-{PX[k]} | {y[k]/y[k-1]:.3f} (px ratio {PX[k]/PX[k-1]:.2f}) | {a/b:.3f}")
    # leave-one-out: predict each interior grid value from its two neighbours under each rule
    print('\nleave-one-out on grid points 2..64 px, all ten sets, relative error of predicted y (median |err|, max |err|):')
    err = {r: [] for r in ('semilog', 'linear', 'loglog')}
    for s, t in size.items():
        y = t['turn push']['up_down']
        for i in range(1, len(PX)-1):
            P, Y = [PX[i-1], PX[i+1]], [y[i-1], y[i+1]]
            for r in err:
                err[r].append(at(PX[i], P, Y, r)/y[i]-1)
    for r, e in err.items():
        e = np.array(e); out['loo'][r] = dict(median_abs=float(np.median(abs(e))), max_abs=float(np.max(abs(e))), mean=float(np.mean(e)), n=len(e))
        print(f'  {r:8s} median |err| {np.median(abs(e)):.3f}  max |err| {np.max(abs(e)):.3f}  mean {np.mean(e):+.3f}  n={len(e)}')
    # per-doubling ratios of the curve, the six sets, 1..64 px
    print('\nratio y(2p)/y(p), turn push up_down, p = 1..32:')
    for s in ROWS:
        y = size[s]['turn push']['up_down']; print(f'  {s:10s}', ' '.join(f'{y[i+1]/y[i]:.3f}' for i in range(6)))
    # RELLIS-3D share of S7 (count.py::weigher, read), source rule vs linear rule
    K = json.load(open(f'{X14}/result/key.json'))
    def table(r):
        R = {}
        for p in range(1, 6):
            for row in csv.DictReader(open(f'{X14}/answers/{r}{p}.csv')):
                v, sd, x = [(row.get(k) or '').strip().lower() for k in ('verdict', 'side', 'size')]
                R[row['number'].strip().zfill(3)] = (v, sd, float(x.rstrip('% ')) if v == 'wrong' else None)
        return R
    A, B = table('a'), table('b')
    SIDE = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315}
    t = size['RELLIS-3D']; u = units['RELLIS-3D']
    c = lambda d: float(np.sqrt(.5+np.sin(np.pi/4)/(np.pi/2)*np.cos(np.deg2rad(2*d))))
    photos = []
    for k in K:
        if k['set'] == 'RELLIS-3D' and k['role'] == 'real':
            a, b = A[k['r1']], B[k['r2']]
            if a[0] == b[0] == 'wrong' and a[1] in SIDE and b[1] in SIDE and abs((SIDE[a[1]]-SIDE[b[1]]+180) % 360-180) <= 45:
                photos.append((k['id'], a, b))
    for rule in ('semilog', 'linear', 'loglog'):
        f = lambda x, y: (at(x, PX, y, rule)/t['matters'])**2 if x > 0 else 0.
        Y = []
        for pid, a, b in photos:
            ys = []
            for v in (a, b):
                x = v[2]/100*u['width']/9; d = SIDE[v[1]]
                ys.append(f(x*c(d-90), t['turn push']['up_down'])+f(x*c(d), t['turn push']['left_right']))      # count.py: push(right=x*c(side), down=x*c(side-90))
            Y.append((pid, float(np.mean([v[2]/100*u['width']/9 for v in (a, b)])), float(np.mean(ys))))
        first = float(np.mean([q[2] for q in Y]))
        second = float(np.mean([q[2] for q in Y if q[1] < 15]))       # the 19 px photo is the slip (paper S7, D134)
        out['rellis_share'][rule] = dict(photos=Y, first_count=first, second_count_without_19px=second)
        print(f'\nRELLIS-3D share, rule {rule}: first count {first:.3f}, second count (without the ~19 px photo) {second:.3f};', [(p, round(x, 1), round(v, 3)) for p, x, v in Y])
    json.dump(out, open(f'{OUT}/check.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
