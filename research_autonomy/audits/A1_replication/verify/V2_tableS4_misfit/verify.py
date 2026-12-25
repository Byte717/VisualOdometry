"""V2_tableS4_misfit: independent check of the Table S4 'Misfit that matters' crossings and the S7 RELLIS-3D share.
Reads only experiments/X14_old_truth/{size.json, units.json, result/key.json, answers/*.csv}. Own code, not the diagnostician's."""
import csv
import json
import math
import os

import numpy as np
from scipy.optimize import brentq

X14 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
OUT = os.path.dirname(os.path.abspath(__file__))
P = np.array([1, 2, 4, 8, 16, 32, 64, 96], float)
SIX = ['NYUv2', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'FIORD']
PRINTED = {'NYUv2': '55', 'KITTI': '5.9', 'DDAD': '5.5', 'RELLIS-3D': '8.5', 'ETH3D': '36', 'FIORD': '50'}


def curve(rule, Px, Y):
    """-> y(x) for x inside [Px[0], Px[-1]] (clamped outside, like np.interp)."""
    Px, Y = np.asarray(Px, float), np.asarray(Y, float)
    if rule == 'semilog':                       # source rule: y linear in log px
        return lambda x: float(np.interp(math.log(x), np.log(Px), Y))
    if rule == 'linear':
        return lambda x: float(np.interp(x, Px, Y))
    if rule == 'loglog':
        return lambda x: float(np.exp(np.interp(math.log(x), np.log(Px), np.log(Y))))
    if rule == 'localpow':                      # least-squares power law y = a x^b on the 4 grid points nearest in log px
        def f(x):
            j = np.argsort(abs(np.log(Px)-math.log(x)))[:4]; b, a = np.polyfit(np.log(Px[j]), np.log(Y[j]), 1); return float(math.exp(a)*x**b)
        return f
    raise ValueError(rule)


def cross(rule, Y, want):
    f = curve(rule, P, Y); k = int(np.argmax(np.asarray(Y) >= want))
    if Y[k] < want:
        return None
    lo, hi = P[max(k-1, 0)], P[k]
    if rule == 'localpow':                       # may leave the bracket a little; search the whole range
        lo, hi = P[max(k-2, 0)], P[min(k+1, 7)]
    return brentq(lambda x: f(x)-want, lo, hi, xtol=1e-9)


def main(argc: int, *argv: str) -> int:
    size = {t['set']: t for t in json.load(open(f'{X14}/size.json'))}; units = {u['set']: u for u in json.load(open(f'{X14}/units.json'))}
    out = {'crossings': {}, 'ratios': {}, 'loo': {}, 'rellis_share': {}, 'size1_share': {}}
    print('1. crossings of turn-push up_down with matters (px)')
    for s in SIX:
        Y = size[s]['turn push']['up_down']; m = size[s]['matters']; c = {r: cross(r, Y, m) for r in ('semilog', 'linear', 'loglog', 'localpow')}
        out['crossings'][s] = dict(matters=m, printed=PRINTED[s], units_json=units[s]['needed']['turn'], **c)
        out['ratios'][s] = [round(Y[i+1]/Y[i]/(P[i+1]/P[i]), 3) for i in range(7)]     # y ratio over px ratio: 1 = proportional
        print(f"{s:10s} matters {m:.3f} printed {PRINTED[s]:>4s} units.json {units[s]['needed']['turn']:>5} | semilog {c['semilog']:.3f} linear {c['linear']:.3f} loglog {c['loglog']:.3f} localpow {c['localpow']:.3f} | (y2/y1)/(x2/x1) {out['ratios'][s]}")
    print('\n2. leave-one-out: predict interior grid value from its two neighbours (all ten sets, turn push up_down)')
    for r in ('semilog', 'linear', 'loglog'):
        e = []
        for s, t in size.items():
            Y = t['turn push']['up_down']
            for i in range(1, 7):
                e.append(curve(r, [P[i-1], P[i+1]], [Y[i-1], Y[i+1]])(P[i])/Y[i]-1)
        e = np.array(e); out['loo'][r] = dict(n=len(e), median_abs=float(np.median(abs(e))), mean=float(e.mean()), share_positive=float((e > 0).mean()))
        print(f"{r:8s} n={len(e)} median |err| {np.median(abs(e)):.3f}  mean err {e.mean():+.3f}  share >0 {(e > 0).mean():.2f}")
    # 3. RELLIS-3D S7 share (count.py::word/weigher logic re-implemented)
    t = size['RELLIS-3D']; w = units['RELLIS-3D']['width']; K = json.load(open(f'{X14}/result/key.json'))
    def tab(r):
        R = {}
        for p in range(1, 6):
            for row in csv.DictReader(open(f'{X14}/answers/{r}{p}.csv')):
                R[row['number'].strip().zfill(3)] = (row['verdict'].strip().lower(), (row.get('side') or '').strip().lower(), (row.get('size') or '').strip().rstrip('% '))
        return R
    A, B = tab('a'), tab('b'); DEG = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315}
    def same(a, b):
        return a in DEG and b in DEG and abs((DEG[a]-DEG[b]+180) % 360-180) <= 45
    photos = [(k['id'], A[k['r1']], B[k['r2']]) for k in K if k['set'] == 'RELLIS-3D' and k['role'] == 'real']
    S = [(i, a, b) for i, a, b in photos if a[0] == b[0] == 'wrong' and same(a[1], b[1])]
    c = lambda d: math.sqrt(.5+math.sin(math.pi/4)/(math.pi/2)*math.cos(math.radians(2*d)))
    print('\n3. RELLIS-3D: photos both readers call wrong on the same side:', [(i, a[1:], b[1:]) for i, a, b in S])
    for r in ('semilog', 'linear', 'loglog', 'localpow'):
        ud, lr = curve(r, P, t['turn push']['up_down']), curve(r, P, t['turn push']['left_right'])
        f = lambda x, g: (g(x)/t['matters'])**2 if x > 0 else 0.
        def share(note):
            x = float(note[2])/100*w/9; d = DEG[note[1]]; return f(x*c(d), lr)+f(x*c(d-90), ud)
        Y = {i: np.mean([share(a), share(b)]) for i, a, b in S}
        first = float(np.mean(list(Y.values()))); second = float(np.mean([v for i, v in Y.items() if i != 'rellis_00000_001095']))
        out['rellis_share'][r] = dict(first=first, second=second, per_photo=Y)
        print(f"{r:8s} first count {first:.3f}  second count (without rellis_00000_001095, the ~19 px photo) {second:.3f}")
    print('\n4. share of the place part given by the planted size 1 (turn, up_down) under each rule')
    for s in ('KITTI', 'DDAD', 'RELLIS-3D', 'NYUv2', 'ETH3D', 'FIORD'):
        u = units[s]['unit']['turn']; tt = size[s]; o = {r: (curve(r, P, tt['turn push']['up_down'])(u)/tt['matters'])**2 for r in ('semilog', 'linear', 'loglog', 'localpow')}
        out['size1_share'][s] = dict(unit=u, units_json_share=units[s]['share']['turn'], **o)
        print(f"{s:10s} size 1 {u:5.1f} units.json share {units[s]['share']['turn']} | " + ' '.join(f'{r} {v:.3f}' for r, v in o.items()))
    json.dump(out, open(f'{OUT}/verify.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
