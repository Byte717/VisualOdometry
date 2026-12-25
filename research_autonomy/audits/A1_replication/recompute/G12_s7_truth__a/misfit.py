"""Blind recomputation of 'Misfit that matters, pixels' (Table S4, paper draft 10).

Reading fixed before comparing with printed values:
  * input: experiments/X14_old_truth/size.json, the stored per-set curve of the scatter (RMS over the
    24 left-out photos) of the photo's size error e when the measured depth of each place is moved by
    a shift of g pixels. Per-photo values are not stored (checked locally and in the iLab copy).
  * shift grid g = [1, 2, 4, 8, 16, 32, 64, 96] px (inferred: values double at small shifts, the last
    step is x1.5, and the paper's 'over 96' names 96 px as the largest shift tried).
  * primary curve: kind 'turn' (all points alike, as the caption's 'size 1'), variant 'push' (first
    listed, plain move), column 'up_down' ('up or down, different from place to place').
  * target S: Table 4's truth scatter, as the caption says ('would alone give the truth scatter of
    Table 4').
  * crossing: linear interpolation in pixels between grid points; if the curve stays below S up to
    96 px the answer is 'over 96' (reported as 96 with bound 'ge').
Alternatives: other kinds/variants/columns, log-log interpolation, baseline 'zero' removed in
quadrature, and for dagger sets the limit instead of Table 4's value.
"""
import json
import math
import os

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = os.path.dirname(os.path.abspath(__file__))
GRID = [1, 2, 4, 8, 16, 32, 64, 96]
# Table 4, column 'Truth scatter that alone gives c_place' (paper lines 233-242)
S_TABLE4 = {'iBims-1': .129, 'DDAD': .034, 'HAMMER': .149, 'FIORD': .076, 'ZEDD': .286,
            'NYUv2': .053, 'DIODE': .047, 'ETH3D': .041, 'RELLIS-3D': .039, 'KITTI': .046}
# limits stated in section 5.3 (line 251) for dagger sets
S_LIMIT = {'KITTI': .041, 'iBims-1': .113}


def cross(curve, s, mode='linear'):
    """Smallest shift at which the curve reaches s; None if it stays below up to the last grid point."""
    if curve[0] >= s:
        # below the first grid point: interpolate from (0, 0)
        if mode == 'linear':
            return GRID[0] * s / curve[0]
        return GRID[0] * s / curve[0]
    for i in range(1, len(GRID)):
        if curve[i] >= s:
            x0, x1, y0, y1 = GRID[i - 1], GRID[i], curve[i - 1], curve[i]
            if mode == 'linear':
                return x0 + (s - y0) / (y1 - y0) * (x1 - x0)
            # log-log
            b = math.log(y1 / y0) / math.log(x1 / x0)
            return x0 * (s / y0) ** (1.0 / b)
    return None


def main(argc: int, *argv: str) -> int:
    size = json.load(open(os.path.join(ROOT, 'experiments/X14_old_truth/size.json')))
    out = {}
    for e in size:
        st = e['set']
        S = S_TABLE4[st]
        rec = {'matters_in_file': e['matters'], 'S_table4': S, 'zero': e['zero'], 'photos': e['photos']}
        for kind in ['turn push', 'turn clean', 'shift push', 'shift clean']:
            for col in ['up_down', 'scatter']:
                c = e[kind][col]
                rec[f'{kind}|{col}|linear'] = cross(c, S, 'linear')
                rec[f'{kind}|{col}|loglog'] = cross(c, S, 'loglog')
        # baseline removed in quadrature (primary curve)
        c = e['turn push']['up_down']
        cz = [math.sqrt(max(v * v - e['zero'] ** 2, 0.0)) for v in c]
        rec['turn push|up_down|linear|zero_removed'] = cross(cz, S, 'linear')
        if st in S_LIMIT:
            rec['turn push|up_down|linear|S_limit'] = cross(c, S_LIMIT[st], 'linear')
        rec['primary'] = rec['turn push|up_down|linear']
        rec['curve_max_at_96_primary'] = c[-1]
        out[st] = rec
    json.dump(out, open(os.path.join(OUT, 'misfit.json'), 'w'), indent=1)
    for st, rec in out.items():
        print(st, 'S', rec['S_table4'], 'file', rec['matters_in_file'], 'primary', rec['primary'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
