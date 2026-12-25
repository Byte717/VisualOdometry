"""C04_pn3_truth candidate 3 (UNCONFIRMED, a bound only): Table 2, Wanderland row, '(.045 to .058 by the measure of our plan)'
(code/paper_numbers_3.py:52 and :54, W = mean over the three walk photos of ways.md's rows only).
stable.md section 5 also gives per-photo readings of the three walk photos with a plane reader (its st.py
depth_change: x6_truth.change where change reads a cell, wider planes where it does not), but WITHOUT the reader's own
zero-move offset taken off, which ways.md's measure A does. The stable logs (ilab3) are not in the repository.
(a) run the ORIGINAL faults() and read the printed plan-measure range; take W's rows from the original source;
(b) bound the three-photo mean that stable's rounded readings give, if they are counted as readings of the plan's measure."""
import ast
import contextlib
import inspect
import io
import os
import re
import sys

import numpy as np

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code')
    import paper_numbers_3 as pn3
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pn3.faults()
    line = [l for l in buf.getvalue().splitlines() if 'by the measure of our plan' in l][0]
    print('(a) ORIGINAL faults():', re.search(r'(\.\d+ to \.\d+ by the measure of our plan \(worked out here from the third note: [^;]*)', line).group(1))
    rows = ast.literal_eval(re.search(r'W = np\.mean\((\[\[.*?\]\])', inspect.getsource(pn3.faults)).group(1))
    W = np.mean(rows, 0)
    print(f'    W[:4] from the original rows = {[pn3.t(x, 3) for x in W[:4]]} -> {pn3.t(min(W[:4]), 3)} to {pn3.t(max(W[:4]), 3)}')

    print("\n(b) stable.md, 'Where the fault really was (judge's values)', too near, per photo (2 decimals, so each end +- .005):")
    perfect = {'Foot 1': (.13, .16), 'Foot 2': (.02, .03), 'Foot 3': (.03, .07)}
    scatter = {'Foot 1': (.14, .17), 'Foot 2': (.02, .02), 'Foot 3': (.01, .06)}
    for name, S in (('perfect model', perfect), ('10% scatter', scatter)):
        lo = np.mean([v[0] for v in S.values()]); hi = np.mean([v[1] for v in S.values()])
        # the placement that gives photo 1 its largest value also gives photos 2 and 3 values inside their ranges
        floor = (S['Foot 1'][1]-.005+S['Foot 2'][0]-.005+S['Foot 3'][0]-.005)/3
        print(f'    {name}: low ends averaged {lo:.3f}, high ends averaged {hi:.3f}; the reading that gives photo 1 its high end has a three-photo mean of at least {floor:.3f}')
    print('    -> if stable counts as a reading of the plan\'s measure, the upper end .058 rises to between .065 and about .087')
    print('    Not decidable here: stable did not take its reader\'s zero-move offset off (stable.md, truck row: "-.004 to -.013 of the last is there without any move";')
    print('    ways.md section 7: its first run of A without that step gave up to .012 more on single photos). stable\'s E at best_judge / best_judge2 and at the zero')
    print('    placement for walk1-3 (ilab3 claim1/fault/stable_truth/, rule.py part D) would decide it.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
