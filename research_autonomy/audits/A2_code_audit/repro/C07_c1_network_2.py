"""C07_c1_network candidate 2: the refitted constant .0469 is passed to code/c1_score.py by hand; no stored data derive it.
(a) the first constant .0407 IS derivable: c1_score.shift on the stop rows of gate.jsonl (original function);
(b) the printed 3.3 [-2.0, 8.1] follows from .0469 with the original scorer (seed 0, N=10000);
(c) sensitivity: which refitted constants would leave the printed 3.3 [-2.0, 8.1] unchanged at one decimal, and the verdict for any k2
    (condition 3 needs BOTH constants; with .0407 the lower bound is -1.3, so PASS is false whatever k2 is).
What cannot be done here: recompute .0469 itself (needs MoGe-2's stop-site errors at its normal setting, not stored in the repo)."""
import json
import os
import sys

import numpy as np

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code')
    import c1_score as c
    v = json.load(open(f'{RA}/results/r4_C1/verdict.json')); runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    T = c.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role'] == 'stop'); k = c.shift(T)
    print('(a) shift(stop rows) = %.6f | verdict.json shift %.6f | equal: %s | stop families %d, sites %d' % (k, v['shift'], abs(k-v['shift']) < 1e-12, len(T), sum(len({r['site'] for r in R}) for R in T.values())))
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}; new = lambda r: r['new']
    g = c.compare(B, lambda r: r['old']+.0469, new)['gain']
    print('(b) over MoGe-2 + .0469:', np.round(g, 1).tolist(), '| verdict.json over_shift_refitted', np.round(v['over_shift_refitted']['gain'], 1).tolist(), '| equal:', np.allclose(g, v['over_shift_refitted']['gain']))
    g1 = c.compare(B, lambda r: r['old']+k, new)['gain']; print('    over MoGe-2 + .0407:', np.round(g1, 1).tolist(), '-> condition 3 fails on this constant alone:', not (g1[0] > 0 and g1[1] > 0))
    same = []
    for k2 in np.round(np.arange(.030, .0651, .0005), 4):
        q = c.compare(B, lambda r, k2=k2: r['old']+k2, new)['gain']; ok = q[0] > 0 and q[1] > 0
        if np.round(q, 1).tolist() == [3.3, -2.0, 8.1]:
            same.append(float(k2))
        if abs(k2*1e4 % 25) < 1e-6:
            print('    k2 %.4f -> %s  interval above 0: %s' % (k2, np.round(q, 1).tolist(), ok))
    print('(c) k2 values (step .0005) giving exactly 3.3 [-2.0, 8.1]:', same)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
