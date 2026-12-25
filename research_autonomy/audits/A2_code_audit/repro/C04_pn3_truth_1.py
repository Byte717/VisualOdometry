"""C04_pn3_truth candidate 1: the 'at most' c_place that a truth error alone can give (code/paper_numbers_3.py part A,
column 'c_place that a truth error alone can give, at most (made-up unrelated lines)', lines 37-38) is a Monte Carlo
estimate (400,000 normal draws) of a closed-form value. For made-up lines u = z + n_u, v = z + n_v with var z = r^2,
var u = var a, var v = var b (ddof 0, as the script), the population value of c_of(u, v) is 2 r^2 / (var a + var b).
(a) run the ORIGINAL truth() of paper_numbers_3.py (same seed, same draws), capture its printed rows;
(b) recompute the same quantity in closed form, and show the Monte Carlo spread at 400,000 draws.
Paper: PAPER_DRAFT.md section 5.3, 'FIORD with .22 of its .41' (N436, PN3 part A)."""
import contextlib
import gzip
import io
import json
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
        pn3.truth()
    out = buf.getvalue().splitlines()
    print('(a) ORIGINAL paper_numbers_3.truth(), rows of the capped sets (needed scatter > scatter of the calmer line):')
    rows = {l.split(' (')[0]: l for l in out if re.match(r'^[A-Za-z0-9-]+ \(\d+\) \|', l)}
    for s in ('iBims-1', 'FIORD', 'KITTI'):
        print('   ', rows[s])
    short = [l for l in out if l.startswith('needed scatter larger')][0]
    print('    ' + short.split(': ', 1)[1])
    stored = open(f'{RA}/code/paper_numbers_3.out.txt').read()
    print(f'    identical to the stored code/paper_numbers_3.out.txt part A lines: {all(l in stored for l in rows.values()) and short in stored}')
    print("    PAPER_DRAFT.md holds 'FIORD with .22 of its .41':", 'FIORD with .22 of its .41' in open(f'{RA}/reports/PAPER_DRAFT.md').read())

    print('\n(b) the same quantity in closed form, 2 r^2 / (var a + var b), r = min(needed scatter, scatter of the calmer line)')
    Z = json.load(gzip.open(f'{RA}/experiments/X6_claim1/odds_exposed_errors.json.gz', 'rt'))['sets']
    g = np.random.default_rng(20261224)
    print('    set | MC as run (re-drawn here, same seed and order) | exact | MC sd over 200 fresh 400k runs | printed (2 dp) | exact (2 dp)')
    for s, (n, c, cp) in pn3.TABLE4.items():
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place'])
        X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T
        w = pn3.alone(a, b)
        [(pn3.alone(*Y.T), pn3.calm(*Y.T)) for Y in (X[g.integers(n, size=n)] for _ in range(10000))]   # same draws as the original, to keep the stream in step
        r = min(w, pn3.calm(a, b)); z = g.standard_normal(400000)*r
        u, v = (z+g.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b))
        mc = pn3.c_of(u, v); exact = 2*r*r/(a.var()+b.var())
        if w > pn3.calm(a, b):
            h = np.random.default_rng(1); sims = []
            for _ in range(200):
                zz = h.standard_normal(400000)*r; uu, vv = (zz+h.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b)); sims.append(pn3.c_of(uu, vv))
            sims = np.array(sims)
            print(f'    {s} | {mc:.5f} | {exact:.5f} | {sims.std():.5f} (share of runs that print like the exact value {np.mean([pn3.t(x) == pn3.t(exact) for x in sims]):.2f}) | {pn3.t(mc)} | {pn3.t(exact)}')
        else:
            print(f'    {s} | {mc:.5f} | {exact:.5f} | not capped: exact equals c_place {pn3.t(pn3.c_of(a-a.mean(), b-b.mean()))} | {pn3.t(mc)} | {pn3.t(exact)}')
    print('\nVerdict: FIORD prints .22 by the original Monte Carlo draw; the quantity it estimates is .2254, which prints .23. iBims-1 and KITTI (.56) do not change.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
