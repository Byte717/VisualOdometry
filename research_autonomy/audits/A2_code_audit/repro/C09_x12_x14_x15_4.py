"""C09 candidate 4: code/x12/ray_axis_made_up.py takes its middle and quartiles (S6: "about 1.4 times for the middle one of all wall pairs,
1.3 to 1.6 times for half of them", N513) over the pairs with an answer only (499 of 562 for ray lengths).
(a) Original logic: run ray_axis_made_up.main as it is (seed 0) and check that the output equals the stored .out.txt.
(b) The same rooms (same seed, same draws, same planes). For every ray pair that the program leaves out, it searches a much wider range
    (20 px to 1e6 px, 600 steps) for a focal length that makes the two fitted planes perpendicular. This is a sign change of the dot
    product of the two normals, each oriented toward its own points. A pair with such a focal counts with the root nearest the true
    focal. A pair without one has no answer at any focal length.
(d) The same split into wall-wall pairs and wall-floor pairs (plane 2 of the program is the floor).
(c) For reference: the finder's fix, which counts every pair at its best grid value (edge 0.38 or 4.52, or the non-perpendicular minimum).
Made-up rooms only; no data. usage: py.sh C09_x12_x14_x15_4.py"""
import contextlib
import io
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import ray_axis_made_up as RM  # noqa: E402


def main(argc: int, *argv: str) -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): RM.main(1, 'ray_axis_made_up.py')
    print('(a) ray_axis_made_up.main rerun == stored ray_axis_made_up.out.txt:', buf.getvalue() == open(f'{RA}/code/x12/ray_axis_made_up.out.txt').read()); print('   '+buf.getvalue().splitlines()[-1])
    W, H, FX, FY = RM.W, RM.H, RM.FX, RM.FY; T = np.sqrt(FX*FY); rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1)
    def onormal(P): n = RM.normal(P); return n if n@P.mean(0) > 0 else -n
    rows = []; kinds = {(0, 1): 'wall-wall', (0, 2): 'wall-floor', (1, 2): 'wall-floor'}
    for _ in range(700):                                    # the loop of ray_axis_made_up.main, same draws in the same order
        R = RM.turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
        for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
        z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
        for i, j in [(a, b) for a in seen for b in seen if a < b]:
            D = z*np.linalg.norm(r, axis=1)
            def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(RM.normal(P[m[i]])@RM.normal(P[m[j]])))
            def sg(f): P = np.stack([u/f*D, v/f*D, D], 1); return float(onormal(P[m[i]])@onormal(P[m[j]]))
            F = np.geomspace(500, 6000, 25); o = [off(f) for f in F]; q = int(np.argmin(o))
            if 0 < q < 24:
                w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                if w.fun < 1e-3: rows.append(('ok', w.x/T, w.x/T, kinds[i, j])); continue
                best = w.x/T; why = 'not perpendicular near the grid minimum'
            else:
                best = F[q]/T; why = 'grid minimum at 500 px' if q == 0 else 'grid minimum at 6000 px'
            G = np.geomspace(20, 1e6, 600); s = np.array([sg(f) for f in G]); roots = [brentq(sg, G[a], G[a+1])/T for a in np.where(np.sign(s[:-1]) != np.sign(s[1:]))[0]]
            rows.append((why, min(roots, key=lambda y: abs(np.log(y))) if roots else None, best, kinds[i, j]))
    pc = lambda x: '%d pairs: middle %.3f, half %.3f to %.3f (printed to one decimal: %.1f; %.1f to %.1f)' % (len(x), *np.percentile(x, [50, 25, 75]), *np.percentile(x, [50, 25, 75]))
    ok = [x[1] for x in rows if x[0] == 'ok']; print(f'(a\') rebuilt, pairs with an answer in 500 .. 6000 px: {pc(ok)}')
    print(f'   pairs: {len(rows)} ({sum(x[3] == "wall-wall" for x in rows)} wall-wall, {sum(x[3] == "wall-floor" for x in rows)} wall-floor); left out: {len(rows)-len(ok)}')
    for why in ('grid minimum at 6000 px', 'grid minimum at 500 px', 'not perpendicular near the grid minimum'):
        L = [x for x in rows if x[0] == why]; print(f'      {why}: {len(L)}, of which with a perpendicular focal anywhere in 20 px .. 1e6 px: {sum(x[1] is not None for x in L)} {[round(x[1], 3) for x in L if x[1] is not None]}')
    allans = [x[1] for x in rows if x[1] is not None]; print(f'(b) every pair that has an answer at any focal length: {pc(allans)}')
    for kd in ('wall-wall', 'wall-floor'): print(f'(d) {kd} pairs only (one of the three planes is the floor): with an answer in 500 .. 6000 px {pc([x[1] for x in rows if x[0] == "ok" and x[3] == kd])}; with an answer at any focal {pc([x[1] for x in rows if x[1] is not None and x[3] == kd])}')
    print(f'(c) finder\'s fix, every pair at its best grid value (also pairs with no answer at all): {pc([x[2] for x in rows])}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
