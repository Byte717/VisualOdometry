"""A2 verifier, lens L06 (DIODE focal), candidate 1: code/x12/ray_axis_made_up.py keeps a 'ray' wall pair only when the best of a
25-point grid (500..6000 px) is strictly inside the grid and the refined planes come out square (|n_i . n_j| < 1e-3): 499 of 562 pairs.
The paper (S6 'What stays open') says 'about 1.4 times for the middle one of all wall pairs, 1.3 to 1.6 times for half of them'.
(a) original logic: run the original main() (seed 0) and read the printed numbers.
(b) 'fixed': for every one of the 562 pairs, search 50 px .. 1e6 px (400-point geometric grid, every local minimum refined) for any
    focal at which the two planes are square. Pairs that have one anywhere are counted at that focal; pairs that have none are reported
    separately (no answer exists for them, so no quartile over 'all' pairs is defined).
(c) for reference, the finder's imputation: every failing pair placed at its best original-grid / bounded focal, square or not.
Made-up rooms only; no data of any set. Read-only import of the original module."""
import io
import sys
import contextlib
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import ray_axis_made_up as orig
from ray_axis_made_up import W, H, FX, FY, turn, normal


def pct(x): return np.percentile(np.asarray(x), [2.5, 25, 50, 75, 97.5])


def main(argc: int, *argv: str) -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): orig.main(1, 'ray_axis_made_up.py')
    line = [s for s in buf.getvalue().splitlines() if s.startswith('depth along the ray, read')][0]
    print('(a) original main(), seed 0:'); print('    ' + line)
    rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1)
    T = np.sqrt(FX*FY); kept, finder, wide, none, extra = [], [], [], {'edge low': 0, 'edge high': 0, 'not perpendicular': 0}, []; pairs = 0
    for _ in range(700):  # same draws and order as the original loop (the 'axis' case draws nothing from rng)
        R = turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
        for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
        z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
        for i, j in [(a, b) for a in seen for b in seen if a < b]:
            pairs += 1; D = z*np.linalg.norm(r, axis=1)
            def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(normal(P[m[i]])@normal(P[m[j]])))
            F = np.geomspace(500, 6000, 25); q = int(np.argmin([off(f) for f in F]))
            if 0 < q < 24:
                w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                if w.fun < 1e-3: kept.append(w.x/T); finder.append(w.x/T); wide.append(w.x/T); continue
                kind = 'not perpendicular'; finder.append(w.x/T)
            else: kind = 'edge low' if q == 0 else 'edge high'; finder.append(F[q]/T)
            G = np.geomspace(50, 1e6, 400); c = np.array([off(f) for f in G]); sols = []
            for t in range(1, len(G)-1):
                if c[t] <= c[t-1] and c[t] <= c[t+1]:
                    w = minimize_scalar(off, bounds=(G[t-1], G[t+1]), method='bounded')
                    if w.fun < 1e-3: sols.append(w.x/T)
            if sols: s = min(sols, key=lambda x: abs(np.log(x))); wide.append(s); extra.append((kind, round(s, 2)))
            else: none[kind] += 1
    a = pct(kept); print(f'    re-computed with the original filter: {len(kept)} of {pairs} pairs; middle {a[2]:.2f}, half {a[1]:.2f} to {a[3]:.2f}, 95% {a[0]:.2f} to {a[4]:.2f}')
    print(f'    as printed in the paper: "about {a[2]:.1f} times ... {a[1]:.1f} to {a[3]:.1f} times for half of them"')
    b = pct(wide); print(f'(b) pairs with a square solution anywhere in 50 px .. 1e6 px: {len(wide)} of {pairs}; middle {b[2]:.2f}, half {b[1]:.2f} to {b[3]:.2f}, 95% {b[0]:.2f} to {b[4]:.2f}')
    print(f'    added outside the original grid: {extra}')
    print(f'    pairs with no square solution at any focal (no answer exists): {sum(none.values())} {none}')
    print(f'    at shown precision: about {b[2]:.1f}, {b[1]:.1f} to {b[3]:.1f} (paper: about 1.4, 1.3 to 1.6)')
    c = pct(finder); print(f'(c) finder imputation, all {len(finder)} pairs incl. {sum(none.values())} without any answer: middle {c[2]:.2f}, half {c[1]:.2f} to {c[3]:.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
