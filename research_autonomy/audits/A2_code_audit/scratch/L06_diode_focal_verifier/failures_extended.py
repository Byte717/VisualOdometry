"""Verifier L06: for the 63 'ray' wall pairs without an answer in code/x12/ray_axis_made_up.py, search a much wider focal range
(50 px to 1e6 px, dense geometric grid) for any focal at which the two fitted planes are square (off < 1e-3). Same seed and loop."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import numpy as np
from scipy.optimize import minimize_scalar
from ray_axis_made_up import W, H, FX, FY, turn, normal


def main(argc: int, *argv: str) -> int:
    rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1)
    T = np.sqrt(FX*FY); ok = []; rows = []
    for _ in range(700):
        R = turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
        for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
        z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
        for i, j in [(a, b) for a in seen for b in seen if a < b]:
            D = z*np.linalg.norm(r, axis=1)
            def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(normal(P[m[i]])@normal(P[m[j]])))
            F = np.geomspace(500, 6000, 25); q = int(np.argmin([off(f) for f in F]))
            if 0 < q < 24:
                w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                if w.fun < 1e-3: ok.append(w.x/T); continue
                kind = 'not perpendicular'
            else: kind = 'edge low' if q == 0 else 'edge high'
            G = np.geomspace(50, 1e6, 400); c = np.array([off(f) for f in G])
            # every local minimum on the wide grid, refined
            sols = []
            for t in range(1, len(G)-1):
                if c[t] <= c[t-1] and c[t] <= c[t+1]:
                    w = minimize_scalar(off, bounds=(G[t-1], G[t+1]), method='bounded')
                    if w.fun < 1e-3: sols.append(w.x/T)
            rows.append((kind, sols, G[int(np.argmin(c))]/T, float(c.min()), float(c[0]), float(c[-1])))
    print(len(ok), 'answers inside the original grid;', len(rows), 'without')
    for kind in ('edge low', 'edge high', 'not perpendicular'):
        R_ = [x for x in rows if x[0] == kind]; has = [x for x in R_ if x[1]]
        print(f'{kind}: {len(R_)} pairs; {len(has)} have a square solution somewhere in 50 px .. 1e6 px')
        for x in R_[:60]:
            print(f'   sols(f/true)={[round(s, 2) for s in x[1]]} wide-grid best f/true={x[2]:.2f} min off={x[3]:.2e} off@50px={x[4]:.2e} off@1e6px={x[5]:.2e}')
    # quartiles: (a) printed (499), (b) adding each failing pair's square solution closest to the true focal when it has one
    a = np.array(ok); print('printed logic: n', len(a), np.round(np.percentile(a, [25, 50, 75]), 2))
    add = [min(x[1], key=lambda s: abs(np.log(s))) for x in rows if x[1]]
    b = np.concatenate([a, add]); print('plus failing pairs that do have a square solution (closest to true):', len(b), np.round(np.percentile(b, [25, 50, 75]), 2))
    add2 = [max(x[1]) for x in rows if x[1]]
    b2 = np.concatenate([a, add2]); print('plus failing pairs that do have a square solution (largest):', len(b2), np.round(np.percentile(b2, [25, 50, 75]), 2))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
