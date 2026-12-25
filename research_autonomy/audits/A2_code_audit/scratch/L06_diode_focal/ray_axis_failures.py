"""L06: in code/x12/ray_axis_made_up.py, 63 of 562 wall pairs give no answer for 'ray'. Where would they lie? Same seed and loop; read-only copy."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import numpy as np
from scipy.optimize import minimize_scalar
from ray_axis_made_up import W, H, FX, FY, turn, normal


def main(argc: int, *argv: str) -> int:
    rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1)
    ok, why = [], {'edge low': 0, 'edge high': 0, 'not perpendicular': 0}; fails = []
    for _ in range(700):
        R = turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
        for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
        z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
        for i, j in [(a, b) for a in seen for b in seen if a < b]:
            D = z*np.linalg.norm(r, axis=1)
            def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(normal(P[m[i]])@normal(P[m[j]])))
            F = np.geomspace(500, 6000, 25); c = [off(f) for f in F]; q = int(np.argmin(c))
            if 0 < q < 24:
                w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                if w.fun < 1e-3: ok.append(w.x/np.sqrt(FX*FY)); continue
                why['not perpendicular'] += 1; fails.append(w.x/np.sqrt(FX*FY))
            else: why['edge low' if q == 0 else 'edge high'] += 1; fails.append(F[q]/np.sqrt(FX*FY))
    print(len(ok), 'answers; failures', why); f = np.array(fails); print('failures, best f / true: below 1.39', int((f < 1.39).sum()), 'above', int((f >= 1.39).sum()))
    a = np.concatenate([ok, f]); print('median over all pairs, failures at their best f:', np.round(np.percentile(a, [25, 50, 75]), 2)); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
