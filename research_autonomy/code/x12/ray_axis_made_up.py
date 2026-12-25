"""Made-up rooms only, no data of any set. Question: the public hand fit of DIODE's focal length (reference 40 of the paper) made right angles right, reading the stored depth as depth along the axis. What would it have found if the files held distance along the ray?
Two or three planes at right angles, true focal length 1,336 x 1,321 px at 1,024 x 768, random turn, tilt and distances; the one focal length that makes the fitted planes perpendicular. Written 2026-12-24, seed 0.
usage: python code/x12/ray_axis_made_up.py > code/x12/ray_axis_made_up.out.txt            a few seconds"""
import numpy as np
from scipy.optimize import minimize_scalar

W, H, FX, FY = 1024, 768, 1336., 1321.


def turn(y, p):
    cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p); return np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])@np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def normal(P): return np.linalg.svd(P-P.mean(0), full_matrices=False)[2][2]


def main(argc: int, *argv: str) -> int:
    rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1); out = {'axis': [], 'ray': []}; tried = 0
    for _ in range(700):
        R = turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
        for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
        z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
        for i, j in [(a, b) for a in seen for b in seen if a < b]:
            tried += 1
            for kind, D in (('axis', z), ('ray', z*np.linalg.norm(r, axis=1))):
                def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(normal(P[m[i]])@normal(P[m[j]])))
                F = np.geomspace(500, 6000, 25); q = int(np.argmin([off(f) for f in F]))
                if 0 < q < 24:
                    w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                    if w.fun < 1e-3: out[kind].append(w.x/np.sqrt(FX*FY))
    q = np.linalg.norm(r, axis=1); print(f'depth along the ray over depth along the axis for this lens: middle of all pixels {np.median(q):.3f}, mean {q.mean():.3f}, corner {q.max():.3f}'); print(f'{tried} pairs of planes')
    for k, x in out.items(): a = np.percentile(x, [2.5, 25, 50, 75, 97.5]); print(f'depth along the {k}, read as along the axis: {len(x)} pairs with an answer; fitted / true focal length: middle {a[2]:.2f}, half of the pairs {a[1]:.2f} to {a[3]:.2f}, 95% {a[0]:.2f} to {a[4]:.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
