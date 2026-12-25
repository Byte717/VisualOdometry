# Same rooms as code/x12/ray_axis_made_up.py (seed 0); records why a pair has no answer.
import numpy as np
from scipy.optimize import minimize_scalar
W, H, FX, FY = 1024, 768, 1336., 1321.
def turn(y, p):
    cy, sy, cp, sp = np.cos(y), np.sin(y), np.cos(p), np.sin(p); return np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])@np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
def normal(P): return np.linalg.svd(P-P.mean(0), full_matrices=False)[2][2]
rng = np.random.default_rng(0); u, v = np.meshgrid(np.arange(8, W, 16), np.arange(8, H, 16)); u, v = u.ravel()-W/2, v.ravel()-H/2; r = np.stack([u/FX, v/FY, np.ones_like(u)], 1)
res = {'axis': [], 'ray': []}
for _ in range(700):
    R = turn(rng.uniform(-.9, .9), rng.uniform(-.35, .55)); N = [R@np.array(n, float) for n in ([1, 0, 0], [0, 0, 1], [0, 1, 0])]; d = [rng.uniform(1, 5)*rng.choice([-1, 1]), rng.uniform(2, 8), 1.5]; Z = np.full((3, len(u)), np.inf)
    for i in range(3): q = r@N[i]; z = np.divide(d[i], q, out=np.full(len(u), np.inf), where=np.abs(q) > 1e-6); Z[i] = np.where(z > 0, z, np.inf)
    z, k = Z.min(0), Z.argmin(0); m = [(k == i) & np.isfinite(z) for i in range(3)]; seen = [i for i in range(3) if m[i].sum() > 250]
    for i, j in [(a, b) for a in seen for b in seen if a < b]:
        for kind, D in (('axis', z), ('ray', z*np.linalg.norm(r, axis=1))):
            def off(f): P = np.stack([u/f*D, v/f*D, D], 1); return abs(float(normal(P[m[i]])@normal(P[m[j]])))
            F = np.geomspace(500, 6000, 25); o = [off(f) for f in F]; q = int(np.argmin(o))
            if 0 < q < 24:
                w = minimize_scalar(off, bounds=(F[q-1], F[q+1]), method='bounded')
                res[kind].append(('ok' if w.fun < 1e-3 else 'fun', w.x/np.sqrt(FX*FY), w.fun, (i, j)))
            else:
                res[kind].append(('edge', F[q]/np.sqrt(FX*FY), o[q], (i, j)))
for kind, L in res.items():
    ok = [x[1] for x in L if x[0] == 'ok']; print(kind, len(L), 'ok', len(ok), 'fun', sum(x[0] == 'fun' for x in L), 'edge', sum(x[0] == 'edge' for x in L))
    print('  edge values', sorted(round(x[1], 2) for x in L if x[0] == 'edge')[:10], '...', sorted(round(x[1], 2) for x in L if x[0] == 'edge')[-5:])
    print('  fun answers', sorted(round(x[1], 2) for x in L if x[0] == 'fun')[:20])
    print('  answered: median %.2f, 25-75 %.2f %.2f' % tuple(np.percentile(ok, [50, 25, 75])))
    allv = [x[1] for x in L]; print('  all pairs, edge/fun at their best f: median %.2f, 25-75 %.2f %.2f' % tuple(np.percentile(allv, [50, 25, 75])))
    print('  pair kinds of non-answers', {t: sum(1 for x in L if x[0] != 'ok' and x[3] == t) for t in [(0, 1), (0, 2), (1, 2)]})
