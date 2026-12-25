"""My truck scenes again, right laser only, with three lasers: rings (as in the project's notes), twice the rings and twice the points along them, and 110,000 points in random directions like the proposer's `truck` world."""
import sys, time; sys.dont_write_bytecode = True
import numpy as np, w; from run import p, score
def ask(P, r, im, m): q, v = score(P, r, im, m); return None if v is None else bool(v[:33].max() >= v[33:7813].max() and v[:33].max() >= 1.3*v[33:7813].mean())
R = {}; t0 = time.time()
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    for k in w.ROAD:
        W, st, g = w.make(k, 1000+s)
        for i, (a, x) in enumerate(((-15, -1.2), (15, 1.2))):
            Rr, c = w.yaw(np.radians(a)), np.array([x, 0, 0.]); r = dict(w.cam(816), id='x', set=st, scene='s'); im, m = w.photo(W, r, Rr, c, 1000+s, 'day'); at = c+Rr@np.array([.1, -.1, -.1])
            e = np.radians(np.sort(np.r_[-25, -19, -14:-6, np.linspace(-6, 3, 50), 5, 8, 11, 15])); e2 = np.interp(np.arange(0, len(e)-.4, .5), np.arange(len(e)), e); az = np.radians(np.arange(-45, 45, .1)); E, A = (q.ravel() for q in np.meshgrid(e2, az, indexing='ij')); n = 260000; el, az2 = g.uniform(-.45, .26, n), g.uniform(-1.3, 1.3, n)
            def shoot(E, A): d = np.stack([np.cos(E)*np.sin(A), -np.sin(E), np.cos(E)*np.cos(A)], 1)@Rr.T; T = W.cast(at, d.astype(np.float32), False)[0]; q = np.isfinite(T) & (T < 150); return at+d[q]*(T[q]+g.normal(0, .02, q.sum()))[:, None]
            for name, P in (('rings', w.rings(W, at, Rr, g)), ('rings, twice as fine', shoot(E, A)), ('110,000 random', shoot(el, az2))):
                Q = (P-c)@Rr; R.setdefault((name, k), []).append(ask(Q[Q[:, 2] > .05], r, im, m))
for (n, k), v in sorted(R.items()): print(n, k, 'yes', sum(x is True for x in v), 'of', sum(x is not None for x in v), 'asked, not asked', sum(x is None for x in v))
print(round(time.time()-t0), 's')
