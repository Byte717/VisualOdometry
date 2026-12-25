"""How large is the foot repair (25,-50,-17 mm) in other kinds of places than the one open walk, whose things are near? Boxes with clutter, ray cast on the plan's 48 x 36 grid, 65 deg wide, 4:3. Then the plan's band rule and both bounds on 31 made-up groups."""
import numpy as np, sys
from g1 import bounds, L
B = np.array([.5, 1, 2, 4, 8, 16, 30]); D = np.array([25., -50., -17.])/1000
GX, GY = 48, 36; f = GX/2/np.tan(np.radians(32.5)); u, v = np.meshgrid((np.arange(GX)+.5-GX/2)/f, (np.arange(GY)+.5-GY/2)/f); RAY = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
KIND = {'small room': ((2.5, 5), (2.4, 2.8), 6), 'hall': ((6, 15), (3, 6), 10), 'corridor': (None, (2.4, 3.2), 3), 'street': ((8, 25), None, 12), 'open square': ((25, 60), None, 12)}
def scene(g, kind):
    size, ceil, k = KIND[kind]; w, l = (g.uniform(*size, 2) if size else (g.uniform(1.5, 3), g.uniform(8, 25))); h = g.uniform(1.1, 1.6); top = g.uniform(*ceil) if ceil else np.inf
    S = dict(lo=np.array([-w/2, -top, -l/2]), hi=np.array([w/2, 0., l/2])); C = []
    for _ in range(k):       # clutter: boxes on the floor
        s = np.array([g.uniform(.3, 1.2), g.uniform(.4, 2.2), g.uniform(.3, 1.2)])*(1 if size is None or size[1] < 20 else 1.8); c = np.array([g.uniform(-w/2, w/2), 0, g.uniform(-l/2, l/2)]); C.append((c-[s[0]/2, s[1], s[2]/2], c+[s[0]/2, 0, s[2]/2]))
    return S, C, h, w, l
def cast(S, C, o, d):
    with np.errstate(all='ignore'):
        t = np.where(d > 0, (S['hi']-o)/d, (S['lo']-o)/d).min(1)
        for a, b in C:
            if np.all((o > a) & (o < b)): continue
            t1, t2 = (a-o)/d, (b-o)/d; n = np.minimum(t1, t2).max(1); x = np.maximum(t1, t2).min(1); t = np.where((n < x) & (n > 0), np.minimum(t, n), t)
    return t
def photo(g, S, C, h, w, l):
    for _ in range(50):
        p = np.array([g.uniform(-.35, .35)*w, -h, g.uniform(-.35, .35)*l])
        if all(np.any((p < a-.3) | (p > b+.3)) for a, b in C): break
    y, x = g.uniform(0, 2*np.pi), np.radians(g.normal(12, 12)); Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]); Rx = np.array([[1, 0, 0], [0, np.cos(x), np.sin(x)], [0, -np.sin(x), np.cos(x)]]); R = Ry@Rx       # camera -> room; x > 0 looks down
    r = RAY@R.T; z0 = cast(S, C, p, r); z1 = cast(S, C, p+R@D, r); return z0, z1        # filed lens, true lens: depth along the axis at the same pixel
def read(z0, z1, keep):
    ok = (z0 >= .5) & (z0 < 30); e = np.log(z0/z1); o = []
    for b in keep:
        k = ok & np.any([(z0 >= B[i]) & (z0 < B[i+1]) for i in b], 0); o.append(np.median(e[k]) if k.sum() >= 20 else np.nan)
    return o
if __name__ == '__main__':
    N = int(sys.argv[1]); g = np.random.default_rng(int(sys.argv[2])); ALL = [tuple(range(6))]+[(i,) for i in range(6)]
    print('kind | median depth | size of the repair per scene (3 photos): mean, spread, rms | rms per band .5-1 1-2 2-4 4-8 8-16 16-30'); T = {}
    for k in KIND:
        X, Z = [], []
        for _ in range(N):
            s = scene(g, k); P = [photo(g, *s) for _ in range(3)]; X.append(np.nanmean([read(*p, ALL) for p in P], 0)); Z.append(np.median([np.median(p[0]) for p in P]))
        X = T[k] = np.array(X); r = np.sqrt(np.nanmean(X**2, 0)); print(f'{k:12s} {np.median(Z):5.1f} m | {np.nanmean(X[:,0]):+.4f} {np.nanstd(X[:,0]):.4f} {r[0]:.4f} |', *(f'{q:.3f}' for q in r[1:]), flush=True)
    np.save('sizes.npy', np.stack([T[k] for k in KIND]))
