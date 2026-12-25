"""Trails of passers-by (foot) in the cloud, not in the photo; wet road (trucks). Laser and truth only. python trail.py foot|road <from> <to>"""
from geo import *
from ana import shift, raw
def person(x0, x1, z0, z1, g, y=1.5):
    n = int(((x1-x0)+(z1-z0))*1.75*2500); return np.c_[g.uniform(x0, x1, n), g.uniform(y-1.75, y, n), g.uniform(z0, z1, n)].astype(np.float32)
def wet(r, B, pl, silent, share, g):
    o = np.array([.13, -.1, 0]); az = np.radians(np.arange(-46, 46, .2)); el = np.radians(np.r_[-25, -19, -14:-6, np.linspace(-6, 3, 50), 5, 8, 11, 15]); e, a = np.meshgrid(el, az, indexing='ij'); d = np.stack([np.cos(e)*np.sin(a), -np.sin(e), np.cos(e)*np.cos(a)], -1).reshape(-1, 3)
    T, I, _ = hit(o, d, B, pl); X = o+d*np.where(np.isfinite(T), T, 0)[:, None]; far = (I == 0) & (np.hypot(X[:, 0], X[:, 2]) > silent); T2, I2, A2 = hit(X[far]+[0, -1e-4, 0], d[far]*[1, -1, 1], B, pl); Y = X[far]+d[far]*[1, -1, 1]*np.where(np.isfinite(T2), T2, 0)[:, None]
    good = (g.random(far.sum()) < share) & np.isfinite(T2) & (Y[:, 1] > -9) & (T[far]+T2 < 150); T = T.copy(); T[far] = np.where(good, T[far]+T2, np.inf); k = np.isfinite(T) & (T < 150); k &= ~((I > 0) & (I < 3) & (X[:, 1] < -9)); return (o+d*np.where(k, T, 0)[:, None])[k].astype(np.float32)
if __name__ == '__main__':
    w, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for s in range(a, b):
        for k in (('room', 'street', 'square') if w == 'foot' else ('road',)):
            S = scene(k, s); g = np.random.default_rng([3, s])
            if w == 'foot': J = [('nobody', None), ('stands at 4 m', person(-.3, .3, 3.8, 4.1, g)), ('crosses at 3 m', person(-2, 2, 3, 3.3, g)), ('crosses at 6 m', person(-3.8, 3.8, 6, 6.3, g)), ('walks ahead 3 to 12 m', person(.3, .8, 3, 12, g))]
            else: J = [(n, wet(*S[:3], q, p, g)) for n, q, p in (('dry', 1e9, 1), ('silent beyond 10 m, all come back', 10, 1), ('silent beyond 10 m, 1 in 3 comes back', 10, .33), ('silent beyond 20 m, all come back', 20, 1))]
            for n, E in J:
                T = S if w == 'foot' else (*S[:3], E, None, S[-1])
                if w == 'foot' and E is not None: E = E[E[:, 2] < S[2][3][1]]
                o = one(T, (0, 0, 0), fit=False, extra=E if w == 'foot' else None); e = o['true']; h = np.isfinite(e); f = 1-(o['a'][h] == 0).mean()
                if w == 'road':
                    r, _, _, P = T[:4]; G, at, _ = t.cells(P, np.zeros(len(P), bool), r); y = np.full(G[0].shape, np.nan); y[np.isfinite(G[0])] = P[at, 1]-2.1; low = h & (y > .3+.05*o['d']); wrong = h & (e > .05); q = [low.sum()/h.sum(), (low & wrong).sum()/max(wrong.sum(), 1), (low & ~wrong).sum()/h.sum()]
                else: q = [0, 0, 0]
                print('|'.join(map(str, (w, k, s, n, round(shift(e), 4), round(raw(e), 4), round((e[h] < -.1).mean(), 3), round((e[h] > .05).mean(), 3), round(f, 3), *np.round(q, 3)))), flush=True)
