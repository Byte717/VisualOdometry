"""After everything was fixed: what the photos that cannot be asked cost. 'counted' = my fixed rule (cannot be asked = no). 'aside' = left out of the share, but a place without any yes still counts in the second limit. All photos of a scene stay together (third photo on foot = one of the scene's two again)."""
import a4, numpy as np
def run(kind, B, good, bad, k, scored, D=2000, seed=11):
    g = np.random.default_rng(seed); plan = (a4.SCO if scored else a4.RUL)[kind]; N = len(plan); W = np.argsort(np.argsort(g.random((D, N)), 1), 1) < k; G, H = np.array(B[good]), np.array(B[bad]); M = a4.M[kind]; C, A, E, F = (np.zeros((D, N)) for _ in range(4))
    for p, m in enumerate(plan):
        X = np.zeros((D, m, M), int)
        for S, z in ((G, ~W[:, p]), (H, W[:, p])):
            i = g.integers(len(S), size=(D, m)); e = np.stack([g.permutation(M) for _ in range(D*m)]).reshape(D, m, M) % S.shape[1]; X[z] = S[i[..., None], e][z]
        C[:, p] = (X != 3).mean((1, 2)); ask = (X > 0); n = ask.sum(2); s = np.where(n > 0, ((X != 3) & ask).sum(2)/np.maximum(n, 1), np.nan)
        with np.errstate(all='ignore'): A[:, p] = np.nanmean(np.where(n > 0, s, np.nan), 1) if m > 1 else s[:, 0]
        E[:, p] = (X != 3).all((1, 2)); F[:, p] = (X > 0).any((1, 2)) & (X < 2).all((1, 2))
    a = np.nan_to_num(np.nanmean(A, 1), nan=1.); mo = a4.MOST[kind, int(scored)]; s2 = E.sum(1) > mo; s3 = F.any(1)
    return [(C.mean(1) > .1+1e-9).mean(), (a > .1+1e-9).mean(), s2.mean(), s3.mean(), ((C.mean(1) > .1+1e-9) | s2 | s3).mean(), ((a > .1+1e-9) | s2 | s3).mean()]
if __name__ == '__main__':
    import warnings; warnings.simplefilter('ignore')
    print('share counted, share aside, places, nowhere | STOP counted, STOP aside')
    for kind, W in (('road', ('truck+jam', 'pairs', 'geo')), ('foot', ('busy+crowd', 'poor', 'pairs', 'geo'))):
        for w in W:
            B = a4.bank(kind, w)
            for n, a in (('right', ('0', '0', 0)), ('small', ('small', 'small', 0)), ('1 place 25 down', ('0', '+d25', 1)), ('2 places 25 down', ('0', '+d25', 2)), ('4 places 25 down', ('0', '+d25', 4)), ('all 25 down', ('+d25', '+d25', 0)), ('1 other place', ('0', 'other', 1)), ('2 other places', ('0', 'other', 2))):
                if a[1] in B:
                    r = run(kind, B, *a, 0); s = run(kind, B, *a, 1); print(f"{kind} {w:10s} {n:17s} ruler {' '.join(f'{x:.2f}' for x in r[:4])} | {r[4]:.2f} {r[5]:.2f}   scored places {s[2]:.2f}")
