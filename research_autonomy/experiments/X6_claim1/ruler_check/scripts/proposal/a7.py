"""Final table of set-level chances, set rule version 4. Photos of a scene stay together where the world has two photos per scene (pairs, fresh seeds 730+). Worlds with one photo per scene: once with photos of a scene drawn apart, once all alike."""
import a4, numpy as np, warnings; warnings.simplefilter('ignore')
RUL, SCO, M, MOST = a4.RUL, a4.SCO, a4.M, a4.MOST
def bank(kind, w, lo=730):
    if w != 'pairs': return a4.bank(kind, w)
    o = {}
    for q in a4.L(f'p_{kind}.jsonl'):
        if q['seed'] >= lo:
            for c, v in q['o'].items(): o.setdefault(c, []).append([a4.code(x[1]) for x in v])
    return o
def run(kind, B, good, bad, k, scored=0, tied=1, limit=.1, D=4000, seed=12):
    g = np.random.default_rng(seed); plan = (SCO if scored else RUL)[kind]; N = len(plan); W = np.argsort(np.argsort(g.random((D, N)), 1), 1) < k; G, H = np.array(B[good]), np.array(B[bad]); m0 = M[kind]; A, E, F = (np.zeros((D, N)) for _ in range(3))
    for p, m in enumerate(plan):
        X = np.zeros((D, m, m0), int)
        for S, z in ((G, ~W[:, p]), (H, W[:, p])):
            if S.shape[1] == 1 and not tied: Y = S[g.integers(len(S), size=(D, m, m0)), 0]
            else: i = g.integers(len(S), size=(D, m)); e = np.argsort(g.random((D, m, m0)), 2) % S.shape[1]; Y = S[i[..., None], e]
            X[z] = Y[z]
        ask = X > 0; n = ask.sum(2); s = np.where(n > 0, ((X != 3) & ask).sum(2)/np.maximum(n, 1), np.nan); v = np.nanmean(s, 1); A[:, p] = np.where(np.isnan(v), 1, v); E[:, p] = (X != 3).all((1, 2)); F[:, p] = ask.any((1, 2)) & (X < 2).all((1, 2))
    a, b, c = A.mean(1) > limit+1e-9, E.sum(1) > MOST[kind, scored], F.any(1); return (b.mean(),)*2 if scored else ((a | b | c).mean(), a.mean(), b.mean(), c.mean())
if __name__ == '__main__':
    for kind, WW in (('road', ('truck+jam', 'pairs', 'geo')), ('foot', ('busy+crowd', 'poor', 'pairs', 'geo'))):
        for w in WW:
            B = bank(kind, w)
            if '0' not in B: continue
            x = np.array(B['0']); print(f"\n{kind} {w}: scenes {len(x)}, cannot be asked {(x == 0).mean():.2f}, yes among asked:", {c: f"{(np.array(B[c]) == 3).sum()}/{(np.array(B[c]) > 0).sum()}" for c in ('0', 'small', 'mid', '+d25', '+a25', 'other') if c in B})
            for n, a in (('right', ('0', '0', 0)), ('small', ('small', 'small', 0)), ('1 place 25 down', ('0', '+d25', 1)), ('2 places 25 down', ('0', '+d25', 2)), ('2 places 25 ahead', ('0', '+a25', 2)), ('4 places 25 down', ('0', '+d25', 4)), ('all 25 ahead', ('+a25', '+a25', 0)), ('1 other place', ('0', 'other', 1)), ('2 other places', ('0', 'other', 2)), ('6 scored 25 down', ('0', '+d25', 6))):
                if a[1] not in B: continue
                T = [run(kind, B, *a, tied=t) for t in ((1,) if w == 'pairs' else (0, 1))]; S = [run(kind, B, *a, scored=1, tied=t)[0] for t in ((1,) if w == 'pairs' else (0, 1))]; L = [run(kind, B, *a, limit=.15, tied=t)[0] for t in ((1,) if w == 'pairs' else (0, 1))]
                print(f"  {n:18s} ruler STOP {'-'.join(f'{t[0]:.2f}' for t in T)} (share {'-'.join(f'{t[1]:.2f}' for t in T)}, places {'-'.join(f'{t[2]:.2f}' for t in T)}, nowhere {'-'.join(f'{t[3]:.2f}' for t in T)}) | limit .15: {'-'.join(f'{t:.2f}' for t in L)} | scored STOP {'-'.join(f'{t:.2f}' for t in S)}")
