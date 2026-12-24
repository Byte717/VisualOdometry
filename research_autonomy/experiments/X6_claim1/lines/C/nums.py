"""Own recomputation of the driver's line numbers. Places equal in a set; photos averaged (signed) inside a place first."""
import hashlib, itertools as it, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).parent
M5 = ['metricanything_pointmap', 'foundationgeo', 'moge2', 'unidepth_v2', 'unik3d']; MG, UN = [0, 1, 2], [3, 4]
IN = [(0, 1), (0, 2), (1, 2), (3, 4)]; CR = [(i, j) for i in MG for j in UN]
NAMES = {'ZEDD': 'ZEDD', 'RELLIS-3D': 'RELLIS-3D', 'FIORD': 'FIORD'}

def places(ds, pl, E):
    """-> {set: (names, array places x models)}"""
    o = {}
    for s in dict.fromkeys(ds):
        i = np.where(ds == s)[0]; u, inv = np.unique(pl[i], return_inverse=True)
        c = np.bincount(inv); A = np.stack([np.bincount(inv, E[i, k])/c for k in range(E.shape[1])], 1); o[s] = (u, A)
    return o

def dev(u):
    o = sorted(range(len(u)), key=lambda i: hashlib.sha256(f'r3explore:{u[i]}'.encode()).hexdigest())
    m = np.zeros(len(u), bool); m[o[::2]] = True; return m

def cosm(A, cen=False):
    A = A-A.mean(0) if cen else A; P = A.T@A; d = np.sqrt(np.diag(P)); return P/np.outer(d, d)

def pr(C, ps): return float(np.mean([C[a, b] for a, b in ps]))
def share(A, a, b):
    x, y = A[:, a].mean(1), A[:, b].mean(1); return float((x*y).mean()/((x*x).mean()+(y*y).mean())*2)
rms = lambda x: float(np.sqrt((x*x).mean())); mab = lambda x: float(np.abs(x).mean())

def gain(A, a, b, f):
    x, y = A[:, a].mean(1), A[:, b].mean(1); one = (f(x)+f(y))/2
    return 100*(1-f((x+y)/2)/one), 100*(1-np.sqrt((x*x).mean()+(y*y).mean())/2/((rms(x)+rms(y))/2))

def boot(A, fn, n, rng):
    v = np.array([fn(A[rng.integers(0, len(A), len(A))]) for _ in range(n)]); return np.percentile(v, [2.5, 97.5], axis=0)

def main(argc, *argv):
    z = np.load(H/'dimed.npz'); g = np.load(H/'gate1.npz'); R = list(z['runs']); GR = list(g['runs'])
    D = places(z['ds'], z['pl'], z['E'][:, [R.index(m) for m in M5]].astype(float)); Gt = places(g['ds'], g['pl'], g['E'][:, [GR.index(m+'/U') for m in M5]])
    rng = np.random.default_rng(20261223); res = {}
    for tag in ('dev half', 'all exposed'):
        T = {s: (A[dev(u)] if tag == 'dev half' else A) for s, (u, A) in D.items()} | {s: A for s, (u, A) in Gt.items()}
        print(f'\n=== {tag}: places', {s: len(A) for s, A in T.items()}); rows = []; keep = [s for s, A in T.items() if len(A) >= 5]
        print('set        n   cos in/across | corr in/across | in MoGe, in Uni | MA-FG MA-M2 FG-M2 | share MA+FG vs Uni [ci] | share MA+FG+M2 vs Uni [ci] | gain2 rms, promise | gain2 |e|')
        for s in keep:
            A = T[s]; C, Cc = cosm(A), cosm(A, 1); b2 = boot(A, lambda B: share(B, [0, 1], UN), 2000, rng); b3 = boot(A, lambda B: share(B, MG, UN), 2000, rng)
            q = [pr(C, IN), pr(C, CR), pr(Cc, IN), pr(Cc, CR), pr(C, IN[:3]), C[3, 4], share(A, [0, 1], UN), share(A, MG, UN), gain(A, MG, UN, rms)[0], gain(A, MG, UN, rms)[1], gain(A, MG, UN, mab)[0]]; rows.append(q)
            print('%-10s %3d  %.2f %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f %.2f | %.2f [%.2f %.2f] | %.2f [%.2f %.2f] | %.1f %.1f | %.1f' % (s, len(A), *q[:6], C[0, 1], C[0, 2], C[1, 2], q[6], *b2, q[7], *b3, *q[8:]))
        r = np.array(rows); print('MEAN of', len(keep), np.round(r.mean(0), 3))
        def meanfn():
            o = []
            for s in keep:
                A = T[s]; A = A[rng.integers(0, len(A), len(A))]; C = cosm(A); o.append([pr(C, IN), pr(C, CR)])
            m = np.mean(o, 0); return [*m, m[0]-m[1]]
        b = np.percentile([meanfn() for _ in range(2000)], [2.5, 97.5], axis=0); print('  95%% of the mean: inside [%.2f %.2f], across [%.2f %.2f], difference [%.2f %.2f]' % (b[0, 0], b[1, 0], b[0, 1], b[1, 1], b[0, 2], b[1, 2]))
        big = [i for i, s in enumerate(keep) if len(T[s]) >= 20]; print('  sets with 20+ places only:', [keep[i] for i in big], 'inside %.2f across %.2f' % tuple(r[big, :2].mean(0)))
        # all 10 ways to cut five models into 3+2: is the MoGe/Uni cut the best one?
        cut = []
        for c in it.combinations(range(5), 2):
            o = [i for i in range(5) if i not in c]; ii = [p for p in it.combinations(range(5), 2) if (p[0] in c) == (p[1] in c)]; xx = [p for p in it.combinations(range(5), 2) if (p[0] in c) != (p[1] in c)]
            cut.append((np.mean([pr(cosm(T[s]), ii)-pr(cosm(T[s]), xx) for s in keep]), [M5[i] for i in c]))
        cut.sort(reverse=True); print('  the 10 ways to cut 5 models 2+3, inside minus across:', [(round(float(a), 2), '+'.join(b)) for a, b in cut])
        P = np.mean([cosm(T[s]) for s in keep], 0); print('  mean cosine per pair', {f'{M5[a]}~{M5[b]}': round(float(P[a, b]), 2) for a, b in it.combinations(range(5), 2)})
        foot = [s for s in T if s not in ('NYUv2', 'KITTI', 'DDAD')]
        for n, ss in (('foot', foot), ('driving', ['KITTI', 'DDAD']), ('NYUv2', ['NYUv2'])):
            A = np.concatenate([T[s] for s in ss]); a = gain(A, MG, UN, rms); m = gain(A, MG, UN, mab); bb = boot(A, lambda B: (share(B, MG, UN), gain(B, MG, UN, rms)[0], gain(B, MG, UN, mab)[0]), 2000, rng)
            print('  pool %-8s places %4d share %.2f [%.2f %.2f] gain rms %.1f [%.1f %.1f] promise %.1f | gain |e| %.1f [%.1f %.1f]' % (n, len(A), share(A, MG, UN), *bb[:, 0], a[0], *bb[:, 1], a[1], m[0], *bb[:, 2]))
    return 0

if __name__ == '__main__':
    a = sys.argv; exit(main(len(a), *a))
