"""M1 on foot again: errors of the made-up walks (pool.pkl of the foot adviser) drawn onto the real list of ruler groups. Own count."""
import pickle, csv, collections, numpy as np, sys
A, V, st = pickle.load(open('../repair_foot/pool.pkl', 'rb')); A = np.array(A); print(A.shape, 'units', np.abs(A).max())
G = __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '../../groups/ruler_places.csv'); L = collections.defaultdict(lambda: collections.defaultdict(int))
for r in csv.DictReader(open(G)):
    if r['set'] == 'wanderland' and r['use'] == 'bound': L[r['lens']][r['place']] += 1
L = {l: list(v.values()) for l, v in L.items() if len(v) >= 2}; print('scenes per capture group, per lens set', L)
E = A[st >= .20]; S = np.asarray(V)[st >= .20]; lim = np.array([15, 40, 15.]); g = np.random.default_rng(int(sys.argv[1])); N = 4000
if np.abs(E).max() < 1: E, S = E*1000, S*1000
fl = np.array([3.4, 3.6, 3.4])
def trial(var, bad=None, off=None, drop=0.):
    for l, gr in L.items():
        M, W = [], []
        for i, k in enumerate(gr):
            t = var*g.standard_normal(3); 
            if bad == l and i == 0: t = t+off
            j = g.integers(0, len(E), k); e = E[j]+t; s = np.sqrt((2*S[j])**2+fl**2); w = 1/s**2; M.append((e*w).sum(0)/w.sum(0)); W.append(w.sum(0))
        M, W = np.array(M), np.array(W)
        for i in range(len(gr)):
            o = np.arange(len(gr)) != i
            if np.any(abs(M[i]-(M[o]*W[o]).sum(0)/W[o].sum(0)) > lim): return False
    return True
for v in (0, 3, 5, 8): print(f'real shift varies by {v} mm: M1 passes in {np.mean([trial(v) for _ in range(N)]):.2f}')
for nm, off in (('30 right', (30, 0, 0)), ('30 down', (0, 30, 0)), ('30 ahead', (0, 0, 30)), ('the whole known fault missing in one group', (-23, 54, 15))):
    print(nm, {l: round(float(np.mean([trial(3, l, np.array(off, float)) for _ in range(600)])), 2) for l in list(L)[:7]})
