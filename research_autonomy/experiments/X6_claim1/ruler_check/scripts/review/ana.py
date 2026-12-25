import sys; sys.dont_write_bytecode = True
import glob, os, re, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/ruler_check')
from proto import NEAR, FAR
n0, n1 = 33, 33+len(FAR); key = lambda M: {tuple(np.round(m, 4)) for m in M}
D = NEAR[1:27, :3]/.05; I3 = np.eye(3); z = np.zeros(3); tu = [z]+[s*.25*e for e in I3 for s in (-1, 1)]
adv = key([np.r_[c*d, q] for c in (.2, .25, .3, .4) for d in D for q in tu]+[np.r_[z, c*d] for c in (2, 3, 4) for d in D]+[np.r_[.25*d, s*e] for d in D for e in I3 for s in (-1, 1)])       # the adviser's 962
few = key([np.r_[s*.3*e, z] for e in I3 for s in (-1, 1)]+[np.r_[z, s*4*e] for e in I3 for s in (-1, 1)])       # today's dry run with ahead and back
FK = [tuple(np.round(m, 4)) for m in FAR]; A962 = np.array([k in adv for k in FK]); A12 = np.array([k in few for k in FK])
def answers(v):
    """v: n, harm whole, harm near, scores -> code per rule: 0 cannot be asked, 1 no peak, 2 peak but no, 3 yes"""
    s = v[3:]
    if np.isnan(s[0]): return dict.fromkeys(('prop', 'far962', 'few12', 'dry12'), 0)
    a, F = s[:n0].max(), s[n0:n1]; pk = a >= 1.3*F.mean(); o = {}
    for n, b in (('prop', F.max()), ('far962', F[A962].max()), ('few12', F[A12].max())): o[n] = 1 if not pk else 3 if a >= b else 2
    o['dry12'] = 3 if s[0] >= 1.1*F[A12].max() else 2; return o
def load(sel=lambda k, s, l, w: True):
    """(kind, seed, light, wide) -> cond -> list over photos of (codes, n, harm whole, harm near)"""
    O = {}
    for f in sorted(glob.glob('out/*_*.npz')):
        if '.tmp' in f: continue
        k, s, l, w = os.path.basename(f)[:-4].split('_'); s, w = int(s), int(w)
        if not sel(k, s, l, w): continue
        c = f'cache/{os.path.basename(f)}.npy'
        if os.path.exists(c): O[k, s, l, w] = np.load(c, allow_pickle=True).item(); continue
        Z = np.load(f); q = {}
        for n in Z.files: a, i = n.split('|'); v = Z[n]; q.setdefault(a, []).append((answers(v), int(v[0]), float(v[1]), float(v[2])))
        os.makedirs('cache', exist_ok=True); np.save(c, q); O[k, s, l, w] = q
    return O
if __name__ == '__main__':
    O = load(); FOOT, ROAD = ('market', 'indoor', 'park', 'square'), ('city', 'rural', 'depot'); f = lambda x: f'{x:.2f}'[1:] if x < 1 else '1.0'
    for st, kinds in (('foot', FOOT), ('trucks', ROAD)):
        X = {k: v for k, v in O.items() if k[0] in kinds}; conds = list(next(iter(X.values()))); print(f'\n{st}, rule of the proposal: yes among photos that can be asked (outlines middle; share that cannot be asked)')
        G = [(f'{a} {l}', [v for k, v in X.items() if k[0] == a and k[2] == l and k[3] == 0]) for a in kinds for l in ('day', 'blur', 'night')]+[(f'ALL {l}', [v for k, v in X.items() if k[2] == l and k[3] == 0]) for l in ('day', 'blur', 'night')]+[('ALL', [v for k, v in X.items() if k[3] == 0])]+([('ALL day, 380 wide', [v for k, v in X.items() if k[3]])] if st == 'foot' else [])
        for name, S in G:
            if not S: continue
            P = {c: [p for v in S for p in v.get(c, [])] for c in conds}; r = [p for p in P['right']]; print(f"{name:18s} {len(S):3d} scenes, outlines {np.median([p[1] for p in r]):4.0f}, not asked {np.mean([p[0]['prop'] == 0 for p in r]):.2f} | "+' '.join(f"{c} {f(np.mean([p[0]['prop'] == 3 for p in P[c] if p[0]['prop']]))}" for c in conds if any(p[0]['prop'] for p in P[c])))
        S = [v for k, v in X.items() if k[3] == 0]; print('by rule, all scenes:')
        for rule in ('prop', 'far962', 'few12', 'dry12'): print(f"  {rule:7s}", ' '.join(f"{c} {f(np.mean([p[0][rule] == 3 for v in S for p in v.get(c, []) if p[0][rule]]))}" for c in conds if any(c in v for v in S)))
        print('harm, middle ln error of the truth: root mean square over photos, whole | near', ' '.join(f"{c} {np.sqrt(np.nanmean([p[2]**2 for v in S for p in v.get(c, [])])):.3f}|{np.sqrt(np.nanmean([p[3]**2 for v in S for p in v.get(c, [])])):.3f}" for c in conds if c != 'nomask'))
        pk = [p[0]['prop'] == 1 for v in S for p in v['right'] if p[0]['prop']]; print('no peak at a right laser', sum(pk), 'of', len(pk), '| another laser: peak found in', np.mean([p[0]['prop'] > 1 for v in S for p in v['other'] if p[0]['prop']]).round(2))
