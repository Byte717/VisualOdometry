"""Second-agent check of camera-1 (Test A) and contrarian-3 (framing). usage: python check.py
Own code for the shift and the aggregation; every judge-half score goes through lib.judge with "check" in the note."""
import collections
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib  # noqa: E402

FAM = ['ETH3D-indoor', 'ETH3D-outdoor', 'ARKitScenes-video', 'Argoverse2']
lnf = lambda fov: -np.log(np.tan(np.deg2rad(fov)/2))   # ln focal in units of half image width


def table():
    T = []
    for ds in lib.VIDEO:
        R = lib.records(ds)
        for row in lib.pack(ds, 'all'):
            z = row.load(); uvz, i = z['truth_uvz'], row['id']; rec = [R[m][i, 'U'] for m in lib.ENS]
            assert all(r['scene'] == row['scene'] and abs(r['fov_gt']-rec[0]['fov_gt']) < 1e-6 for r in rec)
            fov = float(np.rad2deg(2*np.arctan(z['hw'][1]/2/z['K'][0, 0])))
            T.append(dict(k=(row['family'], row['scene'], i), half=row['half'], ds=ds, gt=rec[0]['fov_gt'], dfov=abs(fov-rec[0]['fov_gt']), e=lib.err(lib.ensemble(z), uvz),
                          em=[r['e_med'] for r in rec], eK=[R[m][i, 'K']['e_med'] for m in lib.ENS], d=np.array([lnf(r['fov'])-lnf(r['fov_gt']) for r in rec])))
    for t in T:
        t['cam'] = t['ds']+('W' if t['ds'] == 'arkv' and t['gt'] > 55 else '')
    return T


def smean(T, key):
    by = collections.defaultdict(list)
    for t in T:
        by[key(t), t['k'][1]].append(t['d'])
    return {k: np.mean(v, 0) for k, v in by.items()}


def shifted(T, pool, key=lambda t: t['cam'], slope=np.ones(4), own=False):
    """e after replacing d by the mean d of the other scenes (own=True: of the image's own scene) with the same key, taken from `pool`."""
    M = smean(pool, key)
    f = lambda t: M[key(t), t['k'][1]] if own else np.mean([v for (c, s), v in M.items() if c == key(t) and s != t['k'][1]], 0)
    return {t['k']: t['e']+float(np.mean(slope*(f(t)-t['d']))) for t in T}


def fam_scene(b, n):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in b:
        by[k[0]][k[1]].append((abs(b[k]), abs(n[k])))
    return {f: np.array([np.mean(v, 0) for v in S.values()]) for f, S in by.items()}


def readings(b, n, draws=4000):
    """Three readings of 'averaged over ETH3D and ARKit', with scene-bootstrap intervals."""
    A = fam_scene(b, n); rng = np.random.default_rng(1)
    B = {f: a[rng.integers(0, len(a), (draws, len(a)))].mean(1) for f, a in A.items()}; P = {f: a.mean(0)[None] for f, a in A.items()}
    g = lambda m: 100*(1-m[..., 1]/m[..., 0])

    def three(M):
        i, o, a = (M[f] for f in FAM[:3]); e = (i+o)/2
        return dict(mean_of_gains=(g(e)+g(a))/2, gain_of_mean_error=g((e+a)/2), three_families=g((i+o+a)/3))
    p, q = three(P), three(B)
    return ' | '.join(f'{k} {p[k][0]:.1f} [{np.percentile(q[k], 2.5):.1f}, {np.percentile(q[k], 97.5):.1f}]' for k in p)+' | '+' '.join(f'{f[-7:]} {g(P[f])[0]:.1f}' for f in FAM)


def camera1(T):
    J, D = [[t for t in T if t['half'] == h] for h in ('judge', 'dev')]; b = {t['k']: t['e'] for t in J}
    print('images', len(T), 'max |fov from K - fov_gt|', max(t['dfov'] for t in T), 'max |mean member e - ensemble e|', max(abs(np.mean(t['em'])-t['e']) for t in T))
    x, y = np.array([-t['d'] for t in D]), np.array([np.subtract(t['eK'], t['em']) for t in D]); sl = (x*y).sum(0)/(x*x).sum(0)
    print('dev slope of depth on focal', sl.round(2))
    V = {'reproduce Test A': shifted(J, J),
         'camera mean from both halves': shifted(J, T),
         'ARKit not split by orientation': shifted(J, J, key=lambda t: t['ds']),
         'dev-fitted slopes': shifted(J, J, slope=sl),
         'own-scene mean (all the group loss sees)': shifted(J, J, own=True),
         'true focal': {t['k']: t['e']-float(t['d'].mean()) for t in J}}
    for name, n in V.items():
        r = lib.judge('camera-1', b, n, 'check: '+name)
        print(f"JUDGE {name}: {readings(b, n)} | lib macro {r['macro']['gain_pct']:.1f} fails {r['failures']}")
    bT = {t['k']: t['e'] for t in T}
    for name, n in {'Test A': shifted(T, T), 'own-scene mean': shifted(T, T, own=True), 'true focal': {t['k']: t['e']-float(t['d'].mean()) for t in T}}.items():
        print(f'ALL SCENES (dev+judge) {name}: {readings(bT, n)}')
    for drop in ('meadow', 'terrains', 'facade'):
        n = shifted(T, T); keep = [k for k in bT if k[1] != drop]; print(f'ALL SCENES Test A, {drop} not scored:', readings({k: bT[k] for k in keep}, {k: n[k] for k in keep}))
    print('median |mean member e - ensemble e|', np.median([abs(np.mean(t['em'])-t['e']) for t in T]))
    n = shifted(J, J); A = {f: {} for f in FAM}
    for t in J:
        A[t['k'][0]].setdefault(t['k'][1], []).append((abs(t['e']), abs(n[t['k']]), t['e'], n[t['k']], t['d'].mean()))
    for f in FAM[:3]:
        for s, v in A[f].items():
            print(f[-7:], s, 'abs base/new, signed base/new, mean d', np.mean(v, 0).round(3))
    keep = [k for k in b if k[1] != 'relief_2']; print('drop relief_2:', readings({k: b[k] for k in keep}, {k: n[k] for k in keep}))
    keep = [k for k in b if k[1] != 'relief']; print('drop relief:', readings({k: b[k] for k in keep}, {k: n[k] for k in keep}))


def tau(a, b):
    p = [np.sign(a[i]-a[j])*np.sign(b[i]-b[j]) for i, j in itertools.combinations(range(len(a)), 2)]; return float(np.mean(p))


def contrarian3():
    H = lib.half_map(); R = {m: lib.published(m) for m in lib.ENS}; keys = sorted(set.intersection(*map(set, R.values())))
    print('published images', {m: len(v) for m, v in R.items()}, 'common', len(keys))
    E = {k: np.array([R[m][k] for m in lib.ENS]) for k in keys}; sets = sorted({k[0] for k in keys})
    # per set and half: scene list of (images x 4) arrays
    S = {h: {c: collections.defaultdict(list) for c in sets} for h in ('dev', 'judge')}
    for k, e in E.items():
        S[H[k[:2]]][k[0]][k[1]].append(e)
    J = {k: float(e.mean()) for k, e in E.items() if H[k[:2]] == 'judge'}
    mu = {c: np.array([np.mean(v, 0) for v in S['judge'][c].values()]) for c in sets}
    X = np.array([mu[c].mean(0) for c in sets]); I = X-X.mean(0)-X.mean(1, keepdims=True)+X.mean(); sd = np.sqrt((I**2).sum()/18)
    # sampling noise in that sd: resample scenes, look at how much camera means move
    noise = np.mean([(mu[c]-mu[c].mean(1, keepdims=True)).var(0, ddof=1).mean()/len(mu[c]) for c in sets])*4/3
    print(f'model x camera sd {sd:.3f}, after removing scene sampling noise {np.sqrt(max(0, sd**2-noise)):.3f}')
    new = {k: v-float(np.mean([m.mean() for m, s in zip(mu[k[0]], S['judge'][k[0]]) if s != k[1]])) for k, v in J.items()}
    r = lib.judge('contrarian-3', J, new, 'check: per-set constant removed, seven benchmarks'); print('constant removed', r['macro'])
    # camera part alone: e without focal minus e with true focal; content, size bias and ground truth cancel
    RK = {m: lib.published(m+'_withK') for m in lib.ENS}; ck = [k for k in J if all(k in RK[m] for m in lib.ENS)]; G = {c: collections.defaultdict(list) for c in sets}
    for k in ck:
        G[k[0]][k[1]].append(E[k]-np.array([RK[m][k] for m in lib.ENS]))
    Y = np.array([np.mean([np.mean(v, 0) for v in G[c].values()], 0) for c in sets]); I = Y-Y.mean(0)-Y.mean(1, keepdims=True)+Y.mean()
    print(f'camera part (U minus true focal), {len(ck)} of {len(J)} images: model x camera sd {np.sqrt((I**2).sum()/18):.3f}, camera sd {Y.mean(1).std(ddof=1):.3f}', {c: Y[i].round(3).tolist() for i, c in enumerate(sets)})
    print('set mean e, four members averaged: no focal', X.mean(1).round(3), 'true focal', (X-Y).mean(1).round(3))
    # member ranking, each set against the mean of the other sets
    A = {h: np.array([np.mean([np.abs(v).mean(0) for v in S[h][c].values()], 0) for c in sets]) for h in S}
    print('tau of member ranking, one set vs the others:', [round(tau(A['judge'][i], np.delete(A['judge'], i, 0).mean(0)), 2) for i in range(len(sets))])
    # selection step on natural cameras: weights from six sets (dev half), scored on the seventh (judge half)
    W = np.array([w for w in itertools.product(range(11), repeat=4) if sum(w) == 10])/10; out = {}
    L = {}
    for c in sets:
        v = [np.array(x) for x in S['dev'][c].values()]; L[c] = np.mean([np.abs(x@W.T).mean(0) for x in v], 0)
    for name, obj in {'mean over sets': lambda M: M.mean(0), 'mean + worst set': lambda M: M.mean(0)+M.max(0)}.items():
        w = {c: W[np.argmin(obj(np.array([L[o] for o in sets if o != c])))] for c in sets}
        n = {k: float(E[k]@w[k[0]]) for k in J}; r = lib.judge('contrarian-3', J, n, f'check: leave-one-set-out weights ({name}) vs equal')
        a = fam_scene(J, n); q = np.array([a[c].mean(0) for c in sets]); rng = np.random.default_rng(2); B = q[rng.integers(0, 7, (4000, 7))].mean(1)
        print(f"selection, {name}: {r['macro']['gain_pct']:.1f} scenes {np.round(r['macro']['ci'], 1)} sets {np.percentile(100*(1-B[:, 1]/B[:, 0]), [2.5, 97.5]).round(1)}", {c: (list(w[c]), round(r['families'][c]['gain_pct'], 1)) for c in sets})
    # the ensemble against MetricAnything, both halves, sets resampled (idea text claims 12.4 [-1.5, 26.5] over sets)
    q = [np.array([np.mean([(abs(x[0]), abs(np.mean(x))) for x in v], 0) for h in S for v in S[h][c].values()]).mean(0) for c in sets]; q = np.array(q); B = q[np.random.default_rng(4).integers(0, 7, (4000, 7))].mean(1)
    print('mean of four vs MetricAnything', round(100*(1-q[:, 1].mean()/q[:, 0].mean()), 1), np.percentile(100*(1-B[:, 1]/B[:, 0]), [2.5, 97.5]).round(1))
    # stage 1: no-focal comparisons between published runs, significant over scenes, still significant over sets?
    runs = [p.name for p in sorted((lib.DIMED/'results/main').iterdir()) if not p.name.endswith('_withK')]; Z = {}
    for x in runs:
        try:
            Z[x] = lib.published(x)
        except FileNotFoundError as err:
            print('skipped', x, err)
    Z = {x: v for x, v in Z.items() if {k[0] for k in v} == set(sets)}; common = sorted(set.intersection(*map(set, Z.values()))); M = {c: collections.defaultdict(list) for c in sets}
    names = list(Z)
    for k in common:
        M[k[0]][k[1]].append([abs(Z[x][k]) for x in names])
    M = {c: np.array([np.mean(v, 0) for v in s.values()]) for c, s in M.items()}; rng = np.random.default_rng(3); n = 1000
    bs = {c: a[rng.integers(0, len(a), (n, len(a)))].mean(1) for c, a in M.items()}; sc = np.mean(list(bs.values()), 0); C = np.array([a.mean(0) for a in M.values()])
    both = np.array([np.mean([bs[sets[j]][t] for j in rng.integers(0, 7, 7)], 0) for t in range(n)]); sig = lambda B, i, j: np.prod(np.percentile(B[:, i]-B[:, j], [2.5, 97.5])) > 0
    P = list(itertools.combinations(range(len(names)), 2)); s = [sig(sc, i, j) for i, j in P]; q = [sig(both, i, j) for i, j in P]
    print(f'{len(names)} no-focal runs, {len(common)} common images (both halves), {len(P)} pairs: clear over scenes {sum(s)}, of those still clear with sets resampled {sum(a and b for a, b in zip(s, q))}')


def main(argc, *argv):
    camera1(table()); contrarian3(); return 0


if __name__ == '__main__':
    argv = sys.argv
    sys.exit(main(len(argv), *argv))
