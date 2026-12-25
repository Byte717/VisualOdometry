"""X22, counted after the verdicts were read (description; no rule was fixed for it). Uses the records and judge.py's own counting.
usage: python code/x22/after.py results/x22"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J
D, FOUR, FIVE, SIX, SEVEN = J.D, J.FOUR, J.FIVE, J.SIX, J.D.SEVEN


def main(argc: int, *argv: str) -> int:
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(argv[1], ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    names = [(w, *q) for w in 'cw' for q in was]+[(w, 'const', c) for w in 'cw' for c in 'UK']; X = [np.abs((was if w == 'c' else new)[m, c]) for w, m, c in names[:20]]+[np.abs(z['moge2', c]+J.CONST) for z in (was, new) for c in 'UK']
    M = D.means(np.stack(X, 1), ds, pl); at = {q: i for i, q in enumerate(names)}
    def gain(w, m, c, sets, o='moge2'): mm = D.mean(M, sets); return 100*(1-mm[:, at[w, m, c]]/mm[:, at[w, o, c]])
    T = lambda v: D.t((v[0], *np.percentile(v[1:], [2.5, 97.5]))); drop = [('all seven', ())]+[('without '+s, (s,)) for s in SEVEN]+[('without '+' and '.join(x), x) for x in (('HAMMER', 'DIODE'), ('HAMMER', 'KITTI'), ('DDAD', 'iBims-1'), ('DDAD', 'KITTI'))]
    print('1. SETS LEFT OUT: gain in %, cut | whole | change in points')
    for title, m, c, o in [('constant, true camera', 'const', 'K', 'moge2'), ('constant, no camera', 'const', 'U', 'moge2')]+[(f'{m}, no camera, over MoGe-2', m, 'U', 'moge2') for m in FOUR]+[(f'{m}, no camera, over MoGe-2 plus the constant', m, 'U', 'const') for m in FOUR]+[(f'{m}, true camera', m, 'K', 'moge2') for m in FOUR]:
        print(title)
        for name, x in drop: s = [q for q in SEVEN if q not in x]; a, b = gain('c', m, c, s, o), gain('w', m, c, s, o); print(f'  {name}: {T(a)} | {T(b)} | {T(b-a)}')
    print('\n2. SIZE ERROR of each model itself (mean |e|, places and sets equal), cut | whole')
    for name, s in [('seven sets', SEVEN), ('without KITTI', [q for q in SEVEN if q != 'KITTI'])]+[(q, [q]) for q in SIX]: mm = D.mean(M, s)[0]; print(f'  {name}: '+'; '.join(f'{m} {c} {mm[at["c", m, c]]:.3f} | {mm[at["w", m, c]]:.3f}' for c in 'UK' for m in FIVE+('const',)))
    print('\n3. THE LINE ON ZERO: UniK3D-L over MoGe-2, no camera, seven sets, whole photos: lower end with other draws'); lows = []
    for seed in range(20):
        r = np.random.default_rng(1000+seed); w = [];
        for s in SEVEN:
            k = ds == s; q = np.unique(pl[k]); v = np.array([[np.abs(new[m, 'U'][k][pl[k] == g]).mean() for m in ('unik3d', 'moge2')] for g in q]); w.append(v[r.integers(0, len(q), (10000, len(q)))].mean(1))
        z = np.mean(w, 0); lows.append(float(np.percentile(100*(1-z[:, 0]/z[:, 1]), 2.5)))
    print(f'  above 0 for {sum(x > 0 for x in lows)} of 20 seeds, from {min(lows):.2f} to {max(lows):.2f}')
    print('\n4. CONSTANTS FITTED ON THE OTHER SIX SETS WITHOUT THE CAMERA, used on MoGe-2 whole photos: gain in %')
    for fit, z in (('fitted on cut photos', was), ('fitted on whole photos', new)):
        k = {s: D.best_const(z['moge2', 'U'], ds, pl, [q for q in SEVEN if q != s]) for s in SEVEN}
        for c in 'UK': e = new['moge2', c]; a = np.array([k[s] for s in ds]); print(f'  {fit}, camera {c}: {D.t(D.gain(D.means(np.stack([np.abs(e+a), np.abs(e)], 1), ds, pl), 0, 1, SEVEN))}')
    print('\n5. WHICH PHOTOS GIVE THE PUBLISHED ERRORS BACK (179 photos): middle |difference| of our cut photo, of the whole photo, share of photos where the cut one is nearer')
    for m in FIVE:
        for c in 'UK': v = np.array([(abs(R[m, s, i, 'L', c]['e']-was[m, c][j]), abs(R[m, s, i, 'W', c]['e']-was[m, c][j])) for j, (s, i) in enumerate(keys) if (m, s, i, 'L', c) in R]); print(f'  {m} {c}: {np.median(v[:, 0]):.4f}, {np.median(v[:, 1]):.4f}, {100*np.mean(v[:, 0] < v[:, 1]):.1f}% of {len(v)}')
    print('\n6. NYUv2: whole minus cut, mean over places: '+'; '.join(f'{m} {c} {np.mean([(new[m, c]-was[m, c])[(ds == "NYUv2") & (pl == g)].mean() for g in np.unique(pl[ds == "NYUv2"])]):+.3f}' for c in 'UK' for m in FIVE))
    print('\n7. HAMMER, places: mean signed error of MoGe-2 with the camera, whole: '+'; '.join(f'{g} {new["moge2", "K"][(ds == "HAMMER") & (pl == g)].mean():+.3f}' for g in np.unique(pl[ds == 'HAMMER'])))
    print('\n8. SIZE OF THE STORED PHOTOS (height x width: number)')
    for s in SIX: h = [tuple(R['moge2', s, i, 'W', 'U']['fed']) for z, i in keys if z == s]; print(f'  {s}: '+', '.join(f'{a} x {b}: {h.count((a, b))}' for a, b in sorted(set(h), key=lambda q: -h.count(q))[:4]))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
