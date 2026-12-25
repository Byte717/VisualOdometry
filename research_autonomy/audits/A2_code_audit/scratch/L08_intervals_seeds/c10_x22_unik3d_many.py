"""L08 check 10: X22, UniK3D-L over MoGe-2, camera unknown, whole photos, seven sets: printed 9.5 [-.0, 18.1] ("not shown, only just", above 0 in 18 of 20 repeats).
The same counting with 400,000 draws; also the cut photos (Table S7: 11.9 [1.9, 20.8]) and MetricAnything over MoGe-2 plus the constant without KITTI (5.0 [-.1, 9.9])."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x22')
import judge as J


def big(cols, ds, pl, sets, total=400000, chunk=25000, seed=13):
    g = np.random.default_rng(seed); out = []; P = {}
    for s in sets:
        k = ds == s; u, j = np.unique(pl[k], return_inverse=True); P[s] = np.array([[c[k][j == i].mean() for c in cols] for i in range(len(u))])
    for _ in range(total//chunk):
        m = np.mean([g.multinomial(len(a), np.full(len(a), 1/len(a)), chunk)/len(a)@a for a in P.values()], 0); out.append(100*(1-m[:, 1]/m[:, 0]))
    x = np.concatenate(out); pt = np.mean([a.mean(0) for a in P.values()], 0); return 100*(1-pt[1]/pt[0]), np.percentile(x, [2.5, 97.5]), 100*np.mean(x <= 0)


def main(argc: int, *argv: str) -> int:
    D = J.D; P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}; A = np.abs
    noK = [s for s in D.SEVEN if s != 'KITTI']
    for name, cols, sets in (('whole, U, UniK3D-L over MoGe-2, seven', [A(new['moge2', 'U']), A(new['unik3d', 'U'])], D.SEVEN), ('cut, U, UniK3D-L over MoGe-2, seven', [A(was['moge2', 'U']), A(was['unik3d', 'U'])], D.SEVEN),
                             ('whole, U, MetricAnything over MoGe-2 plus constant, without KITTI', [A(new['moge2', 'U']+J.CONST), A(new['metricanything_pointmap', 'U'])], noK)):
        pt, (lo, hi), dn = big(cols, ds, pl, sets); print(f'{name}: {pt:.2f} [{lo:.2f}, {hi:.2f}] from 400,000 draws; share of draws <= 0: {dn:.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
