"""L08 check 9: borderline verdicts with many draws (e28 counting: photos equal in a place, places equal in a set, sets equal).
S5: MoGe-2 ViT-B over MoGe-2 with DIODE's 6 scenes as places, U and K. Table 5 note: UniK3D-L over MoGe-2 without DIODE, U."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x12')
import e28_without_diode as D


def big(cols, ds, pl, sets, total=200000, chunk=25000, seed=11):
    g = np.random.default_rng(seed); out = []
    P = {}
    for s in sets:
        k = ds == s; u, j = np.unique(pl[k], return_inverse=True); P[s] = np.array([[c[k][j == i].mean() for c in cols] for i in range(len(u))])
    for _ in range(total//chunk):
        m = np.mean([g.multinomial(len(a), np.full(len(a), 1/len(a)), chunk)/len(a)@a for a in P.values()], 0); out.append(100*(1-m[:, 1]/m[:, 0]))
    x = np.concatenate(out); pt = np.mean([a.mean(0) for a in P.values()], 0); return 100*(1-pt[1]/pt[0]), np.percentile(x, [2.5, 97.5]), 100*np.mean(x >= 0)


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']
    sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)])
    for name, cols, places, sets in (('S5 scenes, U, ViT-B over MoGe-2', [A(E[D.M2]), A(E['moge2_vitb'])], sc, D.SEVEN), ('S5 scenes, K, ViT-B over MoGe-2', [A(K(D.M2)), A(K('moge2_vitb'))], sc, D.SEVEN),
                                       ('without DIODE, U, UniK3D-L over MoGe-2', [A(E[D.M2]), A(E[D.UK])], pl, D.SIX), ('without DIODE, U, Depth Pro 2 L over MoGe-2', [A(E[D.M2]), A(E[D.DP])], pl, D.SIX)):
        pt, (lo, hi), up = big(cols, ds, places, sets); print(f'{name}: {pt:.2f} [{lo:.2f}, {hi:.2f}] from 200,000 draws; share of draws >= 0: {up:.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
