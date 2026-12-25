"""L08 check 2: how stable are the interval ends that the paper reads as 'on the border' or 'not clearly' under other seeds of the same counting (e28 means, 10,000 draws)?
Cases: S5 DIODE scenes as places, MoGe-2 ViT-B over MoGe-2, U (-10.3 [-21.3, .1]) and K (-11.86 [-25.70, .02]); FoundationGeo U scenes (11.2 [-1.7, 22.1]);
Table 5 note without DIODE: UniK3D-L 11.5 [-.3, 22.0], Depth Pro 2 L 8.0 [-.4, 15.3]; UniDepthV2-L over MoGe-2 plus constant without DIODE -9.7 [-22.7, 1.3]."""
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x12')
import e28_without_diode as D


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']
    sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)])
    seed0 = D.SEED; rows = {}
    for i in range(int(argv[1]) if argc > 1 else 10):
        D.SEED = seed0+i
        XU = np.stack([A(E[D.M2]), A(E['moge2_vitb']), A(E[D.FG]), A(E[D.UK]), A(E[D.DP]), A(E[D.UD]), A(E[D.M2]+D.CONST)], 1); XK = np.stack([A(K(D.M2)), A(K('moge2_vitb'))], 1)
        b = D.means(XU, ds, sc); bk = D.means(XK, ds, sc); a = D.means(XU, ds, pl)
        for name, q in (('S5 scenes U vitb', D.gain(b, 1, 0, D.SEVEN)), ('S5 scenes K vitb', D.gain(bk, 1, 0, D.SEVEN)), ('S5 scenes U FG', D.gain(b, 2, 0, D.SEVEN)),
                        ('noDIODE U UK', D.gain(a, 3, 0, D.SIX)), ('noDIODE U DP', D.gain(a, 4, 0, D.SIX)), ('noDIODE U+ UD', D.gain(a, 5, 6, D.SIX))):
            rows.setdefault(name, []).append(q)
    D.SEED = seed0
    for n, v in rows.items():
        v = np.array(v); print(f'{n}: point {v[0, 0]:.2f}; lower ends {np.round(v[:, 1], 2).tolist()}; upper ends {np.round(v[:, 2], 2).tolist()}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
