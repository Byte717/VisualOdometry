"""L08 candidate 3: S5 'DIODE's places': 'the smaller MoGe-2 ViT-B (-10.3% [-21.3, .1]) no longer clearly trail it' (N526; code/x12/last_checks_C.out.txt,
'moge2_vitb: scans -11.98 [-22.60, -1.89] | scenes -10.25 [-21.27, 0.09]'), and the HTML comment 'true camera: ... -11.86 [-25.70, 0.02]'.
(a) original logic: last_checks.part_c counting (D.means with DIODE's 6 scenes as places, seeds [D.SEED, i], 10,000 draws) -> the printed values.
(b) the same bootstrap with negligible draw noise: N draws (default 4,000,000) of the places of every set, the same counting (photos equal in a place,
    places equal in a set, sets equal), U and K on the same draws; share of draws >= 0 with its standard error.
usage: py.sh L08_intervals_seeds_3.py [draws in millions, default 4]"""
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']
    sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)])
    X = np.stack([A(E[D.M2]), A(E['moge2_vitb']), A(K(D.M2)), A(K('moge2_vitb'))], 1)
    M = D.means(X, ds, sc); qU, qK = D.gain(M, 1, 0, D.SEVEN), D.gain(M, 3, 2, D.SEVEN)
    print(f'(a) original counting (last_checks.part_c, seed {D.SEED}, {D.DRAWS:,} draws): U {D.t(qU, 2)} (printed -10.25 [-21.27, 0.09]); K {D.t(qK, 2)} (comment -11.86 [-25.70, 0.02])')
    P = {}
    for s in D.SEVEN:
        k = ds == s; _, j = np.unique(sc[k], return_inverse=True); n = j.max()+1; S = np.zeros((n, 4)); np.add.at(S, j, X[k]); P[s] = S/np.bincount(j)[:, None]
    total = int(float(argv[1])*1e6) if argc > 1 else 4000000; chunk = 100000; rng = np.random.default_rng(20261299); gu, gk = [], []
    for _ in range(total//chunk):
        m = np.mean([rng.multinomial(len(a), np.full(len(a), 1/len(a)), chunk)/len(a)@a for a in P.values()], 0); gu.append(100*(1-m[:, 1]/m[:, 0])); gk.append(100*(1-m[:, 3]/m[:, 2]))
    for name, g, q in (('U', np.concatenate(gu), qU), ('K', np.concatenate(gk), qK)):
        f = np.mean(g >= 0); se = np.sqrt(f*(1-f)/len(g)); lo, hi = np.percentile(g, [2.5, 97.5])
        print(f'(b) {name}, {len(g):,} draws: {q[0]:.2f} [{lo:.2f}, {hi:.2f}] -> {q[0]:.1f} [{lo:.1f}, {hi:.1f}]; share of draws >= 0: {100*f:.3f}% (+- {100*se:.3f} s.e.); upper end {"holds 0" if hi >= 0 else "below 0"}, {(f-.025)/se:+.1f} s.e. from the 2.5% line')
    print(f'{time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
