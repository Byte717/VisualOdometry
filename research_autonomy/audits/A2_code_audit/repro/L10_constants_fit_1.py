"""A2 / L10_constants_fit, candidate 1: code/x22/after.py part 4 fits the leave-one-set-out constants once (D.best_const on all places)
and keeps them fixed in all 10,000 draws; every other "constant fitted on the other benchmarks" of the paper fits them again in every draw
(code/paper_numbers_2.py B4/B5, code/x12/e28_without_diode_2.py own_constant, code/x4_constant.py seven()).
(a) part 4 with the original lines (judge/e28 functions, same seed and draws) -> must give after.out.txt part 4 back;
(b) the same with the constants fitted again in every draw on the drawn places of the other six sets (the estimator of own_constant).
Read-only. usage: python L10_constants_fit_1.py"""
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x22'); sys.path.insert(0, f'{RA}/code/x12')
import judge as J  # noqa: E402
import e28_without_diode_2 as D2  # noqa: E402
D = J.D
PRINTED = {('cut', 'U'): '4.3 [0.1, 8.7]', ('cut', 'K'): '-21.2 [-27.0, -16.1]', ('whole', 'U'): '5.3 [1.3, 9.5]', ('whole', 'K'): '-17.6 [-22.7, -13.0]'}


def refit(ef, es, ds, pl, sets, draws, chunk=1000):
    """Mean |es + k| per draw, k = weighted median of -ef on the OTHER sets of the list in the same draw (places equal, sets equal).
    Copy of e28_without_diode_2.own_constant with the fitting errors ef apart from the scored errors es; with ef == es it is own_constant."""
    place, w = {}, {}
    for i, s in enumerate(D.SEVEN):
        if s in sets:
            _, j, c = np.unique(pl[ds == s], return_inverse=True, return_counts=True); n = len(c)
            place[s] = j, 1/c[j]; w[s] = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)[:draws]])/n
    v = np.concatenate([-ef[ds == s] for s in sets]); sc = np.concatenate([-es[ds == s] for s in sets]); lab = np.concatenate([np.full((ds == s).sum(), q) for q, s in enumerate(sets)])
    o = np.argsort(v, kind='stable'); v, sc, lab = v[o], sc[o], lab[o]; out = np.zeros(draws+1); first = {}
    for a in range(0, draws+1, chunk):
        W = np.hstack([w[s][a:a+chunk][:, place[s][0]]*place[s][1] for s in sets])[:, o]
        for q, s in enumerate(sets):
            c = np.cumsum(W*(lab != q), 1); k = v[(c >= c[:, -1:]/2).argmax(1)]; m = lab == q; out[a:a+chunk] += (W[:, m]*np.abs(k[:, None]-sc[m])).sum(1)/len(sets)
            if a == 0: first[s] = k[0]
    return out, first


def main(argc: int, *argv: str) -> int:
    SEVEN = D.SEVEN
    # ---- loading exactly as after.py main() (only MoGe-2 is needed for part 4)
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {('moge2', c): P['moge2'+J.KEY[c]] for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    print('(a) ORIGINAL LOGIC, after.py part 4 lines (constants fitted once, held fixed in every draw)')
    orig, ks = {}, {}
    for fit, z in (('cut', was), ('whole', new)):
        k = {s: D.best_const(z['moge2', 'U'], ds, pl, [q for q in SEVEN if q != s]) for s in SEVEN}; ks[fit] = k
        for c in 'UK':
            e = new['moge2', c]; a = np.array([k[s] for s in ds]); orig[fit, c] = D.t(D.gain(D.means(np.stack([np.abs(e+a), np.abs(e)], 1), ds, pl), 0, 1, SEVEN))
            print(f'  fitted on {fit} photos, camera {c}: {orig[fit, c]}   printed in after.out.txt: {PRINTED[fit, c]}   equal: {orig[fit, c] == PRINTED[fit, c]}')
    print('  constants (fitted on whole photos): '+', '.join(f'{s} {v:.4f}' for s, v in ks['whole'].items()))
    # ---- check of the refit function against the repo's own refit (own_constant of e28_without_diode_2), same errors fitted and scored
    a1, f1 = D2.own_constant(new['moge2', 'U'], ds, pl, SEVEN, D.DRAWS); a2, f2 = refit(new['moge2', 'U'], new['moge2', 'U'], ds, pl, SEVEN, D.DRAWS)
    print(f'\ncheck: refit() == e28_without_diode_2.own_constant() on whole/U: max |diff| {np.abs(a1-a2).max():.2e}; row-0 constants equal best_const: {all(abs(f2[s]-ks["whole"][s]) < 1e-12 for s in SEVEN)}')
    print('\n(b) CONSTANTS FITTED AGAIN IN EVERY DRAW on the drawn places of the other six sets (as B4, B5, ND2, K42); same draws as D.means')
    for fit, z in (('cut', was), ('whole', new)):
        for c in 'UK':
            e = new['moge2', c]; raw = D.means(np.abs(e)[:, None], ds, pl); den = D.mean(raw, SEVEN)[:, 0]
            num, first = refit(z['moge2', 'U'], e, ds, pl, SEVEN, D.DRAWS); assert all(abs(first[s]-ks[fit][s]) < 1e-12 for s in SEVEN)
            g = 100*(1-num/den); print(f'  fitted on {fit} photos, camera {c}: {D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))}   (fixed: {orig[fit, c]})')
    print('\nPaper S8 (line 647) prints the last one as harm: "do more harm with it (17.6% [13.0, 22.7])" (N627). Compare: .0407 on whole photos, camera K, does 6.7% [4.0, 9.7] harm (N593).')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
