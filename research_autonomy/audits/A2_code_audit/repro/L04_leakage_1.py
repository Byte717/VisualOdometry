"""A2 / L04_leakage, candidate 1: code/x22/after.py part 4 fits the 'other six' constants once (row 0) and holds them fixed in every draw.
Paper S8 (N627): constants fitted on whole photos of the other sets, without the camera, 'do more harm with it (17.6% [13.0, 22.7])'.
Project convention for a constant fitted on the other benchmarks (e28_without_diode_2.py docstring, paper_numbers_2 B4/B5): fitted again in every draw.

(a) ORIGINAL: runs code/x22/after.py main() unchanged and reads its part 4 lines; also recomputes part 4 with the same functions (D.best_const, D.means, D.gain).
(b) FIXED: same seed, same 10,000 place draws (those of D.means), the constant of each left-out set refitted in every draw on the other six sets
    (fitted on U errors, scored on U or K errors of the left-out set). Own implementation, checked three ways:
    - with the constant held fixed, the same weight matrices give D.means/D.gain back for every draw (shows the draws are those of D.means);
    - row 0 of the refit equals the fixed version (point value unchanged);
    - for camera U, fitted on whole photos, the refit equals e28_without_diode_2.own_constant (fit = score) for every draw.
usage (from research_autonomy/): py.sh audits/A2_code_audit/repro/L04_leakage_1.py results/x22"""
import contextlib
import io
import os
import sys

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, RA+'/code/x22'); sys.path.insert(0, RA+'/code/x12')
import judge as J            # noqa: E402
import after                 # noqa: E402
import e28_without_diode_2 as D2  # noqa: E402
D = J.D
CHUNK = 500


def place_weights(ds, pl, sets):
    """{set: (index of the set's photos, (DRAWS+1) x places count matrix / places, 1/photos in place per photo)} with the draws of D.means (rng [SEED, i], i = index in D.SEVEN)."""
    out = {}
    for i, s in enumerate(D.SEVEN):
        if s not in sets:
            continue
        idx = np.flatnonzero(ds == s); _, j, c = np.unique(pl[idx], return_inverse=True, return_counts=True); n = len(c)
        W = np.vstack([np.ones(n), np.random.default_rng([D.SEED, i]).multinomial(n, np.full(n, 1/n), D.DRAWS)])/n
        out[s] = (idx, j, W, 1/c[j])
    return out


def score(efit, escore, ds, pl, sets, refit):
    """(DRAWS+1) array: mean over sets (equal) of the place-weighted mean |escore + k_s|, k_s = weighted median of -efit over the other sets.
    refit=False: k_s from row 0 only (as after.py); refit=True: k_s again in every draw."""
    PW = place_weights(ds, pl, sets); out = np.zeros(D.DRAWS+1); K = {}
    for s in sets:
        others = [q for q in sets if q != s]
        v = np.concatenate([-efit[PW[q][0]] for q in others]); o = np.argsort(v, kind='stable'); vs = v[o]
        idx, j, W, inv = PW[s]; sc = escore[idx]; ks = np.empty(D.DRAWS+1)
        for a in range(0, D.DRAWS+1, CHUNK):
            b = min(a+CHUNK, D.DRAWS+1)
            if refit or a == 0:
                Wf = np.hstack([PW[q][2][a:b][:, PW[q][1]]*PW[q][3] for q in others])[:, o]      # photo weights in the draw, other sets
                c = np.cumsum(Wf, 1); k = vs[(c >= c[:, -1:]/2).argmax(1)]
                if not refit:
                    k = np.full(b-a, k[0]) if a == 0 else None
                ks[a:b] = k
            else:
                ks[a:b] = ks[0]
            Ws = W[a:b][:, j]*inv                                                          # photo weights of the left-out set
            out[a:b] += (Ws*np.abs(ks[a:b, None]+sc[None, :])).sum(1)/len(sets)
        K[s] = ks
    return out, K


def ci(g): return D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])))


def main(argc: int, *argv: str) -> int:
    folder = argv[1] if argc > 1 else RA+'/results/x22'
    print('(a) ORIGINAL LOGIC')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = after.main(2, 'after.py', folder)
    txt = buf.getvalue(); part4 = txt[txt.index('4. CONSTANTS'):txt.index('5. WHICH')].strip().splitlines()
    print(f'  code/x22/after.py main() exit {rc}; its part 4:'); [print('   '+x) for x in part4]
    stored = open(RA+'/experiments/X22_table5_uncut/after.out.txt').read(); s4 = stored[stored.index('4. CONSTANTS'):stored.index('5. WHICH')].strip().splitlines()
    print(f'  identical to experiments/X22_table5_uncut/after.out.txt part 4: {part4 == s4}')
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(folder, ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {('moge2', c): P['moge2'+J.KEY[c]] for c in 'UK'}
    new = {q: np.array([was[q][j] if s == 'DIODE' else R['moge2', s, i, 'W', q[1]]['e'] for j, (s, i) in enumerate(keys)], float) for q in was}
    print('  paper S8 (N627): "do more harm with it (17.6% [13.0, 22.7])"  ->  printed as harm = -gain')

    print('\n(b) CHECKS OF THE FIXED-CONSTANT AND REFIT IMPLEMENTATION')
    rows = {}
    for fit, z in (('fitted on cut photos', was), ('fitted on whole photos', new)):
        kb = {s: D.best_const(z['moge2', 'U'], ds, pl, [q for q in D.SEVEN if q != s]) for s in D.SEVEN}
        for c in 'UK':
            e = new['moge2', c]; a = np.array([kb[s] for s in ds]); M = D.means(np.stack([np.abs(e+a), np.abs(e)], 1), ds, pl); m = D.mean(M, D.SEVEN); g_orig = 100*(1-m[:, 0]/m[:, 1])
            raw = m[:, 1]
            fx, Kf = score(z['moge2', 'U'], e, ds, pl, D.SEVEN, refit=False); g_fix = 100*(1-fx/raw)
            rf, Kr = score(z['moge2', 'U'], e, ds, pl, D.SEVEN, refit=True); g_ref = 100*(1-rf/raw)
            same_k = all(abs(Kf[s][0]-kb[s]) < 1e-12 for s in D.SEVEN)
            print(f'  {fit}, camera {c}: own fixed version = D.means/D.gain in every draw: {np.allclose(g_fix, g_orig, atol=1e-9)} (largest diff {np.abs(g_fix-g_orig).max():.2e}); constants of row 0 = D.best_const: {same_k}; refit row 0 = fixed row 0: {abs(g_ref[0]-g_orig[0]) < 1e-9}')
            rows[fit, c] = (g_orig, g_ref, Kr)
            if fit == 'fitted on whole photos' and c == 'U':
                oc, first = D2.own_constant(new['moge2', 'U'], ds, pl, D.SEVEN, D.DRAWS); g_oc = 100*(1-oc/raw)
                print(f'    control: refit = e28_without_diode_2.own_constant (fit = score = whole U) in every draw: {np.allclose(g_oc, g_ref, atol=1e-9)} (largest diff {np.abs(g_oc-g_ref).max():.2e})')

    print('\n(c) RESULT: gain in % (negative = harm), 10,000 draws, seed', D.SEED, '| constant held fixed (after.py) | refitted in every draw')
    for (fit, c), (go, gr, Kr) in rows.items():
        print(f'  {fit}, camera {c}: {ci(go)} | {ci(gr)}   (spread of the refitted constants, 2.5-97.5%: ' + ', '.join(f'{s} {np.percentile(Kr[s][1:], 2.5):+.3f}..{np.percentile(Kr[s][1:], 97.5):+.3f}' for s in D.SEVEN) + ')')
    go, gr, _ = rows['fitted on whole photos', 'K']
    ho = (-go[0], -np.percentile(go[1:], 97.5), -np.percentile(go[1:], 2.5)); hr = (-gr[0], -np.percentile(gr[1:], 97.5), -np.percentile(gr[1:], 2.5))
    print(f'\nPRINTED (S8, N627): 17.6% [13.0, 22.7]\n  original logic, as harm: {D.t(ho)}\n  refitted in every draw, as harm: {D.t(hr)}')
    print(f'  harm still shown (lower end > 0): original {ho[1] > 0}, refit {hr[1] > 0}; point value larger than the 6.7 of .0407: {hr[0] > 6.7}')
    print(f'  share of draws where the refitted harm is not larger than 6.7 (point value of .0407 on whole photos): {100*np.mean(-gr[1:] <= 6.7):.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
