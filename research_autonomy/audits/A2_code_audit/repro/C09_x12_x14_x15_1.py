"""C09 candidate 1: S5 verdicts of code/x12/last_checks.py parts B and C rest on one seed of 10,000 place draws (D.SEED = 20261223).
(a) Original logic: run last_checks.part_b and part_c as they are (import, stdout captured), check that the output equals the stored
    last_checks_B.out.txt / last_checks_C.out.txt, and pick the lines that hold the printed numbers.
(b) The same bootstrap (same places, same counting, same multinomial draws per set as e28_without_diode.means) with the Monte Carlo
    error made small: seeds 20261223 .. 20261262 (40 x 10,000 = 400,000 draws) put together, as part A of the same script does
    for its own edge case. For every item: per-seed verdicts, pooled interval, and the share of draws on the far side of 0 with its
    standard error (the 2.5% end is above 0 exactly when fewer than 2.5% of the draws are <= 0).
Reads only results/dimed_errors/errors_44runs.npz (through e28_without_diode.read_public). Writes nothing.
usage: py.sh C09_x12_x14_x15_1.py"""
import contextlib
import io
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402
import last_checks as LC  # noqa: E402

SEEDS = list(range(20261223, 20261263))


def verdict(lo, hi): return 'above 0' if lo > 0 else 'below 0' if hi < 0 else 'holds 0'


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']; U = lambda m: E[m]
    five = lambda f: np.mean([f(m) for m in D.FIVE], 0); NO = lambda o: [s for s in D.SEVEN if s != o]
    print('(a) original logic, seed', D.SEED)
    for part, fn in (('B', LC.part_b), ('C', LC.part_c)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): fn(E, ds, pl, own)
        same = buf.getvalue() == open(f'{RA}/code/x12/last_checks_{part}.out.txt').read(); print(f'   last_checks part {part} rerun == stored last_checks_{part}.out.txt: {same}')
        for x in buf.getvalue().splitlines():
            if x.startswith(('average of five over MoGe-2, true camera', 'average of five over the largest Depth Pro 2', '   without KITTI:', '   without iBims-1:', '   without ETH3D:', '   moge2_vitb')): print('      '+x)
    D.SEED = SEEDS[0]
    sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)])
    groups = {   # (matrix, places, photos equal in a set?)
        'F': (np.stack([A(K(D.M2)), A(five(K)), A(five(U)), A(U(D.DPH))], 1), own, True),
        'P': (np.stack([A(U(D.M2)+D.CONST), A(U(D.DPH)), A(K(D.M2)), A(K('moge2_vitl_normal'))], 1), pl, False),
        'S': (np.stack([A(U(D.M2)), A(U('moge2_vitb')), A(K(D.M2)), A(K('moge2_vitb'))], 1), sc, False)}
    items = [  # (label, paper text, group, new, old, sets)
        ('average of five over MoGe-2, true camera, without NYUv2 (N515/N525)', 'S5/S2/S4: "not shown without ETH3D, iBims-1, DDAD or DIODE" (so shown without NYUv2)', 'F', 1, 0, NO('NYUv2')),
        ('average of five over the largest Depth Pro 2, camera unknown, without ETH3D (N517)', 'S5: "not shown without KITTI, iBims-1 or DIODE" (so shown without ETH3D)', 'F', 2, 3, NO('ETH3D')),
        ('largest Depth Pro 2 over MoGe-2 plus .0407, camera unknown, without KITTI', 'S5/5.5: "MetricAnything and the largest Depth Pro 2 always do, also over MoGe-2 plus the constant"', 'P', 1, 0, NO('KITTI')),
        ('MoGe-2 with normals over MoGe-2, true camera, without iBims-1', 'S5: true camera, one run ahead without KITTI and one without HAMMER (so none without iBims-1)', 'P', 3, 2, NO('iBims-1')),
        ('MoGe-2 ViT-B over MoGe-2, camera unknown, DIODE scenes as places (N526)', 'S5: "-10.3% [-21.3, .1] no longer clearly trail"; "five of 18 become four"', 'S', 1, 0, D.SEVEN),
        ('MoGe-2 ViT-B over MoGe-2, true camera, DIODE scenes as places', 'S5 comment: "-11.86 [-25.70, 0.02] ... from clearly behind to open"', 'S', 3, 2, D.SEVEN)]
    draws = {i: [] for i in range(len(items))}; per = {i: '' for i in range(len(items))}; point = {}
    for sd in SEEDS:
        D.SEED = sd; M = {k: D.means(X, ds, q, f) for k, (X, q, f) in groups.items()}
        for i, (_, _, k, new, old, S) in enumerate(items):
            m = D.mean(M[k], S); g = 100*(1-m[:, new]/m[:, old]); point[i] = g[0]; draws[i].append(g[1:]); lo, hi = np.percentile(g[1:], [2.5, 97.5]); per[i] += verdict(lo, hi)[0]
            if sd == SEEDS[0]: draws[i, 'stored'] = (g[0], lo, hi)
    D.SEED = SEEDS[0]
    print(f'\n(b) {len(SEEDS)} seeds x {D.DRAWS:,} draws = {len(SEEDS)*D.DRAWS:,} draws put together (a = above 0, h = holds 0, b = below 0; first letter = stored seed)')
    for i, (lab, txt, k, new, old, S) in enumerate(items):
        x = np.concatenate(draws[i]); lo, hi = np.percentile(x, [2.5, 97.5]); p0, l0, h0 = draws[i, 'stored']; n = len(x)
        f_lo, f_hi = np.mean(x <= 0), np.mean(x >= 0); se = lambda f: np.sqrt(f*(1-f)/n)
        print(f'{lab}\n   paper: {txt}\n   stored seed: {p0:.2f} [{l0:.2f}, {h0:.2f}] -> {verdict(l0, h0)}; verdicts by seed {per[i]} ({per[i].count(per[i][0])} of {len(SEEDS)} as stored)')
        print(f'   pooled: {p0:.2f} [{lo:.2f}, {hi:.2f}] -> {verdict(lo, hi)}; share of draws <= 0: {100*f_lo:.3f}% (s.e. {100*se(f_lo):.3f}); >= 0: {100*f_hi:.3f}% (s.e. {100*se(f_hi):.3f}); '
              f'(2.5% - share)/s.e.: low side {(.025-f_lo)/se(f_lo) if f_lo > 0 else float("inf"):+.1f}, high side {(.025-f_hi)/se(f_hi) if f_hi > 0 else float("inf"):+.1f}')
        print(f'   VERDICT {"CHANGES" if verdict(lo, hi) != verdict(l0, h0) else "same"}: stored {verdict(l0, h0)}, pooled {verdict(lo, hi)}')
    print(f'\n(c) the items within 2 s.e. of the 2.5% border again, 2,000,000 fresh draws (seed 424242; places of a set drawn uniformly with replacement,')
    print('    which is the multinomial(n, 1/n) of e28_without_diode.means, sampled faster); same counting as above')
    rng = np.random.default_rng(424242); B = 10000; far = [1, 4, 5]; out = {i: [] for i in far}
    pre = {k: {s: None for s in D.SEVEN} for k in groups}
    for k, (X, q, f) in groups.items():
        for s in D.SEVEN:
            sel = ds == s; _, j = np.unique(q[sel], return_inverse=True); n = j.max()+1; S = np.zeros((n, X.shape[1])); np.add.at(S, j, X[sel]); pre[k][s] = (n, S, np.bincount(j).astype(float), f)
    for _ in range(200):
        M = {}
        for k in ('F', 'S'):
            M[k] = {}
            for s in D.SEVEN:
                n, S, c, f = pre[k][s]; W = np.bincount((rng.integers(0, n, (B, n))+np.arange(B)[:, None]*n).ravel(), minlength=B*n).reshape(B, n).astype(float)
                M[k][s] = (W@S)/(W@c)[:, None] if f else W@(S/c[:, None])/n
        for i in far:
            _, _, k, new, old, S = items[i]; m = D.mean(M[k], S); out[i].append(100*(1-m[:, new]/m[:, old]))
    for i in far:
        x = np.concatenate(out[i]); lo, hi = np.percentile(x, [2.5, 97.5]); f = np.mean(x <= 0) if draws[i, 'stored'][0] > 0 else np.mean(x >= 0); se = np.sqrt(f*(1-f)/len(x))
        print(f'   {items[i][0]}: {draws[i, "stored"][0]:.2f} [{lo:.3f}, {hi:.3f}] -> {verdict(lo, hi)}; share of draws on the far side of 0 {100*f:.4f}% (s.e. {100*se:.4f}), {(f-.025)/se:+.1f} s.e. from the 2.5% border')
    print(f'\ndone in {time.time()-t0:.0f} s'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
