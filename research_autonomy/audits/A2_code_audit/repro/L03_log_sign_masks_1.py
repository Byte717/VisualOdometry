"""L03_log_sign_masks candidate 1: S8 'The camera of HAMMER' (PAPER_DRAFT.md:651, N558, N566) and the 5.5 sub-bullet
(PAPER_DRAFT.md:297) say ALL published true-camera runs (23) come out too far on HAMMER, smallest +.104.
code/x16/same_photos.py:43 and code/x16/beside_constant.py:35 pick the true-camera runs by the suffix '_withK'.
The project's own list of true-camera runs (code/x4_constant.py:20 HAD_CAMERA; LINES_RESULT.md 'folder trap';
paper_numbers.py:79-80, the 'four more models that we have only with the true camera' of paper 3.2) adds two runs
without the suffix: metric3d_v2 and metricanything_depthmap.
(a) ORIGINAL: the exact source lines of same_photos.py:43 and beside_constant.py:35 are pulled out of the files and
    executed on the same inputs (e28_without_diode.read_public(), as in same_photos.main). No random draws are involved.
(b) FIXED: the same expression with the two HAD_CAMERA runs added.
Read-only."""
import inspect
import io
import os
import sys
import contextlib

import numpy as np

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def line_of(module, start):
    src = inspect.getsource(module.main).splitlines(); hit = [l.strip() for l in src if l.strip().startswith(start)]; assert len(hit) == 1, (start, hit); return hit[0]


def main(argc: int, *argv: str) -> int:
    sys.path[:0] = [f'{RA}/code/x16', f'{RA}/code/x12', f'{RA}/code']
    import same_photos as P
    import beside_constant as B
    os.chdir(P.ROOT); E, ds, pl, own, n_drop = P.D.read_public()
    print(f'read_public: {len(E)} runs, {len(ds)} photos, {n_drop} dropped as not finite; HAMMER {int((ds == "HAMMER").sum())} photos, {len(np.unique(pl[ds == "HAMMER"]))} places')

    print('\n(a) ORIGINAL logic, the source line of same_photos.py executed as is:')
    L43 = line_of(P, "h = {r: E[r][ds == 'HAMMER']"); print(f'   [{L43[:90]} ...]')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(L43, {'np': np, 'E': E, 'ds': ds, 'pl': pl})
    got = buf.getvalue().strip(); print('   ' + got)
    stored = [l.strip() for l in open(f'{RA}/experiments/X16_benchmark_cutouts/same_photos.out.txt') if l.startswith('HAMMER, published runs')][0]
    print(f'   equals stored same_photos.out.txt line (N558): {got == stored}')
    L35 = line_of(B, "w = sorted(x for x in E if x.endswith('_withK'))")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(L35, {'E': E})
    got = buf.getvalue().strip(); print('   beside_constant.py (e): ' + got)
    stored = [l.strip() for l in open(f'{RA}/experiments/X16_benchmark_cutouts/beside_constant.out.txt') if l.startswith('(e)')][0]
    print(f'   equals stored beside_constant.out.txt part (e) (N566): {got == stored}')

    print('\n(b) FIXED: true-camera runs = suffix _withK plus the project\'s HAD_CAMERA list')
    try:
        import x4_constant; had = set(x4_constant.HAD_CAMERA); print(f'   HAD_CAMERA imported from code/x4_constant.py: {sorted(had)}')
    except Exception as ex:
        had = {'metric3d_v2', 'metricanything_depthmap'}; print(f'   (import of x4_constant failed: {ex!r}; literal copy of line 20) {sorted(had)}')
    k = ds == 'HAMMER'; u = np.unique(pl[k])
    sgn = lambda r: float(np.nanmean([np.nanmean(E[r][k][pl[k] == v]) for v in u]))      # same expression as line 43
    h = {r: sgn(r) for r in E if r.endswith('_withK') or r in had}
    v = np.array(list(h.values()))
    print(f'   HAMMER, published runs with the true camera: {len(h)}, too far on average {int((v > 0).sum())}; mean signed error, places equal, smallest {v.min():+.3f} ({min(h, key=h.get)}), middle {np.median(v):+.3f}')
    print('   too near: ' + ', '.join(f'{r} {x:+.3f}' for r, x in h.items() if x <= 0))
    print('   the two runs without suffix: ' + ', '.join(f'{r} {h[r]:+.3f}' for r in sorted(had)))
    print('   all true-camera runs, ascending: ' + ', '.join(f'{r} {x:+.3f}' for r, x in sorted(h.items(), key=lambda a: a[1])))

    print('\n(c) metricanything_depthmap, mean signed error per set, places equal (pl as in read_public, NYUv2/DDAD blocks)')
    print('   ' + '; '.join(f'{s} {float(np.mean([E["metricanything_depthmap"][(ds == s) & (pl == v)].mean() for v in np.unique(pl[ds == s])])):+.3f}' for s in P.D.SEVEN))
    print('   same with own (the dataset place labels): ' + '; '.join(f'{s} {float(np.mean([E["metricanything_depthmap"][(ds == s) & (own == v)].mean() for v in np.unique(own[ds == s])])):+.3f}' for s in P.D.SEVEN))
    print('\n(d) which runs the paper counts as true-camera elsewhere')
    import paper_numbers as pn
    src = inspect.getsource(pn); a = "m not in ('metric3d_v2', 'metricanything_depthmap')" in src
    print(f'   paper_numbers.py treats both as always-K (line 80): {a}')
    sd = inspect.getsource(P.D); b = "'metricanything_depthmap']" in sd and "X=['metric3d_v2']" in sd
    print(f'   e28_without_diode.py LK (line 107) has metricanything_depthmap in the MoGe line and metric3d_v2 as line X: {b}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
