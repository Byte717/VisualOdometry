"""A2 audit, lens L05_index_names, candidate 1.
same_photos.py:43 (and beside_constant.py:35) pick the published true-camera runs by the suffix '_withK'. Two published runs got the
true camera without that suffix (code/x4_constant.py HAD_CAMERA; LINES_RESULT.md 'folder trap'; paper_numbers.py:79-80, which the paper's
section 3.2 'four more models that we have only with the true camera' rests on). This script
 (a) runs the ORIGINAL same_photos.main and beside_constant.main on the stored data, takes their HAMMER / (e) lines, and checks them against
     the stored .out.txt files (N558, N566);
 (b) recomputes line 43 with exactly the same expression, but with the true-camera runs chosen as '_withK' OR in x4_constant.HAD_CAMERA.
Read-only; no draws are involved in these lines (place means only). usage: python L05_index_names_1.py"""
import contextlib
import io
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path[:0] = [f'{RA}/code/x16', f'{RA}/code/x12', f'{RA}/code']


def run_main(mod):
    buf = io.StringIO(); here = os.getcwd()
    with contextlib.redirect_stdout(buf): rc = mod.main(1, mod.__file__)
    os.chdir(here); return rc, buf.getvalue()


def main(argc: int, *argv: str) -> int:
    import same_photos as P
    import beside_constant as B
    import x4_constant as X
    D = P.D
    # (a) original logic, the original programs
    rc, out = run_main(P); ham = [l for l in out.splitlines() if l.startswith('HAMMER, published runs with the true camera')]
    stored = [l for l in open(f'{RA}/experiments/X16_benchmark_cutouts/same_photos.out.txt').read().splitlines() if l.startswith('HAMMER, published runs with the true camera')]
    print(f'(a) same_photos.main exit {rc}\n    rerun : {ham[0]}\n    stored: {stored[0]}\n    equal : {ham == stored}')
    rc, out = run_main(B); e = [l for l in out.splitlines() if l.startswith('(e)')]
    stored = [l for l in open(f'{RA}/experiments/X16_benchmark_cutouts/beside_constant.out.txt').read().splitlines() if l.startswith('(e)')]
    print(f'(a) beside_constant.main exit {rc}\n    rerun : {e[0]}\n    stored: {stored[0]}\n    equal : {e == stored}')
    # (a') the same line-43 expression, copied verbatim, on D.read_public(), to have it beside the fix
    E, ds, pl, own, _ = D.read_public()
    def line43(pick):
        h = {r: E[r][ds == 'HAMMER'] for r in E if pick(r)}
        return {r: np.nanmean([np.nanmean(v[pl[ds == 'HAMMER'] == u]) for u in np.unique(pl[ds == 'HAMMER'])]) for r, v in h.items()}
    say = lambda h: f'{len(h)}, too far on average {sum(v > 0 for v in h.values())}; mean signed error, places equal, smallest {min(h.values()):+.3f}, middle {np.median(list(h.values())):+.3f}'
    orig = line43(lambda r: r.endswith('_withK')); fixed = line43(lambda r: r.endswith('_withK') or r in X.HAD_CAMERA)
    print(f'\n(a\') line 43, suffix only (original)          : {say(orig)}')
    print(f'(b)  line 43, suffix or x4_constant.HAD_CAMERA: {say(fixed)}')
    print(f'     runs added: {sorted(set(fixed) - set(orig))}; too near among all true-camera runs: {[(r, round(float(v), 3)) for r, v in fixed.items() if v <= 0]}')
    print(f'     smallest of the 23 suffixed runs: {min(orig, key=orig.get)} {orig[min(orig, key=orig.get)]:+.3f}')
    k = ds == 'HAMMER'
    for r in sorted(X.HAD_CAMERA):
        print(f'     {r}: per HAMMER place ' + ', '.join(f'{u} {np.mean(E[r][k][pl[k] == u]):+.3f} ({(pl[k] == u).sum()})' for u in np.unique(pl[k])) + f'; places equal {fixed[r]:+.3f}')
    w = sorted(x for x in E if x.endswith('_withK')); wf = sorted(x for x in E if x.endswith('_withK') or x in X.HAD_CAMERA)
    only = [x for x in wf if (x[:-6] if x.endswith('_withK') else None) not in E]
    print(f'\n(b)  beside_constant (e) with the fix: published runs with the true camera: {len(wf)} (original {len(w)}); of these without a run for unknown camera: {only}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
