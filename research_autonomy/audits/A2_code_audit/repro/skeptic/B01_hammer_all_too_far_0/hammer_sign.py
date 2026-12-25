"""Skeptic re-check of B01 (A2 audit). Independent code; does not import any project module.
Computes, on HAMMER, the mean signed error e = ln(pred/true) of every published DIMED run, places (scenes) equal,
in two independent ways: (A) from the npz directly, (B) from the per-run unpacked jsonl (metric_scale = exp(-e)).
Then counts 'true-camera runs too far' with the original selection (name ends in _withK) and with the fix
(also metric3d_v2 and metricanything_depthmap, which DIMED runs with the true camera).
usage: python hammer_sign.py <errors_44runs.npz> <unpacked results/main folder>"""
import json
import math
import os
import statistics


def main(argc: int, *argv: str) -> int:
    import numpy as np
    npz, folder = argv[1], argv[2]
    z = np.load(npz)
    runs = [str(r) for r in z['runs']]; ds = z['ds'].astype(str); fn = z['fn'].astype(str); pl = z['pl'].astype(str); E = z['E']
    print('npz keys', sorted(z.files), 'shape', E.shape)
    h = ds == 'HAMMER'
    print('HAMMER photos', int(h.sum()), 'places in npz', sorted(set(pl[h])))
    ok_all = np.isfinite(E).all(1)
    print('HAMMER photos finite in all runs', int((h & ok_all).sum()))

    def place_mean_npz(j, rows):
        vals = {}
        for p, e in zip(pl[rows], E[rows, j]):
            if math.isfinite(e): vals.setdefault(p, []).append(float(e))
        per = {p: sum(v)/len(v) for p, v in vals.items()}
        return sum(per.values())/len(per), per

    A = {}; Aall = {}
    for j, r in enumerate(runs):
        A[r] = place_mean_npz(j, h & ok_all)       # like read_public: only photos finite in every run
        Aall[r] = place_mean_npz(j, h)             # each run's own finite photos

    # (B) from the unpacked jsonl, place = scene prefix of the file name
    B = {}
    for r in sorted(os.listdir(folder)):
        f = f'{folder}/{r}/HAMMER.jsonl'
        if not os.path.exists(f): continue
        vals = {}
        for line in open(f):
            x = json.loads(line); s = x['metric_scale']
            if s and s > 0: vals.setdefault(x['filename'].split('_')[0], []).append(-math.log(s))
        per = {p: sum(v)/len(v) for p, v in vals.items()}; B[r] = (sum(per.values())/len(per), per)
    assert set(B) == set(runs), (set(B) ^ set(runs))
    print('largest |A - B| over runs (own finite photos):', max(abs(A[r][0]-B[r][0]) for r in runs), '| A(all-finite) vs A(own):', max(abs(A[r][0]-Aall[r][0]) for r in runs))

    HAD = {'metric3d_v2', 'metricanything_depthmap'}
    sel_orig = sorted(r for r in runs if r.endswith('_withK'))
    sel_fix = sorted(r for r in runs if r.endswith('_withK') or r in HAD)
    for name, sel in (('original (_withK only)', sel_orig), ('fixed (_withK + HAD_CAMERA)', sel_fix)):
        for lab, M in (('A all-finite', A), ('B jsonl', B)):
            v = [M[r][0] for r in sel]
            print(f'{name} [{lab}]: runs {len(sel)}, too far {sum(x > 0 for x in v)}, smallest {min(v):+.3f} ({sel[v.index(min(v))]}), middle {statistics.median(v):+.3f}')
        only_k = [r for r in sel if (r[:-6] if r.endswith('_withK') else None) not in runs]
        print(f'   true-camera runs without an unknown-camera run: {len(only_k)} {only_k}')
    print('\nnon-suffixed true-camera runs, HAMMER per place (A all-finite):')
    for r in sorted(HAD):
        print(f'  {r}: places-equal {A[r][0]:+.3f}; photos-equal {float(np.nanmean(E[h & ok_all, runs.index(r)])):+.3f}; ' + ', '.join(f'{p} {v:+.3f}' for p, v in sorted(A[r][1].items())))
    print('\nall runs, HAMMER places-equal (A all-finite), sorted:')
    for r in sorted(runs, key=lambda r: A[r][0]): print(f'  {r:32s} {A[r][0]:+.3f}{"  K" if r in sel_fix else ""}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
