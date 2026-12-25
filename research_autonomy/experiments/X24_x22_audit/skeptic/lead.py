"""Skeptic: how far does X24's half-pixel convention move X22's leads, counted as X22 counts them (code/x22/judge.py table(),
code/x12/e28_without_diode.py gain(): 100 x (1 - set-equal mean of A_model / set-equal mean of A_MoGe-2), A = place-equal mean |e| of a set).
X22's whole-photo errors are shifted by X24's mean d (e_X24 - e_X22) of the sampled photos, per set, Uni models, camera K. No model is run.
Also: how unusual is the HAMMER photo's spread for UniK3D-L. usage: python skeptic/lead.py (from the X24 folder)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X24 = os.path.dirname(HERE)
RA = os.path.dirname(os.path.dirname(X24))
sys.path[:0] = [os.path.join(RA, 'code', 'x22'), os.path.join(RA, 'code', 'x12')]
import judge as J  # noqa: E402
import e28_without_diode as D  # noqa: E402


def main(argc: int, *argv: str) -> int:
    P, ds, pl, scene, lost = D.read_public(); fn = np.load(os.path.join(RA, 'results', 'dimed_errors', 'errors_44runs.npz'))['fn'].astype(str)
    R = J.load(os.path.join(RA, 'results', 'x22'), ds, fn)
    old = {(m, c): P[m + J.KEY[c]] for m in J.FIVE for c in 'UK'}
    new = {q: np.array([old[q][j] if s == 'DIODE' else R[q[0], s, i, 'W', q[1]]['e'] for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))], float) for q in old}
    # X24 minus X22 per set (W, sampled photos), from the records
    mine = {}
    for mo in ('unik3d', 'unidepth_v2'):
        for line in open(os.path.join(X24, 'records', f'x24_{mo}.jsonl')):
            r = json.loads(line)
            if 'run' not in r and r['frame'] == 'W' and r['cam'] == 'K':
                mine[(mo, r['set'], r['id'])] = r['e']
    shift = {}
    for (mo, s, i), e in mine.items():
        shift.setdefault((mo, s), []).append(e - R[mo, s, i, 'W', 'K']['e'])
    shift = {k: float(np.mean(v)) for k, v in shift.items()}
    print('mean d per set (X24 - X22, W, K):', {f'{k[0]} {k[1]}': round(v, 5) for k, v in sorted(shift.items())})
    variants = {'X22 as run': new}
    a = {q: v.copy() for q, v in new.items()}; a['unik3d', 'K'][ds == 'KITTI'] += shift['unik3d', 'KITTI']; variants['UniK3D-L K on KITTI shifted'] = a
    b = {q: v.copy() for q, v in a.items()}; b['unidepth_v2', 'K'][ds == 'KITTI'] += shift['unidepth_v2', 'KITTI']; variants['both Uni K on KITTI shifted'] = b
    c = {q: v.copy() for q, v in new.items()}
    for (mo, s), x in shift.items():
        c[mo, 'K'][ds == s] += x
    variants['both Uni K, every set shifted by its own mean d'] = c
    SEVEN, SIX = D.SEVEN, J.SIX; NOH = [s for s in SEVEN if s != 'HAMMER']
    for name, sets in (('seven sets', SEVEN), ('six sets (no DIODE)', SIX), ('seven without HAMMER', NOH)):
        print(f'\n{name}')
        base = None
        for vn, v in variants.items():
            T, M = J.table(v, ds, pl, sets)
            m = D.mean(M, sets)[0]
            row = {k: T[k] for k in (('K', 'unik3d'), ('K+', 'unik3d'), ('K', 'unidepth_v2'), ('K+', 'unidepth_v2'))}
            if base is None:
                base = row; print(f'  set-equal mean |e|: MoGe-2 K {m[5]:.5f}, UniK3D-L K {m[8]:.5f}, UniDepthV2-L K {m[9]:.5f}, MoGe-2 K + constant {m[11]:.5f}')
            print(f'  {vn:48s} ' + '  '.join(f'{k[0]} {k[1]}: {D.t(q, 2)} (point {q[0] - base[k][0]:+.2f}, low {q[1] - base[k][1]:+.2f}, high {q[2] - base[k][2]:+.2f})' for k, q in row.items()))
    # HAMMER photo spread
    iq = []
    for k, r in R.items():
        if k[0] == 'unik3d' and k[1] == 'HAMMER' and k[3] == 'W' and r.get('q'):
            iq.append((r['q'][2] - r['q'][1], k[2], k[4]))
    x = np.array([v[0] for v in iq]); t = [v for v in iq if v[1] == 'scene5_traj1_naked_1/000240']
    print(f'\nUniK3D-L, HAMMER W, X22: interquartile range of ln(pred/truth) over {len(x)} maps: median {np.median(x):.3f}, 10% {np.quantile(x, .1):.3f}, 90% {np.quantile(x, .9):.3f}; the photo: ' + ', '.join(f'{c} {v:.3f} (rank {np.mean(x < v):.2f})' for v, _, c in t))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
