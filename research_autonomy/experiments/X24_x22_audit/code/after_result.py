"""X24, after the result (RESULT.md): Uni models' mean d by set and camera, KITTI mean |e| with K, and the one HAMMER photo over .02.
usage (from the X24 folder): python code/after_result.py > after_result.out.txt"""
import json
import sys

import numpy as np

sys.path.insert(0, 'code')
import compare as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    J = json.load(open('sample.json')); mine, _ = C.load_mine('records'); x = C.load_x22('../../results/x22/records.jsonl.gz', J['photos'], J['gate'])
    print('After the result (labelled as such; not part of the frozen marks).')
    print('1. Uni models, K against U, per set: mean d = e_mine - e_X22 (the half-pixel principal point enters only with K)')
    for mo in ('unik3d', 'unidepth_v2', 'moge2'):
        for s in ('KITTI', 'HAMMER', 'DDAD', 'iBims-1'):
            for c in ('U', 'K'):
                d = [mine[k]['e']-x[k]['e'] for p in J['photos'] if p['set'] == s for k in [(s, p['id'], 'W', mo, c)]]
                print(f'   {mo:12s} {s:7s} {c}: mean d {np.mean(d):+.5f}  middle |d| {np.median(np.abs(d)):.5f}  n {len(d)}')
    print('2. Effect on the KITTI sample mean |e|, UniK3D-L and UniDepthV2-L with the true camera:')
    for mo in ('unik3d', 'unidepth_v2'):
        a = np.array([[abs(mine[k]['e']), abs(x[k]['e']), mine[k]['e']] for p in J['photos'] if p['set'] == 'KITTI' for k in [('KITTI', p['id'], 'W', mo, 'K')]])
        print(f'   {mo:12s} mean |e| mine {a[:, 0].mean():.4f}  X22 {a[:, 1].mean():.4f}  difference {a[:, 0].mean()-a[:, 1].mean():+.4f} ({(a[:, 0].mean()/a[:, 1].mean()-1)*100:+.1f}% of X22); mean e mine {a[:, 2].mean():+.4f}')
    print('3. The one HAMMER photo over .02 (scene5_traj1_naked_1/000240), every model and camera, d:')
    pid = 'scene5_traj1_naked_1/000240'
    for mo in C.MODELS:
        print('   ', mo, ' '.join(f'{c} {mine[("HAMMER", pid, "W", mo, c)]["e"]-x[("HAMMER", pid, "W", mo, c)]["e"]:+.5f}' for c in C.CAMS))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
