"""KITTI protocol gap: the same MoGe-2 ViT-L, two in-house pipelines.

Compares research_reset E020 records (40 KITTI frames, 28 drives) with the
stored DIMED per-photo errors (652 KITTI frames), paired by drive, with the
camera unknown (U) and the true camera (K). Read-only; CPU; stored files only.
Written 2026-12-24 for reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md.

Run from the repository root:
    ~/.venvs/orin/bin/python -I reasonedIdeas/other_directions_checks/kitti_gap_recount.py
"""
import json

import numpy as np

E020 = 'research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl'
DIMED = 'research_autonomy/results/dimed_errors/errors_44runs.npz'


def main(argc: int, *argv: str) -> int:
    z = np.load(DIMED)
    runs = list(z['runs'])
    i_u, i_k = runs.index('moge2'), runs.index('moge2_withK')
    with open(E020) as fh:
        recs = [json.loads(line) for line in fh]
    kit = [r for r in recs if r['domain'] == 'kitti']
    u = np.array([r['full_U']['log_scale'] for r in kit])
    k = np.array([r['full_K']['log_scale'] for r in kit])
    drives = sorted({r['scene'] for r in kit})
    print(f'E020: {len(kit)} frames, {len(drives)} drives; mean U {u.mean():+.3f}, K {k.mean():+.3f}')
    m = (z['ds'] == 'KITTI') & np.isin(z['pl'], drives)
    print(f'DIMED, same drives: {m.sum()} frames; mean U {z["E"][m, i_u].mean():+.3f}, '
          f'K {z["E"][m, i_k].mean():+.3f}')
    rows = []
    for d in drives:
        e = [(r['full_U']['log_scale'], r['full_K']['log_scale']) for r in kit if r['scene'] == d]
        mm = (z['ds'] == 'KITTI') & (z['pl'] == d)
        if mm.sum():
            rows.append((np.mean([a for a, _ in e]), np.mean([b for _, b in e]),
                         z['E'][mm, i_u].mean(), z['E'][mm, i_k].mean()))
    rows = np.array(rows)
    print(f'drive-paired ({len(rows)} drives): gap E020 - DIMED, U {np.mean(rows[:, 0] - rows[:, 2]):+.3f}, '
          f'K {np.mean(rows[:, 1] - rows[:, 3]):+.3f}')
    print('Note: E020 log_scale and DIMED E may use different scoring rules '
          '(ln of medians vs median of ln); that is one of the suspects, not a settled cause.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
