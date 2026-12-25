"""Skeptic recheck of B08 (Table S6 last row: MoGe-2 mean signed error on KITTI).
Independent of same_photos.py and of the earlier repro: reads the npz, the cohort manifest (KITTI entries only)
and the E020 records (KITTI lines only) directly; never imports e28_without_diode or same_photos.
Prints, for cut (published, npz) and uncut (E020 full_*.log_scale), camera unknown and true camera:
photos-equal mean, drives-equal mean (drive = npz 'pl'), and drives-equal mean with drive taken from the
manifest 'scene' and from the file-name prefix as cross-checks. No ETH3D data is read."""
import json
import os
import sys
from collections import defaultdict

import numpy as np


def main(argc: int, *argv: str) -> int:
    ra = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../..'))
    repo = os.path.dirname(ra)
    z = np.load(f'{ra}/results/dimed_errors/errors_44runs.npz')
    ds = z['ds'].astype(str); fn = z['fn'].astype(str); pl = z['pl'].astype(str); runs = list(z['runs'].astype(str)); E = z['E']
    kit = np.flatnonzero(ds == 'KITTI')
    row = {fn[i]: i for i in kit}
    col = {c: runs.index(r) for c, r in (('U', 'moge2_vitl_normal'), ('K', 'moge2_vitl_normal_withK'))}
    man = json.load(open(f'{repo}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']['kitti']['entries']
    sid = {f'kitti_{e["index"]:03d}': (e['source'], e['scene']) for e in man}
    pair_models = ('moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2', 'moge2_vitb')
    have = {}
    for m in pair_models:
        d = {}
        with open(f'{repo}/research_reset/experiments/E020_camera_consistency/records_{m}.jsonl') as f:
            for line in f:
                r = json.loads(line)
                if r.get('domain') != 'kitti' and not r['sample_id'].startswith('kitti_'):
                    continue
                d[sid[r['sample_id']][0]] = r
        have[m] = d
    srcs = [s for s in have['moge2_vitl'] if s in row and all(s in have[m] for m in pair_models)]
    print(f'KITTI photos matched: {len(srcs)} (of {len(have["moge2_vitl"])} E020 KITTI records)')
    scene = {v[0]: v[1] for v in sid.values()}
    drv_npz = np.array([pl[row[s]] for s in srcs]); drv_man = np.array([scene[s] for s in srcs]); drv_fn = np.array([s.split('/')[0] for s in srcs])
    print(f'drives: npz pl {len(set(drv_npz))}, manifest scene {len(set(drv_man))}, file prefix {len(set(drv_fn))}; '
          f'agree npz=manifest {bool((drv_npz == drv_man).all())}, npz=prefix {bool((drv_npz == drv_fn).all())}')
    cnt = defaultdict(int)
    for d in drv_npz: cnt[d] += 1
    print('photos per drive (sorted):', sorted(cnt.values(), reverse=True))
    val = {}
    for c in 'UK':
        val['cut', c] = np.array([E[row[s], col[c]] for s in srcs])
        val['uncut', c] = np.array([have['moge2_vitl'][s][f'full_{c}']['log_scale'] for s in srcs])

    def drives_equal(x, g):
        # photos equal within a drive, drives equal: explicit loops, no shared helper
        acc = defaultdict(list)
        for xi, gi in zip(x, g): acc[gi].append(xi)
        return sum(sum(v) / len(v) for v in acc.values()) / len(acc)

    print('\ncolumns as Table S6: U cut | U uncut | K cut | K uncut')
    order = (('cut', 'U'), ('uncut', 'U'), ('cut', 'K'), ('uncut', 'K'))
    lines = {
        'photos equal (original line 27)': [val[k].mean() for k in order],
        'drives equal, drive = npz pl': [drives_equal(val[k], drv_npz) for k in order],
        'drives equal, drive = manifest scene': [drives_equal(val[k], drv_man) for k in order],
        'drives equal, drive = file prefix': [drives_equal(val[k], drv_fn) for k in order],
    }
    for name, v in lines.items():
        print(f'{name:40s} ' + ' | '.join(f'{x:+.3f}' for x in v) + '    full: ' + ' | '.join(f'{x:+.5f}' for x in v))
    for name, v in lines.items():
        print(f'{name:40s} gap cut-uncut U {v[0]-v[1]:+.3f}, K {v[2]-v[3]:+.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
