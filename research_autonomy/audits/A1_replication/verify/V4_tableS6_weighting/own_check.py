"""V4 verifier: MoGe-2 (with normals) mean signed error on the 40 KITTI photos of Table S6, photos equal vs drives equal.
Reads raw stored per-photo errors directly (published npz + E020 records + cohort manifest); does not import the source or diagnostician code."""
import json
import os
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
    z = np.load(f'{R}/research_autonomy/results/dimed_errors/errors_44runs.npz')
    ds, fn, pl = z['ds'].astype(str), z['fn'].astype(str), z['pl'].astype(str); runs = list(z['runs'].astype(str))
    man = json.load(open(f'{R}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']['kitti']['entries']
    src = {f'kitti_{e["index"]:03d}': (e['source'], e['scene']) for e in man}
    rec = [json.loads(l) for l in open(f'{R}/research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl')]
    rec = [r for r in rec if r['domain'] == 'kitti']
    idx = {f: i for i, f in enumerate(fn) if ds[i] == 'KITTI'}
    rows = []
    for r in rec:
        f, sc = src[r['sample_id']]
        if f not in idx: print('not in published:', f); continue
        i = idx[f]; assert pl[i] == sc, (pl[i], sc)
        rows.append(dict(f=f, drive=sc, pU=z['E'][i, runs.index('moge2_vitl_normal')], pK=z['E'][i, runs.index('moge2_vitl_normal_withK')], oU=r['full_U']['log_scale'], oK=r['full_K']['log_scale']))
    print(len(rows), 'photos;', len({x['drive'] for x in rows}), 'drives; E020 kitti records', len(rec))
    # also require that the other four paired models have records (as the source does) - check count only
    out = {}
    for col in ('pU', 'oU', 'pK', 'oK'):
        v = np.array([x[col] for x in rows]); d = np.array([x['drive'] for x in rows])
        photos = v.mean(); drives = np.mean([v[d == u].mean() for u in np.unique(d)])
        out[col] = dict(photos_equal=float(photos), drives_equal=float(drives)); print(f'{col}: photos equal {photos:+.4f}, drives equal {drives:+.4f}')
    for w in ('photos_equal', 'drives_equal'):
        print(w, 'cut minus uncut: unknown', f"{out['pU'][w]-out['oU'][w]:+.4f}", 'true', f"{out['pK'][w]-out['oK'][w]:+.4f}")
    json.dump(out, open('own_check.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
