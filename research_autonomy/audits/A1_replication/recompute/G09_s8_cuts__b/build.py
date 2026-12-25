"""Build the per-photo table of the 191 photos (S8, Table S6) from raw records.

Inputs (raw, per photo):
  research_autonomy/results/dimed_errors/errors_44runs.npz      published e per photo (runs of [1])
  research_reset/experiments/E020_camera_consistency/records_*.jsonl   our older uncut runs
  DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json  sample_id -> source file
Output: photos.npz in this folder.
"""
import json
import os
import sys

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
OUT = os.path.dirname(os.path.abspath(__file__))

PUB = {  # model -> (unknown camera run, true camera run) in the npz
    'moge2n': ('moge2_vitl_normal', 'moge2_vitl_normal_withK'),
    'moge2plain': ('moge2', 'moge2_withK'),
    'ma': ('metricanything_pointmap', 'metricanything_pointmap_withK'),
    'fg': ('foundationgeo', 'foundationgeo_withK'),
    'uni': ('unidepth_v2', 'unidepth_v2_withK'),
}
OURS = {'moge2n': 'moge2_vitl', 'ma': 'metricanything', 'fg': 'foundationgeo', 'uni': 'unidepthv2'}
SETNAME = {'nyu': 'NYUv2', 'kitti': 'KITTI', 'eth3d': 'ETH3D', 'diode_indoor': 'DIODE', 'diode_outdoor': 'DIODE'}


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{ROOT}/research_autonomy/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
    idx = {(str(d), str(f)): i for i, (d, f) in enumerate(zip(ds, fn))}
    coh = json.load(open(f'{ROOT}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))
    src = {}
    for dom, v in coh['domains'].items():
        for e in v['entries']:
            src[f'{dom}_{e["index"]:03d}'] = (e['source'], e['scene'])
    recs = {}
    for k, name in OURS.items():
        recs[k] = {}
        for line in open(f'{ROOT}/research_reset/experiments/E020_camera_consistency/records_{name}.jsonl'):
            r = json.loads(line)
            recs[k][r['sample_id']] = r
    ids = list(recs['moge2n'].keys())
    for k in recs:
        assert set(recs[k]) == set(ids), k
    rows = []
    for sid in ids:
        r0 = recs['moge2n'][sid]
        dom = r0['domain']
        s, scene = src[sid]
        assert scene == r0['scene'], (sid, scene, r0['scene'])
        S = SETNAME[dom]
        i = idx.get((S, s))
        if i is None:
            print('not in published runs:', sid, S, s)
            continue
        if S == 'NYUv2':
            place = 'block%04d' % (int(s) // 8)
            assert place == scene
        else:
            place = str(pl[i])
        row = {'sid': sid, 'set': S, 'place': place, 'fn': s}
        for k, (u, kk) in PUB.items():
            row[f'pub_{k}_U'] = float(E[i, runs.index(u)])
            row[f'pub_{k}_K'] = float(E[i, runs.index(kk)])
        for k in OURS:
            r = recs[k][sid]
            row[f'own_{k}_U'] = float(r['full_U']['log_scale'])
            row[f'own_{k}_K'] = float(r['full_K']['log_scale'])
            row[f'own_{k}_nU'] = r['full_U']['n_scored']
            row[f'own_{k}_nK'] = r['full_K']['n_scored']
        rows.append(row)
    keys = list(rows[0].keys())
    np.savez(f'{OUT}/photos.npz', **{k: np.array([r[k] for r in rows]) for k in keys})
    import collections
    print('photos', len(rows), collections.Counter(r['set'] for r in rows))
    for S in ['NYUv2', 'KITTI', 'ETH3D', 'DIODE']:
        print(S, 'places', len(set(r['place'] for r in rows if r['set'] == S)))
    for k in keys:
        if k.startswith(('pub', 'own')):
            v = np.array([r[k] for r in rows], float)
            print(k, 'nan', int(np.isnan(v).sum()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
