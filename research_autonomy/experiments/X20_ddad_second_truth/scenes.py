"""X20: turn the set's own tables into SCENES.json for choose.py. Written after the freeze; a change of format only.

python -I scenes.py FOLDER OUT.json       FOLDER holds ddad.json and, for each validation scene, its scene_*.json and calibration/*.json
Format of the makers (DGP): quaternions w, x, y, z; a camera's pose and mount take points of the camera to the world and to the car.
"""
import glob
import json
import os
import sys

import numpy as np

CAMERAS = ('CAMERA_01', 'CAMERA_05', 'CAMERA_06', 'CAMERA_09')


def pose(p):
    q, t = p['rotation'], p['translation']
    w, x, y, z = (float(q.get(k, 0.)) for k in ('qw', 'qx', 'qy', 'qz'))
    n = (w * w + x * x + y * y + z * z) ** .5
    assert abs(n - 1) < .01, n
    w, x, y, z = w / n, x / n, y / n, z / n
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return dict(place=[float(t.get(k, 0.)) for k in 'xyz'], turn=R)


def seconds(t):
    """'2019-04-30T19:27:49.100Z' as seconds of its day; scenes last 5 or 10 seconds."""
    h, m, x = t.split('T')[1].rstrip('Z').split(':')
    return int(h) * 3600 + int(m) * 60 + float(x)


def main(argc: int, *argv: str) -> int:
    root, out = argv[1], []
    splits = json.load(open(f'{root}/ddad.json'))['scene_splits']
    for file in splits['1']['filenames']:                 # 0 training, 1 validation
        name = os.path.dirname(file)
        s = json.load(open(f'{root}/{file}'))
        data = {d['key']: d for d in s['data']}
        cams = {c: dict(frames=[]) for c in CAMERAS}
        for sample in s['samples']:
            cal = json.load(open(f"{root}/{name}/calibration/{sample['calibration_key']}.json"))
            for k in sample['datum_keys']:
                d = data[k]
                c = d['id']['name']
                if c not in cams:
                    continue
                i = cal['names'].index(c)
                K = cal['intrinsics'][i]
                K = [[K['fx'], K.get('skew', 0.), K['cx']], [0, K['fy'], K['cy']], [0, 0, 1]]
                assert cams[c].setdefault('K', K) == K, 'lens changes within a scene'
                m = pose(cal['extrinsics'][i])
                assert np.allclose(cams[c].setdefault('mount', m)['turn'], m['turn'], atol=1e-6) and np.allclose(cams[c]['mount']['place'], m['place'], atol=1e-6), 'mount changes within a scene'
                im = d['datum']['image']
                cams[c]['frames'].append(dict(file=im['filename'], stamp=seconds(d['id']['timestamp']), **pose(im['pose'])))
        assert {len(c['frames']) for c in cams.values()} == {len(s['samples'])}, name
        for c in cams.values():
            assert [f['stamp'] for f in c['frames']] == sorted(f['stamp'] for f in c['frames']), 'frames out of order'
        out.append(dict(name=name, cameras=cams))
    json.dump(out, open(argv[2], 'w'))
    print(len(out), 'scenes', sum(len(s['cameras']['CAMERA_01']['frames']) for s in out), 'time steps')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
