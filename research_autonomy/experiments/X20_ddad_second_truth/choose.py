"""X20: which scenes and photos are measured (rules: SPEC.md, section 3). Looks at names and the pose file only.

python choose.py SCENES.json IDS.txt HOW_MANY CLIPS OUT.json
SCENES.json: the validation scenes in the order of the set's own list:
  [{"name", "cameras": {camera: {"K", "mount": {"place", "turn"}, "frames": [{"file", "place", "turn"}]}}}]
IDS.txt: the photos of Table 4, one id per line (val/<time step>/<camera>).
"""
import json
import os
import sys

import numpy as np

from motion import pick
from run import number


def camera_places(scenes):
    """Does the pose file hold camera places? Two cameras at one time step: apart by their mounts, or equal."""
    e = {'camera': [], 'car': []}
    for s in scenes:
        c = s['cameras']
        a, b = c['CAMERA_01'], c['CAMERA_09']
        want = np.linalg.norm(np.subtract(a['mount']['place'], b['mount']['place']))
        for f, g in zip(a['frames'][::10], b['frames'][::10]):
            got = np.linalg.norm(np.subtract(f['place'], g['place']))
            e['camera'].append(abs(got - want))
            e['car'].append(got)
    m = {k: float(np.median(v)) for k, v in e.items()}
    assert min(m.values()) < .05 and abs(m['camera'] - m['car']) > .2, ('cannot tell', m)
    return min(m, key=m.get), m


def to_camera(s):
    for c in s['cameras'].values():
        p, R = np.array(c['mount']['place']), np.array(c['mount']['turn'])
        for f in c['frames']:
            T = np.array(f['turn'])
            f['place'], f['turn'] = (np.array(f['place']) + T @ p).tolist(), (T @ R).tolist()


def main(argc: int, *argv: str) -> int:
    scenes, ids, many, clips, out = json.load(open(argv[1])), open(argv[2]).read().split(), int(argv[3]), argv[4], argv[5]
    kind, how = camera_places(scenes)
    if kind == 'car':
        for s in scenes:
            to_camera(s)
    n = [len(s['cameras']['CAMERA_01']['frames']) for s in scenes]
    assert sum(n) == 3950 and len(scenes) == 50, (sum(n), len(scenes))
    first = np.cumsum([0] + n)
    photos = {s['name']: [] for s in scenes}
    for i in ids:
        _, t, cam = i.split('/')
        k = int(np.searchsorted(first, int(t), side='right')) - 1
        photos[scenes[k]['name']].append(dict(id=i, camera=cam, frame=int(t) - int(first[k])))
    picked, passed = [], []
    for s in sorted(scenes, key=lambda s: number('X20 scene ' + s['name'])):
        can = 0
        for p in photos[s['name']]:
            place = np.array([f['place'] for f in s['cameras'][p['camera']]['frames']])
            can += bool(pick(np.linalg.norm(place - place[p['frame']], axis=1), np.sign(np.arange(len(place)) - p['frame'])))
        (picked if can >= 5 else passed).append(s['name'])
        if len(picked) == many:
            break
    files = []
    for s in scenes:
        if s['name'] in picked:
            ph = sorted(photos[s['name']], key=lambda p: number('X20 photo ' + p['id']))[:20]
            os.makedirs(f"{clips}/{s['name']}", exist_ok=True)
            json.dump(dict(cameras=s['cameras'], photos=ph), open(f"{clips}/{s['name']}/clip.json", 'w'))
            for p in ph:
                fr = s['cameras'][p['camera']]['frames']
                place = np.array([f['place'] for f in fr])
                use = pick(np.linalg.norm(place - place[p['frame']], axis=1), np.sign(np.arange(len(fr)) - p['frame']))
                files += [f"{s['name']}/{fr[k]['file']}" for k in [p['frame']] + [k for k, _ in use]]
    o = dict(pose_file_holds=kind, check=how, scenes=picked, passed_over=passed, lengths=dict(zip([s['name'] for s in scenes], n)), files=sorted(set(files)),
             photos=[p['id'] for name in picked for p in json.load(open(f'{clips}/{name}/clip.json'))['photos']])
    json.dump(o, open(out, 'w'), indent=1)
    print(kind, how, 'scenes', picked, 'passed over', passed, 'photos', len(o['photos']), 'files', len(o['files']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
