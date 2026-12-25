"""X20, last pilot: scenes and photos (rules: SPEC2.md, section 2). Looks at names, times and the pose file only.

python choose2.py SCENES.json IDS.txt scene_drives.json CLIPS OUT.json      next to motion.py and run.py of the first pilot
"""
import json
import os
import sys

import numpy as np

from motion import pick
from run import number

FIRST = '000178 000156 000152 000184 000165 000151 000190 000187'.split()


def near(s, p):
    fr = s['cameras'][p['camera']]['frames']
    place = np.array([f['place'] for f in fr])
    return pick(np.linalg.norm(place - place[p['frame']], axis=1), np.sign(np.arange(len(fr)) - p['frame']))


def main(argc: int, *argv: str) -> int:
    scenes, ids = json.load(open(argv[1])), open(argv[2]).read().split()
    group = {r['scene']: r['drive_group'] for r in json.load(open(argv[3]))['scenes']}
    clips, out = argv[4], argv[5]
    first = np.cumsum([0] + [len(s['cameras']['CAMERA_01']['frames']) for s in scenes])
    assert first[-1] == 3950 and len(scenes) == 50
    photos = {s['name']: [] for s in scenes}
    for i in ids:
        _, t, cam = i.split('/')
        k = int(np.searchsorted(first, int(t), side='right')) - 1
        photos[scenes[k]['name']].append(dict(id=i, camera=cam, frame=int(t) - int(first[k])))
    used, picked, passed, files, names = {group[s] for s in FIRST}, [], [], [], []
    for s in sorted(scenes, key=lambda s: number('X20 scene ' + s['name'])):
        n = s['name']
        if len(picked) == 8 or n in FIRST:
            continue
        if group[n] in used or sum(bool(near(s, p)) for p in photos[n]) < 5:
            passed.append([n, 'drive group used' if group[n] in used else 'fewer than 5 photos with a neighbour'])
            continue
        used.add(group[n])
        picked.append(n)
        ph = sorted(photos[n], key=lambda p: number('X20 photo ' + p['id']))[:16]
        os.makedirs(f'{clips}/{n}', exist_ok=True)
        json.dump(dict(cameras=s['cameras'], photos=ph), open(f'{clips}/{n}/clip.json', 'w'))
        names += [p['id'] for p in ph]
        for p in ph:
            fr = s['cameras'][p['camera']]['frames']
            files += [f"{n}/{fr[k]['file']}" for k in [p['frame']] + [k for k, _ in near(s, p)]]
    json.dump(dict(scenes=picked, groups=[group[n] for n in picked], passed_over=passed, photos=names, files=sorted(set(files))), open(out, 'w'), indent=1)
    print('scenes', picked, 'groups', [group[n] for n in picked], 'passed over', passed, 'photos', len(names), 'files', len(set(files)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
