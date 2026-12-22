"""Freeze the nested S7 replay without reading any arrays or opening the network."""

from collections import defaultdict
import json

from research_reset.architecture_v1.s6.cohort import split
from research_reset.architecture_v1.s10.train import LABEL, manifest
from research_reset.prep.common import v6_locked
from research_reset.prep.net import deterministic_pick
from .probe import HERE, save

MAIN = 40
SIDE = 12


def freeze():
    s7, s11 = (HERE.parent / name for name in ('s7', 's11'))
    originals = manifest() + json.loads((s11 / 'extra_manifest.json').read_text())
    excluded = {(r['dataset'], r['scene']) for r in originals}
    used = {r['rgb_sha256'] for r in originals}
    groups = {(r['dataset'], r['scene']): r for r in json.loads((s7 / 'groups.json').read_text())
              if r['role'] == 'train'}
    candidates = defaultdict(list)
    for line in (s7 / 'frames.jsonl').read_text().splitlines():
        row = json.loads(line)
        name, scene = key = row['dataset'], row['scene']
        if key not in groups or key in excluded or row['role'] != 'train' or row['rgb_sha256'] in used:
            continue
        if split(name, scene) != 'train' or v6_locked(name, scene, row['info'].get('video')):
            raise PermissionError(f'Ineligible S7 group: {key}')
        group_info = groups[key]['info']
        candidates[key].append(dict(row, origin=group_info.get('split', group_info.get('fold'))))

    plan = []
    for name in LABEL:
        available = [key for key in candidates if key[0] == name]
        main = deterministic_pick(available, lambda r: r[1], MAIN, 's12-replay-main')
        if len(main) != MAIN:
            raise ValueError(f'Insufficient replay groups: {name}')
        for key in main:
            rows = [r for r in candidates[key] if r['info'].get('cam', 'ring_front_left') == 'ring_front_left']
            chosen = deterministic_pick(rows, lambda r: r['id'], 1, 's12-replay-frame')[0]
            plan.append(dict(chosen, stream=name))
        if name == 'Argoverse2':
            side = deterministic_pick(set(available) - set(main), lambda r: r[1], SIDE, 's12-replay-side')
            if len(side) != SIDE:
                raise ValueError('Insufficient disjoint side-camera logs')
            for index, key in enumerate(side):
                camera = ('ring_side_left', 'ring_side_right')[index % 2]
                chosen = next(r for r in candidates[key] if r['info']['cam'] == camera)
                plan.append(dict(chosen, stream='AV2Side'))
    for row in plan:
        if row['rgb_sha256'] in used:
            raise ValueError(f'Duplicate RGB in nested replay: {row["id"]}')
        used.add(row['rgb_sha256'])
    return plan


def main(argc: int, *argv: str) -> int:
    rows = freeze()
    target = HERE / 'real_plan.json'
    if target.exists() and json.loads(target.read_text()) != rows:
        raise ValueError('The real replay plan is already frozen')
    save(target, rows)
    print(json.dumps({k: sum(r['stream'] == k for r in rows) for k in (*LABEL, 'AV2Side')}))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
