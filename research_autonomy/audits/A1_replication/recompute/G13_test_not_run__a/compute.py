"""Blind recomputation for A1 group G13_test_not_run__a (paper draft 10, section 5.2, Table 2).

Reads only raw per-answer / per-scene records:
  experiments/X6_claim1/fault_hunt/readers.json      (two readers' verdicts per drawing)
  experiments/X6_claim1/groups/ruler_places.csv      (plan's ruler scene list, use = bound / printed beside)
  experiments/X6_claim1/groups/truck_dropped.txt     (the three truck trial scenes)
  experiments/X6_claim1/groups/wanderland_seen.txt   (the walk trial scene)
  results/dimed_errors/errors_44runs.npz             (set names of stored per-photo errors)
  results/x22/records.jsonl.gz                       (set names of stored per-photo records)
Writes counts.json next to this file.
"""
import csv
import gzip
import json
import math
import os
import re
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = os.path.dirname(os.path.abspath(__file__))


def scene_of(fname: str) -> str:
    if fname.startswith('scene-'):
        return fname.split('__')[0]
    return fname.split('__')[0]


def main(argc: int, *argv: str) -> int:
    res = {}
    d = json.load(open(os.path.join(RA, 'experiments/X6_claim1/fault_hunt/readers.json')))
    readers = sorted(d.keys())
    res['readers'] = readers
    files = [x['file'] for x in d[readers[0]]['drawings']]
    for r in readers:
        assert [x['file'] for x in d[r]['drawings']] == files
    verdict = {r: {x['file']: x['verdict'] for x in d[r]['drawings']} for r in readers}
    is_truck = {f: f.startswith('scene-') for f in files}
    scenes = {f: scene_of(f) for f in files}
    walk_scenes = sorted({scenes[f] for f in files if not is_truck[f]})
    truck_scenes = sorted({scenes[f] for f in files if is_truck[f]})
    res['n_drawings'] = len(files)
    res['n_scenes'] = len(walk_scenes) + len(truck_scenes)
    res['walk_scenes'] = walk_scenes
    res['truck_scenes'] = truck_scenes
    res['n_walk_photos'] = sum(not is_truck[f] for f in files)
    per_scene = {}
    for f in files:
        if is_truck[f]:
            per_scene.setdefault(scenes[f], []).append(f.split('__')[1].replace('.png', ''))
    res['truck_photos_per_scene'] = {k: sorted(v) for k, v in per_scene.items()}
    both_wrong = [f for f in files if all(verdict[r][f] == 'wrong' for r in readers)]
    both_right = [f for f in files if all(verdict[r][f] == 'right' for r in readers)]
    agree = [f for f in files if len({verdict[r][f] for r in readers}) == 1]
    res['n_both_wrong'] = len(both_wrong)
    res['n_both_right'] = len(both_right)
    res['both_right_files'] = both_right
    res['n_agree'] = len(agree)
    res['n_walk_both_wrong'] = sum(not is_truck[f] for f in both_wrong)
    res['n_truck_both_wrong'] = sum(is_truck[f] for f in both_wrong)
    res['truck_scenes_both_wrong'] = sorted({scenes[f] for f in both_wrong if is_truck[f]})
    # close calls: reader one's general text names tolerances at which drawings flip to right
    g1 = d['one']['general']
    flips = re.findall(r'[Ii]f up to (\d+) px[^,]*, ([0-9a-f]{8}) (LEFT|RIGHT)', g1)
    res['reader_one_flip_rules'] = flips
    size_txt = re.findall(r'truck (\d+) x (\d+)', g1) + re.findall(r'truck (\d+) x (\d+)', d['two']['general'])
    res['truck_size_stated'] = size_txt
    flip_files = []
    for tol, sc, side in flips:
        hit = [f for f in both_wrong if sc in f and f'CAMERA_{side}_FRONT' in f]
        flip_files.append((int(tol), hit))
    res['close_call_files'] = flip_files
    res['n_close_calls'] = len({h for _, hs in flip_files for h in hs})
    res['close_call_tolerance_px'] = max(t for t, _ in flip_files)
    # readers that are people: both describe themselves as agents (scratchpad paths / started with a prompt text)
    res['reader_general_agent_hints'] = {
        r: [s for s in ['/private/tmp/claude', 'The text I was started with', 'scratchpad'] if s in d[r]['general']]
        for r in readers}

    # trial scene lists
    dropped = [l.split()[0] for l in open(os.path.join(RA, 'experiments/X6_claim1/groups/truck_dropped.txt')) if l.strip()]
    seen = [l.strip() for l in open(os.path.join(RA, 'experiments/X6_claim1/groups/wanderland_seen.txt')) if l.strip()]
    res['truck_dropped'] = dropped
    res['wanderland_seen'] = seen
    res['trial_truck_match'] = sorted(dropped) == truck_scenes
    res['trial_walk_match'] = sorted(seen) == walk_scenes

    # ruler scenes set aside by the plan
    rows = list(csv.DictReader(open(os.path.join(RA, 'experiments/X6_claim1/groups/ruler_places.csv'))))
    cnt = {}
    for r in rows:
        cnt.setdefault((r['set'], r['use']), set()).add(r['scene'])
    res['ruler_counts'] = {f'{k[0]}|{k[1]}': len(v) for k, v in cnt.items()}
    res['ruler_bound_places'] = {
        s: len({r['place'] for r in rows if r['set'] == s and r['use'] == 'bound'}) for s in ('trucks', 'wanderland')}
    res['trial_scenes_in_ruler_list'] = [r['scene'] for r in rows if r['scene'] in set(dropped) | set(seen)]

    # depth-model outputs on the two sets in stored per-photo records
    z = np.load(os.path.join(RA, 'results/dimed_errors/errors_44runs.npz'), allow_pickle=False)
    ds44 = sorted(set(z['ds'].tolist()))
    sets22 = set()
    with gzip.open(os.path.join(RA, 'results/x22/records.jsonl.gz'), 'rt') as f:
        for line in f:
            sets22.add(json.loads(line)['set'])
    res['sets_errors_44runs'] = ds44
    res['sets_x22'] = sorted(sets22)
    hits = []
    for root in ('results', 'experiments'):
        for dp, dn, fn in os.walk(os.path.join(RA, root)):
            for n in fn + dn:
                ln = n.lower()
                if ('wander' in ln or 'truck' in ln) and '/X6_claim1' not in dp + '/':
                    hits.append(os.path.join(dp, n))
    res['name_hits_outside_X6'] = hits

    # arithmetic of line 189
    res['ln_of_2pct'] = math.log(1.02)
    res['pct_of_ln_02'] = 100 * (math.exp(0.02) - 1)

    json.dump(res, open(os.path.join(OUT, 'counts.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
