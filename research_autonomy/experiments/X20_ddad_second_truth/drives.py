"""Drive groups of DDAD's 50 validation scenes, from the archive's own tables only (no photo, no depth).

python -I drives.py OUTFOLDER      on the cluster; writes scene_drives.json
"""
import collections
import json
import os
import sys

D = os.path.expandvars('/freespace/local/$USER/x20/ddad')
T = D + '/set/ddad_train_val'
GAP = 60.


def seconds(file):
    """Unix time from an image file's name. 16 digits: microseconds. 17 digits: the same with one more digit."""
    n = os.path.basename(file)[:-4]
    assert len(n) in (16, 17), n
    return int(n) / 10 ** (len(n) - 10), len(n)


def main(argc: int, *argv: str) -> int:
    rows, step, logs, when = [], 0, collections.Counter(), {}
    for f in json.load(open(T + '/ddad.json'))['scene_splits']['1']['filenames']:
        s = json.load(open(f'{T}/{f}'))
        key = {d['key']: d for d in s['data']}
        logs.update([s.get('log', '')] + [d['id'].get('log', '') for d in s['data']])
        t, place = [], []
        for i, m in enumerate(s['samples']):
            for k in m['datum_keys']:
                if key[k]['id']['name'].startswith('CAMERA'):
                    x, n = seconds(key[k]['datum']['image']['filename'])
                    when[step + i, key[k]['id']['name']] = (round(x, 4), f[:6])
                    if key[k]['id']['name'] == 'CAMERA_01':
                        t.append(x)
                        p = key[k]['datum']['image']['pose']['translation']
                        place.append([round(p['x'], 1), round(p['y'], 1)])
        rows.append(dict(scene=f[:6], first_step=step, steps=len(t), start=round(t[0], 3), end=round(t[-1], 3), start_xy=place[0], end_xy=place[-1], digits_in_file_time=n, scene_name_field=s.get('name', ''), description_field=s.get('description', ''), calibrations=sorted({m['calibration_key'] for m in s['samples']})))
        step += len(t)
    rows.sort(key=lambda r: r['start'])
    group, end = 0, None
    for r in rows:
        r['gap_s'] = None if end is None else round(r['start'] - end, 1)
        group += end is None or r['gap_s'] > GAP
        r['drive_group'], end = group, max(end or 0, r['end'])
    same = collections.defaultdict(list)
    for (i, cam), (x, scene) in when.items():
        same[cam, x].append((scene, i))
    twice = collections.Counter(tuple(sorted({s for s, _ in v})) for v in same.values() if len(v) > 1)
    ids = [l.split('/') for l in open(D + '/ids.txt').read().split()]
    ours = collections.defaultdict(list)
    for _, i, cam in ids:
        ours[cam, when[int(i), cam][0]].append(f'val/{i}/{cam}')
    out = dict(drive_id='none: every "log" field in the tables is empty' if set(logs) == {''} else dict(logs),
               time_field='time in the file name of CAMERA_01 (unix time in microseconds; 17-digit names carry one more digit). The tables\' own "timestamp" fields give the year 2464 for scenes with 17 digits, so they are not used.',
               rule=f'scenes sorted by start; a new group begins when a scene starts more than {GAP:.0f} s after the end of all scenes before it',
               groups=group, scenes=rows,
               photos_in_two_scenes={'+'.join(k): v for k, v in twice.items()},
               our_photos_that_are_the_same_moment_and_camera=[v for v in ours.values() if len(v) > 1])
    json.dump(out, open(argv[1] + '/scene_drives.json', 'w'), indent=0)
    print(out['drive_id'], group, 'groups; sizes', sorted(collections.Counter(r['drive_group'] for r in rows).values()))
    print('photos (six cameras) listed in two scenes', out['photos_in_two_scenes'])
    print('ours twice', out['our_photos_that_are_the_same_moment_and_camera'])
    print('names', collections.Counter(r['scene_name_field'] != '' for r in rows), rows[0]['scene_name_field'][:60], '| description', rows[0]['description_field'][:60], '| different calibrations', len({c for r in rows for c in r['calibrations']}))
    v = [(a['scene'], b['scene'], b['gap_s'], round(((b['start_xy'][0] - a['end_xy'][0]) ** 2 + (b['start_xy'][1] - a['end_xy'][1]) ** 2) ** .5)) for a, b in zip(rows, rows[1:]) if a['drive_group'] == b['drive_group']]
    print('inside groups: gap s, metres from end to start', v)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
