"""X20, last pilot: gates and result (rules: SPEC2.md, sections 4 and 5).

python count2.py CHOSEN2.json OUT.json ROWS.jsonl [ROWS.jsonl ...]      next to count.py and motion.py of the first pilot
"""
import collections
import json
import sys

import numpy as np

from count import ends, lines
from motion import weighted_median


def values(r, what):
    return [h[what] for h in r['halves'].values() if h[what] is not None]


def scored(r):
    """Share of all laser pixels of a photo for which its scoring pixels stand."""
    return sum(r['steady_share']) / 5 * np.mean([h['pixels'] for h in r['halves'].values() if h['value'] is not None]) / r['drawn']


def fifth_slope(rows, k):
    """Slope of one fifth of the photo from all scoring pixels of a scene."""
    g, c = [], []
    for r in rows:
        for n in r['halves']:
            p = r['pixels']
            for b, e, x, y in zip(p['fifth'], p['change'], p['here_' + n], p['there_' + n]):
                if b == k and x is not None and y is not None:
                    g.append(x - y)
                    c.append(e)
    g, c = np.array(g), np.array(c)
    return weighted_median(g / c, abs(c)) if len(g) >= 30 else None


def count(rows, wanted):
    if sorted(r['id'] for r in rows) != sorted(wanted):
        return dict(word='not complete')
    right = [r['picture_miss'] <= 3 and r['lens_miss'] <= 1 for r in rows]
    all_of, by = collections.defaultdict(list), collections.defaultdict(list)
    for r, ok in zip(rows, right):
        all_of[r['scene']].append(r)
        if ok and values(r, 'value'):
            by[r['scene']].append(r)
    names = sorted(s for s in by if len(by[s]) >= 3)
    val = {s: float(np.median([np.mean(values(r, 'value')) for r in by[s]])) for s in names}
    two = {s: [r['halves']['before']['value'] - r['halves']['after']['value'] for r in by[s] if len(values(r, 'value')) == 2] for s in names}
    halves = {s: float(np.median(v)) for s, v in two.items() if len(v) >= 3}
    slope = {s: float(np.median([x for r in by[s] for x in values(r, 'slope')])) for s in names}
    fifth = {k: {s: x for s in names if (x := fifth_slope(by[s], k)) is not None} for k in (2, 3, 4)}
    ang = np.array([a[:2] for r in rows for a in r['photo_pose']]).reshape(-1, 2)
    med = lambda x: float(np.median(list(x))) if len(x) else float('nan')
    g = dict(right_photo=(float(np.mean(right)), np.mean(right) >= .95),
             pose_file=([med(ang[:, 0]), med(ang[:, 1])], len(ang) > 0 and med(ang[:, 0]) <= 2 and med(ang[:, 1]) <= .2),
             usable=([sum(map(len, by.values())) / len(rows), len(names)], sum(map(len, by.values())) >= .6 * len(rows) and len(names) >= 7),
             halves=([med(np.abs(list(halves.values()))), len(halves)], len(halves) >= 6 and med(np.abs(list(halves.values()))) <= .012),
             shift=([med(slope.values()), len(slope)], len(slope) >= 6 and .8 <= med(slope.values()) <= 1.2),
             shift_by_fifth=([[med(v.values()), len(v)] for v in fifth.values()], all(len(v) >= 6 and .7 <= med(v.values()) <= 1.3 for v in fifth.values())))
    bad = [k for k, v in g.items() if not v[1]]
    out = dict(photos=len(rows), errors=sum('error' in r for r in rows), gates={k: dict(found=v[0], passes=bool(v[1])) for k, v in g.items()}, scene_values=val, scene_means={s: float(np.mean([np.mean(values(r, 'value')) for r in by[s]])) for s in names}, scene_halves=halves, scene_slopes=slope,
               slopes_by_fifth=fifth, usable_photos={s: [len(by[s]), len(all_of[s])] for s in all_of},
               coverage={s: dict(steady=float(np.median([sum(r['steady_share']) / 5 for r in all_of[s]])), scored=float(np.median([scored(r) if r in by[s] else 0. for r in all_of[s]]))) for s in all_of})
    if len(names) >= 3:
        out['scatter'] = ends(list(val.values()))
    out['word'] = 'X20 ends: ' + ', '.join(bad) if bad else 'method works on the steady pixels; pilot, no verdict (registration only); scatter ' + ('allows' if out['scatter']['scatter'] <= .015 else 'does not allow') + ' the question of a full run'
    return out


def main(argc: int, *argv: str) -> int:
    out = count(lines(argv[3:]), json.load(open(argv[1]))['photos'])
    json.dump(out, open(argv[2], 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
