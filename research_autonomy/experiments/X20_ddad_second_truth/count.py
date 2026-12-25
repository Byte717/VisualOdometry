"""X20: gates and result from the lines of run.py (rules: SPEC.md, sections 5 and 6).

python count.py CHOSEN.json 8|50 OUT.json ROWS.jsonl [ROWS.jsonl ...]
"""
import collections
import json
import sys

import numpy as np
from scipy.stats import chi2

LIMIT, ALL = .0239, .0338
V = .00234


def pair(r, name):
    h = r.get(name)
    return np.array([h['before'][0], h['after'][0]], float) if h else np.array([np.nan, np.nan])


def mean(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def ends(x, seed=20):
    """Scatter of place values with one-sided 95% ends; the wider of two ways (chi-square, redrawn places)."""
    x = np.asarray(x, float)
    n, s = len(x), float(np.std(x, ddof=1))
    g = np.random.default_rng(seed)
    b = np.std(x[g.integers(0, n, (20000, n))], axis=1, ddof=1)
    return dict(places=n, scatter=s, upper=float(max(s * np.sqrt((n - 1) / chi2.ppf(.05, n - 1)), np.quantile(b, .95))), lower=float(min(s * np.sqrt((n - 1) / chi2.ppf(.95, n - 1)), np.quantile(b, .05))))


def count(rows, places, wanted):
    """rows: lines of run.py; places: 8 or 50; wanted: the ids that were chosen."""
    ids = [r['id'] for r in rows]
    if sorted(ids) != sorted(wanted):
        return dict(word='not complete', missing=len(set(wanted) - set(ids)), twice=len(ids) - len(set(ids)))
    least = 6 if places == 8 else 40              # scenes that must carry each gate
    out = {'photos': len(rows), 'errors': sum('error' in r for r in rows), 'no_neighbour': sum(not r['near'] for r in rows)}
    right = lambda r: r['picture_miss'] <= 3 and r['lens_miss'] <= 1
    use = [r for r in rows if right(r) and np.isfinite(pair(r, 'as_is')).any()]
    by = collections.defaultdict(list)
    for r in use:
        by[r['scene']].append(r)
    names = sorted(s for s in by if len(by[s]) >= 3)
    out['too_few_photos'] = sorted({r['scene'] for r in rows} - set(names))
    val = np.array([np.median([mean(pair(r, 'as_is')) for r in by[s]]) for s in names])
    halves = {}
    for s in names:
        v = [pair(r, 'as_is') for r in by[s] if np.isfinite(pair(r, 'as_is')).all()]
        if len(v) >= 3:
            halves[s] = float(np.median([a - b for a, b in v]))
    slopes, size = collections.defaultdict(list), []      # gate 5
    for r in use:
        for v in r['shift'].values():
            if np.isfinite(v[0]):
                slopes[r['scene']].append(v[0])
                size.append(v[1])
    slopes, size = {k: float(np.median(v)) for k, v in slopes.items()}, float(np.median(size)) if size else 0.
    rough = [r['rough'] for r in use if r.get('rough') is not None]
    rough = float(np.median(rough)) if rough else 0.
    ang = np.array([a[:2] for r in rows for a in r.get('photo_pose', [])]).reshape(-1, 2)
    g = out['gates'] = {}
    g['right_photo'] = dict(share=float(np.mean([right(r) for r in rows])), need='>= .95')
    g['pose_file_fits'] = dict(direction_deg=float(np.median(ang[:, 0])) if len(ang) else 999., turn_deg=float(np.median(ang[:, 1])) if len(ang) else 999., dropped=int(sum(a[4] for r in rows for a in r.get('photo_pose', []))), pairs=len(ang), need='<= 2 and <= .2')
    g['usable'] = dict(share=len(use) / len(rows), scenes=len(names), need=f'>= .60, and {places if places == 8 else 40} scenes with 3 usable photos')
    g['halves'] = dict(median=float(np.median(np.abs(list(halves.values())))) if halves else 999., scenes=len(halves), need=f'<= .012 over at least {least} scenes', each=halves)
    g['up_down'] = dict(slope=float(np.median(list(slopes.values()))) if slopes else 0., expected_size=size, laser_roughness=rough, scenes=len(slopes), need=f'.8 to 1.2 over at least {least} scenes; expected size at least .005', each=slopes)
    ok = {'right_photo': g['right_photo']['share'] >= .95, 'pose_file_fits': g['pose_file_fits']['direction_deg'] <= 2 and g['pose_file_fits']['turn_deg'] <= .2,
          'usable': g['usable']['share'] >= .6 and len(names) >= (places if places == 8 else 40), 'halves': g['halves']['median'] <= .012 and len(halves) >= least,
          'up_down': .8 <= g['up_down']['slope'] <= 1.2 and len(slopes) >= least}
    for k, v in ok.items():
        g[k]['passes'] = bool(v)
    out['place_values'] = dict(zip(names, val.tolist()))
    out['place_means'] = {s: mean([mean(pair(r, 'as_is')) for r in by[s]]) for s in names}
    out['photos_beyond_.3'] = int(sum(abs(mean(pair(r, 'as_is'))) > .3 for r in use))
    if len(names) >= 3:
        e = out['scatter'] = ends(val)
        noise = float(np.sqrt(np.mean([h ** 2 for h in halves.values()]) / 4)) if halves else 0.
        e.update(noise_between_halves=noise, lower_without_noise=float(np.sqrt(max(e['lower'] ** 2 - noise ** 2, 0))), largest=float(val[np.argmax(np.abs(val - np.median(val)))]), scatter_of_means=float(np.std(list(out['place_means'].values()), ddof=1)))
    if not ok['right_photo'] or not ok['pose_file_fits']:
        out['word'] = 'files do not fit; nothing measured'
    elif not ok['usable'] or not ok['halves']:
        out['word'] = 'method does not work: ' + ', '.join(k for k in ('usable', 'halves') if not ok[k])
    elif len(slopes) < least:
        out['word'] = 'gate 5 cannot be judged: too few scenes with a slope'
    elif size < .005:
        out['word'] = 'gate 5 cannot be judged: the shift changes too little'
    elif g['up_down']['slope'] < .8 and rough > .4 * size:
        out['word'] = 'gate 5 cannot be judged: the laser is too rough'
    elif not all(ok.values()):
        out['word'] = 'method does not work: ' + ', '.join(k for k, v in ok.items() if not v)
    elif places == 8:
        out['word'] = 'method works; pilot, no verdict (registration only)'
    else:
        block = collections.defaultdict(list)     # the paper's stand-in places
        for r in use:
            block[int(r['id'].split('/')[1]) // 80].append(mean(pair(r, 'as_is')))
        f = out['scatter_paper_places'] = ends([np.median(v) for v in block.values() if len(v) >= 3])
        f['lower_without_noise'] = float(np.sqrt(max(f['lower'] ** 2 - noise ** 2, 0)))
        e['truth_at_most'] = float(e['upper'] ** 2 / V)
        if e['upper'] <= LIMIT:
            out['word'] = 'truth error gives at most half of the place part, if unrelated to the models\' errors (registration only)'
        elif min(e['lower_without_noise'], f['lower_without_noise']) >= LIMIT:
            out['word'] = 'laser and motion depth differ enough to matter; which of the two is wrong is open (registration only)'
        elif e['upper'] < ALL:
            out['word'] = 'truth error cannot give all of the place part; whether it gives more than half is open (registration only)'
        else:
            out['word'] = 'open (registration only)'
    return out


def lines(files):
    """Complete result lines. A line cut off by a stopped process does not count; its photo is measured again."""
    out = []
    for f in files:
        for l in open(f):
            if l.endswith('}\n'):
                out.append(json.loads(l))
    return out


def main(argc: int, *argv: str) -> int:
    chosen, places, dst = json.load(open(argv[1])), int(argv[2]), argv[3]
    out = count(lines(argv[4:]), places, chosen['photos'])
    json.dump(out, open(dst, 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
