"""Score models on the held-back confirmation photos.  They may only veto: run this once, after the development verdict
is fixed in writing, never to choose between designs.

    python -m research_reset.match.remote.confirm --out FOLDER --ours a__long,a_s1__long,a_s2__long \\
        --theirs reference_fit_x__long,reference_fit_x_s1__long,reference_fit_x_s2__long

Seed i of --ours is paired with seed i of --theirs (each seed's run is scored once).  The per-photo metrics of the seeds are
averaged, then ours minus theirs is taken per scene (camera guessed; the mean of the real and the rendered set; 95 %
interval from resampling scenes within each set); the pairs of single seeds are reported next to it.  "veto" is true when
the seed-averaged raw AbsRel difference is not below zero.  (An earlier version compared every later run only with the
first one, so seeds were neither averaged nor paired.)  --runs scores runs and compares nothing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from research_reset.match import bench, train
from research_reset.match.remote import camera

MERGED = bench.REPO / 'DepthModelMax_Research/.scratch/merged_train_20261229'
SETS = ('arkit', 'hypersim')
METRICS = ('absrel', 'absrel_si', 'size')


def photos(source: str):
    for line in (MERGED / source / 'holdout.jsonl').read_text().splitlines():
        r = json.loads(line)
        assert r['split'] == 'confirm', r['id']
        yield {'id': r['id'], 'group': r['group'], 'image': np.array(Image.open(r['image']).convert('RGB')),
               'depth': np.asarray(Image.open(r['depth']), np.float32) / 1000, 'K': np.array(r['K'], np.float32)}


def score(predict) -> dict:
    rows = {}
    for source in SETS:
        kept = []
        for item in photos(source):
            m = bench.image_metrics(np.asarray(predict(item['image'], None)), item['depth'])
            if m is not None:
                kept.append({'id': item['id'], 'group': item['group'], **m})
        rows[source] = kept
    return rows


def paired(ours: dict, theirs: dict, metric: str) -> dict:
    per = {}
    for source in SETS:
        a, b = ({r['id']: r for r in side[source]} for side in (ours, theirs))
        assert set(a) == set(b), (source, 'the two runs scored different photos')
        groups = sorted({r['group'] for r in a.values()})
        per[source] = np.array([np.mean([a[i][metric] - b[i][metric] for i in a if a[i]['group'] == g]) for g in groups])
    rng = np.random.default_rng(0)
    boot = [np.mean([rng.choice(per[s], len(per[s])).mean() for s in SETS]) for _ in range(20000)]
    return {'difference': float(np.mean([per[s].mean() for s in SETS])), 'low': float(np.percentile(boot, 2.5)),
            'high': float(np.percentile(boot, 97.5))}


def average(runs_rows: list) -> dict:
    """The seeds' per-photo metrics averaged photo by photo: {source: [{id, group, metric...}]}.  Seeds must have scored the
    same photos; a photo a seed could not score (all NaN) keeps the average NaN, so a failure is never dropped silently."""
    out = {}
    for source in SETS:
        by_id = [{r['id']: r for r in rows[source]} for rows in runs_rows]
        ids = set(by_id[0])
        assert all(set(b) == ids for b in by_id), (source, 'the seeds scored different photos')
        out[source] = [{'id': i, 'group': by_id[0][i]['group'], **{k: float(np.mean([b[i][k] for b in by_id])) for k in bench.METRICS}}
                       for i in sorted(ids)]
    return out


def describe(rows: dict) -> dict:
    summary = {source: bench.summarise(rows[source]) for source in SETS}
    entry = {'photos': {s: len(rows[s]) for s in SETS}, 'failed': {s: summary[s]['failed'] for s in SETS}}
    entry.update({k: float(np.mean([summary[s][k] for s in SETS])) for k in METRICS})
    entry.update({'%s_%s' % (s, k): summary[s][k] for s in SETS for k in METRICS})
    return entry


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--ours', default='', help='our runs, one per seed, comma-separated')
    ap.add_argument('--theirs', default='', help='the other design\'s runs, one per seed, in the same seed order')
    ap.add_argument('--runs', default='', help='only score these runs and compare nothing (no pairing)')
    a = ap.parse_args(argv[1:])
    ours, theirs, alone = (x.split(',') if x else [] for x in (a.ours, a.theirs, a.runs))
    if bool(ours) != bool(theirs) or not (ours or alone):
        ap.error('give --ours and --theirs together (one run per seed, same order), or --runs')
    if ours and len(ours) != len(theirs):
        ap.error('--ours and --theirs need the same number of runs: seed i is paired with seed i')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = bench.pick_device(None)
    names = list(dict.fromkeys(ours + theirs + alone))
    models = {run: camera.load_model(run, device) for run in names}     # all must load before a photo is opened
    scored = {}
    for run, model in models.items():
        rows = scored[run] = score(train.predictor(model, device))
        for source in SETS:
            lines = ['id,group,' + ','.join(METRICS)] + [','.join([r['id'], r['group'], *(repr(r[k]) for k in METRICS)]) for r in rows[source]]
            (out / ('%s__%s.csv' % (run, source))).write_text('\n'.join(lines) + '\n')
        print(run, 'raw %.4f shape %.4f' % (describe(rows)['absrel'], describe(rows)['absrel_si']), flush=True)
    result = {'runs': {run: describe(rows) for run, rows in scored.items()}}
    if ours:
        mine, other = average([scored[r] for r in ours]), average([scored[r] for r in theirs])
        result['ours_seeds_averaged'], result['theirs_seeds_averaged'] = describe(mine), describe(other)
        result['ours_minus_theirs'] = {k: paired(mine, other, k) for k in METRICS}
        result['per_seed'] = [{'ours': o, 'theirs': t, **{k: paired(scored[o], scored[t], k) for k in METRICS}}
                              for o, t in zip(ours, theirs)]
        result['veto'] = bool(result['ours_minus_theirs']['absrel']['difference'] >= 0)
        print('ours minus theirs, raw AbsRel (seeds averaged, paired by scene):', result['ours_minus_theirs']['absrel'],
              '| veto' if result['veto'] else '| no veto', flush=True)
    (out / 'confirm.json').write_text(json.dumps(result, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
