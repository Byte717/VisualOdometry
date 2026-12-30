"""Score models on the held-back confirmation photos.  They may only veto: run this once, after the development verdict
is fixed in writing, never to choose between designs.

    python -m research_reset.match.remote.confirm --out FOLDER --runs detail12_moge5_all__long,reference_fit_all__long

The first run is ours; each later one is compared with it, paired by scene (ours minus theirs, camera guessed; the mean
of the real and the rendered set; 95 % interval from resampling scenes within each set).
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


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    a = ap.parse_args(argv[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = bench.pick_device(None)
    result, first = {}, None
    models = {run: camera.load_model(run, device) for run in a.runs.split(',')}     # all must load before a photo is opened
    for run, model in models.items():
        rows = score(train.predictor(model, device))
        for source in SETS:
            lines = ['id,group,' + ','.join(METRICS)] + [','.join([r['id'], r['group'], *(repr(r[k]) for k in METRICS)]) for r in rows[source]]
            (out / ('%s__%s.csv' % (run, source))).write_text('\n'.join(lines) + '\n')
        summary = {source: bench.summarise(rows[source]) for source in SETS}
        entry = {'photos': {s: len(rows[s]) for s in SETS}}
        entry.update({k: float(np.mean([summary[s][k] for s in SETS])) for k in METRICS})
        entry.update({'%s_%s' % (s, k): summary[s][k] for s in SETS for k in METRICS})
        if first is None:
            first = rows
        else:
            entry['ours_minus_this'] = {k: paired(first, rows, k) for k in METRICS}
        result[run] = entry
        print(run, 'raw %.4f shape %.4f' % (entry['absrel'], entry['absrel_si']), entry.get('ours_minus_this', {}).get('absrel', ''), flush=True)
        (out / 'confirm.json').write_text(json.dumps(result, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
