"""Scale (size) error against shape error of our model and the MoGe-2 copy, paired per photo, three seeds averaged per photo, intervals over scenes.

    python size_decomposition.py EXPERIMENTS_FOLDER OUT.json

size = |median log(pred / true)| of one photo (what the global scale gets wrong); absrel_si = AbsRel after the photo's own median scale (what the shape gets wrong); absrel = raw.
Difference = copy minus ours: positive means ours is better.  Scenes resampled with replacement (2,000 draws, seed 0); photos of a scene are averaged first.
Protocol written next to every number: development photos, own read-out of both models (ours; the copy's own head), U = camera guessed, K = camera given.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

OURS, COPY = 'detail12_moge5_blur_all_still_rooms', 'moge_s_blur_all_still_rooms'
SEEDS = ('', '_s1', '_s2')


def read(folder: Path, family: str, split: str, protocol: str, measure: str) -> dict:
    per = {}
    for s in SEEDS:
        with (folder / (family + s + '__long') / ('per_image_%s_%s.csv' % (split, protocol))).open() as f:
            for r in csv.DictReader(f):
                per.setdefault((r['id'], r['group']), []).append(float(r[measure]))
    return {k: float(np.mean(v)) for k, v in per.items()}


def interval(diff: dict, draws: int = 2000):
    scenes = {}
    for (_, g), v in diff.items():
        scenes.setdefault(g, []).append(v)
    m = np.array([np.mean(v) for v in scenes.values()])
    boot = m[np.random.default_rng(0).integers(0, len(m), size=(draws, len(m)))].mean(1)
    return [float(m.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main(argc: int, *argv: str) -> int:
    folder, out = Path(argv[1]), Path(argv[2])
    result = {}
    for split in ('arkit_dev', 'hypersim_dev'):
        for protocol in 'UK':
            for measure in ('size', 'absrel_si', 'absrel'):
                a, b = read(folder, OURS, split, protocol, measure), read(folder, COPY, split, protocol, measure)
                ids = sorted(set(a) & set(b))
                scenes = {g for _, g in ids}
                result['%s/%s/%s' % (split, protocol, measure)] = {'photos': len(ids), 'scenes': len(scenes), 'ours': float(np.mean([a[i] for i in ids])), 'copy': float(np.mean([b[i] for i in ids])),
                                                                    'copy_minus_ours_mean_and_interval': interval({i: b[i] - a[i] for i in ids})}
    out.write_text(json.dumps(result, indent=1) + '\n')
    for k, v in result.items():
        print('%-28s ours %.4f copy %.4f  copy-ours %+.4f [%+.4f, %+.4f]  (%d photos, %d scenes)' % (k, v['ours'], v['copy'], *v['copy_minus_ours_mean_and_interval'], v['photos'], v['scenes']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
