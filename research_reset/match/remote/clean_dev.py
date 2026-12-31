"""Development scores with and without the rendered test photos whose building also has training rooms.

The first Hypersim split picked its development scenes by scene, not by building, so some share a building with the
training list.  This reads each run's saved per-photo scores; nothing is re-predicted.  Standard library only.

    python -m research_reset.match.remote.clean_dev CAMPAIGN_FOLDER RUN [RUN ...]
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

SCRATCH = Path(__file__).resolve().parents[3] / 'DepthModelMax_Research/.scratch'
DEV_LIST = SCRATCH / 'depthpro75_20261227/hypersim_vga/frames.jsonl'
TRAIN_LISTS = (DEV_LIST, SCRATCH / 'merged_train_20261229/hypersim/frames.jsonl',
               SCRATCH / 'merged_train_20261230/hypersim/frames.jsonl')


def building(scene: str) -> str:
    return scene.rsplit('_', 1)[0]


def shared_scenes(dev_rows: list, train_rows: list) -> set:
    """Development scenes whose building also holds a training scene."""
    trained = {building(r['group']) for r in train_rows if r.get('split', 'train') == 'train'}
    return {r['group'] for r in dev_rows if r['split'] == 'dev' and building(r['group']) in trained}


def scores(arkit: list, hypersim: list, shared: set) -> dict:
    """The mean of the two sets' errors, on every photo and without the shared-building ones."""
    mean = lambda rows, key: sum(float(r[key]) for r in rows) / len(rows)
    clean = [r for r in hypersim if r['group'] not in shared]
    out = {'photos': (len(arkit), len(hypersim), len(clean))}
    for name, key in (('raw', 'absrel'), ('shape', 'absrel_si')):
        out[name] = (mean(arkit, key) + mean(hypersim, key)) / 2
        out[name + '_clean'] = (mean(arkit, key) + mean(clean, key)) / 2
    return out


def main(argc: int, *argv: str) -> int:
    if argc < 3:
        print(__doc__)
        return 1
    read = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    lists = [read(p) for p in TRAIN_LISTS if p.exists()]
    shared = shared_scenes(read(DEV_LIST), [row for rows in lists for row in rows])
    print('rendered test scenes sharing a building with training:', sorted(shared))
    print('%-52s %8s %8s %8s %8s' % ('run', 'raw', 'clean', 'shape', 'clean'))
    for run in argv[2:]:
        folder = Path(argv[1]) / 'experiments' / run
        files = [folder / ('per_image_%s_dev_U.csv' % s) for s in ('arkit', 'hypersim')]
        if not all(f.exists() for f in files):
            print('%-52s not scored yet' % run)
            continue
        with files[0].open() as a, files[1].open() as h:
            got = scores(list(csv.DictReader(a)), list(csv.DictReader(h)), shared)
        print('%-52s %8.4f %8.4f %8.4f %8.4f' % (run, got['raw'], got['raw_clean'], got['shape'], got['shape_clean']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
