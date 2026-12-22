"""Freeze the pilot's existing natural-image fit/development groups by identity."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s12.data import read_rows
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file


HERE = Path(__file__).resolve().parent
FAMILIES = ('ARKitScenes', 'Argoverse2')
SEED = 26017
FIT_GROUPS = 16


def group_order(family, scene):
    return hashlib.sha256(f'{SEED}:{family}:{scene}'.encode()).digest()


def verified_record(row, root):
    path = root / (row['id'] + '.npz')
    checksum = sha256_file(path)
    if checksum != row['staged_sha256']:
        raise ValueError(f'Staged NPZ is not the previously verified sample: {path}')
    with np.load(path, allow_pickle=False) as data:
        rgb_shape = list(data['rgb'].shape)
        gt = data['z']
        support = np.isfinite(gt) & (gt > 0)
    return dict(id=row['id'], family=row['dataset'], group=row['scene'], role=row['role'],
                path=str(path), sha256=checksum, rgb_shape=rgb_shape, label_shape=list(gt.shape),
                eligible_pixels=int(support.sum()), label_pixels=int(support.size))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    out = HERE / 'experiments' / 'E026' / 'inputs.json'
    if out.exists():
        raise FileExistsError('E026 fit/development roles have already been frozen')
    universe = read_rows('R50')
    fit, development = defaultdict(lambda: defaultdict(list)), []
    for row, root in universe:
        if row['dataset'] not in FAMILIES:
            continue
        if row['role'] == 'train':
            fit[row['dataset']][row['scene']].append((row, root))
        elif row['role'] == 'dev':
            development.append((row, root))
    if len(development) != 8 or any(len(fit[family]) < FIT_GROUPS for family in FAMILIES):
        raise ValueError('Unexpected staged fit and development counts')
    records = []
    for family in FAMILIES:
        ordered = sorted(fit[family], key=lambda group: group_order(family, group))
        for group in ordered[:FIT_GROUPS]:
            row, root = min(fit[family][group], key=lambda x: x[0]['id'])
            records.append(verified_record(row, root))
    records.extend(verified_record(row, root) for row, root in development)
    if len({(r['family'], r['group']) for r in records}) != len(records):
        raise ValueError('Fit and development share an acquisition group')
    save(out, dict(status='frozen_for_pilot', source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                   seed=SEED, tokens=1200, model_outputs=0, records=records))
    print(f'Frozen {FIT_GROUPS*len(FAMILIES)} fit groups and {len(development)} development groups', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
