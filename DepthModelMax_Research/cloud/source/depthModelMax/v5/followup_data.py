"""Separate development cohorts and a freshly reserved public test protocol."""
from __future__ import annotations

import hashlib
import zipfile
from collections import defaultdict
from types import SimpleNamespace

from ..v4.common import DataIntegrityError
from . import data
from .config import digest


FRESH = {
    'hammer_reserved': ('HAMMER.zip', (0.1, 10.), 'd5a92384b112db9d0b468de9700d639f071ff464b5501560f4a33bcfd6a27098'),
    'ddad_reserved': ('DDAD.zip', (0.1, 200.), '4c02d129bc6bab82a3cdc523a3766746ec4baa0c0bb29389ef3ac77cf4be8392'),
}
TRAIN_DOMAINS = ('nyu', 'diode_indoor', 'diode_outdoor')


def stable(label):
    return hashlib.sha256(f'v5-followup-20261213:{label}'.encode()).digest()


def scene_split(scenes, count=2):
    selected = sorted(set(scenes), key=stable)
    if len(selected) < 2 * count:
        raise DataIntegrityError(f'need {2 * count} groups for separate development cohorts')
    return {'pilot': selected[:count], 'confirmation': selected[count:2 * count],
            'train': selected[2 * count:]}


def freeze_internal(frozen):
    """Reserve entire training groups before fitting. Previously used dev rows stay out."""
    sets = {}
    active_fingerprints = {}
    for record in frozen['splits']['train']:
        if record['name'] == 'tartanair':
            continue
        split = data._load_split(record)
        rgb_hash = dict(zip(record['rows'], record['rgb_sha256']))
        scene_groups = defaultdict(lambda: defaultdict(list))
        for row in record['rows']:
            name = f'diode_{split.domain_of(row)}' if record['name'] == 'diode' else record['name']
            scene_groups[name][str(split.scenes[row])].append(row)
        for domain, groups in scene_groups.items():
            partition = scene_split(groups, count=4 if domain == 'nyu' else 2)
            item = {'record': record['name'], 'dataset': record['dataset'], 'groups': partition, 'rows': {}}
            for use, scenes in partition.items():
                if use == 'train' and domain not in TRAIN_DOMAINS:
                    continue
                chosen = []
                for scene in scenes:
                    rows = groups[scene]
                    if use != 'train':
                        rows = sorted(rows, key=lambda row: stable(f'{domain}/{row}'))[:18]
                    chosen.extend(rows)
                chosen = sorted(chosen)
                for row in chosen:
                    prior = active_fingerprints.setdefault(rgb_hash[row], use)
                    if prior != use:
                        raise DataIntegrityError(f'Identical RGB appears in follow-up {prior} and {use}')
                if not chosen:
                    raise DataIntegrityError(f'empty {domain}/{use} cohort')
                item['rows'][use] = chosen
            sets[domain] = item
    if not set(TRAIN_DOMAINS).issubset(sets):
        raise DataIntegrityError('missing supervised real domains')
    return sets


def freeze_final(out, old, archives=FRESH, previously_reserved=()):
    from moge.utils.io import read_image
    import io

    known_rgb = {sha for splits in old['splits'].values() for row in splits for sha in row['rgb_sha256']}
    known_rgb.update(previously_reserved)
    final = {}
    allowance = 2 * 2**30
    for label, (name, limits, expected) in archives.items():
        print('Preparing reserved archive', name, flush=True)
        src, charge = data._dataset_archive(SimpleNamespace(data=out / 'assets'), data.FINAL_SOURCE,
                                            data.FINAL_REVISION, name, allowance)
        allowance -= charge
        if src['sha256'] != expected:
            raise DataIntegrityError(f'{name}: fresh benchmark differs from protocol checksum')
        rows = data._zip_records(src['path'])
        hashes = []
        with zipfile.ZipFile(src['path']) as stream:
            for row in rows:
                image = read_image(io.BytesIO(stream.read(row['files'][0])))
                checksum = hashlib.sha256(image.tobytes()).hexdigest()
                if checksum in known_rgb:
                    raise DataIntegrityError(f'{label}/{row["source"]}: previously used RGB')
                hashes.append(checksum)
        known_rgb.update(hashes)
        record = {'name': label, 'path': src['path'], 'depth_range': list(limits),
                  'rows': list(range(len(rows))), 'image_ids': [r['source'] for r in rows], 'rgb_sha256': hashes}
        final[label] = {'record': record, 'archive': src, 'rows': rows}
    return final


def internal_sets(old, manifest, cohort):
    import numpy as np
    from ..v4.datasets import EvalSet

    records = {r['name']: r for r in old['splits']['train']}
    for domain, item in manifest['internal'].items():
        if cohort not in item['rows']:
            continue
        record = records[item['record']]
        split = data._load_split(record)
        rows = np.asarray(item['rows'][cohort], dtype=np.int64)
        domain_type = split.domain_of(int(rows[0]))
        ds = EvalSet(domain, cohort, record['dataset'], record['split'], split.path, split.meta,
                     rows, split.scenes, domain_type, False)
        identity = {'name': domain, 'dataset': record['dataset'], 'count': len(rows),
                    'cache_content_sha256': {k: v['sha256'] for k, v in record['files'].items()},
                    'rows_hash': digest(list(map(int, rows))), 'cohort': cohort}
        yield ds, identity
