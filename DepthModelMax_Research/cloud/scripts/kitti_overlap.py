"""Audit KITTI source-drive exposure and compute pre-existing-record sensitivity estimates."""
from __future__ import annotations

from collections import Counter
from statistics import mean

from consolidate import OUT, RAW, digest, read, table
from depthModelMax.v5.statistics import canonical, paired


CLONES = {
    'Scene01': '2011_09_26_drive_0009', 'Scene02': '2011_09_26_drive_0011',
    'Scene06': '2011_09_26_drive_0018', 'Scene18': '2011_09_29_drive_0004',
    'Scene20': '2011_10_03_drive_0047',
}
ROOT = RAW / '_v5_followup_vitl_fullwindow'
DOMAIN = 'kitti_reserved'


def subset(cell, ids):
    canonical(cell)
    keep = set(ids)
    rows = [r for r in cell['per_image'] if r['id'] in keep]
    selected = [r for r in cell['expected_ids'] if r in keep]
    identity = {**cell['identity'], 'rows_hash': digest(selected), 'count': len(selected)}
    return {**cell, 'identity': identity, 'expected_ids': selected, 'per_image': rows, 'coverage': {},
            'gt_excluded_ids': [r for r in cell.get('gt_excluded_ids', []) if r in keep],
            'missing_camera_ids': [r for r in cell.get('missing_camera_ids', []) if r in keep]}


def main(argc: int, *argv: str) -> int:
    splits = read(RAW / '_v4/splits.json')
    protocol = read(ROOT / 'protocol.json')['plan']
    records = protocol['final'][DOMAIN]['rows']
    frozen = read(ROOT / 'selection.json')
    train = Counter(source.split('/')[0] for source in splits['train']['vkitti2']['sources'])
    plan = protocol['internal']['vkitti2']
    draws = Counter(row['scene'] for row in records)
    table(OUT / 'kitti_clone_exposure.csv', (
        dict(virtual_scene=scene, source_drive=drive, a1_training_rows=train[scene],
             followup_development_role=next((role for role in ('pilot', 'confirmation') if scene in plan['groups'][role]), ''),
             kitti_archive_rows=draws[drive],
             mapping_source='https://escholarship.org/content/qt9n6212hv/qt9n6212hv_noSplash_ef457553175ee22b6870421645e9798e.pdf?t=rytc7d')
        for scene, drive in CLONES.items()))
    excluded_a1 = {drive for scene, drive in CLONES.items() if train[scene]}
    result = []
    for mode in ('unknown', 'known'):
        def load(name):
            receipt = read(ROOT / 'final' / name / mode / f'{DOMAIN}.json')
            assert receipt['selection'] == frozen['digest'] and receipt['entry'] == frozen['selection']['roster'][name]
            return receipt['cell']

        comparisons = [('V4-A1', name) for name in ('A.vitb', 'A.vitl', 'unidepth_v2_vitl14', 'moge3_vitl', 'moge3_vitg')]
        comparisons.append(('vitl.decoder.w0411', 'A.vitl'))
        for excluded, label in ((set(), 'full frozen archive'), (excluded_a1, 'exclude A1 training-clone source drives'),
                                (set(CLONES.values()), 'exclude every mapped Virtual KITTI clone drive')):
            matched = [i for i, row in enumerate(records) if row['scene'] not in excluded]
            for a, b in comparisons:
                first, second = (subset(load(name), matched) for name in (a, b))
                for metric in ('abs_rel', 'aligned_abs_rel'):
                    outcome = paired({DOMAIN: first}, {DOMAIN: second}, (DOMAIN,), metric=metric)
                    result.append(dict(candidate=a, reference=b, mode=mode, sample=label,
                                       excluded_drives=sorted(excluded & draws.keys()), included_images=len(matched),
                                       a=mean(row[metric] for row in first['per_image']),
                                       b=mean(row[metric] for row in second['per_image']),
                                       **outcome))
    table(OUT / 'kitti_clone_sensitivity.csv', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
