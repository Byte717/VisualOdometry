"""Evaluation units, partitions and view tables (manifest-only; no images, no models).

Mirrors session2/PREREGISTRATION.md without importing shared V6 code: physical camera FAMILY = unit of the leave-one-family-out protocol; scene GROUP = bootstrap
cluster; adequately sampled = >= 20 independent groups. `confirm` and `final` buckets are refused here (the pilots rank/diagnose on train+dev only).
"""
from __future__ import annotations

import json
from pathlib import Path

ALLOWED_BUCKETS = ('train', 'dev')
FORBIDDEN_BUCKETS = ('confirm', 'final')
MIN_GROUPS_ADEQUATE = 20
DATASETS = ('av2', 'sunrgbd', 'arkitscenes', 'tum')


def family_of(dataset, camera_id):
    if dataset == 'av2':
        return 'av2_ring'
    if dataset == 'sunrgbd':
        return 'sun_' + camera_id.split('/')[1]
    if dataset == 'arkitscenes':
        return 'arkit_ipad'
    if dataset == 'tum':
        return 'tum_' + camera_id.split('/')[1]
    raise ValueError(dataset)


def check_buckets(buckets):
    bad = [b for b in buckets if b in FORBIDDEN_BUCKETS or b not in ALLOWED_BUCKETS]
    if bad:
        raise PermissionError(f'buckets {bad} are not available to the metric-evidence pilots (train/dev only)')
    return tuple(buckets)


def read_view_table(manifest_dir, datasets=DATASETS, buckets=ALLOWED_BUCKETS):
    """Rows from `<dataset>_samples.jsonl` (campaign manifests; read-only). Adds family and a globally unique group key."""
    buckets = check_buckets(buckets)
    rows, seen = [], set()
    for d in datasets:
        p = Path(manifest_dir) / f'{d}_samples.jsonl'
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r['id'] in seen or r['bucket'] not in buckets:
                continue
            seen.add(r['id'])
            r['family'] = family_of(r['dataset'], r['camera_id'])
            r['gkey'] = f"{r['dataset']}:{r['group']}"
            rows.append(r)
    rows.sort(key=lambda r: r['id'])
    return rows


def family_summary(rows):
    out = {}
    for r in rows:
        f = out.setdefault(r['family'], {'views': 0, 'groups': set()})
        f['views'] += 1
        f['groups'].add(r['gkey'])
    return {k: {'views': v['views'], 'groups': len(v['groups']), 'adequate': len(v['groups']) >= MIN_GROUPS_ADEQUATE} for k, v in sorted(out.items())}
