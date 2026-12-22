"""S9 inputs: validate scope before opening cached arrays."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from research_reset.data.interface import v6_locked


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESEARCH = ROOT / 'DepthModelMax_Research'
CAMPAIGN = RESEARCH / 'campaigns' / 'v5_macos_20261216'
SCRATCH = RESEARCH / '.scratch' / 'research_reset_s9'
COHORT = RESEARCH / '.scratch' / 'v5_macos_20261216' / 'cohort'
D001 = CAMPAIGN / 'experiments' / 'D001_main'
D004 = CAMPAIGN / 'experiments' / 'D004_tokens_3600'
GRID = (8, 12)
SEED = 9031
SHA = '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01'


def subfamily(domain):
    return 'diode' if domain.startswith('diode_') else domain


def cohort():
    manifest = json.loads((CAMPAIGN / 'manifests' / 'cohort_v1.json').read_text())
    rows = {}
    excluded = []
    for domain, block in sorted(manifest['domains'].items()):
        for item in block['entries']:
            sid = f"{domain}_{item['index']:03d}"
            if v6_locked(domain, item['scene']):
                excluded.append(sid)
                continue
            rows[sid] = {**item, 'domain': domain, 'family': subfamily(domain), 'id': sid}
    if len(excluded) != 9 or len(rows) != 191:
        raise ValueError(f'Unexpected cohort size: {len(rows)} eligible, {len(excluded)} excluded')
    return rows, excluded


def hash_order(name):
    return hashlib.sha256(f's9:{SEED}:{name}'.encode()).digest()


def folds(rows):
    groups = defaultdict(set)
    for row in rows.values():
        groups[row['domain']].add(row['scene'])
    by_group = {
        (domain, scene): index % 3
        for domain, scenes in sorted(groups.items())
        for index, scene in enumerate(sorted(scenes, key=hash_order))
    }
    return {sid: by_group[row['domain'], row['scene']] for sid, row in rows.items()}


def archive_records(directory, rows):
    records = {}
    for line in (directory / 'records.jsonl').read_text().splitlines():
        item = json.loads(line)
        sid = f"{item['domain']}_{item['index']:03d}"
        if sid in rows:
            if any(item[k] != rows[sid][k] for k in ('source', 'scene', 'hw')):
                raise ValueError(f'Archive identity mismatch: {sid}')
            records[sid] = item
    return records


def save_json(path, value):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)
