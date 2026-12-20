"""Read-only campaign evidence and receipt validation."""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..v4.common import json_hash, sha256_file
from .config import FRONTIER, STUDENTS, Recipe, digest
from .statistics import canonical, fully_valid, measurements

MODES = ('common/unknown', 'common/known', 'native/unknown', 'native/known')


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def evidence(paths):
    state = read(paths.campaign)
    frozen = read(paths.frozen_data)
    plan = read(paths.state / 'campaign_plan.json')
    saved = read(paths.state / 'selection.json')
    if not all((state, frozen, plan, saved)):
        raise ValueError(f'missing frozen campaign, selection, plan or data manifest under {paths.state}')
    sel = saved['selection']
    if (state['phase'] == 'running' or saved != state['selection'] or digest(sel) != saved['digest']
            or plan != {'plan': state['plan'], 'digest': digest(state['plan'])}
            or plan['digest'] != state['plan_digest'] or sel['plan_digest'] != plan['digest']
            or digest(frozen['manifest']) != frozen['digest'] or frozen['digest'] != sel['data_digest']
            or sel['data_digest'] != plan['plan']['data_digest']):
        raise ValueError('active campaign or inconsistent frozen evidence')
    return state, saved, frozen['manifest']


def catalog(paths, state, selection):
    from .models import SPECS
    from .scheduler import _candidate_entry

    entries = dict(selection['roster'])
    unavailable = {}
    for name in state['candidates']:
        if name in entries:
            continue
        job = state['jobs'][f'train:{name}']
        result = read(paths.job(f'train_{name}') / 'result.json', {})
        entry = state['dev'].get(name, {}).get('entry') or state['jobs'].get(f'dev:{name}', {}).get('spec', {}).get('entry')
        entry = entry or _candidate_entry(state, job, result)
        if not entry:
            # A stopped process can have a verified equal-exposure checkpoint without result.json.
            from ..v4.train import load_verified_checkpoint
            recipe = Recipe(**state['candidates'][name]['recipe'])
            directory = paths.job(f'train_{name}') / 'ckpt'
            inspected = []
            for path in sorted(directory.glob('*.pt*')):
                if path.name.endswith('.sha256'):
                    continue
                try:
                    blob, actual = load_verified_checkpoint(path, recipe.identity())
                    step = blob['step']
                    del blob
                    inspected.append({'path': str(actual), 'step': step})
                    if recipe.steps and step == recipe.steps:
                        entry = {'id': name, 'kind': 'student', 'recipe': recipe.to_dict(), 'checkpoint': str(actual),
                                 'sha256': sha256_file(actual), 'training_job': name}
                        break
                except Exception as error:
                    inspected.append({'path': str(path), 'error': str(error)})
            if not entry:
                unavailable[name] = {'reason': 'no verified checkpoint at protocol-selected exposure',
                                     'directory': str(directory), 'inspected': inspected, 'scheduler': job['note']}
        if entry:
            entries[name] = entry
    for cap, name in STUDENTS.items():
        cid = f'A.{cap}'
        entries.setdefault(cid, {'id': cid, 'kind': 'pretrained', 'model': name, 'sha256': SPECS[name].sha256})
    for name in FRONTIER:
        identity = state['plan']['frontier_checkpoints'].get(name, {})
        entries.setdefault(name, {'id': name, 'kind': 'frontier', 'model': name, 'sha256': SPECS[name].sha256,
                                  'companions': identity.get('companions', {})})
    if 'V4-A1' not in entries:
        path = paths.runs / '_v4/exports/accuracy_A1'
        from ..v4.integrity import export_is_verified
        if export_is_verified(path):
            entries['V4-A1'] = {'id': 'V4-A1', 'kind': 'a1', 'directory': str(path), 'sha256': sha256_file(path / 'model.pt')}
        else:
            unavailable['V4-A1'] = {'reason': 'verified V4 A1 export unavailable', 'directory': str(path)}
    return entries, unavailable


def cells(frozen, dev):
    if dev:
        for split in frozen['splits']['dev']:
            yield 'development', MODES[0], split
    for mode in MODES:
        for role in ('historical', 'final'):
            for split in frozen['splits'][role]:
                yield role, mode, split


def cell_path(out, name, role, mode, domain):
    return out / 'measurements' / name / role / mode.replace('/', '-') / (domain + '.json')


def source_modes(paths, state, saved, entry, dev, issues):
    name = entry['id']
    result = {}
    for kind in (('dev', 'final') if dev else ('final',)):
        directory = paths.job(f'{kind}_{name}')
        job = state['jobs'].get(f'{kind}:{name}', {})
        spec = job.get('spec', {})
        original = spec.get('entry', {})
        # Scheduler adds optional to entries after dev selection.
        if {k:v for k,v in original.items() if k != 'optional'} != {k:v for k,v in entry.items() if k != 'optional'}:
            continue
        identity = {'entry': original, 'selection': spec.get('selection'), 'data_digest': spec['data_digest']}
        if identity['data_digest'] != saved['selection']['data_digest'] or (
                kind == 'final' and identity['selection'] != saved['digest']):
            raise ValueError(f'{kind}/{name}: original job identity differs')
        snapshots = {}

        def original_receipt(path):
            try:
                return read(path)
            except (OSError, ValueError) as error:
                issues.append({'path': str(path), 'reason': f'{type(error).__name__}: {error}'})
                return None

        for path in [directory / 'result.json', *([paths.state / 'final_results' / f'{name}.json'] if kind == 'final' else [])]:
            item = original_receipt(path)
            if item is None:
                continue
            if item.get('entry') != original or item.get('selection') != identity['selection']:
                issues.append({'path': str(path), 'reason': 'entry or selection mismatch'})
                continue
            for mode, data in item['evaluation'].items():
                snapshots.setdefault(mode, []).append((str(path), data))
        for mode in (MODES if kind == 'final' else MODES[:1]):
            marker = directory / (mode.replace('/', '-') + '.json')
            item = original_receipt(marker)
            if item is not None:
                if item.get('identity') != identity:
                    issues.append({'path': str(marker), 'reason': 'mode receipt identity mismatch'})
                else:
                    snapshots.setdefault(mode, []).append((str(marker), item['data']))
            versions = snapshots.get(mode, [])
            if versions:
                path, data = versions[0]
                if any(other != data for _, other in versions[1:]):
                    issues.append({'paths': [p for p, _ in versions], 'reason': 'conflicting original receipts, reevaluate mode'})
                else:
                    result[kind, mode] = (path, data)
    return result


def validate_cell(cell, split, frozen, role, mode, entry):
    rows = split['rows']
    if len(set(rows)) != len(rows) or len(rows) != len(split['image_ids']):
        raise ValueError('invalid frozen row/source mapping')
    if cell.get('status') == 'not_applicable':
        if ('unknown' in mode and entry.get('model') in ('metric3d_v2_vit_large', 'da3_metric_large')
                or 'known' in mode and sorted(cell.get('missing_camera_ids', [])) == sorted(rows)):
            return
        raise ValueError('unsubstantiated camera exclusion')
    if cell.get('status') not in ('ok', 'incomplete'):
        raise ValueError('unrecognized evaluation status')
    measurements(cell)
    identity = cell.get('identity', {})
    if role == 'final':
        want = {'archive_sha256': frozen['final'][split['name']]['archive']['sha256'], 'rows_hash': digest(split['image_ids'])}
    else:
        want = {'rows_hash': json_hash(rows), 'cache_content_sha256': {k:v['sha256'] for k,v in split['files'].items()}}
    want.update(name=split['name'], count=len(rows))
    if any(identity.get(k) != v for k,v in want.items()):
        raise ValueError('frozen image or dataset identities differ')
    partition = cell['expected_ids'] + cell['gt_excluded_ids'] + cell['missing_camera_ids']
    if sorted(partition) != sorted(rows) or cell['external_input'] != mode.split('/')[0]:
        raise ValueError('row partition or external input differs')
    if cell['depth_range_m'] != split['depth_range'] and role != 'development':
        raise ValueError('scored depth range differs')
    if mode.endswith('/unknown') and cell['missing_camera_ids']:
        raise ValueError('unknown camera mode excluded rows by camera')
    if cell['status'] == 'ok':
        records = canonical(cell)['records']
        for key in ('abs_rel', 'aligned_abs_rel', 'rmse', 'd1'):
            mean = sum(r[key] for r in records) / len(records)
            if not math.isclose(mean, cell[key], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f'{key}: summary differs from per-image mean')


def reusable(cell):
    """Reuse uniquely identified, fully scored records, never a row carrying a failure."""
    from collections import Counter
    records = measurements(cell)
    counts = Counter(r['id'] for r in records)
    failed = {f['id'] for f in cell.get('coverage', {}).get('failures', []) + cell.get('failures', [])}
    return {r['id']: r for r in records if counts[r['id']] == 1 and r['id'] not in failed and
            all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k])
                for k in ('abs_rel', 'aligned_abs_rel', 'rmse', 'd1', 'log_scale', 'gt_valid_pixels', 'pred_valid_fraction'))
            and r.get('scene') and fully_valid(r)}
