"""Small, dependency-free correctness policies shared by evaluation and tests."""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence


def gate_collapsed(gate_mean: float, mean_abs_correction: float) -> bool:
    """Treat invalid or negligible gate behavior as collapsed, never as evidence of a functioning gate."""
    if not math.isfinite(gate_mean) or not math.isfinite(mean_abs_correction):
        return True
    return not (0.02 <= gate_mean <= 0.98 and mean_abs_correction >= 1e-4)


def seeded_draws(indices, seed: int, epoch: int, offset: int):
    """Attach stable virtual-epoch draw IDs independently of DataLoader scheduling."""
    for n, index in enumerate(indices):
        yield int(index), int(seed), int(epoch), int(offset) + n


def augmentation_seed(seed: int, epoch: int, draw: int, index: int) -> int:
    value = f'{seed}:{epoch}:{draw}:{index}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big')


def evaluation_coverage(expected_ids: Sequence[int], records: Sequence[Dict[str, Any]],
                        failures: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """Validate a fixed GT-defined image manifest; never silently drop failed records."""
    expected = list(expected_ids)
    ids = [r.get('id') for r in records]
    problems: List[str] = []
    if not expected:
        problems.append('no evaluable ground-truth images')
    if len(set(expected)) != len(expected):
        problems.append('duplicate intended image IDs')
    if len(set(ids)) != len(ids):
        problems.append('duplicate prediction IDs')
    missing = sorted(set(expected) - set(ids))
    unexpected = sorted(set(ids) - set(expected), key=str)
    if missing:
        problems.append(f'{len(missing)} intended predictions missing')
    if unexpected:
        problems.append(f'{len(unexpected)} unexpected predictions')
    if failures:
        problems.append(f'{len(failures)} prediction failures')
    for r in records:
        for name in ('abs_rel', 'rmse', 'd1'):
            v = r.get(name)
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                problems.append(f'image {r.get("id")}: nonfinite or missing {name}')
    return {'complete': not problems, 'expected': len(expected), 'scored': len(records),
            'missing_ids': missing, 'unexpected_ids': unexpected, 'failures': list(failures), 'problems': problems}


def paired_manifest(a: Any, b: Any, metric: str = 'abs_rel') -> Dict[str, Any]:
    """Require explicit identical GT manifests and complete, finite paired records."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return {'ok': False, 'why': 'explicit intended-image manifests required'}
    if 'expected_ids' not in a or 'expected_ids' not in b or not a.get('identity') or not b.get('identity'):
        return {'ok': False, 'why': 'missing intended-image manifest or dataset identity'}
    if a['identity'] != b['identity'] or a['expected_ids'] != b['expected_ids']:
        return {'ok': False, 'why': 'intended image sets or dataset identities differ'}
    for name, entry in (('first', a), ('second', b)):
        coverage = evaluation_coverage(entry['expected_ids'], entry.get('records', []), entry.get('failures', []))
        if not coverage['complete']:
            return {'ok': False, 'why': f'{name} candidate has incomplete coverage: {coverage["problems"]}'}
        for row in entry['records']:
            value = row.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                return {'ok': False, 'why': f'{name} candidate has invalid {metric}'}
    ra = {r['id']: r for r in a['records']}
    rb = {r['id']: r for r in b['records']}
    if any(str(ra[i].get('scene')) != str(rb[i].get('scene')) for i in a['expected_ids']):
        return {'ok': False, 'why': 'scene assignments differ'}
    return {'ok': True, 'ids': list(a['expected_ids']), 'a': ra, 'b': rb}


def checkpoint_outcome(result: Dict[str, Any]) -> str:
    """A step-zero best is a parent/pretrained fallback, never a trained child."""
    if not result.get('best_checkpoint'):
        return 'failed'
    step, best = result.get('step'), result.get('best_step')
    if not isinstance(step, int) or not isinstance(best, int) or best < 0 or best > step:
        return 'failed'
    if best == 0:
        return 'parent_fallback' if result.get('best_role') == 'parent_fallback' else 'failed'
    if result.get('optimization_occurred') is not True or result.get('best_role') != 'trained_candidate':
        return 'failed'
    return 'trained_candidate'


def export_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def export_is_verified(path: Path) -> bool:
    """Check the published artifact and its checksum manifest before declaring campaign success."""
    try:
        path = Path(path)
        config = json.loads((path / 'config.json').read_text())
        verification = json.loads((path / 'verification.json').read_text())
        manifest = json.loads((path / 'artifact_manifest.json').read_text())
        files = manifest['files']
        required = {'config.json', 'inference.py', 'estimators.py', 'units.json', 'camera.json',
                    'PROVENANCE.json', 'verification.json', config['weights']}
        if config['kind'] == 'gpsd':
            required.add('gpsd_model.py')
        if not verification.get('passed') or not required.issubset(files) or not files:
            return False
        for name, expected in files.items():
            p = path / name
            if Path(name).is_absolute() or '..' in Path(name).parts or not p.is_file() or not p.stat().st_size:
                return False
            if export_file_hash(p) != expected:
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def finalization_status(state: Dict[str, Any], now_ts: float) -> Dict[str, str]:
    """Classify final output readiness without confusing timeout or missing work with success."""
    if now_ts >= state['deadline_ts']:
        return {'phase': 'incomplete', 'reason': 'global deadline reached before verified finalization'}
    selection = state.get('selection')
    if not selection:
        return {'phase': 'waiting', 'reason': 'selection not frozen'}
    jobs = state['jobs']
    if any(j['state'] == 'running' for j in jobs.values()):
        return {'phase': 'waiting', 'reason': 'a worker is still running'}
    final_jobs = [j for j in jobs.values() if j['kind'] in ('test', 'export')]
    if any(j['state'] not in ('done', 'failed', 'skipped', 'cancelled') for j in final_jobs):
        return {'phase': 'waiting', 'reason': 'required final work is pending'}
    winners = [selection.get('accuracy'), selection.get('efficiency')]
    if not all(winners):
        return {'phase': 'failed', 'reason': 'no valid accuracy and efficiency winners'}
    tags = {selection.get(k) for k in ('accuracy', 'efficiency', 'student_baseline', 'strongest_pretrained')} - {None}
    required = {f'test:{tag}' for tag in tags} | {f'export:{role}:{winner}' for role, winner in zip(('accuracy', 'efficiency'), winners)}
    if not required.issubset(jobs):
        return {'phase': 'failed', 'reason': 'required held-out or export jobs were never created'}
    if any(j['state'] != 'done' for j in final_jobs):
        return {'phase': 'incomplete' if any(j['state'] == 'cancelled' for j in final_jobs) else 'failed',
                'reason': 'a required held-out evaluation or export did not complete'}
    if any(not state.get('tests', {}).get(tag) for tag in tags):
        return {'phase': 'failed', 'reason': 'a required model is missing its held-out evaluation'}
    for role, winner in zip(('accuracy', 'efficiency'), winners):
        export = state.get('exports', {}).get(f'{role}:{winner}') or {}
        if not export.get('verify', {}).get('passed') or not export.get('path') or not export_is_verified(Path(export['path'])):
            return {'phase': 'failed', 'reason': 'winner is missing a verified export'}
    if state.get('time_limited'):
        return {'phase': 'incomplete', 'reason': 'verified fallback outputs exist, but planned research was limited by the available time'}
    return {'phase': 'finalizing', 'reason': 'required outputs are present; final report must still be written'}
