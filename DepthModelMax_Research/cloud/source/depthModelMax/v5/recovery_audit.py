"""Audit the original V5 optimization and selection from saved Lambda evidence."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ..v4.common import sha256_file
from ..v4.integrity import export_is_verified
from .config import GRAD_CLIP
from .recovery_inputs import read


def _curves(path):
    rows, damaged = [], []
    if path.is_file():
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            try:
                rows.append(json.loads(line))
            except ValueError:
                damaged.append(number)
    return rows, damaged


def _tensors_equal(a, b, nested=None, weights_only=True):
    import torch

    left, right = (torch.load(p, map_location='cpu', mmap=True, weights_only=weights_only) for p in (a, b))
    if nested:
        left, right = left[nested], right[nested]
    comparable = set(left) == set(right)
    different = [key for key in sorted(set(left) & set(right)) if left[key].dtype != right[key].dtype
                 or not torch.equal(left[key], right[key])]
    return {'equal': comparable and not different, 'same_keys': comparable, 'different_keys': different,
            'tensors_compared': len(set(left) & set(right))}


def _winners(paths, saved, final):
    selection = saved['selection']
    profile = read(paths.job('profile_development') / 'result.json', {}).get('profiles', {})
    winners, exports, checkpoints = {}, [], []
    for role in ('accuracy', 'efficiency'):
        name = selection.get(role)
        if not name:
            continue
        entry = selection['roster'][name]
        ckpt = Path(entry['checkpoint'])
        check_hash = sha256_file(ckpt) if ckpt.is_file() else None
        export = paths.exports / f'{role}_{name}'
        provenance = read(export / 'PROVENANCE.json', {})
        weight = export / 'model.pt'
        export_ok = export_is_verified(export)
        winners[role] = {'candidate': name, 'checkpoint': str(ckpt), 'checkpoint_sha256': check_hash,
                         'frozen_sha256': entry['sha256'], 'checkpoint_verified': check_hash == entry['sha256'],
                         'export_sha256': sha256_file(weight) if weight.is_file() else None, 'export_manifest_verified': export_ok,
                         'export_provenance_matches': provenance.get('entry') == entry and provenance.get('selection') == saved['digest'],
                         'development_score': selection['development_scores'].get(name), 'parent_sha256': entry['recipe']['parent_sha256'],
                         'development_profile': profile.get(name, {}).get('common/unknown', {})}
        checkpoints.append(ckpt if winners[role]['checkpoint_verified'] else None)
        exports.append(weight if export_ok else None)
    output = {'roles': winners}
    if len(winners) == 2:
        if all(checkpoints):
            output['checkpoint_adaptation_tensors'] = _tensors_equal(*checkpoints, nested='model', weights_only=False)
        if all(exports):
            output['exported_tensors'] = _tensors_equal(*exports, nested='model')
        left, right = (final.get(row['candidate'], {}) for row in winners.values())
        output['evaluation_records'] = {mode: {d: bool(cell.get('per_image') and
                                                      cell['per_image'] == right.get(mode, {}).get(d, {}).get('per_image'))
                                                for d, cell in domains.items()} for mode, domains in left.items()}
    return output


def audit(paths, state, saved, frozen, final):
    seconds = defaultdict(float)
    training, curves, checkpoints, job_failures = [], [], [], []
    preflight = read(paths.prepared, {})
    for job in state['jobs'].values():
        seconds[job['kind']] += job['gpu_seconds']
        failure_path = paths.job(job['id'].replace(':', '_')) / 'failure.json'
        failure = read(failure_path)
        if failure:
            job_failures.append({'job': job['id'], 'file': str(failure_path),
                                 'subsequent_final_state': job['state'], **failure})
        if job['kind'] != 'train':
            continue
        name = job['name']
        directory = paths.job('train_' + name)
        rows, damaged = _curves(directory / 'metrics.jsonl')
        curves.extend({'candidate': name, **row} for row in rows)
        result = read(directory / 'result.json', {})
        if result.get('launch_token') != job.get('launch_token'):
            result = {}
        recipe = state['candidates'][name]['recipe']
        parent = state['candidates'][name].get('parent')
        start = next((r for r in rows if r['kind'] in ('start', 'resume')), {})
        start_step = parent['validated_step'] if parent else 0
        # Continuation counters inherit the parent's exposure. Campaign sums use only fresh exposure.
        parent_result = read(paths.job('train_' + parent['id']) / 'result.json', {}) if parent else {}
        images = result.get('images')
        step = result.get('step')
        termination = result.get('termination') or job['note'] or result.get('status') or job['state']
        if termination == 'finished' and recipe['steps'] and step == recipe['steps']:
            termination = 'planned matched-exposure limit'
        train = [r for r in rows if r['kind'] == 'train']
        grads = [r['gradient_norm'] for r in train]
        observed_rates = {group: max(r['learning_rates'][group] for r in train if group in r['learning_rates'])
                          for group in {key for r in train for key in r['learning_rates']}}
        validation = [r for r in rows if r['kind'] == 'val']
        training.append({'candidate': name, 'scheduler_state': job['state'], 'termination': termination,
                         'optimizer_step_final': step, 'optimizer_steps_added': step - start_step if step is not None else None,
                         'last_logged_step': max((r['step'] for r in rows), default=None),
                         'images_processed_trajectory': images,
                         'images_added': images - parent_result.get('images', 0) if images is not None else None,
                         'effective_batch': result.get('effective_batch', recipe['effective_batch']),
                         'micro_batch': start.get('micro_batch'), 'gradient_accumulation': start.get('accumulation'),
                         'trainable_parameters': result.get('trainable_parameters', start.get('trainable_parameters')),
                         'parameter_groups': start.get('parameter_groups'), 'initial_learning_rates': start.get('learning_rates'),
                         'logged_gradient_norm_median': statistics.median(grads) if grads else None,
                         'logged_gradient_norm_max': max(grads) if grads else None,
                         'gradient_clip_threshold': GRAD_CLIP,
                         'logged_gradient_clipped_fraction': sum(g > GRAD_CLIP for g in grads) / len(grads) if grads else None,
                         'logged_learning_rate_peaks': observed_rates, 'bad_steps_logged': sum(r['kind'] == 'bad_step' for r in rows),
                         'training_worker_hours': result.get('gpu_seconds', 0) / 3600 if result else None,
                         'scheduled_worker_gpu_hours': job['gpu_seconds'] / 3600,
                         'validation_initial': validation[0]['score'] if validation else None,
                         'validation_last': validation[-1]['score'] if validation else None,
                         'best_step': result.get('best_step'), 'best_score': result.get('best_score'),
                         'parent': parent, 'coverage': result.get('coverage'), 'corrupt_log_lines': damaged})
        if name in saved['selection']['roster']:
            entry = saved['selection']['roster'][name]
            file = Path(entry['checkpoint'])
            verify = name in ('G.vitl.s0', 'G.vitl.s0.lora', 'E.vitb.s0', 'B.vitb.s0', 'B.vitl.s0', 'main.vitl')
            actual = sha256_file(file) if verify and file.is_file() else None
            checkpoints.append({'candidate': name, 'entry': entry, 'actual_checkpoint_sha256': actual,
                                'checkpoint_verified': actual == entry['sha256'] if actual else None,
                                'full_development_score': saved['selection']['development_scores'].get(name),
                                'best_probe_step': result.get('best_step'), 'best_probe_score': result.get('best_score')})
    # The supervisor writes its finish time in the host's local time. On-host timestamp conversion uses that convention.
    end = datetime.fromisoformat(state['finished']).timestamp() if state.get('finished') else None
    timing = {'wall_hours': (end - state['started_ts']) / 3600 if end else None,
              'started': datetime.fromtimestamp(state['started_ts']).astimezone().isoformat(),
              'finished': state.get('finished'), 'budget_wall_hours': state['plan']['duration_hours'],
              'worker_gpu_hours_by_kind': {kind: n / 3600 for kind, n in seconds.items()},
              'worker_gpu_hours_total': sum(seconds.values()) / 3600,
              'sampled_utilization_weighted_gpu_hours': sum(g.get('estimated_active_seconds', 0)
                                                            for g in state['gpus'].values()) / 3600,
              'sampled_assignment_hours': sum(g.get('util_sample_seconds', 0) for g in state['gpus'].values()) / 3600,
              'host_gpu_accounting_note': ('Completed worker durations and allocation estimates for interrupted workers. '
                                           'Sampled utilization estimates activity during observed periods.'),
              'optimizer_steps_added': sum(r['optimizer_steps_added'] or 0 for r in training),
              'images_added': sum(r['images_added'] or 0 for r in training),
              'preparation': preflight.get('preparation'), 'phase': state['phase'], 'reason': state.get('abort_reason')}
    return {'timing': timing, 'training': training, 'curves': curves, 'selection_history': checkpoints,
            'decisions': state['decisions'], 'attempts': state['attempt_log'], 'supervisor_recoveries': state.get('final_recoveries', []), 'winners': _winners(paths, saved, final),
            'original_job_failures': job_failures, 'original_adapter_status': preflight.get('adapters', {}),
            'dataset_sizes': {role: {r['name']: len(r['rows']) for r in rows} for role, rows in frozen['splits'].items()}}
