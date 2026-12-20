"""V5 experimental scheduling on V4's process supervisor and GPU ownership."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

from ..v4 import scheduler as v4
from ..v4.common import event, now, read_json, write_json
from . import ablations
from .config import (ACCURACY_MARGIN, CONTROLLED_SHORT, CONTROLLED_TOKENS, DEV_DOMAINS, DOMAIN_MARGIN, EFFICIENCY_MARGIN,
                     HISTORICAL_DOMAINS, LATENCY_SPEEDUP, NOVEL_DOMAINS, STUDENTS, TEACHER, Paths, Recipe, digest)

TERMINAL = set(v4.TERMINAL_JOB)
HOUR = 3600
POLL_SECONDS = 5
IDENTITY_RECHECK_SECONDS = 30
MAX_ATTEMPTS = 3
CHECKPOINT_LIMIT_GIB = 120
TEACHER_LIMIT_GIB = 60


def terminal(state, kinds):
    return all(job['state'] in TERMINAL for job in state['jobs'].values() if job['kind'] in kinds)


def _spec(state, values):
    return {**values, 'data_digest': state['plan']['data_digest']}


def _worker(state, kind, name, at, *, deps=None, priority=50, optional=False, **values):
    return v4.add_job(state, kind, name, at, deps=deps, prio=priority, gpu=kind != 'paper', **_spec(state, {
        'optional': optional, **values}))


def _duration_plan(preflight, hours, gpus):
    """Use measured optimizer throughput to assign identical update counts within each capacity."""
    total = hours * HOUR
    final_window = max(16 * HOUR, .25 * total)
    train = total - final_window
    matched = .40 * train
    rates = {}
    for capacity, timing in preflight['training'].items():
        # Probe uses the full effective batch. Leave room for validation, file I/O and teacher-cache warmup.
        rates[capacity] = max(.1, timing['average_step_s'])
    counts = {capacity: sum(arm.capacity == capacity for arm in ablations.MATCHED) for capacity in STUDENTS}
    # Defend the primary matched comparisons on a single GPU even when the second is intermittently busy.
    one_gpu_seconds = max(0., matched - 3 * HOUR) * .75
    slots = max(1, len(gpus))
    exposure = {c: int(one_gpu_seconds * slots / sum(counts.values()) / rates[c]) for c in STUDENTS}
    policy = {}
    for capacity, steps in exposure.items():
        if steps < 12:
            raise RuntimeError(f'{capacity}: measured training throughput leaves only {steps} matched steps in {hours}h')
        interval = max(2, min(steps // 4, int(1800 / rates[capacity])))
        policy[capacity] = {'steps': steps, 'validation_steps': interval, 'unfreeze_at': min(interval, steps // 4),
                            'warmup': max(1, min(100, interval // 2))}
    return matched, train, policy


def create(paths, preflight, hours, gpus, at=None):
    at = time.time() if at is None else at
    matched, train, policy = _duration_plan(preflight, hours, gpus)
    plan = {'duration_hours': hours, 'gpu_indices': list(gpus), 'code_digest': preflight['code_digest'],
            'research_protocol_digest': preflight.get('research_protocol_digest'),
            'data_digest': preflight['data_digest'], 'capacity_policy': policy,
            'dev_domains': list(DEV_DOMAINS), 'final_external_domains': list(NOVEL_DOMAINS),
            'historical_domains': list(HISTORICAL_DOMAINS), 'protocols': ['native', 'common'],
            'cameras': ['unknown', 'known'], 'controlled_short_side': CONTROLLED_SHORT, 'controlled_moge_tokens': CONTROLLED_TOKENS,
            'metric': 'equal-domain geometric mean of per-image mean raw AbsRel', 'comparisons': 'paired bootstrap by scene',
            'domain_regression_limit_relative': DOMAIN_MARGIN, 'accuracy_noninferiority_relative': ACCURACY_MARGIN,
            'efficiency_accuracy_margin_relative': EFFICIENCY_MARGIN, 'latency_speedup_min': LATENCY_SPEEDUP,
            'frontier_checkpoints': preflight['checkpoints'], 'adapter_status': preflight['adapters'],
            'primary_ablation': ['F', 'E'], 'primary_seeds': [0, 1, 2],
            'matched_arms': [arm.id for arm in ablations.MATCHED],
            'base_preservation_ablation': ['G', 'F'], 'teacher_evidence_ablation': ['G', 'Gshared'],
            'control_deadline_ts': at + matched, 'train_end_ts': at + train, 'deadline_ts': at + hours * HOUR}
    state = {'schema': 1, 'plan': plan, 'plan_digest': digest(plan), 'started_ts': at,
             'deadline_ts': plan['deadline_ts'], 'phase': 'running', 'stage': 'matched training',
             'campaign': {'max_checkpoint_gb': CHECKPOINT_LIMIT_GIB, 'max_teacher_cache_gb': TEACHER_LIMIT_GIB},
             'jobs': {}, 'gpus': {str(i): {'job': None, 'blocked_until': 0.} for i in gpus},
             'candidates': {}, 'dev': {}, 'decisions': [], 'attempt_log': [], 'failed_checks': preflight['adapters'],
             'selection': None, 'paper': None}
    write_json(paths.state / 'campaign_plan.json', {'digest': state['plan_digest'], 'plan': plan})
    for capacity, model in STUDENTS.items():
        model_entry = dict(preflight['checkpoints'][model])
        entry = {'id': f'A.{capacity}', 'model': model, 'kind': 'pretrained', 'sha256': model_entry['sha256']}
        _worker(state, 'dev', entry['id'], at, priority=75, entry=entry)
        _worker(state, 'fit', capacity, at, priority=50, capacity=capacity)
    a1 = preflight.get('a1')
    if a1:
        _worker(state, 'dev', a1['id'], at, priority=40, optional=True, entry=a1)
    teacher_jobs = [_worker(state, 'teacher', f'shard{i}of{preflight["teacher_shards"]}', at,
                            priority=110, shard=f'shard{i}of{preflight["teacher_shards"]}')
                    for i in range(preflight['teacher_shards'])]
    for i, arm in enumerate(ablations.MATCHED):
        recipe = Recipe(arm.id, arm.arm, arm.capacity, arm.seed, plan['data_digest'], plan['code_digest'],
                        tuning=arm.tuning, **policy[arm.capacity])
        _train(paths, state, recipe, at, 100 - i, at + matched, teacher_jobs)
    return state


def _train(paths, state, recipe, at, priority, deadline, deps=None, parent=None):
    cfg = paths.configs / f'{recipe.id}.json'
    if cfg.exists() and read_json(cfg) != recipe.to_dict():
        raise RuntimeError(f'cannot overwrite frozen training config {cfg}')
    if not cfg.exists():
        write_json(cfg, recipe.to_dict())
    state['candidates'][recipe.id] = {'recipe': recipe.to_dict(), 'config_path': str(cfg), 'parent': parent}
    _worker(state, 'train', recipe.id, at, deps=deps, priority=priority, deadline_ts=deadline)


def _result(paths, jid):
    directory = paths.job(jid.replace(':', '_'))
    return read_json(directory / 'result.json') if directory.exists() else None


def _failure(paths, job):
    filename = paths.job(job['id'].replace(':', '_')) / 'failure.json'
    f = read_json(filename) or {}
    return f.get('message') if f.get('launch_token') == job.get('launch_token') else None


def _candidate_entry(state, job, result):
    cid = job['name']
    recipe = Recipe(**state['candidates'][cid]['recipe'])
    if result.get('recipe_digest') != recipe.identity():
        return None
    if recipe.steps:
        # Matched ablations use the identical exposure checkpoint, even if early dev favored another step.
        if result.get('step') != recipe.steps or result['step'] <= recipe.unfreeze_at:
            return None
        chosen = result.get('latest')
    else:
        if result.get('best_step', 0) <= recipe.unfreeze_at or result.get('best_score') is None:
            return None
        chosen = result.get('best')
    if not chosen:
        return None
    path = Path(chosen)
    checksum = path.with_name(path.name + '.sha256')
    if not path.is_file() or not checksum.is_file():
        return None
    return {'id': cid, 'kind': 'student', 'recipe': recipe.to_dict(), 'checkpoint': str(path),
            'sha256': checksum.read_text().strip(), 'training_job': cid}


def _finish(paths, state, job, outcome, at):
    result = outcome.get('result') or {}
    code = outcome.get('exit_code')
    if job['state'] != 'running':
        return
    original_gpu = job['gpu']
    if original_gpu is not None:
        state['gpus'][str(original_gpu)]['job'] = None
    verdict = v4.classify(job, code, result)
    if job['kind'] == 'train' and result.get('status') == 'converged':
        verdict = 'done'
    if job.get('started_ts') and job['needs_gpu'] and verdict != 'busy':
        elapsed = result.get('seconds')
        # When the worker died unexpectedly, the time it held the physical GPU is the observable upper bound.
        job['gpu_seconds'] += float(elapsed if elapsed is not None else at - job['started_ts'])
    job.update(ended_ts=at, exit_code=code, pid=None, gpu=None)
    state['attempt_log'].append({'job': job['id'], 'attempt': job['attempts'], 'verdict': verdict, 'exit_code': code,
                                 'gpu': original_gpu, 'at': now()})
    if verdict == 'busy':
        job.update(state='queued', not_before=at + 30, attempts=max(0, job['attempts'] - 1),
                   note=result.get('message') or 'GPU temporarily unavailable')
        return
    kind = job['kind']
    deadline = job_deadline(state, job)
    note = result.get('message') or _failure(paths, job) or f'exit {code}'
    if verdict == 'retry' and job['attempts'] < MAX_ATTEMPTS and at + 150 < deadline:
        v4.escalate(job, code)
        job.update(state='queued', not_before=at + 30, note=f'retrying from durable state: {note}')
        return
    if verdict != 'done':
        job.update(state='failed', note=note)
        if not job['spec'].get('optional') and (kind == 'teacher' or verdict in ('fatal', 'resource')):
            state.update(phase='failed' if verdict != 'resource' else 'incomplete',
                         abort_reason=f'{job["id"]}: {note}')
        return
    job.update(state='done', result_status=result.get('status'))
    if kind == 'train':
        entry = _candidate_entry(state, job, result)
        state['candidates'][job['name']]['training'] = {key: result.get(key) for key in (
            'status', 'step', 'best_step', 'images', 'teacher_images', 'coverage', 'effective_batch',
            'gpu_seconds', 'peak_vram_gib', 'total_parameters', 'trainable_parameters', 'average_step_s', 'resumed_from')}
        if entry:
            _worker(state, 'dev', entry['id'], at, priority=105, entry=entry)
        else:
            job['note'] = 'no eligible checkpoint at the required exposure'
    if kind == 'fit':
        for method, fitted in result['fits'].items():
            if 'error' in fitted:
                v4.decision(state, f'H.{job["spec"]["capacity"]}.{method}: {fitted["error"]}', at)
                continue
            capacity = job['spec']['capacity']
            entry = {'id': f'H.{capacity}.{method}', 'kind': 'calibration', 'model': STUDENTS[capacity],
                     'calibration': fitted, 'sha256': result['checkpoint_sha256']}
            _worker(state, 'dev', entry['id'], at, priority=60, entry=entry)
    if kind == 'dev':
        state['dev'][job['name']] = {'score': result.get('dev_score'), 'entry': result['entry'],
                                    'domains': {name: row.get('abs_rel') for name, row in result['evaluation']['common/unknown'].items()},
                                    'path': str(paths.job(job['id'].replace(':', '_')) / 'result.json')}
    if kind == 'paper':
        state['paper'] = {key: result.get(key) for key in ('path', 'claims', 'limitations', 'complete')}


def job_deadline(state, job):
    if job['kind'] == 'train':
        return job['spec']['deadline_ts']
    if job['kind'] == 'teacher':
        return state['plan']['control_deadline_ts']
    if job['kind'] == 'dev':
        if state['stage'] == 'matched training':
            return state['plan']['control_deadline_ts'] + HOUR
        return min(state['deadline_ts'] - 2 * HOUR, state['plan']['train_end_ts'] + HOUR)
    if job['kind'] == 'fit':
        return state['plan']['control_deadline_ts']
    if job['kind'] in ('final', 'export', 'profile'):
        return state['deadline_ts'] - .5 * HOUR
    return state['deadline_ts']


def _domain_ok(candidate, reference):
    return bool(reference) and all(reference['domains'].get(domain) and candidate['domains'].get(domain) is not None
                                   and candidate['domains'][domain] <= reference['domains'][domain] * (1 + DOMAIN_MARGIN)
                                   for domain in DEV_DOMAINS)


def _pick_continuations(paths, state, at):
    state['stage'] = 'sustained optimization'
    train_end = state['plan']['train_end_ts']
    for capacity in STUDENTS:
        candidates = [(cid, got) for cid, got in state['dev'].items()
                      if got['entry']['kind'] == 'student' and got['entry']['recipe']['capacity'] == capacity
                      and got['entry']['recipe']['seed'] == 0 and got['score'] is not None
                      and got['entry']['recipe']['arm'] not in ('Eraw', 'Gshared')]
        if not candidates:
            v4.decision(state, f'{capacity}: no complete matched model to continue', at)
            continue
        reference = state['dev'].get(f'A.{capacity}')
        eligible = [(cid, row) for cid, row in candidates if _domain_ok(row, reference)] or candidates
        cid, winner = min(eligible, key=lambda item: (item[1]['score'], item[0]))
        # Prefer the validated best checkpoint if it comes from the same trajectory and reached backbone training.
        best = _result(paths, f'train:{cid}') or {}
        parent = winner['entry']
        # The promotion score is for the equal-exposure checkpoint. Resume exactly the optimizer state that earned it.
        path = Path(parent['checkpoint'])
        recipe = Recipe(**parent['recipe'])
        next_recipe = replace(recipe, id=f'main.{capacity}', steps=0, parent_sha256=parent['sha256'])
        if at + 20 * 60 < train_end:
            _train(paths, state, next_recipe, at, 125, train_end,
                   parent={'id': cid, 'path': str(path), 'digest': recipe.identity(), 'validated_step': best.get('step')})
            v4.decision(state, f'{capacity}: continuing {cid} from its evaluated equal-exposure checkpoint', at)


def _shortlist(state):
    return {cid: row for cid, row in state['dev'].items() if row['score'] is not None and row['entry']['kind'] == 'student'}


def _selection_profiles(state, at):
    state['stage'] = 'development selection profiling'
    students = _shortlist(state)
    if not students:
        return
    preferred = {name: row for name, row in students.items() if _domain_ok(row, state['dev'].get(f'A.{row["entry"]["recipe"]["capacity"]}'))}
    pool = preferred or students
    fastest = sorted(pool, key=lambda cid: (pool[cid]['score'], cid))
    best = pool[fastest[0]]['score']
    within = [cid for cid in fastest if pool[cid]['score'] <= best * (1 + EFFICIENCY_MARGIN)]
    _worker(state, 'profile', 'development', at, priority=120, pinned_gpu=True, final=False,
            entries={cid: pool[cid]['entry'] for cid in within})


def _freeze_selection(paths, state, at):
    students = _shortlist(state)
    if not students:
        state['abort_reason'] = 'no V5 checkpoint completed optimization and full development evaluation'
        return
    clean = {cid: row for cid, row in students.items() if _domain_ok(row, state['dev'].get(f'A.{row["entry"]["recipe"]["capacity"]}'))}
    pool = clean or students
    accuracy = min(pool, key=lambda cid: (pool[cid]['score'], cid))
    within = {cid for cid, row in pool.items() if row['score'] <= pool[accuracy]['score'] * (1 + EFFICIENCY_MARGIN)}
    prof = (_result(paths, 'profile:development') or {}).get('profiles', {})
    profiled = {cid: prof[cid]['common/unknown']['latency_ms_median'] for cid in within
                if prof.get(cid, {}).get('common/unknown', {}).get('status') == 'ok'}
    efficiency = min(profiled, key=lambda cid: (profiled[cid], pool[cid]['score'], cid)) if profiled else None
    roster = {cid: {**row['entry'], 'optional': row['entry'].get('optional', False) or row['entry']['kind'] == 'a1'}
              for cid, row in state['dev'].items() if row['score'] is not None or row['entry']['kind'] in ('calibration', 'pretrained')}
    excluded = {}
    for name, checked in state['plan']['adapter_status'].items():
        if name in STUDENTS.values():
            continue
        if checked.get('status') == 'ok':
            identity = state['plan']['frontier_checkpoints'][name]
            roster[name] = {'id': name, 'kind': 'frontier', 'sha256': identity['sha256'], 'model': name,
                            'optional': name != TEACHER, 'companions': identity['companions']}
        else:
            excluded[name] = checked.get('reason', 'adapter unavailable')
    payload = {'accuracy': accuracy, 'efficiency': efficiency, 'roster': roster, 'excluded': excluded,
               'development_scores': {cid: row['score'] for cid, row in state['dev'].items()},
               'plan_digest': state['plan_digest'], 'data_digest': state['plan']['data_digest'],
               'domain_guard_met_on_development': bool(clean), 'latency_selection_gpu': (_result(paths, 'profile:development') or {}).get('profile_gpu'),
               'selection_rule': 'best dev AbsRel under the regression guard if possible; fastest measured within 5% on the same physical GPU'}
    selection = {'selection': payload, 'digest': digest(payload)}
    path = paths.state / 'selection.json'
    if path.exists() and read_json(path) != selection:
        raise RuntimeError('a different checkpoint roster was already frozen')
    write_json(path, selection)
    state['selection'] = selection
    state['stage'] = 'final evaluation'
    for cid, entry in roster.items():
        priority = 110 if cid in (accuracy, efficiency, TEACHER) else 70 if entry['kind'] == 'frontier' else 60
        _worker(state, 'final', cid, at, priority=priority, optional=entry['optional'], entry=entry, selection=selection['digest'])
    _worker(state, 'profile', 'final', at, priority=115, pinned_gpu=True, final=True, entries=roster,
            selection=selection['digest'])
    for role, cid in (('accuracy', accuracy), ('efficiency', efficiency)):
        if cid:
            _worker(state, 'export', role, at, priority=118, role=role, entry=roster[cid], selection=selection['digest'])


def resume_final(paths, state, at, evaluator_code):
    """Requeue interrupted final jobs under the original selection and deadline."""
    if state['stage'] != 'final evaluation' or state['phase'] not in ('failed', 'incomplete', 'stopped'):
        raise RuntimeError('final recovery requires a stopped campaign at final evaluation')
    plan, plan_digest = state['plan'], state['plan_digest']
    if (digest(plan) != plan_digest or state['deadline_ts'] != plan['deadline_ts']
            or read_json(paths.state / 'campaign_plan.json') != {'digest': plan_digest, 'plan': plan}):
        raise RuntimeError('cannot recover final evaluation: campaign plan or deadline changed')
    saved = read_json(paths.state / 'selection.json') or {}
    selection = saved.get('selection') or {}
    if (not selection or saved != state['selection'] or digest(selection) != saved.get('digest')
            or selection.get('plan_digest') != plan_digest or selection.get('data_digest') != plan['data_digest']):
        raise RuntimeError('cannot recover final evaluation: frozen selection or dataset identity changed')
    if any(gpu['job'] is not None for gpu in state['gpus'].values()):
        raise RuntimeError('cannot recover final evaluation while GPU jobs are still active')

    roster = selection['roster']
    specs = {f'final:{name}': {'entry': entry} for name, entry in roster.items()}
    specs['profile:final'] = {'final': True, 'entries': roster}
    for role in ('accuracy', 'efficiency'):
        if selection[role]:
            specs[f'export:{role}'] = {'entry': roster[selection[role]], 'role': role}
    jobs = state['jobs']
    if any(job['state'] not in TERMINAL for jid, job in jobs.items() if jid not in specs):
        raise RuntimeError('cannot recover final evaluation with unfinished earlier jobs')
    retried = {}
    for jid, expected in specs.items():
        job = jobs.get(jid)
        if (not job or job['kind'] != jid.split(':', 1)[0] or job['state'] not in TERMINAL | {'queued'}
                or job['spec'].get('selection') != saved['digest'] or job['spec'].get('data_digest') != plan['data_digest']
                or any(job['spec'].get(key) != value for key, value in expected.items())):
            raise RuntimeError(f'cannot recover final evaluation: invalid frozen job {jid}')
        if job['state'] in ('failed', 'cancelled', 'skipped'):
            retried[jid] = job.get('note', '')
    if at >= job_deadline(state, jobs['profile:final']):
        raise RuntimeError('the original campaign deadline leaves no time for final evaluation')

    for jid in retried:
        jobs[jid].update(state='queued', not_before=at, pid=None, gpu=None, exit_code=None,
                         started_ts=None, ended_ts=None, note='', kill_sent=False)
    state.setdefault('final_recoveries', []).append({'at': at, 'code_digest': evaluator_code,
                                                     'selection_digest': saved['digest'], 'requeued': retried,
                                                     'prior_phase': state['phase'], 'reason': state.get('abort_reason')})
    state.pop('abort_reason', None)
    state.pop('identity_uncertain_since', None)
    state['phase'] = 'running'


def _advance(paths, state, at):
    if state['stage'] == 'matched training' and terminal(state, {'teacher', 'train', 'fit', 'dev'}):
        _pick_continuations(paths, state, at)
    if state['stage'] == 'sustained optimization' and terminal(state, {'train', 'dev'}):
        _selection_profiles(state, at)
    if state['stage'] == 'development selection profiling' and terminal(state, {'profile'}):
        _freeze_selection(paths, state, at)
        if state['selection'] is None:
            state['stage'] = 'writing paper artifacts'
    if state['stage'] == 'final evaluation' and terminal(state, {'final', 'profile', 'export'}):
        state['stage'] = 'writing paper artifacts'
    if state['stage'] == 'writing paper artifacts':
        _worker(state, 'paper', 'final', at, priority=200, state_path=str(paths.campaign))
        paper = state['jobs']['paper:final']
        if paper['state'] in TERMINAL:
            ok = paper['state'] == 'done' and state.get('paper', {}).get('complete')
            state['phase'] = 'complete' if ok else 'incomplete'
            state['finished'] = now()
            if not ok and not state.get('abort_reason'):
                state['abort_reason'] = 'one or more required research results are incomplete; see paper_artifacts and worker logs'


def decide(paths, state, observation, at):
    """One recoverable scheduling cycle. GPU assignment is one independent process per physical device."""
    if state['phase'] != 'running':
        return []
    if observation.get('resource_error') or digest(state['plan']) != state['plan_digest']:
        state.update(phase='failed', abort_reason=str(observation.get('resource_error') or 'campaign plan changed'))
        return []
    for jid, outcome in observation.get('finished', {}).items():
        _finish(paths, state, state['jobs'][jid], outcome, at)
    if state['phase'] != 'running':
        return []
    unresolved = observation.get('unresolved') or {}
    if unresolved:
        since = state.setdefault('identity_uncertain_since', {})
        for jid in list(since):
            if jid not in unresolved:
                del since[jid]
        for jid in unresolved:
            since.setdefault(jid, at)
        expired = {jid: reason for jid, reason in unresolved.items() if at - since[jid] >= IDENTITY_RECHECK_SECONDS}
        if expired:
            state.update(phase='failed', abort_reason=str(expired))
        return []
    state.pop('identity_uncertain_since', None)
    effects = []
    for job in state['jobs'].values():
        deadline = job_deadline(state, job)
        if job['state'] == 'running' and at > deadline and not job.get('kill_sent'):
            job['kill_sent'] = True
            effects.append({'op': 'kill', 'job': job['id'], 'reason': 'allocated deadline reached'})
        if job['state'] == 'queued':
            dead = [dep for dep in job['deps'] if state['jobs'][dep]['state'] in ('failed', 'skipped', 'cancelled')]
            if dead or at >= deadline:
                job.update(state='skipped', note=f'prerequisite {dead[0]} failed' if dead else 'allocated deadline reached')
    _advance(paths, state, at)
    if at >= state['deadline_ts'] and state['phase'] == 'running':
        state.update(phase='incomplete', abort_reason='campaign wall-clock budget expired')
        return effects
    free = [int(index) for index, entry in state['gpus'].items() if entry['job'] is None
            and at >= entry.get('blocked_until', 0) and int(index) not in observation.get('foreign_gpus', [])]
    queue = sorted(state['jobs'].values(), key=lambda job: (-job['prio'], job['created_ts']))
    for job in queue:
        if job['state'] != 'queued' or at < job.get('not_before', 0) or not all(v4.job_done(state, dep) for dep in job['deps']):
            continue
        gpu_id = None
        if job['needs_gpu']:
            choices = free[:]
            if job['spec'].get('pinned_gpu'):
                if job.get('profile_device') is not None:
                    choices = [i for i in choices if i == job['profile_device']]
            if not choices:
                continue
            gpu_id = choices[0]
            free.remove(gpu_id)
            state['gpus'][str(gpu_id)]['job'] = job['id']
            if job['spec'].get('pinned_gpu'):
                job['profile_device'] = gpu_id
        job.pop('kill_ts', None)
        job.update(state='running', gpu=gpu_id, pid=None, started_ts=at, attempts=job['attempts'] + 1,
                   gpu_uuid=(observation.get('gpu_details', {}).get(gpu_id) or {}).get('uuid'),
                   launch_token=uuid.uuid4().hex, kill_sent=False)
        effects.append({'op': 'spawn', 'job': job['id'], 'gpu': gpu_id})
    return effects


def command(paths, state, job):
    jd = paths.job(job['id'].replace(':', '_'))
    py = v4.python_exe(paths)
    deadline = str(job_deadline(state, job))
    if job['kind'] == 'train':
        candidate = state['candidates'][job['name']]
        cmd = [py, '-m', 'depthModelMax.v5.train', '--config', candidate['config_path'], '--run-dir', str(jd),
               '--deadline-ts', deadline, '--checkpoint-limit-gib', str(CHECKPOINT_LIMIT_GIB)]
        parent = candidate.get('parent')
        if parent:
            cmd += ['--parent', parent['path'], '--parent-digest', parent['digest']]
        return cmd + job['extra_args']
    spec_path = jd / 'job.json'
    record = {**job, 'deadline_ts': float(deadline), 'spec': {**job['spec'], 'deadline_ts': float(deadline)}}
    write_json(spec_path, record)
    return [py, '-m', 'depthModelMax.v5.worker', str(spec_path)]


class Supervisor(v4.Supervisor):
    """V4 observations, liveness, locks, GPU reservation and signal-safe shutdown."""

    def spawn(self, state, jid, gpu_index):
        job = state['jobs'][jid]
        directory = self.P.job(jid.replace(':', '_'))
        directory.mkdir(parents=True, exist_ok=True)
        cmd = command(self.P, state, job)
        env = v4.child_env(self.P, gpu_index, job.get('gpu_uuid'))
        if gpu_index is None:
            env.update(CUDA_VISIBLE_DEVICES='', MAX_GPU_IDS='', MAX_GPU_UUIDS='')
        env['V4_LAUNCH_TOKEN'] = job['launch_token']
        env['V4_LAUNCH_RECEIPT'] = str(directory / f'launch-{job["launch_token"]}.json')
        with (directory / f'attempt{job["attempts"]}.log').open('ab') as sink:
            proc = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.children[jid] = proc
        job['pid'] = proc.pid
        event(self.P, 'spawn', f'{jid} on GPU {gpu_index if gpu_index is not None else "CPU"} (pid {proc.pid})')

    def execute(self, state, effects):
        for effect in effects:
            jid = effect['job']
            if effect['op'] == 'kill':
                self.kill(jid, effect['reason'], state)
                continue
            try:
                self.spawn(state, jid, effect['gpu'])
            except (OSError, ValueError) as error:
                job = state['jobs'][jid]
                if effect['gpu'] is not None:
                    state['gpus'][str(effect['gpu'])]['job'] = None
                job.update(state='queued' if job['attempts'] < MAX_ATTEMPTS else 'failed', pid=None, gpu=None,
                           not_before=time.time() + 60, note=f'worker launch failed: {error}')
                event(self.P, 'spawn_failed', f'{jid}: {error}')

    def _run_loop(self, state):
        write_json(self.P.state / 'supervisor.json', {'pid': os.getpid(), 'started': now()})
        while state['phase'] == 'running' and not self.stop_flag:
            if (self.P.requests / 'stop').is_file():
                self.stop_flag = True
                break
            obs = self.observe(state)
            effects = decide(self.P, state, obs, time.time())
            self.save(state)  # persist session identity before starting workers
            self.execute(state, effects)
            self.save(state)
            if state['phase'] == 'running':
                time.sleep(POLL_SECONDS)
        return self.shutdown(state)

    def shutdown(self, state):
        stopping = self.stop_flag and state['phase'] == 'running'
        active = {jid for jid, job in state['jobs'].items() if job['state'] == 'running'}
        for jid in active:
            self.kill(jid, 'V5 supervisor is stopping', state)
        end = time.time() + 200
        while active and time.time() < end:
            observed = self.observe(state)
            for jid in active & observed['finished'].keys():
                job = state['jobs'][jid]
                if stopping:
                    if job['gpu'] is not None:
                        state['gpus'][str(job['gpu'])]['job'] = None
                    if job['needs_gpu'] and job.get('started_ts'):
                        job['gpu_seconds'] += max(0., time.time() - job['started_ts'])
                    job.update(state='queued', pid=None, gpu=None, attempts=max(0, job['attempts'] - 1))
                else:
                    _finish(self.P, state, job, observed['finished'][jid], time.time())
                    if job['state'] == 'queued':
                        job.update(state='cancelled', note='campaign stopped')
            active = {jid for jid in active if state['jobs'][jid]['state'] == 'running'}
            if active:
                time.sleep(2)
        if active:
            state.update(phase='failed', abort_reason=f'worker process identity unresolved during shutdown: {sorted(active)}')
        elif stopping:
            state['phase'] = 'stopped'
        (self.P.requests / 'stop').unlink(missing_ok=True)
        self.save(state)
        self.lock.release()
        return 0 if state['phase'] in ('stopped', 'complete') else 1


def main(argc: int, *argv: str) -> int:
    if sys.platform != 'linux':
        return 2
    return Supervisor(Paths()).run()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
