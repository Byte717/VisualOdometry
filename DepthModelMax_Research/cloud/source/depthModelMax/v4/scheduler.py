"""Autonomous experiment scheduler: one controlling process owns the plan, the GPUs and the deadline.

Split in two layers so the policy is testable without a GPU:

* ``decide`` (pure on a plain state dict): creates jobs when their prerequisites are met, assigns queued jobs to free
  GPUs, applies the early-rejection / promotion / time rules, classifies finished jobs and returns EFFECTS
  (spawn / kill / reject-file) for the IO layer;
* ``Supervisor`` (IO): spawns workers (own session, GPU environment), reaps them, observes results, persists
  ``campaign.json`` atomically, rewrites the consolidated report, handles SIGTERM / ``stop`` requests, adopts workers
  that survived a supervisor restart.

Staged elimination (all decisions on development-validation data):
  bench (6 pretrained) + A0/A0S baselines -> teacher cache -> A1 (calibration) -> A2, A3 (distillation) -> extend the
  best (controlled fine-tuning) -> A3c, A4, A5, A6 from the best parent (matched steps) -> A7 (ViT-S) -> select -> held-out
  test (one shot) -> export -> report. A candidate that fails is recorded and its dependents are skipped; the campaign
  always reaches a valid final state with the best eligible model, even if every learned candidate loses.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config as C
from . import gpu
from . import plan as PL
from .integrity import checkpoint_outcome, finalization_status
from . import lifecycle
from .storage import check_campaign_budget
from .common import (EXIT_DATA, EXIT_FAILED, EXIT_GPU_BUSY, EXIT_INTERRUPTED, EXIT_NONFINITE, EXIT_OK, EXIT_OOM, EXIT_REJECTED, EXIT_STORAGE,
                     FileLock, Paths, event, gpu_env, json_hash, now, nvidia_inventory, pid_alive, process_matches, read_json,
                     tail_jsonl, v2_claims, v3_claims, write_json)

TERMINAL_JOB = ('done', 'failed', 'skipped', 'cancelled')
HOUR = 3600.0
POLL_S = 20.0
CAND_TERMINAL = ('evaluated', 'rejected', 'failed', 'skipped', 'parent_fallback', 'no_improvement')
PARENT_POOL = ('A3ft', 'A3', 'A2ft', 'A2', 'A1')
STAGE2 = ('A2', 'A3')


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def new_state(P: Paths, ccfg: C.CampaignConfig, steps: C.StepPlan, now_ts: float, teacher_candidates: List[str],
              timings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    total = ccfg.budget_hours * HOUR
    from . import registry
    excluded = {cid: {'excluded': 'EXCLUDED by campaign model scope'} for cid in registry.REGISTRY if cid not in ccfg.enabled_models}
    return {'version': 1, 'created': now(), 'started_ts': now_ts, 'deadline_ts': now_ts + total,
            'train_end_ts': now_ts + total - ccfg.final_reserve_hours * HOUR,
            'select_by_ts': now_ts + total - 0.5 * ccfg.final_reserve_hours * HOUR,
            'phase': 'running', 'campaign': ccfg.to_dict(), 'steps': json.loads(json.dumps(steps.__dict__)), 'timings': timings or {},
            'model_scope_digest': model_scope_digest(ccfg), 'teacher_candidates': list(ccfg.teacher_order), 'teacher': 'pending',
            'jobs': {}, 'candidates': {}, 'bench': excluded, 'dev': {},
            'parents': {}, 'decisions': [], 'comparisons': {}, 'selection': None, 'verdict': None, 'tests': {}, 'exports': {},
            'gpus': {str(i): {'job': None, 'blocked_until': 0.0} for i in ccfg.gpus}, 'attempt_log': []}


def model_scope_digest(ccfg: C.CampaignConfig) -> str:
    return json_hash({'enabled_models': ccfg.enabled_models, 'benchmarks': ccfg.benchmark_candidates, 'teachers': ccfg.teacher_order})


def decision(state: Dict[str, Any], text: str, now_ts: float, **data: Any) -> None:
    state['decisions'].append({'time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now_ts)), 'text': text, **data})


def add_job(state: Dict[str, Any], kind: str, name: str, now_ts: float, deps: Optional[List[str]] = None, prio: int = 50, est_s: float = 1800.0,
            gpu: bool = True, **spec: Any) -> Optional[str]:
    jid = f'{kind}:{name}'
    if jid in state['jobs']:
        return None
    state['jobs'][jid] = {'id': jid, 'kind': kind, 'name': name, 'deps': deps or [], 'prio': prio, 'est_s': est_s, 'needs_gpu': gpu,
                          'spec': spec, 'state': 'queued', 'attempts': 0, 'gpu': None, 'pid': None, 'created_ts': now_ts,
                          'started_ts': None, 'ended_ts': None, 'exit_code': None, 'extra_args': [], 'gpu_seconds': 0.0, 'note': ''}
    return jid


def job_done(state: Dict[str, Any], jid: str) -> bool:
    return state['jobs'].get(jid, {}).get('state') == 'done'


def job_terminal(state: Dict[str, Any], jid: str) -> bool:
    return state['jobs'].get(jid, {}).get('state') in TERMINAL_JOB


def cand(state: Dict[str, Any], cid: str) -> Dict[str, Any]:
    return state['candidates'].setdefault(cid, {'status': 'pending', 'reason': '', 'best_ckpt': None, 'run_dir': None})


def set_cand(state: Dict[str, Any], cid: str, status: str, reason: str = '', **kw: Any) -> None:
    c = cand(state, cid)
    c.update(status=status, **kw)
    if reason:
        c['reason'] = reason


def freeze_candidate(P: Paths, state: Dict[str, Any], cfg: C.CandidateConfig) -> Path:
    path = C.freeze(P.configs, cfg)
    cand(state, cfg.id)['config_path'] = str(path)
    cand(state, cfg.id)['digest'] = cfg.digest()
    return path


# ---------------------------------------------------------------------------
# Eligibility / comparisons (development-validation only)
# ---------------------------------------------------------------------------

def dev_entry(state: Dict[str, Any], cid: str) -> Optional[Dict[str, Any]]:
    d = state['dev'].get(cid)
    return d if d and d.get('score') is not None and d['score'] < float('inf') else None


def eligible_vs(state: Dict[str, Any], cid: str, baseline: str, reference: str, ccfg: C.CampaignConfig,
                compare: Optional[Callable[[str, str], Dict[str, Any]]]) -> Dict[str, Any]:
    cached = state['comparisons'].get(f'promo:{cid}:{baseline}:{reference}')
    if cached:
        return cached
    ok, why, info = PL.promote(state['dev'].get(cid) or {}, state['dev'].get(baseline) or {}, state['dev'].get(reference) or {}, ccfg,
                               (lambda: compare(cid, baseline)) if compare else None)
    if baseline != reference:
        check = compare(cid, reference) if compare else {'ok': False, 'why': 'paired reference coverage unavailable'}
        if not check.get('ok'):
            ok = False
            why.append('reference coverage is invalid: ' + str(check.get('why', 'unknown reason')))
    res = {'promoted': ok, 'why_not': why, **info}
    if dev_entry(state, cid) and dev_entry(state, baseline):
        state['comparisons'][f'promo:{cid}:{baseline}:{reference}'] = res
    return res


def best_of(state: Dict[str, Any], ids: List[str], ccfg: C.CampaignConfig, compare, reference: str = 'A0') -> Optional[str]:
    pool = []
    for cid in ids:
        if cand(state, cid)['status'] == 'evaluated' and dev_entry(state, cid):
            parent = state['parents'].get(cid) or reference
            if (eligible_vs(state, cid, reference, reference, ccfg, compare)['promoted'] and
                    eligible_vs(state, cid, parent, reference, ccfg, compare)['promoted']):
                pool.append(cid)
    return min(pool, key=lambda i: state['dev'][i]['score']) if pool else None


# ---------------------------------------------------------------------------
# Stage handlers (create jobs when prerequisites are met)
# ---------------------------------------------------------------------------

def h_start(P: Paths, state: Dict[str, Any], now_ts: float) -> None:
    """Frozen standard candidates + the benchmark / baseline jobs (created once)."""
    if state.get('started_jobs'):
        return
    ccfg = C.campaign_from_dict(state['campaign'])
    steps = C.StepPlan(**state['steps'])
    for cid, cfg in C.standard_candidates(steps, teacher=None).items():
        # the teacher id is set when it is decided; configs are frozen at that point (A0, A1 have no teacher terms)
        if cid in ('A0', 'A1'):
            freeze_candidate(P, state, cfg)
    teachers = state['teacher_candidates']
    order = [t for t in ccfg.benchmark_candidates]
    for i, m in enumerate(order):
        prio = 100 if m == (teachers[0] if teachers else '') else (105 if m == 'moge2_vitb_normal' else 90 - i)
        add_job(state, 'bench', m, now_ts, prio=prio, est_s=1500, model=m)
    add_job(state, 'eval', 'A0', now_ts, prio=110, est_s=900, cid='A0', official=True, student='moge2_vitb_normal')
    if 'moge2_vits_normal' in ccfg.enabled_models:
        add_job(state, 'eval', 'A0S', now_ts, prio=40, est_s=700, cid='A0S', official=True, student='moge2_vits_normal')
    add_job(state, 'train', 'A1', now_ts, prio=80, est_s=state['steps']['stage1'] * state['timings'].get('moge2_vitb_normal', {}).get('step_s', 1.6) + 600,
            cid='A1', parent=None, deadline='train_end')
    set_cand(state, 'A0', 'evaluating')
    set_cand(state, 'A1', 'training')
    state['started_jobs'] = True


def h_teacher(P: Paths, state: Dict[str, Any], now_ts: float, ccfg: C.CampaignConfig) -> None:
    """Decide the teacher (first registry candidate in the preference order whose benchmark loaded), build its cache."""
    if state['teacher'] != 'pending':
        return
    for t in ccfg.teacher_order:
        jid = f'bench:{t}'
        if jid not in state['jobs']:
            continue
        if not job_terminal(state, jid):
            return                                         # an earlier-preference teacher is still being checked
        b = state['bench'].get(t) or {}
        if job_done(state, jid) and b and not b.get('excluded'):
            state['teacher'] = t
            decision(state, f'teacher = {t} (benchmark loaded and passed the forward-pass check)', now_ts)
            n = len(ccfg.gpus)
            for k in range(n):
                add_job(state, 'teacher', f'{t}:{k}of{n}', now_ts, deps=[jid], prio=75, est_s=3600, teacher=t, shard=k, shards=n)
            steps = C.StepPlan(**state['steps'])
            for cid, cfg in C.standard_candidates(steps, teacher=t).items():
                if cid not in ('A0', 'A1'):
                    freeze_candidate(P, state, cfg)
            return
    state['teacher'] = None
    decision(state, 'no teacher available: distillation candidates (A2-A7) are skipped; the campaign continues with A0/A1 and the pretrained baselines', now_ts)
    for cid in ('A2', 'A3', 'A3c', 'A4', 'A5', 'A6', 'A7'):
        set_cand(state, cid, 'skipped', 'no teacher')


def teacher_ready(state: Dict[str, Any]) -> bool:
    t = state['teacher']
    return bool(t) and t != 'pending' and all(job_done(state, j) for j in state['jobs'] if j.startswith('teacher:'))


def train_est(state: Dict[str, Any], steps: int, student: str = 'moge2_vitb_normal') -> float:
    tm = {**PL.DEFAULT_TIMINGS[student], **state['timings'].get(student, {})}
    return steps * tm['step_s'] + (steps / state['steps']['val_every'] + 1) * tm['val_s'] + 300


def add_train(state: Dict[str, Any], cid: str, steps: int, now_ts: float, parent: Optional[str], prio: int, student: str = 'moge2_vitb_normal') -> None:
    deps = [f'teacher:{state["teacher"]}:{k}of{len(state["campaign"]["gpus"])}' for k in range(len(state['campaign']['gpus']))]
    if parent:
        deps.append(f'eval:{parent}')
    add_job(state, 'train', cid, now_ts, deps=deps, prio=prio, est_s=train_est(state, steps, student), cid=cid, parent=parent, deadline='train_end')
    set_cand(state, cid, 'training')
    if parent:
        state['parents'][cid] = parent


def h_stage2(P, state, now_ts, ccfg) -> None:
    if teacher_ready(state) and not state.get('stage2_added'):
        for cid, prio in (('A2', 75), ('A3', 74)):
            add_train(state, cid, state['steps']['stage2'], now_ts, None, prio)
        state['stage2_added'] = True


def h_stage3(P, state, now_ts, ccfg, compare) -> None:
    if state.get('stage3_done') or not state.get('stage2_added'):
        return
    if not all(cand(state, c)['status'] in CAND_TERMINAL for c in STAGE2 + ('A1',)):
        return
    parent = best_of(state, list(STAGE2), ccfg, compare)
    state['stage3_done'] = True
    if parent is None:
        decision(state, 'stage 3 skipped: neither A2 nor A3 beat A0 by the required margin without a domain regression', now_ts,
                 promo={c: eligible_vs(state, c, 'A0', 'A0', ccfg, compare) for c in STAGE2 if dev_entry(state, c)})
        return
    if now_ts + 0.35 * train_est(state, state['steps']['stage3']) > state['train_end_ts']:
        state['time_limited'] = True
        decision(state, f'stage 3 skipped: not enough time left to extend {parent}', now_ts)
        return
    steps = C.StepPlan(**state['steps'])
    parent_cfg = C.load_frozen(Path(cand(state, parent)['config_path']))
    ft = C.derive_stage3(parent_cfg, steps)
    freeze_candidate(P, state, ft)
    decision(state, f'stage 3: {parent} is the best promoted stage-2 candidate (score {state["dev"][parent]["score"]:.4f} vs A0 '
                    f'{state["dev"]["A0"]["score"]:.4f}); extending it as {ft.id}', now_ts)
    add_job(state, 'train', ft.id, now_ts, deps=[f'eval:{parent}'], prio=70, est_s=train_est(state, steps.stage3), cid=ft.id, parent=parent, deadline='train_end')
    state['parents'][ft.id] = parent
    set_cand(state, ft.id, 'training')


def h_stage4(P, state, now_ts, ccfg, compare) -> None:
    if state.get('stage4_done') or not state.get('stage3_done'):
        return
    ft_ids = [c for c in state['candidates'] if c.endswith('ft')]
    if not all(cand(state, c)['status'] in CAND_TERMINAL for c in ft_ids):
        return
    parent = best_of(state, [c for c in PARENT_POOL if c in state['candidates']], ccfg, compare)
    state['stage4_done'] = True
    if parent is None:
        decision(state, 'stage 4 and 5 skipped: no learned candidate beat A0; the strongest eligible pretrained model stays the winner', now_ts)
        for cid in ('A3c', 'A4', 'A5', 'A6', 'A7'):
            set_cand(state, cid, 'skipped', 'no promoted parent')
        state['stage5_done'] = True
        return
    est = train_est(state, state['steps']['stage4'])
    if now_ts + 0.35 * est > state['train_end_ts']:
        state['time_limited'] = True
        decision(state, 'stage 4 skipped: not enough time', now_ts)
        for cid in ('A3c', 'A4', 'A5', 'A6'):
            set_cand(state, cid, 'skipped', 'time')
        return
    state['stage4_parent'] = parent
    decision(state, f'stage 4 parent = {parent} (score {state["dev"][parent]["score"]:.4f}); A3c/A4/A5/A6 use the same parent, steps and trainable groups', now_ts)
    for cid, prio in (('A5', 65), ('A4', 64), ('A6', 63), ('A3c', 62)):
        add_train(state, cid, state['steps']['stage4'], now_ts, parent, prio)


def h_stage5(P, state, now_ts, ccfg, compare) -> None:
    if state.get('stage5_done') or not state.get('stage4_done'):
        return
    if 'moge2_vits_normal' not in ccfg.enabled_models:
        state['stage5_done'] = True
        set_cand(state, 'A7', 'skipped', 'EXCLUDED by campaign model scope')
        decision(state, 'stage 5 excluded: MoGe-2 ViT-S is disabled', now_ts)
        return
    s4 = [c for c in ('A3c', 'A4', 'A5', 'A6') if c in state['candidates']]
    if not all(cand(state, c)['status'] in CAND_TERMINAL for c in s4):
        return
    state['stage5_done'] = True
    pool = [c for c in ('A2', 'A3', 'A2ft', 'A3ft', 'A3c', 'A4', 'A5', 'A6') if c in state['candidates']]
    best = best_of(state, pool, ccfg, compare)
    if best is None:
        decision(state, 'stage 5 skipped: no promoted distillation recipe to compact', now_ts)
        set_cand(state, 'A7', 'skipped', 'no promoted recipe')
        return
    est = train_est(state, state['steps']['stage5'], 'moge2_vits_normal')
    if now_ts + 0.35 * est > state['train_end_ts']:
        state['time_limited'] = True
        decision(state, 'stage 5 skipped: not enough time', now_ts)
        set_cand(state, 'A7', 'skipped', 'time')
        return
    cfg = C.derive_compact(C.load_frozen(Path(cand(state, best)['config_path'])), C.StepPlan(**state['steps']))
    freeze_candidate(P, state, cfg)
    decision(state, f'stage 5: compacting the {best} recipe into the ViT-S student (A7)', now_ts)
    deps = [f'teacher:{state["teacher"]}:{k}of{len(ccfg.gpus)}' for k in range(len(ccfg.gpus))] + ['eval:A0S']
    add_job(state, 'train', 'A7', now_ts, deps=deps, prio=55, est_s=est, cid='A7', parent=None, deadline='train_end')
    set_cand(state, 'A7', 'training')


def pretrained_entries(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Benchmark candidates as selection entries (common protocol, unknown camera: the default deployment mode)."""
    out = {}
    enabled = set(state['campaign']['enabled_models'])
    for m, b in state['bench'].items():
        if m not in enabled:
            out[m] = {'eligible': False, 'why_ineligible': 'EXCLUDED by campaign model scope'}
            continue
        e = (b.get('evals') or {}).get('common/unknown')
        prof = b.get('profile') or {}
        if b.get('excluded'):
            out[m] = {'eligible': False, 'why_ineligible': f'excluded: {b["excluded"]}'}
        elif not e or e.get('score') is None:
            out[m] = {'eligible': False, 'why_ineligible': 'requires known intrinsics (no unknown-camera procedure) or has no development score'}
        else:
            out[m] = {'eligible': True, 'score': e['score'], 'abs_rel_by_domain': e['abs_rel_by_domain'], 'latency_ms': prof.get('latency_ms_median'),
                      'vram_gib': prof.get('peak_vram_gib'), 'flops': prof.get('flops_measured'), 'parameters': prof.get('parameters'), 'kind': 'pretrained'}
    return out


def learned_entries(state: Dict[str, Any], ccfg: C.CampaignConfig, compare) -> Dict[str, Dict[str, Any]]:
    out = {}
    for cid, c in state['candidates'].items():
        d = dev_entry(state, cid)
        if cid in ('A0', 'A0S'):
            continue
        if cid == 'A7' and 'moge2_vits_normal' not in ccfg.enabled_models:
            out[cid] = {'eligible': False, 'why_ineligible': 'EXCLUDED by campaign model scope'}
            continue
        if c['status'] != 'evaluated' or not d:
            out[cid] = {'eligible': False, 'why_ineligible': f'{c["status"]}: {c.get("reason", "")}'.strip(': ')}
            continue
        base = 'A0S' if cid == 'A7' else 'A0'
        ok = eligible_vs(state, cid, base, base, ccfg, compare)
        parent = state['parents'].get(cid) or base
        parent_ok = eligible_vs(state, cid, parent, base, ccfg, compare)
        out[cid] = {'eligible': ok['promoted'] and parent_ok['promoted'], 'why_ineligible': '; '.join(ok['why_not'] + parent_ok['why_not']), 'score': d['score'], 'abs_rel_by_domain': d['abs_rel_by_domain'],
                    'latency_ms': (d.get('profile') or {}).get('latency_ms_median'), 'vram_gib': (d.get('profile') or {}).get('peak_vram_gib'),
                    'flops': (d.get('profile') or {}).get('flops_measured'), 'parameters': (d.get('profile') or {}).get('parameters'), 'kind': 'learned'}
    d = dev_entry(state, 'A0')
    if d:
        out['A0'] = {'eligible': True, 'score': d['score'], 'abs_rel_by_domain': d['abs_rel_by_domain'], 'latency_ms': (d.get('profile') or {}).get('latency_ms_median'),
                     'vram_gib': (d.get('profile') or {}).get('peak_vram_gib'), 'flops': (d.get('profile') or {}).get('flops_measured'),
                     'parameters': (d.get('profile') or {}).get('parameters'), 'kind': 'baseline'}
    return out


def learned_done(state: Dict[str, Any]) -> bool:
    return all(c['status'] in CAND_TERMINAL for cid, c in state['candidates'].items() if cid not in ('A0',)) and all(
        job_terminal(state, j) for j in state['jobs'] if j.split(':')[0] in ('bench', 'train', 'eval', 'teacher'))


def h_select(P, state, now_ts, ccfg, compare) -> None:
    """Freeze the selection (development data only), then queue the one-shot held-out evaluations and exports."""
    if state.get('selection'):
        return
    waiting = learned_done(state)
    if not waiting and now_ts < state['select_by_ts']:
        return
    if not waiting:                                        # out of time: cancel what is still pending, select with what exists
        state['time_limited'] = True
        for jid, j in state['jobs'].items():
            if j['kind'] in ('train', 'eval', 'teacher', 'bench') and j['state'] in ('queued',):
                j.update(state='cancelled', note='selection deadline reached')
        decision(state, 'selection deadline reached: selecting among completed evaluations', now_ts)
        if any(j['kind'] in ('train', 'eval', 'bench', 'teacher') and j['state'] == 'running' for j in state['jobs'].values()) and now_ts < state['deadline_ts'] - 0.25 * ccfg.final_reserve_hours * HOUR:
            return                                         # let running evaluations finish, bounded by the hard deadline
    entries = {**pretrained_entries(state), **learned_entries(state, ccfg, compare)}
    sel = PL.select_winners(entries, ccfg, compare=compare)
    ref = None
    eligible = set(sel.get('eligible') or ()) if sel.get('accuracy') and sel.get('efficiency') else set()
    pre = {k: v for k, v in entries.items() if k in eligible and v.get('kind') == 'pretrained'}
    if pre:
        ref = min(pre, key=lambda k: pre[k]['score'])
    sel['strongest_pretrained'] = ref
    sel['student_baseline'] = 'A0' if 'A0' in eligible and dev_entry(state, 'A0') else None
    sel['frozen_at'] = now()
    sel['dev_scores'] = {k: v.get('score') for k, v in entries.items()}
    sel['digest'] = json_hash({k: v for k, v in sel.items() if k != 'frozen_at'})
    state['selection'] = sel
    state['verdict'] = PL.hypothesis_verdict(state['dev'], compare) if compare else None
    write_json(P.state / 'selection.json', {'selection': sel, 'verdict': state['verdict'], 'entries': entries})
    decision(state, f'selection frozen: accuracy winner {sel["accuracy"]}, efficiency winner {sel["efficiency"]}; held-out test is now unlocked', now_ts, selection=sel)
    tags = []
    for k in ('accuracy', 'efficiency', 'student_baseline', 'strongest_pretrained'):
        if sel.get(k) and sel[k] not in tags:
            tags.append(sel[k])
    for i, tag in enumerate(tags):
        add_job(state, 'test', tag, now_ts, prio=50 - i, est_s=2400, tag=tag, selection_digest=sel['digest'])
    for role in ('accuracy', 'efficiency'):
        w = sel.get(role)
        if w:
            add_job(state, 'export', f'{role}:{w}', now_ts, deps=[f'test:{w}'], prio=60, est_s=600, tag=w, role=role)


def h_finish(P, state, now_ts, ccfg) -> None:
    if state['phase'] != 'running' or not state.get('selection'):
        return
    # Do not stop or finalize while a worker (including a signalled one) remains alive.
    if any(j['state'] == 'running' for j in state['jobs'].values()):
        return
    result = finalization_status(state, now_ts)
    if result['phase'] != 'waiting':
        state['phase'] = result['phase']
        if state['phase'] != 'finalizing':
            state['abort_reason'] = result['reason']
        decision(state, f'finalization status: {state["phase"]}: {result["reason"]}', now_ts)


# ---------------------------------------------------------------------------
# Job outcomes
# ---------------------------------------------------------------------------

def classify(job: Dict[str, Any], exit_code: Optional[int], result: Optional[Dict[str, Any]]) -> str:
    """done | busy | retry | failed | rejected | fatal (data integrity)."""
    if exit_code == EXIT_OK and result is not None and result.get('status') in ('ok', 'finished'):
        return 'done'
    if exit_code == EXIT_REJECTED or (result or {}).get('status') == 'rejected':
        return 'rejected'
    if exit_code == EXIT_DATA:
        return 'fatal'
    if exit_code == EXIT_STORAGE:
        return 'resource'
    if exit_code == EXIT_NONFINITE:
        return 'failed'
    if exit_code == EXIT_GPU_BUSY:
        return 'busy'
    if exit_code == EXIT_INTERRUPTED:
        st = (result or {}).get('status')
        return 'done' if st == 'budget' else 'retry'
    if exit_code in (EXIT_OOM, EXIT_FAILED, None):
        return 'retry'
    return 'retry'


def escalate(job: Dict[str, Any], exit_code: Optional[int]) -> None:
    """Memory-relief escalation for retried training jobs (same effective batch, resumable)."""
    if job['kind'] != 'train' or exit_code != EXIT_OOM:
        return
    if '--grad-checkpointing' not in job['extra_args']:
        job['extra_args'].append('--grad-checkpointing')
    elif '--micro-batch' not in job['extra_args']:
        job['extra_args'] += ['--micro-batch', '1']


def on_finished(state: Dict[str, Any], jid: str, exit_code: Optional[int], result: Optional[Dict[str, Any]], now_ts: float,
                ccfg: C.CampaignConfig) -> None:
    j = state['jobs'][jid]
    j['exit_code'] = exit_code
    j['ended_ts'] = now_ts
    verdict = classify(j, exit_code, result)
    if j.get('started_ts') and verdict != 'busy':
        j['gpu_seconds'] += max(0.0, now_ts - j['started_ts']) if j['needs_gpu'] else 0.0
    if j.get('gpu') is not None:
        g = state['gpus'].get(str(j['gpu']))
        if g and g['job'] == jid:
            g['job'] = None
    state['attempt_log'].append({'job': jid, 'attempt': j['attempts'], 'exit_code': exit_code, 'verdict': verdict, 'time': now()})
    kind, name = j['kind'], j['name']
    if verdict == 'busy':
        j['busy_requeues'] = j.get('busy_requeues', 0) + 1
        j.update(state='queued', pid=None, gpu=None, attempts=max(0, j['attempts'] - 1),
                 not_before=now_ts + POLL_S,
                 note=(result or {}).get('message') or 'GPU temporarily unavailable; waiting for a free device')
        return
    if verdict == 'resource':
        state['phase'] = 'incomplete'
        state['abort_reason'] = f'{jid}: storage reserve, quota, or filesystem exhausted'
        j['state'] = 'failed'
        return
    if verdict == 'fatal':
        state['phase'] = 'failed'
        state['abort_reason'] = f'{jid}: data integrity failure (exit {EXIT_DATA}): {(result or {}).get("message", "see the job log")}'
        j['state'] = 'failed'
        return
    if verdict == 'retry':
        if j['attempts'] >= ccfg.max_attempts:
            j['state'] = 'failed'
            j['note'] = f'gave up after {j["attempts"]} attempts (last exit {exit_code})'
            _after_failure(state, j, now_ts)
            return
        escalate(j, exit_code)
        j.update(state='queued', pid=None, gpu=None)
        return
    if verdict == 'failed':
        j['state'] = 'failed'
        j['note'] = f'exit {exit_code}'
        _after_failure(state, j, now_ts)
        return
    j['state'] = 'done' if verdict == 'done' else 'done'
    j['result_status'] = (result or {}).get('status', verdict)
    summary = result or {}
    if kind == 'bench':
        state['bench'][name] = summary
        e = (summary.get('evals') or {}).get('common/unknown')
        if e and e.get('score') is not None:
            state['dev'][name] = {'score': e['score'], 'abs_rel_by_domain': e['abs_rel_by_domain'], 'profile': summary.get('profile'),
                                  'per_image_path': e.get('per_image_path'), 'kind': 'pretrained'}
    elif kind == 'eval':
        state['dev'][summary.get('cid', name)] = summary
        set_cand(state, summary.get('cid', name), 'evaluated')
    elif kind == 'train':
        cid = j['spec']['cid']
        c = cand(state, cid)
        c['run_dir'] = summary.get('run_dir')
        c['best_ckpt'] = summary.get('best_checkpoint')
        c['train_result'] = {k: summary.get(k) for k in ('status', 'step', 'total_steps', 'best_score', 'best_step', 'best_role', 'optimization_occurred', 'parent', 'gpu_seconds')}
        if verdict == 'rejected':
            set_cand(state, cid, 'rejected', j.get('reject_reason', 'rejected by the early-stopping rule'))
            j['state'] = 'done'
        elif checkpoint_outcome(summary) == 'failed':
            set_cand(state, cid, 'failed', 'finished without a verified, consistently labeled checkpoint')
        elif checkpoint_outcome(summary) == 'parent_fallback':
            set_cand(state, cid, 'parent_fallback', 'best checkpoint is step zero; retain the parent or pretrained baseline')
        else:
            set_cand(state, cid, 'evaluating')
            add_job(state, 'eval', cid, now_ts, prio=85, est_s=1100, cid=cid, checkpoint=c['best_ckpt'], official=False)
    elif kind == 'test':
        state['tests'][name] = summary
    elif kind == 'export':
        state['exports'][name] = summary


def _after_failure(state: Dict[str, Any], j: Dict[str, Any], now_ts: float) -> None:
    kind = j['kind']
    if kind == 'train':
        set_cand(state, j['spec']['cid'], 'failed', j['note'])
    elif kind == 'eval':
        set_cand(state, j['spec'].get('cid', j['name']), 'failed', f'evaluation failed: {j["note"]}')
    elif kind == 'bench':
        state['bench'].setdefault(j['name'], {'excluded': f'benchmark job failed: {j["note"]}'})
        j['state'] = 'done'                                   # the exclusion is the (valid) outcome of this job
    elif kind == 'teacher':
        state['teacher_failed'] = True
        decision(state, f'teacher cache job {j["id"]} failed: {j["note"]}', now_ts)
        for cid in ('A2', 'A3', 'A3c', 'A4', 'A5', 'A6', 'A7'):
            if cand(state, cid)['status'] in ('pending', 'training'):
                set_cand(state, cid, 'skipped', 'teacher cache failed')
        for jid2, j2 in state['jobs'].items():
            if j2['state'] == 'queued' and any(d == j['id'] for d in j2['deps']):
                j2.update(state='skipped', note='teacher cache failed')


# ---------------------------------------------------------------------------
# decide
# ---------------------------------------------------------------------------

def decide(P: Paths, state: Dict[str, Any], obs: Dict[str, Any], now_ts: float, compare: Optional[Callable[[str, str], Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """One scheduling step. Mutates ``state``; returns effects for the IO layer: spawn / kill / reject."""
    ccfg = C.campaign_from_dict(state['campaign'])
    effects: List[Dict[str, Any]] = []
    if state['phase'] in ('done', 'aborted', 'stopped', 'complete', 'incomplete', 'failed', 'finalizing'):
        return effects
    if C.validate_campaign(ccfg) or state.get('model_scope_digest') != model_scope_digest(ccfg):
        state['phase'] = 'failed'
        state['abort_reason'] = 'campaign model scope is invalid or changed after planning'
        for jid, j in state['jobs'].items():
            if j['state'] == 'running' and j.get('pid'):
                effects.append({'op': 'kill', 'job': jid, 'reason': state['abort_reason']})
        return effects
    if obs.get('resource_error'):
        state['phase'] = 'incomplete'
        state['abort_reason'] = 'campaign storage budget: ' + str(obs['resource_error'])
        for jid, j in state['jobs'].items():
            if j['state'] == 'running' and j.get('pid'):
                effects.append({'op': 'kill', 'job': jid, 'reason': state['abort_reason']})
        return effects
    if obs.get('unresolved'):
        state['phase'] = 'failed'
        state['abort_reason'] = 'unresolved worker identity: ' + str(obs['unresolved'])
        for jid, j in state['jobs'].items():
            if j['state'] == 'running' and j.get('pid'):
                effects.append({'op': 'kill', 'job': jid, 'reason': state['abort_reason']})
        return effects
    # 1. outcomes of finished workers
    for jid, o in list(obs.get('finished', {}).items()):
        if state['jobs'].get(jid, {}).get('state') == 'running':
            on_finished(state, jid, o.get('exit_code'), o.get('result'), now_ts, ccfg)
    if state['phase'] in ('aborted', 'failed', 'incomplete'):
        for jid, j in state['jobs'].items():
            if j['state'] == 'running':
                effects.append({'op': 'kill', 'job': jid, 'reason': state['abort_reason']})
        return effects
    # 2. stage handlers
    h_start(P, state, now_ts)
    h_teacher(P, state, now_ts, ccfg)
    h_stage2(P, state, now_ts, ccfg)
    h_stage3(P, state, now_ts, ccfg, compare)
    h_stage4(P, state, now_ts, ccfg, compare)
    h_stage5(P, state, now_ts, ccfg, compare)
    h_select(P, state, now_ts, ccfg, compare)
    h_finish(P, state, now_ts, ccfg)
    # 3. early rejection / deadlines of running jobs
    for jid, j in state['jobs'].items():
        if j['state'] != 'running':
            continue
        if j['kind'] == 'train' and not j.get('reject_sent'):
            rows = obs.get('val_rows', {}).get(jid, [])
            rej, why = PL.should_reject(rows, _planned_steps(state, j), ccfg)
            if rej:
                j['reject_sent'], j['reject_reason'] = True, why
                effects.append({'op': 'reject', 'job': jid, 'reason': why})
                decision(state, f'{j["spec"]["cid"]} rejected early: {why}', now_ts)
        limit = max(j['est_s'] * 3, 1800)
        if j['kind'] != 'train' and j.get('started_ts') and now_ts - j['started_ts'] > limit and not j.get('kill_sent'):
            j['kill_sent'] = True
            effects.append({'op': 'kill', 'job': jid, 'reason': f'exceeded {limit / 60:.0f} min (3x its estimate)'})
        if now_ts > state['deadline_ts'] and not j.get('kill_sent'):
            j['kill_sent'] = True
            effects.append({'op': 'kill', 'job': jid, 'reason': 'global deadline reached'})
    # 4. skip queued jobs that can no longer run
    for jid, j in state['jobs'].items():
        if j['state'] != 'queued':
            continue
        dead = [d for d in j['deps'] if state['jobs'].get(d, {}).get('state') in ('failed', 'skipped', 'cancelled')]
        if dead:
            j.update(state='skipped', note=f'prerequisite {dead[0]} did not complete')
            if j['kind'] == 'train':
                set_cand(state, j['spec']['cid'], 'skipped', j['note'])
            elif j['kind'] == 'eval':
                set_cand(state, j['spec'].get('cid', j['name']), 'skipped', j['note'])
        elif j['kind'] == 'train' and now_ts + 0.35 * j['est_s'] > state['train_end_ts']:
            state['time_limited'] = True
            j.update(state='skipped', note='not enough time before the training deadline')
            set_cand(state, j['spec']['cid'], 'skipped', j['note'])
        elif now_ts > state['deadline_ts']:
            j.update(state='cancelled', note='global deadline reached')
    # 5. assign queued jobs to free GPUs (priority order, no GPU shared)
    free = [int(g) for g, v in state['gpus'].items() if v['job'] is None and v.get('blocked_until', 0) <= now_ts and int(g) not in obs.get('foreign_gpus', [])]
    queued = sorted((j for j in state['jobs'].values() if j['state'] == 'queued' and all(job_done(state, d) for d in j['deps'])
                     and j.get('not_before', 0) <= now_ts), key=lambda j: (-j['prio'], j['created_ts']))
    for j in queued:
        if not free:
            break
        g = free.pop(0)
        j.update(state='running', gpu=g, pid=None, started_ts=now_ts, attempts=j['attempts'] + 1,
                 gpu_uuid=(obs.get('gpu_details', {}).get(g) or {}).get('uuid'),
                 launch_token=uuid.uuid4().hex, kill_sent=False, reject_sent=False)
        j.pop('kill_ts', None)                              # a respawned worker must not inherit the previous kill's SIGKILL timer
        state['gpus'][str(g)]['job'] = j['id']
        effects.append({'op': 'spawn', 'job': j['id'], 'gpu': g})
    # 6. hard stop of the whole campaign
    if now_ts > state['deadline_ts'] and not any(j['state'] == 'running' for j in state['jobs'].values()) and state['phase'] == 'running':
        state['phase'] = 'incomplete'
        state['finished'] = now()
        decision(state, 'global deadline reached: required work may be incomplete', now_ts)
    return effects


def _planned_steps(state: Dict[str, Any], j: Dict[str, Any]) -> int:
    cid = j['spec']['cid']
    cfgp = state['candidates'].get(cid, {}).get('config_path')
    try:
        return C.load_frozen(Path(cfgp)).train.steps
    except (OSError, TypeError, ValueError, RuntimeError):
        return 1000


# ---------------------------------------------------------------------------
# IO layer
# ---------------------------------------------------------------------------

def python_exe(P: Paths) -> str:
    return str(P.python) if P.python.exists() else sys.executable


def child_env(P: Paths, gpu_index: Optional[int], gpu_uuid: Optional[str] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({'MAX_HOME': str(P.home), 'MAX_RUNS': str(P.runs), 'PYTHONUNBUFFERED': '1', 'HF_HOME': str(P.hf), 'TORCH_HOME': str(P.torch_home),
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
                'PYTHONPATH': f'{P.third_party}:{os.environ.get("PYTHONPATH", "")}'.rstrip(':')})
    root = str(Path(__file__).resolve().parents[2])
    env['PYTHONPATH'] = root + os.pathsep + env['PYTHONPATH']
    if gpu_index is not None:
        if not gpu_uuid:
            inv = {g['index']: g for g in nvidia_inventory()}
            gpu_uuid = (inv.get(gpu_index) or {}).get('uuid', '')
        env.update(gpu_env(gpu_index, gpu_uuid))
    return env


def job_command(P: Paths, state: Dict[str, Any], j: Dict[str, Any]) -> List[str]:
    jd = P.job(j['id'].replace(':', '_'))
    py = python_exe(P)
    if j['kind'] == 'train':
        cid = j['spec']['cid']
        cmd = [py, '-m', 'depthModelMax.v4.train', '--config', state['candidates'][cid]['config_path'], '--run-dir', str(jd),
               '--deadline-ts', str(state['train_end_ts']), '--checkpoint-limit-gib', str(state['campaign']['max_checkpoint_gb'])]
        if state['teacher'] and state['teacher'] != 'pending':
            cmd += ['--teacher-cache', str(P.teacher_cache), '--teacher-shards', str(len(state['campaign']['gpus']))]
        parent = j['spec'].get('parent')
        if parent:
            ck = state['candidates'].get(parent, {}).get('best_ckpt')
            digest = state['candidates'].get(parent, {}).get('digest')
            if not ck or not digest:
                raise ValueError(f'{parent}: parent checkpoint or frozen digest is missing')
            cmd += ['--parent-ckpt', str(ck), '--parent-digest', digest]
        return cmd + j['extra_args']
    spec_path = jd / 'job.json'
    write_json(spec_path, {'job': j, 'teacher': state['teacher'], 'candidates': {k: v for k, v in state['candidates'].items()},
                           'selection': state.get('selection'), 'campaign': state['campaign'], 'steps': state['steps'],
                           'dev': {k: {kk: vv for kk, vv in v.items() if kk in ('score', 'abs_rel_by_domain', 'profile')} for k, v in state['dev'].items()},
                           'tests': {k: {kk: vv for kk, vv in v.items() if kk in ('evals', 'primary', 'profile')} for k, v in state['tests'].items()},
                           'parents': state['parents']})
    return [py, '-m', 'depthModelMax.v4.worker', str(spec_path)]


class Supervisor:
    """Owns campaign.json. One instance at a time (flock on campaign.lock)."""

    def __init__(self, P: Paths) -> None:
        self.P = P
        self.lock = FileLock(P.lock)
        self.children: Dict[str, subprocess.Popen] = {}
        self.stop_flag = False
        self._boot_cache: Dict[str, Any] = {}

    # ---- persistence ----
    def load(self) -> Dict[str, Any]:
        return read_json(self.P.campaign, {}) or {}

    def save(self, state: Dict[str, Any]) -> None:
        state['saved'] = now()
        write_json(self.P.campaign, state)

    # ---- observations ----
    def compare_fn(self, state: Dict[str, Any]) -> Callable[[str, str], Dict[str, Any]]:
        from .selection import scene_bootstrap

        def per_image(cid: str):
            path = (state['dev'].get(cid) or {}).get('per_image_path')
            return read_json(Path(path)) if path else None

        def compare(a: str, b: str) -> Dict[str, Any]:
            key = f'boot:{a}:{b}'
            if key in state['comparisons']:
                return state['comparisons'][key]
            pa, pb = per_image(a), per_image(b)
            if not pa or not pb:
                return {'ok': False, 'why': 'per-image results missing'}
            res = scene_bootstrap(pa, pb, C.campaign_from_dict(state['campaign']).bootstrap_resamples, seed=0)
            state['comparisons'][key] = res
            return res
        return compare

    def observe(self, state: Dict[str, Any]) -> Dict[str, Any]:
        obs: Dict[str, Any] = {'finished': {}, 'val_rows': {}, 'foreign_gpus': [], 'unresolved': {}}
        try:
            campaign = state['campaign']
            check_campaign_budget(self.P.runs, self.P.jobs, self.P.teacher_cache,
                                  campaign['max_checkpoint_gb'], campaign['max_teacher_cache_gb'])
        except OSError as error:
            obs['resource_error'] = str(error)
        for jid, j in state['jobs'].items():
            if j['state'] != 'running':
                continue
            jd = self.P.job(jid.replace(':', '_'))
            proc = self.children.get(jid)
            code = proc.poll() if proc is not None else None
            token = j.get('launch_token')
            receipt = read_json(jd / f'launch-{token}.json') if token else None
            pid = (receipt or {}).get('identity', {}).get('pid') or j.get('pid')
            current = lifecycle.linux_identity(pid) if pid else None
            group_exists = lifecycle.group_alive(pid) if pid else False
            if proc is not None and code is not None and not receipt and not group_exists:
                launch_state = 'exited'  # this supervisor observed the child exit before registration
            else:
                launch_state = lifecycle.reconcile_launch(j, receipt, current, group_exists, time.time())
            if launch_state == 'uncertain':
                obs['unresolved'][jid] = 'missing launch receipt or process identity changed; manual process inspection required'
                continue
            if launch_state == 'waiting':
                continue
            if receipt and not j.get('pid'):
                j['pid'] = pid
            alive = launch_state == 'alive'
            if j['kind'] == 'train':
                obs['val_rows'][jid] = [r for r in tail_jsonl(jd / 'metrics.jsonl', 400) if r.get('kind') == 'val']
            if alive and j.get('kill_ts') and time.time() - j['kill_ts'] > 180:
                try:
                    os.killpg(int(j['pid']), signal.SIGKILL)               # SIGTERM was ignored: no orphaned workers
                except (ProcessLookupError, PermissionError, OSError):
                    pass
            if not alive:
                result = read_json(jd / 'result.json')
                if result is not None and result.get('launch_token') != j.get('launch_token'):
                    result = None  # an earlier attempt's result is not evidence for this process
                failure = read_json(jd / 'failure.json')
                if not token or not isinstance(failure, dict) or failure.get('launch_token') != token:
                    failure = None
                if code is None:
                    if failure and isinstance(failure.get('exit_code'), int):
                        code = failure['exit_code']
                    else:
                        code = EXIT_OK if (result and result.get('status') in ('finished', 'ok')) else (
                            EXIT_INTERRUPTED if (result and result.get('status') in ('budget', 'interrupted')) else (EXIT_REJECTED if (result or {}).get('status') == 'rejected' else None))
                if failure and code in (EXIT_GPU_BUSY, EXIT_DATA):
                    result = {'status': 'gpu_busy' if code == EXIT_GPU_BUSY else 'data_integrity',
                              'message': failure.get('message', ''), 'launch_token': token}
                if result is not None:
                    result.setdefault('run_dir', str(jd))
                obs['finished'][jid] = {'exit_code': code, 'result': result}
                self.children.pop(jid, None)
        claims = {**v2_claims(self.P), **v3_claims(self.P)}
        active = {jid: j for jid, j in state['jobs'].items() if j['state'] == 'running' and jid not in obs['finished']}
        own_pids = {j['pid'] for j in active.values() if j.get('pid')}
        owned_devices = {j['gpu'] for j in active.values() if j.get('gpu') is not None}
        details = gpu.snapshot((int(i) for i in state['gpus']), own_pids, owned_devices)
        obs['gpu_details'] = details
        observed_at = time.time()
        for key, entry in state['gpus'].items():
            idx = int(key)
            sample = details[idx]
            if idx in claims:
                status, reason = 'busy', f'claimed by another run: {claims[idx]}'
            elif sample['status'] != 'free':
                status, reason = sample['status'], sample['reason']
            elif entry.get('job') in active:
                status, reason = 'assigned', f'V4 job {entry["job"]}'
            else:
                status, reason = 'free', sample['reason']
            if status in ('busy', 'unknown'):
                obs['foreign_gpus'].append(idx)
            gpu.record_observation(entry, status, reason, sample, observed_at, max_gap_s=2 * POLL_S)
        return obs

    # ---- effects ----
    def spawn(self, state: Dict[str, Any], jid: str, gpu_index: int) -> None:
        j = state['jobs'][jid]
        jd = self.P.job(jid.replace(':', '_'))
        jd.mkdir(parents=True, exist_ok=True)
        cmd = job_command(self.P, state, j)
        log = open(jd / f'attempt{j["attempts"]}.log', 'ab')
        env = child_env(self.P, gpu_index, j.get('gpu_uuid'))
        env['V4_LAUNCH_TOKEN'] = j['launch_token']
        env['V4_LAUNCH_RECEIPT'] = str(jd / f'launch-{j["launch_token"]}.json')
        try:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(Path(__file__).resolve().parents[2]),
                                    start_new_session=True)
            self.children[jid] = proc
            j['pid'] = proc.pid
        finally:
            log.close()
        event(self.P, 'spawn', f'{jid} on GPU {gpu_index} (pid {proc.pid}, attempt {j["attempts"]})')

    def kill(self, jid: str, reason: str, state: Dict[str, Any]) -> None:
        j = state['jobs'][jid]
        pid = (self.children.get(jid).pid if self.children.get(jid) else j.get('pid'))
        j['kill_ts'] = time.time()
        jd = self.P.job(jid.replace(':', '_'))
        receipt = read_json(jd / f'launch-{j.get("launch_token")}.json') or {}
        child = self.children.get(jid)
        owned_child = child is not None and child.pid == pid and child.poll() is None
        verified = receipt.get('token') == j.get('launch_token') and receipt.get('identity') == lifecycle.linux_identity(pid) if pid else False
        if pid and (owned_child or verified):
            try:
                os.kill(int(pid), signal.SIGTERM)                       # the leader only: killing the group takes the DataLoader workers down first and the trainer then exits 1 instead of checkpointing
            except (ProcessLookupError, PermissionError, OSError):
                pass
        event(self.P, 'kill', f'{jid}: {reason}')

    def execute(self, state: Dict[str, Any], effects: List[Dict[str, Any]]) -> None:
        for e in effects:
            try:
                if e['op'] == 'spawn':
                    self.spawn(state, e['job'], e['gpu'])
                elif e['op'] == 'kill':
                    self.kill(e['job'], e['reason'], state)
                elif e['op'] == 'reject':
                    jd = self.P.job(e['job'].replace(':', '_'))
                    jd.mkdir(parents=True, exist_ok=True)
                    (jd / 'STOP_REJECT').write_text(e['reason'])
                    event(self.P, 'reject', f'{e["job"]}: {e["reason"]}')
            except Exception as error:  # noqa: BLE001  a failed spawn must not take the supervisor down: the job is retried
                j = state['jobs'][e['job']]
                event(self.P, 'effect_failed', f'{e}: {type(error).__name__}: {error}')
                if e['op'] == 'spawn':
                    if e['job'] in self.children:
                        state['phase'] = 'failed'
                        state['abort_reason'] = f'worker spawned but launch bookkeeping failed: {error}'
                    else:
                        j.update(state='queued', gpu=None, pid=None)
                        state['gpus'][str(e['gpu'])]['job'] = None
                        state['gpus'][str(e['gpu'])]['blocked_until'] = time.time() + 120

    # ---- main loop ----
    def run(self) -> int:
        if not self.lock.acquire():
            print('another V4 campaign supervisor already holds the lock', file=sys.stderr)
            return 2
        state = self.load()
        if not state:
            print('no campaign state: run `cli run` to create one', file=sys.stderr)
            return 2
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop_flag', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'stop_flag', True))
        try:
            return self._run_loop(state)
        except BaseException as error:  # state/report write failures must not leave known workers running
            state['phase'] = 'failed'
            state['abort_reason'] = f'supervisor failure: {type(error).__name__}: {error}'
            print(state['abort_reason'], file=sys.stderr, flush=True)
            try:
                self.shutdown(state)
            except Exception as cleanup_error:  # preserve the nonzero outcome even when storage is exhausted
                print(f'cleanup/state persistence failed: {cleanup_error}', file=sys.stderr, flush=True)
            finally:
                self.lock.release()
            return 1

    def _run_loop(self, state: Dict[str, Any]) -> int:
        from . import report as R
        (self.P.state / 'supervisor.json').parent.mkdir(parents=True, exist_ok=True)
        write_json(self.P.state / 'supervisor.json', {'pid': os.getpid(), 'started': now()})
        # adopt workers that outlived a previous supervisor; mark their state
        for jid, j in state['jobs'].items():
            if j['state'] == 'running' and not (j.get('pid') and pid_alive(j['pid'])):
                pass                                       # observe() will classify it from its result / absence
        last_report = 0.0
        while True:
            t = time.time()
            if (self.P.requests / 'stop').exists():
                self.stop_flag = True
            if self.stop_flag:
                break
            compare = self.compare_fn(state)
            obs = self.observe(state)
            t = time.time()  # GPU queries can take time; enforce deadlines against the current clock.
            effects = decide(self.P, state, obs, t, compare)
            # Durable intent precedes Popen. A restart with no receipt becomes unresolved, never an automatic retry.
            self.save(state)
            self.execute(state, effects)
            self.save(state)
            if state['phase'] == 'finalizing':
                state['phase'] = 'complete'
                state['finished'] = now()
                if not R.write(self.P, state) or not self.P.report.is_file() or self.P.report.stat().st_size == 0:
                    state['phase'] = 'failed'
                    state['abort_reason'] = 'final report could not be durably written'
                self.save(state)
                break
            if effects or obs['finished'] or t - last_report > 600:
                R.write(self.P, state)
                last_report = t
            if state['phase'] in ('done', 'aborted', 'complete', 'incomplete', 'failed'):
                break
            time.sleep(POLL_S)
        return self.shutdown(state)

    def shutdown(self, state: Dict[str, Any]) -> int:
        from . import report as R
        running = [jid for jid, j in state['jobs'].items() if j['state'] == 'running']
        stopping = state['phase'] == 'running' and self.stop_flag
        if stopping and not running:
            state['phase'] = 'stopped'
            try:
                (self.P.requests / 'stop').unlink()
            except OSError:
                pass
        if running and (stopping or state['phase'] in ('failed', 'aborted', 'incomplete')):
            for jid in running:
                self.kill(jid, 'supervisor stop requested', state)
            end = time.time() + 180
            while time.time() < end:
                observed = self.observe(state)
                if not any(j not in observed['finished'] for j in running):
                    break
                time.sleep(2)
            observed = self.observe(state)
            remaining = [jid for jid in running if jid not in observed['finished']]
            for jid in remaining:
                jb = state['jobs'][jid]
                pid = jb.get('pid')
                receipt = read_json(self.P.job(jid.replace(':', '_')) / f'launch-{jb.get("launch_token")}.json') or {}
                current = lifecycle.linux_identity(pid) if pid else None
                if (pid and receipt.get('token') == jb.get('launch_token') and current is not None and
                        current == receipt.get('identity')):
                    try:
                        os.killpg(int(pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
            end = time.time() + 15
            while remaining and time.time() < end:
                observed = self.observe(state)
                remaining = [jid for jid in running if jid not in observed['finished']]
                if remaining:
                    time.sleep(1)
            for jid in running:
                jb = state['jobs'][jid]
                if jid in remaining:
                    continue  # Never requeue an unverified or surviving process.
                if stopping:
                    jb.update(state='queued', pid=None, gpu=None, attempts=max(0, jb['attempts'] - 1))
                else:
                    jb.update(state='cancelled', pid=None, gpu=None, note='campaign terminated')
                jb.pop('kill_ts', None)
            for g in state['gpus'].values():
                if g['job'] not in remaining:
                    g['job'] = None
            if remaining:
                state['phase'] = 'failed'
                decision(state, f'stop cleanup unresolved for {remaining}; manual process inspection required', time.time())
            elif stopping:
                state['phase'] = 'stopped'
                decision(state, 'stopped on request; `cli run` resumes from the checkpoints under the original deadline', time.time())
            try:
                (self.P.requests / 'stop').unlink()
            except OSError:
                pass
        self.save(state)
        if not R.write(self.P, state) and state['phase'] == 'complete':
            state['phase'] = 'failed'
            state['abort_reason'] = 'final report write failed'
            self.save(state)
        self.lock.release()
        return 0 if state['phase'] in ('complete', 'stopped') else 1


def supervisor_alive(P: Paths) -> Optional[Dict[str, Any]]:
    """The running supervisor's record, or None. Liveness = the campaign flock is held by another process."""
    if FileLock(P.lock).held_by_other():
        return read_json(P.state / 'supervisor.json', {}) or {'pid': None}
    return None
