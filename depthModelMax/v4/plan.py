"""Campaign policy: step plan, early rejection, promotion, winner selection, Pareto frontier, hypothesis verdict.
Pure Python (no torch, no IO): every rule that can stop, promote or select a candidate is a function here, unit tested.

All inputs are DEVELOPMENT-VALIDATION numbers. Nothing here ever sees held-out test results.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import CampaignConfig, StepPlan

HOUR = 3600.0
DEFAULT_TIMINGS = {'moge2_vitb_normal': {'step_s': 1.6, 'val_s': 150.0}, 'moge2_vits_normal': {'step_s': 0.8, 'val_s': 110.0}}

# Fraction of the training window given to each stage.
STAGE_FRACTIONS = {'stage1': 0.04, 'stage2': 0.24, 'stage3': 0.22, 'stage4': 0.32, 'stage5': 0.18}
STAGE_STUDENT = {'stage1': 'moge2_vitb_normal', 'stage2': 'moge2_vitb_normal', 'stage3': 'moge2_vitb_normal',
                 'stage4': 'moge2_vitb_normal', 'stage5': 'moge2_vits_normal'}
STAGE_ROUNDS = {'stage1': 1, 'stage2': 1, 'stage3': 1, 'stage4': 2, 'stage5': 1}
STAGE_JOBS = {'stage1': 1, 'stage2': 2, 'stage3': 1, 'stage4': 4, 'stage5': 1}


def plan_steps(window_s: float, timings: Dict[str, Dict[str, float]], safety: float = 0.92, val_every: int = 250,
               fractions: Optional[Dict[str, float]] = None, min_steps: int = 500, concurrency: int = 2) -> StepPlan:
    """Steps per stage that fit ``window_s`` seconds of training time.

    A stage gets ``fraction * window * safety`` seconds per job round; a step costs ``step_s`` plus its share of the
    validations (``val_s`` every ``val_every`` steps). Counts are multiples of ``val_every``, at least ``min_steps``
    (rounded up to one validation interval) so every stage is meaningful even on a short budget; the campaign deadline
    still bounds the wall clock because trainers stop at it."""
    if concurrency < 1:
        raise ValueError('planning concurrency must be positive')
    fr = fractions or STAGE_FRACTIONS
    out: Dict[str, int] = {}
    for stage, f in fr.items():
        tm = {**DEFAULT_TIMINGS[STAGE_STUDENT[stage]], **timings.get(STAGE_STUDENT[stage], {})}
        per_job_s = f * window_s * safety / math.ceil(STAGE_JOBS[stage] / concurrency)
        per_step = tm['step_s'] + tm['val_s'] / val_every
        n = int(per_job_s / per_step)
        n = max(min_steps, (n // val_every) * val_every)
        out[stage] = max(val_every, (n // val_every) * val_every)
    return StepPlan(stage1=out['stage1'], stage2=out['stage2'], stage3=out['stage3'], stage4=out['stage4'], stage5=out['stage5'],
                    val_every=val_every)


def improving(scores: Sequence[float], window: int = 4, rel: float = 0.01) -> bool:
    """Still improving: the best of the last ``window`` validations beats the best before them by more than ``rel``."""
    if len(scores) <= window:
        return True
    before, recent = min(scores[:-window]), min(scores[-window:])
    return recent < before * (1 - rel)


def should_reject(val_rows: Sequence[Dict[str, Any]], planned_steps: int, cfg: CampaignConfig) -> Tuple[bool, str]:
    """Early rejection of a training run from its own validations. ``val_rows[0]`` is the step-0 validation of the
    run's INITIAL weights (its own baseline on the identical mini-validation images).

    Never before ``reject_after_fraction`` of the plan and ``min_validations_before_reject`` validations after step 0
    (noisy early validation is not evidence). Rejected when the best score so far is worse than the initial weights by
    more than ``reject_margin_rel`` AND validation is no longer improving; or catastrophically (> 50% worse twice in a
    row) once past the fraction."""
    rows = [r for r in val_rows if r.get('score') is not None and math.isfinite(r['score'])]
    if len(rows) < 2:
        return False, 'not enough validations'
    base, trained = rows[0], rows[1:]
    last_step = trained[-1]['step']
    if len(trained) < cfg.min_validations_before_reject:
        return False, f'{len(trained)} validations after step 0 (< {cfg.min_validations_before_reject})'
    if last_step < cfg.reject_after_fraction * planned_steps:
        return False, f'step {last_step} < {cfg.reject_after_fraction:.0%} of {planned_steps}'
    scores = [r['score'] for r in trained]
    best = min(scores)
    if len(scores) >= 2 and all(s > base['score'] * 1.5 for s in scores[-2:]):
        return True, f'catastrophic: last two validations {scores[-2]:.4f}, {scores[-1]:.4f} vs initial {base["score"]:.4f}'
    if best > base['score'] * (1 + cfg.reject_margin_rel) and not improving(scores):
        return True, f'best {best:.4f} is {100 * (best / base["score"] - 1):.1f}% worse than the initial weights ({base["score"]:.4f}) and not improving'
    return False, 'within tolerance or still improving'


def promote(candidate: Dict[str, Any], baseline: Dict[str, Any], reference: Dict[str, Any], cfg: CampaignConfig,
            compare: Optional[Callable[[], Dict[str, Any]]] = None) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Promotion test of one candidate against its baseline.

    Each dict: {'score', 'abs_rel_by_domain'} from FULL development-validation evaluations under the same protocol.
    Requires: both evaluations exist; relative improvement >= ``min_improvement_rel``; no selection domain worse than the
    ``reference`` by more than ``domain_regression_limit_rel``; for near-ties (improvement < 2 x margin) the paired
    scene-level bootstrap interval must exclude 0. ``compare()`` returns ``evaluation.scene_bootstrap`` output."""
    from .selection import regression_check

    why: List[str] = []
    info: Dict[str, Any] = {}
    if not candidate or candidate.get('score') is None or not math.isfinite(candidate['score']) or candidate['score'] <= 0:
        return False, ['candidate has no valid development score'], info
    if not baseline or baseline.get('score') is None or not math.isfinite(baseline['score']) or baseline['score'] <= 0:
        return False, ['baseline has no valid development score'], info
    if not reference or not isinstance(reference.get('abs_rel_by_domain'), dict) or not isinstance(candidate.get('abs_rel_by_domain'), dict):
        return False, ['candidate or reference is missing selection domains'], info
    gain = 1.0 - candidate['score'] / baseline['score']
    info['relative_improvement'] = gain
    if gain < cfg.min_improvement_rel:
        why.append(f'improvement {gain * 100:+.2f}% < required {cfg.min_improvement_rel * 100:.1f}%')
    reg = regression_check(candidate['abs_rel_by_domain'], reference['abs_rel_by_domain'], cfg.domain_regression_limit_rel)
    info['regression'] = reg
    if not reg['ok']:
        why.append('domain regression: ' + '; '.join(reg['violations']))
    if compare is None:
        why.append('paired evaluation coverage is unavailable')
    else:
        boot = compare()  # also verifies the exact intended image manifest, even for a large apparent improvement
        info['bootstrap'] = boot
        if not boot.get('ok'):
            why.append('paired evaluation coverage is invalid: ' + str(boot.get('why', 'unknown reason')))
        elif not why and gain < 2 * cfg.min_improvement_rel and boot['ci95'][1] >= 0:
            why.append(f'near-tie: paired bootstrap 95% interval {boot.get("ci95")} does not exclude 0')
    return (not why), why, info


def pareto_front(points: Dict[str, Dict[str, float]], keys: Sequence[str] = ('score', 'latency_ms', 'vram_gib', 'flops', 'parameters')) -> List[str]:
    """Ids not dominated on every key (lower is better). A key missing for a point counts as +inf for that point."""
    inf = float('inf')
    val = lambda p, k: p.get(k) if p.get(k) is not None and math.isfinite(p.get(k)) else inf
    front = []
    for a, pa in points.items():
        dominated = False
        for b, pb in points.items():
            if a == b:
                continue
            ge = all(val(pb, k) <= val(pa, k) for k in keys)
            gt = any(val(pb, k) < val(pa, k) for k in keys)
            if ge and gt:
                dominated = True
                break
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda i: val(points[i], 'score'))


def select_winners(entries: Dict[str, Dict[str, Any]], cfg: CampaignConfig, efficiency_tolerance_rel: float = 0.10,
                   compare: Optional[Callable[[str, str], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Accuracy and efficiency winners from eligible entries.

    ``entries``: id -> {'score', 'abs_rel_by_domain', 'latency_ms', 'vram_gib', 'flops', 'parameters', 'eligible' (bool),
    'why_ineligible' (str)}. Eligibility (promotion, unknown-camera support, successful evaluation) is decided by the
    caller. Accuracy winner = lowest score; if the runner-up is within ``near_tie_rel`` the bootstrap must separate them,
    otherwise the cheaper (lower latency) of the two wins and the tie is reported. Efficiency winner = lowest latency on
    the Pareto front among entries within ``efficiency_tolerance_rel`` of the best score."""
    from . import registry
    def excluded(cid: str) -> bool:
        return ((cid in registry.REGISTRY and cid not in cfg.enabled_models) or
                (cid in ('A0S', 'A7') and 'moge2_vits_normal' not in cfg.enabled_models))
    elig = {k: v for k, v in entries.items() if not excluded(k) and v.get('eligible') and v.get('score') is not None and math.isfinite(v['score']) and v['score'] > 0}
    out: Dict[str, Any] = {'eligible': sorted(elig), 'ineligible': {k: ('EXCLUDED by campaign model scope' if excluded(k) else v.get('why_ineligible', ''))
                                                                    for k, v in entries.items() if k not in elig}}
    if len(elig) > 1:
        if compare is None:
            return {**out, 'accuracy': None, 'efficiency': None, 'note': 'paired evaluation coverage is unavailable'}
        anchor = 'A0' if 'A0' in elig else min(elig)
        for cid in list(elig):
            if cid == anchor:
                continue
            pair = compare(cid, anchor)
            if not pair.get('ok'):
                out['ineligible'][cid] = 'paired evaluation coverage invalid: ' + str(pair.get('why', 'unknown reason'))
                del elig[cid]
        out['eligible'] = sorted(elig)
    if not elig:
        return {**out, 'accuracy': None, 'efficiency': None, 'note': 'no eligible entry'}
    ranked = sorted(elig, key=lambda k: elig[k]['score'])
    win, notes = ranked[0], []
    if len(ranked) > 1:
        run = ranked[1]
        if elig[run]['score'] / elig[win]['score'] - 1 < cfg.near_tie_rel:
            boot = compare(win, run) if compare else {'ok': False}
            if not (boot.get('ok') and boot['ci95'][1] < 0):
                cheaper = min((win, run), key=lambda k: elig[k].get('latency_ms') or float('inf'))
                notes.append(f'near-tie between {win} and {run} (score gap {100 * (elig[run]["score"] / elig[win]["score"] - 1):.2f}%, '
                             f'bootstrap {boot.get("ci95")}): choosing the cheaper, {cheaper}')
                win = cheaper
    best_score = min(v['score'] for v in elig.values())
    near = {k: v for k, v in elig.items() if v['score'] <= best_score * (1 + efficiency_tolerance_rel)}
    front = pareto_front({k: elig[k] for k in elig})
    pool = [k for k in front if k in near] or list(near)
    eff = min(pool, key=lambda k: (elig[k].get('latency_ms') if elig[k].get('latency_ms') is not None else float('inf'), elig[k]['score']))
    return {**out, 'accuracy': win, 'efficiency': eff, 'pareto_front': front, 'notes': notes, 'ranking': ranked,
            'efficiency_tolerance_rel': efficiency_tolerance_rel}


def hypothesis_verdict(dev: Dict[str, Dict[str, Any]], compare: Callable[[str, str], Dict[str, Any]]) -> Dict[str, Any]:
    """Is the central GPSD claim supported? A5 (risk-aware gate) must beat BOTH the always-off control (A3c) and the
    always-on residual (A4), and the risk objective must matter (A5 beats A6), each with a paired-bootstrap interval that
    excludes 0 (lower score is better). Anything else is 'unsupported' (A5 measured, loses) or 'inconclusive' (missing /
    not separated)."""
    need = ('A5', 'A3c', 'A4', 'A6')
    missing = [k for k in need if not dev.get(k) or dev[k].get('score') is None]
    if missing:
        return {'verdict': 'inconclusive', 'why': f'not evaluated: {missing}', 'comparisons': {}}
    gate = dev['A5'].get('gate_diagnostics') or {}
    if not gate.get('available') or gate.get('collapsed') is not False:
        return {'verdict': 'inconclusive', 'why': 'risk-gate diagnostics are missing or the gate/correction collapsed', 'comparisons': {}}
    comps, wins, losses = {}, 0, 0
    for other in ('A3c', 'A4', 'A6'):
        b = compare('A5', other)
        comps[f'A5 vs {other}'] = {'score_a5': dev['A5']['score'], f'score_{other}': dev[other]['score'], 'bootstrap': b}
        if b.get('ok') and b['ci95'][1] < 0:
            wins += 1
        elif dev['A5']['score'] >= dev[other]['score'] or (b.get('ok') and b['ci95'][0] > 0):
            losses += 1
    verdict = 'supported' if wins == 3 else ('unsupported' if losses else 'inconclusive')
    return {'verdict': verdict, 'wins_of_3': wins, 'comparisons': comps,
            'claim': 'a compact pretrained student can learn when to preserve or modify its own geometry using distillation and '
                     'correction-risk supervision, beating unconditional correction and no correction'}
