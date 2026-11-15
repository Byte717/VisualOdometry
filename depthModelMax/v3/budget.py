"""Time budget, step plans, learning-rate / unfreezing schedules, GPU layouts and the extension rule. Pure Python.

The 20-hour budget is wall-clock for the whole experiment phase (both GPUs), measured from the moment the
plan is committed (after the bounded preflight, whose duration is reported separately). It is an absolute
deadline: time lost to a crash or a restart is not given back, and nothing extends it without an explicit
authorisation flag.

Planning (``plan``):
* every architecture gets the SAME step plan S (same images, same learning-rate curve, same validation steps);
* the slowest per-GPU sequence must finish S steps of every assigned initial run before
  deadline - final-evaluation reserve; S is the largest such multiple of 4 x val_every;
* candidate layouts: which pair of architectures shares a GPU sequentially (and, when the benchmark proved it
  helps, concurrent sharing); the layout with the largest S wins; ties start the riskiest model and the control first;
* GPU time left over after a GPU's initial runs goes to ONE extension run (``choose_extension``).
"""

from __future__ import annotations

import itertools
import math

HOUR = 3600.0


def lr_factor(step: int, total: int, warmup: int, floor: float = 0.02) -> float:
    """Linear warmup (at most a fifth of the segment), then cosine from 1 to ``floor``."""
    warm = min(1.0, (step + 1) / max(1, min(warmup, total // 5 + 1)))
    progress = min(1.0, step / max(1, total))
    return warm * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def stage_of(step: int, plan: dict) -> tuple[int, int, int]:
    """(stage, step within stage, stage length). Stage 2 = backbone frozen, stage 3 = fine-tuning."""
    s2 = int(plan['stage2_steps'])
    if step < s2:
        return 2, step, s2
    return 3, step - s2, int(plan['stage3_steps'])


def trainable_blocks(step: int, plan: dict, unfreeze) -> int:
    """Top ViT blocks that train at ``step`` (0 in stage 2; gradual unfreezing in stage 3; -1 = all)."""
    stage, k, n = stage_of(step, plan)
    if stage == 2:
        return 0
    blocks = 0
    for frac, b in unfreeze:
        if k >= frac * n:
            blocks = b
    return blocks


def lr_scales(step: int, plan: dict, shared: dict) -> tuple[float, float]:
    """(new-layer LR multiplier, backbone LR multiplier) at ``step`` (multiply the group base LRs)."""
    stage, k, n = stage_of(step, plan)
    floor = shared.get('lr_floor', 0.02)
    ext = plan.get('extension')
    if ext:
        f = lr_factor(step, int(plan['stage3_steps']) + int(plan['stage2_steps']), int(ext.get('warmup', 300)), floor)
        peak = float(ext.get('peak', 0.3))
        return peak * f * shared.get('stage3_lr_scale', 0.5), peak * f
    if stage == 2:
        return lr_factor(k, n, int(shared.get('warmup', 300)), floor), 0.0
    f = lr_factor(k, n, int(shared.get('stage3_warmup', 1000)), floor)
    return f * shared.get('stage3_lr_scale', 0.5), f


def make_plan(steps: int, shared: dict, val_every: int | None = None) -> dict:
    """Step plan for one run: stage lengths, validation interval, step marks (25/50/75/100%)."""
    steps = int(steps)
    ve = int(val_every or max(50, steps // int(shared.get('val_count', 16))))
    s2 = int(round(steps * float(shared.get('stage2_frac', 0.2)) / ve)) * ve
    s2 = min(max(ve, s2), steps - ve) if steps > ve else steps
    return {'total_steps': steps, 'stage2_steps': s2, 'stage3_steps': steps - s2, 'val_every': ve,
            'step_marks': [steps * q // 4 for q in (1, 2, 3, 4)]}


def run_seconds(steps: int, timing: dict, plan_frac2: float, val_every: int, startup_s: float = 240.0) -> float:
    """Estimated wall-clock of one run: optimizer steps + validations + start-up (build, data, smoke test)."""
    s2 = steps * plan_frac2
    s3 = steps - s2
    n_val = steps / max(1, val_every) + 2
    return s2 * timing['t2'] + s3 * timing['t3'] + n_val * timing.get('val_s', 120.0) + startup_s


def layouts(archs: list[str], gpus: int = 2, sharing: bool = False):
    """Candidate assignments: list of per-GPU lists of 'slots'; a slot is a tuple of archs run concurrently."""
    out = []
    if gpus == 1:
        for perm in itertools.permutations(archs):
            out.append([[(a,) for a in perm]])
        return out
    for single in archs:
        pair = [a for a in archs if a != single]
        for order in (pair, pair[::-1]):
            out.append([[(order[0],), (order[1],)], [(single,)]])
            if sharing:
                out.append([[(order[0], order[1])], [(single,)]])
    return out


def layout_seconds(layout, steps: int, timings: dict, frac2: float, val_every: int, share_eta: float = 1.0):
    """Finish time of each GPU's sequence (s), and each run's (start, end)."""
    ends, spans = [], {}
    for seq in layout:
        t = 0.0
        for slot in seq:
            dur = 0.0
            for a in slot:
                tm = timings[a]
                if len(slot) > 1:   # concurrent sharing: each job runs at eta / n of its single-GPU speed
                    k = len(slot) / max(1e-6, share_eta)
                    tm = {**tm, 't2': tm['t2'] * k, 't3': tm['t3'] * k}
                d = run_seconds(steps, tm, frac2, val_every)
                spans[a] = (t, t + d)
                dur = max(dur, d)
            t += dur
        ends.append(t)
    return ends, spans


def plan(timings: dict, shared: dict, budget_h: float = 20.0, reserve_h: float = 0.75, gpus: int = 2,
         sharing: dict | None = None, risk: dict | None = None, min_steps: int = 2000, safety: float = 0.95) -> dict:
    """Choose the layout and the common step plan.

    ``timings`` arch -> {'t2': s/step frozen, 't3': s/step fine-tuning, 'val_s': s per validation}.
    ``sharing`` = {'eta': aggregate / single throughput} from the benchmark, or None.
    """
    archs = sorted(timings)
    usable = (budget_h - reserve_h) * HOUR * safety      # 5% margin: checkpoint writes, data stalls, slower validations
    frac2 = float(shared.get('stage2_frac', 0.2))
    eta = float((sharing or {}).get('eta', 1.0))
    use_sharing = bool(sharing) and eta >= 1.10
    best = None
    for lay in layouts(archs, gpus, use_sharing):
        # largest S with every GPU sequence inside the usable budget (monotone in S: bisection)
        lo, hi = 0, 2_000_000
        while lo < hi:
            mid = (lo + hi + 1) // 2
            ve = max(50, mid // int(shared.get('val_count', 16)))
            ends, _ = layout_seconds(lay, mid, timings, frac2, ve, eta)
            if max(ends) <= usable:
                lo = mid
            else:
                hi = mid - 1
        S = lo
        ve = max(50, S // int(shared.get('val_count', 16)))
        ve = max(50, ve - ve % 50)
        S = (S // (4 * ve)) * 4 * ve
        if S <= 0:
            continue
        ends, spans = layout_seconds(lay, S, timings, frac2, ve, eta)
        # ties: the riskiest architecture starts at hour 0 (failures surface early), and the other GPU starts with
        # the least risky one (the DirectDepth control), so both ends of the comparison arrive first
        first = [(risk or {}).get(a, 0) for seq in lay for a in seq[0]]
        key = (S, max(first), -sum(first))
        if best is None or key > best[0]:
            best = (key, lay, S, ve, ends, spans)
    if best is None:
        raise ValueError('the budget does not fit even one validation interval; raise the budget')
    _, lay, S, ve, ends, spans = best
    step_plan = make_plan(S, shared, ve)
    gpu_free = [(budget_h - reserve_h) * HOUR - e for e in ends]
    return {'steps': S, 'val_every': ve, 'step_plan': step_plan, 'layout': [[list(slot) for slot in seq] for seq in lay],
            'sharing': use_sharing, 'share_eta': eta, 'usable_hours': usable / HOUR, 'reserve_hours': reserve_h,
            'safety': safety, 'training_window_hours': budget_h - reserve_h,
            'gpu_busy_hours': [round(e / HOUR, 2) for e in ends], 'gpu_spare_hours': [round(f / HOUR, 2) for f in gpu_free],
            'estimated_spans_h': {a: [round(s / HOUR, 2), round(e / HOUR, 2)] for a, (s, e) in spans.items()},
            'timings': timings, 'warning': (f'only {S} steps fit the budget (< {min_steps}); results will be very '
                                            'undertrained') if S < min_steps else None}


def extension_steps(seconds_left: float, timing: dict, val_every: int, startup_s: float = 300.0) -> int:
    """Steps (multiple of val_every) an extension run can complete in ``seconds_left``."""
    per = timing['t3'] + timing.get('val_s', 120.0) / max(1, val_every)
    n = int(max(0.0, seconds_left - startup_s) / per)
    return (n // val_every) * val_every


def improving(scores: list[float], window: int = 4, rel: float = 0.01) -> bool:
    """Still improving: the best of the last ``window`` validations beats the best before them by > ``rel``."""
    if len(scores) <= window:
        return True
    before, recent = min(scores[:-window]), min(scores[-window:])
    return recent < before * (1 - rel)


def choose_extension(candidates: dict) -> tuple[str | None, str]:
    """Which finished initial run gets the spare GPU time.

    ``candidates`` name -> {'scores': [validation selection scores in order], 'best': float}.
    Prefer runs whose validation score was still improving at the end of the plan (more steps are likely to
    help, and the extension measures how optimisation-limited the architecture is); among those, the best
    score. If none is improving, the best-scoring run (lower LR continuation; plateau evidence is reported).
    """
    usable = {n: c for n, c in candidates.items() if c.get('best') is not None and math.isfinite(c['best'])}
    if not usable:
        return None, 'no finished run with a validation score'
    imp = {n: c for n, c in usable.items() if improving(c.get('scores') or [])}
    pool = imp or usable
    name = min(pool, key=lambda n: pool[n]['best'])
    why = ('still improving at the end of its plan' if imp else 'best score (no run was still improving)')
    return name, f'{name}: {why}; best {pool[name]["best"]:.4f}'


def deadline_left(now: float, deadline: float) -> float:
    return max(0.0, deadline - now)
