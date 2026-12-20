"""Schedule, batch, data-stream, and budget arithmetic shared by the trainer and the CLI.

Pure Python (no torch, no numpy) so it is unit-tested anywhere and so that the
trainer's distributed decisions are computed by one function on one rank and
then broadcast (see ``train.py``):

* ``plan_schedule``      stage step counts and validation interval from smoke-test step times
* ``resume_batch_plan``  keep the global batch (images per optimizer step) when the GPU count changes
* ``saved_world_size``   number of GPUs a checkpoint was written with (also for checkpoints that do not record it)
* ``stream_epoch_size`` / ``convert_offset``  keep the global data stream when the GPU count changes
* ``budget_seconds``     training budget on resume (saved budget unless explicitly overridden)
* ``lr_factor``          the per-stage warmup + cosine learning-rate factor
* ``projection``         remaining time vs remaining budget
"""

from __future__ import annotations

import math

USABLE_BUDGET = 0.92        # fraction of the wall-clock budget planned for optimizer steps (rest: validation, saves)
MIN_EPOCH_ITEMS = 1000      # smallest virtual epoch of the weighted sampler


class ScheduleError(ValueError):
    """A resume or schedule request that would silently change training; the message says how to proceed."""


def _timing(timings: dict, stage: int) -> dict | None:
    return timings.get(stage) or timings.get(str(stage))


def plan_schedule(timings: dict, budget_hours: float, stage2_frac: float, step_images: int,
                  stage2_steps: int | None = None, stage3_steps: int | None = None,
                  val_every: int | None = None, val_minutes: float = 30.0) -> dict:
    """Stage step counts from measured seconds per optimizer step.

    ``timings`` maps stage (2, 3) -> {'step_s': seconds, ...}. In distributed
    training the caller passes the slowest rank's times and computes this on
    rank 0 only; the result is broadcast so every rank runs the same schedule.
    """
    t2 = _timing(timings, 2)
    if not t2 or not t2.get('step_s') or t2['step_s'] <= 0:
        raise ScheduleError('stage 2 timing missing or not positive')
    t3 = _timing(timings, 3)
    usable = budget_hours * 3600 * USABLE_BUDGET
    s2 = stage2_steps if stage2_steps is not None else int(usable * stage2_frac / t2['step_s'])
    if stage3_steps is not None:
        s3 = stage3_steps
    else:
        s3 = int(usable * (1 - stage2_frac) / t3['step_s']) if t3 and t3.get('step_s') else 0
    slow = (t3 or t2)['step_s']
    ve = val_every or max(50, int(val_minutes * 60 / slow))
    return {'stage2_steps': max(1, int(s2)), 'stage3_steps': max(0, int(s3)), 'val_every': int(ve),
            'timings': timings, 'budget_hours': float(budget_hours), 'step_images': int(step_images)}


def schedule_fingerprint(sched: dict) -> tuple[int, int, int, int]:
    """The integers every rank must agree on (compared across ranks after the broadcast)."""
    return (int(sched['stage2_steps']), int(sched['stage3_steps']), int(sched['val_every']), int(sched['step_images']))


def resume_batch_plan(saved_step_images: int | None, batch: int, accum: int, world: int,
                      allow_change: bool = False) -> tuple[int, str | None]:
    """Gradient-accumulation steps for a resume so images per optimizer step stay as saved.

    The per-GPU batch (``batch``, the memory-relevant number) is kept and
    ``accum`` is recomputed. Returns (accum, note). Raises ``ScheduleError``
    if the saved global batch cannot be reproduced and ``allow_change`` is
    not set: the step-indexed learning-rate schedule and stage lengths would
    otherwise silently mean a different number of images.
    """
    current = batch * accum * world
    if not saved_step_images or saved_step_images == current:
        return accum, None
    per_step = batch * world
    if saved_step_images % per_step == 0:
        new = saved_step_images // per_step
        return new, (f'global batch {saved_step_images} preserved: {world} GPU(s) x batch {batch} x accum {new} '
                     f'(command line gave accum {accum} = {current} images/step)')
    if allow_change:
        return accum, (f'global batch CHANGED from {saved_step_images} to {current} images/step (--allow-batch-change); '
                       'the remaining steps of the saved schedule now see a different number of images')
    if saved_step_images % world:
        hint = f'use a GPU count that divides {saved_step_images}'
    else:
        per_gpu = saved_step_images // world
        hint = f'use a per-GPU --batch that divides {per_gpu} (e.g. --batch {_largest_divisor(per_gpu, batch)})'
    raise ScheduleError(
        f'the checkpoint was trained with {saved_step_images} images per optimizer step, which {world} GPU(s) x '
        f'batch {batch} cannot reproduce with integer gradient accumulation: {hint}, or pass --allow-batch-change '
        'to accept a different global batch.')


def _largest_divisor(n: int, at_most: int) -> int:
    return max(d for d in range(1, max(1, min(n, at_most)) + 1) if n % d == 0)


def saved_world_size(state: dict) -> int:
    """GPUs a checkpoint was written with: recorded since v2-query-2, else derived from its schedule and args."""
    if state.get('world'):
        return int(state['world'])
    args = state.get('args') or {}
    sched = state.get('schedule') or {}
    per = int(args.get('batch') or 0) * int(args.get('accum') or 0)
    si = int(sched.get('step_images') or 0)
    if per > 0 and si > 0 and si % per == 0:
        return si // per
    return 1


def stream_epoch_size(items: int, world: int) -> int:
    """Virtual epoch length of the weighted sampler as the trainer has always computed it."""
    n = max(MIN_EPOCH_ITEMS, int(items))
    return int(math.ceil(n / world) * world)


def convert_offset(offset: int, saved_world: int, world: int) -> int:
    """Per-rank stream offset after a GPU-count change.

    Rank r of W consumed items r, r+W, ... so ``offset * saved_world`` global
    items were used; each new rank continues at that global position. With
    the global batch preserved (``resume_batch_plan``) and 2 -> 1 GPUs, every
    later optimizer step sees exactly the same set of images as it would
    have; only the micro-batch grouping and the per-GPU random augmentation
    differ. Going 1 -> 2 can repeat at most one image per rank.
    """
    if saved_world == world:
        return int(offset)
    return int(offset) * int(saved_world) // int(world)


def budget_seconds(sched: dict, override_hours: float | None, elapsed_s: float) -> tuple[float, str | None]:
    """Wall-clock budget on resume: the saved one, unless an explicit new total is given."""
    saved = float(sched.get('budget_hours') or 0.0)
    if override_hours is None:
        return saved * 3600, None
    if override_hours * 3600 <= elapsed_s:
        raise ScheduleError(f'--budget-hours {override_hours} is not more than the {elapsed_s / 3600:.2f} h already '
                            'trained; give the new TOTAL budget (trained hours + hours still allowed)')
    return override_hours * 3600, f'time budget changed from {saved:g} h to {override_hours:g} h (total, including {elapsed_s / 3600:.2f} h done)'


def lr_factor(step_in_stage: int, stage_steps: int, warmup: int) -> float:
    """Linear warmup (at most a fifth of the stage), then cosine to 2% of the peak."""
    warm = min(1.0, (step_in_stage + 1) / max(1, min(warmup, stage_steps // 5 + 1)))
    progress = min(1.0, step_in_stage / max(1, stage_steps))
    return warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress)))


def projection(sched: dict, stage: int, step_in_stage: int, step_s: float, elapsed_s: float, budget_s: float) -> dict:
    """Remaining hours at the current speed (stage-3 steps scaled by the smoke-test ratio) vs budget left."""
    t = sched.get('timings') or {}
    t2, t3 = _timing(t, 2), _timing(t, 3)
    ratio = (t3['step_s'] / t2['step_s']) if (t2 and t3 and t2.get('step_s')) else 1.0
    if stage == 2:
        rem = (sched['stage2_steps'] - step_in_stage) * step_s + sched['stage3_steps'] * step_s * ratio
    else:
        rem = max(0, sched['stage3_steps'] - step_in_stage) * step_s
    left = budget_s - elapsed_s
    return {'eta_h': round(rem / 3600, 2), 'budget_left_h': round(left / 3600, 2),
            'fits_budget': rem <= left,
            # total --budget-hours that would let the schedule finish, keeping the usual validation/checkpoint margin
            'hours_needed_total': round((elapsed_s + rem / USABLE_BUDGET) / 3600, 1)}
