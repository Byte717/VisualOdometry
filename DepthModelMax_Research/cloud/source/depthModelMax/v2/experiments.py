"""The three architecture experiments: registry, shared settings, step plan, and queue decisions. Pure Python.

  ray_query         (A) learned query decoder + camera-ray conditioning           physical GPU 0
  spatial_query     (B) learned query decoder + multiscale query conditioning     physical GPU 1
                        + edge-preserving (convex) upsampling of the fitted depth
  geospatial_query  (C) A + B                                                    first GPU that frees up

Everything except the two architecture flags is identical (``SHARED_TRAINER_ARGS``, ``INIT_FROM``, the step
plan): same DINOv2-L backbone, data and sampling weights, crop, global batch, optimizer and parameter groups,
learning-rate schedule, losses, query sampling, depth range, seed, validation split, selection metric,
early-stopping rule, and number of optimizer steps. The historical V2 runs (``LEGACY_RUNS``) are not
modified; they are the baseline the three are compared with (with the caveat in README_EXPERIMENTS.md
that the shared training settings also changed). ``query_control`` (plain V2 decoder with the SAME shared
settings) is available as an opt-in fourth run that removes that caveat.

The queue decision (``decide``) is a pure function of observed run phases and GPU claims, so it is unit
tested here and the supervisor (``orchestrate.py``) only executes what it returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schedule import plan_schedule


@dataclass(frozen=True)
class Experiment:
    name: str
    ablation: str                 # losses.ABLATIONS key: decides the model flags
    title: str
    features: tuple[str, ...]
    gpu: int | None               # preferred physical GPU; None = queued for the first free GPU
    colour: str                   # dashboard theme
    optional: bool = False        # only with ./train.sh --with-control


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment('ray_query', 'ray_query', 'RayQuery', ('camera-ray features', 'camera FiLM of e(q)'), 0, 'blue'),
    Experiment('spatial_query', 'spatial_query', 'SpatialQuery',
               ('query FiLM at strides 14/7/4', 'convex depth upsampling'), 1, 'purple'),
    Experiment('geospatial_query', 'geospatial_query', 'GeoSpatialQuery',
               ('camera rays', 'multiscale query decoder', 'convex upsampling'), None, 'green'),
    Experiment('query_control', 'query', 'V2 control', ('historical V2 decoder', 'shared new training settings'),
               None, 'cyan', optional=True),
)
LEGACY_RUNS = ('query_teacher', 'query_teacher_v2')   # stopped (checkpointed) by train.sh, never modified
INIT_FROM = 'teacher_v2'      # every experiment copies compatible tensors from teacher_v2/checkpoints/best_infer.pt
DEFAULT_TARGET_HOURS = 36.0   # planned wall-clock per experiment (sets the step count; same steps for all)
CAP_FACTOR = 1.35             # hard budget = target x this (data loading / validation are not in the timing test)
MAX_RETRIES = 2               # automatic resumes of a failed run before the supervisor gives up on it
STAGE2_FRAC = 0.12            # share of the planned time with the backbone frozen
VAL_EVERY = 1000              # optimizer steps between validations (identical for every run)

# Identical for every experiment (the cli adds --run-dir/--data-root/--ablation/--init-from/--hours).
SHARED_TRAINER_ARGS = (
    # data: same caches, weights, crop, seed (the seed also fixes the validation scenes), no zoom augmentation
    # (a camera zoom is only well-posed for camera-aware models, a scene-scale relabel only for camera-free
    # ones; neither can be applied identically to A and B, so none is used)
    '--datasets', 'nyu:1,diode:1.5,hypersim:1,vkitti2:0.5', '--seed', '17', '--crop', '336x448', '--scale-aug', '0',
    # optimisation: 16 images per optimizer step on one GPU, AdamW groups with layer-wise backbone decay
    '--batch', '4', '--global-batch', '16', '--grad-ckpt',
    '--lr', '2e-4', '--lr-backbone', '1e-5', '--llrd', '0.85', '--weight-decay', '0.01', '--backbone-weight-decay', '0',
    '--warmup', '500', '--clip', '1.0',
    # stage 3 stability: gentler restart of the decoder, longer warmup, last 8 blocks first, then all
    '--stage3-lr-scale', '0.5', '--stage3-warmup', '2000', '--unfreeze-warmup-frac', '0.15', '--unfreeze-warmup-blocks', '8',
    # queries and fit
    '--recovery-queries', '24', '--infer-queries', '32', '--fit-sigma', '0.1', '--fit-sigma-start', '0.3',
    # validation, selection, stopping
    '--val-every', str(VAL_EVERY), '--max-val', '300', '--select-metric', 'geomean',
    '--early-stop-patience', '12', '--early-stop-min-frac', '0.4', '--ckpt-every-min', '30', '--final-eval',
)


def enabled(with_control: bool = False) -> list[Experiment]:
    return [e for e in EXPERIMENTS if not e.optional or with_control]


def by_name(name: str) -> Experiment:
    for e in EXPERIMENTS:
        if e.name == name:
            return e
    raise KeyError(name)


def plan_steps(timings: dict[str, dict], target_hours: float = DEFAULT_TARGET_HOURS) -> dict:
    """One step plan for every experiment, from the SLOWEST architecture's measured step times.

    ``timings`` maps experiment name -> {'2': s/step, '3': s/step} (full optimizer step at 16 images,
    measured on the GPU). Equal steps make the runs comparable (same images, same learning-rate curve);
    the slowest one finishes in about ``target_hours``, the cap leaves room for data loading and validation.
    """
    if not timings:
        raise ValueError('no GPU timings to plan from')
    t2 = max(float(t['2']) for t in timings.values())
    t3 = max(float(t['3']) for t in timings.values())
    sched = plan_schedule({2: {'step_s': t2}, 3: {'step_s': t3}}, target_hours, STAGE2_FRAC, 16, val_every=VAL_EVERY)
    s2, s3 = sched['stage2_steps'], sched['stage3_steps']
    s2, s3 = max(VAL_EVERY, s2 - s2 % VAL_EVERY), max(VAL_EVERY, s3 - s3 % VAL_EVERY)   # end on a validation
    est = (s2 * t2 + s3 * t3) / 3600 / 0.92
    return {'stage2_steps': s2, 'stage3_steps': s3, 'val_every': VAL_EVERY, 'step_images': 16,
            'target_hours': target_hours, 'estimated_hours': round(est, 1),
            'cap_hours': round(max(est, target_hours) * CAP_FACTOR, 1), 'slowest_step_s': {'2': t2, '3': t3},
            'images': (s2 + s3) * 16}


def trainer_args(plan: dict) -> list[str]:
    return [*SHARED_TRAINER_ARGS, '--stage2-steps', str(plan['stage2_steps']), '--stage3-steps', str(plan['stage3_steps'])]


# ----------------------------------------------------------------------------
# Queue decisions
# ----------------------------------------------------------------------------

PHASES = ('absent', 'running', 'finished', 'stopped_user', 'stopped_budget', 'failed')


def phase_of(alive: bool, run_state: dict, status: dict, has_checkpoint: bool) -> str:
    """Observed phase of one run from its run_state.json / status.json (written by cli and the trainer)."""
    if alive:
        return 'running'
    rs, ts = run_state.get('state'), status.get('state')
    if ts == 'finished' or rs == 'finished':
        return 'finished'
    if rs == 'stopped' or ts == 'stopped':
        reason = (status.get('reason') or run_state.get('reason') or '').lower()
        return 'stopped_budget' if 'budget' in reason else 'stopped_user'
    if rs in ('failed', 'running', 'launching') or ts in ('training', 'validating', 'saving', 'starting',
                                                           'smoke_test', 'stopping', 'final_eval'):
        return 'failed'
    return 'stopped_user' if has_checkpoint else 'absent'


@dataclass
class Action:
    kind: str                     # launch | resume | relaunch | give_up | wait
    name: str
    gpu: int | None = None
    note: str = ''


@dataclass
class Bookkeeping:
    retries: dict[str, int] = field(default_factory=dict)
    gave_up: set[str] = field(default_factory=set)


def decide(exps: list[Experiment], phases: dict[str, str], has_checkpoint: dict[str, bool],
           claims: dict[int, str], gpus: list[int], book: Bookkeeping, explicit: bool = False,
           max_retries: int = MAX_RETRIES) -> list[Action]:
    """What to do now. Never touches a running or finished run; one run per GPU; bounded retries.

    * absent           -> launch on its preferred GPU if free (queued runs: first free GPU), else wait
    * failed           -> resume from its checkpoint (or relaunch if it never wrote one), at most
                          ``max_retries`` times automatically; ``explicit`` (a ./train.sh call) grants new attempts
    * stopped_user     -> left alone by the supervisor (someone stopped it); ./train.sh resumes it
    * stopped_budget   -> left alone (its hard budget is used up; resume it by hand with --hours)
    * running/finished -> nothing
    """
    free = [g for g in gpus if g not in claims]
    actions: list[Action] = []
    for e in exps:
        ph = phases.get(e.name, 'absent')
        if ph in ('running', 'finished'):
            continue
        if ph == 'stopped_budget':
            actions.append(Action('wait', e.name, note='hard budget reached; resume by hand with --hours'))
            continue
        if ph == 'stopped_user' and not explicit:
            actions.append(Action('wait', e.name, note='stopped by a user; ./train.sh resumes it'))
            continue
        if ph == 'failed':
            if explicit:
                book.gave_up.discard(e.name)
                book.retries[e.name] = 0
            if e.name in book.gave_up:
                continue
            if book.retries.get(e.name, 0) >= max_retries:
                book.gave_up.add(e.name)
                actions.append(Action('give_up', e.name, note=f'failed {max_retries + 1} times; see its log'))
                continue
        kind = 'launch' if ph == 'absent' else ('resume' if has_checkpoint.get(e.name) else 'relaunch')
        if e.gpu is not None and e.gpu in free and ph == 'absent':
            gpu = e.gpu
        elif e.gpu is not None and ph == 'absent':
            actions.append(Action('wait', e.name, note=f'waiting for physical GPU {e.gpu} '
                                                          f'(used by {claims.get(e.gpu, "another process")})'))
            continue
        elif free:
            gpu = e.gpu if e.gpu in free else free[0]
        else:
            actions.append(Action('wait', e.name, note='queued: waits for the first free GPU'))
            continue
        free.remove(gpu)
        actions.append(Action(kind, e.name, gpu))
    return actions


def pending(exps: list[Experiment], phases: dict[str, str], book: Bookkeeping) -> list[str]:
    """Runs the supervisor still has to wait for (it exits when this is empty and nothing is running)."""
    return [e.name for e in exps if phases.get(e.name, 'absent') in ('absent', 'running')
            or (phases.get(e.name) == 'failed' and e.name not in book.gave_up)]
