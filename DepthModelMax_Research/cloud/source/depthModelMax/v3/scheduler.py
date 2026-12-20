"""Persistent experiment scheduler (the detached supervisor started by train_v3.sh). Standard library only.

State: $MAX_HOME/runs/_v3/state.json (atomic writes; written ONLY by the process holding supervisor.lock, except
its initial creation by the launcher before any supervisor exists). Events: _v3/queue.log.

``decide(state, observation, now)`` is a pure function (unit tested without processes); the supervisor loop
observes the runs, calls it, and executes the actions:

* each GPU has an ordered queue of initial runs (from the plan's layout); a GPU starts its next run when nothing
  of ours runs on it and no foreign process uses it;
* a run that died is classified from its own status.json: finished / stopped by budget (terminal) / stopped by a
  user (terminal, left alone) / failed. Failed runs resume from their checkpoint, at most ``MAX_ATTEMPTS`` - 1
  times; an out-of-memory failure halves the micro-batch (same global batch) and enables checkpointing; a
  pilot-gate failure is not retried (it would repeat deterministically);
* when a GPU's initial queue is empty and at least ``MIN_EXT_H`` hours of training time remain, ONE extension run
  continues the most promising finished run (``budget.choose_extension``) in a NEW run directory; the parent's
  directory is never written;
* every run that produced best_infer.pt gets an official-split evaluation on a free GPU (bounded);
* nothing starts after the training deadline (deadline - reserve); at the deadline every run is asked to stop
  (STOP file; trainers also stop by themselves at ``--deadline``); evaluations past deadline + grace are ended;
* finished: the comparison report is written and the supervisor exits. The budget is never extended without
  an explicit authorisation request (``train_v3.sh --authorize-extra-hours H``).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import budget as B
from . import procs as Pr
from .config import EXPERIMENTS, by_arch, extension_name

MAX_ATTEMPTS = 3
MIN_EXT_H = 1.5
LATE_START_MIN = 20.0       # no new training run within this many minutes of the training deadline
EVAL_TIMEOUT_MIN = 25.0
POLL_S = 30.0
EVAL_GRACE_MIN = 15.0
REPORT_EVERY_S = 1200.0       # heartbeat of report.md; events (job changes, validations, checkpoints, errors) write it too
TERMINAL = ('finished', 'stopped_budget', 'stopped_user', 'gave_up', 'skipped')


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------

def load(P: Pr.Paths) -> dict:
    return Pr.read_json(P.state / 'state.json', {}) or {}


def save(P: Pr.Paths, st: dict) -> None:
    Pr.write_json(P.state / 'state.json', st)


def event(P: Pr.Paths, st: dict, text: str) -> None:
    st.setdefault('events', []).append({'time': Pr.now(), 'text': text})
    st['events'] = st['events'][-400:]
    Pr.append_line(P.state / 'queue.log', f'[{Pr.now()}] {text}')


def training_deadline(st: dict) -> float:
    return float(st['deadline_epoch']) - float(st['reserve_hours']) * 3600


def classify(job: dict, ob: dict) -> tuple[str, str]:
    """(outcome, reason) of a job that is no longer alive, from the trainer's own status.json."""
    ts, reason = ob.get('trainer_state'), (ob.get('reason') or '')
    if job.get('kind') == 'eval':
        return ('finished', 'evaluation written') if ob.get('eval_done') else ('failed', f'evaluation exit {ob.get("exit_code")}')
    if ts == 'finished':
        return 'finished', 'plan complete'
    if ts == 'stopped':
        if reason.startswith('budget'):
            return 'stopped_budget', reason
        if job.get('stop_requested'):
            return 'stopped_budget', 'stopped by the scheduler at the deadline'
        return 'stopped_user', reason or 'stopped by a user (STOP file / signal)'
    code = ob.get('exit_code')
    if 'out of memory' in reason or code == 3:
        return 'failed_oom', reason or 'out of memory'
    if reason.startswith('pilot gate') or code == 5:
        return 'failed_pilot', reason
    return 'failed', reason or (f'exit code {code}' if code is not None else 'process ended without a final status')


# ----------------------------------------------------------------------------
# Pure decision function
# ----------------------------------------------------------------------------

def decide(st: dict, obs: dict, now: float, max_attempts: int = MAX_ATTEMPTS) -> list[dict]:
    """``obs`` = {'jobs': {name: {alive, trainer_state, reason, exit_code, has_ckpt, has_best, eval_done,
    scores, best}}, 'foreign': {gpu: text}}. Returns actions; never touches running or terminal jobs."""
    acts: list[dict] = []
    jobs = st['jobs']
    dl, dl_train = float(st['deadline_epoch']), training_deadline(st)
    running = {n for n, j in jobs.items() if j['status'] == 'running'}
    # 1. jobs that ended
    for n in sorted(running):
        ob = obs['jobs'].get(n, {})
        if ob.get('alive'):
            if jobs[n].get('kind') == 'eval' and now - float(jobs[n].get('started_epoch', now)) > EVAL_TIMEOUT_MIN * 60:
                acts.append({'kind': 'terminate', 'job': n, 'why': 'evaluation time limit'})
            elif jobs[n].get('kind') != 'eval' and now >= dl_train and not jobs[n].get('stop_requested'):
                acts.append({'kind': 'stop', 'job': n, 'why': 'training deadline reached'})
            elif jobs[n].get('kind') == 'eval' and now >= dl + EVAL_GRACE_MIN * 60:
                acts.append({'kind': 'terminate', 'job': n, 'why': 'global deadline + grace'})
            continue
        outcome, reason = classify(jobs[n], ob)
        j = jobs[n]
        if outcome in ('finished', 'stopped_budget', 'stopped_user'):
            acts.append({'kind': 'mark', 'job': n, 'status': outcome, 'reason': reason})
            if j.get('kind') != 'eval' and ob.get('has_best'):
                acts.append({'kind': 'queue_eval', 'of': n})
            continue
        attempts = int(j.get('attempts', 1))
        if outcome == 'failed_pilot' or attempts >= max_attempts or j.get('kind') == 'eval':
            acts.append({'kind': 'mark', 'job': n, 'status': 'gave_up', 'reason': f'{reason} (attempt {attempts})'})
            if j.get('kind') != 'eval' and ob.get('has_best'):
                acts.append({'kind': 'queue_eval', 'of': n})
            continue
        upd = {'compile': False} if j.get('compile') else {}       # retries run eagerly
        if outcome == 'failed_oom':
            m = int(j['micro'])
            if m > 1:
                upd.update(micro=m // 2, accum=int(j['accum']) * 2, grad_ckpt=True)
            else:
                upd.update(grad_ckpt=True)
        acts.append({'kind': 'mark', 'job': n, 'status': 'queued', 'reason': f'retry after: {reason}', 'front': True, **upd})
    # what is running after these transitions
    ended = {a['job'] for a in acts if a['kind'] == 'mark'}
    still = {n for n in running if n not in ended}
    busy: dict[int, list[str]] = {}
    for n in still:
        busy.setdefault(int(jobs[n]['gpu']), []).append(n)
    requeued = {a['job'] for a in acts if a['kind'] == 'mark' and a['status'] == 'queued'}
    queued_eval = [a['of'] for a in acts if a['kind'] == 'queue_eval']

    can_start = now < dl_train - LATE_START_MIN * 60
    if not can_start:
        for n, j in jobs.items():
            if j.get('kind') != 'eval' and (j['status'] == 'queued' or n in requeued):
                acts.append({'kind': 'mark', 'job': n, 'status': 'skipped', 'reason': 'no training time left before the deadline'})
    if now >= dl + EVAL_GRACE_MIN * 60:
        for n, j in jobs.items():
            if j.get('kind') == 'eval' and j['status'] == 'queued':
                acts.append({'kind': 'mark', 'job': n, 'status': 'skipped', 'reason': 'past the global deadline'})
    evals = sorted(n for n, j in jobs.items() if j.get('kind') == 'eval' and j['status'] == 'queued')

    # 2. per GPU: next initial run (retries first), else the extension, else an official-split evaluation
    for gi, queue in enumerate(st['queues']):
        g = st['gpus'][gi]['index']
        if g in obs.get('foreign', {}):
            continue
        here = busy.get(g, [])
        if here and not (all(jobs[x].get('share') for x in here) and len(here) < 2):
            continue
        pending = [n for n in queue if n in requeued] + [n for n in queue if jobs[n]['status'] == 'queued' and n not in requeued]
        nxt = pending[:1] if can_start else []
        if nxt and jobs[nxt[0]].get('share'):
            nxt = [x for x in pending if jobs[x].get('share')][:2 - len(here)]
        elif here:
            nxt = []
        if nxt:
            for x in nxt:
                left_h = (dl_train - now) / 3600
                hours = min(float(jobs[x].get('budget_hours', left_h)), left_h)
                acts.append({'kind': 'launch', 'job': x, 'gpu': g, 'budget_hours': round(hours, 3)})
                busy.setdefault(g, []).append(x)
            continue
        if here or (pending and can_start):
            continue
        ext = st.get('extension') or {}
        if not ext.get('decided') and can_start and (dl_train - now) / 3600 >= MIN_EXT_H:
            cands = {}
            for n, j in jobs.items():
                fin = (j['status'] == 'finished' and n not in ended) or any(
                    a['kind'] == 'mark' and a['job'] == n and a['status'] == 'finished' for a in acts)
                if j.get('kind') == 'initial' and fin:
                    o = obs['jobs'].get(n, {})
                    cands[n] = {'scores': o.get('scores') or [], 'best': o.get('best')}
            name, why = B.choose_extension(cands)
            if name:
                acts.append({'kind': 'create_extension', 'parent': name, 'gpu': g, 'hours': round((dl_train - now) / 3600, 3),
                             'why': why})
                busy.setdefault(g, []).append(extension_name(name))
                st = {**st, 'extension': {'decided': True}}
                continue
        if evals and now < dl + EVAL_GRACE_MIN * 60:
            e = evals.pop(0)
            acts.append({'kind': 'launch', 'job': e, 'gpu': g})
            busy.setdefault(g, []).append(e)
    # 3. everything settled?
    after = {n: j['status'] for n, j in jobs.items()}
    for a in acts:
        if a['kind'] == 'mark':
            after[a['job']] = a['status']
        if a['kind'] == 'launch':
            after[a['job']] = 'running'
    active = [n for n, s in after.items() if s in ('running', 'queued')] + queued_eval
    ext_open = any(a['kind'] == 'create_extension' for a in acts)
    if not active and not ext_open and not st.get('finished'):
        acts.append({'kind': 'finish'})
    return acts


# ----------------------------------------------------------------------------
# Observation and execution
# ----------------------------------------------------------------------------

def observe(P: Pr.Paths, st: dict, exit_codes: dict[int, int]) -> dict:
    obs: dict = {'jobs': {}, 'foreign': {}}
    own = set()
    for n, j in st['jobs'].items():
        run = Path(j['run_dir'])
        o: dict = {}
        pid = j.get('pid')
        if pid:
            own.add(int(pid))
        if j['status'] == 'running':
            module = Pr.EVAL_MODULE if j.get('kind') == 'eval' else Pr.TRAINER_MODULE
            o['alive'] = Pr.process_matches(pid, module, str(run)) if pid else False
            if not o['alive'] and pid in exit_codes:
                o['exit_code'] = exit_codes[pid]
        if j.get('kind') == 'eval':
            out = run / 'eval' / 'official_eval.json'
            o['eval_done'] = out.is_file() and out.stat().st_mtime >= float(j.get('started_epoch', 0)) - 1
        else:
            ts = Pr.read_json(run / 'status.json', {}) or {}
            o['trainer_state'] = ts.get('state')
            o['reason'] = ts.get('reason')
            o['has_ckpt'] = (run / 'checkpoints' / 'latest.pt').is_file() or (run / 'checkpoints' / 'latest.prev.pt').is_file()
            o['has_best'] = (run / 'checkpoints' / 'best_infer.pt').is_file()
            if j['status'] in ('running', 'finished') or o['has_best']:
                rows = Pr.tail_jsonl(run / 'logs' / 'validation.jsonl', 400, 8 * 2**20)
                o['scores'] = [r['score'] for r in rows if isinstance(r.get('score'), (int, float))]
                o['best'] = min(o['scores']) if o['scores'] else None
        obs['jobs'][n] = o
    inv = Pr.nvidia_inventory()
    foreign = Pr.foreign_gpu_use(inv, Pr.compute_apps(), own)
    claims = Pr.v2_claims(P)
    for g in st['gpus']:
        i = g['index']
        if i in claims:
            obs['foreign'][i] = f'V2 run {claims[i]}'
        elif i in foreign:
            # our own children may appear under a different PID namespace only in containers; tolerate small use
            obs['foreign'][i] = ', '.join(f'pid {a["pid"]} ({a["mib"]:.0f} MiB)' for a in foreign[i])
    return obs


def python_exe(P: Pr.Paths) -> str:
    return str(P.python) if P.python.exists() else sys.executable


def child_env(P: Pr.Paths, gpu: dict | None) -> dict:
    env = dict(os.environ)
    env.update(MAX_HOME=str(P.home), MAX_DATA=str(P.data), MAX_RUNS=str(P.runs), HF_HOME=str(P.hf),
               TORCH_HOME=str(P.torch_home), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env.setdefault('OMP_NUM_THREADS', '4')
    env['PYTHONPATH'] = str(Pr.REPO) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    if gpu is not None:
        env.update(Pr.gpu_env(gpu['index'], gpu.get('uuid', '')))
    return env


def trainer_command(P: Pr.Paths, st: dict, j: dict, budget_hours: float) -> list[str]:
    run = Path(j['run_dir'])
    cmd = [python_exe(P), '-m', Pr.TRAINER_MODULE, '--run-dir', str(run), '--arch', j['arch'], '--data-root', str(P.data),
           '--plan', f'@{run / "plan.json"}', '--micro-batch', str(j['micro']), '--accum', str(j['accum']),
           '--workers', str(j.get('workers', 6)), '--budget-hours', f'{budget_hours:.3f}',
           '--deadline', f'{training_deadline(st):.0f}', '--expected-img-s', f'{float(j.get("img_s", 0)):.2f}']
    for flag, key in (('--grad-ckpt', 'grad_ckpt'), ('--channels-last', 'channels_last'), ('--compile', 'compile')):
        if j.get(key):
            cmd.append(flag)
    ck = run / 'checkpoints'
    if (ck / 'latest.pt').is_file() or (ck / 'latest.prev.pt').is_file():
        cmd.append('--resume')
    elif j.get('parent_checkpoint'):
        cmd += ['--extend-from', j['parent_checkpoint']]
    return cmd


def spawn(P: Pr.Paths, st: dict, name: str, gpu_index: int, budget_hours: float | None) -> int:
    j = st['jobs'][name]
    run = Path(j['run_dir'])
    gpu = next(g for g in st['gpus'] if g['index'] == gpu_index)
    if j.get('kind') == 'eval':
        logs = run / 'logs'
        cmd = [python_exe(P), '-m', Pr.EVAL_MODULE, '--checkpoint', str(run / 'checkpoints' / 'best_infer.pt'),
               '--data-root', str(P.data), '--out', str(run / 'eval')]
    else:
        logs = run / 'logs'
        run.mkdir(parents=True, exist_ok=True)
        if not (run / 'plan.json').exists():
            Pr.write_json(run / 'plan.json', j['plan'])
        cmd = trainer_command(P, st, j, budget_hours or float(j.get('budget_hours', 1.0)))
    logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    log_path = logs / (f'eval-{stamp}.log' if j.get('kind') == 'eval' else f'train-{stamp}.log')
    (run / 'STOP').unlink(missing_ok=True) if j.get('kind') != 'eval' else None
    with open(log_path, 'ab') as log:
        log.write(f'[{Pr.now()}] {" ".join(cmd)}\n'.encode())
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=child_env(P, gpu), cwd=str(Pr.REPO), start_new_session=True)
    if j.get('kind') != 'eval':
        cur = logs / 'current.log'
        if cur.is_symlink() or cur.exists():
            cur.unlink()
        cur.symlink_to(log_path.name)
        Pr.write_json(run / 'run_state.json', {
            'state': 'running', 'kind': 'v3', 'module': Pr.TRAINER_MODULE, 'trainer_pid': proc.pid,
            'supervisor_pid': os.getpid(), 'gpu_ids': [gpu_index], 'gpu_uuids': [gpu.get('uuid', '')],
            'gpu_names': [gpu.get('name', '')], 'gpus': 1, 'started': Pr.now(), 'command': cmd, 'log': str(log_path)})
    j.update(status='running', pid=proc.pid, gpu=gpu_index, started_epoch=time.time(), log=str(log_path),
             stop_requested=False)
    j['attempts'] = int(j.get('attempts', 0)) + 1
    j.setdefault('launches', []).append({'time': Pr.now(), 'gpu': gpu_index, 'pid': proc.pid, 'command': cmd})
    return proc.pid


def end_run_state(run: Path, status: str, reason: str, code) -> None:
    rs = Pr.read_json(run / 'run_state.json', {}) or {}
    if rs:
        rs.update(state={'finished': 'finished', 'stopped_budget': 'stopped', 'stopped_user': 'stopped'}.get(status, 'failed'),
                  reason=reason, exit_code=code, ended=Pr.now())
        Pr.write_json(run / 'run_state.json', rs)


def new_extension(st: dict, P: Pr.Paths, parent: str, hours: float, why: str) -> str:
    pj = st['jobs'][parent]
    name = extension_name(parent)
    cfg = st['configs'][pj['arch']]
    timing = {'t3': cfg['t3'], 'val_s': cfg.get('val_s', 120.0)}
    ve = int(pj['plan']['val_every'])
    steps = B.extension_steps(hours * 3600, timing, ve)
    run = P.run(name)
    plan = {'total_steps': steps, 'stage2_steps': 0, 'stage3_steps': steps, 'val_every': ve,
            'step_marks': [steps * q // 4 for q in (1, 2, 3, 4)]}
    st['jobs'][name] = {'name': name, 'arch': pj['arch'], 'kind': 'extension', 'run_dir': str(run), 'status': 'queued',
                        'plan': plan, 'budget_hours': hours, 'micro': pj['micro'], 'accum': pj['accum'],
                        'grad_ckpt': pj.get('grad_ckpt'), 'channels_last': pj.get('channels_last'),
                        'compile': pj.get('compile'), 'workers': pj.get('workers', 6), 'img_s': pj.get('img_s'),
                        'parent': parent, 'parent_checkpoint': str(Path(pj['run_dir']) / 'checkpoints' / 'final.pt'),
                        'share': False, 'attempts': 0}
    st['extension'] = {'decided': True, 'name': name, 'parent': parent, 'why': why, 'steps': steps, 'hours': hours,
                       'time': Pr.now()}
    return name


def execute(P: Pr.Paths, st: dict, acts: list[dict], exit_codes: dict[int, int]) -> None:
    jobs = st['jobs']
    for a in acts:
        k = a['kind']
        if k == 'mark':
            j = jobs[a['job']]
            prev = j['status']
            if prev == 'running' and j.get('kind') != 'eval':
                end_run_state(Path(j['run_dir']), a['status'], a.get('reason', ''), exit_codes.get(j.get('pid')))
            j['status'] = a['status']
            j['reason'] = a.get('reason')
            for key in ('micro', 'accum', 'grad_ckpt', 'compile'):
                if key in a:
                    j[key] = a[key]
            if a['status'] == 'queued' and a.get('front'):
                for q in st['queues']:
                    if a['job'] in q:
                        q.remove(a['job'])
                        q.insert(0, a['job'])
                if not any(a['job'] in q for q in st['queues']):
                    gi = next(i for i, g in enumerate(st['gpus']) if g['index'] == j.get('gpu', st['gpus'][0]['index']))
                    st['queues'][gi].insert(0, a['job'])
            event(P, st, f'{a["job"]}: {prev} -> {a["status"]} ({a.get("reason", "")})'
                  + (f'; micro-batch {a["micro"]} x {a["accum"]}' if 'micro' in a else ''))
        elif k == 'queue_eval':
            src = jobs[a['of']]
            name = f'eval:{a["of"]}'
            if name not in jobs or jobs[name]['status'] in TERMINAL + ('failed',):
                jobs[name] = {'name': name, 'kind': 'eval', 'arch': src['arch'], 'run_dir': src['run_dir'], 'status': 'queued',
                              'attempts': 0, 'of': a['of']}
                event(P, st, f'{a["of"]}: official-split evaluation queued')
        elif k == 'launch':
            try:
                pid = spawn(P, st, a['job'], a['gpu'], a.get('budget_hours'))
                event(P, st, f'{a["job"]}: started on physical GPU {a["gpu"]} (pid {pid}'
                      + (f', budget {a["budget_hours"]:.2f} h)' if a.get('budget_hours') else ')'))
            except Exception as error:  # noqa: BLE001
                jobs[a['job']]['status'] = 'gave_up'
                jobs[a['job']]['reason'] = f'launch failed: {type(error).__name__}: {error}'
                event(P, st, f'{a["job"]}: launch failed: {error}')
        elif k == 'create_extension':
            name = new_extension(st, P, a['parent'], a['hours'], a['why'])
            ej = jobs[name]
            if ej['plan']['total_steps'] <= 0:
                ej['status'] = 'skipped'
                event(P, st, f'extension of {a["parent"]}: not enough time for one validation interval')
                continue
            gi = next(i for i, g in enumerate(st['gpus']) if g['index'] == a['gpu'])
            st['queues'][gi].append(name)
            event(P, st, f'extension decided: {a["why"]} -> {name}, {ej["plan"]["total_steps"]} steps in '
                         f'{a["hours"]:.2f} h on physical GPU {a["gpu"]}')
            pid = spawn(P, st, name, a['gpu'], a['hours'])
            event(P, st, f'{name}: started on physical GPU {a["gpu"]} (pid {pid})')
        elif k == 'stop':
            j = jobs[a['job']]
            (Path(j['run_dir']) / 'STOP').write_text(f'{Pr.now()} {a["why"]}\n')
            j['stop_requested'] = True
            event(P, st, f'{a["job"]}: stop requested ({a["why"]})')
        elif k == 'terminate':
            j = jobs[a['job']]
            module = Pr.EVAL_MODULE if j.get('kind') == 'eval' else Pr.TRAINER_MODULE
            if Pr.process_matches(j.get('pid'), module, str(j['run_dir'])):
                try:
                    os.kill(int(j['pid']), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            event(P, st, f'{a["job"]}: terminated ({a["why"]})')
        elif k == 'finish':
            st['finished'] = True
            st['finished_time'] = Pr.now()
            event(P, st, 'all experiments settled; writing the final report')


def reap() -> dict[int, int]:
    codes = {}
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
        codes[pid] = os.waitstatus_to_exitcode(status) if hasattr(os, 'waitstatus_to_exitcode') else status >> 8
    return codes


def write_report(P: Pr.Paths, st: dict, trigger: str = 'scheduler heartbeat', force: bool = True) -> None:
    try:
        from . import report
        report.write(P, st, trigger, force=force)         # atomic; never raises (report.write catches everything)
    except Exception as error:  # noqa: BLE001
        event(P, st, f'report failed: {type(error).__name__}: {error}')


def supervise() -> int:
    P = Pr.Paths()
    lock = Pr.FileLock(P.state / 'supervisor.lock')
    if not lock.acquire():
        return 0
    stop = {'flag': False}

    def handle(*_):
        stop['flag'] = True
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, handle)
    Pr.write_json(P.state / 'supervisor.json', {'pid': os.getpid(), 'started': Pr.now(), 'heartbeat': Pr.now()})
    exit_codes: dict[int, int] = {}
    last_report = 0.0
    st = load(P)
    if not st.get('jobs'):
        return 1
    event(P, st, f'supervisor {os.getpid()} started')
    save(P, st)
    while not stop['flag']:
        exit_codes.update(reap())
        st = load(P)
        apply_requests(P, st)
        try:
            obs = observe(P, st, exit_codes)
            acts = decide(st, obs, time.time())
            execute(P, st, acts, exit_codes)
            changed = [a for a in acts if a['kind'] in ('mark', 'launch', 'create_extension', 'queue_eval', 'finish')]
            if changed:
                save(P, st)
                write_report(P, st, 'scheduler event: ' + ', '.join(f'{a["kind"]} {a.get("job") or a.get("parent") or ""}'.strip() for a in changed[:4]))
        except Exception as error:  # noqa: BLE001  keep supervising; record the error
            event(P, st, f'supervisor error: {type(error).__name__}: {error}')
            import traceback
            Pr.append_line(P.state / 'supervisor.log', traceback.format_exc())
            from . import report
            report.record_failure(P.state, 'scheduler', f'{type(error).__name__}: {error}', tb=traceback.format_exc())
            write_report(P, st, 'scheduler error')
        st['supervisor'] = {'pid': os.getpid(), 'heartbeat': Pr.now(), 'heartbeat_epoch': time.time()}
        save(P, st)
        Pr.write_json(P.state / 'supervisor.json', {'pid': os.getpid(), 'heartbeat': Pr.now(), 'heartbeat_epoch': time.time()})
        if st.get('finished'):
            write_report(P, st, 'completion')
            save(P, st)
            break
        if time.time() - last_report > REPORT_EVERY_S:
            write_report(P, st, 'scheduler heartbeat')
            last_report = time.time()
            save(P, st)
        for _ in range(int(POLL_S)):
            if stop['flag']:
                break
            time.sleep(1)
    st = load(P)
    event(P, st, f'supervisor {os.getpid()} exiting' + (' (signal; runs keep going)' if stop['flag'] else ''))
    save(P, st)
    lock.release()
    return 0


def apply_requests(P: Pr.Paths, st: dict) -> None:
    """Budget extensions are applied only from explicit authorisation files written by train_v3.sh."""
    req_dir = P.state / 'requests'
    if not req_dir.is_dir():
        return
    for f in sorted(req_dir.glob('*.json')):
        r = Pr.read_json(f, {}) or {}
        if r.get('kind') == 'authorize_extra_hours' and float(r.get('hours', 0)) > 0:
            h = float(r['hours'])
            st['deadline_epoch'] = float(st['deadline_epoch']) + h * 3600
            st['authorized_extra_hours'] = float(st.get('authorized_extra_hours', 0)) + h
            st['finished'] = False
            event(P, st, f'budget extended by {h:g} h on explicit authorisation ({r.get("time")})')
        f.rename(f.with_suffix('.applied'))


def start_detached(P: Pr.Paths) -> int:
    """Start the supervisor in its own session (survives SSH logout). Returns its PID."""
    P.state.mkdir(parents=True, exist_ok=True)
    log = open(P.state / 'supervisor.log', 'ab')
    proc = subprocess.Popen([python_exe(P), '-m', 'depthModelMax.v3.scheduler'], stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True, env=child_env(P, None), cwd=str(Pr.REPO))
    log.close()
    return proc.pid


def supervisor_alive(P: Pr.Paths) -> dict | None:
    rec = Pr.read_json(P.state / 'supervisor.json', {}) or {}
    if rec.get('pid') and Pr.process_matches(rec['pid'], 'depthModelMax.v3.scheduler'):
        return rec
    if Pr.FileLock(P.state / 'supervisor.lock').held_by_other():
        return rec or {'pid': None}
    return None


def initial_jobs(P: Pr.Paths, plan: dict, configs: dict, gpus: list[dict]) -> tuple[dict, list[list[str]]]:
    """Jobs and per-GPU queues from the planner's layout (pure apart from paths)."""
    jobs, queues = {}, []
    spans = plan.get('estimated_spans_h', {})
    for gi, seq in enumerate(plan['layout']):
        q = []
        for slot in seq:
            for arch in slot:
                e = by_arch(arch)
                c = configs[arch]
                est = spans.get(arch, [0, plan['usable_hours']])
                jobs[e.name] = {'name': e.name, 'arch': arch, 'kind': 'initial', 'run_dir': str(P.run(e.name)),
                                'status': 'queued', 'plan': plan['step_plan'], 'gpu': gpus[gi]['index'],
                                'budget_hours': round(max(0.5, (est[1] - est[0]) * 1.3), 3), 'micro': c['micro'],
                                'accum': c['accum'], 'grad_ckpt': c['grad_ckpt'], 'channels_last': c.get('channels_last', False),
                                'compile': c.get('compile', False), 'workers': c.get('workers', 6), 'img_s': c.get('img_s', 0),
                                'share': len(slot) > 1, 'attempts': 0, 'title': e.title}
                q.append(e.name)
        queues.append(q)
    return jobs, queues


ALL_NAMES = tuple(e.name for e in EXPERIMENTS)


if __name__ == '__main__':
    sys.exit(supervise())
