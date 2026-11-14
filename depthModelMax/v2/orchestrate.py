"""``./train.sh``: preflight, legacy hand-over, GPU checks, step plan, and the durable experiment queue.

    ./train.sh                    everything (idempotent: safe to run again at any time)
    ./train.sh --dry-run          phase-1 checks and the planned actions only; stops and starts nothing
    ./train.sh --hours 36         planned hours per experiment for the FIRST plan (ignored once a plan exists)
    ./train.sh --with-control     also queue query_control (historical decoder, shared new settings)
    ./train.sh --restore-legacy   give the GPUs back to query_teacher / query_teacher_v2 (resume both)

Order of work (nothing is stopped before every check that can run while the old jobs still hold the GPUs
has passed):

  phase 1  platform (Linux), venv and pinned torch, both GPUs' identities (UUID through
           CUDA_VISIBLE_DEVICES), dataset caches, cached DINOv2-L and teacher_v2 weights (no download is
           ever attempted: HF_HUB_OFFLINE=1), the three architectures built on the meta device with their
           parameter groups and their teacher_v2 initialization report, unit tests on the CPU, run-directory
           compatibility, and the queue decision.
  hand-over  query_teacher / query_teacher_v2 are asked to stop (each writes a final checkpoint) and the
           checkpoint is verified. They are never killed and never deleted.
  phase 2  full-size stage-3 forward/backward/optimizer steps of every architecture on the GPU it can run
           on (finite losses and gradients, query- and camera-dependence, peak VRAM, step time); the
           step plan (identical steps for all) comes from the slowest architecture.
  queue    a detached supervisor (survives SSH disconnects; one per machine via a lock) launches A on
           GPU 0 and B on GPU 1 and C on the first GPU that frees up, resumes a failed run at most
           ``MAX_RETRIES`` times, and never touches running or finished runs.

State lives in ``$MAX_HOME/runs/_experiments/`` (state.json, supervisor.json, queue.log, preflight-*.json).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import cli as C
from . import experiments as X

REPO = C.REPO
V2 = Path(__file__).resolve().parent
FINGERPRINT_FILES = ('model.py', 'train.py', 'losses.py', 'experiments.py', 'camera.py', 'schedule.py', 'data/dataset.py')
UNIT_TESTS = ('test_schedule', 'test_camera', 'test_experiments', 'test_cli', 'test_dashboard', 'test_v2')
REQUIRED_DATA = (('nyu', 'train'), ('diode', 'train'))
OPTIONAL_DATA = (('hypersim', 'train'), ('vkitti2', 'train'), ('nyu', 'test'), ('diode', 'val_indoor'),
                 ('diode', 'val_outdoor'))
POLL_S = 60


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------

def state_dir(P: C.Paths) -> Path:
    d = P.runs / '_experiments'
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_state(P: C.Paths) -> dict:
    return C.read_json(state_dir(P) / 'state.json', {}) or {}


def save_state(P: C.Paths, st: dict) -> None:
    C.write_json(state_dir(P) / 'state.json', st)


def event(P: C.Paths, st: dict, text: str) -> None:
    st.setdefault('events', []).append({'time': C.now(), 'text': text})
    st['events'] = st['events'][-300:]
    with open(state_dir(P) / 'queue.log', 'a') as f:
        f.write(f'[{C.now()}] {text}\n')


def fingerprint() -> str:
    h = hashlib.sha1()
    for name in FINGERPRINT_FILES:
        h.update((V2 / name).read_bytes())
    return h.hexdigest()[:16]


def supervisor_alive(P: C.Paths) -> dict | None:
    """The queue supervisor's record if its process holds the lock (checked without taking it)."""
    rec = C.read_json(state_dir(P) / 'supervisor.json', {}) or {}
    if rec.get('pid') and C.pid_alive(rec['pid']):
        return rec
    return None


# ----------------------------------------------------------------------------
# Observation and queue execution (shared by train.sh and the supervisor)
# ----------------------------------------------------------------------------

def observe(P: C.Paths, exps: list[X.Experiment]) -> tuple[dict, dict, dict]:
    phases, ckpt = {}, {}
    for e in exps:
        run = P.runs / e.name
        if not run.is_dir():
            phases[e.name], ckpt[e.name] = 'absent', False
            continue
        rs = C.read_json(run / 'run_state.json', {}) or {}
        ts = C.read_json(run / 'status.json', {}) or {}
        has = C.resumable_checkpoint(run)[0] is not None
        phases[e.name] = X.phase_of(C.run_alive(run, rs), rs, ts, has)
        ckpt[e.name] = has
    return phases, ckpt, C.active_gpu_claims(P)


def book_of(st: dict) -> X.Bookkeeping:
    q = st.get('queue', {})
    return X.Bookkeeping(dict(q.get('retries', {})), set(q.get('gave_up', [])))


def store_book(st: dict, book: X.Bookkeeping) -> None:
    st['queue'] = {'retries': book.retries, 'gave_up': sorted(book.gave_up)}


def launch_env() -> dict:
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(REPO))
    return env


def execute(P: C.Paths, st: dict, action: X.Action, plan: dict, book: X.Bookkeeping) -> bool:
    """Run one launch/resume through the workstation CLI (GPU claims, VRAM preflight, detached run supervisor)."""
    py = sys.executable
    if action.kind == 'give_up':
        event(P, st, f'{action.name}: giving up after repeated failures ({action.note})')
        return False
    if action.kind in ('resume', 'relaunch'):
        book.retries[action.name] = book.retries.get(action.name, 0) + 1
    if action.kind == 'resume':
        cmd = [py, '-m', 'depthModelMax.v2.cli', 'resume', '--run', action.name, '--gpus', '1', '--gpu-id', str(action.gpu)]
    else:
        exp = X.by_name(action.name)
        cmd = [py, '-m', 'depthModelMax.v2.cli', 'train', '--run', action.name, '--gpus', '1', '--gpu-id', str(action.gpu),
               '--ablation', exp.ablation, '--init-from', X.INIT_FROM, '--hours', str(plan['cap_hours']),
               '--', *X.trainer_args(plan)]
    event(P, st, f'{action.name}: {action.kind} on physical GPU {action.gpu}')
    with open(state_dir(P) / 'queue.log', 'a') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=launch_env(), cwd=str(REPO)).returncode
    if rc == 0:
        event(P, st, f'{action.name}: started on physical GPU {action.gpu}')
        return True
    if rc == 2:   # the CLI's GPU preflight refused (busy/foreign process on that GPU): not the run's fault
        if action.kind in ('resume', 'relaunch'):
            book.retries[action.name] -= 1
        event(P, st, f'{action.name}: GPU {action.gpu} not usable right now (preflight refused); will retry')
    else:
        event(P, st, f'{action.name}: {action.kind} failed with exit code {rc} (see queue.log)')
    return False


def queue_step(P: C.Paths, st: dict, explicit: bool, gpus: list[int]) -> tuple[list[X.Action], dict]:
    exps = X.enabled(st.get('with_control', False))
    phases, ckpt, claims = observe(P, exps)
    book = book_of(st)
    actions = X.decide(exps, phases, ckpt, claims, gpus, book, explicit=explicit)
    for a in actions:
        if a.kind in ('launch', 'resume', 'relaunch', 'give_up'):
            execute(P, st, a, st['plan'], book)
    store_book(st, book)
    st['last_phases'] = phases
    return actions, phases


def supervise_queue() -> int:
    """Detached loop: one per machine (flock), polls every minute, exits when no experiment is pending."""
    P = C.Paths()
    d = state_dir(P)
    lockf = open(d / 'supervisor.lock', 'a+')
    try:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0
    C.write_json(d / 'supervisor.json', {'pid': os.getpid(), 'started': C.now(), 'heartbeat': C.now()})
    gpus = [g['index'] for g in C.nvidia_inventory()][:2] or [0, 1]
    while True:
        st = load_state(P)
        if not st.get('plan'):
            event(P, st, 'supervisor: no plan in state.json; exiting (run ./train.sh)')
            save_state(P, st)
            return 1
        request = d / 'explicit.request'
        explicit = request.exists()
        if explicit:
            request.unlink(missing_ok=True)
        try:
            actions, phases = queue_step(P, st, explicit, gpus)
        except Exception as error:  # noqa: BLE001  (keep supervising; the error is recorded)
            event(P, st, f'supervisor error: {type(error).__name__}: {error}')
            actions, phases = [], st.get('last_phases', {})
        st['next'] = [a.name for a in actions if a.kind == 'wait' and 'queued' in a.note]
        st['waiting'] = {a.name: a.note for a in actions if a.kind == 'wait'}
        save_state(P, st)
        C.write_json(d / 'supervisor.json', {'pid': os.getpid(), 'started': C.read_json(d / 'supervisor.json', {}).get('started'),
                                             'heartbeat': C.now()})
        exps = X.enabled(st.get('with_control', False))
        if not X.pending(exps, phases, book_of(st)):
            event(P, st, 'supervisor: every experiment is finished, stopped, or given up; exiting')
            save_state(P, st)
            C.write_json(d / 'supervisor.json', {'pid': None, 'ended': C.now()})
            return 0
        time.sleep(POLL_S)


def start_supervisor(P: C.Paths) -> int | None:
    if supervisor_alive(P):
        return None
    log = open(state_dir(P) / 'supervisor.out', 'ab')
    proc = subprocess.Popen([sys.executable, '-m', 'depthModelMax.v2.orchestrate', '_queue'], stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=launch_env(), cwd=str(REPO))
    log.close()
    return proc.pid


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

class Report:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, name: str, ok: bool | None, detail: str = '') -> bool:
        mark = {True: 'ok  ', False: 'FAIL', None: 'warn'}[ok]
        C.say(f'  [{mark}] {name}' + (f': {detail}' if detail else ''))
        self.items.append({'check': name, 'ok': ok, 'detail': detail})
        return ok is not False

    @property
    def failed(self) -> list[dict]:
        return [i for i in self.items if i['ok'] is False]


def check_environment(P: C.Paths, rep: Report) -> list[dict]:
    rep.add('platform', sys.platform.startswith('linux'), sys.platform)
    rep.add('python', True, f'{sys.executable} ({sys.version.split()[0]})')
    try:
        import torch
        rep.add('pytorch', torch.version.cuda is not None, f'{torch.__version__}, CUDA {torch.version.cuda}')
    except Exception as error:  # noqa: BLE001
        rep.add('pytorch', False, f'cannot import torch: {error}')
        return []
    inv = C.nvidia_inventory()
    rep.add('two GPUs', len(inv) >= 2, ', '.join(f'{g["index"]}: {g["name"]}' for g in inv) or 'nvidia-smi found none')
    if inv and not all('3090' in g['name'] for g in inv[:2]):
        rep.add('RTX 3090', None, 'expected two RTX 3090s; plans are measured on the actual GPUs anyway')
    for g in inv[:2]:
        env = {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(g['index'])}
        facts = C.probe(P, 1, env)
        problems = C.preflight_problems(facts, 1, 0.0, C.read_json(P.env_record), False, [g['uuid']], [g['index']])
        dev = (facts.get('devices') or [{}])[0]
        rep.add(f'GPU {g["index"]} identity and CUDA', not problems,
                '; '.join(problems) or f'{dev.get("name")} uuid {dev.get("uuid")} is cuda:0 when isolated, compute ok, '
                                       f'{dev.get("free_gib", 0):.1f}/{dev.get("total_gib", 0):.1f} GiB free')
    return inv


def check_data(P: C.Paths, rep: Report) -> None:
    from .data.common import split_dir, validate_split
    for dataset, split in REQUIRED_DATA:
        ok, why = validate_split(split_dir(P.data, dataset, split), quick=True)
        rep.add(f'data {dataset}/{split}', ok, why if not ok else 'ready')
    for dataset, split in OPTIONAL_DATA:
        ok, why = validate_split(split_dir(P.data, dataset, split), quick=True)
        rep.add(f'data {dataset}/{split}', True if ok else None, 'ready' if ok else f'{why} (skipped by training / final eval)')


def check_weights(P: C.Paths, rep: Report) -> None:
    os.environ.setdefault('HF_HOME', str(P.hf))
    from .model import BACKBONES
    timm_id = BACKBONES['large'][0]
    try:
        from huggingface_hub import try_to_load_from_cache
        found = [try_to_load_from_cache(f'timm/{timm_id}', f) for f in ('model.safetensors', 'pytorch_model.bin')]
        path = next((f for f in found if isinstance(f, str)), None)
    except Exception as error:  # noqa: BLE001
        path, found = None, [str(error)]
    rep.add('DINOv2-L weights cached', path is not None,
            path or f'timm/{timm_id} is not in {os.environ["HF_HOME"]}; nothing is downloaded automatically')
    init = P.runs / X.INIT_FROM / 'checkpoints' / 'best_infer.pt'
    ok, why = C.checkpoint_ok(init)
    rep.add(f'{X.INIT_FROM} best_infer.pt (initialization source)', ok, str(init) if ok else why)


def check_architectures(P: C.Paths, rep: Report, exps: list[X.Experiment]) -> dict:
    """Build every architecture on the meta device: config, parameter counts, groups, init compatibility."""
    import torch
    from . import train as T
    from .model import DepthModelV2, _checkpoint_state, count_parameters
    out = {}
    src = None
    init = P.runs / X.INIT_FROM / 'checkpoints' / 'best_infer.pt'
    if init.is_file():
        try:
            src = _checkpoint_state(torch.load(init, map_location='cpu', mmap=True, weights_only=False))
        except Exception as error:  # noqa: BLE001
            rep.add('read teacher_v2 tensors', False, str(error))
    with tempfile.TemporaryDirectory() as tmp:
        for e in exps:
            try:
                args = T.parse_args(['--run-dir', tmp, '--ablation', e.ablation, '--no-pretrained', *X.trainer_args(
                    {'stage2_steps': 1000, 'stage3_steps': 1000})])
                cfg = T.model_config(args)
                with torch.device('meta'):
                    model = DepthModelV2(cfg)
                counts = count_parameters(model)
                groups, layout = T.param_groups(model, args)
                own = model.state_dict()
                reuse = sum(1 for k, v in own.items() if src is not None and k in src and tuple(src[k].shape) == tuple(v.shape))
                out[e.name] = {'params_total': counts['total'], 'params_new': counts['new'],
                               'groups': {k[6:]: v for k, v in counts.items() if k.startswith('group_')},
                               'optimizer_groups': len(groups), 'init_reused_tensors': reuse, 'tensors': len(own),
                               'camera_rays': cfg.camera_rays, 'spatial_query': cfg.spatial_query}
                rep.add(f'architecture {e.name}', True,
                        f'{counts["total"] / 1e6:.2f} M parameters ({counts["new"] / 1e6:.2f} M outside the backbone), '
                        f'{len(groups)} AdamW groups, {reuse}/{len(own)} tensors from {X.INIT_FROM}')
            except Exception as error:  # noqa: BLE001
                rep.add(f'architecture {e.name}', False, f'{type(error).__name__}: {error}')
    return out


def check_runs(P: C.Paths, rep: Report, exps: list[X.Experiment], plan: dict | None) -> None:
    rep.add('runs directory writable', os.access(P.runs, os.W_OK), str(P.runs))
    for e in exps:
        run = P.runs / e.name
        if C.protected(e.name):
            rep.add(f'run {e.name}', False, 'name is protected')
            continue
        cfg = C.read_json(run / 'config.json', {}) or {}
        args = cfg.get('args') or {}
        if not cfg:
            rep.add(f'run {e.name}', True, 'new' if not run.exists() else 'exists, no training config yet')
            continue
        problems = []
        if args.get('ablation') != e.ablation:
            problems.append(f'ablation {args.get("ablation")} != {e.ablation}')
        if plan and (cfg.get('schedule') or {}).get('stage3_steps') not in (None, plan['stage3_steps']):
            problems.append(f'stage-3 steps {cfg["schedule"]["stage3_steps"]} != plan {plan["stage3_steps"]}')
        rep.add(f'run {e.name}', not problems, '; '.join(problems) or 'existing run matches its experiment')


def run_unit_tests(rep: Report) -> bool:
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(REPO)}
    cmd = [sys.executable, '-m', 'unittest', *[f'depthModelMax.v2.tests.{t}' for t in UNIT_TESTS]]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(REPO), timeout=3600)
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or ['']
    return rep.add('unit tests (CPU, includes tiny forward/backward of all three architectures)', r.returncode == 0,
                   f'{tail[0]} in {time.time() - t0:.0f} s' + ('' if r.returncode == 0 else '\n' + (r.stdout + r.stderr)[-3000:]))


def gpu_check(ablation: str, steps: int = 2) -> dict:
    """Full-size stage 2 and stage 3 optimizer steps on cuda:0 (isolated by the caller). Prints GPUCHECK_JSON."""
    import numpy as np
    import torch
    from . import train as T
    from .model import normalize
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    ident = T.gpu_identity(device)
    args = T.parse_args(['--run-dir', tempfile.mkdtemp(), '--ablation', ablation, '--no-pretrained',
                         *X.trainer_args({'stage2_steps': 1000, 'stage3_steps': 1000})])
    accum = max(1, args.global_batch // args.batch)
    lcfg, amp = T.loss_config(args), torch.cuda.is_bf16_supported()
    H, W = args.crop
    B = args.batch
    g = torch.Generator().manual_seed(0)
    depth = torch.exp(torch.rand(B, 1, H, W, generator=g) * 3 - 0.5)
    batch = {'rgb': torch.randint(0, 255, (B, 3, H, W), dtype=torch.uint8, generator=g), 'depth': depth,
             'mask': torch.ones(B, 1, H, W, dtype=torch.bool), 'dmin': torch.full((B,), 0.1), 'dmax': torch.full((B,), 50.0),
             'camera': torch.tensor([[0.9 * W, 0.9 * W, (W - 1) / 2, (H - 1) / 2]] * B), 'focal': torch.full((B,), 0.9 * W)}
    res: dict = {'ablation': ablation, 'gpu': ident, 'accum': accum, 'batch': B, 'ok': True, 'problems': []}
    for stage in (2, 3):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        blocks = 0 if stage == 2 else args.unfreeze_blocks
        model, wrapped, opt, trainable = T.build(args, device, stage, None, blocks)
        for grp in opt.param_groups:
            grp['lr'] = 0.0
        times = []
        for i in range(steps + 1):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for a in range(accum):
                terms = T.micro_step(model, wrapped, batch, device, amp, lcfg, 1 / accum, a == accum - 1)
            gnorm = T.optimizer_step(model, opt, args.clip)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
            bad = [k for k, v in terms.items() if not torch.isfinite(v)]
            if bad or not np.isfinite(gnorm) or gnorm == 0:
                res['ok'] = False
                res['problems'].append(f'stage {stage}: non-finite {bad} or gradient norm {gnorm}')
        res[str(stage)] = {'step_s': float(np.median(times[1:])), 'trainable': trainable,
                           'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
                           'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
                           'losses': {k: float(v) for k, v in terms.items() if not k.startswith('diag')}}
        if stage == 3:
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, enabled=amp):
                x = normalize(batch['rgb'][:1].to(device).float() / 255)
                q = model.default_queries(1, 16, device)
                K = batch['camera'][:1].to(device)
                out = model(x, queries=q, camera=K)
                res['query_dependence'] = float(out['S'].float().std(1).mean())
                if model.config.camera_rays:
                    K2 = K.clone()
                    K2[:, :2] *= 1.3
                    out2 = model(x, queries=q, camera=K2)
                    res['camera_dependence'] = float((out2['log_depth'] - out['log_depth']).abs().mean())
            if res['query_dependence'] <= 0:
                res['ok'] = False
                res['problems'].append('responses do not depend on the query distance')
            if model.config.camera_rays and res.get('camera_dependence', 0) <= 0:
                res['ok'] = False
                res['problems'].append('camera intrinsics do not change the prediction')
        del model, wrapped, opt
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    res['total_gib'] = total
    if res['3']['peak_reserved_gib'] > total - 0.75:
        res['ok'] = False
        res['problems'].append(f'stage 3 needs {res["3"]["peak_reserved_gib"]:.1f} GiB of {total:.1f}')
    print('GPUCHECK_JSON ' + json.dumps(res), flush=True)
    return res


def run_gpu_checks(rep: Report, inv: list[dict], exps: list[X.Experiment]) -> dict:
    """Each GPU tests every architecture that may run on it; the two GPUs work in parallel."""
    work: dict[int, list[X.Experiment]] = {g['index']: [] for g in inv[:2]}
    for e in exps:
        for gi in work:
            if e.gpu is None or e.gpu == gi:
                work[gi].append(e)
    results: dict[str, dict] = {}

    def worker(gi: int, items: list[X.Experiment]) -> None:
        g = next(x for x in inv if x['index'] == gi)
        env = {**launch_env(), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(gi), 'MAX_GPU_IDS': str(gi),
               'MAX_GPU_UUIDS': g['uuid']}
        for e in items:
            r = subprocess.run([sys.executable, '-m', 'depthModelMax.v2.orchestrate', '_gpucheck', e.ablation],
                               capture_output=True, text=True, env=env, cwd=str(REPO), timeout=3600)
            line = next((ln for ln in r.stdout.splitlines()[::-1] if ln.startswith('GPUCHECK_JSON ')), None)
            res = json.loads(line[len('GPUCHECK_JSON '):]) if line else {
                'ok': False, 'problems': [f'exit {r.returncode}: {(r.stderr or r.stdout)[-1500:]}']}
            results[f'{e.name}@{gi}'] = res

    threads = [threading.Thread(target=worker, args=(gi, items)) for gi, items in work.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for key, r in sorted(results.items()):
        if r.get('ok'):
            rep.add(f'GPU check {key}', True,
                    f'stage 2 {r["2"]["step_s"]:.2f} s/step, stage 3 {r["3"]["step_s"]:.2f} s/step (16 images), '
                    f'stage-3 peak {r["3"]["peak_reserved_gib"]:.1f}/{r["total_gib"]:.1f} GiB, query dependence '
                    f'{r.get("query_dependence", 0):.3g}' + (f', camera dependence {r["camera_dependence"]:.3g}'
                                                            if 'camera_dependence' in r else ''))
        else:
            rep.add(f'GPU check {key}', False, '; '.join(r.get('problems', [])))
    return results


# ----------------------------------------------------------------------------
# Legacy hand-over
# ----------------------------------------------------------------------------

def stop_legacy(P: C.Paths, rep: Report) -> bool:
    """Ask each live legacy run to stop (it checkpoints first) and verify. Never kills, never deletes."""
    ok = True
    for name in X.LEGACY_RUNS:
        run = P.runs / name
        if not run.is_dir() or not C.run_alive(run):
            rep.add(f'legacy {name}', True, 'not running; checkpoints untouched')
            continue
        before = (C.read_json(run / 'checkpoints' / 'latest.json', {}) or {}).get('step')
        C.say(f'  stopping {name} gracefully (it writes a checkpoint first; up to 60 min) ...')
        r = subprocess.run([sys.executable, '-m', 'depthModelMax.v2.cli', 'stop', '--run', name, '--wait', '3600'],
                           capture_output=True, text=True, env=launch_env(), cwd=str(REPO))
        side = C.read_json(run / 'checkpoints' / 'latest.json', {}) or {}
        good, why = C.checkpoint_ok(run / 'checkpoints' / 'latest.pt')
        stopped = r.returncode == 0 and not C.run_alive(run)
        ok &= rep.add(f'legacy {name} stopped', stopped and good,
                      f'final checkpoint step {side.get("step")} (was {before}), {why}' if stopped else
                      f'did not stop in time ({r.stdout.strip()[-300:]}); nothing new is launched')
    return ok


def restore_legacy(P: C.Paths) -> int:
    rc = 0
    for gpu, name in enumerate(X.LEGACY_RUNS):
        run = P.runs / name
        if not run.is_dir() or C.run_alive(run):
            continue
        C.say(f'resuming {name} on physical GPU {gpu}')
        rc |= subprocess.run([sys.executable, '-m', 'depthModelMax.v2.cli', 'resume', '--run', name, '--gpus', '1',
                              '--gpu-id', str(gpu)], env=launch_env(), cwd=str(REPO)).returncode
    return rc


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def summary(P: C.Paths, st: dict) -> None:
    exps = X.enabled(st.get('with_control', False))
    phases, _, claims = observe(P, exps)
    plan = st.get('plan') or {}
    C.say('')
    C.say('experiments')
    for e in exps:
        run = P.runs / e.name
        rs = C.read_json(run / 'run_state.json', {}) or {}
        ts = C.read_json(run / 'status.json', {}) or {}
        gpu = rs.get('gpu_ids') or ([e.gpu] if e.gpu is not None else None)
        where = f'GPU {",".join(map(str, gpu))}' if gpu else 'first free GPU'
        step = f'step {ts.get("step")}/{ts.get("total_steps")}' if ts.get('step') is not None else ''
        note = (st.get('waiting') or {}).get(e.name, '')
        C.say(f'  {e.name:18s} {phases[e.name]:15s} {where:15s} {step}  {note}')
    if plan:
        C.say(f'plan     {plan["stage2_steps"]:,} + {plan["stage3_steps"]:,} steps x 16 images for every experiment; about '
              f'{plan["estimated_hours"]} h each, hard cap {plan["cap_hours"]} h')
    sup = supervisor_alive(P)
    C.say(f'queue    supervisor {"running, pid " + str(sup["pid"]) if sup else "not running"}; log '
          f'{state_dir(P) / "queue.log"}')
    C.say('watch    ./monitor.sh        (read-only; q quits, training keeps running; you can log out)')


# ----------------------------------------------------------------------------
# train.sh
# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='train.sh', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--hours', type=float, default=X.DEFAULT_TARGET_HOURS)
    ap.add_argument('--with-control', action='store_true')
    ap.add_argument('--skip-tests', action='store_true', help='skip the CPU unit tests (not recommended)')
    ap.add_argument('--restore-legacy', action='store_true')
    a = ap.parse_args(argv)
    os.umask(0o077)
    P = C.Paths()
    if not sys.platform.startswith('linux'):
        C.fail(f'GPU training runs on the Linux workstation only (this is {sys.platform}); nothing was started')
    if a.restore_legacy:
        return restore_legacy(P)
    st = load_state(P)
    st['with_control'] = st.get('with_control', False) or a.with_control
    exps = X.enabled(st['with_control'])
    rep = Report()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    C.say(f'DepthModelMax V2 experiments: {", ".join(e.name for e in exps)}   (state {state_dir(P)})')

    if supervisor_alive(P):
        (state_dir(P) / 'explicit.request').touch()   # the supervisor re-checks stopped/failed runs within a minute
        C.say('the queue supervisor is already running; asked it to re-check stopped and failed runs')
        summary(P, st)
        return 0

    C.say('phase 1: checks that run while the old jobs still hold the GPUs')
    inv = check_environment(P, rep)
    check_data(P, rep)
    check_weights(P, rep)
    st['architectures'] = check_architectures(P, rep, exps)
    check_runs(P, rep, exps, st.get('plan'))
    fp = fingerprint()
    if a.skip_tests:
        rep.add('unit tests', None, 'skipped (--skip-tests)')
    elif st.get('tests_passed') == fp:
        rep.add('unit tests', True, 'already passed for this code version')
    elif run_unit_tests(rep):
        st['tests_passed'] = fp
    phases, ckpt, claims = observe(P, exps)
    legacy_claims = {g: r for g, r in claims.items() if r in X.LEGACY_RUNS}
    after = {g: r for g, r in claims.items() if r not in X.LEGACY_RUNS}
    gpus = [g['index'] for g in inv[:2]] or [0, 1]
    actions = X.decide(exps, phases, ckpt, after, gpus, book_of(st), explicit=True)
    work = [x for x in actions if x.kind in ('launch', 'resume', 'relaunch')]
    for x in actions:
        C.say(f'  plan: {x.kind:8s} {x.name}' + (f' on GPU {x.gpu}' if x.gpu is not None else '') + (f' ({x.note})' if x.note else ''))
    C.write_json(state_dir(P) / f'preflight-{stamp}.json', {'items': rep.items, 'actions': [vars(x) for x in actions],
                                                            'architectures': st.get('architectures')})
    if rep.failed:
        C.say(f'\n{len(rep.failed)} check(s) failed; nothing was stopped or started. Report: '
              f'{state_dir(P) / f"preflight-{stamp}.json"}')
        save_state(P, st)
        return 1
    if a.dry_run:
        C.say('\n--dry-run: all phase-1 checks passed; nothing was stopped or started')
        save_state(P, st)
        return 0
    if not work and not X.pending(exps, phases, book_of(st)):
        C.say('nothing to start')
        save_state(P, st)
        summary(P, st)
        return 0

    if work and legacy_claims:
        C.say('hand-over: stopping the old experiments (checkpoints kept)')
        if not stop_legacy(P, rep):
            save_state(P, st)
            return 1
    need_gpu_checks = work and st.get('gpu_checks_passed') != fp
    if need_gpu_checks:
        busy = {g: r for g, r in C.active_gpu_claims(P).items()}
        if busy:
            C.say(f'GPUs still in use by {busy}; GPU checks need idle GPUs. Nothing was started.')
            save_state(P, st)
            return 1
        C.say('phase 2: full-size stage-3 checks on the GPUs (a few minutes)')
        results = run_gpu_checks(rep, inv, exps)
        st['gpu_checks'] = results
        if rep.failed:
            C.say('GPU checks failed; nothing was started. The old runs are stopped with intact checkpoints; '
                  'give them their GPUs back with ./train.sh --restore-legacy')
            save_state(P, st)
            return 1
        st['gpu_checks_passed'] = fp
        timings: dict[str, dict] = {}
        for key, r in results.items():
            name = key.split('@')[0]
            t = timings.setdefault(name, {'2': 0.0, '3': 0.0})
            t['2'], t['3'] = max(t['2'], r['2']['step_s']), max(t['3'], r['3']['step_s'])
        if not st.get('plan'):
            st['plan'] = {**X.plan_steps(timings, a.hours), 'created': C.now(), 'code': fp}
            event(P, st, f'plan: {st["plan"]["stage2_steps"]} + {st["plan"]["stage3_steps"]} steps, cap '
                         f'{st["plan"]["cap_hours"]} h (slowest architecture, target {a.hours} h)')
        else:
            C.say('  keeping the existing step plan so all experiments stay comparable')
    if not st.get('plan'):
        C.fail('no step plan yet and no GPU check was possible; run ./train.sh again when the GPUs are idle')
    n_events = len(st.get('events', []))
    save_state(P, st)
    (state_dir(P) / 'explicit.request').touch()
    pid = start_supervisor(P)
    C.say(f'queue supervisor started (pid {pid}); launching ...')
    t0 = time.time()
    while work and time.time() - t0 < 180:
        time.sleep(5)
        new = load_state(P).get('events', [])[n_events:]
        done = [ev for ev in new if 'started on physical GPU' in ev['text'] or 'failed' in ev['text']
                or 'not usable' in ev['text']]
        if len(done) >= len(work):
            break
    summary(P, load_state(P))
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '_queue':
        sys.exit(supervise_queue())
    if len(sys.argv) > 2 and sys.argv[1] == '_gpucheck':
        sys.exit(0 if gpu_check(sys.argv[2]).get('ok') else 1)
    sys.exit(main())
