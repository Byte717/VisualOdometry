"""``scripts/max``: the one command for DepthModelMax V2 on the workstation.

Normal workflow::

    ./scripts/max setup                      # private venv, pinned CUDA PyTorch, verified
    ./scripts/max data                       # prepare / verify NYU + DIODE caches
    ./scripts/max train --run query_teacher  # GPU checks, then detached 2-GPU training
    ./scripts/max status                     # state, progress, metrics, GPUs, checkpoints, errors

Also: ``stop``, ``resume``, ``export``, ``logs``, and the optional ``profile``,
``bench``, ``eval``, ``validate``, ``ablate``. ``./scripts/max help`` prints the workflow.

Design: this module imports only the standard library, so it runs before the
venv exists. Anything that needs PyTorch (GPU checks, environment
verification, resume compatibility) runs in a subprocess of the venv's Python,
so this process never holds a CUDA context. A detached *supervisor* process
(``start_new_session``, survives logout unless logind kills user processes)
holds an exclusive ``flock`` on ``RUN/.lock`` for as long as the trainer
runs, records the outcome in ``RUN/run_state.json``, and removes ``RUN/STOP``
afterwards. The kernel releases the lock if the supervisor dies, so a stale
"running" state is detected and corrected instead of trusted.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .schedule import projection, saved_world_size   # standard library only, like this module

REPO = Path(__file__).resolve().parents[2]
PINS = {'torch': '2.9.1', 'torchvision': '0.24.1', 'cuda': 'cu128'}   # CUDA 12.8 wheels: NVIDIA driver >= 570
TORCH_INDEX = 'https://download.pytorch.org/whl/{cuda}'
PYPI = 'https://pypi.org/simple'
EXPECTED_GPUS = 2
MIN_FREE_GIB = {'small': 4.0, 'base': 8.0, 'large': 18.0, 'giant': 22.0}   # per GPU, before training starts
PROTECTED_RUNS = ('teacher_v2',)          # never resumed or written by this tool (plus $MAX_PROTECTED_RUNS)
DEFAULT_INIT_RUN = 'teacher_v2'
RUN_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$')
CHECKPOINTS = ('latest.pt', 'latest.prev.pt', 'best_infer.pt')
ERROR_PATTERNS = re.compile(r'Traceback|Error|error:|out of memory|OOM|NCCL|Killed|non-finite|SIGKILL|exitcode', re.I)
TRAIN_DEFAULTS = ['--hours', '40', '--final-eval']
# Named sets of trainer options for experiments (``train --preset NAME``); options after -- still win.
PRESETS = {
    # query_teacher_v2: metric-consistent zoom (NYU has only 795 images), conservative stage-3 fine-tuning
    # (half the new-layer peak lr, 2000-step warmup, layer-wise backbone lr decay 0.9), and the same
    # 16 images per optimizer step as query_teacher whatever the GPU count. No canonical camera: inference
    # focal lengths are not available for every target camera, and Hypersim focal lengths vary per scene.
    'improved': ['--scale-aug', '0.15', '--scale-aug-prob', '0.5', '--stage3-lr-scale', '0.5', '--stage3-warmup', '2000',
                 '--llrd', '0.9', '--global-batch', '16'],
}
STAGE3_MARGIN_GIB = 1.5     # CUDA context + allocator fragmentation on top of the measured stage-3 peak (allocated)
MEMORY_DEFAULTS = ['--batch', '4', '--accum', '2', '--grad-ckpt']   # 16 images/step on 2 GPUs; replaced by a profile


# ----------------------------------------------------------------------------
# Paths, environment, small helpers
# ----------------------------------------------------------------------------

DEFAULT_VENV = f'venv-{PINS["cuda"]}'      # ~/vo_max/venv-cu128: the verified CUDA 12.8 environment
LEGACY_VENV = 'venv'                       # ~/vo_max/venv: older environment (CUDA 13 torch); never selected implicitly


def is_relative_to(path: Path, other: Path) -> bool:   # Path.is_relative_to needs Python 3.9
    try:
        path.relative_to(other)
        return True
    except ValueError:
        return False


class Paths:
    def __init__(self) -> None:
        env = os.environ
        self.home = Path(env.get('MAX_HOME', Path.home() / 'vo_max')).expanduser()
        self.venv_explicit = bool(env.get('MAX_VENV'))
        self.venv = Path(env.get('MAX_VENV') or self.home / DEFAULT_VENV).expanduser()
        self.data = Path(env.get('MAX_DATA', self.home / 'data')).expanduser()
        self.runs = Path(env.get('MAX_RUNS', self.home / 'runs')).expanduser()
        self.hf = Path(env.get('HF_HOME', self.home / 'hf_cache')).expanduser()
        self.torch_home = Path(env.get('TORCH_HOME', self.home / 'torch_cache')).expanduser()
        self.exports = self.home / 'exports'
        self.evals = self.home / 'evals'
        tag = self.venv.name                                     # records belong to one venv
        self.lock_file = self.home / f'requirements-{tag}.lock'          # full pip freeze of the verified venv
        self.constraints = self.home / f'torch-constraints-{tag}.txt'   # the CUDA torch stack, pinned exactly
        self.env_record = self.home / f'environment-{tag}.json'         # versions verified by the last setup

    @property
    def python(self) -> Path:
        return self.venv / 'bin' / 'python'


def say(msg: str = '') -> None:
    print(msg, flush=True)


def fail(msg: str, code: int = 1) -> 'NoReturn':  # noqa: F821
    print(f'error: {msg}', file=sys.stderr, flush=True)
    raise SystemExit(code)


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except PermissionError:
        pass
    return path


def child_env(P: Paths) -> dict:
    env = dict(os.environ)
    env.update(MAX_HOME=str(P.home), MAX_VENV=str(P.venv), MAX_DATA=str(P.data), MAX_RUNS=str(P.runs),
               HF_HOME=str(P.hf), TORCH_HOME=str(P.torch_home), PYTHONUNBUFFERED='1', HF_HUB_DISABLE_TELEMETRY='1')
    env.setdefault('OMP_NUM_THREADS', '4')
    env['PYTHONPATH'] = str(REPO) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def venv_python(P: Paths) -> str:
    """The selected venv's interpreter. Never falls back to another Python or to ~/vo_max/venv."""
    if os.environ.get('_MAX_TEST_PYTHON'):
        return os.environ['_MAX_TEST_PYTHON']
    if P.python.exists():
        return str(P.python)
    hint = ''
    legacy = P.home / LEGACY_VENV / 'bin' / 'python'
    if legacy.exists() and P.venv != P.home / LEGACY_VENV:
        hint = (f' ({legacy.parent.parent} exists but is not used: it was built with an incompatible CUDA 13 PyTorch;'
                f' to use it anyway set MAX_VENV={legacy.parent.parent})')
    fail(f'no environment at {P.venv}{hint}. Create it with ./scripts/max setup, or point MAX_VENV at a working venv.')


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def ago(seconds: float | None) -> str:
    if seconds is None:
        return 'unknown'
    seconds = max(0, int(seconds))
    if seconds < 120:
        return f'{seconds}s ago'
    if seconds < 7200:
        return f'{seconds // 60} min ago'
    return f'{seconds / 3600:.1f} h ago'


def protected(name: str) -> bool:
    extra = [n for n in os.environ.get('MAX_PROTECTED_RUNS', '').split(',') if n]
    return name in PROTECTED_RUNS or name in extra


# ----------------------------------------------------------------------------
# Runs, locks, processes, checkpoints
# ----------------------------------------------------------------------------

def run_path(P: Paths, name: str) -> Path:
    if not RUN_NAME.match(name or ''):
        fail(f'invalid run name {name!r}: use letters, digits, "_", "-", "." (max 64), e.g. query_teacher')
    return P.runs / name


def try_lock(run: Path):
    """Exclusive non-blocking flock on RUN/.lock; returns the open file (keep it open) or None if held."""
    run.mkdir(parents=True, exist_ok=True)
    f = open(run / '.lock', 'a+')
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def lock_held(run: Path) -> bool:
    if not (run / '.lock').exists():
        return False
    f = try_lock(run)
    if f is None:
        return True
    f.close()
    return False


def trainer_pids(run: Path) -> list[int]:
    """This user's trainer processes for this run directory (also finds runs started by the old scripts)."""
    try:
        out = subprocess.run(['ps', '-u', str(os.getuid()), '-o', 'pid=,args='], capture_output=True, text=True,
                             timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(' ')
        if 'depthModelMax.v2.train' in cmd and re.search(rf'--run-dir[ =]{re.escape(str(run))}(\s|$)', cmd):
            pids.append(int(pid))
    return pids


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def checkpoint_ok(path: Path) -> tuple[bool, str]:
    """Cheap integrity check without torch: a torch.save zip must have an intact central directory and data.pkl.

    An interrupted or truncated write loses the central directory (at the end of
    the file), so this catches it without reading gigabytes.
    """
    if not path.is_file():
        return False, 'missing'
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
    except (zipfile.BadZipFile, OSError, EOFError) as error:
        return False, f'unreadable ({type(error).__name__}: truncated or corrupt)'
    if not any(n.endswith('data.pkl') for n in names):
        return False, 'not a torch checkpoint (no data.pkl)'
    return True, 'ok'


def existing_checkpoints(run: Path) -> list[str]:
    return [n for n in CHECKPOINTS if (run / 'checkpoints' / n).exists()]


def resumable_checkpoint(run: Path) -> tuple[Path | None, list[str]]:
    notes = []
    for name in ('latest.pt', 'latest.prev.pt'):
        path = run / 'checkpoints' / name
        ok, why = checkpoint_ok(path)
        if ok:
            return path, notes
        if path.exists():
            notes.append(f'{name}: {why}')
    return None, notes


def resolve_init(P: Paths, value: str | None) -> Path | None:
    """--init-from: none | auto (teacher_v2/best_infer.pt if present) | a run name | a checkpoint path."""
    if value in (None, 'none', ''):
        return None
    if value == 'auto':
        path = P.runs / DEFAULT_INIT_RUN / 'checkpoints' / 'best_infer.pt'
        return path if checkpoint_ok(path)[0] else None
    path = Path(value).expanduser()
    if not path.exists() and RUN_NAME.match(value):
        for name in ('best_infer.pt', 'latest.pt', 'latest.prev.pt'):
            cand = P.runs / value / 'checkpoints' / name
            if checkpoint_ok(cand)[0]:
                return cand
        fail(f'--init-from {value}: no readable best_infer.pt / latest.pt in {P.runs / value / "checkpoints"}')
    ok, why = checkpoint_ok(path)
    if not ok:
        fail(f'--init-from {path}: {why}')
    return path.resolve()


# ----------------------------------------------------------------------------
# Probes that need torch (run in the venv's Python as subprocesses)
# ----------------------------------------------------------------------------

def _probe_gpus(gpus: int) -> dict:
    """Raw facts about torch and the GPUs. Runs in the venv (``_probe`` subcommand)."""
    facts: dict = {'python': sys.executable, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                   'cuda_device_order': os.environ.get('CUDA_DEVICE_ORDER')}
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r'CUDA Version:\s*([0-9.]+)', out)
        d = re.search(r'Driver Version:\s*([0-9.]+)', out)
        facts['driver_cuda'], facts['driver'] = (m.group(1) if m else None), (d.group(1) if d else None)
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        facts['gpu_processes'] = apps.splitlines() if apps else []
    except (OSError, subprocess.SubprocessError):
        facts['driver_cuda'] = None
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        facts['torch_error'] = f'{type(error).__name__}: {error}'
        return facts
    facts.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
    try:
        import torchvision
        facts['torchvision'] = torchvision.__version__
    except Exception:  # noqa: BLE001
        facts['torchvision'] = None
    try:
        facts['cuda_available'] = torch.cuda.is_available()
        facts['device_count'] = torch.cuda.device_count() if facts['cuda_available'] else 0
    except Exception as error:  # noqa: BLE001
        facts['cuda_available'], facts['device_count'] = False, 0
        facts['cuda_error'] = f'{type(error).__name__}: {error}'
    facts['devices'] = []
    for i in range(min(facts['device_count'], max(gpus, 1))):
        dev = {'index': i}
        try:
            prop = torch.cuda.get_device_properties(i)
            dev.update(name=prop.name, total_gib=prop.total_memory / 2**30, capability=f'{prop.major}.{prop.minor}',
                       uuid=norm_uuid(getattr(prop, 'uuid', '')))
            free, total = torch.cuda.mem_get_info(i)
            dev['free_gib'] = free / 2**30
            a = torch.eye(512, device=f'cuda:{i}') * 2           # exact in every precision
            b = a @ a
            torch.cuda.synchronize(i)
            dev['compute_ok'] = bool(torch.equal(b, torch.eye(512, device=f'cuda:{i}') * 4))
            dev['bf16'] = torch.cuda.is_bf16_supported()
            del a, b
        except Exception as error:  # noqa: BLE001
            dev['compute_ok'] = False
            dev['error'] = f'{type(error).__name__}: {error}'
        facts['devices'].append(dev)
    return facts


def preflight_problems(facts: dict, gpus: int, need_gib: float, expected: dict | None, cpu: bool,
                       want_uuids: list[str] | None = None, physical: list[int] | None = None) -> list[str]:
    """Decide from probe facts whether training may start. Pure function (unit-tested).

    With GPU isolation the probe sees only the selected GPUs (CUDA_VISIBLE_DEVICES), so free memory and
    processes on the OTHER GPU never count against this run; ``want_uuids`` checks that the visible
    device really is the physical GPU that was asked for.
    """
    p = []
    if 'torch_error' in facts:
        return [f'PyTorch cannot be imported by {facts.get("python")}: {facts["torch_error"]}. Run ./scripts/max setup.']
    want = (expected or {}).get('torch') or expected_versions(PINS)['torch']
    if facts.get('torch') != want and not cpu:
        p.append(f'{facts.get("python")} has torch {facts.get("torch")} (CUDA {facts.get("torch_cuda")}), expected {want}. '
                 f'This is not the verified environment: select it with MAX_VENV=~/vo_max/{DEFAULT_VENV} (the default), '
                 'or repair it with ./scripts/max setup.')
    elif expected and expected.get('torch') and facts.get('torch') != expected['torch']:
        p.append(f'torch {facts.get("torch")} is installed, but setup verified {expected["torch"]}: something replaced the '
                 'CUDA build. Run ./scripts/max setup (it reinstalls from the lock file).')
    if cpu:
        return p
    if not facts.get('torch_cuda'):
        p.append(f'torch {facts.get("torch")} is a CPU-only build. Run ./scripts/max setup to install the {PINS["cuda"]} build.')
        return p
    drv = facts.get('driver_cuda')
    if drv is None:
        p.append('nvidia-smi is not available or reports no driver; the NVIDIA driver is not usable from this session.')
    elif tuple(int(x) for x in drv.split('.')[:2]) < tuple(int(x) for x in facts['torch_cuda'].split('.')[:2]):
        p.append(f'the NVIDIA driver supports CUDA {drv}, but torch was built for CUDA {facts["torch_cuda"]}. '
                 f'Install a torch build for CUDA <= {drv} (e.g. ./scripts/max setup --cuda cu126); no driver upgrade is needed.')
    if not facts.get('cuda_available'):
        p.append('torch.cuda.is_available() is False' + (f' ({facts["cuda_error"]})' if facts.get('cuda_error') else '') +
                 f'; CUDA_VISIBLE_DEVICES={facts.get("cuda_visible_devices")!r}.')
        return p
    if facts.get('device_count', 0) < gpus:
        p.append(f'{gpus} GPUs expected but {facts.get("device_count", 0)} visible (CUDA_VISIBLE_DEVICES='
                 f'{facts.get("cuda_visible_devices")!r}). Use --gpus {facts.get("device_count", 0)} to train on fewer.')
    for k, dev in enumerate(facts.get('devices', [])[:gpus]):
        phys = physical[k] if physical and k < len(physical) else dev['index']
        name = f'GPU {phys} ({dev.get("name", "?")})'
        want = want_uuids[k] if want_uuids and k < len(want_uuids) else ''
        if want and dev.get('uuid') and norm_uuid(dev['uuid']) != norm_uuid(want):
            p.append(f'{name}: the process sees GPU {dev["uuid"]}, not the requested physical GPU {phys} ({want}); '
                     'GPU isolation (CUDA_DEVICE_ORDER/CUDA_VISIBLE_DEVICES) did not select the right device.')
            continue
        if not dev.get('compute_ok'):
            p.append(f'{name} failed a CUDA allocation/matmul test: {dev.get("error", "wrong result")}.')
        elif dev.get('free_gib', 0) < need_gib:
            mine = [x for x in facts.get('gpu_processes', []) if not want or norm_uuid(want) in x.lower()]
            procs = '; '.join(mine) or 'none listed'
            p.append(f'{name} has {dev["free_gib"]:.1f} of {dev.get("total_gib", 0):.1f} GiB free; this configuration '
                     f'needs about {need_gib:.0f} GiB per GPU. GPU processes: {procs}.')
    return p


def probe(P: Paths, gpus: int, env: dict | None = None) -> dict:
    if os.environ.get('_MAX_TEST_PROBE'):
        return read_json(Path(os.environ['_MAX_TEST_PROBE']), {})
    cmd = [venv_python(P), '-m', 'depthModelMax.v2.cli', '_probe', '--gpus', str(gpus)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, env={**child_env(P), **(env or {})}, timeout=300, cwd=REPO)
    except (OSError, subprocess.SubprocessError) as error:
        return {'python': cmd[0], 'torch_error': f'probe could not run: {error}'}
    for line in out.stdout.splitlines()[::-1]:
        if line.startswith('{'):
            return json.loads(line)
    return {'python': cmd[0], 'torch_error': f'probe failed: {(out.stderr or out.stdout)[-500:]}'}


def require_gpus(P: Paths, gpus: int, backbone: str, cpu: bool, min_free: float | None,
                 assignment: dict | None = None, stage3_peak: float | None = None) -> dict:
    assignment = assignment or {}
    ids = assignment.get('ids')
    say(f'environment {P.venv}{"" if P.venv_explicit else " (default)"}')
    facts = probe(P, gpus, assignment.get('env'))
    need = stage3_need(min_free, MIN_FREE_GIB.get(backbone, 18.0), stage3_peak, facts.get('devices', [])[:gpus])
    why = f' (measured stage-3 peak {stage3_peak:.1f} GiB + {STAGE3_MARGIN_GIB} GiB)' if stage3_peak and min_free is None else ''
    where = f'physical GPU {",".join(map(str, ids))}' if ids else f'{gpus} GPU(s)'
    say(f'checked {"CPU (test mode)" if cpu else f"{where}, need {need:.1f} GiB free each{why}"}')
    problems = preflight_problems(facts, gpus, need, read_json(P.env_record), cpu, assignment.get('uuids'), ids)
    if problems:
        say('refusing to start:')
        for x in problems:
            say(f'  - {x}')
        raise SystemExit(2)
    for k, dev in enumerate(facts.get('devices', [])[:gpus] if not cpu else []):
        phys = ids[k] if ids and k < len(ids) else dev['index']
        say(f'  physical GPU {phys} (cuda:{dev["index"]} in the trainer): {dev.get("name")} '
            f'{dev.get("free_gib", 0):.1f}/{dev.get("total_gib", 0):.1f} GiB free, compute ok'
            + (', identity verified' if dev.get('uuid') and assignment.get('uuids') else ''))
    say(f'  torch {facts.get("torch")} (CUDA {facts.get("torch_cuda")}), driver CUDA {facts.get("driver_cuda")}')
    return facts


def stage3_need(min_free: float | None, base: float, stage3_peak: float | None, devices: list[dict]) -> float:
    """Free GiB a run needs on each GPU so that stage 3 (backbone unfrozen, the larger mode) fits, not just stage 2.

    An explicit --min-free-gib wins. Otherwise the larger of the backbone default and the run's measured stage-3
    peak plus a margin, capped just below the card size (a peak measured on this card type did fit it).
    """
    if min_free is not None:
        return min_free
    need = base
    if stage3_peak:
        need = max(need, stage3_peak + STAGE3_MARGIN_GIB)
        totals = [d.get('total_gib') for d in devices if d.get('total_gib')]
        if totals:
            need = min(need, min(totals) - 0.5)
    return need


def _resume_signature(path: Path) -> dict:
    """Compare a full checkpoint's tensors with what the current code builds from its saved config (venv)."""
    import torch
    sys.path.insert(0, str(REPO))
    from depthModelMax.v2.model import DepthModelV2, ModelConfig
    blob = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if blob.get('format') != 'depthmax_v2_full':
        return {'compatible': False, 'reason': f'{path.name} is not a full training checkpoint (format {blob.get("format")})'}
    cfg = ModelConfig.from_dict({**blob['model_config'], 'pretrained': False, 'grad_checkpointing': False})
    with torch.device('meta'):
        model = DepthModelV2(cfg)
    built = {k: list(v.shape) for k, v in model.state_dict().items()}
    saved = {k: list(v.shape) for k, v in blob['model'].items()}
    sched = blob.get('schedule') or {}
    args = blob.get('args') or {}
    facts = {'stage': blob.get('stage'), 'step_in_stage': blob.get('step_in_stage'),
             'stage2_steps': sched.get('stage2_steps'), 'stage3_steps': sched.get('stage3_steps'),
             'step_images': sched.get('step_images'), 'world': saved_world_size(blob), 'batch': args.get('batch'),
             'accum': args.get('accum'), 'elapsed_hours': round(float(blob.get('elapsed') or 0.0) / 3600, 3),
             'budget_hours': sched.get('budget_hours'), 'canonical_focal': args.get('canonical_focal'),
             'step_s': {str(k): v.get('step_s') for k, v in (sched.get('timings') or {}).items() if isinstance(v, dict)},
             'peak_gib': {str(k): v.get('peak_gib') for k, v in (sched.get('timings') or {}).items() if isinstance(v, dict)}}
    return {**compare_signatures(saved, built), 'head': cfg.head, 'backbone': cfg.backbone, 'step': blob.get('step'),
            'code_version': blob.get('code_version'), 'has_optimizer': blob.get('optimizer') is not None, **facts}


def compare_signatures(saved: dict, built: dict) -> dict:
    missing = sorted(set(built) - set(saved))
    unexpected = sorted(set(saved) - set(built))
    mismatch = sorted(k for k in set(saved) & set(built) if saved[k] != built[k])
    ok = not (missing or unexpected or mismatch)
    return {'compatible': ok, 'missing': missing[:20], 'unexpected': unexpected[:20], 'shape_mismatch': mismatch[:20],
            'counts': [len(missing), len(unexpected), len(mismatch)]}


def resume_check(P: Paths, ckpt: Path) -> dict:
    if os.environ.get('_MAX_TEST_RESUME_CHECK'):
        return json.loads(os.environ['_MAX_TEST_RESUME_CHECK'])
    out = subprocess.run([venv_python(P), '-m', 'depthModelMax.v2.cli', '_resume_check', str(ckpt)],
                         capture_output=True, text=True, env=child_env(P), cwd=REPO, timeout=900)
    for line in out.stdout.splitlines()[::-1]:
        if line.startswith('{'):
            return json.loads(line)
    return {'compatible': False, 'reason': f'compatibility check failed: {(out.stderr or out.stdout)[-800:]}'}


# ----------------------------------------------------------------------------
# Supervisor: runs the trainer, holds the run lock, records the outcome
# ----------------------------------------------------------------------------

def dist_env(run: Path, gpus: int) -> dict:
    """Multi-GPU diagnostics: on a collective timeout NCCL's flight recorder dumps the last collectives of every
    rank to RUN/logs/nccl_trace_rank_<r> (which rank waited on which operation). Small ring buffer, no data copies."""
    if gpus <= 1:
        return {}
    prefix = str(run / 'logs' / 'nccl_trace_rank_')
    return {'TORCH_NCCL_TRACE_BUFFER_SIZE': '2000', 'TORCH_NCCL_DUMP_ON_TIMEOUT': '1',
            'TORCH_FR_DUMP_TEMP_FILE': prefix, 'TORCH_NCCL_DEBUG_INFO_TEMP_FILE': prefix}


def norm_uuid(u) -> str:
    s = str(u or '').strip().lower()
    return s[4:] if s.startswith('gpu-') else s


NVSMI_FIELDS = 'index,name,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit'


def nvidia_inventory() -> list[dict]:
    """Physical GPUs as nvidia-smi numbers them (PCI bus order; ignores CUDA_VISIBLE_DEVICES). [] without a driver."""
    if os.environ.get('_MAX_TEST_NVSMI'):
        text = Path(os.environ['_MAX_TEST_NVSMI']).read_text()
    else:
        if not shutil.which('nvidia-smi'):
            return []
        try:
            text = subprocess.run(['nvidia-smi', f'--query-gpu={NVSMI_FIELDS}', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            return []

    def num(x: str):
        try:
            return float(x)
        except ValueError:
            return None   # "[N/A]", "[Not Supported]"
    out = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) < 9 or not f[0].isdigit():
            continue
        out.append({'index': int(f[0]), 'name': f[1], 'uuid': norm_uuid(f[2]), 'util': num(f[3]), 'mem_used_mib': num(f[4]),
                    'mem_total_mib': num(f[5]), 'temp': num(f[6]), 'power': num(f[7]), 'power_limit': num(f[8])})
    return out


def parse_gpu_ids(value) -> list[int] | None:
    if value in (None, ''):
        return None
    try:
        ids = [int(x) for x in str(value).split(',') if x.strip()]
    except ValueError:
        fail(f'--gpu-id {value!r}: use physical GPU numbers as nvidia-smi shows them, e.g. --gpu-id 1 or --gpu-id 0,1')
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
        fail(f'--gpu-id {value!r}: give distinct non-negative GPU numbers')
    return ids


def run_dirs(P: Paths) -> list[Path]:
    if not P.runs.is_dir():
        return []
    dirs = [d for d in P.runs.iterdir() if d.is_dir()]
    bench = P.runs / 'bench'
    return dirs + ([d for d in bench.iterdir() if d.is_dir()] if bench.is_dir() else [])


def run_alive(run: Path, rs: dict | None = None) -> bool:
    """Is a supervisor or trainer of this run alive? Read-only: run_state.json pids and ps, no locks."""
    rs = rs if rs is not None else (read_json(run / 'run_state.json', {}) or {})
    if rs.get('state') == 'launching':
        try:
            if time.time() - time.mktime(time.strptime(rs.get('created', ''), '%Y-%m-%d %H:%M:%S')) < 30:
                return True
        except ValueError:
            pass
    if rs.get('state') == 'running' and (pid_alive(rs.get('supervisor_pid')) or pid_alive(rs.get('trainer_pid'))):
        return True
    return bool(trainer_pids(run))


def active_gpu_claims(P: Paths, exclude: Path | None = None) -> dict[int, str]:
    """Physical GPU -> run name, for every live run. Runs started by older tools (no gpu_ids) claim all GPUs."""
    claims: dict[int, str] = {}
    n_all = len(nvidia_inventory()) or EXPECTED_GPUS
    for d in run_dirs(P):
        if exclude is not None and d.resolve() == exclude.resolve():
            continue
        rs = read_json(d / 'run_state.json', {}) or {}
        if not run_alive(d, rs):
            continue
        ids = rs.get('gpu_ids')
        if ids is None:
            ids = list(range(n_all))
        for i in ids:
            claims.setdefault(int(i), d.name)
    return claims


class GpuAssignmentLock:
    """Exclusive lock on $MAX_HOME/.gpu-assign.lock while one launch chooses and claims GPUs."""

    def __init__(self, P: Paths) -> None:
        P.home.mkdir(parents=True, exist_ok=True)
        self.f = open(P.home / '.gpu-assign.lock', 'a+')
        fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)

    def release(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None


def assign_gpus(P: Paths, run: Path, gpus: int, gpu_id, cpu: bool) -> dict:
    """Choose physical GPUs and the environment that isolates them for the trainer (never this process).

    CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA number GPUs like nvidia-smi; CUDA_VISIBLE_DEVICES=<ids> then shows
    only those, so physical GPU 1 is cuda:0 inside the trainer. The expected UUIDs travel along and the probe
    and the trainer verify them. Refuses a GPU another live run uses, and refuses to guess when one is busy.
    """
    if cpu:
        return {'ids': None, 'env': {}, 'uuids': [], 'names': []}
    inv = nvidia_inventory()
    known = {g['index']: g for g in inv}
    claims = active_gpu_claims(P, exclude=run)
    ids = parse_gpu_ids(gpu_id)
    if ids is not None and len(ids) != gpus:
        fail(f'--gpu-id {gpu_id} names {len(ids)} GPU(s) but --gpus is {gpus}')
    if ids is not None and known and any(i not in known for i in ids):
        fail(f'--gpu-id {gpu_id}: this machine has GPUs {sorted(known)} (nvidia-smi numbering)')
    if ids is None:
        if claims:
            free = [i for i in (sorted(known) or range(EXPECTED_GPUS)) if i not in claims]
            fail(f'physical GPU(s) {sorted(claims)} are in use by {", ".join(sorted(set(claims.values())))}; '
                 f'choose explicitly with --gpu-id' + (f' (free: {",".join(map(str, free))})' if free else '')
                 + ' so two runs never share a GPU')
        ids = list(range(gpus))
        if known and gpus < len(known):
            say(f'  note: no --gpu-id given; using physical GPU {",".join(map(str, ids))}')
    clash = {i: claims[i] for i in ids if i in claims}
    if clash:
        fail('physical GPU ' + ', '.join(f'{i} is used by run {r}' for i, r in clash.items())
             + '; pick another --gpu-id or stop that run first')
    uuids = [known[i]['uuid'] if i in known else '' for i in ids]
    names = [known[i]['name'] if i in known else '?' for i in ids]
    env = {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': ','.join(map(str, ids)),
           'MAX_GPU_IDS': ','.join(map(str, ids)), 'MAX_GPU_UUIDS': ','.join(uuids)}
    return {'ids': ids, 'env': env, 'uuids': uuids, 'names': names}


def parallel_workers(jobs: int = 2) -> int:
    """DataLoader workers per run when runs share the machine (each also has a main process and 4 OMP threads)."""
    cpus = os.cpu_count() or 8
    return max(2, min(6, (cpus - 2) // (2 * jobs)))


def trainer_command(P: Paths, gpus: int, args: list[str]) -> list[str]:
    if os.environ.get('_MAX_TEST_TRAINER'):
        return json.loads(os.environ['_MAX_TEST_TRAINER']) + args
    py = venv_python(P)
    if gpus > 1:
        return [py, '-m', 'torch.distributed.run', '--standalone', '--nnodes', '1', '--nproc-per-node', str(gpus),
                '-m', 'depthModelMax.v2.train', *args]
    return [py, '-m', 'depthModelMax.v2.train', *args]


def log_tail(path: Path | None, lines: int = 400) -> list[str]:
    if not path or not path.exists():
        return []
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 256 * 1024))
        return f.read().decode('utf-8', 'replace').splitlines()[-lines:]


def supervise(job_files: list[str]) -> int:
    """Run queued jobs one after another; stop the queue at the first job that does not finish."""
    P = Paths()
    os.umask(0o077)
    code = 0
    for jf in job_files:
        job = read_json(Path(jf))
        run = Path(job['run_dir'])
        lock = None
        for _ in range(50):   # status/launch checks hold the lock for microseconds; never give up on them
            lock = try_lock(run)
            if lock is not None:
                break
            time.sleep(0.2)
        if lock is None:
            write_json(run / 'run_state.json', {'state': 'failed', 'reason': 'another process holds the run lock', 'ended': now()})
            return 1
        log_dir = private_dir(run / 'logs')
        log_path = log_dir / f'train-{time.strftime("%Y%m%d-%H%M%S")}.log'
        current = log_dir / 'current.log'
        if current.is_symlink() or current.exists():
            current.unlink()
        current.symlink_to(log_path.name)
        state = {'state': 'running', 'mode': job.get('mode'), 'supervisor_pid': os.getpid(), 'started': now(),
                 'command': job['cmd'], 'log': str(log_path), 'gpus': job.get('gpus'), 'gpu_ids': job.get('gpu_ids'),
                 'gpu_uuids': job.get('gpu_uuids'), 'gpu_names': job.get('gpu_names')}
        write_json(run / 'run_state.json', state)
        with open(log_path, 'ab') as log:
            log.write(f'[{now()}] supervisor {os.getpid()}: {shlex.join(job["cmd"])}\n'.encode())
            log.flush()
            proc = subprocess.Popen(job['cmd'], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env={**child_env(P), **job.get('env', {})}, cwd=str(REPO))
            state['trainer_pid'] = proc.pid
            write_json(run / 'run_state.json', state)

            def forward(signum, _frame, proc=proc):  # graceful: the trainer saves and exits on SIGTERM
                try:
                    proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, forward)
            rc = proc.wait()
        trainer = read_json(run / 'status.json', {}) or {}
        stop_requested = (run / 'STOP').exists()
        if rc == 0 and trainer.get('state') == 'finished':
            final = 'finished'
        elif rc == 0 and (trainer.get('state') == 'stopped' or stop_requested):
            final = 'stopped'
        else:
            final = 'failed'
        state.update(state=final, exit_code=rc, ended=now(), trainer_state=trainer.get('state'),
                     reason=trainer.get('reason') or ('trainer exited with code %d' % rc if final == 'failed' else None))
        if final == 'failed':
            state['error_tail'] = [ln for ln in log_tail(log_path, 200) if ERROR_PATTERNS.search(ln)][-15:] or log_tail(log_path, 15)
        if stop_requested:
            (run / 'STOP').unlink(missing_ok=True)
        write_json(run / 'run_state.json', state)
        if final == 'finished':
            for post in job.get('post', []):
                with open(log_path, 'ab') as log:
                    subprocess.run(post, stdout=log, stderr=subprocess.STDOUT, env=child_env(P), cwd=str(REPO))
        lock.close()
        if final != 'finished':
            code = 0 if final == 'stopped' else 1
            break
    for post in (read_json(Path(job_files[-1])) or {}).get('queue_post', []) if code == 0 else []:
        subprocess.run(post, env=child_env(P), cwd=str(REPO))
    return code


def launch(P: Paths, jobs: list[dict], foreground: bool, release=None) -> int:
    """Write launch records and start the detached supervisor. ``release`` (the GPU-assignment lock) is called
    once run_state.json names this run's GPUs, so a concurrent launch sees the claim."""
    files = []
    for job in jobs:
        run = Path(job['run_dir'])
        private_dir(run)
        (run / 'STOP').unlink(missing_ok=True)   # a stale stop request must not end the new process
        launches = private_dir(run / 'launches')
        f = launches / f'{time.strftime("%Y%m%d-%H%M%S")}-{job["mode"]}.json'
        write_json(f, job)
        files.append(str(f))
    first = Path(jobs[0]['run_dir'])
    write_json(first / 'run_state.json', {'state': 'launching', 'created': now(), 'gpus': jobs[0].get('gpus'),
                                          'gpu_ids': jobs[0].get('gpu_ids')})
    if release is not None:
        release()
    if foreground:
        return supervise(files)
    log = open(private_dir(first / 'logs') / 'supervisor.log', 'ab')
    subprocess.Popen([sys.executable, '-m', 'depthModelMax.v2.cli', '_supervise', *files], stdin=subprocess.DEVNULL,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=child_env(P), cwd=str(REPO))
    log.close()
    st: dict = {}
    for _ in range(150):   # wait until the supervisor holds the lock and the trainer process exists
        st = read_json(first / 'run_state.json', {}) or {}
        if st.get('state') != 'launching' and (st.get('trainer_pid') or st.get('state') != 'running'):
            break
        time.sleep(0.1)
    if st.get('state') == 'launching':
        write_json(first / 'run_state.json', {'state': 'failed', 'ended': now(),
                                               'reason': f'supervisor did not start; see {first / "logs" / "supervisor.log"}'})
        say(f'the background supervisor did not start; see {first / "logs" / "supervisor.log"}')
        return 1
    if st.get('state') != 'running':
        say(f'training did not stay up: {st.get("reason") or st.get("state")}; see ./scripts/max status --run {first.name}')
        return 1
    say(f'started {first.name} in the background (supervisor {st.get("supervisor_pid")}, trainer {st.get("trainer_pid")})')
    say(f'  progress: ./scripts/max status --run {first.name}    log: ./scripts/max logs --run {first.name} -f')
    say(f'  stop:     ./scripts/max stop --run {first.name}      (you can log out; training keeps running)')
    return 0


def busy(run: Path) -> bool:
    return lock_held(run) or bool(trainer_pids(run))


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------

def cmd_train(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    if protected(a.run):
        fail(f'{a.run} is a protected run and is never written. Start a new run from it: '
             f'./scripts/max train --run NEW_NAME --init-from {a.run}')
    have = existing_checkpoints(run)
    if have:
        fail(f'run {a.run} already has checkpoints ({", ".join(have)}) and is never overwritten.\n'
             f'  continue it:            ./scripts/max resume --run {a.run}\n'
             f'  new run from its weights: ./scripts/max train --run NEW_NAME --init-from {a.run}')
    if busy(run):
        fail(f'run {a.run} is already running (./scripts/max status --run {a.run})')
    gpus = 1 if a.cpu else a.gpus
    if a.preset and a.preset not in PRESETS:
        fail(f'--preset {a.preset}: known presets are {", ".join(sorted(PRESETS))}')
    lock = GpuAssignmentLock(P)
    gpu = assign_gpus(P, run, gpus, a.gpu_id, a.cpu)
    require_gpus(P, gpus, a.backbone, a.cpu, a.min_free_gib, gpu)        # before any model or data work
    init = resolve_init(P, a.init_from)
    if init is not None and is_relative_to(init.resolve(), run.resolve()):
        fail('--init-from points inside the new run directory')
    targs = ['--run-dir', str(run), '--data-root', str(P.data), '--ablation', a.ablation, '--backbone', a.backbone,
             *TRAIN_DEFAULTS]
    if a.hours is not None:
        targs += ['--hours', str(a.hours)]
    profile = P.runs / f'profile_{a.ablation}' / 'recommended.json'
    if profile.exists():   # measured batch/checkpointing for this ablation; options after -- still win
        targs += ['--config', str(profile)]
        say(f'using measured batch/memory settings from {profile}')
    else:
        targs += MEMORY_DEFAULTS
    if init is not None:
        targs += ['--init-from', str(init)]
        say(f'initializing from {init} (read only; optimizer starts fresh). Use --init-from none to start from DINOv2 only.')
    if a.cpu:
        targs += ['--allow-cpu', '--workers', '0']
    if a.preset:
        targs += PRESETS[a.preset]
        say(f'preset {a.preset}: {" ".join(PRESETS[a.preset])}')
    targs += a.extra
    targs = _shared_machine_workers(targs, gpus, gpu, a.cpu)
    job = {'mode': 'train', 'run_dir': str(run), 'cmd': trainer_command(P, gpus, targs), 'trainer_args': targs,
           'gpus': gpus, 'cpu': a.cpu, 'created': now(), 'env': {**dist_env(run, gpus), **gpu['env']},
           'gpu_ids': gpu['ids'], 'gpu_uuids': gpu['uuids'], 'gpu_names': gpu['names'], 'preset': a.preset}
    say(f'run {a.run}: {run} ({_gpu_text(gpu, gpus)})')
    return launch(P, [job], a.foreground, release=lock.release)


def _gpu_text(gpu: dict, gpus: int) -> str:
    if not gpu.get('ids'):
        return 'CPU (test mode)'
    return 'physical GPU ' + ', '.join(f'{i} ({n})' for i, n in zip(gpu['ids'], gpu['names']))


def _shared_machine_workers(targs: list[str], gpus: int, gpu: dict, cpu: bool) -> list[str]:
    """A 1-GPU run on a multi-GPU machine shares the CPUs with another run: size its DataLoader workers."""
    if cpu or gpus != 1 or any(x == '--workers' or x.startswith('--workers=') for x in targs):
        return targs
    if len(nvidia_inventory()) < 2:
        return targs
    n = parallel_workers(2)
    say(f'  {n} DataLoader workers (CPU shared with a run on the other GPU; override with -- --workers N)')
    return targs + ['--workers', str(n)]


def cmd_resume(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    if protected(a.run):
        fail(f'{a.run} is protected: resuming would rewrite its latest.pt/latest.prev.pt. To continue from its weights '
             f'in a new run: ./scripts/max train --run NEW_NAME --init-from {a.run}')
    if not run.is_dir():
        fail(f'no run named {a.run} in {P.runs}')
    if busy(run):
        fail(f'run {a.run} is already running')
    ckpt, notes = resumable_checkpoint(run)
    for n in notes:
        say(f'  note: {n}')
    if ckpt is None:
        hint = ' best_infer.pt has weights only (no optimizer state).' if (run / 'checkpoints' / 'best_infer.pt').exists() else ''
        fail(f'run {a.run} has no readable latest.pt or latest.prev.pt to resume from.{hint}\n'
             f'  start a new run from its weights: ./scripts/max train --run NEW_NAME --init-from {a.run}')
    say(f'checking that {ckpt.name} matches the current architecture ...')
    check = resume_check(P, ckpt)
    if not check.get('compatible'):
        detail = check.get('reason') or (f'{check["counts"][0]} tensors missing, {check["counts"][1]} unexpected, '
                                         f'{check["counts"][2]} with different shapes (e.g. '
                                         f'{(check.get("missing") or check.get("unexpected") or check.get("shape_mismatch") or ["?"])[0]})')
        fail(f'exact resume of {a.run} is not possible: the checkpoint does not match what the current code builds '
             f'({detail}). Model and optimizer state cannot be restored into a different architecture.\n'
             f'  initialize a NEW run from its weights instead: ./scripts/max train --run NEW_NAME --init-from {a.run}', 3)
    from_code = check.get('code_version')
    say(f'  compatible: head {check.get("head")}, backbone {check.get("backbone")}, step {check.get("step")}')
    if from_code is None:
        say('  note: written by older V2 code; model/optimizer/schedule are restored, but losses and sampling follow the current code')
    gpus = 1 if a.cpu else a.gpus
    resume_plan(check, gpus, a.hours)
    lock = GpuAssignmentLock(P)
    gpu = assign_gpus(P, run, gpus, a.gpu_id, a.cpu)
    peaks = check.get('peak_gib') or {}
    stage3_peak = max([v for v in (peaks.get('3'), peaks.get('2')) if isinstance(v, (int, float))] or [0]) or None
    require_gpus(P, gpus, check.get('backbone', 'large'), a.cpu, a.min_free_gib, gpu, stage3_peak)
    launches = sorted((run / 'launches').glob('*-train.json')) if (run / 'launches').is_dir() else []
    first = read_json(launches[0]) if launches else None
    if first:
        targs = [x for x in first['trainer_args'] if x != '--resume']
        targs = _drop_option(targs, '--init-from')
    else:
        say('  note: no launch record (started by an older tool); using default trainer options')
        targs = ['--run-dir', str(run), '--data-root', str(P.data), *TRAIN_DEFAULTS, *MEMORY_DEFAULTS]
    if a.cpu and '--allow-cpu' not in targs:
        targs += ['--allow-cpu', '--workers', '0']
    targs += ['--resume']
    if a.hours is not None:
        targs += ['--budget-hours', str(a.hours)]
    targs += a.extra
    targs = _shared_machine_workers(targs, gpus, gpu, a.cpu)
    job = {'mode': 'resume', 'run_dir': str(run), 'cmd': trainer_command(P, gpus, targs), 'trainer_args': targs,
           'gpus': gpus, 'cpu': a.cpu, 'created': now(), 'resumed_from': str(ckpt),
           'env': {**dist_env(run, gpus), **gpu['env']}, 'gpu_ids': gpu['ids'], 'gpu_uuids': gpu['uuids'],
           'gpu_names': gpu['names']}
    say(f'run {a.run}: {_gpu_text(gpu, gpus)}')
    return launch(P, [job], a.foreground, release=lock.release)


def resume_plan(check: dict, gpus: int, hours: float | None) -> None:
    """Explain what a resume keeps and what changes (GPU count, global batch, time budget) before launching."""
    step, world, si = check.get('step'), check.get('world'), check.get('step_images')
    s2, s3 = check.get('stage2_steps'), check.get('stage3_steps')
    total = (s2 or 0) + (s3 or 0)
    if total:
        say(f'  checkpoint: stage {check.get("stage")}, step {step} of {total} (stage 2: {s2}, stage 3: {s3})')
    if world:
        say(f'  trained on {world} GPU(s), {si} images per optimizer step (batch {check.get("batch")} x accum '
            f'{check.get("accum")} x {world})')
    if world and gpus != world:
        per = check.get('batch') or 0
        if si and per and si % (per * gpus) == 0:
            say(f'  resuming on {gpus} GPU(s): per-GPU batch {per} kept, accum -> {si // (per * gpus)}, so the global batch '
                f'stays {si} and the learning-rate schedule keeps its meaning. The data stream continues at the same '
                'position; exact per-GPU sample order and random draws differ (documented, unavoidable).')
        else:
            say(f'  resuming on {gpus} GPU(s): the trainer will refuse unless the global batch {si} can be kept '
                '(add -- --batch N or -- --allow-batch-change)')
    elapsed, budget = check.get('elapsed_hours'), check.get('budget_hours')
    if elapsed is not None and budget:
        new_budget = hours if hours is not None else budget
        say(f'  time budget: {elapsed:.2f} h used of {budget:g} h' + (f' -> new total {hours:g} h' if hours is not None else '')
            + f'; {max(0.0, new_budget - elapsed):.2f} h left')
        step_s = check.get('step_s') or {}
        if world and gpus != world and step_s.get('2') and step_s.get('3') and check.get('stage') is not None:
            # rough: the saved smoke-test times scaled by the GPU-count change (the bench command measures it properly)
            scale = world / gpus
            sched = {'stage2_steps': s2, 'stage3_steps': s3, 'timings': {2: {'step_s': step_s['2']}, 3: {'step_s': step_s['3']}}}
            stage = int(check['stage'])
            t_now = float(step_s['2' if stage == 2 else '3']) * scale
            proj = projection(sched, stage, int(check.get('step_in_stage') or 0), t_now, elapsed * 3600, new_budget * 3600)
            say(f'  rough estimate on {gpus} GPU(s) (smoke-test times x {scale:g}; measure with ./scripts/max bench): '
                f'{proj["eta_h"]} h to finish; '
                + ('fits the budget.' if proj['fits_budget'] else
                   'does NOT fit: training would stop at the budget (resumable, before the LR schedule ends). '
                   f'Finish with --hours {proj["hours_needed_total"]}.'))


def _drop_option(args: list[str], name: str) -> list[str]:
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
            continue
        if x == name:
            skip = True
            continue
        out.append(x)
    return out


def cmd_stop(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    if not busy(run):
        say(f'{a.run} is not running ({describe(P, run)["state"]})')
        return 0
    (run / 'STOP').touch()
    say(f'stop requested for {a.run}: the trainer checkpoints after the current step (also during validation) and exits')
    t0, last = time.time(), None
    while time.time() - t0 < a.wait:
        if not busy(run):
            info = describe(P, run)
            say(f'{a.run}: {info["state"]} (last checkpoint: {info.get("last_checkpoint") or "none"})')
            return 0 if info['state'] in ('STOPPED', 'FINISHED') else 1
        st = (read_json(run / 'status.json', {}) or {}).get('state')
        if st != last:
            say(f'  trainer: {st}  ({int(time.time() - t0)} s)')
            last = st
        time.sleep(2)
    st = read_json(run / 'run_state.json', {}) or {}
    if a.force:
        pids = trainer_pids(run) or ([st['trainer_pid']] if pid_alive(st.get('trainer_pid')) else [])
        say(f'still running after {a.wait}s; sending SIGTERM to {pids} (the trainer saves on SIGTERM)')
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return 1
    say(f'still running after {a.wait}s (probably writing a large checkpoint). Check ./scripts/max status --run {a.run}; '
        'add --force to send SIGTERM.')
    return 1


def describe(P: Paths, run: Path) -> dict:
    """Everything status needs, from files only (no torch). Repairs a stale 'running' run_state."""
    info: dict = {'name': run.name, 'path': str(run)}
    rs = read_json(run / 'run_state.json', {}) or {}
    ts = read_json(run / 'status.json', {}) or {}
    running = busy(run)
    stop = (run / 'STOP').exists()
    if rs.get('state') == 'launching' and not running:
        try:
            young = time.time() - time.mktime(time.strptime(rs.get('created', ''), '%Y-%m-%d %H:%M:%S')) < 30
        except ValueError:
            young = False
        if young:
            return {**info, 'state': 'STARTING', 'checkpoints': [], 'errors': [], 'pids': []}
        rs = {'state': 'running', 'started': rs.get('created')}   # a supervisor that never came up: reported as FAILED
    if running:
        state = 'STOPPING' if (stop or ts.get('state') in ('stopping',)) else 'RUNNING'
    elif rs.get('state') == 'running':
        state = 'FAILED'
        rs.update(state='failed', ended=now(), reason='supervisor and trainer are gone without recording an outcome '
                                                      '(killed, out of memory, or machine reboot)')
        try:
            write_json(run / 'run_state.json', rs)   # do not keep reporting a dead run as running
        except OSError:
            pass
    elif rs.get('state') in ('failed', 'stopped', 'finished'):
        state = rs['state'].upper()
    elif ts.get('state') in ('finished', 'stopped'):
        state = ts['state'].upper()
    elif ts:
        state = 'STOPPED' if stop else 'FAILED'
        info['note'] = 'trainer is not running and recorded no final state (killed, crashed, or stopped by an older tool)'
    elif existing_checkpoints(run):
        state = 'STOPPED'
    else:
        state = 'NOT STARTED'
    info['state'] = state
    info['trainer_state'] = ts.get('state')
    info['reason'] = rs.get('reason') or ts.get('reason')
    info['step'], info['total_steps'] = ts.get('step'), ts.get('total_steps')
    cfg = read_json(run / 'config.json', {}) or {}
    info['ablation'] = (cfg.get('args') or {}).get('ablation')
    info['head'] = (cfg.get('model_config') or {}).get('head')
    timings = ((cfg.get('schedule') or {}).get('timings') or {})
    step_s = max([t.get('step_s', 0) for t in timings.values()] or [0]) or None
    beat = run / 'heartbeat'
    marks = [p for p in (beat, run / 'status.json', run / 'logs' / 'metrics.jsonl') if p.exists()]
    age = time.time() - max(p.stat().st_mtime for p in marks) if marks else None
    info['last_activity'] = age
    if state in ('RUNNING', 'STOPPING'):
        limit = 1800 if ts.get('state') in ('validating', 'smoke_test', 'starting', 'final_eval', 'saving') else \
            max(300, 30 * (step_s or 10))
        info['progressing'] = age is not None and age < limit
    rows = _jsonl(run / 'logs' / 'metrics.jsonl', 1)
    info['last_metrics'] = rows[-1] if rows else None
    vals = [r for r in _jsonl(run / 'logs' / 'validation.jsonl', 10000) if 'score' in r]
    info['last_val'] = vals[-1] if vals else None
    info['best_val'] = min(vals, key=lambda r: r['score']) if vals else ts.get('best')
    cks = []
    for name in CHECKPOINTS:
        path = run / 'checkpoints' / name
        if path.exists():
            side = read_json(path.with_suffix('.json'), {}) or {}
            ok, why = checkpoint_ok(path)
            cks.append({'name': name, 'ok': ok, 'why': why, 'step': side.get('step'),
                        'saved': side.get('saved') or time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime)),
                        'gib': path.stat().st_size / 2**30})
    info['checkpoints'] = cks
    rp = run / 'checkpoints' / 'resume_points'
    info['resume_points'] = sorted(d.name for d in rp.iterdir() if d.is_dir() and '.tmp' not in d.name) if rp.is_dir() else []
    info['nccl_traces'] = sorted(str(f) for f in (run / 'logs').glob('nccl_trace_rank_*')) if (run / 'logs').is_dir() else []
    info['gpu_ids'], info['gpu_names'], info['gpu_identity'] = rs.get('gpu_ids'), rs.get('gpu_names'), ts.get('gpu')
    good = [c for c in cks if c['ok'] and c['name'] != 'best_infer.pt']
    info['last_checkpoint'] = (f'{good[0]["name"]} step {good[0]["step"]} saved {good[0]["saved"]}' if good else None)
    log = Path(rs['log']) if rs.get('log') else (run / 'logs' / 'current.log')
    info['log'] = str(log) if log.exists() else None
    errors = [ln for ln in log_tail(log, 400) if ERROR_PATTERNS.search(ln)]
    info['errors'] = (rs.get('error_tail') or [])[-10:] if state == 'FAILED' and rs.get('error_tail') else errors[-8:]
    info['pids'] = trainer_pids(run)
    return info


def _jsonl(path: Path, last: int) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in log_tail(path, last):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _gpu_lines() -> list[str]:
    if not shutil.which('nvidia-smi'):
        return ['nvidia-smi not available']
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return q + [f'process {x}' for x in apps if x.strip()]
    except (OSError, subprocess.SubprocessError) as error:
        return [f'nvidia-smi failed: {error}']


def print_status(info: dict, gpus: bool = True) -> None:
    st = info['state']
    sub = f' ({info["trainer_state"]})' if st in ('RUNNING', 'STOPPING') and info.get('trainer_state') else ''
    say(f'run      {info["name"]}  [{st}{sub}]  {info["path"]}')
    if info.get('ablation') or info.get('head'):
        say(f'model    ablation {info.get("ablation")}, head {info.get("head")}')
    if info.get('gpu_ids') or info.get('gpu_identity'):
        ident = info.get('gpu_identity') or []
        verified = ident and all(g.get('verified') for g in ident if isinstance(g, dict))
        names = info.get('gpu_names') or [g.get('name') for g in ident if isinstance(g, dict)]
        ids = info.get('gpu_ids') or [g.get('physical_id') for g in ident if isinstance(g, dict)]
        say(f'gpu      physical {",".join(str(i) for i in ids)} ({", ".join(str(n) for n in names)})'
            + ('; identity verified by the trainer' if verified else ''))
    if info.get('reason') and st != 'RUNNING':
        say(f'reason   {info["reason"]}')
    if info.get('note'):
        say(f'note     {info["note"]}')
    if info.get('step') is not None:
        total = info.get('total_steps')
        pct = f' ({100 * info["step"] / total:.1f}%)' if total else ''
        say(f'step     {info["step"]} / {total or "?"}{pct}')
    if 'progressing' in info:
        say(f'activity {"progressing" if info["progressing"] else "NOT PROGRESSING"}: last step/heartbeat {ago(info["last_activity"])}')
    elif info.get('last_activity') is not None:
        say(f'activity last update {ago(info["last_activity"])}')
    m = info.get('last_metrics')
    if m:
        keys = [k for k in ('total', 'l1log', 'coarse', 'ratio', 'silog', 'grad', 'diag_fit_l1log', 'img_s', 'elapsed_h') if k in m]
        say('losses   ' + '  '.join(f'{k}={m[k]}' for k in keys) + f'  (step {m.get("step")}, {m.get("time")})')
        if m.get('eta_h') is not None:
            late = m.get('budget_left_h') is not None and m['eta_h'] > m['budget_left_h']
            say(f'time     {m.get("elapsed_h")} h trained, about {m["eta_h"]} h to finish at {m.get("img_s")} img/s, '
                f'{m.get("budget_left_h")} h of budget left' + (f', {m["world"]} GPU(s)' if m.get('world') else '')
                + ('  [WILL HIT THE BUDGET FIRST: resume later with --hours]' if late else ''))
    for label, v in (('val now', info.get('last_val')), ('val best', info.get('best_val'))):
        if v:
            parts = [f'{k}: AbsRel {r["abs_rel"]:.4f} d1 {r["d1"]:.3f}' for k, r in v.items() if isinstance(r, dict) and 'abs_rel' in r]
            say(f'{label:9s}step {v.get("step")}: score {v.get("score", float("nan")):.4f}  ' + '; '.join(parts))
    say(f'ckpt     last good: {info.get("last_checkpoint") or "none"}')
    for c in info.get('checkpoints', []):
        say(f'           {c["name"]:15s} {"ok" if c["ok"] else "BAD: " + c["why"]:10s} step {c["step"]} {c["saved"]} {c["gib"]:.2f} GiB')
    if info.get('resume_points'):
        say(f'           resume points kept (hard links): {", ".join(info["resume_points"][-5:])}')
    if st == 'FAILED' and info.get('last_checkpoint'):
        say(f'recover  ./scripts/max resume --run {info["name"]}            (same GPUs; continues from {info["last_checkpoint"]})')
        say(f'         ./scripts/max resume --run {info["name"]} --gpus 1   (one GPU; global batch kept via accumulation)')
    if info.get('nccl_traces'):
        say(f'nccl     collective traces from a timeout: {", ".join(info["nccl_traces"][:4])}')
    if info.get('errors'):
        say('errors   recent log lines:')
        for ln in info['errors']:
            say(f'           {ln[:200]}')
    if info.get('log'):
        say(f'log      {info["log"]}')
    if gpus:
        say('gpus     ' + '\n         '.join(_gpu_lines()))


def cmd_status(a) -> int:
    P = Paths()
    if a.run:
        print_status(describe(P, run_path(P, a.run)))
        return 0
    runs = sorted([d for d in P.runs.iterdir() if d.is_dir() and ((d / 'checkpoints').is_dir() or (d / 'status.json').exists()
                                                                   or (d / 'run_state.json').exists())],
                  key=lambda d: max((p.stat().st_mtime for p in d.iterdir()), default=0), reverse=True) if P.runs.is_dir() else []
    if not runs:
        say(f'no runs in {P.runs}. Start one: ./scripts/max train --run query_teacher')
        return 0
    infos = [describe(P, d) for d in runs]
    say(f'{"run":24s} {"state":12s} {"step":>16s}  last checkpoint')
    for i in infos:
        step = f'{i["step"]}/{i["total_steps"]}' if i.get('step') is not None else '-'
        say(f'{i["name"]:24s} {i["state"]:12s} {step:>16s}  {i.get("last_checkpoint") or "-"}'
            + ('  [protected]' if protected(i['name']) else ''))
    say('')
    active = next((i for i in infos if i['state'] in ('RUNNING', 'STOPPING')), infos[0])
    print_status(active)
    return 0


def cmd_logs(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    info = describe(P, run)
    if not info.get('log'):
        fail(f'no log for {a.run}')
    if a.follow:
        os.execvp('tail', ['tail', '-n', str(a.lines), '-F', info['log']])
    say('\n'.join(log_tail(Path(info['log']), a.lines)))
    return 0


def cmd_export(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    name = 'best_infer.pt' if a.source == 'best' else 'latest.pt'
    ok, why = checkpoint_ok(run / 'checkpoints' / name)
    if not ok:
        fail(f'{run / "checkpoints" / name}: {why}')
    out_dir = private_dir(P.exports / a.run)   # never written inside the run directory
    out = out_dir / f'depthmax_v2_{a.run}_{a.source}_{a.dtype}_{time.strftime("%Y%m%d-%H%M%S")}.pt'
    cmd = [venv_python(P), '-m', 'depthModelMax.v2.export', '--run-dir', str(run), '--source', a.source, '--dtype', a.dtype,
           '--out', str(out)]
    rc = subprocess.run(cmd, env=child_env(P), cwd=str(REPO)).returncode
    if rc == 0:
        say(f'\nCopy to your Mac/PC (run there): rsync -avP <ssh-host-alias>:{shlex.quote(str(out))} '
            f'<ssh-host-alias>:{shlex.quote(str(out.with_suffix(".json")))} ./')
    return rc


def cmd_data(a) -> int:
    P = Paths()
    if not a.check:
        live = [d.name for d in run_dirs(P) if run_alive(d)]
        if live:
            fail(f'runs are training from these caches ({", ".join(live)}); data preparation only runs when they are '
                 'stopped (./scripts/max data --check is safe)')
    private_dir(P.data)
    with open(P.data / '.prepare.lock', 'a+') as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail(f'another data preparation is running for {P.data}')
        args = ['--report'] if a.check else (a.extra or ['--datasets', 'nyu,diode'])
        say(f'data root {P.data} ({shutil.disk_usage(P.data).free / 2**30:.0f} GiB free on the filesystem; that is not your quota)')
        return subprocess.run([venv_python(P), '-m', 'depthModelMax.v2.data.prepare', '--data-root', str(P.data), *args],
                              env=child_env(P), cwd=str(REPO)).returncode


# ---------------- setup ----------------

ENV_PROBE = r'''
import json, subprocess, sys
r = {"python": sys.version.split()[0]}
for name in ("torch", "torchvision", "timm", "numpy", "cv2", "huggingface_hub", "safetensors"):
    try:
        m = __import__(name)
        r[name] = getattr(m, "__version__", "?")
    except Exception as e:
        r[name] = None
        r[name + "_error"] = f"{type(e).__name__}: {e}"
try:
    import torch
    r["torch_cuda"] = torch.version.cuda
except Exception:
    r["torch_cuda"] = None
p = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
r["pip_check"] = (p.returncode, (p.stdout + p.stderr).strip()[-2000:])
print(json.dumps(r))
'''


def expected_versions(pins: dict) -> dict:
    cuda = pins['cuda']
    return {'torch': f'{pins["torch"]}+{cuda}', 'torchvision': f'{pins["torchvision"]}+{cuda}',
            'torch_cuda': f'{cuda[2:-1]}.{cuda[-1]}' if cuda.startswith('cu') else None}


def env_problems(facts: dict, pins: dict, requirements: dict) -> list[str]:
    """Pure check of the verified environment against the pins (unit-tested)."""
    exp = expected_versions(pins)
    p = []
    for k in ('torch', 'torchvision'):
        if facts.get(k) != exp[k]:
            p.append(f'{k} is {facts.get(k)}, expected {exp[k]}' + (' (replaced by a later install)' if facts.get(k) else ''))
    if facts.get('torch_cuda') != exp['torch_cuda']:
        p.append(f'torch reports CUDA {facts.get("torch_cuda")}, expected {exp["torch_cuda"]}')
    for name, version in requirements.items():
        mod = {'opencv-python-headless': 'cv2', 'huggingface_hub': 'huggingface_hub'}.get(name, name)
        have = str(facts.get(mod))
        if mod in facts and facts[mod] is not None and version and not (have.startswith(version) or version.startswith(have)):
            p.append(f'{name} is {facts[mod]}, requirements pin {version}')
        if mod in facts and facts[mod] is None:
            p.append(f'{name} cannot be imported: {facts.get(mod + "_error")}')
    rc, text = facts.get('pip_check', (1, 'not run'))
    if rc != 0:
        p.append(f'pip check reports broken dependencies: {text}')
    return p


def requirement_pins(path: Path) -> dict:
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split('#')[0].strip()
        if '==' in line:
            name, version = line.split('==', 1)
            pins[name.strip()] = version.strip()
    return pins


def cmd_setup(a) -> int:
    P = Paths()
    os.umask(0o077)
    for d in (P.home, P.data, P.runs, P.hf, P.torch_home):
        private_dir(d)
    pins = {'torch': a.torch, 'torchvision': a.torchvision, 'cuda': a.cuda}
    index = TORCH_INDEX.format(cuda=a.cuda)
    req = REPO / 'scripts' / 'requirements-max.txt'
    _privacy_notes(P)
    run = (lambda cmd: say('  $ ' + shlex.join(cmd))) if a.dry_run else (lambda cmd: subprocess.run(cmd, check=True))
    vpy = str(P.python)
    if a.check and not P.python.exists():
        fail(f'no venv at {P.venv}; run ./scripts/max setup')
    exp = expected_versions(pins)
    if P.lock_file.exists() and not a.relock and f'torch=={exp["torch"]}' not in P.lock_file.read_text().split():
        say(f'{P.lock_file.name} pins a different torch than torch=={exp["torch"]}; rebuilding it')
        a.relock = True
    say(f'environment {P.venv}{"" if P.venv_explicit else " (default; set MAX_VENV to choose another)"}')
    legacy = P.home / LEGACY_VENV
    if legacy.is_dir() and legacy != P.venv:
        say(f'  note: {legacy} is left untouched and never used implicitly (older CUDA 13 PyTorch)')
    if not P.python.exists():
        base = a.python or getattr(sys, '_base_executable', None) or sys.executable
        say(f'creating venv {P.venv} with {base}')
        run([base, '-m', 'venv', str(P.venv)])
    if not a.check:
        run([vpy, '-m', 'pip', 'install', '--upgrade', 'pip>=24,<27', 'wheel'])
        if P.lock_file.exists() and not a.relock:
            say(f'installing exactly the verified lock {P.lock_file} (no dependency resolution)')
            run([vpy, '-m', 'pip', 'install', '--no-deps', '-r', str(P.lock_file), '--index-url', index,
                 '--extra-index-url', PYPI])
        else:
            say(f'installing torch {a.torch} + torchvision {a.torchvision} ({a.cuda}) from {index}')
            run([vpy, '-m', 'pip', 'install', f'torch=={a.torch}', f'torchvision=={a.torchvision}', '--index-url', index])
            # Pin the whole CUDA torch stack. timm requires torchvision; without this, pip may take a newer torchvision
            # from PyPI, which drags in a different torch build (the cu130 replacement seen before).
            if not a.dry_run:
                freeze = subprocess.run([vpy, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True).stdout
                stack = [ln for ln in freeze.splitlines()
                         if re.match(r'^(torch|torchvision|triton|nvidia-[A-Za-z0-9_-]+)==', ln)]
                P.constraints.write_text('# CUDA torch stack verified by ./scripts/max setup; never upgraded by later installs\n'
                                         + '\n'.join(stack) + '\n')
            run([vpy, '-m', 'pip', 'install', '-r', str(req), '-c', str(P.constraints), '--index-url', PYPI])
    if a.dry_run:
        return 0
    facts = json.loads(subprocess.run([vpy, '-c', ENV_PROBE], capture_output=True, text=True, check=True).stdout
                       .strip().splitlines()[-1])
    problems = env_problems(facts, pins, requirement_pins(req))
    say('verified environment:')
    for k in ('python', 'torch', 'torch_cuda', 'torchvision', 'timm', 'numpy', 'cv2', 'huggingface_hub', 'safetensors'):
        say(f'  {k:16s} {facts.get(k)}')
    if problems:
        say('setup FAILED verification:')
        for x in problems:
            say(f'  - {x}')
        say(f'fix: ./scripts/max setup --relock   (reinstalls the pinned torch stack and rebuilds {P.lock_file.name})')
        return 1
    if not a.check and (a.relock or not P.lock_file.exists()):
        freeze = subprocess.run([vpy, '-m', 'pip', 'freeze', '--exclude-editable'], capture_output=True, text=True, check=True).stdout
        P.lock_file.write_text(f'# verified by ./scripts/max setup on {now()}; torch index {index}\n' + freeze)
        say(f'wrote lock {P.lock_file} ({len(freeze.splitlines())} packages)')
    write_json(P.env_record, {**{k: facts.get(k) for k in ('python', 'torch', 'torch_cuda', 'torchvision', 'timm')},
                              'verified': now(), 'index': index})
    if a.cpu:
        say('setup ok (CPU mode: GPU checks skipped)')
        return 0
    facts = probe(P, a.gpus)
    problems = preflight_problems(facts, a.gpus, 0.0, read_json(P.env_record), False)
    for dev in facts.get('devices', []):
        say(f'  GPU {dev["index"]}: {dev.get("name")} {dev.get("total_gib", 0):.1f} GiB, free {dev.get("free_gib", 0):.1f}, '
            f'compute {"ok" if dev.get("compute_ok") else "FAILED"}, bf16 {dev.get("bf16")}')
    say(f'  driver {facts.get("driver")} (CUDA {facts.get("driver_cuda")})')
    if problems:
        say('GPU check FAILED:')
        for x in problems:
            say(f'  - {x}')
        return 1
    say('setup ok. Next: ./scripts/max data')
    return 0


def _privacy_notes(P: Paths) -> None:
    for path in (Path.home(), REPO):
        mode = path.stat().st_mode & 0o777
        if mode & 0o077:
            say(f'  note: {path} is accessible to group/others (mode {mode:o}); files under {P.home} are still 700')
    if shutil.which('loginctl'):
        out = subprocess.run(['loginctl', 'show-user', os.environ.get('USER', ''), '-p', 'Linger'],
                             capture_output=True, text=True).stdout.strip()
        if out.endswith('=no'):
            say('  note: Linger=no. If logind has KillUserProcesses=yes, background training is killed at logout; '
                'ask an administrator about lingering.')


# ---------------- optional commands ----------------

def cmd_profile(a) -> int:
    P = Paths()
    out = private_dir(P.runs / f'profile_{a.ablation}')
    return subprocess.run([venv_python(P), '-m', 'depthModelMax.v2.profile', '--out', str(out), '--ablation', a.ablation,
                           *a.extra], env=child_env(P), cwd=str(REPO)).returncode


def cmd_bench(a) -> int:
    """Real-data training throughput, 1 vs 2 GPUs, in both stage modes; writes no checkpoint, touches no run."""
    P = Paths()
    counts = sorted(set(a.gpus or [1, 2]))
    like = run_path(P, a.like) if a.like else None
    targs_like: list[str] = []
    step_images = None
    remaining = None
    if like is not None and like.is_dir():
        launches = sorted((like / 'launches').glob('*-train.json')) if (like / 'launches').is_dir() else []
        first = read_json(launches[0]) if launches else None
        if first:
            targs_like = [x for x in first['trainer_args'] if x not in ('--resume', '--final-eval')]
            for opt in ('--run-dir', '--data-root', '--init-from', '--hours', '--budget-hours', '--global-batch'):
                targs_like = _drop_option(targs_like, opt)
        cfg = read_json(like / 'config.json', {}) or {}
        sched = cfg.get('schedule') or {}
        step_images = sched.get('step_images')
        side = read_json(like / 'checkpoints' / 'latest.json', {}) or {}
        if sched and side.get('step') is not None:
            remaining = {'stage': side.get('stage'), 'step': side['step'], 'stage2_steps': sched.get('stage2_steps'),
                         'stage3_steps': sched.get('stage3_steps')}
    active = [d.name for d in P.runs.iterdir() if d.is_dir() and busy(d)] if P.runs.is_dir() else []
    if active:
        fail(f'runs are using the GPUs ({", ".join(active)}); a benchmark now would measure contention. Stop them first.')
    jobs, dirs = [], []
    stamp = time.strftime('%Y%m%d-%H%M%S')
    for g in counts:
        require_gpus(P, g, a.backbone, False, a.min_free_gib)
        run = P.runs / 'bench' / f'{stamp}-{g}gpu'
        private_dir(run)
        targs = ['--run-dir', str(run), '--data-root', str(P.data), *(targs_like or MEMORY_DEFAULTS), '--bench',
                 '--smoke-steps', str(a.steps)]
        if step_images:
            targs += ['--global-batch', str(step_images)]
        targs += a.extra
        jobs.append({'mode': 'bench', 'run_dir': str(run), 'cmd': trainer_command(P, g, targs), 'trainer_args': targs,
                     'gpus': g, 'created': now(), 'env': dist_env(run, g)})
        dirs.append((g, run))
    say(f'benchmark: {", ".join(f"{g} GPU" for g in counts)}, {a.steps} real-data steps per stage mode'
        + (f', global batch {step_images} (as {a.like})' if step_images else '') + '; logs under ' + str(P.runs / 'bench'))
    rc = launch(P, jobs, foreground=True)
    rows = []
    for g, run in dirs:
        b = read_json(run / 'bench.json')
        if not b:
            say(f'  {g} GPU: no result (see {run / "logs" / "current.log"})')
            continue
        st = b.get('stages', {})
        row = {'gpus': g, 'accum': b.get('accum'), 'step_images': b.get('step_images'),
               **{f'img_s_stage{k}': round(v['img_s'], 2) for k, v in st.items()},
               **{f'step_s_stage{k}': round(v['step_s'], 3) for k, v in st.items()},
               **{f'peak_gib_stage{k}': v['peak_gib'] for k, v in st.items()}}
        if remaining and '2' in st:
            s2, s3, step = remaining['stage2_steps'] or 0, remaining['stage3_steps'] or 0, remaining['step']
            rem2, rem3 = max(0, s2 - step), min(s3, s2 + s3 - step)
            t3 = st.get('3', st['2'])['step_s']
            row['hours_to_finish'] = round((rem2 * st['2']['step_s'] + rem3 * t3) / 3600 / 0.92, 1)
        rows.append(row)
    if rows:
        say('')
        keys = list(dict.fromkeys(k for r in rows for k in r))
        say(' | '.join(keys))
        for r in rows:
            say(' | '.join(str(r.get(k, '-')) for k in keys))
        write_json(P.runs / 'bench' / f'{stamp}-summary.json', {'like': a.like, 'remaining': remaining, 'rows': rows})
        say(f'\nsummary: {P.runs / "bench" / (stamp + "-summary.json")}. More img/s only counts if the multi-GPU run '
            'is also stable; hours_to_finish includes the usual 8% validation/checkpoint margin.')
    return rc


def cmd_watch(a) -> int:
    """Read-only dashboard: never launches, stops, or writes anything."""
    from .dashboard import main as dashboard_main
    P = Paths()
    names = [n.strip() for n in a.runs.split(',') if n.strip()]
    for n in names:
        if not RUN_NAME.match(n):
            fail(f'invalid run name {n!r}')
    return dashboard_main(P, names, interval=max(0.5, a.interval), once=a.once, ascii_only=a.ascii,
                          experiments=a.experiments)


def cmd_eval(a) -> int:
    P = Paths()
    run = run_path(P, a.run)
    ckpt = run / 'checkpoints' / 'best_infer.pt'
    ok, why = checkpoint_ok(ckpt)
    if not ok:
        fail(f'{ckpt}: {why}')
    out = private_dir(P.evals / f'{a.run}-{time.strftime("%Y%m%d-%H%M%S")}')
    gpu = assign_gpus(P, P.runs / '.eval', 1, a.gpu_id, False)
    say(f'evaluating on {_gpu_text(gpu, 1)}')
    return subprocess.run([venv_python(P), '-m', 'depthModelMax.v2.evaluate', '--checkpoint', str(ckpt), '--data-root',
                           str(P.data), '--out', str(out), *a.extra], env={**child_env(P), **gpu['env']},
                          cwd=str(REPO)).returncode


def cmd_validate(a) -> int:
    P = Paths()
    gpu = assign_gpus(P, P.runs / '.validate', 1, a.gpu_id, False)
    say(f'GPU checks on {_gpu_text(gpu, 1)}')
    out = private_dir(P.runs / 'validate_query' / time.strftime('%Y%m%d-%H%M%S'))
    env = {**child_env(P), **gpu['env']}
    rc1 = subprocess.run([venv_python(P), '-m', 'unittest', 'depthModelMax.v2.tests.test_schedule',
                          'depthModelMax.v2.tests.test_v2', 'depthModelMax.v2.tests.test_cli',
                          'depthModelMax.v2.tests.test_dashboard', 'depthModelMax.v2.tests.test_distributed',
                          'depthModelMax.v2.tests.test_gpu_isolation'],
                         env={**env, 'MAX_RUN_DIST_TESTS': '1'}, cwd=str(REPO)).returncode
    init = resolve_init(P, 'auto')
    cmd = [venv_python(P), '-m', 'depthModelMax.v2.validate_query', '--out', str(out), '--data-root', str(P.data),
           *(['--init-from', str(init)] if init else []), *a.extra]
    rc2 = subprocess.run(cmd, env=env, cwd=str(REPO)).returncode
    say(f'unit tests exit {rc1}, validation exit {rc2}; report {out / "report.md"}')
    return int(rc1 != 0 or rc2 != 0)


def cmd_ablate(a) -> int:
    """Fair comparison: same backbone/data/crop/batch/init/steps for each head, run one after another."""
    P = Paths()
    names = a.ablations or ['query', 'mixture', 'direct_ratio', 'query_ratio_only']
    gpus = a.gpus
    require_gpus(P, gpus, 'large', False, None)
    init = resolve_init(P, a.init_from)
    jobs = []
    for n in names:
        run = run_path(P, f'{a.prefix}_{n}')
        if existing_checkpoints(run) or busy(run):
            fail(f'{run} already has checkpoints or is running; choose another --prefix')
        targs = ['--run-dir', str(run), '--data-root', str(P.data), '--ablation', n, *TRAIN_DEFAULTS, *MEMORY_DEFAULTS, '--hours', '1000',
                 '--stage2-steps', str(a.stage2_steps), '--stage3-steps', str(a.stage3_steps)]
        if init:
            targs += ['--init-from', str(init), '--init-exclude', r'^head_out\.']
        post = [[venv_python(P), '-m', 'depthModelMax.v2.evaluate', '--checkpoint', str(run / 'checkpoints' / 'best_infer.pt'),
                 '--data-root', str(P.data), '--out', str(run / 'eval_sweep'), '--query-counts', '2,4,8,16,32,64',
                 '--sweep-images', '100', '--max-images', '100', '--visuals', '0']] \
            if n.startswith(('query', 'mixture')) else []   # --final-eval already covers the full official splits
        jobs.append({'mode': 'train', 'run_dir': str(run), 'cmd': trainer_command(P, gpus, targs), 'trainer_args': targs,
                     'gpus': gpus, 'post': post, 'created': now()})
    jobs[-1]['queue_post'] = [[venv_python(P), '-m', 'depthModelMax.v2.compare', '--out',
                               str(P.runs / f'{a.prefix}_comparison.md'), *[j['run_dir'] for j in jobs]]]
    say(f'queue: {", ".join(names)} ({a.stage2_steps}+{a.stage3_steps} steps each); summary -> {P.runs / (a.prefix + "_comparison.md")}')
    return launch(P, jobs, a.foreground)


HELP = '''DepthModelMax V2 workstation tool. Everything lives under $MAX_HOME (default ~/vo_max):
venv-cu128/, data/, runs/<name>/, exports/, evals/.

Environment: $MAX_VENV, default ~/vo_max/venv-cu128 (torch 2.9.1+cu128). The older ~/vo_max/venv (CUDA 13
PyTorch) is never selected implicitly. ./scripts/max setup --check verifies the selected environment without
installing anything; every train/resume refuses a torch build other than the verified one.

Normal workflow
  ./scripts/max setup                      create the private venv, install the pinned CUDA PyTorch stack, verify
  ./scripts/max data                       prepare/verify NYU + DIODE (reuses valid caches; safe to rerun)
  ./scripts/max train --run query_teacher  check GPUs, then train in the background on both GPUs
  ./scripts/max status                     state, step, losses, validation, checkpoints, GPUs, recent errors

Managing a run
  ./scripts/max status --run NAME          details for one run (RUNNING/STOPPING/STOPPED/FAILED/FINISHED)
  ./scripts/max logs --run NAME [-f]       print or follow the training log
  ./scripts/max stop --run NAME            checkpoint after the current step (also mid-validation) and exit
  ./scripts/max resume --run NAME          exact resume: model, optimizer, schedule, data position, RNG
  ./scripts/max resume --run NAME --gpus 1   the same on one GPU (global batch kept via gradient accumulation)
  ./scripts/max resume --run NAME --hours H  ... with a new TOTAL time budget (default: the saved one)

Two independent experiments, one per GPU (no NCCL between them; each stops/resumes on its own)
  ./scripts/max resume --run query_teacher --gpus 1 --gpu-id 0
  ./scripts/max train  --run query_teacher_v2 --gpus 1 --gpu-id 1 --init-from teacher_v2 --preset improved
  ./scripts/max watch                      live dashboard (read-only; q quits, training keeps running)
  --gpu-id N uses physical GPU N as nvidia-smi numbers it (CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES,
  set only for that run); a GPU used by another live run is refused, and without --gpu-id nothing is guessed
  while another run is active.
  ./scripts/max export --run NAME          fp16 portable weights -> $MAX_HOME/exports/NAME/

Training options (all optional)
  --ablation query|mixture|direct|...      model/loss setting (default query: learned distance-conditioned queries)
  --hours 40                               wall-clock budget (default 40)
  --init-from auto|none|RUN|PATH           start from another run's weights (default auto = teacher_v2 if present)
  --gpus 2  --backbone large  --min-free-gib N  --foreground  --cpu (tests only)
  -- ARGS                                  anything after -- goes to the trainer (python -m depthModelMax.v2.train -h)

Safety
  * A run name identifies its directory, config, and checkpoints. train refuses a run that has checkpoints;
    use resume, or a new name with --init-from. teacher_v2 is protected: never resumed or written.
  * resume first checks that the checkpoint matches the current architecture; if not, it explains why and
    you start a new run with --init-from instead (weights copied where compatible, new optimizer).
  * resume hard-links the checkpoint it starts from into checkpoints/resume_points/stepN/ (no extra space),
    so later saves never remove it. Multi-GPU runs agree on every decision (schedule broadcast from rank 0,
    one shared stop/budget/checkpoint decision per step); NCCL timeouts dump traces to logs/nccl_trace_rank_*.
  * GPU checks (CUDA build, driver, both GPUs, a real allocation+matmul, free VRAM) run before any model or
    data work. Without CUDA, training refuses to start; --cpu is for tests only.

Optional
  ./scripts/max profile [--two-gpu]        measure batch/backbone options -> runs/profile_<ablation>/recommended.json
  ./scripts/max bench [--gpus 1 --gpus 2]  real-data img/s on 1 vs 2 GPUs, configured like query_teacher (no checkpoints)
  ./scripts/max eval --run NAME [ARGS]     evaluate best_infer.pt on the official splits -> $MAX_HOME/evals/
  ./scripts/max validate                   unit + 2-process distributed tests, GPU validation of the query decoder
  ./scripts/max ablate [HEADS...]          fair head comparison queue (equal steps), summary in runs/ablate_comparison.md
'''


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='scripts/max', description='DepthModelMax V2 workstation tool',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog='Run "./scripts/max help" for the workflow.')
    sub = p.add_subparsers(dest='command')
    sub.add_parser('help', help='explain the workflow')

    s = sub.add_parser('setup', help='install and verify dependencies')
    s.add_argument('--torch', default=PINS['torch'])
    s.add_argument('--torchvision', default=PINS['torchvision'])
    s.add_argument('--cuda', default=PINS['cuda'], help='CUDA wheel tag, e.g. cu128 (driver >= 570) or cu126')
    s.add_argument('--relock', action='store_true', help='reinstall the torch stack and rebuild the lock file')
    s.add_argument('--check', action='store_true', help='only verify the existing venv')
    s.add_argument('--dry-run', action='store_true', help='print the install commands')
    s.add_argument('--python', help='base interpreter for a new venv')
    s.add_argument('--gpus', type=int, default=EXPECTED_GPUS)
    s.add_argument('--cpu', action='store_true', help='skip GPU checks')

    d = sub.add_parser('data', help='prepare or verify datasets')
    d.add_argument('--check', action='store_true', help='report cache status only')

    for name in ('train', 'resume'):
        t = sub.add_parser(name, help='start training in the background' if name == 'train' else 'resume a run')
        t.add_argument('--run', required=True)
        t.add_argument('--gpus', type=int, default=EXPECTED_GPUS)
        t.add_argument('--cpu', action='store_true', help='CPU test run (no GPU checks); never for real training')
        t.add_argument('--min-free-gib', type=float)
        t.add_argument('--gpu-id', help='physical GPU(s) as nvidia-smi numbers them, e.g. 1 or 0,1 (default: the first '
                       '--gpus GPUs, refused if another run uses one)')
        t.add_argument('--foreground', action='store_true')
        if name == 'train':
            t.add_argument('--preset', help=f'named trainer options: {", ".join(sorted(PRESETS))}')
            t.add_argument('--ablation', default='query')
            t.add_argument('--backbone', default='large', choices=sorted(MIN_FREE_GIB))
            t.add_argument('--hours', type=float)
            t.add_argument('--init-from', default='auto')
        else:
            t.add_argument('--hours', type=float, help='new TOTAL time budget in hours (default: the saved budget)')

    s = sub.add_parser('status', help='show training progress')
    s.add_argument('--run')
    s = sub.add_parser('stop', help='gracefully stop and checkpoint')
    s.add_argument('--run', required=True)
    s.add_argument('--wait', type=float, default=900)
    s.add_argument('--force', action='store_true', help='send SIGTERM after --wait seconds')
    s = sub.add_parser('logs', help='print or follow a run log')
    s.add_argument('--run', required=True)
    s.add_argument('-f', '--follow', action='store_true')
    s.add_argument('-n', '--lines', type=int, default=60)
    s = sub.add_parser('export', help='export portable inference weights')
    s.add_argument('--run', required=True)
    s.add_argument('--source', choices=('best', 'latest'), default='best')
    s.add_argument('--dtype', choices=('fp16', 'bf16', 'fp32'), default='fp16')

    s = sub.add_parser('profile', help='(optional) measure memory/throughput options')
    s.add_argument('--ablation', default='query')
    s = sub.add_parser('bench', help='(optional) real-data throughput, 1 vs 2 GPUs; writes no checkpoints')
    s.add_argument('--gpus', type=int, action='append', help='GPU count to measure (repeatable; default 1 and 2)')
    s.add_argument('--like', default='query_teacher', help='copy model/batch options and global batch from this run')
    s.add_argument('--steps', type=int, default=30, help='measured optimizer steps per stage mode')
    s.add_argument('--backbone', default='large', choices=sorted(MIN_FREE_GIB))
    s.add_argument('--min-free-gib', type=float)
    s = sub.add_parser('eval', help='(optional) evaluate a run on official splits')
    s.add_argument('--run', required=True)
    s.add_argument('--gpu-id', help='physical GPU (default 0; refused if a run uses it)')
    s = sub.add_parser('validate', help='(optional) unit tests + GPU validation suite')
    s.add_argument('--gpu-id', help='physical GPU (default 0; refused if a run uses it)')
    s = sub.add_parser('watch', help='live read-only dashboard of runs, GPUs, and validation')
    s.add_argument('--runs', default='query_teacher,query_teacher_v2', help='comma list (first: blue, second: purple)')
    s.add_argument('--interval', type=float, default=2.0, help='seconds between file reads')
    s.add_argument('--once', action='store_true', help='print one plain-text frame and exit')
    s.add_argument('--ascii', action='store_true', help='ASCII only (no box-drawing or block characters)')
    s.add_argument('--experiments', action='store_true',
                   help='the architecture experiments of ./train.sh (ray_query, spatial_query, geospatial_query) + queue')
    s = sub.add_parser('ablate', help='(optional) fair comparison queue')
    s.add_argument('ablations', nargs='*')
    s.add_argument('--prefix', default='ablate')
    s.add_argument('--stage2-steps', type=int, default=1000)
    s.add_argument('--stage3-steps', type=int, default=4000)
    s.add_argument('--init-from', default='auto')
    s.add_argument('--gpus', type=int, default=EXPECTED_GPUS)
    s.add_argument('--foreground', action='store_true')

    for hidden in ('_supervise', '_probe', '_resume_check'):
        h = sub.add_parser(hidden)
        h.add_argument('items', nargs='*')
        h.add_argument('--gpus', type=int, default=EXPECTED_GPUS)
    return p


COMMANDS = {'train': cmd_train, 'resume': cmd_resume, 'stop': cmd_stop, 'status': cmd_status, 'logs': cmd_logs,
            'export': cmd_export, 'data': cmd_data, 'setup': cmd_setup, 'profile': cmd_profile, 'eval': cmd_eval,
            'validate': cmd_validate, 'ablate': cmd_ablate, 'bench': cmd_bench, 'watch': cmd_watch}
PASSTHROUGH = ('train', 'resume', 'data', 'profile', 'eval', 'validate', 'bench')


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if '--' in argv:
        i = argv.index('--')
        argv, extra = argv[:i], argv[i + 1:]
    parser = build_parser()
    if argv and argv[0] in PASSTHROUGH and argv[0] not in ('train', 'resume', 'bench'):
        a, unknown = parser.parse_known_args(argv)
        extra = unknown + extra
    else:
        a = parser.parse_args(argv)
    a.extra = extra
    if a.command in (None, 'help'):
        print(HELP)
        P = Paths()
        print(f'Selected environment: {P.venv} ({"present" if P.python.exists() else "missing: run ./scripts/max setup"})')
        return 0
    os.umask(0o077)
    if a.command == '_supervise':
        return supervise(a.items)
    if a.command == '_probe':
        print(json.dumps(_probe_gpus(a.gpus)))
        return 0
    if a.command == '_resume_check':
        try:
            print(json.dumps(_resume_signature(Path(a.items[0]))))
        except Exception as error:  # noqa: BLE001
            print(json.dumps({'compatible': False, 'reason': f'{type(error).__name__}: {error}'}))
        return 0
    return COMMANDS[a.command](a) or 0


if __name__ == '__main__':
    sys.exit(main())
