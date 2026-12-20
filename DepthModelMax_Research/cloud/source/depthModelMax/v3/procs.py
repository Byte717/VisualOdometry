"""Paths, atomic state files, locks, process liveness and GPU inventory for the V3 launcher, scheduler and
dashboard. Standard library only (runs with any Python 3.8+; the dashboard never needs torch).

GPU claims are shared with the V2 workstation tool: every V3 run writes RUN/run_state.json with the fields
``scripts/max`` reads (state, supervisor_pid, trainer_pid, gpu_ids, gpu_uuids), so ``./scripts/max`` refuses a
GPU that V3 uses and V3 refuses a GPU that a V2 run uses. Liveness of a V3 trainer is checked by PID AND
command line (the run directory must appear in it), so a recycled PID never looks alive.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAINER_MODULE = 'depthModelMax.v3.train'
EVAL_MODULE = 'depthModelMax.v3.evaluate'


class Paths:
    def __init__(self, runs: Path | str | None = None) -> None:
        """``runs`` overrides the runs directory (a trainer derives it from its own run directory)."""
        env = os.environ
        self.home = Path(env.get('MAX_HOME', Path.home() / 'vo_max')).expanduser()
        self.venv = Path(env.get('MAX_VENV') or self.home / 'venv-cu128').expanduser()
        self.data = Path(env.get('MAX_DATA', self.home / 'data')).expanduser()
        self.runs = Path(runs).expanduser() if runs else Path(env.get('MAX_RUNS', self.home / 'runs')).expanduser()
        self.hf = Path(env.get('HF_HOME', self.home / 'hf_cache')).expanduser()
        self.torch_home = Path(env.get('TORCH_HOME', self.home / 'torch_cache')).expanduser()
        self.state = self.runs / '_v3'

    @property
    def python(self) -> Path:
        return self.venv / 'bin' / 'python'

    def run(self, name: str) -> Path:
        return self.runs / name


def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    """Atomic: write a temporary file in the same directory, fsync, rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp-{os.getpid()}')
    with open(tmp, 'w') as f:
        f.write(json.dumps(obj, indent=2, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    """Atomic text write: unique temporary file in the same directory, fsync, rename. A crash or an interruption
    leaves either the previous complete file or the new complete file, never a partial one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp-{os.getpid()}-{time.monotonic_ns()}')
    try:
        with open(tmp, 'w') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(text.rstrip('\n') + '\n')


def tail_jsonl(path: Path, last: int = 200, max_bytes: int = 512 * 1024) -> list[dict]:
    """Last ``last`` JSON rows of a file without reading all of it."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode('utf-8', 'replace')
    except OSError:
        return []
    lines = data.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]                     # first line may be cut
    rows = []
    for ln in lines[-last:]:
        try:
            rows.append(json.loads(ln))
        except ValueError:
            continue
    return rows


def tail_text(path: Path, lines: int = 40, max_bytes: int = 128 * 1024) -> list[str]:
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode('utf-8', 'replace').splitlines()[-lines:]
    except OSError:
        return []


# ----------------------------------------------------------------------------
# Locks and processes
# ----------------------------------------------------------------------------

class FileLock:
    """Non-blocking exclusive flock. ``acquire()`` -> bool; the lock lives as long as the open file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.f = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, 'a+')
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            return False
        self.f = f
        return True

    def held_by_other(self) -> bool:
        if self.f is not None:
            return False
        if not self.acquire():
            return True
        self.release()
        return False

    def release(self) -> None:
        if self.f is not None:
            self.f.close()
            self.f = None


def pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie (exited, not yet reaped) is not alive
    try:
        with open(f'/proc/{pid}/stat') as f:
            if f.read().split(')')[-1].split()[0] == 'Z':
                return False
    except (OSError, IndexError):
        pass
    return True


def cmdline(pid) -> str:
    try:
        with open(f'/proc/{int(pid)}/cmdline', 'rb') as f:
            return f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except (OSError, ValueError, TypeError):
        pass
    try:
        return subprocess.run(['ps', '-o', 'args=', '-p', str(int(pid))], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return ''


def process_matches(pid, *needles: str) -> bool:
    """Alive and its command line contains every needle (guards against recycled PIDs)."""
    if not pid_alive(pid):
        return False
    cl = cmdline(pid)
    return bool(cl) and all(n in cl for n in needles)


def v3_run_alive(run: Path, rs: dict | None = None) -> bool:
    rs = rs if rs is not None else (read_json(run / 'run_state.json', {}) or {})
    pid = rs.get('trainer_pid')
    return bool(pid) and process_matches(pid, rs.get('module', TRAINER_MODULE), str(run))


# ----------------------------------------------------------------------------
# GPUs
# ----------------------------------------------------------------------------

FIELDS = 'index,name,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm'


def norm_uuid(u) -> str:
    s = str(u or '').strip().lower()
    return s[4:] if s.startswith('gpu-') else s


def _num(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def nvidia_inventory() -> list[dict]:
    """Physical GPUs in nvidia-smi (PCI bus) order. [] without a driver. ``_V3_TEST_NVSMI`` = file for tests."""
    if os.environ.get('_V3_TEST_NVSMI'):
        text = Path(os.environ['_V3_TEST_NVSMI']).read_text()
    else:
        if not shutil.which('nvidia-smi'):
            return []
        try:
            text = subprocess.run(['nvidia-smi', f'--query-gpu={FIELDS}', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            return []
    out = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) < 9 or not f[0].isdigit():
            continue
        out.append({'index': int(f[0]), 'name': f[1], 'uuid': norm_uuid(f[2]), 'util': _num(f[3]), 'mem_used_mib': _num(f[4]),
                    'mem_total_mib': _num(f[5]), 'temp': _num(f[6]), 'power': _num(f[7]), 'power_limit': _num(f[8]),
                    'sm_mhz': _num(f[9]) if len(f) > 9 else None})
    return out


def compute_apps() -> list[dict]:
    """Processes using each GPU: [{'uuid', 'pid', 'mib'}] (empty without nvidia-smi)."""
    if os.environ.get('_V3_TEST_APPS'):
        text = Path(os.environ['_V3_TEST_APPS']).read_text()
    else:
        if not shutil.which('nvidia-smi'):
            return []
        try:
            text = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15).stdout
        except (OSError, subprocess.SubprocessError):
            return []
    apps = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(',')]
        if len(f) >= 3 and f[1].isdigit():
            apps.append({'uuid': norm_uuid(f[0]), 'pid': int(f[1]), 'mib': _num(f[2])})
    return apps


def gpu_env(index: int, uuid: str) -> dict:
    """Environment that shows ONLY physical GPU ``index`` to a child (as cuda:0), with its UUID for verification."""
    return {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(index), 'MAX_GPU_IDS': str(index),
            'MAX_GPU_UUIDS': uuid or ''}


def v2_claims(P: Paths) -> dict[int, str]:
    """GPUs held by live V2 runs (through the V2 tool's own liveness rules; read only)."""
    try:
        from ..v2 import cli as V2
    except Exception:  # noqa: BLE001
        return {}
    claims: dict[int, str] = {}
    if not P.runs.is_dir():
        return claims
    n_all = len(nvidia_inventory()) or 2
    for d in P.runs.iterdir():
        if not d.is_dir() or d.name.startswith(('_', 'v3_')):
            continue
        rs = read_json(d / 'run_state.json', {}) or {}
        try:
            alive = V2.run_alive(d, rs)
        except Exception:  # noqa: BLE001
            alive = False
        if alive:
            for i in (rs.get('gpu_ids') if rs.get('gpu_ids') is not None else range(n_all)):
                claims.setdefault(int(i), d.name)
    return claims


def v3_claims(P: Paths) -> dict[int, str]:
    claims: dict[int, str] = {}
    if not P.runs.is_dir():
        return claims
    for d in P.runs.iterdir():
        if d.is_dir() and d.name.startswith('v3_'):
            rs = read_json(d / 'run_state.json', {}) or {}
            if v3_run_alive(d, rs):
                for i in rs.get('gpu_ids') or []:
                    claims.setdefault(int(i), d.name)
    return claims


def foreign_gpu_use(inventory: list[dict], apps: list[dict], own_pids: set[int], min_mib: float = 500) -> dict[int, list]:
    """Physical GPU -> processes that are not ours and use more than ``min_mib`` MiB."""
    by_uuid = {g['uuid']: g['index'] for g in inventory}
    out: dict[int, list] = {}
    for a in apps:
        idx = by_uuid.get(a['uuid'])
        if idx is None or a['pid'] in own_pids or (a['mib'] or 0) < min_mib:
            continue
        out.setdefault(idx, []).append(a)
    return out


def disk_free_gib(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 2**30
