"""Paths, atomic files, locks, exit codes, code identity. Standard library only (runs on any Python >= 3.9).

Process and GPU helpers (flock, PID + command-line liveness, nvidia-smi inventory, V2/V3 GPU claims) are reused
from ``depthModelMax.v3.procs`` (standard-library module); everything V4-specific lives here.
"""

from __future__ import annotations

import hashlib
import errno
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from ..v3.procs import (FileLock, append_line, cmdline, compute_apps, disk_free_gib, foreign_gpu_use,  # noqa: F401
                        gpu_env, norm_uuid, nvidia_inventory, pid_alive, process_matches, read_json, tail_jsonl,
                        tail_text, v2_claims, v3_claims, write_json, write_text)

REPO = Path(__file__).resolve().parents[2]
STATE_NAME = '_v4'

# Worker exit codes (the scheduler classifies jobs from them and from result.json; nothing is guessed from stderr).
EXIT_OK = 0
EXIT_FAILED = 1            # ordinary error (traceback in the job log)
EXIT_BAD_USAGE = 2
EXIT_NONFINITE = 3         # non-finite loss / gradients that persisted past the allowed skips
EXIT_OOM = 4               # CUDA out of memory
EXIT_DATA = 5              # data integrity / split-leakage / checksum problem: never retried
EXIT_GPU_BUSY = 6          # another process owns the GPU
EXIT_REJECTED = 7          # stopped early by the scheduler's rejection rule (a valid, final outcome)
EXIT_STORAGE = 8           # storage reserve, quota, or filesystem exhaustion; campaign is incomplete
EXIT_INTERRUPTED = 75      # SIGTERM / budget stop after a checkpoint was written: resumable
RETRYABLE = {EXIT_OOM, EXIT_INTERRUPTED, EXIT_GPU_BUSY, EXIT_FAILED}
NEVER_RETRY = {EXIT_DATA, EXIT_BAD_USAGE, EXIT_REJECTED, EXIT_NONFINITE, EXIT_STORAGE}


class Paths:
    """``$MAX_HOME`` layout (default ~/vo_max). ``state`` = ``runs/_v4``: the whole campaign lives there."""

    def __init__(self, runs: Optional[Path] = None) -> None:
        env = os.environ
        self.home = Path(env.get('MAX_HOME', Path.home() / 'vo_max')).expanduser()
        self.venv = Path(env.get('MAX_VENV') or self.home / 'venv-cu128').expanduser()
        self.data = Path(env.get('MAX_DATA', self.home / 'data')).expanduser()
        self.runs = Path(runs).expanduser() if runs else Path(env.get('MAX_RUNS', self.home / 'runs')).expanduser()
        self.hf = Path(env.get('HF_HOME', self.home / 'hf_cache')).expanduser()
        self.torch_home = Path(env.get('TORCH_HOME', self.home / 'torch_cache')).expanduser()
        self.third_party = Path(env.get('MAX_THIRD_PARTY', self.home / 'third_party')).expanduser()
        self.state = self.runs / STATE_NAME

    @property
    def python(self) -> Path:
        return self.venv / 'bin' / 'python'

    # ---- campaign files ----
    @property
    def report(self) -> Path:
        return self.state / 'report.md'

    @property
    def campaign(self) -> Path:
        return self.state / 'campaign.json'          # machine-readable scheduler state (atomic)

    @property
    def events(self) -> Path:
        return self.state / 'events.jsonl'           # append-only structured log

    @property
    def lock(self) -> Path:
        return self.state / 'campaign.lock'

    @property
    def configs(self) -> Path:
        return self.state / 'configs'                # immutable candidate configs

    @property
    def jobs(self) -> Path:
        return self.state / 'jobs'

    @property
    def requests(self) -> Path:
        return self.state / 'requests'

    @property
    def teacher_cache(self) -> Path:
        return self.state / 'teacher_cache'

    @property
    def exports(self) -> Path:
        return self.state / 'exports'

    def job(self, job_id: str) -> Path:
        return self.jobs / job_id

    def gpu_lock(self, index: int) -> Path:
        return self.state / 'locks' / f'gpu{index}.lock'


def now() -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S')


def sha256_file(path: Path, chunk: int = 16 * 2**20) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=str)


def json_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:16]


def git_identity() -> Dict[str, Any]:
    """Commit and dirty flag of the repository (reproducibility metadata of every artifact)."""
    def run(*args: str) -> str:
        try:
            return subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=15).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    commit = run('rev-parse', 'HEAD')
    dirty = run('status', '--porcelain', '--', 'depthModelMax/v4')
    return {'commit': commit or None, 'v4_dirty': bool(dirty) if commit else None}


def event(P: Paths, kind: str, text: str, **extra: Any) -> None:
    """Append one structured event (never raises: logging must not take the campaign down)."""
    try:
        append_line(P.events, json.dumps({'t': time.time(), 'time': now(), 'kind': kind, 'text': text, **extra}, default=str))
    except OSError:
        pass


def classify_exception(error: BaseException) -> int:
    """Worker exit code for an exception (CUDA OOM is retryable; data problems are not)."""
    code = getattr(error, 'exit_code', None)
    if isinstance(code, int):
        return code                                         # e.g. gpu.GpuBusy -> EXIT_GPU_BUSY
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
        return EXIT_STORAGE
    msg = str(error).lower()
    if 'out of memory' in msg or type(error).__name__ in ('OutOfMemoryError',):
        return EXIT_OOM
    if isinstance(error, DataIntegrityError) or 'DataIntegrityError' in str(error):
        return EXIT_DATA
    if isinstance(error, NonFiniteError):
        return EXIT_NONFINITE
    return EXIT_FAILED


class DataIntegrityError(RuntimeError):
    """Split leakage, checksum mismatch, missing dataset, unit problems: the campaign must not continue silently."""


class NonFiniteError(RuntimeError):
    """Loss or gradients stayed non-finite past the allowed number of skipped steps."""


def register_worker_launch() -> None:
    """Durably register a scheduler child before it can initialize a model or claim a GPU."""
    receipt, token = os.environ.get('V4_LAUNCH_RECEIPT'), os.environ.get('V4_LAUNCH_TOKEN')
    if not receipt and not token:
        return  # direct, explicitly invoked diagnostic run
    if not receipt or not token:
        raise DataIntegrityError('incomplete scheduler launch identity')
    from .lifecycle import linux_identity
    pid = os.getpid()
    identity = linux_identity(pid)
    if identity is None or os.getpgrp() != pid:
        raise DataIntegrityError('cannot establish Linux process/session identity for scheduler worker')
    write_json(Path(receipt), {'token': token, 'identity': identity, 'pgid': os.getpgrp(), 'registered': now()})
