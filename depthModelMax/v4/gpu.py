"""GPU ownership for V4 workers: one exclusive flock per physical GPU, held by the worker process for its lifetime.

The scheduler assigns a GPU by setting ``CUDA_VISIBLE_DEVICES`` / ``MAX_GPU_IDS`` / ``MAX_GPU_UUIDS`` (``common.gpu_env``).
The worker then takes ``runs/_v4/locks/gpu<i>.lock`` non-blocking: a second job on the same GPU fails immediately with
EXIT_GPU_BUSY instead of silently sharing it (the lock is released by the OS when the process dies, so no stale locks).
It also refuses a GPU with foreign compute processes (e.g. a V2/V3 run) holding > ``min_foreign_mib``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from .common import (EXIT_GPU_BUSY, FileLock, Paths, compute_apps, foreign_gpu_use, nvidia_inventory)


class GpuBusy(RuntimeError):
    exit_code = EXIT_GPU_BUSY


def assigned_index() -> Optional[int]:
    raw = os.environ.get('MAX_GPU_IDS', '')
    return int(raw.split(',')[0]) if raw.strip() else None


def acquire(P: Paths, min_foreign_mib: float = 1500.0) -> Tuple[Optional[FileLock], Dict[str, Any]]:
    """Take the lock of the assigned physical GPU. Returns (lock, info); (None, {...}) when no GPU was assigned (CPU run)."""
    idx = assigned_index()
    if idx is None:
        return None, {'gpu': None, 'note': 'no GPU assigned (MAX_GPU_IDS unset)'}
    lock = FileLock(P.gpu_lock(idx))
    if not lock.acquire():
        raise GpuBusy(f'GPU {idx} is owned by another V4 job (lock {P.gpu_lock(idx)})')
    inv = nvidia_inventory()
    expected = os.environ.get('MAX_GPU_UUIDS', '')
    info: Dict[str, Any] = {'gpu': idx, 'uuid': expected or None}
    row = next((g for g in inv if g['index'] == idx), None)
    if row is not None:
        if expected and row['uuid'] != expected.lower().replace('gpu-', ''):
            lock.release()
            raise GpuBusy(f'GPU {idx} has UUID {row["uuid"]}, the scheduler assigned {expected}: device order changed')
        info['name'] = row['name']
    foreign = foreign_gpu_use(inv, compute_apps(), {os.getpid()}, min_foreign_mib).get(idx)
    if foreign:
        lock.release()
        raise GpuBusy(f'GPU {idx} is in use by other processes: {foreign}')
    return lock, info
