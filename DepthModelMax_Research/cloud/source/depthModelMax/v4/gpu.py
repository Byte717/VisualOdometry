"""Fail-closed GPU discovery and exclusive V4 worker locks.

GPU observations are read-only. A V4 lock coordinates workers sharing this runs directory; it cannot reserve a GPU
against software that does not use the same lock. Workers therefore recheck the device after acquiring their lock.
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, Iterable, Optional, Tuple

from .common import EXIT_GPU_BUSY, FileLock, Paths, norm_uuid


class GpuBusy(RuntimeError):
    exit_code = EXIT_GPU_BUSY


def assigned_index() -> Optional[int]:
    raw = os.environ.get('MAX_GPU_IDS', '')
    return int(raw.split(',')[0]) if raw.strip() else None


def snapshot(indices: Iterable[int], own_pids: Iterable[int] = (), owned_devices: Iterable[int] = (),
             max_idle_mib: float = 1500.0) -> Dict[int, Dict[str, Any]]:
    """Observe configured GPUs; failed, malformed or incomplete NVIDIA queries make every device unavailable."""
    indices, own_pids, owned_devices = tuple(indices), set(own_pids), set(owned_devices)
    try:
        def query(fields: str, group: str) -> str:
            return subprocess.run(['nvidia-smi', f'--query-{group}={fields}', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True, timeout=5, check=True).stdout

        inventory = {}
        uuid_to_index = {}
        for line in query('index,uuid,name,memory.used,memory.total,utilization.gpu', 'gpu').strip().splitlines():
            row = [x.strip() for x in line.split(',')]
            if len(row) != 6 or not row[0].isdigit() or not norm_uuid(row[1]):
                raise ValueError('malformed GPU inventory')
            idx, uid = int(row[0]), norm_uuid(row[1])
            if idx in inventory or uid in uuid_to_index:
                raise ValueError('duplicate GPU identity')
            used, total, util = float(row[3]), float(row[4]), float(row[5])
            if not (0 <= used <= total and total > 0 and 0 <= util <= 100):
                raise ValueError('invalid GPU telemetry')
            inventory[idx] = {'gpu': idx, 'uuid': uid, 'name': row[2], 'mem_used_mib': used,
                              'mem_total_mib': total, 'util': util, 'processes': []}
            uuid_to_index[uid] = idx
        if not set(indices).issubset(inventory):
            raise ValueError('configured GPU is missing from NVIDIA inventory')
        apps = query('gpu_uuid,pid,used_memory', 'compute-apps').strip()
        for line in apps.splitlines():
            if line.strip() == 'No running processes found':
                continue
            row = [x.strip() for x in line.split(',')]
            if len(row) != 3 or not row[1].isdigit() or norm_uuid(row[0]) not in uuid_to_index:
                raise ValueError('malformed or unassociated GPU compute process')
            idx, pid = uuid_to_index[norm_uuid(row[0])], int(row[1])
            inventory[idx]['processes'].append({'pid': pid, 'mib': row[2], 'own': pid in own_pids})
        result = {}
        for idx in indices:
            row = inventory[idx]
            foreign = [p for p in row['processes'] if not p['own']]
            own = any(p['own'] for p in row['processes'])
            if foreign:
                row.update(status='busy', reason='foreign compute process(es): ' + ', '.join(str(p['pid']) for p in foreign))
            elif idx not in owned_devices and not own and row['mem_used_mib'] > max_idle_mib:
                row.update(status='busy', reason=f'unattributed GPU memory: {row["mem_used_mib"]:.0f} MiB')
            else:
                row.update(status='free', reason='no foreign compute process detected')
            result[idx] = row
        return result
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as error:
        return {idx: {'gpu': idx, 'status': 'unknown', 'reason': f'GPU observation failed: {type(error).__name__}: {error}'}
                for idx in indices}


def record_observation(gpu: Dict[str, Any], status: str, reason: str, sample: Dict[str, Any], now_ts: float,
                       max_gap_s: float = 40.0) -> None:
    """Persist sampled availability and utilization, keeping long gaps explicitly unknown."""
    previous = gpu.get('observation') or {}
    stats = gpu.setdefault('availability_seconds', {'free': 0.0, 'busy': 0.0, 'assigned': 0.0, 'unknown': 0.0})
    if previous.get('time') is not None:
        elapsed = max(0.0, now_ts - previous['time'])
        observed = min(elapsed, max_gap_s)
        prior = previous.get('status') if previous.get('status') in stats else 'unknown'
        stats[prior] += observed
        stats['unknown'] += elapsed - observed
        if prior == 'assigned' and isinstance(previous.get('util'), (int, float)):
            gpu['util_sample_seconds'] = gpu.get('util_sample_seconds', 0.0) + observed
            gpu['estimated_active_seconds'] = gpu.get('estimated_active_seconds', 0.0) + observed * previous['util'] / 100.0
    observation = {'time': now_ts, 'status': status, 'reason': reason, 'util': sample.get('util'),
                   'mem_used_mib': sample.get('mem_used_mib'), 'mem_total_mib': sample.get('mem_total_mib'),
                   'name': sample.get('name')}
    if (previous.get('status'), previous.get('reason')) != (status, reason):
        gpu.setdefault('availability_changes', []).append({'time': now_ts, 'status': status, 'reason': reason})
    gpu['observation'] = observation


def acquire(P: Paths, min_foreign_mib: float = 1500.0) -> Tuple[Optional[FileLock], Dict[str, Any]]:
    """Lock and recheck the assigned device before a worker initializes CUDA."""
    idx = assigned_index()
    if idx is None:
        return None, {'gpu': None, 'note': 'no GPU assigned (MAX_GPU_IDS unset)'}
    lock = FileLock(P.gpu_lock(idx))
    if not lock.acquire():
        raise GpuBusy(f'GPU {idx} is owned by another V4 job (lock {P.gpu_lock(idx)})')
    try:
        row = snapshot([idx], own_pids=[os.getpid()], max_idle_mib=min_foreign_mib)[idx]
        if row['status'] != 'free':
            raise GpuBusy(f'GPU {idx} unavailable: {row["reason"]}')
        expected = norm_uuid(os.environ.get('MAX_GPU_UUIDS', ''))
        if expected and row['uuid'] != expected:
            raise GpuBusy(f'GPU {idx} has UUID {row["uuid"]}, the scheduler assigned {expected}: device order changed')
        return lock, {'gpu': idx, 'uuid': row['uuid'], 'name': row['name']}
    except BaseException:
        lock.release()
        raise
