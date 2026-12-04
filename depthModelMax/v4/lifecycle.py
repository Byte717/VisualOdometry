"""Process identity and conservative launch reconciliation (standard library only)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional


def linux_identity(pid: int) -> Optional[Dict[str, Any]]:
    """PID plus Linux boot ID and /proc start time; avoids accepting a reused PID."""
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text()
        tail = stat[stat.rfind(')') + 2:].split()
        if tail[0] == 'Z':
            return None
        return {'pid': pid, 'start_ticks': int(tail[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, ValueError, IndexError):
        return None


def group_alive(pgid: int) -> bool:
    """Use the kernel's group-existence check, including inaccessible or zombie-only groups."""
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def reconcile_launch(job: Dict[str, Any], receipt: Optional[Dict[str, Any]],
                     current: Optional[Dict[str, Any]], group_exists: bool, now_ts: float,
                     grace_s: float = 120.0) -> str:
    """alive | exited | waiting | uncertain. Uncertainty never authorizes a retry or signal."""
    if not receipt:
        return 'waiting' if now_ts - job.get('started_ts', now_ts) < grace_s else 'uncertain'
    identity = receipt.get('identity')
    if receipt.get('token') != job.get('launch_token') or not identity:
        return 'uncertain'
    if job.get('pid') is not None and job['pid'] != identity.get('pid'):
        return 'uncertain'
    if current == identity:
        return 'alive'
    if current is not None:  # PID reused; never signal it based on the old receipt.
        return 'uncertain'
    # Once the leader's identity is unavailable, a surviving group cannot safely be attributed to it:
    # it could be a recycled ID or an inaccessible foreign process.
    return 'uncertain' if group_exists else 'exited'
