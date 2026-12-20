"""Fail-closed filesystem reserve checks for large V4 writes."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Tuple

GIB = 2 ** 30
DEFAULT_RESERVE = 10 * GIB


def require_space(path: Path, additional_bytes: int, reserve_bytes: int = DEFAULT_RESERVE) -> None:
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    free = shutil.disk_usage(target).free
    needed = max(0, int(additional_bytes)) + max(0, int(reserve_bytes))
    if free < needed:
        raise OSError(errno.ENOSPC, f'{target}: {free} bytes free; {needed} bytes required including reserve')


def checkpoint_bytes(jobs: Path) -> int:
    return sum(p.stat().st_size for p in Path(jobs).glob('*/ckpt/*') if p.is_file()) if Path(jobs).exists() else 0


def check_campaign_budget(runs: Path, jobs: Path, teacher_cache: Path, checkpoint_limit_gib: float,
                          teacher_limit_gib: float) -> None:
    """Recheck reserve and existing campaign storage while workers are running."""
    require_space(runs, 0)
    if checkpoint_bytes(jobs) > checkpoint_limit_gib * GIB:
        raise OSError(errno.ENOSPC, 'checkpoint storage cap exceeded')
    teacher_bytes = sum(p.stat().st_size for p in Path(teacher_cache).rglob('*') if p.is_file()) if Path(teacher_cache).exists() else 0
    if teacher_bytes > teacher_limit_gib * GIB:
        raise OSError(errno.ENOSPC, 'teacher-cache storage cap exceeded')


class CheckpointIdentityError(ValueError):
    """A readable, checksummed checkpoint belongs to another run; never fall back across identities."""


def load_verified(path: Path, load: Callable[[Path], Any], validate: Callable[[Any], None]) -> Tuple[Any, Path]:
    errors = []
    for candidate in (Path(path), Path(path).with_name(Path(path).name + '.prev')):
        try:
            recorded = candidate.with_name(candidate.name + '.sha256').read_text().strip()
            digest = hashlib.sha256()
            with candidate.open('rb') as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if len(recorded) != 64 or digest.hexdigest() != recorded:
                raise ValueError('checksum missing or mismatched')
            blob = load(candidate)
            validate(blob)
            return blob, candidate
        except CheckpointIdentityError:
            raise
        except Exception as error:
            errors.append(f'{candidate.name}: {error}')
    raise ValueError('no verified checkpoint available: ' + '; '.join(errors))


@contextmanager
def checkpoint_reservation(jobs: Path, estimated_bytes: int, limit_bytes: int):
    """Serialize capacity checks and writes across workers on the same campaign filesystem."""
    jobs = Path(jobs)
    lock = jobs.parent / 'locks' / 'checkpoint-capacity.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+b') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if checkpoint_bytes(jobs) + estimated_bytes > limit_bytes:
            raise OSError(errno.ENOSPC, 'checkpoint storage cap would be exceeded')
        require_space(jobs, estimated_bytes)
        yield
