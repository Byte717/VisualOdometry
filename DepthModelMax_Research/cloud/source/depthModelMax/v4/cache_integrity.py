"""Dependency-free identities and coverage checks for V4 teacher caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

SCHEMA = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity_digest(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dataset_files_identity(path: Path) -> Dict[str, str]:
    """Hash actual contents, not paths, sizes, mtimes, or unverified COMPLETE markers."""
    path = Path(path)
    return {name: sha256_file(path / name) for name in ('meta.json', 'manifest.jsonl', 'rgb.npy', 'depth.npy')}


def require_identity(actual: Any, expected: Mapping[str, Any]) -> None:
    if not isinstance(actual, dict) or actual != dict(expected):
        raise ValueError('teacher cache identity differs from the requested teacher, data, split, or preprocessing')


def require_exact_coverage(expected: Mapping[str, Iterable[int]], actual: Mapping[str, Iterable[int]]) -> None:
    if set(expected) != set(actual):
        raise ValueError(f'teacher dataset coverage differs: expected {sorted(expected)}, got {sorted(actual)}')
    for name, values in expected.items():
        want, got = list(values), list(actual[name])
        if len(set(want)) != len(want):
            raise ValueError(f'{name}: duplicate rows in declared subset')
        if len(set(got)) != len(got):
            raise ValueError(f'{name}: duplicate cached rows')
        if set(want) != set(got) or len(want) != len(got):
            raise ValueError(f'{name}: teacher cache does not cover the declared training subset')


def reject_same_cache_overlap(train_path: Path, rows: Iterable[int], dev_path: Path, dev_rows: Iterable[int]) -> None:
    if Path(train_path).resolve() == Path(dev_path).resolve() and set(map(int, rows)) & set(map(int, dev_rows)):
        raise ValueError('teacher-cache rows overlap development rows in the same dataset cache')
