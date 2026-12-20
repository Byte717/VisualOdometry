"""Incremental, resumable JSONL records (one line per view) and run bookkeeping. Writes only under pilots/runs/<run_id>/.

Failures are recorded as lines with `failed: true` and a reason (never dropped). Each run stores config.json including the thresholds SHA-256, the code digest of the
pilot sources, library versions, device, and any fallback/deviation flags.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from . import runtime as RT

PILOTS = RT.PILOTS


def __getattr__(name):
    if name == 'RUNS':
        return RT.runs_dir()
    raise AttributeError(name)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def code_digest():
    """SHA-256 over all pilot source files (sorted), so a run is tied to the exact pilot code it used."""
    h = hashlib.sha256()
    for p in sorted(PILOTS.rglob('*.py')):
        if 'runs' in p.relative_to(PILOTS).parts or '__pycache__' in p.parts:
            continue
        h.update(str(p.relative_to(PILOTS)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class RunDir:
    def __init__(self, run_id, root=None):
        self.root = Path(root) if root else RT.runs_dir()
        self.path = self.root / run_id
        self.path.mkdir(parents=True, exist_ok=True)

    def write_config(self, **cfg):
        """First call writes config.json (with the source snapshot identity and code digest). Later calls (a resume) never overwrite it: they append to resumes.jsonl,
        recording the snapshot identity again and whether the source changed since the run started."""
        from . import snapshot, runtime as RT
        ident = self.identity = snapshot.identify(RT.repo_root())
        base = {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'python': sys.version.split()[0], 'platform': platform.platform(), 'code_digest': code_digest(),
                'thresholds_sha256': sha256_file(PILOTS / 'thresholds.json'), 'source_snapshot': snapshot.short(ident)}
        cfgp = self.path / 'config.json'
        if cfgp.exists():
            first = json.loads(cfgp.read_text())['source_snapshot']
            with open(self.path / 'resumes.jsonl', 'a') as f:
                f.write(json.dumps({**base, 'source_changed_since_start': first['tree_digest'] != ident['tree_digest'] or first['pilots_code_digest'] != base['source_snapshot']['pilots_code_digest']}) + '\n')
            return
        tmp = self.path / 'config.json.tmp'
        tmp.write_text(json.dumps({**base, **cfg}, indent=1, default=str))
        os.replace(tmp, cfgp)

    def jsonl(self, name):
        return JsonlWriter(self.path / name)


class JsonlWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    self.done.add(json.loads(line)['view_id'])
                except Exception:
                    pass
        self._f = open(self.path, 'a')

    def write(self, rec):
        self._f.write(json.dumps(rec, default=_jsonable) + '\n')
        self._f.flush()
        os.fsync(self._f.fileno())
        self.done.add(rec['view_id'])

    def close(self):
        self._f.close()


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    raise TypeError(type(o))


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def read_latest(path):
    """Per-view latest record (a retried view appears twice in an incremental JSONL; the last line wins)."""
    out = {}
    for r in read_jsonl(path):
        out[r['view_id']] = r
    return list(out.values())
