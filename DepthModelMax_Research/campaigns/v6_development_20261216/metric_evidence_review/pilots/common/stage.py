"""Stage checkpointing: canonical stage directories, a state file, input digests, atomic writes, resume semantics.

  begin(stage_id, inputs)  -> StageHandle
     * state 'complete' and identical inputs  -> handle.skip is True (nothing is recomputed; callers return immediately)
     * state 'complete' but INPUTS CHANGED     -> StageInputsChanged unless force=True (a downstream stage never silently mixes outputs of different upstream runs)
     * state 'running' / 'failed' / interrupted -> resume: per-item outputs already on disk are kept; the resume is appended to resumes.jsonl with the source snapshot id
  handle.progress(n_done, n_total), handle.finish(), handle.fail(err).
Per-view outputs are written incrementally (fsync'd JSONL, atomic .npz) and skipped on resume, so a crash or a later-stage failure never repeats completed inference.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import records, runtime as RT, snapshot


class StageInputsChanged(RuntimeError):
    pass


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def atomic_savez(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_copy(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _is_path(v):
    """Only Path objects and absolute path strings are file references. (Regression: '' -> Path('') is the CURRENT DIRECTORY, whose listing changes as runs/ fills up, and a family name such as
    'pilots' would have been hashed as a directory.)"""
    return isinstance(v, Path) or (isinstance(v, str) and v.startswith('/'))


DIGEST_SCHEME = 2


def digest_inputs(inputs):
    """SHA-256 over {name: path-or-value}. Files are hashed by content; directories by (relative path, size) of their files; None -> 'absent'; other values by JSON."""
    h = hashlib.sha256()
    for k in sorted(inputs):
        v = inputs[k]
        h.update(k.encode() + b'=')
        if v is None:
            h.update(b'absent')
        elif _is_path(v) and Path(v).is_file():
            h.update(records.sha256_file(v).encode())
        elif _is_path(v) and Path(v).is_dir():
            for p in sorted(Path(v).rglob('*')):
                if p.is_file() and not p.name.endswith('.tmp'):
                    h.update(f'{p.relative_to(v)}:{p.stat().st_size};'.encode())
        else:
            h.update(json.dumps(v, sort_keys=True, default=str).encode())
        h.update(b'\n')
    return h.hexdigest()


class StageHandle:
    def __init__(self, run, state, skip, resumed):
        self.run, self.state, self.skip, self.resumed = run, state, skip, resumed

    @property
    def path(self):
        return self.run.path

    def _write(self, **kw):
        self.state.update(kw)
        self.state['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        atomic_write_text(self.run.path / 'stage_state.json', json.dumps(self.state, indent=1, default=str))

    def progress(self, n_done, n_total):
        self._write(n_done=int(n_done), n_total=int(n_total))

    def finish(self, **extra):
        self._write(status='complete', finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **extra)

    def fail(self, err):
        self._write(status='failed', error=str(err)[:500])


def begin(stage_id, inputs=None, force=False, config=None, root=None):
    run = records.RunDir(stage_id, root=root)
    inputs = inputs or {}
    dig = digest_inputs(inputs)
    sp = run.path / 'stage_state.json'
    state, resumed = None, False
    if sp.exists():
        state = json.loads(sp.read_text())
        if 'digest_scheme' not in state and state.get('inputs_digest') != dig and not force:
            old = state['inputs_digest']                              # stage created before the digest fix (this session, same operator, same inputs): migrate ONCE, and say so
            state.update(inputs_digest=dig, digest_scheme=DIGEST_SCHEME, digest_migrated_from=old)
            atomic_write_text(sp, json.dumps(state, indent=1, default=str))
            with open(run.path / 'resumes.jsonl', 'a') as fh:
                fh.write(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'event': 'digest_scheme_migrated', 'from': old, 'to': dig}) + '\n')
        if state.get('inputs_digest') != dig:
            if not force:
                raise StageInputsChanged(f'{stage_id}: inputs changed since this stage started (use a new stage id or force=True)')
            state = None
        elif state.get('status') == 'complete':
            return StageHandle(run, state, True, False)
        else:
            resumed = True
    run.write_config(**(config or {}), stage=stage_id, inputs={k: str(v) for k, v in inputs.items()})
    arch = run.path / 'source_snapshot.tar.gz'
    if not arch.exists():                                              # reproducible copy of the exact source this stage ran with (the working tree itself is never touched)
        snapshot.archive(run.identity, arch)
    h = StageHandle(run, state or {'stage': stage_id, 'status': 'running', 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'inputs_digest': dig, 'digest_scheme': DIGEST_SCHEME, 'n_resumes': 0}, False, resumed)
    if resumed:
        h.state['n_resumes'] = h.state.get('n_resumes', 0) + 1
    h._write(status='running', inputs_digest=dig)
    return h


class StageAbort(BaseException):
    """Systematic failure (model/weights cannot be loaded, or every recent view failed): NOT a per-view failure. Derives from BaseException so the per-view `except Exception` handlers cannot
    swallow it and mark the stage complete; the stage ends `failed` and the launcher stops."""


class FailureBreaker:
    """Raises StageAbort after `limit` consecutive per-view failures (a broken model fails every view; it must not produce a 'complete' stage full of failure records)."""

    def __init__(self, limit=8):
        self.limit, self.run = limit, 0

    def ok(self):
        self.run = 0

    def fail(self, reason):
        self.run += 1
        if self.run >= self.limit:
            raise StageAbort(f'{self.run} consecutive per-view failures; last: {reason}')


def guarded(load, what):
    try:
        return load()
    except Exception as e:
        raise StageAbort(f'{what} could not be loaded/initialised: {type(e).__name__}: {e}') from e
