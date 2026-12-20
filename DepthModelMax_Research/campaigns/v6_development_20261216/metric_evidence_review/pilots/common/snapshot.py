"""Identify the exact source used by an experiment WITHOUT modifying the primary session's working tree (no checkout, no stash, no commit, no `git status`/`git diff`
that could refresh the index; only `git rev-parse` and `git ls-tree`, which read objects).

identity = {commit, tree_digest over (relative path, SHA-256 of the working-file bytes) of every .py file under the watched roots, per-file status relative to HEAD
(clean / modified / untracked, computed by comparing git blob hashes), dirty flag, pilots code digest}. `archive()` writes a tar.gz of the watched working files into the
run directory, so a run can be reproduced even if the working tree later changes. The V6 tree is read only.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

WATCH = ('depthModelMax/v5', 'depthModelMax/v6')


def _git(root, *args):
    r = subprocess.run(['git', '--no-optional-locks', '-C', str(root), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def blob_sha1(data: bytes):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def identify(repo_root, watch=WATCH):
    root = Path(repo_root)
    files = sorted(p for w in watch if (root / w).exists() for p in (root / w).rglob('*.py') if '__pycache__' not in p.parts)
    commit = _git(root, 'rev-parse', 'HEAD')
    tree = {}
    if commit:
        out = _git(root, 'ls-tree', '-r', '--full-tree', 'HEAD', *watch) or ''
        for line in out.splitlines():
            meta, path = line.split('\t', 1)
            tree[path] = meta.split()[2]
    entries, modified, untracked = [], [], []
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        data = p.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        h.update(rel.encode() + b'\0' + sha.encode() + b'\n')
        entries.append((rel, sha))
        if commit:
            if rel not in tree:
                untracked.append(rel)
            elif tree[rel] != blob_sha1(data):
                modified.append(rel)
    from . import records
    return {'repo_root': str(root), 'commit': commit, 'tree_digest': h.hexdigest(), 'n_files': len(files), 'modified_vs_head': modified, 'untracked': untracked,
            'dirty': bool(modified or untracked) if commit else None, 'pilots_code_digest': records.code_digest(), 'files': dict(entries)}


def short(identity):
    return {k: identity[k] for k in ('commit', 'tree_digest', 'n_files', 'modified_vs_head', 'untracked', 'dirty', 'pilots_code_digest')}


def archive(identity, dest):
    root = Path(identity['repo_root'])
    tmp = Path(str(dest) + '.tmp')
    with tarfile.open(tmp, 'w:gz') as tf:
        for rel in identity['files']:
            tf.add(root / rel, arcname=rel)
        blob = json.dumps(short(identity), indent=1).encode()
        ti = tarfile.TarInfo('SNAPSHOT_IDENTITY.json')
        ti.size = len(blob)
        tf.addfile(ti, io.BytesIO(blob))
    tmp.replace(dest)
    return dest
