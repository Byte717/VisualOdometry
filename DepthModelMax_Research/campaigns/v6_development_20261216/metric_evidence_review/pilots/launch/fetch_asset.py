"""Capped, checksummed, retrying asset fetch for the pilots (NOT RUN until authorised; never while another V6 compute job is active).

- refuses without a valid AUTHORIZATION.json grant of the stated action and a passing preflight (see preflight.py);
- EVERY attempt (success, network failure, byte-cap abort, checksum mismatch, abandoned partial file) is logged to runs/download_attempts.jsonl with the bytes actually received,
  and `accounting.remaining_bytes()` (shared ledger read-only + all unmerged pilot-side bytes) is re-checked before each attempt, so retries cannot overrun the budget;
- streams to `<dest>.part`, aborts when the byte cap (expected size x 1.02) would be exceeded, verifies SHA-256 when known, renames atomically;
- never writes the shared download ledger: it appends a PROPOSED ledger entry to runs/ledger_proposals.jsonl for the owner/primary session to merge;
- an existing complete destination whose size (and SHA-256 when known) matches is reused: no re-download.
Partial files are discarded and fully accounted (HTTP range resumption is deliberately not implemented). `file://` URLs are accepted so the logic is unit-testable offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import accounting as AC, preflight as PF


def _complete(dest, expected_bytes, sha256):
    if not dest.exists() or dest.stat().st_size != expected_bytes:
        return False
    if sha256:
        h = hashlib.sha256()
        with open(dest, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        return h.hexdigest() == sha256
    return True


def fetch(url, dest, expected_bytes, sha256=None, action=None, purpose='', license='', slack=1.02, check=True, retries=2, backoff=0.0):
    dest = Path(dest)
    if _complete(dest, expected_bytes, sha256):
        return {'bytes': 0, 'sha256': sha256, 'reused': True}
    if check:
        ok, rep = PF.preflight([action], planned_download_bytes=int(expected_bytes))
        if not ok:
            raise PermissionError('preflight failed: ' + json.dumps({k: v for k, v in rep['checks'].items() if not v}))
    cap = int(expected_bytes * slack)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    if part.exists():                                                    # leftover from a crash: account for it, then discard
        AC.log_attempt(url=url, dest=str(dest), status='abandoned_partial', bytes=part.stat().st_size, retry_index=0, expected_bytes=int(expected_bytes))
        part.unlink()
    last = None
    for k in range(retries + 1):
        if AC.remaining_bytes() < expected_bytes:
            raise RuntimeError(f'download budget would be exceeded before attempt {k} (remaining {AC.remaining_bytes()} < {expected_bytes})')
        h, n, status, err = hashlib.sha256(), 0, 'ok', None
        try:
            with urllib.request.urlopen(url) as r, open(part, 'wb') as f:
                for chunk in iter(lambda: r.read(1 << 20), b''):
                    n += len(chunk)
                    if n > cap:
                        status, err = 'capped', f'byte cap exceeded ({n} > {cap})'
                        break
                    h.update(chunk)
                    f.write(chunk)
        except (urllib.error.URLError, OSError, ConnectionError) as e:
            status, err = 'network_error', f'{type(e).__name__}: {e}'
        got = h.hexdigest()
        if status == 'ok' and n != expected_bytes:
            status, err = 'size_mismatch', f'{n} != {expected_bytes}'
        if status == 'ok' and sha256 and got != sha256:
            status, err = 'sha256_mismatch', f'{got} != {sha256}'
        AC.log_attempt(url=url, dest=str(dest), status=status, bytes=n, retry_index=k, expected_bytes=int(expected_bytes), error=err)
        if status == 'ok':
            os.replace(part, dest)
            wasted = sum(a['bytes'] for a in AC.read_jsonl(AC.attempts_file()) if a['dest'] == str(dest) and a['status'] != 'ok')
            AC.proposals_file().parent.mkdir(parents=True, exist_ok=True)
            with open(AC.proposals_file(), 'a') as fh:
                fh.write(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'kind': 'download', 'source': url, 'dest': str(dest), 'actual_bytes': n, 'expected_bytes': int(expected_bytes),
                                     'sha256': got, 'purpose': purpose, 'license': license, 'wasted_bytes_failed_attempts': wasted, 'cleanup': 'pilot scratch; remove at closeout'}) + '\n')
            return {'bytes': n, 'sha256': got, 'attempts': k + 1}
        part.unlink(missing_ok=True)
        last = f'{status}: {err}'
        if status == 'capped':
            break                                                         # a cap abort is a protocol violation, not a transient error: do not retry
        if backoff:
            time.sleep(backoff * (k + 1))
    raise RuntimeError(f'download failed after {k + 1} attempt(s): {last}')
