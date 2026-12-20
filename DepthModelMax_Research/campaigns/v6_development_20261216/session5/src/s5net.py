"""Session-5 network access with byte accounting. Every byte received (including S3 listings, HEAD excluded) is added to session5/manifests/s5_downloads.jsonl and the campaign
ledger (download_ledger.json, entries tagged session='S5'). Hard caps: session total 4,000,000,000 B; campaign cumulative 30,000,000,000 B."""
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from depthModelMax.v6 import campaign as C

S5 = C.CAMPAIGN / 'session5'
SESSION_CAP = 4_000_000_000
E0_EXTRA_CAP = 2_000_000_000          # owner authorisation for the E0 extension (ARKitScenes frames + poses), tracked separately via entries tagged phase='E0'
S5_BASELINE = 17_281_869_330          # cumulative before session 5 (owner statement, equals ledger downloaded_bytes_total at session start)
LOG = S5 / 'manifests' / 's5_downloads.jsonl'


def total_bytes(led=None):
    """Cumulative downloaded bytes as the campaign defines them: carried-over + downloads + counted failed transfers (campaign.downloaded_total omits the latter)."""
    led = led or C.ledger()
    return led['carried_over_bytes'] + sum(e.get('actual_bytes', 0) for e in led['entries'] if e.get('kind') in ('download', 'failed_transfers'))


def ledger_add(entry):
    led = C.ledger()
    led['entries'].append({'t': C.now(), **entry})
    led['downloaded_bytes_total'] = total_bytes(led)
    led['remaining_bytes'] = led['limit_bytes'] - led['downloaded_bytes_total']
    C.save_json(C.CAMPAIGN / 'download_ledger.json', led)


def session_bytes():
    return total_bytes() - S5_BASELINE


def _record(entry):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(json.dumps({'t': C.now(), **entry}) + '\n')
    ledger_add({'kind': 'download', 'session': 'S5', **entry})


PENDING = [0]


def e0_bytes(led=None):
    led = led or C.ledger()
    return sum(e.get('actual_bytes', 0) for e in led['entries'] if e.get('phase') == 'E0' and e.get('kind') in ('download', 'failed_transfers'))


def _check(extra, phase=None):
    if phase == 'E0':
        if e0_bytes() + PENDING[0] + extra > E0_EXTRA_CAP:
            raise RuntimeError(f'E0 cap: {e0_bytes()} + {extra} > {E0_EXTRA_CAP}')
        if total_bytes() + PENDING[0] + extra > C.LIMIT_BYTES:
            raise RuntimeError('campaign cap')
        return
    if session_bytes() + PENDING[0] + extra > SESSION_CAP:
        raise RuntimeError(f'session-5 cap: {session_bytes()} + {extra} > {SESSION_CAP}')
    if total_bytes() + extra > C.LIMIT_BYTES:
        raise RuntimeError('campaign cap')


def get_bytes(url, what, purpose, license, expected=None, retries=4, batch=None, phase=None):
    """Small GET (metadata/listing/image). `expected` (bytes) guards the cap before the request. Returns bytes. If `batch` (a list) is given the ledger entry is deferred
    (appended to batch) so that thousands of tiny files produce one ledger line via flush_batch."""
    _check(expected or 5_000_000, phase)
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                b = r.read()
            break
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(1 + k)
    e = {'what': what, 'source': url, 'actual_bytes': len(b), 'purpose': purpose, 'license': license, 'sha256': hashlib.sha256(b).hexdigest()}
    if phase:
        e['phase'] = phase
    if batch is None:
        _record(e)
    else:
        PENDING[0] += len(b)
        batch.append(e)
    return b


def flush_batch(batch, what, purpose, license, phase=None):
    if not batch:
        return
    tot = sum(e['actual_bytes'] for e in batch)
    PENDING[0] = max(0, PENDING[0] - tot)
    with open(LOG, 'a') as f:
        for e in batch:
            f.write(json.dumps({'t': C.now(), **e}) + '\n')
    ledger_add({'kind': 'download', 'session': 'S5', **({'phase': phase} if phase else {}), 'what': what, 'n_files': len(batch), 'actual_bytes': tot, 'purpose': purpose, 'license': license,
                  'source': batch[0]['source'].rsplit('/', 1)[0] + '/ (and siblings; per-file list in session5/manifests/s5_downloads.jsonl)', 'cleanup': 'pending'})
    batch.clear()


def get_file(url, dest, expected_bytes, purpose, license, slack=1.01):
    """Large file download with a hard byte limit; ledger entry with SHA-256. Skips if the destination already has the expected size."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        return None
    limit = int(expected_bytes * slack)
    _check(limit)
    h, got, t0 = hashlib.sha256(), 0, time.time()
    tmp = dest.with_suffix(dest.suffix + '.part')
    with urllib.request.urlopen(urllib.request.Request(url), timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            got += len(b)
            if got > limit:
                f.close(); tmp.unlink()
                _record({'what': dest.name, 'source': url, 'actual_bytes': got, 'status': 'aborted_over_limit', 'purpose': purpose, 'license': license})
                raise RuntimeError('over byte limit')
            h.update(b); f.write(b)
    os.replace(tmp, dest)
    e = {'what': dest.name, 'source': url, 'expected_bytes': expected_bytes, 'actual_bytes': got, 'sha256': h.hexdigest(), 'dest': str(dest), 'purpose': purpose, 'license': license,
         'seconds': round(time.time() - t0, 1), 'cleanup': 'pending'}
    _record(e)
    return e
