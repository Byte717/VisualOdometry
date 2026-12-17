"""V6 campaign bookkeeping: results.csv, events.jsonl, the download ledger with an enforced byte budget, atomic JSON writes.

Not model code. All paths are anchored to the v6 campaign directory and its scratch root.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESEARCH = REPO / 'DepthModelMax_Research'
NAME = 'v6_development_20261216'
CAMPAIGN = RESEARCH / 'campaigns' / NAME
SCRATCH = RESEARCH / '.scratch' / NAME
V5_CAMPAIGN = RESEARCH / 'campaigns' / 'v5_macos_20261216'
V5_SCRATCH = RESEARCH / '.scratch' / 'v5_macos_20261216'
LIMIT_BYTES = 30_000_000_000
CARRIED_OVER = 2_437_784_663
RESULT_FIELDS = ['id', 'timestamp', 'experiment', 'model', 'domain', 'protocol', 'camera', 'device', 'metric', 'value',
                 'n_images', 'status', 'note']


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def event(kind, **kw):
    with open(CAMPAIGN / 'events.jsonl', 'a') as f:
        f.write(json.dumps({'t': now(), 'kind': kind, **kw}, default=str) + '\n')


def add_results(rows):
    path = CAMPAIGN / 'results.csv'
    new = not path.exists() or path.stat().st_size == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, RESULT_FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({'timestamp': now(), **r})


def ledger():
    return json.loads((CAMPAIGN / 'download_ledger.json').read_text())


def downloaded_total():
    led = ledger()
    return led['carried_over_bytes'] + sum(e.get('actual_bytes', 0) for e in led['entries'] if e.get('kind') == 'download')


def ledger_add(entry):
    led = ledger()
    led['entries'].append({'t': now(), **entry})
    led['downloaded_bytes_total'] = led['carried_over_bytes'] + sum(
        e.get('actual_bytes', 0) for e in led['entries'] if e.get('kind') == 'download')
    led['remaining_bytes'] = led['limit_bytes'] - led['downloaded_bytes_total']
    save_json(CAMPAIGN / 'download_ledger.json', led)


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, expected_bytes, purpose, license, sha256=None, headers=None, slack=1.02):
    """Byte-limited download. Refuses to start if expected_bytes would exceed the remaining cumulative budget, aborts
    mid-stream above expected_bytes*slack, verifies SHA-256 when given, records the ledger entry. Returns the entry."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit = int(expected_bytes * slack)
    if downloaded_total() + limit > LIMIT_BYTES:
        raise RuntimeError(f'download budget: {downloaded_total()} + {limit} > {LIMIT_BYTES}')
    if dest.exists() and dest.stat().st_size == expected_bytes:
        return None
    h, got, t0 = hashlib.sha256(), 0, time.time()
    req = urllib.request.Request(url, headers=headers or {})
    tmp = dest.with_suffix(dest.suffix + '.part')
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            got += len(b)
            if got > limit:
                f.close()
                tmp.unlink()
                ledger_add({'kind': 'download', 'what': dest.name, 'source': url, 'actual_bytes': got, 'status': 'aborted_over_limit'})
                raise RuntimeError(f'{url}: exceeded byte limit {limit}')
            h.update(b)
            f.write(b)
    ok = sha256 is None or h.hexdigest() == sha256
    os.replace(tmp, dest)
    entry = {'kind': 'download', 'what': dest.name, 'source': url, 'expected_bytes': expected_bytes, 'limit_bytes': limit,
             'actual_bytes': got, 'sha256': h.hexdigest(), 'sha256_expected': sha256, 'sha256_ok': ok, 'dest': str(dest),
             'purpose': purpose, 'license': license, 'seconds': round(time.time() - t0, 1), 'cleanup': 'pending'}
    ledger_add(entry)
    event('download', what=dest.name, bytes=got, ok=ok)
    if not ok:
        raise RuntimeError(f'{url}: checksum mismatch')
    return entry


def hf_fetch(repo, filename, dest, purpose, license, revision='main', kind='models'):
    """Download one file of a Hugging Face repo with the size and LFS SHA-256 taken from the Hub API."""
    api = f'https://huggingface.co/api/{kind}/{repo}?blobs=true'
    info = json.load(urllib.request.urlopen(api, timeout=60))
    sib = {s['rfilename']: s for s in info['siblings']}[filename]
    size = sib['size']
    sha = (sib.get('lfs') or {}).get('sha256')
    url = f'https://huggingface.co/{"datasets/" if kind == "datasets" else ""}{repo}/resolve/{revision}/{filename}'
    return fetch(url, dest, size, purpose, license, sha256=sha)
