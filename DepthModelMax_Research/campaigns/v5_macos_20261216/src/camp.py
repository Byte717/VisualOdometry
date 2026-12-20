"""Campaign bookkeeping and shared setup (results.csv, events.jsonl, ledger, paths). Not part of the model code."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
RESEARCH = CAMPAIGN.parents[1]
REPO = RESEARCH.parent
SCRATCH = RESEARCH / '.scratch' / 'v5_macos_20261216'
EXPORTS = RESEARCH / 'models' / 'v5_continuation' / 'exports'
RESULT_FIELDS = ['id', 'timestamp', 'experiment', 'model', 'domain', 'protocol', 'camera', 'device', 'metric', 'value',
                 'n_images', 'status', 'note']

MODELS = {
    'A.vitl': ('export', EXPORTS / 'A.vitl'),
    'A.vitb': ('pretrained', RESEARCH / 'models' / 'v4_a1' / 'pretrained' / 'model.pt'),
    'V4-A1': ('export', RESEARCH / 'models' / 'v4_a1' / 'export'),
    'vitl.scale.s1': ('export', EXPORTS / 'vitl.scale.s1'),
    'vitl.decoder.w0411': ('export', EXPORTS / 'vitl.decoder.w0411'),
}


def setup_path():
    for p in (str(REPO),):
        if p not in sys.path:
            sys.path.insert(0, p)
    from depthModelMax.v5 import backend
    backend.add_pinned_moge(CAMPAIGN)
    return backend


def load_model(name, device, tokens='common'):
    backend = setup_path()
    kind, path = MODELS[name]
    if kind == 'pretrained':
        est, digest = backend.load_pretrained_moge(path, device, tokens=1800, name=name)
    else:
        est, digest = backend.load_export(path, device, tokens=tokens)
    return est, digest


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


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


def ledger_add(entry):
    led = ledger()
    led['entries'].append({'t': now(), **entry})
    led['downloaded_bytes_total'] = sum(e.get('actual_bytes', 0) for e in led['entries'] if e.get('kind') == 'download')
    tmp = CAMPAIGN / 'download_ledger.json.tmp'
    tmp.write_text(json.dumps(led, indent=1))
    os.replace(tmp, CAMPAIGN / 'download_ledger.json')


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
