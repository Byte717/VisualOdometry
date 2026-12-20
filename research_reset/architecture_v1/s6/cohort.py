"""Freeze development groups before fetching any sample, then use the S4 readers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
import threading

import requests

from research_reset.prep import net
from research_reset.prep.common import Group, MIX_SALT, v6_bucket, v6_locked
from research_reset.prep.arkit import ARKitScenes
from research_reset.prep.av2 import Argoverse2
from research_reset.data.interface import group_bucket
from .assets import HERE, TEMP

RAW = TEMP/'data'
PLAN = HERE/'groups.json'
MANIFEST = HERE/'frames.jsonl'
CAMERAS = ['ring_front_left', 'ring_front_right', 'ring_side_left', 'ring_side_right']


class Meter(requests.Session):
    """Reserve response bytes before reading, including S3 listings, probes and range requests."""
    lock = threading.Lock()
    ledger = RAW/'data_bytes.jsonl'
    used = 0

    def get(self, url, **kw):
        stream = kw.pop('stream', False)
        r = super().get(url, stream=True, **kw)
        with self.lock:
            n = int(r.headers.get('Content-Length', -1))
            if n < 0:
                n = 500_000  # bounded chunked S3 directory metadata
            if n > 50_000_000 or Meter.used+n > 1_980_000_000:
                r.close()
                raise net.BudgetExceeded((n, Meter.used))
            Meter.used += n
            self.ledger.parent.mkdir(exist_ok=True, parents=True)
            with self.ledger.open('a') as f:
                print(json.dumps([r.request.url, r.request.headers.get('Range'), n, r.status_code]), file=f)
        if not stream:
            r._content = r.raw.read(n+1)
            r._content_consumed = True
            r.close()
            if len(r.content) > n:
                raise ValueError('Unexpected oversize response')
        return r


def readers():
    store = net.Store(RAW, 2_000_000_000)
    store.session = Meter()
    store.session.headers.update(net.UA)
    # Meter, not Store, charges transfers so simultaneous requests cannot race.
    store.charge = lambda n: None
    return {d.name: d(store, RAW) for d in (ARKitScenes, Argoverse2)}


def split(name, scene):
    bucket = group_bucket(name, scene, MIX_SALT)
    if bucket >= 90:
        return None
    if bucket >= 80:
        return 'dev'
    key = 'av2' if name == 'Argoverse2' else 'arkitscenes'
    return 'train' if v6_bucket(key, scene) < 60 else None


def select(ds):
    """Drop historical acquisition prefixes conservatively, not just V6 confirm/final."""
    name = ds.name
    indoor = name == 'ARKitScenes'
    if indoor:
        rows = ds._meta()
        ids = sorted({r['visit_id'] for r in rows})
        pool = ds.plan(100000, 'pilot', 61)
        pool = [g for g in pool if g.info['fold'].lower() == 'training']
        key, salt, skip = 'arkitscenes', 'ark_visit', (180, 90)
    else:
        ids = [log for _, log in ds._logs()]
        pool = [Group(name, log, [], dict(split=s, cams=CAMERAS, sweeps=1))
                for s, log in ds._logs() if s == 'train' and not v6_locked(name, log)]
        key, salt, skip = 'av2', 'v6-av2-pick', (100, 50)
    excluded = {g.scene for g in ds.plan(0, 'sample', 0)}
    for buckets, n in zip((range(60), range(60, 80)), skip):
        eligible = [i for i in ids if v6_bucket(key, i) in buckets]
        excluded.update(net.deterministic_pick(eligible, str, n, salt))
    groups = []
    for subset, n in (('train', 20), ('dev', 16)):
        available = [g for g in pool if g.scene not in excluded and split(name, g.scene) == subset]
        print(name, subset, len(available), flush=True)
        chosen = net.deterministic_pick(available, lambda g: g.scene, n, 's6-rgb1')
        if len(chosen) != n:
            raise ValueError('Insufficient unlocked groups')
        for g in chosen:
            if indoor:
                g.info['per_group'] = 4
            groups.append(dict(dataset=name, scene=g.scene, info=g.info, subset=subset))
    return groups


def fetch(row):
    name, scene, info = row['dataset'], row['scene'], row['info']
    if v6_locked(name, scene, info.get('video')) or split(name, scene) != row['subset']:
        raise PermissionError('Excluded group')
    group = Group(name, scene, [], info)
    readers()[name].fetch(group)
    return [dict(**dataclasses.asdict(i), subset=row['subset']) for i in group.items]


def main(argc: int, *argv: str) -> int:
    if Meter.ledger.exists():
        Meter.used = sum(json.loads(s)[2] for s in Meter.ledger.read_text().splitlines())
    if argv[1] == 'plan':
        rows = [r for ds in readers().values() for r in select(ds)]
        with PLAN.open('x') as f:
            json.dump(rows, f, indent=1)
    elif argv[1] == 'fetch':
        rows = json.loads(PLAN.read_text())
        state = RAW/'done'
        state.mkdir(parents=True, exist_ok=True)
        def one(row):
            p = state/(row['scene']+'.json')
            if not p.is_file():
                batch = fetch(row)
                p.write_text(json.dumps(batch))
            return json.loads(p.read_text())
        with ThreadPoolExecutor(4) as workers:
            frames = [i for group in workers.map(one, rows) for i in group]
        assert len({(i['dataset'], i['scene'], i['frame']) for i in frames}) == len(frames)
        text = ''.join(json.dumps(i, sort_keys=True)+'\n' for i in frames)
        if MANIFEST.exists() and MANIFEST.read_text() != text:
            raise ValueError('Sample identities changed')
        if not MANIFEST.exists():
            MANIFEST.write_text(text)
        print('frames', len(frames), 'sha256', hashlib.sha256(text.encode()).hexdigest())
    else:
        raise ValueError(argv[1])
    print('reserved bytes', Meter.used)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
