"""Byte-bounded replay of additional training-only scenes from Session 7."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import requests
import torch

from research_reset.architecture_v1.s10.acquire import sha, write_member
from research_reset.architecture_v1.s6.cache import inputs
from research_reset.architecture_v1.s6.cohort import split
from research_reset.architecture_v1.s10.train import manifest
from research_reset.prep import net
from research_reset.prep.arkit import ARKitScenes, BASE
from research_reset.prep.av2 import Argoverse2
from research_reset.prep.common import Group, Item, v6_locked
from .data import HERE, LABEL, SCRATCH, seed_of
from .train import atomic_json, write_npz

CAP = 72_000_000
RAW = SCRATCH/'raw'
DATA = SCRATCH/'extra'
LEDGER = SCRATCH/'download_bytes.jsonl'
LOCK = threading.Lock()


def plan():
    previous = HERE.parent/'s7'
    groups = {(r['dataset'], r['scene']): r for r in json.loads((previous/'groups.json').read_text())
              if r['role'] == 'train'}
    excluded = {(r['dataset'], r['scene']) for r in manifest()}
    selected = defaultdict(list)
    for line in (previous/'frames.jsonl').read_text().splitlines():
        row = json.loads(line)
        dataset, scene = row['dataset'], row['scene']
        key = dataset, scene
        if row['role'] != 'train' or key not in groups or key in excluded:
            continue
        if v6_locked(dataset, scene, row['info'].get('video')) or split(dataset, scene) != 'train':
            raise PermissionError(f'Ineligible source group: {scene}')
        if dataset == 'Argoverse2' and row['info']['cam'] != 'ring_front_left':
            continue
        group = groups[key]
        selected[key].append(dict(row, origin=group['info'].get('split', group['info'].get('fold'))))
    result = []
    for name in LABEL:
        keys = [key for key in selected if key[0] == name]
        for key in sorted(keys, key=lambda k: seed_of('s11-train-group', k))[:9]:
            result.append(min(selected[key], key=lambda r: seed_of('s11-frame', r['id'])))
    if len(result) != 18:
        raise ValueError('Missing predeclared fitting groups')
    return result


class MeteredSession(requests.Session):
    charged = 0

    def get(self, url, **kwargs):
        stream = kwargs.pop('stream', False)
        response = super().get(url, stream=True, **kwargs)
        size = int(response.headers.get('Content-Length', 512_000))
        if kwargs.get('headers', {}).get('Range') and response.status_code == 200:
            response.close()
            raise net.BudgetExceeded(f'Server ignored byte range for {url}')
        with LOCK:
            if size > 9_000_000 or self.charged + size > CAP:
                response.close()
                raise net.BudgetExceeded(f'Byte limit for {url}: {size}, totals {self.charged}/{CAP}')
            type(self).charged += size
            with LEDGER.open('a') as log:
                print(json.dumps(dict(url=url, charged=size, range=response.request.headers.get('Range'),
                                      status=response.status_code)), file=log, flush=True)
        if stream:
            iterator = response.iter_content

            def bounded(*args, **kw):
                read = 0
                try:
                    for block in iterator(*args, **kw):
                        read += len(block)
                        if read > size:
                            raise IOError(f'Response exceeded metered bytes: {url}')
                        yield block
                finally:
                    response.close()

            response.iter_content = bounded
        else:
            response._content = response.raw.read(size + 1)
            response._content_consumed = True
            response.close()
            if len(response._content) > size:
                raise IOError(f'Response exceeded metered bytes: {url}')
        return response


def arkit(store, row):
    spec = row['info']
    video, stamp, fold = (spec[k] for k in ('video', 'stamp', 'fold'))
    dest = RAW/'arkitscenes'/video
    reader = ARKitScenes(store, RAW)
    group = Group(row['dataset'], row['scene'], [], spec)
    needed = [f'{sub}/{video}_{stamp}.png' for sub in ('wide', 'highres_depth')]
    if any(not (dest/name).exists() for name in needed):
        archive = net.RemoteZip(store, reader._zip_url(group))
        for name in needed:
            if not (dest/name).exists():
                write_member(dest/name, archive.read(f'{video}/{name}'))
    intr = dest/'wide_intrinsics'
    if not any(intr.glob('*.pincam')):
        cameras = net.RemoteZip(store, f'{BASE}/raw/{fold}/{video}/wide_intrinsics.zip')
        nearest = min((n for n in cameras.names() if n.endswith('.pincam')),
                      key=lambda n: abs(float(Path(n).stem.split('_')[-1]) - float(stamp)))
        write_member(intr/Path(nearest).name, cameras.read(nearest))
    return reader.load(Item(row['dataset'], row['scene'], row['frame'], spec))[0]


def av2(store, row):
    spec = row['info']
    camera, ts, sweep = (spec[k] for k in ('cam', 'cam_ts', 'lidar_ts'))
    reader = Argoverse2(store, RAW)
    group = Group(row['dataset'], row['scene'], [], {'split': row['origin']})
    dest = RAW/'av2'/row['scene']
    calibration = ('calibration/intrinsics.feather', 'calibration/egovehicle_SE3_sensor.feather',
                   'city_SE3_egovehicle.feather')
    files = [(name, name) for name in calibration]
    files += [(f'sensors/cameras/{camera}/{ts}.jpg', f'cameras/{camera}/{ts}.jpg'),
              (f'sensors/lidar/{sweep}.feather', f'lidar/{sweep}.feather')]
    for remote, local in files:
        store.get_file(reader._url(group, remote), dest/local)
    return reader.load(Item(row['dataset'], row['scene'], row['frame'], spec))[0]


def acquire(row):
    sid = row['id']
    path = DATA/f'{sid}.npz'
    marker = DATA/f'{sid}.json'
    if marker.exists():
        record = json.loads(marker.read_text())
        if record['staged_sha256'] != net.sha256_file(path):
            raise ValueError(f'Existing staged digest mismatch: {sid}')
        return record
    store = net.Store(RAW, CAP)
    store.session = MeteredSession()
    store.session.headers.update(net.UA)
    store.charge = lambda _: None  # recorded by the transport before reading bodies
    sample = (arkit if row['dataset'] == 'ARKitScenes' else av2)(store, row)
    rgb, depth, k = inputs(sample)
    if (sha(sample.rgb.tobytes()) != row['rgb_sha256']
            or sha(depth.numpy().tobytes()) != row['z_sha256']):
        raise ValueError(f'The staged input differs from S7 primary RGB/depth: {sid}')
    write_npz(path, rgb=rgb.numpy(), z=depth.numpy(), intrinsics=k.numpy())
    record = dict(row, staged_sha256=net.sha256_file(path), primary_pixels=int(depth.isfinite().sum()))
    atomic_json(marker, record)
    print(json.dumps(dict(id=sid, dataset=row['dataset'], pixels=record['primary_pixels'])), flush=True)
    return record


def main(argc: int, *argv: str) -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    frozen = HERE/'extra_plan.json'
    rows = plan()
    if frozen.exists() and json.loads(frozen.read_text()) != rows:
        raise ValueError('Frozen selection changed')
    atomic_json(frozen, rows)
    if LEDGER.exists():
        MeteredSession.charged = sum(json.loads(s)['charged'] for s in LEDGER.read_text().splitlines())
    available = []
    errors = []
    with ThreadPoolExecutor(max_workers=2) as work:
        pending = [(r, work.submit(acquire, r)) for r in rows]
        for row, job in pending:
            try:
                available.append(job.result())
            except Exception as error:
                errors.append(dict(id=row['id'], reason=repr(error)))
    atomic_json(HERE/'extra_staging.json', dict(charged=MeteredSession.charged, cap=CAP, errors=errors))
    counts = {name: sum(r['dataset'] == name for r in available) for name in LABEL}
    if min(counts.values()) < 6:
        print(json.dumps(dict(status='incomplete', counts=counts, errors=errors)), flush=True)
        return 2
    atomic_json(HERE/'extra_manifest.json', available)
    print(json.dumps(dict(status='ready', counts=counts, charged=MeteredSession.charged)), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
