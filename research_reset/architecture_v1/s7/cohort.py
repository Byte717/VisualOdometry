"""Session-7 cohorts. Groups are frozen in groups.json BEFORE any sample is fetched.

Roles (by physical group: ARKitScenes visit, Argoverse 2 log, SUN RGB-D capture-session proxy):
  s6_train / s6_dev   the frozen S6 manifest (s6/groups.json, s6/frames.jsonl), re-fetched for reproduction only
  train / inner       new ARKitScenes/AV2 training-fold groups (MIX train bucket, V6 bucket < 60); `inner` is held
                      out of fitting and used only for hyperparameter/epoch choice
  dev                 fresh ARKitScenes/AV2 MIX-dev groups (bucket 80-89) never used in S6
  sun                 SUN RGB-D non-NYU sensors, V6 'dev' bucket only (V6 train/confirm/final never touched here)

Checkpoint exposure (separate from scene separation): MoGe-2 trained on ARKitScenes and Argoverse 2 (Table A.1);
roles s6_*, train, inner and dev are scene-separated from each other but NOT from MoGe-2 pretraining. SUN RGB-D is
absent from MoGe-2's published list (unseen family, indoor only); its V6 dev bucket was used by V6 to rank V6
candidates, so it is not pristine project-wise.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
import struct
import threading
import zlib

import numpy as np
import requests

from .assets import Budget, DATA, HERE, RAW, footprint
from research_reset.prep import net
from research_reset.prep.common import Group, Item, v6_bucket, v6_locked
from research_reset.prep.arkit import ARKitScenes
from research_reset.prep.av2 import Argoverse2
from research_reset.architecture_v1.s6 import cohort as s6
from research_reset.data import interface as di

PLAN = HERE/'groups.json'
MANIFEST = HERE/'frames.jsonl'
SUN_URL = 'https://rgbd.cs.princeton.edu/data/SUNRGBD.zip'
SUN_SUBSETS = ('kv1/b3dodata', 'kv2/kinect2data', 'kv2/align_kv2', 'realsense/lg', 'realsense/sa', 'realsense/shr',
               'realsense/sh', 'xtion/xtion_align_data')
COUNTS = {'train': 80, 'inner': 8, 'dev': 20}
SUN_FRAMES, SUN_PER_GROUP = 240, 3


class Meter(requests.Session):
    """Charge every response against the single S7 ledger before reading its body."""

    def get(self, url, **kw):
        stream = kw.pop('stream', False)
        r = super().get(url, stream=True, **kw)
        n = int(r.headers.get('Content-Length', -1))
        if n < 0:
            n = 500_000
        if n > 80_000_000:
            r.close()
            raise net.BudgetExceeded(n)
        Budget.charge(n, kind='data', url=r.request.url, range=r.request.headers.get('Range'), status=r.status_code)
        if not stream:
            r._content = r.raw.read(n+1)
            r._content_consumed = True
            r.close()
            if len(r._content) > n:
                raise ValueError('Oversize response')
        return r


_local = threading.local()


def readers():
    if not hasattr(_local, 'ds'):
        store = net.Store(RAW, 10**12)
        store.session = Meter()
        store.session.headers.update(net.UA)
        store.charge = lambda n: None   # Meter charges actual responses
        _local.ds = {d.name: d(store, RAW) for d in (ARKitScenes, Argoverse2)}
    return _local.ds


def plan_arkit_av2():
    """New groups, excluding every S6 group and S6's conservative exclusions, chosen by salted hash."""
    s6_groups = json.loads(s6.PLAN.read_text())
    used = {(g['dataset'], g['scene']) for g in s6_groups}
    rows = []
    for ds in readers().values():
        name = ds.name
        if name == 'ARKitScenes':
            meta = ds._meta()
            ids = sorted({r['visit_id'] for r in meta})
            pool = [g for g in ds.plan(100000, 'pilot', 61) if g.info['fold'].lower() == 'training']
            key, salt, skip = 'arkitscenes', 'ark_visit', (180, 90)
        else:
            ids = [log for _, log in ds._logs()]
            pool = [Group(name, log, [], dict(split=s, cams=s6.CAMERAS, sweeps=1))
                    for s, log in ds._logs() if s == 'train' and not s6.v6_locked(name, log)]
            key, salt, skip = 'av2', 'v6-av2-pick', (100, 50)
        excluded = {g.scene for g in ds.plan(0, 'sample', 0)} | {sc for d, sc in used if d == name}
        for buckets, n in zip((range(60), range(60, 80)), skip):
            eligible = [i for i in ids if v6_bucket(key, i) in buckets]
            excluded.update(net.deterministic_pick(eligible, str, n, salt))
        avail = {sub: [g for g in pool if g.scene not in excluded and s6.split(name, g.scene) == sub]
                 for sub in ('train', 'dev')}
        print(name, {k: len(v) for k, v in avail.items()}, flush=True)
        train = net.deterministic_pick(avail['train'], lambda g: g.scene, COUNTS['train']+COUNTS['inner'], 's7-train')
        dev = net.deterministic_pick(avail['dev'], lambda g: g.scene, COUNTS['dev'], 's7-dev')
        if len(train) != COUNTS['train']+COUNTS['inner'] or len(dev) != COUNTS['dev']:
            raise ValueError(f'Insufficient groups for {name}')
        inner = {g.scene for g in net.deterministic_pick(train, lambda g: g.scene, COUNTS['inner'], 's7-inner')}
        for role, groups in (('train', train), ('dev', dev)):
            for g in groups:
                if name == 'ARKitScenes':
                    g.info['per_group'] = 4
                r = 'inner' if g.scene in inner else role
                rows.append(dict(dataset=name, scene=g.scene, info=g.info, role=r,
                                 subset='train' if role == 'train' else 'dev'))
    for g in s6_groups:
        rows.append(dict(dataset=g['dataset'], scene=g['scene'], info=g['info'], role='s6_'+g['subset'], subset=g['subset']))
    return rows


SUN_MEMBERS = RAW/'sun_members.json'


def sun_index():
    """Read the archive's central directory once; keep member offsets so later reads are single ranged requests."""
    from depthModelMax.v6 import data as v6
    if not SUN_MEMBERS.exists():
        store = net.Store(RAW, 10**12)
        store.session = Meter()
        store.session.headers.update(net.UA)
        store.charge = lambda n: None
        z = net.RemoteZip(store, SUN_URL)
        members = {i.filename: (i.header_offset, i.compress_size, i.file_size, i.compress_type)
                   for i in z.z.infolist() if '/'.join(i.filename.split('/')[1:3]) in SUN_SUBSETS}
        SUN_MEMBERS.parent.mkdir(parents=True, exist_ok=True)
        SUN_MEMBERS.write_text(json.dumps(members))
    members = json.loads(SUN_MEMBERS.read_text())
    samples = {}
    for n in members:
        p = n.split('/')
        if len(p) >= 5:
            samples.setdefault('/'.join(p[:4]), set()).add(n)
    rows = []
    for s, files in sorted(samples.items()):
        if s+'/intrinsics.txt' not in files:
            continue
        jpg = sorted(f for f in files if f.startswith(s+'/image/') and f.endswith('.jpg'))
        png = sorted(f for f in files if f.startswith(s+'/depth/') and f.endswith('.png'))
        if not jpg or not png:
            continue
        group = v6.sun_group(s)
        rows.append(dict(sample=s, group=group, bucket=v6.bucket('sunrgbd', group), jpg=jpg[0], png=png[0]))
    return members, rows


def sun_read(session, members, name):
    off, csize, fsize, ctype = members[name]
    r = session.get(SUN_URL, headers={'Range': f'bytes={off}-{off+30+1024+csize}'}, timeout=120)
    b = r.content
    if r.status_code != 206 or b[:4] != b'PK\x03\x04':
        raise IOError(f'Bad local header for {name}')
    nlen, elen = struct.unpack('<HH', b[26:30])
    data = b[30+nlen+elen:30+nlen+elen+csize]
    if len(data) != csize:
        raise IOError(f'Short member read {name}')
    raw = zlib.decompress(data, -15) if ctype == 8 else data
    if len(raw) != fsize:
        raise IOError(f'Member size mismatch {name}')
    return raw


def plan_sun():
    from depthModelMax.v6 import data as v6
    _, rows = sun_index()
    dev = [r for r in rows if r['bucket'] == 'dev']
    print('SUN candidates', len(rows), 'dev', len(dev), 'dev groups', len({r['group'] for r in dev}), flush=True)
    picked, count = [], {}
    for r in v6.stable_pick(dev, lambda r: r['sample'], len(dev), 's7-sun'):
        if count.get(r['group'], 0) < SUN_PER_GROUP and len(picked) < SUN_FRAMES:
            picked.append(r)
            count[r['group']] = count.get(r['group'], 0)+1
    return [dict(dataset='SUNRGBD', scene=r['group'], info=dict(sample=r['sample'], jpg=r['jpg'], png=r['png']),
                 role='sun', subset='dev') for r in picked]


def convert(s, row, frame_id):
    """Same field of view and the S6 preprocessing (cache.inputs): 896 long-side RGB, 384 long-side planar z labels."""
    from research_reset.architecture_v1.s6.cache import inputs
    rgb, depth, k = inputs(s)
    if depth.isfinite().sum() < 50:
        raise ValueError(f'Insufficient label: {frame_id}')
    rgb_sha = hashlib.sha256(s.rgb.tobytes()).hexdigest()
    z_sha = hashlib.sha256(depth.numpy().tobytes()).hexdigest()
    out = DATA/f'{frame_id}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.part.npz')
    np.savez(tmp, rgb=rgb.numpy(), depth=depth.numpy(), k=k.numpy())
    tmp.replace(out)
    return dict(id=frame_id, dataset=row['dataset'], scene=row['scene'], role=row['role'], sample_id=s.sample_id,
                rgb_sha256=rgb_sha, z_sha256=z_sha, grid=list(depth.shape), valid=int(depth.isfinite().sum()))


def fetch_group(row):
    name, scene, info = row['dataset'], row['scene'], row['info']
    if v6_locked(name, scene, info.get('video')):
        raise PermissionError('V6-locked group')
    if row['role'] in ('train', 'inner', 's6_train') and s6.split(name, scene) != 'train':
        raise PermissionError('Not a training group')
    if row['role'] in ('dev', 's6_dev') and s6.split(name, scene) != 'dev':
        raise PermissionError('Not a development group')
    ds = readers()[name]
    group = Group(name, scene, [], dict(info))
    ds.fetch(group)
    records = []
    for item in group.items:
        s, _ = ds.load(item)
        frame = hashlib.sha256(f'{name}/{scene}/{item.frame}'.encode()).hexdigest()[:16]
        records.append(dict(convert(s, row, frame), frame=item.frame, info=item.info))
    ds.cleanup(group)
    return records


def fetch_sun(rows):
    import cv2
    members, _ = sun_index()
    session = Meter()
    session.headers.update(net.UA)
    out = []
    for row in rows:
        info = row['info']
        jpg, dep, kt = (sun_read(session, members, n) for n in (info['jpg'], info['png'], info['sample']+'/intrinsics.txt'))
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        d16 = cv2.imdecode(np.frombuffer(dep, np.uint8), cv2.IMREAD_UNCHANGED)
        if d16.shape != img.shape[:2]:
            raise ValueError(info['sample'])
        depth = (((d16 >> 3) | (d16 << 13)).astype(np.uint16)).astype(np.float32)/1000.
        valid = (d16 > 0) & (depth > 0) & (depth <= 10.)
        K = np.array(kt.decode().split(), float)
        k = di.K_from_vector([K[0], K[4], K[2]-1., K[5]-1.])
        s = di.DepthSample(rgb=np.ascontiguousarray(img), depth=np.where(valid, depth, 0).astype(np.float32), valid=valid,
                           K=k, dataset='SUNRGBD', scene=row['scene'], sample_id='SUNRGBD/'+info['sample'],
                           gt_source='raw structured-light/ToF depth', split='dev', exposure='unseen-family-for-MoGe-2')
        frame = hashlib.sha256(info['sample'].encode()).hexdigest()[:16]
        out.append(dict(convert(s, row, frame), frame=info['sample'], info=info))
    return out


def main(argc: int, *argv: str) -> int:
    if argv[1] == 'plan':
        rows = plan_arkit_av2()+plan_sun()
        with PLAN.open('x') as f:
            json.dump(rows, f, indent=1)
        print({r: sum(x['role'] == r for x in rows) for r in sorted({x['role'] for x in rows})})
    elif argv[1] == 'fetch':
        rows = json.loads(PLAN.read_text())
        state = RAW/'done'
        state.mkdir(parents=True, exist_ok=True)
        roles = set(argv[2:]) or {r['role'] for r in rows}
        groups = [r for r in rows if r['role'] in roles and r['dataset'] != 'SUNRGBD']

        def one(row):
            p = state/hashlib.sha256(f"{row['dataset']}/{row['scene']}".encode()).hexdigest()[:16]
            if not p.is_file():
                footprint()
                p.write_text(json.dumps(fetch_group(row)))
            return json.loads(p.read_text())
        with ThreadPoolExecutor(4) as workers:
            frames = [f for batch in workers.map(one, groups) for f in batch]
        sun = [r for r in rows if r['role'] in roles and r['dataset'] == 'SUNRGBD']
        if sun:
            p = state/'sun.json'
            if not p.is_file():
                p.write_text(json.dumps(fetch_sun(sun)))
            frames += json.loads(p.read_text())
        print('frames', len(frames), 'downloaded', Budget.used())
    elif argv[1] == 'manifest':
        frames = [f for p in sorted((RAW/'done').iterdir()) for f in json.loads(p.read_text())]
        if len({f['id'] for f in frames}) != len(frames) or len({f['rgb_sha256'] for f in frames}) != len(frames):
            raise ValueError('Duplicate frame identity or RGB hash')
        frames.sort(key=lambda f: (f['role'], f['dataset'], f['scene'], f['id']))
        text = ''.join(json.dumps(f, sort_keys=True)+'\n' for f in frames)
        if MANIFEST.exists() and MANIFEST.read_text() != text:
            raise ValueError('Manifest changed')
        MANIFEST.write_text(text)
        print('frames', len(frames), 'sha256', hashlib.sha256(text.encode()).hexdigest())
    else:
        raise ValueError(argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
