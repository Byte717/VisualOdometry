"""data.py without a network: real group ids, and the prep readers run end to end against a fake server."""
import hashlib
import io
import json
import re
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from research_reset.hyb_gpu import config
from research_reset.hyb_gpu import data as D
from research_reset.prep import arkit, av2, net
from research_reset.prep.common import v6_bucket, v6_locked
from research_reset.vodepth import cohort

CANDIDATES = [json.loads(x) for x in (config.CAMPAIGN / 'manifests/vod_cohort_plan_a1.candidates.jsonl').read_text().splitlines()]
RAW = config.SCRATCH / 'raw'
CACHED = all((RAW / f).exists() for f in D.LISTINGS) and (config.NATIVE / 'frames.jsonl').exists()


def by_role(ds, role):
    return [c['group'] for c in CANDIDATES if c['dataset'] == ds and c['role'] == role]


def good_video(visit):
    return next(str(v) for v in range(41000000, 41001000) if not v6_locked('ARKitScenes', str(v)) and (int(v) % 97) == int(visit) % 97)


def ok_groups(ds):
    return [g for g in by_role(ds, 'train') if D.allowed(ds, g, good_video(g) if ds == 'ARKitScenes' else None)]


def locked_group(ds):
    """An id in the vod1 train bucket that only the V6 firewall excludes."""
    made = {'ARKitScenes': (str(900000 + i) for i in range(9999)), 'Argoverse2': (f'{i:08x}-0000-0000-0000-000000000000' for i in range(9999)),
            'Taskonomy': (f'locked{i}' for i in range(9999))}[ds]
    return next(g for g in made if cohort.bucket_of(ds, g) <= 79 and cohort.firewall(ds, g, {}) is not None)


# ---------------------------------------------------------------- fake server
def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'png'); return b.getvalue()


def feather(df):
    b = io.BytesIO(); df.to_feather(b); return b.getvalue()


def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w') as z:
        for k, v in files.items():
            z.writestr(k, v)
    return b.getvalue()


def tarred(files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for k, v in files.items():
            i = tarfile.TarInfo(k); i.size = len(v); t.addfile(i, io.BytesIO(v))
    return b.getvalue()


RNG = np.random.default_rng(0)
RGB = RNG.integers(0, 255, (96, 128, 3), np.uint8)


class Response:
    def __init__(self, body, status=200, total=None, start=0):
        self.content, self.status_code, self.text = body, status, body.decode('latin1')
        self.headers = {'Content-Length': str(len(body))}
        if status == 206:
            self.headers['Content-Range'] = f'bytes {start}-{start + len(body) - 1}/{total}'

    def raise_for_status(self): pass
    def close(self): pass
    def iter_content(self, n): return iter([self.content])


class Server:
    """Objects by URL; missing ones are 404; every request is recorded."""

    def __init__(self):
        self.objects, self.log, self.broken = {}, [], set()

    def get(self, url, headers=None, timeout=None, stream=False, params=None):
        self.log.append(url)
        if any(b in url for b in self.broken):
            return Response(b'', 404)
        if params is not None:
            pre = params['prefix']
            keys = [k[len(av2.BUCKET):] for k in self.objects if k.startswith(av2.BUCKET + pre)]
            sub = sorted({pre + k[len(pre):].split('/')[0] + '/' for k in keys if '/' in k[len(pre):]})
            body = ''.join(f'<CommonPrefixes><Prefix>{s}</Prefix></CommonPrefixes>' for s in sub)
            body += ''.join(f'<Contents><Key>{k}</Key><Size>1</Size></Contents>' for k in keys if '/' not in k[len(pre):])
            return Response(f'<r xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{body}</r>'.encode())
        if url not in self.objects:
            return Response(b'', 404)
        body = self.objects[url]
        m = re.match(r'bytes=(\d+)-(\d*)', (headers or {}).get('Range', ''))
        if not m:
            return Response(body)
        a, b = int(m[1]), int(m[2]) + 1 if m[2] else len(body)
        return Response(body[a:b], 206, len(body), a)

    # datasets
    def arkit(self, visit, video):
        depth = np.full((96, 128), 2000, np.uint16); depth[:20] = 0
        base = f'{arkit.BASE}/upsampling/Training/{video}.zip'
        files = {}
        for t in range(6):
            files[f'{video}/wide/{video}_{t}.500.png'] = png(RGB)
            files[f'{video}/highres_depth/{video}_{t}.500.png'] = png(depth)
        self.objects[base] = zipped(files)
        self.objects[f'{arkit.BASE}/raw/Training/{video}/wide_intrinsics.zip'] = zipped({f'{video}_{t}.500.pincam': '128 96 110 110 63.5 47.5' for t in range(6)})

    def av2(self, log):
        u = f'{av2.BUCKET}{av2.ROOT}train/{log}/'
        self.objects[u + 'calibration/intrinsics.feather'] = feather(pd.DataFrame(
            [dict(sensor_name=c, fx_px=100., fy_px=100., cx_px=63.5, cy_px=47.5, k1=0., k2=0., k3=0., height_px=96, width_px=128) for c in av2.RING]))
        pose = dict(qw=1., qx=0., qy=0., qz=0., tx_m=0., ty_m=0., tz_m=0.)
        self.objects[u + 'calibration/egovehicle_SE3_sensor.feather'] = feather(pd.DataFrame([dict(sensor_name=c, **pose) for c in av2.RING]))
        self.objects[u + 'city_SE3_egovehicle.feather'] = feather(pd.DataFrame([dict(timestamp_ns=t, **pose) for t in (0, 10 ** 10)]))
        pts = RNG.uniform([-3, -2, 5], [3, 2, 9], (3000, 3))
        jpg = io.BytesIO(); Image.fromarray(RGB).save(jpg, 'jpeg')
        for i in range(10):
            t = 10 ** 9 + i * 10 ** 8
            self.objects[f'{u}sensors/lidar/{t}.feather'] = feather(pd.DataFrame(pts, columns=list('xyz')))
            for c in av2.RING:
                self.objects[f'{u}sensors/cameras/{c}/{t + 1000}.jpg'] = jpg.getvalue()

    def taskonomy(self, b, n=12):
        z = np.full((96, 96), 3 * 512, np.uint16); z[:5] = 65535
        name = lambda d, i: f'{d}/point_{i}_view_0_domain_{d}'
        self.objects[f'{D.TASKONOMY_URL}{b}_rgb.tar'] = tarred({name('rgb', i) + '.png': png(RGB[:96, :96]) for i in range(n)})
        self.objects[f'{D.TASKONOMY_URL}{b}_depth_zbuffer.tar'] = tarred({name('depth_zbuffer', i) + '.png': png(z) for i in range(n)})
        self.objects[f'{D.TASKONOMY_URL}{b}_point_info.tar'] = tarred({name('point_info', i) + '.json': b'{"field_of_view_rads": 1.0}' for i in range(n)})


SMALL = {**D.POLICY, 'holdout_groups': dict.fromkeys(D.FAMILIES, 2), 'train_groups': {'ARKitScenes': None, 'Argoverse2': 3, 'Taskonomy': 3},
         'arkit_frames': 3, 'av2_sweeps': 1, 'taskonomy_frames': 5}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A listing that mixes allowed groups with dev_select, dev_estimate and V6-locked ones, all of them fetchable."""
    monkeypatch.setattr(net.time, 'sleep', lambda s: None)
    srv, bad, rows, build = Server(), {}, [], []
    for ds in D.FAMILIES:
        good = ok_groups(ds)[:6]
        bad[ds] = [by_role(ds, 'dev_select')[0], by_role(ds, 'dev_estimate')[0], locked_group(ds)]
        for g in good + bad[ds]:
            if ds == 'ARKitScenes':
                vids = [good_video(g), str(int(good_video(g)) + 97 * 10 ** 4)]
                for v in vids:
                    srv.arkit(g, v)
                    rows.append(f'{v},{g},Up,Training')
            elif ds == 'Argoverse2':
                srv.av2(g)
            else:
                srv.taskonomy(g)
        build.append({'role': 'train', 'dataset': ds, 'group': good[0]})
    locked_video = next(str(v) for v in range(47000000, 47001000) if v6_locked('ARKitScenes', str(v)))
    rows.append(f"{locked_video},{ok_groups('ARKitScenes')[1]},Up,Training")
    rows.append(f"{good_video('1')},{ok_groups('ARKitScenes')[7]},Up,Validation")
    bad['video'] = locked_video
    srv.objects[arkit.META] = ('video_id,visit_id,sky_direction,fold\n' + '\n'.join(rows) + '\n').encode()
    names = [k.split('/')[-1].replace('_rgb.tar', '') for k in srv.objects if k.endswith('_rgb.tar')]
    srv.objects[D.TASKONOMY_URL + 'links.txt'] = '\n'.join(f'{D.TASKONOMY_URL}{b}_point_info.tar' for b in names).encode()
    srv.objects[D.TASKONOMY_URL + 'md5sum.txt'] = '\n'.join(
        f"{hashlib.md5(v).hexdigest()} {k.split('/')[-1]}" for k, v in srv.objects.items() if k.endswith('.tar')).encode()
    native = tmp_path / 'native'; native.mkdir()
    (native / 'frames.jsonl').write_text('\n'.join(map(json.dumps, build)))
    root = tmp_path / 'root'

    def store(cap=10 ** 9):
        s = D.SharedStore(root, cap); s.session = srv; return s

    def readers(cap=10 ** 9):
        s = store(cap); return {n: c(s, root / 'raw') for n, c in D.READERS.items()}
    w = type('W', (), dict(srv=srv, bad=bad, root=root, native=native, plan_json=root / 'plan.json', store=staticmethod(store), readers=staticmethod(readers), build=build))
    w.plan = lambda self=None: D.plan(w.plan_json, root, native, True, store(), SMALL)
    return w


def prepared(w):
    w.plan()
    out = [D.fetch(w.plan_json, w.root, i, 2, readers=w.readers()) for i in range(2)]
    assert not any(o['failed'] or o['stopped'] for o in out)
    return D.write_index(w.root, w.plan_json)


# ---------------------------------------------------------------- tests
def test_rule_on_real_ids():
    for ds in D.FAMILIES:
        for role in ('dev_select', 'dev_estimate'):
            ids = by_role(ds, role)
            assert ids and not any(D.allowed(ds, g, good_video(g) if ds == 'ARKitScenes' else None) for g in ids)
        assert not D.allowed(ds, locked_group(ds), '41000001')
        for g in ok_groups(ds):
            keys = {'ARKitScenes': ['arkitscenes'], 'Argoverse2': ['av2'], 'Taskonomy': ['taskonomy', 'Taskonomy']}[ds]
            assert all(v6_bucket(k, g) < (60 if ds == 'Taskonomy' else 80) for k in keys)
    assert not D.allowed('ARKitScenes', ok_groups('ARKitScenes')[0])          # needs the video id
    assert not D.allowed('KITTI', 'x')


def test_plan_small(world):
    p = world.plan()
    got = {r: {(e['dataset'], e['scene']) for e in p['groups'] if e['role'] == r} for r in ('holdout', 'train')}
    assert not got['holdout'] & got['train']
    assert not got['holdout'] & {(b['dataset'], b['group']) for b in world.build}
    for ds in D.FAMILIES:
        assert not {g for d, g in got['holdout'] | got['train'] if d == ds} & set(world.bad[ds])
    assert world.bad['video'] not in {e['info'].get('video') for e in p['groups']}
    assert p['counts_groups'] == {'holdout': dict.fromkeys(D.FAMILIES, 2), 'train': {'ARKitScenes': 4, 'Argoverse2': 3, 'Taskonomy': 3}}
    assert max(sum(e['scene'] == g for e in p['groups']) for g in ok_groups('ARKitScenes')[:6]) == 2
    n = len(world.srv.log)
    assert world.plan() == p and len(world.srv.log) == n                      # planned once, then only read
    world.plan_json.unlink()
    assert world.plan() == p                                                  # deterministic
    assert not any(b in u for u in world.srv.log for b in world.bad['Taskonomy'])
    first = next(e['scene'] for e in p['groups'] if e['dataset'] == 'Taskonomy')
    world.plan_json.unlink(); (world.root / 'raw/taskonomy/sizes.json').unlink()
    world.srv.broken = {f'{first}_rgb'}                                       # a missing archive costs one candidate, not the plan
    q = world.plan()
    assert first not in {e['scene'] for e in q['groups']} and q['skipped'][0][1] == first
    with pytest.raises(RuntimeError, match='another policy'):
        D.plan(world.plan_json, policy=D.POLICY)


def test_licence_needed(world, capsys):
    with pytest.raises(PermissionError, match='accept-licences'):
        D.plan(world.plan_json, world.root, world.native, store=world.store())
    assert not world.srv.log
    assert D.main(4, 'data', 'plan', '--root', str(world.root)) == 2
    world.plan()
    assert set(json.loads((world.root / 'LICENCES_ACCEPTED.json').read_text())) == {'accepted_by_owner_at', 'datasets', 'host'}
    (world.root / 'LICENCES_ACCEPTED.json').unlink()
    with pytest.raises(PermissionError):
        D.fetch(world.plan_json, world.root, readers=world.readers())


def test_end_to_end(world):
    out = prepared(world)
    assert not any(b in u for u in world.srv.log for ds in D.FAMILIES for b in world.bad[ds])
    ok, d = D.gate_g38b(world.root, world.plan_json)
    assert ok, d
    cli = lambda cmd: D.main(4, 'data', cmd, '--root', str(world.root))
    assert cli('index') == cli('check') == 0
    c = d['counts']
    # 4 visits x 2 videos x 3 frames; 3 logs x 7 cameras; 3 buildings x 5 frames; holdout 4 frames each
    assert [c[ds]['train']['frames'] for ds in D.FAMILIES] == [24, 21, 15]
    assert [c[ds]['holdout']['frames'] for ds in D.FAMILIES] == [8, 8, 8]
    assert not list((world.root / 'raw/arkitscenes').glob('4*')) and not list((world.root / 'raw/av2').glob('*-*'))
    n = len(world.srv.log)
    D.fetch(world.plan_json, world.root, readers=world.readers())
    assert len(world.srv.log) == n                                            # nothing is fetched twice

    cfg = json.loads(Path(out['data_config']).read_text())
    assert abs(sum(x['weight'] for x in cfg['datasets']) - 1) < 1e-9 and cfg['area_range'] == [200000, 500000]
    assert {x['name']: x.get('min_valid_after_warp') for x in cfg['datasets']} == {'ARKitScenes': None, 'Argoverse2': 0.001, 'Taskonomy': None}
    cfg['area_range'] = [9000, 12000]
    from research_reset.training.data import UpstreamBatches
    loader = UpstreamBatches(cfg, 3, seed=1)
    seen = set()
    for _ in range(4):
        b = loader.get()
        seen |= set(b['label_type'])
        assert b['image'].shape[0] == 3 and all(b['is_metric'])
    assert seen == {'B', 'C'} and loader.incomplete_batches == 0

    from research_reset.hyb_gpu import evaluate
    frames = evaluate.moge_frames(out['holdout_root'], Path(out['holdout_list']).read_text().split())
    assert len(frames) == 24
    rgb, depth, k = evaluate._load(next(f for f in frames if f['family'] == 'Taskonomy'))
    assert np.nanmedian(depth) == pytest.approx(3.0, rel=1e-3)


def test_gate_fails_when_planted(world):
    prepared(world)
    p = json.loads(world.plan_json.read_text())
    held = {ds: next(e for e in p['groups'] if e['role'] == 'holdout' and e['dataset'] == ds) for ds in D.FAMILIES}
    for ds in D.FAMILIES:
        index = world.root / 'prepared' / ds / D.INDEX
        clean = index.read_text()
        first = clean.split()[0]
        for g in world.bad[ds] + [held[ds]['scene']]:
            frame = first.split('/')[1]
            if ds == 'ARKitScenes':
                frame = f"{held[ds]['info']['video']}_{frame.split('_')[1]}"
            shutil.copytree(world.root / 'prepared' / ds / first, world.root / 'prepared' / ds / g / frame)
            index.write_text(clean + f'{g}/{frame}\n')
            ok, d = D.gate_g38b(world.root, world.plan_json)
            assert not ok
            assert D.main(4, 'data', 'check', '--root', str(world.root)) == 1
            want = 'both sets' if g == held[ds]['scene'] else 'excluded by item 4'
            assert any(want in x for x in d['problems']), (ds, g, d)
        index.write_text(clean)
        assert D.gate_g38b(world.root, world.plan_json)[0]
    # an ARKitScenes video in a V6 bucket is caught although its visit is allowed
    index = world.root / 'prepared/ARKitScenes' / D.INDEX
    visit = index.read_text().split('/')[0]
    index.write_text(index.read_text() + f"{visit}/{world.bad['video']}_1.500\n")
    assert any('excluded' in x for x in D.gate_g38b(world.root, world.plan_json)[1]['problems'])


def test_gate_needs_80_percent_in_each_role(world):
    """One of two holdout groups is lost; training and holdout together still have 80 %."""
    prepared(world)
    p = json.loads(world.plan_json.read_text())
    ds = 'ARKitScenes'                                                         # 4 training + 2 holdout groups: 5 of 6 = 83 %
    lost = next(e['scene'] for e in p['groups'] if e['role'] == 'holdout' and e['dataset'] == ds)
    path = world.root / 'holdout.txt'
    path.write_text('\n'.join(r for r in path.read_text().split() if f'/{lost}/' not in r) + '\n')
    ok, d = D.gate_g38b(world.root, world.plan_json)
    assert not ok and d['problems'] == ['ARKitScenes holdout: 1 of 2 planned groups have a frame']
    c = d['counts'][ds]
    assert c['coverage'] > 0.8 and c['train']['coverage'] == 1 and c['holdout']['coverage'] == 0.5


def test_plan_records_wanted_and_picked(world):
    policy = {**SMALL, 'train_groups': {**SMALL['train_groups'], 'Taskonomy': 90}}
    p = D.plan(world.plan_json, world.root, world.native, True, world.store(), policy)
    assert p['policy']['train_groups']['Taskonomy'] == 90 and p['counts_groups']['train']['Taskonomy'] == 4


def test_only_the_argoverse_listing_has_session_retries(tmp_path):
    import requests
    session = D.SharedStore(tmp_path, 1).session

    def retries(url, **params):
        return session.get_adapter(requests.Request('GET', url, params=params).prepare().url).max_retries.total
    assert retries(av2.BUCKET, **{'list-type': '2', 'prefix': av2.ROOT}) == 4
    assert [retries(u) for u in (f'{av2.BUCKET}{av2.ROOT}train/x', arkit.META, D.TASKONOMY_URL + 'links.txt')] == [0, 0, 0]


def test_sparse_argoverse2_view_is_the_first_draw(tmp_path, monkeypatch):
    """Amendment 39 item 4, with labels on 0.55 % of the pixels as in one LiDAR sweep."""
    from research_reset.data import interface as DI
    from research_reset.training import compat
    from research_reset.training.data import UpstreamBatches
    depth = np.where(np.random.default_rng(0).random((600, 800)) < 0.0055, 10.0, 0).astype(np.float32)
    s = DI.DepthSample(rgb=np.zeros((600, 800, 3), np.uint8), depth=depth, valid=depth > 0, K=np.array([[640., 0, 399.5], [0, 640, 299.5], [0, 0, 1]]),
                       dataset='Argoverse2', scene='g', camera='c', sample_id='Argoverse2/g/f', split='train', exposure='training')
    it = D.C.Item('Argoverse2', 'g', 'f')
    D.C.write_instance(tmp_path, it, s)
    (tmp_path / 'Argoverse2' / D.INDEX).write_text(it.rel + '\n')
    cfg = {**D._data_config(tmp_path, ['Argoverse2']), 'area_range': [15000, 20000]}
    compat.install()
    import moge.train.dataloader as L
    real, draws = L.sample_perspective, []

    def sample(*a, **k):
        draws.append(real(*a, **k))
        return draws[-1]
    monkeypatch.setattr(L, 'sample_perspective', sample)

    def views(cfg, n=10):
        pipe = UpstreamBatches(cfg, 1, seed=0).pipe
        source, out = pipe._sample_batch(), []
        for _ in range(n):
            draws.clear()
            inst = pipe._process_instance(pipe._load_instance(next(source)[0]))
            assert inst['label_type'] == 'C'
            out.append((len(draws), np.allclose(inst['intrinsics'], draws[0][0])))
        return out
    assert views(cfg) == [(1, True)] * 10
    default = {**cfg, 'datasets': [{k: v for k, v in d.items() if k != 'min_valid_after_warp'} for d in cfg['datasets']]}
    assert sum(n > 1 for n, _ in views(default)) > 5                           # the loader's own threshold redraws


def test_index_refuses_planted_state(world):
    prepared(world)
    p = json.loads(world.plan_json.read_text())
    e = next(e for e in p['groups'] if e['role'] == 'train' and e['dataset'] == 'Argoverse2')
    path = D._state_path(world.root, e)
    s = json.loads(path.read_text())
    old = s['instances'][0]
    new = old.replace(e['scene'], world.bad['Argoverse2'][0])
    shutil.copytree(world.root / 'prepared' / old, world.root / 'prepared' / new)
    path.write_text(json.dumps({**s, 'instances': s['instances'] + [new]}))
    with pytest.raises(RuntimeError, match='excluded'):
        D.write_index(world.root, world.plan_json)


def test_fetch_refuses_excluded_group(world):
    world.plan()
    p = json.loads(world.plan_json.read_text())
    e = next(e for e in p['groups'] if e['dataset'] == 'Argoverse2')
    e['scene'] = world.bad['Argoverse2'][0]
    p['groups'] = [e]
    world.plan_json.write_text(json.dumps(p))
    out = D.fetch(world.plan_json, world.root, readers=world.readers(), passes=1)
    assert out['done'] == 0 and len(out['failed']) == 1
    assert not any(e['scene'] in u for u in world.srv.log)


def test_failures_are_retried_and_lower_coverage(world, monkeypatch):
    monkeypatch.setattr(D.time, 'sleep', lambda s: None)
    p = world.plan()
    b = [e['scene'] for e in p['groups'] if e['dataset'] == 'Taskonomy']
    world.srv.broken = {f'{x}_point_info' for x in b[:2]}
    out = D.fetch(world.plan_json, world.root, readers=world.readers())
    assert len(out['failed']) == 2 and out['done'] == out['planned'] - 2
    D.write_index(world.root, world.plan_json)
    ok, d = D.gate_g38b(world.root, world.plan_json)
    assert not ok and any('3 of 5 planned groups' in x for x in d['problems'])
    world.srv.broken = set()
    out = D.fetch(world.plan_json, world.root, readers=world.readers())
    assert out['done'] == out['planned'] and not out['failed']
    D.write_index(world.root, world.plan_json)
    assert D.gate_g38b(world.root, world.plan_json)[0]


def test_partial_arkit_intrinsics_are_discarded(world):
    p = world.plan()
    e = next(e for e in p['groups'] if e['dataset'] == 'ARKitScenes')
    v = e['info']['video']
    d = world.root / 'raw/arkitscenes' / v / 'wide_intrinsics'
    d.mkdir(parents=True)
    (d / f'{v}_99.000.pincam').write_text('128 96 999 999 63.5 47.5')
    D.fetch(world.plan_json, world.root, readers=world.readers())
    s = json.loads(D._state_path(world.root, e).read_text())
    m = json.loads((D._tree(world.root, e['role']) / s['instances'][0] / 'meta.json').read_text())
    assert m['intrinsics'][0][0] == pytest.approx(110 / 128)


def test_watchdog_interrupts_a_stalled_request(world):
    p = world.plan()
    e = next(e for e in p['groups'] if e['dataset'] == 'Argoverse2')
    world.plan_json.write_text(json.dumps({**p, 'groups': [e]}))
    readers = world.readers()

    def stall(*a, **k):
        end = time.time() + 20
        while time.time() < end:
            pass
    readers['Argoverse2'].store.session = type('S', (), {'get': staticmethod(stall)})()
    t = time.time()
    out = D.fetch(world.plan_json, world.root, readers=readers, passes=1, group_timeout=1)
    assert len(out['failed']) == 1 and time.time() - t < 5
    assert 'Watchdog' in json.loads(D._state_path(world.root, e).read_text())['error']


def test_cap_is_shared_by_shards(world):
    a, b = world.store(1000), world.store(1000)
    a.charge(600)
    with pytest.raises(net.BudgetExceeded):
        b.charge(600)
    b.charge(300)
    assert json.loads((world.root / 'download_state.json').read_text())['bytes'] == 900
    world.plan()
    out = D.fetch(world.plan_json, world.root, readers=world.readers(1000))
    assert 'cap' in out['stopped'] and out['done'] == 0


@pytest.mark.skipif(not CACHED, reason='cached listings are only on the Mac')
def test_plan_with_real_listings(tmp_path):
    for f in D.LISTINGS + ('taskonomy/md5sum.txt',):
        (tmp_path / 'raw' / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RAW / f, tmp_path / 'raw' / f)
    asked = []

    class Sizes(D.SharedStore):
        def size_of(self, url):
            asked.append(url)
            n = 200 + int(hashlib.sha256(url.encode()).hexdigest(), 16) % 118
            return n * 10 ** 7                     # 15 % of the buildings are above 3 GB

        def _get(self, *a, **k):
            raise AssertionError('network')
    p = D.plan(tmp_path / 'plan.json', accept_licences=True, store=Sizes(tmp_path, 10 ** 9))
    print({ds: sum(D._estimate(ds, e['info']) for e in p['groups'] if e['dataset'] == ds) / 1e9 for ds in ('ARKitScenes', 'Argoverse2')},
          sum(e['role'] == 'train' and e['dataset'] == 'ARKitScenes' for e in p['groups']), 'training videos')
    print(p['counts_groups'], p['allowed_groups'], p['estimated_download_bytes'], len(asked))
    assert p['allowed_groups'] == {'ARKitScenes': 457, 'Argoverse2': 444, 'Taskonomy': 145}
    assert p['counts_groups']['holdout'] == {'ARKitScenes': 80, 'Argoverse2': 80, 'Taskonomy': 32}
    assert p['counts_groups']['train']['ARKitScenes'] == 377 and p['counts_groups']['train']['Argoverse2'] == 150
    groups = {r: {(e['dataset'], e['scene']) for e in p['groups'] if e['role'] == r} for r in ('train', 'holdout')}
    assert not groups['train'] & groups['holdout']
    dev = {(c['dataset'], c['group']) for c in CANDIDATES if c['role'] != 'train'}
    dev |= {(r['dataset'], r['group']) for r in D._native_rows(None, 'dev_select')}
    assert not (groups['train'] | groups['holdout']) & dev
    assert not groups['holdout'] & {(r['dataset'], r['group']) for r in D._native_rows(None, 'train')}
    assert len(asked) == len(set(asked)) <= 3 * (32 + 90) + sum('rgb tar' in s[2] for s in p['skipped'])
