"""CPU-only tests for research_reset/vodepth/assets.py and cohort.py (no network, no weights, tiny synthetic data).

Run from the repository root:
  source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests/test_cohort.py -q
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import requests  # noqa: E402
from requests.adapters import BaseAdapter  # noqa: E402
from requests.structures import CaseInsensitiveDict  # noqa: E402

from research_reset.vodepth import assets as A  # noqa: E402
from research_reset.vodepth import cohort as C  # noqa: E402
from research_reset.data import interface as DI  # noqa: E402
from research_reset.prep.common import Item, v6_bucket  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------
# fake HTTP responder (no network)
# ----------------------------------------------------------------------------------------------------------------
class Body(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.reads = 0

    def read(self, *a, **k):
        self.reads += 1
        return super().read(*a, **k)


class FakeAdapter(BaseAdapter):
    """routes: url -> (status, headers, body bytes)."""

    def __init__(self, routes):
        super().__init__()
        self.routes, self.bodies = routes, []

    def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
        status, headers, data = self.routes[request.url]
        r = requests.Response()
        r.status_code, r.reason, r.url, r.request = status, 'OK', request.url, request
        r.headers = CaseInsensitiveDict(headers)
        r.raw = Body(data)
        self.bodies.append(r.raw)
        return r

    def close(self):
        pass


def mount(session, routes):
    adapter = FakeAdapter(routes)
    session.mount('https://', adapter)
    return adapter


def budget(tmp_path, cap):
    return A.Budget(ledger=tmp_path/'ledger.jsonl', cap=cap, scratch=tmp_path/'scratch', disk_cap=None, min_free=None)


# ----------------------------------------------------------------------------------------------------------------
# buckets
# ----------------------------------------------------------------------------------------------------------------
def test_group_bucket_determinism_and_ranges():
    for fam in C.FAMILIES:
        for g in ('467166', 'log-0001', 'foyil', 'x'*40):
            b = C.bucket_of(fam, g)
            assert b == C.bucket_of(fam, g)
            assert b == int(hashlib.sha256(f'vod1:{fam}:{g}'.encode()).hexdigest(), 16) % 100
            assert 0 <= b <= 99
    assert [C.role_of(b) for b in (0, 79, 80, 89, 90, 99)] == ['train', 'train', 'dev_select', 'dev_select',
                                                                'dev_estimate', 'dev_estimate']
    with pytest.raises(ValueError):
        C.role_of(100)
    roles = [C.role_of(C.bucket_of('ARKitScenes', str(i))) for i in range(4000)]
    share = {r: roles.count(r)/len(roles) for r in C.ROLES}
    assert abs(share['train']-0.8) < 0.03 and abs(share['dev_select']-0.1) < 0.02 and abs(share['dev_estimate']-0.1) < 0.02


def test_firewall_rules():
    logs = [f'log-{i}' for i in range(300)]
    for g in logs:
        locked = v6_bucket('av2', g) >= 80
        assert (C.firewall('Argoverse2', g) is not None) == locked
        tk = v6_bucket('taskonomy', g) >= 60 or v6_bucket('Taskonomy', g) >= 60
        assert (C.firewall('Taskonomy', g) is not None) == tk
        ark = v6_bucket('arkitscenes', g) >= 80 or v6_bucket('arkitscenes', g+'v') >= 80
        assert (C.firewall('ARKitScenes', g, {'video': g+'v'}) is not None) == ark
    assert C.firewall('NYU', 'x') is not None


def test_allocate():
    a = C.allocate(45, 120, 2, 8, False)
    assert len(a) == 45 and sum(a) == 120 and max(a) == 3 and min(a) == 2
    assert C.allocate(200, 120, 2, 8, False) == [2]*60
    assert C.allocate(10, 120, 2, 8, False) == [8]*10          # shortfall, capped per group
    assert C.allocate(100, 150, 4, 4, True) == [4]*38
    assert C.allocate(0, 120, 2, 8, False) == [] and C.allocate(5, 0, 2, 8, False) == []


def test_taskonomy_estimate_reproduces_s12_measurement():
    plan = json.loads((REPO/'research_reset'/'architecture_v1'/'s12'/'taskonomy_plan.json').read_text())
    total = sum(C.taskonomy_bytes(g['info']['sizes'], 8) for g in plan)
    assert abs(total-1_028_402_898) < 0.001*1_028_402_898


# ----------------------------------------------------------------------------------------------------------------
# ledger, meter, download, footprint
# ----------------------------------------------------------------------------------------------------------------
def test_ledger_cap_enforced_before_body_is_read(tmp_path):
    b = budget(tmp_path, 1000)
    m = A.Meter(b, family='ARKitScenes', max_response=10_000)
    ad = mount(m, {'https://x/a': (200, {'Content-Length': '600'}, b'a'*600),
                   'https://x/big': (200, {'Content-Length': '20000'}, b'b'*20000)})
    r = m.get('https://x/a')
    assert r.content == b'a'*600 and b.used() == 600 and b.used('ARKitScenes') == 600
    with pytest.raises(A.CapExceeded) as e:
        m.get('https://x/a')
    assert e.value.scope == 'total'
    assert ad.bodies[-1].reads == 0                     # charged (refused) before any body byte was read
    assert b.used() == 600
    with pytest.raises(A.BudgetExceeded):
        m.get('https://x/big')                          # per-response bound, nothing charged
    assert ad.bodies[-1].reads == 0 and b.used() == 600
    lines = b.entries()
    assert len(lines) == 1 and lines[0]['bytes'] == 600 and lines[0]['url'] == 'https://x/a'


def test_family_guard_and_unknown_length(tmp_path):
    b = budget(tmp_path, 100_000)
    g = A.Meter(b, family='Argoverse2', family_cap=500)
    ad = mount(g, {'https://x/c': (200, {'Content-Length': '400'}, b'c'*400)})
    g.get('https://x/c')
    with pytest.raises(A.CapExceeded) as e:
        g.get('https://x/c')
    assert e.value.scope == 'family' and ad.bodies[-1].reads == 0 and b.used('Argoverse2') == 400
    u = A.Meter(b, family='Taskonomy', unknown_length=100)
    mount(u, {'https://x/small': (200, {}, b's'*50), 'https://x/long': (200, {}, b'l'*150)})
    assert u.get('https://x/small').content == b's'*50
    assert b.used('Taskonomy') == 100                   # bounded estimate charged, not the true length
    with pytest.raises(A.BudgetExceeded):
        u.get('https://x/long')                         # body longer than the bounded charge
    assert b.used('Taskonomy') == 200


def test_download_oversize_sha_and_success(tmp_path):
    root = tmp_path/'root'
    data = os.urandom(1000)
    sha = hashlib.sha256(data).hexdigest()
    s = requests.Session()
    ad = mount(s, {'https://w/over': (200, {'Content-Length': '2000'}, b'o'*2000),
                   'https://w/ok': (200, {'Content-Length': '1000'}, data)})
    b = budget(tmp_path, 10_000)
    with pytest.raises(IOError, match='Aborted before reading'):
        A.download('https://w/over', root/'over.bin', purpose='t', expected=1000, budget=b, session=s, root=root)
    assert ad.bodies[-1].reads == 0 and b.used() == 0 and not (root/'over.bin').exists()
    with pytest.raises(IOError, match='sha256 mismatch'):
        A.download('https://w/ok', root/'bad.bin', purpose='t', expected=1000, exact=True, sha256='0'*64,
                   budget=b, session=s, root=root)
    assert not (root/'bad.bin').exists() and (root/'bad.bin.sha_mismatch').exists() and b.used() == 1000
    out = A.download('https://w/ok', root/'w'/'good.bin', purpose='t', expected=1000, exact=True, sha256=sha,
                     budget=b, session=s, root=root)
    assert out['sha256'] == sha and (root/'w'/'good.bin').read_bytes() == data and b.used() == 2000
    again = A.download('https://w/ok', root/'w'/'good.bin', purpose='t', expected=1000, exact=True, sha256=sha,
                       budget=b, session=s, root=root)
    assert again['reused'] and b.used() == 2000
    kinds = [e['kind'] for e in b.entries()]
    assert kinds.count('complete') == 1 and 'abort' in kinds and 'sha_mismatch' in kinds and 'reuse' in kinds
    with pytest.raises(PermissionError):
        A.download('https://w/ok', tmp_path/'outside.bin', purpose='t', expected=1000, budget=b, session=s, root=root)
    with pytest.raises(A.CapExceeded):
        A.download('https://w/ok', root/'cap.bin', purpose='t', expected=1000, budget=budget(tmp_path/'b2', 500),
                   session=s, root=root)


def test_footprint_never_follows_symlinks(tmp_path):
    root = tmp_path/'scratch'
    (root/'sub').mkdir(parents=True)
    (root/'a.bin').write_bytes(b'0'*1000)
    (root/'sub'/'b.bin').write_bytes(b'0'*24)
    outside = tmp_path/'outside'
    outside.mkdir()
    (outside/'big.bin').write_bytes(b'0'*50_000)
    os.symlink(outside/'big.bin', root/'link.bin')
    os.symlink(outside, root/'linkdir')
    assert A.footprint(root, cap=None, min_free=None) == 1024
    assert A.footprint(root, cap=1024, min_free=None) == 1024
    with pytest.raises(A.CapExceeded):
        A.footprint(root, cap=1023, min_free=None)
    with pytest.raises(A.CapExceeded):
        A.footprint(root, cap=2000, extra=1000, min_free=None)
    with pytest.raises(A.CapExceeded):
        A.footprint(root, cap=None, min_free=10**18)
    os.symlink(root, tmp_path/'rootlink')
    with pytest.raises(A.CapExceeded):
        A.footprint(tmp_path/'rootlink', cap=None, min_free=None)
    assert (outside/'big.bin').stat().st_size == 50_000     # nothing outside the root was touched


# ----------------------------------------------------------------------------------------------------------------
# planning, disjointness, exposure
# ----------------------------------------------------------------------------------------------------------------
SMALL = {'ARKitScenes': dict(dev_frames=10, dev_per_group=2, train_frames=12, train_per_group=4, max_per_group=8, fixed=False),
         'Argoverse2': dict(dev_frames=8, dev_per_group=4, train_frames=8, train_per_group=4, max_per_group=4, fixed=True)}


def synth(family, n):
    if family == 'ARKitScenes':
        return [dict(dataset=family, group=str(400000+i), info=dict(video=str(40000000+i), fold='Training', sky='Up'))
                for i in range(n)]
    return [dict(dataset=family, group=f'log-{i:04d}', info=dict(split='train')) for i in range(n)]


def synth_plan(exposure=None, all_ids=True):
    exposure = exposure or {}
    groups, families = [], {}
    for fam in ('ARKitScenes', 'Argoverse2'):
        cands = synth(fam, 600)
        ids = [c['group'] for c in cands] if all_ids else ()
        sec, picks, rows = C.plan_family(fam, cands, exposure=exposure, policy=SMALL[fam], all_ids=ids)
        families[fam] = sec
        groups += picks
    return dict(groups=groups, families=families)


def test_plan_buckets_exposure_and_disjointness():
    first = synth_plan()
    dev_group = next(g for g in first['groups'] if g['role'] == 'dev_select' and g['dataset'] == 'ARKitScenes')['group']
    est_group = first['families']['ARKitScenes']['dev_estimate_groups'][0]
    exposure = {('ARKitScenes', dev_group): {'research_reset/architecture_v1/s7/groups.json[role=dev]'},
                ('ARKitScenes', est_group): {'research_reset/architecture_v1/s7/groups.json[role=train]'}}
    plan = synth_plan(exposure)
    sec = plan['families']['ARKitScenes']
    picked = {(g['dataset'], g['group']): g for g in plan['groups']}
    assert ('ARKitScenes', dev_group) not in picked or picked[('ARKitScenes', dev_group)]['role'] == 'train'
    assert est_group not in sec['dev_estimate_groups']
    assert sec['exposure_overlap']['research_reset/architecture_v1/s7/groups.json[role=dev]'] == {'dev_select': 1}
    for g in plan['groups']:
        assert g['role'] in C.FETCHABLE and C.role_of(C.bucket_of(g['dataset'], g['group'])) == g['role']
        assert C.firewall(g['dataset'], g['group'], g['info']) is None
        if g['role'] == 'dev_select':
            assert not g['exposure']
    hist = C.historical_prefixes('ARKitScenes', [c['group'] for c in synth('ARKitScenes', 600)])
    assert not hist & {g['group'] for g in plan['groups'] if g['role'] == 'dev_select'}
    for fam in ('ARKitScenes', 'Argoverse2'):
        p = plan['families'][fam]['picks']
        assert p['dev_select']['frames'] == SMALL[fam]['dev_frames']
        assert p['train']['frames'] >= SMALL[fam]['train_frames']
        assert all(C.role_of(C.bucket_of(fam, g)) == 'dev_estimate' for g in plan['families'][fam]['dev_estimate_groups'])
    av2 = [g for g in plan['groups'] if g['dataset'] == 'Argoverse2']
    assert all(g['info']['sweeps'] == 1 and len(g['info']['cams']) == 4 for g in av2)
    report = C.check_plan(plan)
    assert report['ok'], report['problems']
    assert report['disjoint_plan']


def test_check_detects_overlap_and_dev_estimate():
    plan = synth_plan()
    bad = copy.deepcopy(plan)
    dev = next(g for g in bad['groups'] if g['role'] == 'dev_select')
    bad['groups'].append(dict(dev, role='train'))                 # same group in two roles
    rep = C.check_plan(bad)
    assert not rep['ok'] and any('check_disjoint' in p for p in rep['problems'])
    bad = copy.deepcopy(plan)
    est = bad['families']['Argoverse2']['dev_estimate_groups'][0]
    row = dict(dataset='Argoverse2', group=est, bucket=C.bucket_of('Argoverse2', est), role='dev_estimate',
               info=dict(split='train', cams=list(C.AV2_CAMERAS), sweeps=1), frames=4, est_bytes=0, exposure=[])
    bad['groups'].append(row)
    rep = C.check_plan(bad)
    assert not rep['ok'] and any('dev_estimate' in p for p in rep['problems'])
    assert C.fetch_refusal(row) == 'dev_estimate group: never fetched in this build'
    ok_row = next(g for g in plan['groups'] if g['role'] == 'train')
    assert C.fetch_refusal(ok_row) is None
    assert 'bucket mismatch' in C.fetch_refusal(dict(ok_row, bucket=(ok_row['bucket']+1) % 80))


LOG1 = '0a1b2c3d-0000-4000-8000-000000000001'      # AV2 log ids are UUIDs (canonicalised by the scan)
LOG2 = '0a1b2c3d-0000-4000-8000-000000000002'


def test_scan_exposure(tmp_path):
    r = tmp_path/'r'
    (r/'s7').mkdir(parents=True)
    (r/'s7'/'groups.json').write_text(json.dumps([{'dataset': 'ARKitScenes', 'scene': '123', 'role': 'dev'},
                                                  {'dataset': 'SUNRGBD', 'scene': 'kv1/x'}]))
    (r/'s4').mkdir()
    (r/'s4'/'Taskonomy.json').write_text(json.dumps({'dataset': 'Taskonomy', 'frames': [{'scene': 'bldg', 'hw': [512, 512]}]}))
    (r/'res.csv').write_text(f'family,group,x\nAV2Side,{LOG1},0\nBooster,toilet,1\n')
    (r/'led.jsonl').write_text('{"dataset": "av2", "group": "%s", "bucket": "dev"}\nnot json\n' % LOG2)
    (r/'vod_cohort_plan.json').write_text(json.dumps([{'dataset': 'ARKitScenes', 'group': '999'}]))
    (r/'VOD-E001_x').mkdir()
    (r/'VOD-E001_x'/'per_image.csv').write_text('dataset,group\nARKitScenes,888\n')
    other = tmp_path/'other'
    other.mkdir()
    (other/'g.json').write_text(json.dumps({'dataset': 'ARKitScenes', 'scene': '777'}))
    os.symlink(other, r/'linked')
    found, sources = C.scan_exposure([r], base=tmp_path)
    assert set(found) == {('ARKitScenes', '123'), ('Taskonomy', 'bldg'), ('Argoverse2', LOG1), ('Argoverse2', LOG2)}
    assert found[('ARKitScenes', '123')] == {'r/s7/groups.json[role=dev]'}
    assert found[('Argoverse2', LOG2)] == {'r/led.jsonl[role=dev]', 'r/led.jsonl[id-pattern]'}
    assert any(s['path'] == 'r/res.csv' for s in sources)


# ----------------------------------------------------------------------------------------------------------------
# offline fetch (fake readers) and conversion
# ----------------------------------------------------------------------------------------------------------------
class FakeDS:
    def __init__(self, family, exclude=()):
        self.family, self.exclude, self.fetched, self.cleaned = family, set(exclude), [], []

    def fetch(self, group):
        self.fetched.append(group.scene)
        k = group.info.get('per_group') or group.info['sweeps']*len(group.info['cams'])
        group.items = [Item(self.family, group.scene, f'f{j}', {'j': j}) for j in range(k)]

    def load(self, item):
        rng = np.random.default_rng(int(hashlib.sha256(item.rel.encode()).hexdigest()[:8], 16))
        H, W = 12, 16
        rgb = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        valid = rng.random((H, W)) > (0.99 if (item.scene, item.frame) in self.exclude else 0.3)
        depth = np.where(valid, rng.uniform(0.5, 10.0, (H, W)), 0).astype(np.float32)
        K = DI.K_from_vector([20.0, 21.0, (W-1)/2, (H-1)/2])
        s = DI.DepthSample(rgb=rgb, depth=depth, valid=valid, K=K, dataset=self.family, scene=item.scene,
                           sample_id=f'{self.family}/{item.rel}', gt_source='lidar', split='train', exposure='training')
        return s, {}

    def cleanup(self, group):
        self.cleaned.append(group.scene)


def test_fetch_offline_end_to_end(tmp_path):
    plan = synth_plan()
    first_ark = next(g for g in plan['groups'] if g['dataset'] == 'ARKitScenes' and g['role'] == 'train')
    fakes = {'ARKitScenes': FakeDS('ARKitScenes', exclude={(first_ark['group'], 'f0')}), 'Argoverse2': FakeDS('Argoverse2')}
    b = budget(tmp_path, 10**9)
    kw = dict(families=['ARKitScenes', 'Argoverse2'], roles=['dev_select', 'train'], caps={'ARKitScenes': 10**8, 'Argoverse2': 10**8},
              layout='native', out_root=tmp_path/'data', state_dir=tmp_path/'done', budget=b, exp=tmp_path/'exp',
              get_reader=lambda fam: fakes[fam], log=lambda *a: None)
    (tmp_path/'exp').mkdir()
    res = C.run_fetch(plan, workers=2, **kw)
    assert not res['stopped'] and all(r['status'] == 'ok' for r in res['results'])
    planned = sum(g['frames'] for g in plan['groups'])
    statuses = [f['status'] for f in res['frames']]
    assert len(statuses) == planned and statuses.count('excluded') == 1 and statuses.count('ok') == planned-1
    assert len(res['ok_frames']) == planned-1
    assert sorted(fakes['ARKitScenes'].cleaned) == sorted(fakes['ARKitScenes'].fetched)
    for f in res['ok_frames']:
        assert f['role'] in C.FETCHABLE and f['id'] == C.frame_id_of(f['dataset'], f['group'], f['frame'])
        with np.load(tmp_path/'data'/f['npz']) as z:
            assert set(z.files) == {'rgb', 'depth', 'valid', 'K', 'K_rgb', 'k'}
            assert z['rgb'].dtype == np.uint8 and z['rgb'].shape == (12, 16, 3)
            assert z['depth'].dtype == np.float32 and (z['depth'][~z['valid']] == 0).all() and (z['depth'][z['valid']] > 0).all()
            assert np.allclose(z['K'], [[20.0, 0, 7.5], [0, 21.0, 5.5], [0, 0, 1]])
            assert np.allclose(z['k'][0, 2], 8.0/16) and hashlib.sha256(z['depth'].tobytes()).hexdigest() == f['label_sha256']
    rep = C.check_plan(plan, res['ok_frames'], data_root=tmp_path/'data', verify_npz=True)
    assert rep['ok'], rep['problems']
    assert (tmp_path/'exp'/'frames.partial.jsonl').is_file() and (tmp_path/'exp'/'per_image.partial.csv').is_file()
    n_fetched = len(fakes['Argoverse2'].fetched)
    again = C.run_fetch(plan, workers=1, **kw)                   # resumable: nothing is fetched twice
    assert all(r['status'] == 'done_before' for r in again['results']) and len(fakes['Argoverse2'].fetched) == n_fetched
    assert [f['id'] for f in again['ok_frames']] == [f['id'] for f in res['ok_frames']]
    with pytest.raises(PermissionError):
        C.run_fetch(plan, workers=1, **dict(kw, roles=['dev_estimate']))


def test_fetch_family_guard_stops_family(tmp_path):
    plan = synth_plan()

    class Charging(FakeDS):
        def __init__(self, family, budget, cap):
            super().__init__(family)
            self.b, self.cap = budget, cap

        def fetch(self, group):
            self.b.charge(1000, family=self.family, family_cap=self.cap, kind='data')
            super().fetch(group)
    b = budget(tmp_path, 10**9)
    fakes = {'Argoverse2': Charging('Argoverse2', b, 2500)}
    res = C.run_fetch(plan, families=['Argoverse2'], roles=['dev_select', 'train'], caps={'Argoverse2': 2500}, layout='native',
                      out_root=tmp_path/'data', state_dir=tmp_path/'done', budget=b, workers=1,
                      get_reader=lambda fam: fakes[fam], log=lambda *a: None)
    st = [r['status'] for r in res['results']]
    assert st[:2] == ['ok', 'ok'] and st[2] == 'failed' and set(st[3:]) <= {'not_run'}
    assert b.used('Argoverse2') == 2000 and 'Argoverse2' in res['stopped']


def cli(*args):
    return C.main(len(args)+1, 'cohort', *args)


def write_licence(data: Path, datasets=('ARKitScenes', 'Argoverse2', 'Taskonomy')) -> Path:
    data.mkdir(parents=True, exist_ok=True)
    p = data/'LICENCES_ACCEPTED.json'
    p.write_text(json.dumps(dict(accepted_by_owner_at='2026-12-24T00:00:00Z', datasets=list(datasets), host='test')))
    return p


def redirect_paths(tmp_path, monkeypatch) -> Path:
    import tempfile
    scratch = tmp_path/'scratch'
    for name, value in dict(SCRATCH=scratch, ROOT=scratch/'vod', WEIGHTS=scratch/'vod'/'weights', DATA=scratch/'vod'/'data',
                            RAW=scratch/'vod'/'raw', CACHE=scratch/'vod'/'cache', TMP=scratch/'vod'/'cache'/'tmp',
                            LEDGER=scratch/'vod'/'downloads.jsonl', MANIFESTS=tmp_path/'manifests',
                            EXPERIMENTS=tmp_path/'exps').items():
        monkeypatch.setattr(A, name, value)
    monkeypatch.setattr(A, 'MIN_FREE', 0)
    monkeypatch.setattr(C, 'PLAN_PATH', tmp_path/'manifests'/'vod_cohort_plan.json')
    monkeypatch.setattr(C, 'STATE', scratch/'vod'/'raw'/'done')
    for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR'):
        monkeypatch.setenv(k, os.environ.get(k, ''))
    monkeypatch.setattr(tempfile, 'tempdir', tempfile.tempdir)
    return scratch


def test_cli_plan_fetch_check_offline(tmp_path, monkeypatch, capsys):
    """The lead's three commands end to end, with paths redirected to tmp and fake listings/readers (no network)."""
    import tempfile
    scratch = tmp_path/'scratch'
    for name, value in dict(SCRATCH=scratch, ROOT=scratch/'vod', WEIGHTS=scratch/'vod'/'weights', DATA=scratch/'vod'/'data',
                            RAW=scratch/'vod'/'raw', CACHE=scratch/'vod'/'cache', TMP=scratch/'vod'/'cache'/'tmp',
                            LEDGER=scratch/'vod'/'downloads.jsonl', MANIFESTS=tmp_path/'manifests',
                            EXPERIMENTS=tmp_path/'exps').items():
        monkeypatch.setattr(A, name, value)
    monkeypatch.setattr(A, 'MIN_FREE', 0)
    monkeypatch.setattr(C, 'PLAN_PATH', tmp_path/'manifests'/'vod_cohort_plan.json')
    monkeypatch.setattr(C, 'STATE', scratch/'vod'/'raw'/'done')
    for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR'):
        monkeypatch.setenv(k, os.environ.get(k, ''))
    monkeypatch.setattr(tempfile, 'tempdir', tempfile.tempdir)
    fakes = {f: FakeDS(f) for f in ('ARKitScenes', 'Argoverse2')}
    monkeypatch.setattr(C, 'readers', lambda family, budget, family_cap, purpose='data': fakes[family])
    monkeypatch.setattr(C, 'list_family', lambda fam, ds: (synth(fam, 600), [c['group'] for c in synth(fam, 600)], set(), {}))
    monkeypatch.setattr(C, 'scan_exposure', lambda roots, base=A.REPO, extra=(): ({}, []))
    small = ['--set', 'ARKitScenes.dev_frames=6', '--set', 'ARKitScenes.train_frames=8',
             '--set', 'Argoverse2.dev_frames=4', '--set', 'Argoverse2.train_frames=4']
    exps = tmp_path/'exps'
    rc = cli('plan', '--exp-dir', str(exps/'VOD-E900_plan'), '--families', 'ARKitScenes,Argoverse2', *small)
    assert rc == 2 and not (tmp_path/'manifests'/'vod_cohort_plan.json').exists()   # licence gate (E002 (c))
    assert json.loads((exps/'VOD-E900_plan'/'summary.json').read_text())['status'] == 'blocked'
    assert json.loads((exps/'VOD-E900_plan'/'exit.json').read_text())['exit'] == 2
    write_licence(scratch/'vod'/'data')
    rc = cli('plan', '--exp-dir', str(exps/'VOD-E901_plan'), '--families', 'ARKitScenes,Argoverse2', *small)
    assert rc == 0, capsys.readouterr().out[-2000:]
    plan = json.loads((tmp_path/'manifests'/'vod_cohort_plan.json').read_text())
    assert plan['complete'] and plan['families']['Taskonomy']['status'] == 'not run'
    assert (tmp_path/'manifests'/'vod_cohort_plan.candidates.jsonl').is_file()
    xdoc = json.loads((tmp_path/'manifests'/'vod_cohort_plan.exposure.json').read_text())
    assert xdoc['list_sha256'] == plan['exposure']['list_sha256'] and plan['licence']['sha256']
    assert all(g['frames'] <= C.MAX_FRAMES_PER_GROUP for g in plan['groups'])
    planned_frames = sum(g['frames'] for g in plan['groups'])
    for f in ('command.txt', 'config.json', 'environment.json', 'stdout.txt', 'stderr.txt', 'summary.json', 'plan.json', 'per_group.csv'):
        assert (exps/'VOD-E901_plan'/f).is_file(), f
    env = json.loads((exps/'VOD-E901_plan'/'environment.json').read_text())
    assert env['git_head'] and env['code_identity'] and 'cohort.py' in env['vodepth_sha256']['files']
    rc = cli('plan', '--exp-dir', str(exps/'VOD-E902_plan'), '--families', 'ARKitScenes')
    assert rc == 2                                                # frozen plan is never overwritten
    rc = cli('fetch', '--exp-dir', str(exps/'VOD-E903_fetch'), '--workers', '1')     # default layout: native
    assert rc == 0, capsys.readouterr().out[-2000:]
    summary = json.loads((exps/'VOD-E903_fetch'/'summary.json').read_text())
    assert summary['status'] == 'complete' and summary['check']['ok'] and summary['frames_ok'] == planned_frames
    assert json.loads((exps/'VOD-E903_fetch'/'exit.json').read_text())['exit'] == 0
    frames = (scratch/'vod'/'data'/'native'/'frames.jsonl').read_text().splitlines()
    assert len(frames) == planned_frames and (exps/'VOD-E903_fetch'/'per_image.csv').is_file()
    rc = cli('check', '--exp-dir', str(exps/'VOD-E904_check'), '--verify-npz')
    assert rc == 0
    rc = cli('fetch', '--exp-dir', str(exps/'VOD-E905_fetch'), '--roles', 'dev_estimate')
    assert rc == 2
    with pytest.raises(ValueError):
        cli('check', '--exp-dir', str(exps/'bad_name'))


def test_convert_s7_layout(tmp_path):
    pytest.importorskip('torch')
    ds = FakeDS('ARKitScenes')
    item = Item('ARKitScenes', '400001', 'f0', {})
    s, _ = ds.load(item)
    s = DI.resize(s, 48, 64)
    row = dict(dataset='ARKitScenes', group='400001', bucket=C.bucket_of('ARKitScenes', '400001'),
               role=C.role_of(C.bucket_of('ARKitScenes', '400001')), exposure=[])
    rec = C.convert(s, row, item, 's7', tmp_path)
    assert rec['rgb_hw'] == [672, 896] and rec['label_hw'] == [288, 384] and rec['s7_z_sha256']
    with np.load(tmp_path/rec['npz']) as z:
        assert z['rgb'].shape == (672, 896, 3) and z['depth'].shape == (288, 384)
        K = DI.resize(s, 288, 384).K
        expect = np.array([[K[0, 0]/384, 0, (K[0, 2]+.5)/384], [0, K[1, 1]/288, (K[1, 2]+.5)/288], [0, 0, 1]])
        assert np.allclose(z['k'], expect, atol=1e-6) and np.allclose(z['K'], K, atol=1e-4)
        assert (z['depth'][~z['valid']] == 0).all()


# ----------------------------------------------------------------------------------------------------------------
# review regressions (adversarial review, 2026-12-24)
# ----------------------------------------------------------------------------------------------------------------
class NoNetwork(BaseAdapter):
    def send(self, request, **kw):
        raise AssertionError(f'unexpected request {request.url}')

    def close(self):
        pass


def test_download_completes_from_full_part_without_request(tmp_path):
    data = b'w'*1000
    dest = tmp_path/'scratch'/'vod'/'weights'/'m.pt'
    dest.parent.mkdir(parents=True)
    dest.with_name('m.pt.part').write_bytes(data)          # interrupted after the last byte, before the rename
    b = budget(tmp_path, 10**6)
    s = requests.Session()
    s.mount('https://', NoNetwork())
    out = A.download('https://example.org/m.pt', dest, purpose='t', expected=1000, exact=True,
                     sha256=hashlib.sha256(data).hexdigest(), budget=b, session=s, root=tmp_path/'scratch'/'vod')
    assert dest.read_bytes() == data and out['downloaded'] == 0 and b.used() == 0
    assert [e['kind'] for e in b.entries()] == ['complete'] and b.entries()[0]['completed_from_part']


def test_download_unknown_size_part_completed_by_416(tmp_path):
    data = b'u'*700
    dest = tmp_path/'scratch'/'vod'/'weights'/'d.pth'
    dest.parent.mkdir(parents=True)
    dest.with_name('d.pth.part').write_bytes(data)
    b = budget(tmp_path, 10**6)
    s = requests.Session()
    mount(s, {'https://example.org/d.pth': (416, {'Content-Range': 'bytes */700'}, b'')})
    out = A.download('https://example.org/d.pth', dest, purpose='t', expected=1000, budget=b, session=s,
                     root=tmp_path/'scratch'/'vod')
    assert dest.read_bytes() == data and out['downloaded'] == 0 and b.used() == 0
    dest.unlink()
    dest.with_name('d.pth.part').write_bytes(data)
    s = requests.Session()
    mount(s, {'https://example.org/d.pth': (416, {'Content-Range': 'bytes */900'}, b'')})
    with pytest.raises(A.HTTPStatusError):                   # the server disagrees: never renamed
        A.download('https://example.org/d.pth', dest, purpose='t', expected=1000, budget=b, session=s,
                   root=tmp_path/'scratch'/'vod')
    assert not dest.exists() and b.used() == 0


def tmp_asset(tmp_path, data, **kw):
    return A.Asset(name='t', url='https://example.org/a/model.pt', path=tmp_path/'scratch'/'vod'/'weights'/'t.pt',
                   size=len(data), estimate=len(data), sha256=hashlib.sha256(data).hexdigest(), purpose='test',
                   source='test', **kw)


def test_ensure_asset_mirror_only_after_4xx(tmp_path, monkeypatch):
    data = b'm'*500
    monkeypatch.setattr(A, 'ROOT', tmp_path/'scratch'/'vod')
    asset = tmp_asset(tmp_path, data, mirrors=('https://example.org/b/model.pt',))
    monkeypatch.setitem(A.ASSETS, 't', asset)
    b = budget(tmp_path, 10**6)
    s = requests.Session()
    mount(s, {asset.url: (404, {}, b''), asset.mirrors[0]: (200, {'Content-Length': '500'}, data)})
    out = A.ensure_asset('t', budget=b, session=s)
    assert out['url'] == asset.mirrors[0] and asset.path.read_bytes() == data and b.used() == 500
    assert [e['kind'] for e in b.entries()] == ['mirror', 'weights', 'complete']
    asset.path.unlink()
    b2 = budget(tmp_path/'b2', 10**6)
    s = requests.Session()
    mount(s, {asset.url: (503, {}, b''), asset.mirrors[0]: (200, {'Content-Length': '500'}, data)})
    with pytest.raises(A.HTTPStatusError):                   # a server error is not silently moved to another host
        A.ensure_asset('t', budget=b2, session=s)
    assert b2.used() == 0 and not asset.path.exists()


def test_inside_rejects_symlinked_subfolder(tmp_path):
    root = tmp_path/'root'
    root.mkdir()
    outside = tmp_path/'outside'
    outside.mkdir()
    os.symlink(outside, root/'weights')
    assert A._inside(root/'new'/'x.pt', root)               # a not-yet-created folder inside the root is fine
    assert not A._inside(root/'weights'/'x.pt', root)
    assert not A._inside(root/'..'/'outside'/'x.pt', root)
    with pytest.raises(PermissionError):
        A.download('https://example.org/x', root/'weights'/'x.pt', purpose='t', expected=10, budget=budget(tmp_path, 100),
                   root=root)
    assert not list(outside.iterdir())


def test_default_checkpoint_prefers_size_matched_reuse_copy(tmp_path):
    data = b'c'*64
    good, bad = tmp_path/'good.pt', tmp_path/'bad.pt'
    good.write_bytes(data)
    bad.write_bytes(data[:10])
    asset = tmp_asset(tmp_path, data, reuse=(bad, good))
    assert A.default_checkpoint(asset) == good
    assert A.default_checkpoint(tmp_asset(tmp_path, data, reuse=(bad,))) == asset.path
    asset.path.parent.mkdir(parents=True)
    asset.path.write_bytes(data)
    assert A.default_checkpoint(asset) == asset.path


def test_budget_reads_never_create_the_ledger_and_are_locked(tmp_path):
    import threading
    b = A.Budget(ledger=tmp_path/'absent'/'ledger.jsonl', cap=10**9, scratch=tmp_path, disk_cap=None, min_free=None)
    assert b.used() == 0 and b.by_family() == {} and not (tmp_path/'absent').exists()
    errors = []

    def writer():
        for _ in range(150):
            b.charge(7, family='F', check_disk=False, kind='data', pad='x'*2000)

    def reader():
        try:
            for _ in range(150):
                b.used('F')
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=writer) for _ in range(2)]+[threading.Thread(target=reader) for _ in range(2)]
    for th in ts:
        th.start()
    for th in ts:
        th.join()
    assert not errors and b.used('F') == 2*150*7


def test_experiment_records_exit_status_and_traceback(tmp_path):
    with A.Experiment(tmp_path/'e1', ['x'], {}) as e:
        e.rc = 3
    rec = json.loads((tmp_path/'e1'/'exit.json').read_text())
    assert rec['exit'] == 3
    with pytest.raises(RuntimeError):
        with A.Experiment(tmp_path/'e2', ['x'], {}):
            raise RuntimeError('boom-1234')
    rec = json.loads((tmp_path/'e2'/'exit.json').read_text())
    assert rec['exit'] == 'exception' and 'boom-1234' in rec['error']
    assert 'boom-1234' in (tmp_path/'e2'/'stderr.txt').read_text()
    kinds = [json.loads(line).get('kind') for line in (tmp_path/'e2'/'invocations.jsonl').read_text().splitlines()]
    assert kinds[-1] == 'exit'


def test_scan_exposure_finds_positional_site_suffix_and_id_records(tmp_path):
    r = tmp_path/'r'
    r.mkdir()
    u1, u2, u3 = (f'0a1b2c3d-0000-4000-8000-00000000001{i}' for i in range(3))
    (r/'k23.json').write_text(json.dumps({'seen': [['ARKitScenes', '381644', '381644/41069048_5028.590'],
                                                    ['Argoverse2', u1, f'{u1}/ring_front_center_1'],
                                                    ['MetricScenes-video', 'Angkor_Wat', 'x/1_f87']]}))
    (r/'preds.jsonl').write_text(json.dumps({'id': '381649/41069046_2911.127', 'family': 'ARKitScenes', 'site': '381649'})+'\n')
    (r/'places.jsonl').write_text(json.dumps({'dfam': 'ARKitScenes', 'dscene': '482761', 'obj': 'a_0'})+'\n')
    (r/'leaks.json').write_text(json.dumps({'source': 'x', 'ARKitScenes_poster_views': {'gate': ['381658/41069025_589.761']},
                                            'AV2_logs': [u2]}))
    (r/'notes.md').write_text(f'Argoverse 2 log {u3} and ARKit raw/Training/400123/41000000_3d.ply\n')
    (r/'recount.txt').write_text('frame 400777/42000000_12.5 kept\n')
    (r/'unrelated.md').write_text('no dataset mentioned: 0a1b2c3d-0000-4000-8000-000000000099\n')
    (r/'VOD-PREREG.md').write_text('ARKit 400999/42000000_1.0\n')
    found, _ = C.scan_exposure([r], base=tmp_path)
    want = {('ARKitScenes', g) for g in ('381644', '381649', '482761', '381658', '400123', '400777')}
    want |= {('Argoverse2', u) for u in (u1, u2, u3)}
    assert want <= set(found), want-set(found)
    assert ('Argoverse2', '0a1b2c3d-0000-4000-8000-000000000099') not in found
    assert ('ARKitScenes', '400999') not in found                      # this build's own records are skipped
    assert not any(f == 'Taskonomy' for f, _ in found) and not any(g == 'Angkor_Wat' for _, g in found)


def test_licence_gate(tmp_path):
    with pytest.raises(C.LicenceMissing):
        C.licence_record(['ARKitScenes'], data=tmp_path)
    real = write_licence(tmp_path/'real', datasets=('ARKitScenes',))
    rec = C.licence_record(['ARKitScenes'], data=tmp_path/'real')
    assert rec['sha256'] == A.sha256_file(real)
    with pytest.raises(C.LicenceMissing):
        C.licence_record(['ARKitScenes', 'Taskonomy'], data=tmp_path/'real')
    (tmp_path/'link').mkdir()
    os.symlink(real, tmp_path/'link'/'LICENCES_ACCEPTED.json')
    with pytest.raises(C.LicenceMissing):
        C.licence_record(['ARKitScenes'], data=tmp_path/'link')


def test_cli_refuses_without_licence_or_with_unknown_family(tmp_path, monkeypatch):
    redirect_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(C, 'readers', lambda *a, **k: pytest.fail('no reader may be built'))
    monkeypatch.setattr(C, 'scan_exposure', lambda *a, **k: pytest.fail('no scan before the gate'))
    assert cli('plan', '--exp-dir', str(tmp_path/'exps'/'VOD-E950_plan')) == 2
    write_licence(A.DATA)
    assert cli('plan', '--exp-dir', str(tmp_path/'exps'/'VOD-E951_plan'), '--families', 'ARKitScenes,NYU') == 2
    s = json.loads((tmp_path/'exps'/'VOD-E951_plan'/'summary.json').read_text())
    assert s['status'] == 'blocked' and 'unknown families' in s['reason']


def test_policy_and_defaults_match_prereg():
    assert C.FETCH_DEFAULT == C.FAMILIES and C.LAYOUT_DEFAULT == 'native'
    for fam in ('ARKitScenes', 'Argoverse2'):
        p = C.POLICY[fam]
        assert (p['dev_frames'], p['dev_per_group'], p['train_frames'], p['train_per_group'], p['max_per_group'],
                p['fixed']) == (80, 4, 100, 4, 4, True)
    assert C.POLICY['Taskonomy']['dev_frames'] == 48 and C.POLICY['Taskonomy']['max_per_group'] == 4
    with pytest.raises(ValueError):
        C.apply_overrides(C.POLICY, ['ARKitScenes.max_per_group=8'])
    ark = C.plan_family('ARKitScenes', synth('ARKitScenes', 900), exposure={}, policy=C.POLICY['ARKitScenes'])[0]
    assert ark['picks']['dev_select']['groups'] == 20 and ark['picks']['dev_select']['frames'] == 80
    assert ark['picks']['train']['groups'] == 25 and ark['picks']['train']['frames'] == 100


def test_trim_to_caps_drops_whole_groups_in_reverse_hash_order():
    groups = [dict(dataset='ARKitScenes', group=f'a{i}', role='train', rank=i, frames=4, est_bytes=100) for i in range(5)]
    groups += [dict(dataset='Argoverse2', group=f'v{i}', role='train', rank=i, frames=4, est_bytes=100) for i in range(4)]
    groups += [dict(dataset='Taskonomy', group='t0', role='dev_select', rank=0, frames=4, est_bytes=50)]
    kept, dropped = C.trim_to_caps(groups, caps={'train': 550, 'dev_select': 600})
    # most picks first (ARKit 5 vs AV2 4), ties to the earlier family in FAMILIES, last hash rank first
    assert [(d['dataset'], d['group']) for d in dropped] == [('ARKitScenes', 'a4'), ('ARKitScenes', 'a3'),
                                                             ('Argoverse2', 'v3'), ('ARKitScenes', 'a2')]
    assert sum(g['est_bytes'] for g in kept if g['role'] == 'train') <= 550 and len(kept) == 6
    assert all(d['reason'].startswith('role cap') for d in dropped)


def test_check_plan_flags_over_cap_and_exposed_dev_estimate():
    plan = synth_plan()
    assert C.check_plan(plan)['ok']
    bad = copy.deepcopy(plan)
    next(g for g in bad['groups'] if g['role'] == 'train')['est_bytes'] = C.ROLE_CAP['train']+1
    rep = C.check_plan(bad)
    assert not rep['ok'] and any('role cap' in p for p in rep['problems'])
    bad = copy.deepcopy(plan)
    sec = bad['families']['ARKitScenes']
    sec.setdefault('exposed_dev_groups', {})['dev_estimate'] = [sec['dev_estimate_groups'][0]]
    rep = C.check_plan(bad)
    assert not rep['ok'] and any('exposed group listed as dev_estimate' in p for p in rep['problems'])


def test_fetch_refuses_unsafe_ids():
    row = next(g for g in synth_plan()['groups'] if g['dataset'] == 'ARKitScenes' and g['role'] == 'train')
    assert C.fetch_refusal(row) is None
    assert 'unsafe id' in C.fetch_refusal(dict(row, info=dict(row['info'], video='../../x')))
    assert 'unsafe id' in C.fetch_refusal(dict(row, group='../400001'))


def test_stale_frame_cache_is_removed(tmp_path):
    class DS:
        raw = tmp_path/'raw'
    log = '0a1b2c3d-0000-4000-8000-000000000123'
    d = DS.raw/'av2'/log
    (d/'cameras'/'ring_front_center').mkdir(parents=True)
    (d/'lidar').mkdir()
    items = [['ring_front_center_5', {'cam': 'ring_front_center', 'cam_ts': 5, 'lidar_ts': 4}]]
    (d/'frames.json').write_text(json.dumps(items))
    row = dict(dataset='Argoverse2', group=log, info=dict(cams=['ring_front_center'], sweeps=1, split='train'))
    assert C.stale_frame_cache(row, DS()) == str(d/'frames.json') and not (d/'frames.json').exists()
    (d/'frames.json').write_text(json.dumps(items))
    (d/'cameras'/'ring_front_center'/'5.jpg').write_bytes(b'j')
    (d/'lidar'/'4.feather').write_bytes(b'f')
    assert C.stale_frame_cache(row, DS()) is None and (d/'frames.json').is_file()       # complete cache is kept
    assert C.stale_frame_cache(dict(row, info=dict(row['info'], cams=['ring_rear_left'])), DS()) is not None
    t = DS.raw/'taskonomy'/'bldg'
    t.mkdir(parents=True)
    (t/'frames.json').write_text(json.dumps([['point_1_view_0', [1, 0], 1.0]]))
    trow = dict(dataset='Taskonomy', group='bldg', info=dict(per_group=4))
    assert C.stale_frame_cache(trow, DS()) is not None and not (t/'frames.json').exists()
    other = tmp_path/'other.json'
    other.write_text('[]')
    os.symlink(other, t/'frames.json')
    with pytest.raises(PermissionError):
        C.stale_frame_cache(trow, DS())
    assert other.is_file()


def test_fetch_order_dev_select_first_and_progress_log_failure_is_harmless(tmp_path):
    plan = synth_plan()
    fake = FakeDS('Argoverse2')

    def bad_log(*a):
        raise OSError('log sink gone')
    res = C.run_fetch(plan, families=['Argoverse2'], roles=['train', 'dev_select'], caps={'Argoverse2': 10**8},
                      layout='native', out_root=tmp_path/'data', state_dir=tmp_path/'done', budget=budget(tmp_path, 10**9),
                      workers=1, get_reader=lambda fam: fake, log=bad_log)
    roles = [r['row']['role'] for r in res['results']]
    assert roles == sorted(roles, key=C.FETCHABLE.index) and roles[0] == 'dev_select'
    assert all(r['status'] == 'ok' for r in res['results'])
    assert all('licence' in f for f in res['ok_frames'])
