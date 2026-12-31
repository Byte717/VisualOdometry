"""Tests of the VOD-E034 driver.  No network, no model load, no forward pass.  Everything written goes to tmp_path.

Tests that need the repository (cohort tool, frozen list, E033 outputs; read only) use E034_REPO, or the first parent
of this file that holds it, and are skipped without it.
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DRIVER = HERE.parent
sys.path.insert(0, str(DRIVER))

import e034lib as L  # noqa: E402
import fetch_e034 as FE  # noqa: E402
import g34c_check as GC  # noqa: E402
import plan_e034 as PL  # noqa: E402
import read_e034 as RE  # noqa: E402
import verdicts_e034 as V  # noqa: E402


def _find_repo():
    try:
        return L.repo_root()
    except L.Hold:
        return None


REPO = _find_repo()
needs_repo = pytest.mark.skipif(REPO is None, reason='repository not found (set E034_REPO)')


def fake_repo(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'research_reset' / 'vodepth').mkdir(parents=True)
    (repo / L.CAMPAIGN_REL / 'experiments').mkdir(parents=True)
    return repo.resolve()


# ------------------------------------------------------------------------------------------------ frozen list
def frozen_doc(n_ark=3, n_av=2, reserve=3):
    fam = {}
    for name, n in (('ARKitScenes', n_ark), ('Argoverse2', n_av)):
        fam[name] = dict(primary_n=n, order=[dict(group=f'{name}-{i}', bucket=1, in_a1_list=i % 2 == 0)
                                             for i in range(n + reserve)])
    return dict(families=fam)


def test_frozen_refuses_wrong_sha(tmp_path):
    p = tmp_path / 'f.json'
    p.write_text(json.dumps(frozen_doc()))
    with pytest.raises(L.CheckFailed, match='refusing'):
        L.load_frozen(p)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert L.load_frozen(p, expected_sha=sha, check_design=False)['families']
    with pytest.raises(L.CheckFailed, match='primary_n'):
        L.load_frozen(p, expected_sha=sha)


@needs_repo
def test_real_frozen_list_matches_registration():
    doc = L.load_frozen(L.Paths(REPO).frozen)
    for fam, total, a1 in (('ARKitScenes', 395, 176), ('Argoverse2', 368, 138)):
        sec = doc['families'][fam]
        assert len(sec['order']) == total
        assert sum(e['in_a1_list'] for e in sec['order'][:sec['primary_n']]) == a1


# ------------------------------------------------------------------------------------------------ replacement
ORDER = list('abcdefgh')       # primary a b c d, reserve e f g h


def bad(*groups):
    return {g: dict(stage='plan', reason=f'bad {g}') for g in groups}


def test_select_no_failure():
    assert L.select_with_replacement(ORDER, 4, 3, {}) == (list('abcd'), [])


def test_select_next_reserve_in_order_and_chain():
    sel, rec = L.select_with_replacement(ORDER, 4, 3, bad('d', 'b', 'e'))
    assert [(r['out'], r['in']) for r in rec] == [('b', 'e'), ('d', 'f'), ('e', 'g')]
    assert sel == list('acfg')
    assert L.check_replacements(ORDER, 4, 3, rec, sel) == []


def test_select_cap_gives_shortfall():
    sel, rec = L.select_with_replacement(ORDER, 4, 1, bad('a', 'b'))
    assert [(r['out'], r['in']) for r in rec] == [('a', 'e'), ('b', None)]
    assert sel == list('cde')
    assert L.check_replacements(ORDER, 4, 1, rec, sel) == []


def test_select_reserve_exhausted():
    sel, rec = L.select_with_replacement(list('abc'), 2, 5, bad('a', 'b'))
    assert [(r['out'], r['in']) for r in rec] == [('a', 'c'), ('b', None)]
    assert sel == ['c']


def test_select_keeps_earlier_decisions():
    _, first = L.select_with_replacement(ORDER, 4, 3, bad('c'))
    sel, rec = L.select_with_replacement(ORDER, 4, 3, bad('c', 'a', 'e'), first)
    assert rec[:1] == first
    assert [(r['out'], r['in']) for r in rec] == [('c', 'e'), ('a', 'f'), ('e', 'g')]
    assert sel == list('bdfg')


def test_check_replacements_violations():
    sel, rec = L.select_with_replacement(ORDER, 4, 3, bad('b'))
    skipped = [dict(rec[0], **{'in': 'f'})]
    assert any('in order' in v for v in L.check_replacements(ORDER, 4, 3, skipped, list('acdf')))
    assert any('maximum' in v for v in L.check_replacements(ORDER, 4, 0, rec, sel))
    assert any('differ' in v for v in L.check_replacements(ORDER, 4, 3, rec, list('abcd')))
    short = [dict(out='b', stage='plan', reason='x', **{'in': None})]
    assert any('reserve groups remained' in v for v in L.check_replacements(ORDER, 4, 3, short, list('acd')))


# ------------------------------------------------------------------------------------------------ exclusions
def test_exclusion_violations():
    cand = {('F', g): dict(exposed=g != 'u', role='train') for g in ('ok', 'u', 'n', 'e', 'v', 'd')}
    args = dict(candidates=cand, native={('F', 'n')}, e033={('F', 'e')},
                locked=lambda f, g: 'V6' if g == 'v' else None, bucket=lambda f, g: 85 if g == 'd' else 3)
    assert L.exclusion_violations([('F', 'ok')], **args) == []
    for group, word in (('u', 'exposed flag'), ('n', 'native'), ('e', 'E033'), ('v', 'V6-locked'),
                        ('d', 'not a train bucket'), ('zz', 'not in the candidate table')):
        v = L.exclusion_violations([('F', group)], **args)
        assert len(v) == 1 and word in v[0], (group, v)


def test_frame_violations():
    groups = {('ARKitScenes', 'a'): 2, ('Argoverse2', 'b'): 1}

    def fr(i, fam, g, frame='x'):
        return dict(id=i, dataset=fam, group=g, role='train', split='train', frame=frame)
    good = [fr('1', 'ARKitScenes', 'a'), fr('2', 'Argoverse2', 'b', 'ring_front_left_5')]
    v, short = GC.frame_violations(good, groups)
    assert v == [] and short == [dict(dataset='ARKitScenes', group='a', planned=2, ok=1)]
    v, _ = GC.frame_violations([fr('1', 'Argoverse2', 'b', 'ring_side_left_5'), fr('1', 'ARKitScenes', 'zz')], groups)
    assert any('first camera' in x for x in v) and any('duplicate' in x for x in v)
    assert any('not in the final plan' in x for x in v) and any('not replaced' in x for x in v)


# ------------------------------------------------------------------------------------------------ caps and devices
def test_owner_cap(tmp_path):
    p = tmp_path / 'owner_caps.json'
    cap, rec = L.resolve_download_cap(p, 5_400_000_000)
    assert cap == 5_400_000_000 and rec['source'] == 'assets.DOWNLOAD_CAP'
    assert not p.exists()                                     # reading never creates it
    body = dict(download_cap=7_000_000_000, ruling='owner: raise it', recorded='2026-12-26')
    p.write_text(json.dumps(body))
    before = p.read_bytes()
    cap, rec = L.resolve_download_cap(p, 5_400_000_000)
    assert cap == 7_000_000_000 and rec['ruling'] == body['ruling'] and p.read_bytes() == before
    for broken in ('not json', '{}', json.dumps(dict(body, download_cap='7e9')), json.dumps(dict(body, ruling=''))):
        p.write_text(broken)
        with pytest.raises(L.Hold):
            L.resolve_download_cap(p, 1)


def test_driver_has_no_code_that_writes_owner_cap_or_licence():
    for name in L.DRIVER_FILES:
        for line in (DRIVER / name).read_text().splitlines():
            if 'owner_caps' in line or 'LICENCES_ACCEPTED' in line:
                assert not any(w in line for w in ('write_text', 'write_json', "open(", '>"', '> "')), (name, line)


class FakeTorch:
    __version__ = 'fake'

    def __init__(self, available=True, free=10 ** 10):
        flags = lambda: types.SimpleNamespace(allow_tf32=True)  # noqa: E731
        self.backends = types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=flags()), cudnn=flags(),
                                              mps=types.SimpleNamespace(is_available=lambda: available))
        self.version = types.SimpleNamespace(cuda='x')
        self.cuda = types.SimpleNamespace(is_available=lambda: available, get_device_name=lambda i: 'gpu',
                                          mem_get_info=lambda: (free, 2 * free))


class NoCuda:
    __version__ = 'nocuda'

    @property
    def cuda(self):
        raise AssertionError('torch.cuda touched outside the cuda branch')


def test_device_setup():
    assert L.device_setup('cpu', NoCuda())['device'] == 'cpu'
    assert L.device_setup('cpu')['device'] == 'cpu'
    t = FakeTorch()
    rec = L.device_setup('cuda', t)
    assert rec['allow_tf32_matmul'] is False and rec['allow_tf32_cudnn'] is False
    assert t.backends.cuda.matmul.allow_tf32 is False and t.backends.cudnn.allow_tf32 is False
    with pytest.raises(L.Hold):
        L.device_setup('cuda', FakeTorch(available=False))
    with pytest.raises(L.Hold):
        L.device_setup('mps', FakeTorch(available=False))
    with pytest.raises(L.Hold):
        L.device_setup('auto', t)


def test_cuda_mem_guard():
    assert L.cuda_mem_guard('mps', 'x', torch_mod=NoCuda()) is None
    assert L.cuda_mem_guard('cpu', 'x', torch_mod=NoCuda()) is None
    assert L.cuda_mem_guard('cuda', 'x', min_free=10, torch_mod=FakeTorch(free=11))['free'] == 11
    with pytest.raises(L.Hold):
        L.cuda_mem_guard('cuda', 'x', min_free=10, torch_mod=FakeTorch(free=9))


def fake_harness():
    seen = []

    def _row_namespace(manifest, device, tokens, opts):
        seen.append(device)
        if device not in ('mps', 'cpu'):
            raise SystemExit('invalid choice')
        return types.SimpleNamespace(manifest=manifest, device=device, tokens=tokens, **opts)
    return types.SimpleNamespace(_row_namespace=_row_namespace), seen


def test_patch_harness_device_fake_module():
    HA, seen = fake_harness()
    original = HA._row_namespace
    assert L.patch_harness_device(HA, 'mps') is False and HA._row_namespace is original
    assert L.patch_harness_device(HA, 'cuda') is True
    patched = HA._row_namespace
    assert L.patch_harness_device(HA, 'cuda') is True and HA._row_namespace is patched      # idempotent
    ns = HA._row_namespace('m', 'cuda', 1200, dict(limit=0))
    assert ns.device == 'cuda' and seen[-1] == 'cpu'
    assert HA._row_namespace('m', types.SimpleNamespace(type='cuda'), 1200, {}).device == 'cuda'
    assert HA._row_namespace('m', 'mps', 1200, {}).device == 'mps' and seen[-1] == 'mps'


@needs_repo
def test_patch_on_the_real_harness_parser(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO))
    from research_reset.vodepth import harness as HA
    monkeypatch.setattr(HA, '_row_namespace', HA._row_namespace)             # restored after the test
    with pytest.raises(SystemExit):
        HA._row_namespace(tmp_path / 'm', 'cuda', 1200, {})
    L.patch_harness_device(HA, 'cuda')
    ns = HA._row_namespace(tmp_path / 'm', 'cuda', 1200, dict(splits='train', row_max_minutes=180.0))
    row = HA.row_args(ns, 'vitl', 'x', tmp_path / 'out', None, 180.0, ['t'])
    assert row.device == 'cuda' and row.splits == 'train'
    for name in ('load_teacher', 'read_backbone', 'read_control', 'backbone_digest', 'count_params',
                 'head_param_names', 'code_identity', 'build_parser'):
        assert callable(getattr(HA, name))


@needs_repo
def test_vodepth_identity_is_the_registered_one(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    assert L.vodepth_identity() == L.IDENTITY


def test_assert_row_device(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(device='cuda', device_fallback=None)))
    assert L.assert_row_device(tmp_path, 'cuda')
    with pytest.raises(L.CheckFailed):
        L.assert_row_device(tmp_path, 'mps')
    (tmp_path / 'config.json').write_text(json.dumps(dict(device='cpu', device_fallback='cuda unavailable')))
    with pytest.raises(L.CheckFailed):
        L.assert_row_device(tmp_path, 'cpu')


# ------------------------------------------------------------------------------------------------ G34b, G34d, G34a
HEADER = 'id,mode,model,status,raw_absrel,s_i,focal_log_err,forward_s\n'


def write_rows(path, rows):
    path.write_text(HEADER + ''.join(','.join(map(str, r)) + '\n' for r in rows))
    return path


def test_tolerance(tmp_path):
    ref = write_rows(tmp_path / 'r.csv', [['a', 'U', 'm1', 'ok', 0.1, 0.05, 6e-8, 1.0],
                                          ['a', 'K', 'm1', 'ok', 'nan', 0.05, 6e-8, 1.0]])

    def cmp(u_raw=0.1, k_raw='nan', ferr=6e-8, status='ok', model='other', seconds=9.0):
        new = write_rows(tmp_path / 'n.csv', [['a', 'U', model, status, u_raw, 0.05, ferr, seconds],
                                              ['a', 'K', model, 'ok', k_raw, 0.05, 6e-8, seconds]])
        return L.compare_tolerance(new, ref)
    assert cmp()['passed']
    assert cmp(u_raw=0.10005)['passed']                       # 5e-4 relative
    assert cmp(u_raw=0.1002)['passed']                        # 2e-4 <= 1e-3 * 0.1002 + 1e-4 (Addendum 34.2)
    r = cmp(u_raw=0.1003)                                     # 3e-4 > 1e-3 * 0.1003 + 1e-4
    assert not r['passed'] and r['n_failing_cells'] == 1 and r['max_rel_diff']['raw_absrel'] > 1e-3
    assert cmp(ferr=-6e-8)['passed']                          # Addendum 34.2: absolute floor 1e-4 on near-zero cells
    r = cmp(ferr=2e-4)                                        # |d| = 2e-4 - 6e-8 > 1e-3 * 2e-4 + 1e-4
    assert not r['passed'] and r['n_failing_cells'] == 1
    assert cmp(u_raw=0.1 + 1e-3 * 0.1 + 0.9e-4)['passed']     # just inside rel * big + floor
    assert not cmp(u_raw=0.1 + 1e-3 * 0.11 + 1.1e-4)['passed']  # just outside
    assert not cmp(k_raw=0.1)['passed']                       # nan against a number
    assert not cmp(status='fail')['passed']                   # text column
    write_rows(tmp_path / 'short.csv', [['a', 'U', 'm', 'ok', 0.1, 0.05, 6e-8, 1.0]])
    assert not L.compare_tolerance(tmp_path / 'short.csv', ref)['passed']


@needs_repo
def test_tolerance_on_the_real_e024_row_and_the_e033_identity_row():
    P = L.Paths(REPO)
    other = P.x / 'VOD-E033_g33b_identity' / 'hyb221pkg_dev' / 'per_image.csv'
    res = L.compare_tolerance(other, P.e024_row / 'per_image.csv')
    assert res['passed'] and res['n_new'] == 312 and res['max_abs_diff'] == {}


def test_g34d(tmp_path):
    manifest = tmp_path / 'frames.jsonl'
    manifest.write_text(''.join(json.dumps(dict(id=i, split='train', role='train')) + '\n' for i in ('a', 'b')))

    def row(name, ids, status='complete', last='ok'):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        (d / 'summary.json').write_text(json.dumps(dict(status=status)))
        lines = ['id,mode,status,reason,n_excluded']
        for m in ('U', 'K', 'Kc'):
            lines += [f'{i},{m},{last if i == ids[-1] else "ok"},r,0' for i in ids]
        (d / 'per_image.csv').write_text('\n'.join(lines) + '\n')
    for n in L.ROWS:
        row(n, ['a', 'b'], last='fail')
    res = L.g34d_check(tmp_path, manifest)
    assert res['passed'] and len(res['rows'][L.ROWS[0]]['modes']['U']['failed']) == 1     # counted, not hidden
    row(L.ROWS[1], ['a'])
    assert not L.g34d_check(tmp_path, manifest)['passed']
    row(L.ROWS[1], ['a', 'b'], status='truncated_time')
    assert not L.g34d_check(tmp_path, manifest)['passed']


def test_code_event(tmp_path):
    ev = tmp_path / 'events.jsonl'
    shas = L.driver_shas(DRIVER)
    assert 'missing' not in shas.values()
    assert L.code_event_status(ev, shas) == 'absent'
    ev.write_text(json.dumps(dict(experiment='VOD-E034', driver_sha256=shas)) + '\n')
    assert L.code_event_status(ev, shas) == 'match'
    assert L.code_event_status(ev, dict(shas, **{'e034lib.py': '0'})) == 'mismatch'


def test_repo_root(tmp_path):
    repo = fake_repo(tmp_path)
    start = repo / L.CAMPAIGN_REL / 'experiments' / 'VOD-E034_logs' / 'e034lib.py'
    start.parent.mkdir(parents=True)
    start.write_text('')
    assert L.repo_root(env={}, start=start) == repo
    assert L.repo_root(str(repo), env={}, start=tmp_path / 'x.py') == repo
    assert L.repo_root(env=dict(E034_REPO=str(repo)), start=tmp_path / 'x.py') == repo
    with pytest.raises(L.Hold):
        L.repo_root(str(tmp_path), env={}, start=start)            # explicit and wrong: no fallback
    with pytest.raises(L.Hold):
        L.repo_root(env={}, start=tmp_path / 'x.py')


# ------------------------------------------------------------------------------------------------ verdicts
def test_verdict_boundaries():
    assert V.noninferiority(-5, 2.999) == 'supported'
    assert V.noninferiority(-5, 3.0) == 'inconclusive'
    assert V.noninferiority(3.0, 9) == 'inconclusive'
    assert V.noninferiority(3.001, 9) == 'refuted'
    assert V.guardrail(7.999) == 'pass' and V.guardrail(8.0) == 'fail'
    assert V.advantage(-3, -0.001) == 'supported' and V.advantage(-3, 0.0) == 'inconclusive'
    assert V.advantage(0.0, 3) == 'inconclusive' and V.advantage(0.001, 3) == 'refuted'
    ok = dict(ARKitScenes=7.9, Argoverse2=-4)
    assert V.claim('supported', ok)
    assert not V.claim('inconclusive', ok)
    assert not V.claim('supported', dict(ok, ARKitScenes=8.0))
    assert not V.claim('supported', dict(ok, Argoverse2=8.1))
    assert not V.claim('supported', {})


def synthetic(u=(0.0, -0.02, 0.02), k=(0.07, 0.04, 0.1), per=(0.05, -0.05), med=(0.0, -2.0, 2.0)):
    fams = ['ARKitScenes', 'Argoverse2']
    rows = []
    for mode, (p, lb, ub) in (('U', u), ('K', k)):
        rows.append(dict(read='main', subject=L.LABEL, ref='vitl', mode=mode, metric='raw_absrel', kind='log_ratio',
                         status='ok', point=str(p), lb95=str(lb), ub95=str(ub), se='0.01',
                         families=json.dumps(fams), per_family=repr(dict(zip(fams, per)))))
    robust = dict(subject=L.LABEL, reference='vitl', mode='U', families=fams,
                  pooled=dict(median=dict(point=med[0], lb95=med[1], ub95=med[2])),
                  per_family={f: dict(frame_mean=100 * x, frame_mean_lb95=100 * x - 3, frame_mean_ub95=100 * x + 3,
                                      groups=10, frames=10) for f, x in zip(fams, per)})
    return rows, robust


def test_derive_synthetic():
    d = V.derive(*synthetic())
    assert d['H34a']['verdict'] == 'supported' and d['H34b']['verdict'] == 'pass'
    assert d['H34c']['verdict'] == 'supported' and d['H34e']['verdict'] == 'refuted'
    assert d['parity_claim']['made'] and not d['H34d']['disagrees_with_H34a']
    d = V.derive(*synthetic(per=(0.133, -0.05), med=(5.0, 4.0, 6.0)))
    assert d['H34b']['verdict'] == 'fail' and not d['parity_claim']['made']
    assert d['H34d']['verdict'] == 'refuted' and d['H34d']['disagrees_with_H34a']
    rows, robust = synthetic()
    robust['per_family']['ARKitScenes']['frame_mean'] += 0.5
    with pytest.raises(L.CheckFailed):
        V.derive(rows, robust)


@needs_repo
def test_rules_reproduce_the_recorded_e033_verdicts(tmp_path):
    P = L.Paths(REPO)
    robust_json = P.x / 'VOD-E033_logs' / 'h33d_robust.json'
    doc = V.build(P.e033_analysis, robust_json, L.load_frozen(P.frozen), None)
    v = doc['verdicts']
    assert v['H34a']['verdict'] == 'inconclusive'                              # H33a
    assert (round(v['H34a']['point'], 2), round(v['H34a']['lb95'], 2), round(v['H34a']['ub95'], 2)) == \
        (0.18, -3.90, 4.03)
    assert v['H34b']['verdict'] == 'fail' and round(v['H34b']['point'], 2) == 13.30          # H33b
    assert v['H34c']['verdict'] == 'supported'                                               # H33c
    assert (round(v['H34c']['lb95'], 2), round(v['H34c']['ub95'], 2)) == (-17.88, -8.07)
    assert v['H34d']['verdict'] == 'supported' and v['H34d']['disagrees_with_H34a']          # H33d
    assert round(v['H34e']['point'], 2) == 6.59 and not v['parity_claim']['made']
    sens = doc['descriptive']['a1_list_only']['U']
    for f in L.FAMILIES:
        assert abs(sens[f]['all_point_lp'] - v['parity_claim']['family_points'][f]) < 1e-6
    assert 'Parity claim: NOT made' in V.text(doc)


def test_sensitivity_uses_only_a1_groups():
    frozen = dict(families={f: dict(order=[dict(group='in', in_a1_list=True), dict(group='out', in_a1_list=False)])
                            for f in L.FAMILIES})
    rows = [dict(mode='U', mask='common', status='ok', model=m, family='ARKitScenes', group=g, id=g, raw_absrel=x)
            for g, s, r in (('in', 0.2, 0.1), ('out', 0.1, 0.1)) for m, x in ((L.LABEL, s), ('vitl', r))]
    got = V.sensitivity(rows, frozen)['U']['ARKitScenes']
    assert got['a1_groups'] == 1 and got['all_groups'] == 2
    assert got['a1_point_lp'] == pytest.approx(69.3147, abs=1e-3)
    assert got['all_point_lp'] == pytest.approx(40.5465, abs=1e-3)


# ------------------------------------------------------------------------------------------------ plan -> fetch -> G34c
class FakeReader:
    """A prep reader without network: 16 x 16 frames; chosen groups fail."""

    def __init__(self, family, fail):
        self.family, self.fail, self.licence = family, fail, 'fake'
        self.asked = []

    def fetch(self, group):
        from research_reset.prep.common import Item
        self.asked.append(group.scene)
        how = self.fail.get(group.scene)
        if how == 'fetch':
            raise IOError('HTTP 404 (fake)')
        if how == 'empty':
            group.items = []
            return
        if self.family == 'ARKitScenes':
            names = [f'{group.info["video"]}_{i}.0' for i in range(group.info['per_group'])]
        else:
            names = [f'ring_front_left_{i}' for i in range(group.info['sweeps'] * len(group.info['cams']))]
        group.items = [Item(self.family, group.scene, n, {}) for n in names]

    def load(self, item):
        import numpy as np
        from research_reset.data import interface as DI
        if self.fail.get(item.scene) == 'load':
            raise ValueError('broken frame (fake)')
        seed = int(hashlib.sha256(f'{item.scene}/{item.frame}'.encode()).hexdigest()[:8], 16)
        rgb = np.random.default_rng(seed).integers(0, 255, (16, 16, 3), dtype=np.uint8)
        depth = np.full((16, 16), 2.0, np.float32)
        s = DI.DepthSample(rgb=rgb, depth=depth, valid=np.ones((16, 16), bool),
                           K=DI.K_from_vector([20, 20, 8, 8]), dataset=self.family, scene=item.scene,
                           sample_id=f'{self.family}/{item.scene}/{item.frame}', gt_source='lidar', split='train',
                           exposure='training')
        return s, {}

    def cleanup(self, group):
        pass


@needs_repo
def test_plan_fetch_gate_end_to_end_with_a_fake_dataset(tmp_path, monkeypatch, capsys):
    """The real cohort tool (pick, byte estimates, run_fetch, conversion, check_plan) on the real frozen list and the
    real exclusion files, in a throwaway repository with fake listings and frames."""
    monkeypatch.syspath_prepend(str(REPO))
    from research_reset.vodepth import assets as A
    from research_reset.vodepth import cohort as CO
    real = L.Paths(REPO)
    repo = fake_repo(tmp_path)
    P = L.Paths(repo)
    for src, dst in ((real.frozen, P.frozen), (real.candidates, P.candidates), (real.native, P.native),
                     (real.e033_exposure, P.e033_exposure)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    P.logs.mkdir(parents=True)
    P.events.write_text(json.dumps(dict(experiment='VOD-E034', driver_sha256=L.driver_shas())) + '\n')

    scratch = P.scratch
    for name, value in (('SCRATCH', scratch), ('ROOT', P.vod), ('WEIGHTS', P.vod / 'weights'),
                        ('DATA', P.vod / 'data'), ('RAW', P.vod / 'raw'), ('CACHE', P.vod / 'cache'),
                        ('TMP', P.vod / 'cache' / 'tmp'), ('LEDGER', P.vod / 'downloads.jsonl'),
                        ('EXPERIMENTS', P.x)):
        monkeypatch.setattr(A, name, value)
    monkeypatch.setattr(A, 'environment', lambda budget=None: {})
    monkeypatch.setattr(A, 'DOWNLOAD_CAP', A.DOWNLOAD_CAP)
    monkeypatch.setattr(CO, 'STATE', P.vod / 'raw' / 'done')
    monkeypatch.setitem(CO.ROLE_CAP, 'train', CO.ROLE_CAP['train'])
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    monkeypatch.setattr(tempfile, 'tempdir', tempfile.tempdir)

    frozen = L.load_frozen(P.frozen)
    order = {f: [e['group'] for e in frozen['families'][f]['order']] for f in L.FAMILIES}
    ark, av2 = order['ARKitScenes'], order['Argoverse2']
    missing_from_listing = ark[7]

    def video_of(g):
        i = 0
        while CO.firewall('ARKitScenes', g, dict(video=f'4{g}{i}')):
            i += 1
        return f'4{g}{i}'

    def fake_listing(family, ds):
        if family == 'ARKitScenes':
            c = [dict(dataset=family, group=g, info=dict(video=video_of(g), fold='Training', sky='Up'))
                 for g in ark if g != missing_from_listing]
        else:
            c = [dict(dataset=family, group=g, info=dict(split='train')) for g in av2]
        return c, [], set(), {}
    fail = {ark[10]: 'load', ark[216]: 'fetch',          # ark[216] is the reserve that replaces ark[7] at plan time
            av2[3]: 'fetch', av2[5]: 'empty'}
    readers = {f: FakeReader(f, fail) for f in L.FAMILIES}
    monkeypatch.setattr(CO, 'list_family', fake_listing)
    monkeypatch.setattr(CO, 'readers', lambda family, *a, **k: readers[family])
    argv = ['x', '--repo', str(repo)]

    # the licence gate stops with a message before anything is written
    real_licence = CO.licence_record
    monkeypatch.setattr(CO, 'licence_record', lambda families, data=None: real_licence(families, tmp_path / 'none'))
    assert PL.main(len(argv), *argv) == L.EXIT_HOLD and not P.plan_dir.exists()
    assert 'licence' in capsys.readouterr().out
    monkeypatch.setattr(CO, 'licence_record', lambda families, data=None: dict(datasets=list(families), test=True))

    assert PL.main(len(argv), *argv) == L.EXIT_OK
    side = json.loads((P.plan_dir / 'plan.sidecar.json').read_text())
    assert side['role_cap'] == L.TRAIN_CAP and side['est_bytes_total'] <= L.TRAIN_CAP
    assert side['est_bytes'] == dict(ARKitScenes=216 * 6_300_000, Argoverse2=150 * 2_630_000)
    plan = json.loads((P.plan_dir / 'plan.json').read_text())
    assert len(plan['groups']) == 366 and plan['check']['ok']
    rec = json.loads((P.plan_dir / 'replacements.json').read_text())
    assert [(r['out'], r['in']) for r in rec['ARKitScenes']] == [(missing_from_listing, ark[216])]
    av_row = next(g for g in plan['groups'] if g['dataset'] == 'Argoverse2')
    assert av_row['info']['cams'] == ['ring_front_left'] and av_row['info']['sweeps'] == 1 and av_row['frames'] == 1
    assert PL.main(len(argv), *argv) == L.EXIT_HOLD                              # never overwritten

    # no fetch before G34b
    assert FE.main(len(argv), *argv) == L.EXIT_HOLD and not P.fetch_dir.exists()
    P.g34b_dir.mkdir()
    (P.g34b_dir / 'g34b.json').write_text(json.dumps(dict(passed=True, device='mps', code_identity=L.IDENTITY,
                                                     driver_sha256=L.driver_shas())))

    # a download cap that cannot hold the projection: refused before the first request, nothing written
    A.DOWNLOAD_CAP = 1_000_000
    assert FE.main(len(argv), *argv) == L.EXIT_HOLD and not P.fetch_dir.exists()
    assert not P.conf_root.exists()
    A.DOWNLOAD_CAP = 5_400_000_000

    # killed during finalize (the per_image.csv write, then the last rename): frames.jsonl is not there yet and
    # --resume finishes from the done markers
    def killed(*a, **k):
        raise KeyboardInterrupt

    def killed_at_commit(src, dst):
        if str(dst) == str(P.frames):
            raise KeyboardInterrupt
        os.replace(src, dst)

    real_csv, real_os = FE.csv, FE.os
    monkeypatch.setattr(FE, 'csv', types.SimpleNamespace(DictWriter=killed))
    with pytest.raises(KeyboardInterrupt):
        FE.main(len(argv), *argv)
    assert not P.frames.exists() and not (P.fetch_dir / 'summary.json').exists()
    monkeypatch.setattr(FE, 'csv', real_csv)
    monkeypatch.setattr(FE, 'os', types.SimpleNamespace(replace=killed_at_commit))
    with pytest.raises(KeyboardInterrupt):
        FE.main(len(argv) + 1, *argv, '--resume')
    assert not P.frames.exists() and (P.fetch_dir / 'summary.json').is_file()
    monkeypatch.setattr(FE, 'os', real_os)
    asked = {f: len(r.asked) for f, r in readers.items()}

    resume = [*argv, '--resume']
    assert FE.main(len(resume), *resume) == L.EXIT_OK, capsys.readouterr().out
    assert {f: len(r.asked) for f, r in readers.items()} == asked                # nothing fetched again
    rec = json.loads((P.fetch_dir / 'replacements.json').read_text())
    assert [(r['out'], r['in'], r['stage']) for r in rec['ARKitScenes']] == [
        (missing_from_listing, ark[216], 'plan'), (ark[10], ark[217], 'fetch'), (ark[216], ark[218], 'fetch')]
    assert [(r['out'], r['in']) for r in rec['Argoverse2']] == [(av2[3], av2[150]), (av2[5], av2[151])]
    frames = L.read_jsonl(P.frames)
    assert len(frames) == 216 * 2 + 150 and {f['split'] for f in frames} == {'train'}
    assert FE.main(len(argv), *argv) == L.EXIT_OK                               # already complete

    res = GC.check(P)
    assert res['passed'], res['violations']
    assert res['groups'] == dict(ARKitScenes=216, Argoverse2=150) and res['frames'] == 582
    assert not P.owner_caps.exists()

    # a frame of a native (construction) group in frames.jsonl is caught
    native = L.read_jsonl(P.native)[0]
    with open(P.frames, 'a') as f:
        f.write(json.dumps(dict(frames[0], id='deadbeef', group=native['group'], dataset=native['dataset'])) + '\n')
    bad_res = GC.check(P)
    assert not bad_res['passed'] and any('not in the final plan' in v for v in bad_res['violations'])


def test_failure_guard():
    state = dict(records={f: [] for f in L.FAMILIES})
    one = {('ARKitScenes', '1'): dict(reason='failed: OSError: https://x: HTTP 429')}
    with pytest.raises(L.Hold, match='network'):
        FE.failure_guard(None, state, one, False, False)            # a single network fault is enough
    with pytest.raises(L.Hold, match='network'):
        FE.failure_guard(None, state, one, False, True)
    FE.failure_guard(None, state, one, True, True)
    many = {('Argoverse2', str(i)): dict(reason='x') for i in range(16)}
    with pytest.raises(L.Hold, match='replacement'):
        FE.failure_guard(None, state, many, False, False)
    FE.failure_guard(None, state, many, False, True)


@pytest.mark.parametrize('reason,kind', [
    ('failed: OSError: u: HTTP 429', 'net'), ('failed: OSError: u: HTTP 503', 'net'),
    ("failed: OSError: u: ConnectionError(MaxRetryError('x'))", 'net'), ('failed: ReadTimeoutError: Read timed out.', 'net'),
    ("failed: ProtocolError: ('Connection broken', x)", 'net'), ('failed: OSError: u: short read 3 != 9', 'net'),
    ('failed: OSError: u: size 5 != 10', 'net'), ('failed: HTTPError: 429 Client Error: Too Many Requests', 'net'),
    ('failed: OSError: [Errno 28] No space left on device', 'local'),
    ('failed: done marker m exists but 1 npz file(s) are absent under o', 'local'),
    ('failed: HTTPError: 408 Client Error: Request Timeout for url: https://x', 'net'),
    ('failed: BadZipFile: File is not a zip file', 'net'),
    ('failed: FileNotFoundError: u: HTTP 404', None), ('failed: FileNotFoundError: u: HTTP 403', None),
    ('no valid frame: insufficient label', None), ("failed: 1 frame(s) failed: AssertionError: ((1, 2), (3, 4))", None)])
def test_classify_failures(reason, kind):
    net, local = FE.classify_failures({('F', 'g'): dict(reason=reason)})
    assert (bool(net), bool(local)) == (kind == 'net', kind == 'local')


def outage_setup():
    """The registered sizes: 216 + 179 ARKit, 150 + 218 Argoverse2."""
    sizes = {'ARKitScenes': (216, 395), 'Argoverse2': (150, 368)}
    frozen = dict(families={f: dict(primary_n=n, order=[dict(group=f'{f}-{i}') for i in range(t)])
                            for f, (n, t) in sizes.items()})
    pool = {f: {e['group']: dict(dataset=f, group=e['group'], est_bytes=1) for e in frozen['families'][f]['order']}
            for f in sizes}
    pool_doc = dict(pool=pool, unavailable={f: {} for f in sizes})
    state = dict(records={f: [] for f in sizes}, failed={f: {} for f in sizes}, ok={f: [] for f in sizes},
                 attempted={f: [] for f in sizes}, baseline={f: 0 for f in sizes}, rounds=0)
    return frozen, pool_doc, state


class Net:
    """run_round stand-in: `down` groups fail with a ConnectionError, `gone` groups with a 404."""

    def __init__(self, down=(), gone=(), outage_rounds=10 ** 6):
        self.down, self.gone, self.outage_rounds, self.asked = set(down), set(gone), outage_rounds, []

    def __call__(self, rows, caps):
        self.asked.append([r['group'] for r in rows])
        out = []
        for r in rows:
            up = len(self.asked) > self.outage_rounds
            if r['group'] in self.gone:
                why = 'FileNotFoundError: u: HTTP 404'
            elif not up and r['group'] in self.down:
                why = 'OSError: u: ConnectionError(x)'
            else:
                out.append(dict(row=r, status='ok', frames=[dict(status='ok')]))
                continue
            out.append(dict(row=r, status='failed', reason=why, frames=[]))
        return dict(results=out, stopped={})


def test_outage_at_the_end_of_round_one_never_reaches_the_reserves():
    frozen, pool_doc, state = outage_setup()
    tail = [f'ARKitScenes-{i}' for i in range(212, 216)]
    reserves = [f'ARKitScenes-{i}' for i in range(216, 395)]
    run, saved, slept = Net(down=tail + reserves), [], []
    with pytest.raises(L.Hold, match='network'):
        FE.fetch_rounds(frozen, pool_doc, state, run, lambda s: saved.append(json.dumps(s)), waits=(1, 2, 3),
                        sleep=slept.append)
    assert slept == [1, 2, 3] and run.asked[1:] == [tail] * 3              # the same groups, in place
    last = json.loads(saved[-1])
    assert last['records'] == dict(ARKitScenes=[], Argoverse2=[]) and last['failed']['ARKitScenes'] == {}
    assert len(last['ok']['ARKitScenes']) == 212 and last['network_rounds'] == 3
    # --resume with the network back retries exactly those four
    run = Net()
    sel = FE.fetch_rounds(frozen, pool_doc, json.loads(saved[-1]), run, lambda s: None, waits=(), sleep=slept.append)
    assert run.asked == [tail] and len(sel['ARKitScenes']) == 216


def test_short_outage_is_retried_without_any_replacement():
    frozen, pool_doc, state = outage_setup()
    run = Net(down=['ARKitScenes-3', 'Argoverse2-7'], outage_rounds=2)
    sel = FE.fetch_rounds(frozen, pool_doc, state, run, lambda s: None, waits=(0, 0, 0), sleep=lambda s: None)
    assert len(run.asked) == 3 and state['records'] == dict(ARKitScenes=[], Argoverse2=[])
    assert len(sel['ARKitScenes']) == 216 and len(sel['Argoverse2']) == 150


def test_accept_failures_covers_one_round_only():
    frozen, pool_doc, state = outage_setup()
    broken = ['ARKitScenes-5']
    reserves = [f'ARKitScenes-{i}' for i in range(216, 395)]
    run = Net(down=broken + reserves)
    with pytest.raises(L.Hold, match='network'):
        FE.fetch_rounds(frozen, pool_doc, state, run, lambda s: None, accept=True, waits=(), sleep=lambda s: None)
    assert [(r['out'], r['in']) for r in state['records']['ARKitScenes']] == [('ARKitScenes-5', 'ARKitScenes-216')]
    assert list(state['failed']['ARKitScenes']) == broken


def test_unfetchable_group_is_still_replaced_at_once():
    frozen, pool_doc, state = outage_setup()
    run = Net(gone=['ARKitScenes-5'])
    sel = FE.fetch_rounds(frozen, pool_doc, state, run, lambda s: None, waits=(9,), sleep=pytest.fail)
    assert run.asked[1] == ['ARKitScenes-216'] and 'ARKitScenes-5' not in sel['ARKitScenes']


def test_partial_intrinsics_are_set_aside(tmp_path):
    raw = tmp_path / 'raw'
    for v in ('1', '2'):
        (raw / 'arkitscenes' / v / 'wide_intrinsics').mkdir(parents=True)
        (raw / 'arkitscenes' / v / 'wide_intrinsics' / 'a.pincam').write_text('x')
    (tmp_path / 'done').mkdir()
    (tmp_path / 'done' / '2.json').write_text('[]')
    A = types.SimpleNamespace(RAW=raw, _inside=lambda p, root: True)
    CO = types.SimpleNamespace(STATE=tmp_path / 'done', state_key=lambda r, layout: r['info']['video'],
                               unsafe_ids=lambda r: [])
    rows = [dict(dataset='ARKitScenes', info=dict(video=v)) for v in ('1', '2', '3')] + [dict(dataset='Argoverse2')]
    moved = FE.set_aside_partial_intrinsics(A, CO, rows)
    assert len(moved) == 1 and Path(moved[0], 'a.pincam').read_text() == 'x'
    assert not (raw / 'arkitscenes' / '1' / 'wide_intrinsics').exists()
    assert (raw / 'arkitscenes' / '2' / 'wide_intrinsics').is_dir()      # done marker: untouched


class StubStore:
    """net.Store stand-in for the real RemoteZip: the size request works, the first range read raises."""

    def __init__(self, fault):
        self.fault = fault

    def size_of(self, url):
        return 10_000

    def get_range(self, url, start, end):
        raise IOError(f'{url}: {self.fault}')


@needs_repo
@pytest.mark.parametrize('fault', ["ConnectionError(MaxRetryError('x'))", 'HTTP 503', 'short read 3 != 9'])
def test_first_zip_read_fault_never_replaces(monkeypatch, fault):
    monkeypatch.syspath_prepend(str(REPO))
    from research_reset.prep import net
    frozen, pool_doc, state = outage_setup()

    def run_round(rows, caps):
        out = []
        for r in rows:
            if r['group'] != 'ARKitScenes-5':
                out.append(dict(row=r, status='ok', frames=[dict(status='ok')]))
                continue
            try:
                net.RemoteZip(StubStore(fault), 'https://x/1.zip')
            except Exception as e:  # noqa: BLE001  (the reason format of cohort.run_fetch)
                assert type(e).__name__ == 'BadZipFile' and fault not in str(e)
                out.append(dict(row=r, status='failed', reason=f'{type(e).__name__}: {e}', frames=[]))
        return dict(results=out, stopped={})

    with pytest.raises(L.Hold, match='network'):
        FE.fetch_rounds(frozen, pool_doc, state, run_round, lambda s: None, waits=(0,), sleep=lambda s: None)
    assert state['records'] == dict(ARKitScenes=[], Argoverse2=[]) and state['failed']['ARKitScenes'] == {}


@needs_repo
def test_av2_listing_408_is_a_network_fault(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    import requests
    from research_reset.prep import av2
    r = requests.Response()
    r.status_code, r.reason, r.url = 408, 'Request Timeout', 'https://x'
    ds = types.SimpleNamespace(store=types.SimpleNamespace(session=types.SimpleNamespace(get=lambda *a, **k: r)))
    with pytest.raises(requests.HTTPError) as e:
        av2.Argoverse2._ls(ds, 'p/')
    reason = f'failed: {type(e.value).__name__}: {e.value}'
    net, local = FE.classify_failures({('Argoverse2', 'g'): dict(reason=reason)})
    assert net and not local


@needs_repo
def test_g34b_dump_dir_is_where_teacher_eval_puts_it(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    from research_reset.vodepth import teacher_eval as TE
    P = L.Paths(REPO)
    row = P.g34b_dir / f'{L.LABEL}_dev'
    assert L.g34b_dump_dir(P) == TE.DUMP_ROOT / f'{row.resolve().parent.name}__{row.name}'


def test_g34b_leftover_dumps_hold_with_instructions(tmp_path, capsys):
    P = gate_repo(tmp_path)
    shutil.rmtree(P.g34b_dir)                                    # the row folder was moved aside, the dumps were not
    dumps = L.g34b_dump_dir(P)
    dumps.mkdir(parents=True)
    (dumps / 'a.npz').write_text('x')
    argv = ['x', 'g34b', '--device', 'cpu', '--repo', str(P.repo)]
    assert RE.main(len(argv), *argv) == L.EXIT_HOLD and not P.g34b_dir.exists()
    assert str(dumps) in capsys.readouterr().out
    # a row that has its per_image.csv is a resume: the dumps are expected and the next check (the package) is reached
    row = P.g34b_dir / f'{L.LABEL}_dev'
    row.mkdir(parents=True)
    (row / 'per_image.csv').write_text('id\n')
    argv = [*argv, '--resume']
    assert RE.main(len(argv), *argv) == L.EXIT_FAIL
    assert 'package' in capsys.readouterr().out
    # the stale-pass instructions name the dump folder
    P.g34b_dir.mkdir(exist_ok=True)
    pass_g34b(P, driver_sha256=dict(L.driver_shas(), **{'read_e034.py': '0'}))
    with pytest.raises(L.Hold, match='dump folder') as e:
        L.require_g34b(P)
    assert str(dumps) in str(e.value)


# ------------------------------------------------------------------------------------------------ gates and reader
def gate_repo(tmp_path):
    P = L.Paths(fake_repo(tmp_path))
    for d in (P.g34b_dir, P.logs, P.conf_root, P.e024_row):
        d.mkdir(parents=True, exist_ok=True)
    P.events.write_text(json.dumps(dict(experiment='VOD-E034', driver_sha256=L.driver_shas())) + '\n')
    P.frames.write_text('{}\n')
    return P


def pass_g34b(P, **over):
    body = dict(passed=True, device='cpu', code_identity=L.IDENTITY, driver_sha256=L.driver_shas())
    body.update(over)
    (P.g34b_dir / 'g34b.json').write_text(json.dumps(body))


def test_require_gates(tmp_path):
    P = gate_repo(tmp_path)
    with pytest.raises(L.Hold, match='G34b has not'):
        RE.require_gates(P, 'cpu')
    for over in (dict(passed=False), dict(device='cuda'), dict(code_identity='0')):
        pass_g34b(P, **over)
        with pytest.raises(L.Hold, match='not a pass'):
            RE.require_gates(P, 'cpu')
    for name in L.G34B_FILES:                                   # a changed loader or reader voids the pass
        pass_g34b(P, driver_sha256=dict(L.driver_shas(), **{name: '0'}))
        with pytest.raises(L.Hold, match=name):
            RE.require_gates(P, 'cpu')
        with pytest.raises(L.Hold, match=name):
            L.require_g34b(P)                                   # the fetch gate, too
    pass_g34b(P, driver_sha256=dict(L.driver_shas(), **{'verdicts_e034.py': '0'}))
    with pytest.raises(L.Hold, match='G34c has not'):
        RE.require_gates(P, 'cpu')
    good = dict(passed=True, frames_sha256=L.sha256_file(P.frames))
    for body in (dict(good, passed=False), dict(good, frames_sha256='0')):
        L.write_json(P.logs / 'g34c.json', body)
        with pytest.raises(L.Hold, match='G34c is not'):
            RE.require_gates(P, 'cpu')
    L.write_json(P.logs / 'g34c.json', good)
    RE.require_gates(P, 'cpu')
    P.events.write_text('')
    with pytest.raises(L.Hold, match='code event'):
        RE.require_gates(P, 'cpu')


def test_g34b_rerun_refuses_predictions_of_another_loader(tmp_path, capsys):
    P = gate_repo(tmp_path)
    L.write_json(P.g34b_dir / 'config.json', dict(driver_sha256=dict(L.driver_shas(), **{'read_e034.py': '0'})))
    argv = ['x', 'g34b', '--device', 'cpu', '--repo', str(P.repo), '--resume']
    assert RE.main(len(argv), *argv) == L.EXIT_HOLD
    assert 'not reused' in capsys.readouterr().out.replace('\n', ' ')


def test_row_checks(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps(dict(device='cpu')))
    RE.row_checks(dict(row_dir=str(tmp_path), status='complete'), 'cpu')
    with pytest.raises(L.CheckFailed, match='records device'):
        RE.row_checks(dict(row_dir=str(tmp_path), status='complete'), 'cuda')
    with pytest.raises(L.CheckFailed, match='not complete'):
        RE.row_checks(dict(row_dir=str(tmp_path), status='truncated_time', label='x'), 'cpu')


def test_g34b_compare_dispatch(tmp_path, monkeypatch):
    P = gate_repo(tmp_path)
    out = P.g34b_dir
    (out / f'{L.LABEL}_dev').mkdir()
    line = [['a', 'U', 'm', 'ok', 0.1, 0.05, 6e-8, 1.0]]
    write_rows(out / f'{L.LABEL}_dev' / 'per_image.csv', line)
    write_rows(P.e024_row / 'per_image.csv', line)
    with pytest.raises(L.CheckFailed, match='sha256'):                 # a reference that is not the pinned one
        RE.g34b_compare(P, out, 'cpu')
    monkeypatch.setattr(L, 'E024_CSV_SHA', L.sha256_file(P.e024_row / 'per_image.csv'))
    P.rows_eq.parent.mkdir(parents=True)
    for last, rc, want in (('ALL IDENTICAL', 0, True), ('DIFFERENT', 0, False), ('ALL IDENTICAL', 1, False)):
        P.rows_eq.write_text(f'import sys\nprint("{last}")\nsys.exit({rc})\n')
        monkeypatch.setattr(L, 'ROWS_EQ_SHA', L.sha256_file(P.rows_eq))
        got = RE.g34b_compare(P, out, 'mps')
        assert got['passed'] is want and got['rule'].startswith('rows_eq')
    for device in ('cpu', 'cuda'):
        got = RE.g34b_compare(P, out, device)
        assert got['passed'] and got['rule'].startswith('every scored value')


@pytest.mark.parametrize('mode', ['g34b', 'conf'])
def test_read_order(tmp_path, monkeypatch, mode):
    calls = []

    def row(name, label):
        d = tmp_path / name
        d.mkdir()
        (d / 'config.json').write_text(json.dumps(dict(device='cpu')))
        return dict(row_dir=str(d), status='complete', n_ok=1, label=label)

    HA = types.ModuleType('research_reset.vodepth.harness')
    HA.load_teacher = lambda device: calls.append('teacher') or 'T'

    def read_control(key, **kw):
        calls.append(f'control {key} {kw["splits"]} {kw["teacher"]}')
        return row(key, key)

    def read_backbone(bb, **kw):
        calls.append(f'student {kw["manifest"].name} {kw.get("splits")}')
        return row('s', kw['label'])
    HA.read_control, HA.read_backbone = read_control, read_backbone
    pkg, sub_ = types.ModuleType('research_reset'), types.ModuleType('research_reset.vodepth')
    pkg.vodepth, sub_.harness = sub_, HA
    torch = types.ModuleType('torch')
    torch.set_num_threads = lambda n: None
    for name, mod in (('research_reset', pkg), ('research_reset.vodepth', sub_),
                      ('research_reset.vodepth.harness', HA), ('torch', torch)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(L, 'vodepth_identity', lambda: L.IDENTITY)
    monkeypatch.setattr(L, 'load_package',
                        lambda P, t: calls.append('package') or ('bb', dict(backbone_sha256=L.BACKBONE_SHA)))
    monkeypatch.setattr(RE, 'g34b_compare', lambda P, out, device: calls.append('compare') or dict(passed=False))
    P = gate_repo(tmp_path)
    out = P.g34b_dir if mode == 'g34b' else P.conf_dir
    rc = RE.run(P, mode, out, 'cpu', {}, 1.0)
    if mode == 'g34b':
        assert rc == L.EXIT_FAIL and calls == ['teacher', 'package', 'student frames.jsonl None', 'compare']
        assert json.loads((out / 'g34b.json').read_text())['driver_sha256'] == L.driver_shas()
    else:
        assert rc == L.EXIT_OK and calls == ['teacher', 'package', 'control vitl train T', 'control vitb train None',
                                             'student frames.jsonl train']


def test_pinned_files_are_refused(tmp_path):
    P = L.Paths(fake_repo(tmp_path))
    P.export_check.mkdir(parents=True)
    (P.export_check / 'verify_hyb221_export.py').write_text('raise SystemExit(9)\n')
    with pytest.raises(L.CheckFailed, match='sha256'):
        L.check_export_files(P)


@needs_repo
def test_the_pins_match_the_repository():
    P = L.Paths(REPO)
    L.check_export_files(P)
    L.check_sha(P.e024_row / 'per_image.csv', L.E024_CSV_SHA)


# ------------------------------------------------------------------------------------------------ verdicts, B vs R
def test_reversed_comparison():
    c = dict(point=2.0, lb95=-1.0, ub95=5.0, se=1.8, unit='lp', per_family=dict(a=3.0))
    r = V.reversed_comparison(c)
    assert (r['point'], r['lb95'], r['ub95'], r['se'], r['per_family']) == (-2.0, -5.0, 1.0, 1.8, dict(a=-3.0))


@needs_repo
def test_b_vs_r_and_unregistered_analysis(tmp_path):
    P = L.Paths(REPO)
    args = (P.x / 'VOD-E033_logs' / 'h33d_robust.json', L.load_frozen(P.frozen), None)
    doc = V.build(P.e033_analysis, *args)
    c = doc['descriptive']['comparisons']
    assert c['B_vs_R/U/raw_absrel']['point'] == -c['R_vs_B/U/raw_absrel']['point']
    assert 'B vs R (sign-reversed R vs B) U raw' in V.text(doc)
    for name in ('comparisons.csv', 'per_image.csv'):
        shutil.copyfile(P.e033_analysis / name, tmp_path / name)
    for body in (dict(result=dict(settings=dict(registered=False))), {}):
        (tmp_path / 'summary.json').write_text(json.dumps(body))
        with pytest.raises(L.Hold, match='registered'):
            V.build(tmp_path, *args)


# ------------------------------------------------------------------------------------------------ shell driver

# ------------------------------------------------------------------------------------------------ shell driver
STUB = r'''#!/usr/bin/env bash
# stand-in for python: logs the call, makes the stage's output, fails on request
echo "$*" >>"$STUB_LOG"
case "$*" in
  *"e034lib.py identity"*) s=identity ;;
  *"read_e034.py g34b"*) s=g34b; d="$STUB_X/VOD-E034_g34b_device" ;;
  *plan_e034.py*) s=plan; d="$STUB_X/VOD-E034_cohort_plan" ;;
  *fetch_e034.py*) s=fetch; d="$STUB_X/VOD-E034_cohort_fetch" ;;
  *g34c_check.py*) s=g34c ;;
  *"read_e034.py conf"*) s=read; d="$STUB_X/VOD-E034_conf_exp1_hyb221" ;;
  *"e034lib.py g34d"*) s=g34d ;;
  *"harness analyze"*) s=analyze; d="$STUB_X/VOD-E034_analysis" ;;
  *robust.py*) s=robust ;;
  *verdicts_e034.py*) s=verdicts ;;
  *) s=unknown ;;
esac
if [ -n "${d:-}" ]; then mkdir -p "$d"; echo x >"$d/out_$s"; fi
if [ "${STUB_SLEEP:-}" = "$s" ]; then echo $$ >"$STUB_LOG.child"; exec sleep 30; fi
for f in ${STUB_FAIL:-}; do
  if [ "${f%%:*}" = "$s" ]; then echo "HOLD: stub says so"; exit "${f##*:}"; fi
done
echo "stub $s ok"
'''


@pytest.fixture
def shell(tmp_path):
    repo = fake_repo(tmp_path)
    P = L.Paths(repo)
    stub = tmp_path / 'stubpy'
    stub.write_text(STUB)
    stub.chmod(0o755)
    env = dict(os.environ, E034_PYTHON=str(stub), E034_SKIP_PGREP='1', STUB_LOG=str(tmp_path / 'calls.txt'),
               STUB_X=str(P.x))
    for k in ('E034_REPO', 'E034_DEVICE', 'E034_DETACHED'):
        env.pop(k, None)

    def run(*args, fail='', script='run_e034.sh'):
        r = subprocess.run(['bash', str(DRIVER / script), '--repo', str(repo), *args], env=dict(env, STUB_FAIL=fail),
                           capture_output=True, text=True, timeout=60)
        return r

    def calls():
        p = tmp_path / 'calls.txt'
        return p.read_text().splitlines() if p.exists() else []
    return types.SimpleNamespace(run=run, calls=calls, P=P)


def status(P):
    return json.loads((P.logs / 'status.json').read_text())


def test_shell_until_skip_hold_resume(shell):
    r = shell.run('--device', 'cpu', '--until', 'plan')
    assert r.returncode == 0, r.stdout + r.stderr
    assert [Path(c.split()[0]).name for c in shell.calls()] == ['e034lib.py', 'read_e034.py', 'plan_e034.py']
    assert status(shell.P)['state'] == 'stopped' and status(shell.P)['phase'] == 'plan'
    n = len(shell.calls())
    r = shell.run('--device', 'cpu', '--until', 'plan')
    assert r.returncode == 0 and len(shell.calls()) == n + 1                  # only identity runs again
    # a failed fetch leaves partial output: the next run holds, --resume continues with the flag
    r = shell.run('--device', 'cpu', fail='fetch:1')
    assert r.returncode == 40 and status(shell.P)['state'] == 'failed' and status(shell.P)['rc'] == 40
    r = shell.run('--device', 'cpu')
    assert r.returncode == 40 and 'HOLD' in r.stdout and status(shell.P)['state'] == 'hold'
    r = shell.run('--device', 'cpu', '--resume', 'fetch', fail='g34c:1')
    assert r.returncode == 45
    assert any('fetch_e034.py' in c and '--resume' in c for c in shell.calls())
    r = shell.run('--device', 'cpu', fail='read:3')
    assert r.returncode == 50 and status(shell.P)['state'] == 'hold'
    before = len([c for c in shell.calls() if 'read_e034.py conf' in c])
    r = shell.run('--device', 'cpu')
    assert r.returncode == 50 and len([c for c in shell.calls() if 'read_e034.py conf' in c]) == before
    mon = shell.run(script='monitor_e034.sh')
    assert mon.returncode == 0 and 'HOLD' in mon.stdout and 'not running' in mon.stdout
    r = shell.run('--device', 'cpu', '--resume', 'read')
    assert r.returncode == 0, r.stdout
    assert status(shell.P)['state'] == 'done' and status(shell.P)['rc'] == 0
    assert any('harness analyze' in c and '--split train' in c and '--boot-seed 20261224' in c for c in shell.calls())


@pytest.mark.parametrize('stage,code', [('identity', 10), ('g34b', 20), ('plan', 30), ('g34d', 55), ('analyze', 60),
                                        ('robust', 65), ('verdicts', 70)])
def test_shell_exit_codes(shell, stage, code):
    assert shell.run('--device', 'cpu', fail=f'{stage}:1').returncode == code


def test_shell_refuses_device_change_and_bad_usage(shell):
    assert shell.run('--device', 'cpu', '--until', 'g34b').returncode == 0
    r = shell.run('--device', 'mps')
    assert r.returncode == 20 and 'device cpu' in r.stdout
    assert shell.run('--until', 'nothing').returncode == 2


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_shell_kill_stops_the_running_stage(shell, monkeypatch, tmp_path):
    monkeypatch.setenv('STUB_SLEEP', 'plan')
    env_run = subprocess.Popen(['bash', str(DRIVER / 'run_e034.sh'), '--repo', str(shell.P.repo), '--device', 'cpu'],
                               env=dict(os.environ, E034_PYTHON=str(tmp_path / 'stubpy'), E034_SKIP_PGREP='1',
                                        STUB_LOG=str(tmp_path / 'calls.txt'), STUB_X=str(shell.P.x), STUB_FAIL=''),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    mark = tmp_path / 'calls.txt.child'
    for _ in range(200):
        if mark.exists() and mark.read_text().strip():
            break
        time.sleep(0.05)
    child = int(mark.read_text())
    t0 = time.time()
    os.kill(int((shell.P.logs / 'driver.pid').read_text()), signal.SIGTERM)
    assert env_run.wait(timeout=10) == 130 and time.time() - t0 < 10
    assert not alive(child)
    assert status(shell.P)['state'] == 'failed' and status(shell.P)['rc'] == 130
    assert 'stopped by a signal in stage plan' in status(shell.P)['progress']


def test_monitor_arguments(shell):
    assert shell.run('--device', 'cpu', '--until', 'g34b').returncode == 0
    mon = str(DRIVER / 'monitor_e034.sh')
    for args in (['--repo'], ['--follow', 'abc'], ['--follow', '0'], ['--what']):
        r = subprocess.run(['bash', mon, *args], capture_output=True, text=True, timeout=10)
        assert r.returncode == 2 and 'usage' in r.stdout, args
    with pytest.raises(subprocess.TimeoutExpired) as e:          # --follow alone: refresh every 30 s, no busy loop
        subprocess.run(['bash', mon, '--repo', str(shell.P.repo), '--follow'], capture_output=True, timeout=2)
    assert e.value.stdout.count(b'---- VOD-E034 ') == 1


def test_shell_detach(shell):
    r = shell.run('--device', 'cpu', '--detach')
    assert r.returncode == 0 and 'monitor' in r.stdout, r.stdout + r.stderr
    for _ in range(200):
        p = shell.P.logs / 'status.json'
        if p.exists() and '"state": "done"' in p.read_text():
            break
        time.sleep(0.1)
    assert status(shell.P)['state'] == 'done'
    assert 'all stages finished' in (shell.P.logs / 'driver.log').read_text()
