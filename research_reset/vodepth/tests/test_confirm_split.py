"""VOD-E033 confirmation-cohort options: cohort train_unexposed / --exposed / fetch safety, harness row option
splits='train', read_control and analyze --split (CPU, synthetic data only; teacher_eval.run is monkeypatched where a
control row would load weights).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && \
     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest research_reset/vodepth/tests/test_confirm_split.py -q
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_reset.vodepth import cohort as C  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.vodepth.tests import test_cohort as TC  # noqa: E402
from research_reset.vodepth.tests import test_harness as TH  # noqa: E402
from research_reset.vodepth.tests.test_harness import CPU, TOKENS  # noqa: E402

planned = TH.planned                      # module fixtures of the existing harness tests
_no_assets = TH._no_assets


# ------------------------------------------------------------------------------------------------------------------
# C1: train_unexposed
# ------------------------------------------------------------------------------------------------------------------
FAM = 'ARKitScenes'
SMALL = dict(C.POLICY[FAM], dev_frames=8, train_frames=40)


def _exposed_train(n=4):
    """Exposure of the first n default train picks."""
    _, picks, _ = C.plan_family(FAM, TC.synth(FAM, 600), exposure={}, policy=SMALL)
    return {(FAM, p['group']): {'x'} for p in [p for p in picks if p['role'] == 'train'][:n]}


def test_train_unexposed_override_parsing_and_default_policy_unchanged():
    assert C.apply_overrides(C.POLICY, []) == C.POLICY
    for v in ('1', 'true', 'True'):
        assert C.apply_overrides(C.POLICY, [f'{FAM}.train_unexposed={v}'])[FAM]['train_unexposed'] is True
    for v in ('0', 'false'):
        assert C.apply_overrides(C.POLICY, [f'{FAM}.train_unexposed={v}']) == C.POLICY
    assert C.apply_overrides(C.POLICY, [f'{FAM}.train_unexposed=1', f'{FAM}.train_unexposed=0']) == C.POLICY
    assert all('train_unexposed' not in p for p in C.POLICY.values())
    for bad in (f'{FAM}.train_unexposed=2', f'{FAM}.train_unexposed=yes', f'{FAM}.train_unexposed=',
                'Nope.train_unexposed=1'):
        with pytest.raises(ValueError):
            C.apply_overrides(C.POLICY, [bad])


def test_train_picks_skip_exposed_only_when_set():
    exposure = _exposed_train()
    cands = TC.synth(FAM, 600)
    sec, picks, _ = C.plan_family(FAM, cands, exposure=exposure, policy=SMALL)
    free_sec, free_picks, _ = C.plan_family(FAM, cands, exposure={}, policy=SMALL)
    train = [p['group'] for p in picks if p['role'] == 'train']
    # default: exposure does not change train picks (the pre-change rule) and records no new key
    assert train == [p['group'] for p in free_picks if p['role'] == 'train']
    assert sec['policy'] == SMALL and 'train_unexposed' not in sec['policy']
    assert sec['eligible']['train'] == sec['buckets']['train']
    off = C.plan_family(FAM, cands, exposure=exposure, policy=dict(SMALL, train_unexposed=False))
    assert off[0] == sec and off[1] == picks
    on_sec, on_picks, _ = C.plan_family(FAM, cands, exposure=exposure, policy=dict(SMALL, train_unexposed=True))
    on = [p['group'] for p in on_picks if p['role'] == 'train']
    exposed = {g for _, g in exposure}
    assert not exposed & set(on) and len(on) == len(train) and exposed <= set(train)
    assert on[:len(train) - len(exposed)] == [g for g in train if g not in exposed]      # same hash order
    assert on_sec['policy']['train_unexposed'] is True
    assert on_sec['eligible']['train'] == on_sec['buckets']['train'] - on_sec['exposed']['train']
    assert [p for p in on_picks if p['role'] == 'dev_select'] == [p for p in picks if p['role'] == 'dev_select']


def test_check_plan_flags_exposed_train_group_of_a_train_unexposed_plan():
    _, picks, _ = C.plan_family(FAM, TC.synth(FAM, 600), exposure={}, policy=SMALL)
    picks = copy.deepcopy(picks)
    next(p for p in picks if p['role'] == 'train')['exposure'] = ['x']
    plan = dict(groups=picks, families={})
    assert C.check_plan(plan)['ok']
    rep = C.check_plan(dict(plan, policy={FAM: dict(SMALL, train_unexposed=True)}))
    assert not rep['ok'] and any('train_unexposed' in p for p in rep['problems'])


# ------------------------------------------------------------------------------------------------------------------
# C2: --exposed accepts a vod frames.jsonl
# ------------------------------------------------------------------------------------------------------------------
LOG = '00a6ffc1-6ce9-3bc3-a060-6006e9893a1a'


def _vod_frames(path: Path) -> Path:
    base = dict(bucket=1, camera='wide', depth_type='planar', exposure=[], gt_source='x', K=[[1, 0, 0]] * 3)
    rows = [dict(base, dataset=FAM, family=FAM, group='472348', scene='472348', id='a', role='dev_select',
                 frame='42445692_63136.751', sample_id=f'{FAM}/472348/42445692_63136.751',
                 info=dict(video='42445692', fold='Training')),
            dict(base, dataset='Argoverse2', family='Argoverse2', group=LOG, scene=LOG, id='b', role='train',
                 frame='ring_front_left_1', sample_id=f'Argoverse2/{LOG}/1', info=dict(cam='ring_front_left')),
            dict(base, dataset='Taskonomy', family='Taskonomy', group='allensville', scene='allensville', id='c',
                 role='train', frame='point_1_view_2', sample_id='Taskonomy/allensville/1', info={})]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return path


def test_exposed_vod_frames_jsonl_marks_exactly_its_groups(tmp_path):
    p = _vod_frames(tmp_path / 'frames.jsonl')
    found, sources = C.scan_exposure([], base=tmp_path, extra=[p])
    assert set(found) == {(FAM, '472348'), ('Argoverse2', LOG), ('Taskonomy', 'allensville')}
    assert C.unread_exposed([str(p)], sources, base=tmp_path) == []
    empty = tmp_path / 'empty.jsonl'
    empty.write_text('')
    missing = tmp_path / 'typo.jsonl'
    _, sources = C.scan_exposure([], base=tmp_path, extra=[p, empty, missing])
    assert C.unread_exposed([str(p), str(empty), str(missing)], sources, base=tmp_path) == [str(empty), str(missing)]


# ------------------------------------------------------------------------------------------------------------------
# C1-C4 through the CLI (fake listings and readers; no network)
# ------------------------------------------------------------------------------------------------------------------
def _synth(fam):
    """TC.synth with UUID log ids for Argoverse2 (the exposure scan canonicalises AV2 groups as UUIDs)."""
    cands = TC.synth(fam, 600)
    if fam == 'Argoverse2':
        cands = [dict(c, group=f'0a1b2c3d-0000-4000-8000-{i:012d}') for i, c in enumerate(cands)]
    return cands


def _cli_env(tmp_path, monkeypatch):
    scratch = TC.redirect_paths(tmp_path, monkeypatch)
    fakes = {f: TC.FakeDS(f) for f in ('ARKitScenes', 'Argoverse2')}
    monkeypatch.setattr(C, 'readers', lambda family, budget, family_cap, purpose='data': fakes[family])
    monkeypatch.setattr(C, 'list_family',
                        lambda fam, ds: (_synth(fam), [c['group'] for c in _synth(fam)], set(), {}))
    monkeypatch.setattr(C, 'EXPOSURE_ROOTS', ())
    TC.write_licence(scratch / 'vod' / 'data')
    return scratch, fakes


SETS = ['--families', 'ARKitScenes,Argoverse2', '--set', 'ARKitScenes.dev_frames=8', '--set',
        'ARKitScenes.train_frames=8', '--set', 'Argoverse2.dev_frames=4', '--set', 'Argoverse2.train_frames=4']
CONFIRM = ['--set', 'ARKitScenes.train_unexposed=1', '--set', 'Argoverse2.train_unexposed=true', '--set',
           'ARKitScenes.dev_frames=0', '--set', 'Argoverse2.dev_frames=0']


def _summary(tmp_path, name):
    return json.loads((tmp_path / 'exps' / name / 'summary.json').read_text())


def _cli(tmp_path, cmd, name, *extra):
    return TC.cli(cmd, '--exp-dir', str(tmp_path / 'exps' / name), *extra)


def test_confirm_cohort_cli_and_fetch_safety(tmp_path, monkeypatch):
    scratch, fakes = _cli_env(tmp_path, monkeypatch)
    plan_a, plan_b = tmp_path / 'manifests' / 'a.json', tmp_path / 'manifests' / 'b.json'
    dev_root, new_root = scratch / 'vod' / 'data' / 'native', scratch / 'vod' / 'data' / 'confirm'
    assert _cli(tmp_path, 'plan', 'VOD-E900_a', '--out', str(plan_a), *SETS) == 0
    pa = json.loads(plan_a.read_text())
    assert all('train_unexposed' not in p for p in pa['policy'].values())
    assert _cli(tmp_path, 'fetch', 'VOD-E901_fa', '--plan', str(plan_a), '--workers', '1') == 0
    dev_frames = dev_root / 'frames.jsonl'
    before = dev_frames.read_bytes()
    side = json.loads((dev_root / C.PLAN_SIDECAR).read_text())
    assert side['plan_sha256'] == _summary(tmp_path, 'VOD-E901_fa')['plan_sha256'] and side['layout'] == 'native'
    # same plan re-run keeps working (all done before)
    assert _cli(tmp_path, 'fetch', 'VOD-E902_fa', '--plan', str(plan_a), '--workers', '1') == 0
    assert dev_frames.read_bytes() == before

    # a mistyped --exposed blocks a train_unexposed plan
    assert _cli(tmp_path, 'plan', 'VOD-E903_typo', '--out', str(plan_b), *SETS, *CONFIRM, '--exposed',
                str(tmp_path / 'no_such.jsonl')) == 2
    assert not plan_b.exists()
    # the confirmation plan: the earlier cohort's frames.jsonl is exposed, no earlier group is picked
    assert _cli(tmp_path, 'plan', 'VOD-E904_b', '--out', str(plan_b), *SETS, *CONFIRM, '--exposed',
                str(dev_frames)) == 0
    pb = json.loads(plan_b.read_text())
    old = {(r['dataset'], r['group']) for r in C.read_jsonl(dev_frames)}
    assert pb['groups'] and {g['role'] for g in pb['groups']} == {'train'}
    assert not old & {(g['dataset'], g['group']) for g in pb['groups']}
    assert all(p['train_unexposed'] is True for f, p in pb['policy'].items() if f != 'Taskonomy')

    # C4: the new plan may not overwrite the earlier cohort, with or without its sidecar; nothing is fetched
    n = {k: len(v.fetched) for k, v in fakes.items()}
    assert _cli(tmp_path, 'fetch', 'VOD-E905_fb', '--plan', str(plan_b), '--workers', '1') == 2
    assert 'different plan' in _summary(tmp_path, 'VOD-E905_fb')['reason']
    (dev_root / C.PLAN_SIDECAR).unlink()
    assert _cli(tmp_path, 'fetch', 'VOD-E906_fb', '--plan', str(plan_b), '--workers', '1') == 2
    assert dev_frames.read_bytes() == before and {k: len(v.fetched) for k, v in fakes.items()} == n
    # a legacy frames.jsonl (no sidecar) stays writable by the plan all its rows belong to, which then claims it
    assert _cli(tmp_path, 'fetch', 'VOD-E907_fa', '--plan', str(plan_a), '--workers', '1') == 0
    assert dev_frames.read_bytes() == before and (dev_root / C.PLAN_SIDECAR).is_file()

    assert _cli(tmp_path, 'fetch', 'VOD-E908_fb', '--plan', str(plan_b), '--workers', '1', '--out-root',
                str(new_root)) == 0
    assert len(C.read_jsonl(new_root / 'frames.jsonl')) == sum(g['frames'] for g in pb['groups'])

    # review: a missing npz outside --roles alone (every requested group is fine) still makes the fetch incomplete
    dev_row = next(r for r in C.read_jsonl(dev_frames) if r['role'] == 'dev_select')
    npz = (dev_root / dev_row['npz']).read_bytes()
    (dev_root / dev_row['npz']).unlink()
    assert _cli(tmp_path, 'fetch', 'VOD-E911_c3', '--plan', str(plan_a), '--workers', '1', '--roles', 'train') == 3
    s = _summary(tmp_path, 'VOD-E911_c3')
    assert s['status'] == 'incomplete' and not s['failed_groups'] and len(s['missing_npz_groups']) == 1
    (dev_root / dev_row['npz']).write_bytes(npz)

    # C3: done markers of plan A, another out_root: no row points at a missing file; failed loudly
    other = scratch / 'vod' / 'data' / 'other'
    assert _cli(tmp_path, 'fetch', 'VOD-E909_c3', '--plan', str(plan_a), '--workers', '1', '--out-root',
                str(other)) == 3
    s = _summary(tmp_path, 'VOD-E909_c3')
    assert s['status'] == 'incomplete' and s['frames_ok'] == 0 and (other / 'frames.jsonl').read_text() == ''
    assert len(s['failed_groups']) == len(pa['groups']) and all('absent under' in g['reason'] for g in s['failed_groups'])
    assert (tmp_path / 'exps' / 'VOD-E909_c3' / 'failures.jsonl').is_file()
    # groups of the plan outside --roles are filtered too, and reported
    assert _cli(tmp_path, 'fetch', 'VOD-E910_c3', '--plan', str(plan_a), '--workers', '1', '--roles', 'train',
                '--out-root', str(scratch / 'vod' / 'data' / 'other2')) == 3
    s = _summary(tmp_path, 'VOD-E910_c3')
    assert s['frames_ok'] == 0 and len(s['missing_npz_groups']) == len(pa['groups'])


def test_legacy_frames_jsonl_refuses_a_superset_plan(tmp_path):
    exposure = {}
    plan = TC.synth_plan(exposure)
    one = dict(plan, groups=plan['groups'][:2])
    state = tmp_path / 'done'
    state.mkdir()
    out = tmp_path / 'data'
    out.mkdir()
    rows = []
    for g in one['groups']:
        recs = [dict(id=f"{g['group']}-0", dataset=g['dataset'], group=g['group'], role=g['role'], npz_sha256='s',
                     status='ok')]
        (state / f"{C.state_key(g, 'native')}.json").write_text(json.dumps(recs))
        rows += recs
    assert C.frames_plan_refusal(out, one, 'sha', 'native', state) is None          # no frames.jsonl yet
    (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert C.frames_plan_refusal(out, one, 'sha', 'native', state) is None
    assert 'have no row' in C.frames_plan_refusal(out, plan, 'sha', 'native', state)
    assert 'not a frame of this plan' in C.frames_plan_refusal(out, one, 'sha', 's7', state)
    (out / C.PLAN_SIDECAR).write_text('{')
    assert 'unreadable sidecar' in C.frames_plan_refusal(out, one, 'sha', 'native', state)


# ------------------------------------------------------------------------------------------------------------------
# H1: row option splits
# ------------------------------------------------------------------------------------------------------------------
def _ns(manifest, **opts):
    return HA._row_namespace(manifest, 'cpu', TOKENS, opts)


def test_default_row_protocol_and_args_unchanged(tmp_path):
    m = tmp_path / 'frames.jsonl'
    m.write_text('{}\n')
    ns = _ns(m)
    want = dict(splits='dev_select', tokens=TOKENS, max_area=400000, decode_grid='image', grid_mismatch='error',
                min_pixels=50, frames_sha256=HA.T.sha256_file(m), limit=None)
    assert not hasattr(ns, 'splits') and HA._row_protocol(ns) == want
    assert HA._row_protocol(_ns(m, splits='dev_select')) == want
    assert HA._row_protocol(_ns(m, splits='train')) == dict(want, splits='train')
    for n, split in ((ns, 'dev_select'), (_ns(m, splits='train'), 'train')):
        a = HA.row_args(n, 'vitl', 'x', tmp_path / 'x', None, 1.0, []).teacher_eval_argv
        assert a[a.index('--splits') + 1] == split


@pytest.mark.parametrize('bad', ['dev_estimate', 'final', 'dev_select,train', '', None, ['train']])
def test_bad_splits_refused_before_anything_is_written(tmp_path, bad):
    model = TH.tiny_moge(0)
    teacher = TE.MoGeTeacher(model)
    m = tmp_path / 'frames.jsonl'
    m.write_text('{}\n')
    out = tmp_path / 'reads'
    with pytest.raises(ValueError, match='splits'):
        HA.read_backbone(copy.deepcopy(HA.teacher_backbone(teacher)), teacher=teacher, label='s', out_dir=out,
                         manifest=m, device='cpu', tokens=TOKENS, splits=bad)
    with pytest.raises(ValueError, match='splits'):
        HA.controls(teacher, out, m, 'cpu', TOKENS, splits=bad)
    with pytest.raises(ValueError, match='splits'):
        HA.read_control('vitl', out_dir=out, manifest=m, device='cpu', tokens=TOKENS, splits=bad)
    assert not out.exists()


# ------------------------------------------------------------------------------------------------------------------
# H2 / H3: folders and control reads
# ------------------------------------------------------------------------------------------------------------------
def test_train_read_and_controls_on_the_tiny_teacher(planned, tmp_path, monkeypatch):
    TH._fixed_memory(monkeypatch)
    teacher = TE.MoGeTeacher(TH.tiny_moge(0))
    out = tmp_path / 'reads'
    opts = TH._api_opts(tmp_path)
    ctl = HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': TH.tiny_moge(7)},
                      splits='train', **opts)
    r = HA.read_backbone(copy.deepcopy(HA.teacher_backbone(teacher)), teacher=teacher, label='copy', out_dir=out,
                         manifest=planned['manifest'], device='cpu', tokens=TOKENS, splits='train', **opts)
    assert sorted(p.name for p in out.iterdir()) == [f'B{TOKENS}_train', f'L{TOKENS}_train', 'copy_train']
    assert r['status'] == ctl['vitl']['status'] == 'complete' and r['n_ok'] == 8
    for d in out.iterdir():
        with (d / 'per_image.csv').open() as fh:
            assert {x['split'] for x in csv.DictReader(fh)} == {'train'}
        assert json.loads((d / 'identity.json').read_text())['row_identity']['protocol']['splits'] == 'train'
    # analyze --split train end to end; the default split finds no rows
    argv = ['analyze', '--rows', str(out), '--controls', str(out), '--split', 'train', '--draws', '200', '--out',
            str(tmp_path / 'an')]
    assert TH.run_cli(argv) == 0
    res = json.loads((tmp_path / 'an' / 'summary.json').read_text())['result']
    assert res['subjects'] == ['copy'] and ', train, 1200 tokens' in res['protocol']
    assert TH.run_cli(['analyze', '--rows', str(out), '--controls', str(out), '--out', str(tmp_path / 'an2')]) == 1


def _fake_run(calls):
    def run(ns, teacher=None):
        calls.append((ns, teacher))
        out = Path(ns.out)
        (out / 'per_image.csv').write_text('id,mode,status\na,U,ok\n')
        (out / 'summary.json').write_text(json.dumps(dict(status='complete')))
        (out / 'environment.json').write_text(json.dumps(dict(vodepth_sha256=dict(combined=HA.code_identity()))))
        return 0
    return run


def test_read_control_wiring_without_weights(tmp_path, monkeypatch):
    calls, env = [], []
    monkeypatch.setattr(TE, 'run', _fake_run(calls))
    monkeypatch.setattr(HA, '_env_setup', lambda: env.append(1))
    m = tmp_path / 'frames.jsonl'
    m.write_text('{}\n')
    out = tmp_path / 'ctl'
    for key, name in (('vitl', 'L1200_train'), ('vitb', 'B1200_train')):
        r = HA.read_control(key, out_dir=out, manifest=m, device='cpu')
        ns, teacher = calls[-1]
        a = ns.teacher_eval_argv
        assert teacher is None and ns.model == key and r['status'] == 'complete' and r['skipped'] is False
        assert r['registered'] is True and Path(r['row_dir']) == out / name and r['n_ok'] == 1
        for flag, value in (('--model', key), ('--splits', 'train'), ('--tokens', '1200'), ('--expect-sha', 'pinned'),
                            ('--frames', str(m))):
            assert a[a.index(flag) + 1] == value
        assert '--weights' not in a
        idj = json.loads((out / name / 'identity.json').read_text())
        assert idj['api'] == 'harness.read_control' and idj['row_identity']['protocol']['splits'] == 'train'
        assert idj['row_identity']['code'] == HA.code_identity() and idj['row_identity']['kind'] == 'control'
        again = HA.read_control(key, out_dir=out, manifest=m, device='cpu')
        assert again['skipped'] is True and len(calls) == (1 if key == 'vitl' else 2)
    assert env
    m.write_text('{"other": 1}\n')                      # another manifest: refused, not re-scored
    with pytest.raises(HA.ResumeRefused, match='another row identity'):
        HA.read_control('vitl', out_dir=out, manifest=m, device='cpu')
    w = tmp_path / 'vitb.pt'
    HA.read_control('vitb', out_dir=out, manifest=m, device='cpu', splits='dev_select', weights_b=str(w))
    ns = calls[-1][0]
    assert ns.teacher_eval_argv[ns.teacher_eval_argv.index('--weights') + 1] == str(w)
    assert (out / 'B1200_dev' / 'per_image.csv').is_file()
    with pytest.raises(ValueError, match='model_key'):
        HA.read_control('vitg', out_dir=out, manifest=m, device='cpu')
    monkeypatch.setattr(TE, 'run', lambda ns, teacher=None: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        HA.read_control('vitl', out_dir=tmp_path / 'k', manifest=m, device='cpu')


# ------------------------------------------------------------------------------------------------------------------
# H4: analyze --split
# ------------------------------------------------------------------------------------------------------------------
def _rows(folder: Path, label: str, b: float, split: str) -> Path:
    """TH._write_rows_g on groups of `split`."""
    TH._write_rows_g(folder, label, TH._const(b))
    with (folder / 'per_image.csv').open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r['split'] = split
        r['group'] = TH._grp(r['family'], split, f"g{r['id'].split('-')[1]}")
        r['bucket'] = TH.group_bucket(r['family'], r['group'], 'vod1')
    with (folder / 'per_image.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, TE.FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return folder


def _cfg(folder: Path, splits: str):
    p = folder / 'config.json'
    p.write_text(json.dumps(dict(json.loads(p.read_text()), splits=splits)))


def _tree(root: Path, split: str, suffix: str):
    s = _rows(root / f'S{suffix}', 'student', 0.2, split)
    _rows(root / f'L1200{suffix}', 'vitl', 0.0, split)
    _rows(root / f'B1200{suffix}', 'vitb', 0.3, split)
    return s


def _analyze(tmp_path, name, *extra):
    rc = TH.run_cli(['analyze', '--out', str(tmp_path / name), '--draws', '200', *extra])
    return rc, json.loads((tmp_path / name / 'summary.json').read_text())['result']


def test_analyze_split_checks(tmp_path):
    root = tmp_path / 'rows'
    s = _tree(root, 'train', '_train')
    _tree(root, 'dev_select', '_dev')
    rc, tr = _analyze(tmp_path, 'tr', '--rows', str(root), '--controls', str(root), '--split', 'train')
    assert rc == 0 and ', train, 1200' in tr['protocol'] and {x['split'] for x in tr['runs']} == {'train'}
    assert {Path(x['path']).parent.name for x in tr['inputs']} == {'S_train', 'L1200_train', 'B1200_train'}
    rc, dv = _analyze(tmp_path, 'dv', '--rows', str(root), '--controls', str(root))
    assert rc == 0 and {Path(x['path']).parent.name for x in dv['inputs']} == {'S_dev', 'L1200_dev', 'B1200_dev'}
    assert 'split' not in json.loads((tmp_path / 'dv' / 'config.json').read_text())
    comp = lambda r: [(c['subject'], c['ref'], c['mode'], c['metric'], c['point']) for c in r['comparisons']]  # noqa
    assert comp(tr) == comp(dv)
    # explicit default equals the implicit one
    rc, dv2 = _analyze(tmp_path, 'dv2', '--rows', str(root), '--controls', str(root), '--split', 'dev_select')
    assert rc == 0 and dv2['comparisons'] == dv['comparisons'] and dv2['protocol'] == dv['protocol']
    # mixing: a dev row under --split train, a train row under the default
    d = _rows(root / 'other_dev', 'other', 0.2, 'dev_select')
    rc, r = _analyze(tmp_path, 'm1', '--rows', f'{s},{d}', '--controls', str(root), '--split', 'train')
    assert rc == 1 and 'train rows only' in r['error']
    rc, r = _analyze(tmp_path, 'm2', '--rows', str(s), '--controls', str(root))
    assert rc == 1 and 'dev_select rows only' in r['error']
    rc, r = _analyze(tmp_path, 'm3', '--runs', str(s / 'per_image.csv'), str(root / 'L1200_dev' / 'per_image.csv'),
                     str(root / 'B1200_dev' / 'per_image.csv'), '--subjects', 'student', '--split', 'train')
    assert rc == 1 and 'train rows only' in r['error']
    with pytest.raises(SystemExit, match='e003'):
        _analyze(tmp_path, 'e3', '--rows', str(s), '--controls', str(root), '--split', 'train', '--e003', str(root))
    with pytest.raises(SystemExit):
        _analyze(tmp_path, 'est', '--rows', str(s), '--controls', str(root), '--split', 'dev_estimate')
    # recorded protocol split differs from the analysed one
    _cfg(s, 'dev_select')
    rc, r = _analyze(tmp_path, 'c1', '--rows', str(s), '--controls', str(root), '--split', 'train')
    assert rc == 1 and 'recorded splits' in r['error']
    _cfg(s, 'train')
    (s / 'identity.json').write_text(json.dumps(dict(row_identity=dict(protocol=dict(splits='dev_select')))))
    rc, r = _analyze(tmp_path, 'c2', '--rows', str(s), '--controls', str(root), '--split', 'train')
    assert rc == 1 and 'protocol splits' in r['error']
    _cfg(root / 'S_dev', 'train,dev_select')                       # an E003-style teacher_eval row
    rc, r = _analyze(tmp_path, 'c3', '--rows', str(root / 'S_dev'), '--controls', str(root))
    assert rc == 0


# ------------------------------------------------------------------------------------------------------------------
# review additions
# ------------------------------------------------------------------------------------------------------------------
def test_analyze_split_refuses_other_splits_without_the_parser():
    for bad in ('dev_estimate', 'final', '', None):
        with pytest.raises(ValueError, match='split'):
            HA._analyze_split(HA.argparse.Namespace(split=bad))
    assert HA._analyze_split(HA.argparse.Namespace()) == 'dev_select'


def test_control_row_without_identity_json(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(TE, 'run', _fake_run(calls))
    monkeypatch.setattr(HA, '_env_setup', lambda: {})
    m = tmp_path / 'frames.jsonl'
    m.write_text('{}\n')
    teacher = TE.MoGeTeacher(TH.tiny_moge(0))
    for split, name in (('train', 'L1200_train'), ('dev_select', 'L1200_dev')):
        out = tmp_path / split
        HA.read_control('vitl', out_dir=out, manifest=m, device='cpu', splits=split)
        (out / name / 'identity.json').unlink()
        with pytest.raises(HA.ResumeRefused, match='without identity.json'):
            HA.read_control('vitl', out_dir=out, manifest=m, device='cpu', splits=split)
    with pytest.raises(HA.ResumeRefused, match='without identity.json'):
        HA.controls(teacher, tmp_path / 'train', m, 'cpu', HA.TOKENS, models={'vitb': TH.tiny_moge(7)}, splits='train')
    # controls() on dev_select still accepts a complete row written by `eval` (no identity.json)
    n = len(calls)
    res = HA.controls(teacher, tmp_path / 'dev_select', m, 'cpu', HA.TOKENS, models={'vitb': TH.tiny_moge(7)})
    assert res['vitl']['skipped'] is True and res['vitb']['skipped'] is False and len(calls) == n + 1


def test_read_control_resume_identity_and_given_teachers(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(TE, 'run', _fake_run(calls))
    monkeypatch.setattr(HA, '_env_setup', lambda: {})
    m = tmp_path / 'frames.jsonl'
    m.write_text('{}\n')
    out = tmp_path / 'c'
    HA.read_control('vitl', out_dir=out, manifest=m, device='cpu')
    d = out / 'L1200_train'
    assert json.loads((d / 'identity.json').read_text())['row_identity']['teacher'] == HA.PINNED_TEACHER
    with pytest.raises(HA.ResumeRefused, match='teacher'):          # a non-pinned sha is another identity
        HA.read_control('vitl', out_dir=out, manifest=m, device='cpu', expect_sha='none')
    # an incomplete row of the same identity is resumed, not skipped
    (d / 'summary.json').write_text(json.dumps(dict(status='partial')))
    r = HA.read_control('vitl', out_dir=out, manifest=m, device='cpu')
    assert r['skipped'] is False and calls[-1][0].resume is True and len(calls) == 2
    # another code identity is refused
    (d / 'environment.json').write_text(json.dumps(dict(vodepth_sha256=dict(combined='other'))))
    with pytest.raises(HA.ResumeRefused, match='code identity'):
        HA.read_control('vitl', out_dir=out, manifest=m, device='cpu')
    # given teacher objects are identified by their weights; the vitl load_teacher object is not a vitb control
    teacher = TE.MoGeTeacher(TH.tiny_moge(0))
    for key in ('vitl', 'vitb'):
        r = HA.read_control(key, out_dir=tmp_path / 'g', manifest=m, device='cpu', teacher=teacher)
        assert calls[-1][1] is teacher
        assert json.loads((Path(r['row_dir']) / 'identity.json').read_text())['row_identity']['teacher'] \
            .startswith('injected:')
    teacher.harness_record = dict(identity='sha256:x', backbone_sha256=HA.backbone_digest(HA.teacher_backbone(teacher)))
    with pytest.raises(ValueError, match='vitl'):
        HA.read_control('vitb', out_dir=tmp_path / 'h', manifest=m, device='cpu', teacher=teacher)
    assert not (tmp_path / 'h').exists()


def test_legacy_frames_jsonl_rewrite_must_be_a_no_op(tmp_path):
    plan = TC.synth_plan({})
    one = dict(plan, groups=plan['groups'][:2])
    state, out = tmp_path / 'done', tmp_path / 'data'
    state.mkdir()
    out.mkdir()
    rows = []
    for g in one['groups']:
        recs = [dict(id=f"{g['group']}-{i}", dataset=g['dataset'], group=g['group'], role=g['role'],
                     npz_sha256=f's{i}', npz=f"{g['group']}-{i}.npz", status='ok') for i in range(2)]
        for r in recs:
            (out / r['npz']).write_text('x')
        (state / f"{C.state_key(g, 'native')}.json").write_text(json.dumps(recs + [dict(id='bad', status='failed')]))
        rows += recs

    def refusal(rr, p=one, layout='native'):
        (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rr))
        return C.frames_plan_refusal(out, p, 'sha', layout, state)
    assert refusal(rows) is None
    assert 'would add frames' in refusal(rows[1:])
    assert 'have no row' in refusal(rows[2:])
    assert 'not a frame of this plan' in refusal([dict(rows[0], npz_sha256='other')] + rows[1:])
    assert 'not in this plan' in refusal([dict(rows[0], role='nope')] + rows[1:])
    (out / rows[0]['npz']).unlink()
    assert 'would drop rows' in refusal(rows)
    assert 'cannot be checked' in refusal([dict(dataset='x')])
    unexposed = dict(one, policy={FAM: {'train_unexposed': True}})
    assert 'train_unexposed' in refusal(rows, unexposed)
    # sidecar: same plan and layout only
    (out / C.PLAN_SIDECAR).write_text(json.dumps(dict(plan_sha256='sha', layout='native')))
    assert refusal(rows) is None
    assert 'records plan sha256' in refusal(rows, layout='s7')
    (out / C.PLAN_SIDECAR).write_text(json.dumps(dict(plan_sha256='zzz', layout='native')))
    assert 'records plan sha256' in refusal(rows)


def test_analyze_split_h16c_control_and_listed_splits(tmp_path):
    root = tmp_path / 'rows'
    _tree(root, 'train', '_train')
    s = _rows(root / 'student+TRA_train', 'student+TRA', 0.1, 'train')
    ctl = _rows(root / 'vitl+TRA_train', 'vitl+TRA', 0.001, 'train')
    argv = ['--rows', str(root), '--controls', str(root), '--split', 'train']
    rc, r = _analyze(tmp_path, 'ok', *argv)
    assert rc == 0 and list(r['h16c_reads']) == ['vitl+TRA']
    _cfg(ctl, 'dev_select')                     # the control's own record is checked, not only its split column
    rc, r = _analyze(tmp_path, 'bad', *argv)
    assert rc == 1 and 'recorded splits' in r['error']
    _rows(ctl, 'vitl+TRA', 0.001, 'dev_select')
    rc, r = _analyze(tmp_path, 'dev', *argv)
    assert rc == 1 and 'must be train' in r['error']
    _rows(ctl, 'vitl+TRA', 0.001, 'train')
    _cfg(s, 'train,dev_select')                 # a train analysis needs a record of exactly 'train'
    rc, r = _analyze(tmp_path, 'multi', *argv)
    assert rc == 1 and 'recorded splits' in r['error']
