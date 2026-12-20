"""Interruption, incremental output, checkpointing, resumption; later-stage failure must not repeat completed inference; changed inputs are refused."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT, run_launcher
from pilots.common import records
from pilots.launch import mock_models as MM


def calls(root, kind):
    return MM.count_calls(kind, Path(root))


def run_module(root, module, *args, env_extra=None):
    nonet = Path(root) / 'nonet'
    env = dict(os.environ, PILOTS_MOCK_ROOT=str(root), PYTHONPATH=str(nonet), OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', **(env_extra or {}))
    return subprocess.run([sys.executable, '-B', '-m', module, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


def test_interrupted_geocalib_resumes_without_repeating_inference(world):
    r = run_launcher(world, '--execute-all', '--skip', 'T0,C0', '--until', 'A4', env_extra={'PILOTS_MOCK_FAIL_AFTER': 'geocalib:120'})
    assert r.returncode != 0 and 'STOPPED at A4' in r.stdout
    part = records.read_jsonl(world / 'runs' / 'pa_geocalib' / 'geocalib.jsonl')
    assert 15 <= len(part) < 87                                                      # incremental output: what was done before the interruption is on disk
    assert json.loads((world / 'runs' / 'pa_geocalib' / 'stage_state.json').read_text())['status'] == 'failed'
    before = calls(world, 'geocalib')
    assert before == 120
    r2 = run_launcher(world, '--execute-all', '--skip', 'T0,C0', '--until', 'A4')
    assert r2.returncode == 0, r2.stdout[-1500:]
    for s in ('A1', 'A2', 'A3'):
        assert f'{s}: already completed with this command (exit 0): skipped' in r2.stdout                  # earlier steps are not repeated
    assert calls(world, 'geocalib') == 120 - len(part) + 87                           # smoke + convention-check calls (120 - len(part) before A4) + each of the 87 views exactly once
    st = json.loads((world / 'runs' / 'pa_geocalib' / 'stage_state.json').read_text())
    assert st['status'] == 'complete' and st['n_resumes'] == 1
    assert len({r['view_id'] for r in records.read_jsonl(world / 'runs' / 'pa_geocalib' / 'geocalib.jsonl')}) == 87
    assert (world / 'runs' / 'pa_geocalib' / 'resumes.jsonl').exists()


def test_crash_between_checkpoint_and_log_does_not_repeat_the_forward_pass(launched, tmp_path):
    root = tmp_path / 'root'
    shutil.copytree(launched['root'], root)
    n_before = calls(root, 'foundation_raw')
    jl = root / 'runs' / 'dense_A.vitl' / 'eval_arms.jsonl'
    lines = jl.read_text().splitlines()
    jl.write_text('\n'.join(lines[:-6]) + '\n')                                       # six views were checkpointed (npz) but never logged
    sp = root / 'runs' / 'dense_A.vitl' / 'stage_state.json'
    st = json.loads(sp.read_text()); st['status'] = 'running'; sp.write_text(json.dumps(st))
    r = run_module(root, 'pilots.common.run_dense_pass', 'A.vitl', '--execute', '--focal-file', 'auto')
    assert r.returncode == 0, r.stdout + r.stderr
    assert calls(root, 'foundation_raw') == n_before                                  # recovered from the checkpoints: ZERO new network forwards
    assert len({x['view_id'] for x in records.read_jsonl(jl)}) == 87
    assert json.loads(sp.read_text())['status'] == 'complete' and json.loads(sp.read_text())['n_model_forwards_this_invocation'] == 0


def test_interrupted_dense_pass_resumes_exactly(world):
    r = run_launcher(world, '--execute-all', '--skip', 'T0,C0', '--until', 'A7.0a')
    assert r.returncode == 0, r.stdout[-1500:]
    base = calls(world, 'foundation_raw')
    bad = run_module(world, 'pilots.common.run_dense_pass', 'A.vitl', '--execute', '--focal-file', 'auto', env_extra={'PILOTS_MOCK_FAIL_AFTER': f'foundation_raw:{base + 30}'})
    assert bad.returncode != 0
    assert calls(world, 'foundation_raw') == base + 30
    ok = run_module(world, 'pilots.common.run_dense_pass', 'A.vitl', '--execute', '--focal-file', 'auto')
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert calls(world, 'foundation_raw') == base + 87                               # 30 before the interruption + the remaining 57: none repeated
    assert json.loads((world / 'runs' / 'dense_A.vitl' / 'stage_state.json').read_text())['n_model_forwards_this_invocation'] == 57


def test_failure_in_a_later_stage_never_repeats_completed_inference(launched, tmp_path):
    root = tmp_path / 'root'
    shutil.copytree(launched['root'], root)
    counts = {k: calls(root, k) for k in ('geocalib', 'foundation_raw', 'detector', 'segmenter')}
    audit = root / 'runs' / 'pb_audit' / 'audit_instances.jsonl'
    backup = audit.read_bytes()
    audit.unlink()                                                                   # a prerequisite of the P-emp variant disappears
    for s in ('B5.2', 'B6.2'):
        (root / 'runs' / f'{s}.status.json').unlink()
    shutil.rmtree(root / 'runs' / 'pb_fuse_A.vitl_P-emp_K_known'); shutil.rmtree(root / 'runs' / 'pb_eval_A.vitl_P-emp_K_known')
    r = run_launcher(root, '--execute-all', '--skip', 'T0,B4a')
    assert r.returncode != 0 and 'STOPPED at B5.2' in r.stdout
    assert counts == {k: calls(root, k) for k in counts}                             # nothing was re-inferred by the failed attempt
    audit.write_bytes(backup)
    r2 = run_launcher(root, '--execute-all', '--skip', 'T0,B4a')
    assert r2.returncode == 0, r2.stdout[-1200:]
    assert counts == {k: calls(root, k) for k in counts}                             # nor by the repair run
    assert (root / 'runs' / 'pb_eval_A.vitl_P-emp_K_known' / 'evaluation.json').exists()
    assert r2.stdout.count('already completed with this command') >= 25


def test_completed_stage_is_not_recomputed_and_changed_inputs_are_refused(launched, tmp_path):
    root = tmp_path / 'root'
    shutil.copytree(launched['root'], root)
    r = run_module(root, 'pilots.pa.run_pa_analysis', '--execute')
    assert r.returncode == 0 and 'already complete' in r.stdout
    g = root / 'runs' / 'pa_geocalib' / 'geocalib.jsonl'
    rows = records.read_jsonl(g)
    rows[0]['f_norm'] *= 1.5
    g.write_text('\n'.join(json.dumps(x) for x in rows) + '\n')                       # upstream output silently changed
    r2 = run_module(root, 'pilots.pa.run_pa_analysis', '--execute')
    assert r2.returncode != 0 and 'inputs changed' in (r2.stdout + r2.stderr)
    r3 = run_module(root, 'pilots.pa.run_pa_analysis', '--execute', '--force')
    assert r3.returncode == 0 and 'already complete' not in r3.stdout


def test_retry_failed_views_only(world):
    r = run_launcher(world, '--execute-all', '--skip', 'T0,C0', '--until', 'A3')
    assert r.returncode == 0
    sp = world / 'runs' / 'pa_geocalib'
    run_module(world, 'pilots.pa.run_geocalib', '--execute', '--smoke', '6')
    p = world / 'runs' / 'pa_geocalib_smoke6' / 'geocalib.jsonl'
    rows = records.read_jsonl(p)
    rows[0] = {'view_id': rows[0]['view_id'], 'family': rows[0]['family'], 'failed': True, 'reason': 'injected'}
    p.write_text('\n'.join(json.dumps(x) for x in rows) + '\n')
    st = p.parent / 'stage_state.json'
    s = json.loads(st.read_text()); s['status'] = 'failed'; st.write_text(json.dumps(s))
    n = calls(world, 'geocalib')
    run_module(world, 'pilots.pa.run_geocalib', '--execute', '--smoke', '6', '--retry-failed')
    assert calls(world, 'geocalib') == n + 1                                         # only the one failed view was recomputed
    latest = records.read_latest(p)
    assert len(latest) == 6 and not any(x.get('failed') for x in latest)


def test_unloadable_model_fails_the_stage_instead_of_logging_per_view_failures(small_world, monkeypatch):
    """Regression (found when the suite ran against a real, un-downloaded asset directory): a missing-weights error was recorded as a per-view failure and the stage ended 'complete'."""
    from pilots.common import backends, runtime as RT, stage as ST
    from pilots.pb import stages as S
    def boom(*a, **k):
        raise FileNotFoundError('weights missing')
    monkeypatch.setattr(backends, 'detector', boom)
    with pytest.raises(ST.StageAbort, match='could not be loaded'):
        S.detect_stage('d', 's', 'cpu')
    st = json.loads((RT.runs_dir() / 'pb_detect' / 'stage_state.json').read_text())
    assert st['status'] == 'failed' and 'weights missing' in st.get('error', json.dumps(st))
    assert not records.read_jsonl(RT.runs_dir() / 'pb_detect' / 'detect_log.jsonl')                 # no fake per-view failure records


def test_consecutive_failures_trip_the_breaker():
    from pilots.common import stage as ST
    b = ST.FailureBreaker(limit=3)
    b.fail('x'); b.ok(); b.fail('x'); b.fail('x')
    with pytest.raises(ST.StageAbort):
        b.fail('x')


def test_empty_string_and_relative_names_are_not_hashed_as_directories(tmp_path, monkeypatch):
    from pilots.common import stage as ST
    (tmp_path / 'a').mkdir()
    monkeypatch.chdir(tmp_path)
    d1 = ST.digest_inputs({'families': '', 'x': 'pilots'})
    (tmp_path / 'a' / 'f').write_text('hello')                                   # the current directory changes; the digest must not
    (tmp_path / 'pilots').mkdir()
    assert ST.digest_inputs({'families': '', 'x': 'pilots'}) == d1
    f = tmp_path / 'in.txt'
    f.write_text('1'); d2 = ST.digest_inputs({'f': f})
    f.write_text('2')
    assert ST.digest_inputs({'f': f}) != d2 and ST.digest_inputs({'f': str(f)}) != d2                # absolute paths / Path objects are still content-hashed


def test_legacy_stage_state_is_migrated_once_and_recorded(small_world):
    from pilots.common import records, stage as ST
    h = ST.begin('legacy_stage', {'k': 1})
    h.finish()
    sp = h.path / 'stage_state.json'
    st = json.loads(sp.read_text()); st.pop('digest_scheme'); st['inputs_digest'] = 'f' * 64; sp.write_text(json.dumps(st))
    h2 = ST.begin('legacy_stage', {'k': 1})
    assert h2.skip and json.loads(sp.read_text())['digest_migrated_from'] == 'f' * 64
    assert [r for r in records.read_jsonl(h.path / 'resumes.jsonl') if r.get('event') == 'digest_scheme_migrated']
    with pytest.raises(ST.StageInputsChanged):
        ST.begin('legacy_stage', {'k': 2})                                      # after migration the check is strict again
