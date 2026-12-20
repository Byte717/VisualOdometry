"""End-to-end test on the mock world through the real sequential launcher (subprocesses, network blocked, mock backends): every stage, every prior variant, refusal paths, evaluation,
per-family aggregation and the session-2 gate, plus the accounting/snapshot artefacts produced along the way."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pilots.common import records
from pilots.launch import accounting as AC, mock_models as MM


def J(root, *p):
    return json.loads((Path(root) / 'runs' / Path(*p)).read_text())


def L(root, *p):
    return records.read_latest(Path(root) / 'runs' / Path(*p))


def test_every_launcher_step_succeeds_without_network_or_real_models(launched):
    r, root = launched['proc'], launched['root']
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    st = {p.name.split('.status')[0]: json.loads(p.read_text()) for p in (root / 'runs').glob('*.status.json')}
    assert st.pop('B4a')['exit_status'] == 3                                       # Tier-1 STOP recorded as such, not as a crash
    assert len(st) >= 32 and all(v['exit_status'] == 0 for v in st.values())
    logs = '\n'.join(p.read_text() for p in (root / 'runs').glob('*.log'))
    assert 'NETWORK ACCESS ATTEMPTED' not in logs and 'Traceback' not in logs
    for s in ('A1', 'A4', 'A7.0b', 'A7.1b', 'B3', 'B4', 'B5.0', 'B6.6'):
        assert s in st


def test_stage_states_are_complete_and_inference_counts_are_exact(launched):
    root = launched['root']
    for name in ('pa_geocalib', 'dense_A.vitl', 'dense_foundationgeo', 'pb_detect', 'pa_analysis', 'pb_audit', 'pc0'):
        assert J(root, name, 'stage_state.json')['status'] == 'complete', name
    assert J(root, 'dense_A.vitl', 'stage_state.json')['n_model_forwards_this_invocation'] == 87
    assert len(L(root, 'pa_geocalib', 'geocalib.jsonl')) == 87 and len(L(root, 'pb_detect', 'detect_log.jsonl')) == 87
    assert not [r for r in L(root, 'pa_geocalib', 'geocalib.jsonl') if r.get('failed')]
    det = L(root, 'pb_detect', 'detect_log.jsonl')
    assert not [r for r in det if r.get('failed')] and any(r.get('n_det') == 0 for r in det)           # zero detections is a normal outcome (regression: it used to be logged as a failure)


def test_object_extent_recovery_and_physical_prior_lookup(launched):
    root = launched['root']
    truth = json.loads((root / 'truth.json').read_text())
    fz = [r for r in L(root, 'pb_fuse_A.vitl_P-phys_K_known', 'fused.jsonl') if not r.get('skipped') and r['n_inliers'] >= 1]
    typical = [r for r in fz if not truth[r['view_id']]['atypical']]
    assert len(typical) >= 30
    err = []
    for r in typical:
        o = [x for x in r['objects'] if x.get('used')][0]
        err.append(math.log(o['extent_m']) - (math.log(truth[r['view_id']]['person_height']) - truth[r['view_id']]['ell']))      # extent of the UNDER-/OVER-scaled foundation depth
        assert o['prior_variant'] == 'P-phys' and o['prior_centre_provenance'] == 'physical_table' and o['prior_spread_provenance'] == 'physical_table'
    assert abs(np.median(err)) < 0.03 and np.std(err) < 0.06                       # recovered from RGB-only detections + dense depth, within pixel-quantisation error
    # the cue (log prior - log extent) estimates the oracle log scale
    ev = {r['view_id']: r for r in L(root, 'dense_A.vitl', 'eval_arms.jsonl')}
    m = np.array([[[x for x in r['objects'] if x.get('used')][0]['m_modes'][0], ev[r['view_id']]['arms']['known_K']['ystar']] for r in typical])
    assert abs(np.mean(m[:, 0] - m[:, 1])) < 0.03 and np.corrcoef(m[:, 0], m[:, 1])[0, 1] > 0.6


def test_variants_keep_physical_prior_and_dataset_fitted_fields_apart(launched):
    root = launched['root']
    prov = {v: J(root, f'pb_eval_A.vitl_{v}_K_known', 'evaluation.json')['prior_provenance_counts'] for v in ('P-phys', 'P-physpmeas', 'P-emp')}
    assert set(prov['P-phys']) == {'P-phys|centre=physical_table|spread=physical_table'}
    assert all(k.startswith('P-phys+meas|centre=physical_table|spread=dataset_fitted') for k in prov['P-physpmeas'])
    assert all(k.startswith('P-emp|centre=dataset_fitted') for k in prov['P-emp'])
    for v in ('P-phys', 'P-physpmeas', 'P-emp'):
        cfg = J(root, f'pb_fuse_A.vitl_{v}_K_known', 'config.json')
        assert cfg['variant'].replace('+', 'p') == v.replace('+', 'p') and cfg['instance_meas_sd_provenance'] == 'preset constant (not fitted)'


def test_joint_focal_and_scale_estimation_improves_on_the_baseline(launched):
    root = launched['root']
    truth = json.loads((root / 'truth.json').read_text())
    ev = {r['view_id']: r for r in L(root, 'dense_A.vitl', 'eval_arms.jsonl')}
    fz = [r for r in L(root, 'pb_fuse_A.vitl_P-phys_U_solver', 'fused.jsonl') if not r.get('skipped') and r['n_inliers'] >= 1 and not truth[r['view_id']]['atypical']]
    assert len(fz) >= 25 and all(r['n_focal_cues'] == 1 for r in fz)
    ys = np.array([ev[r['view_id']]['arms']['solver']['ystar'] for r in fz])
    base = np.array([r['y_base'] for r in fz])
    tt = np.array([r['t_hat'] for r in fz])
    assert np.sqrt(np.mean((tt - ys) ** 2)) < 0.9 * np.sqrt(np.mean((base - ys) ** 2))        # the unknown-camera estimate of the correction beats the constant baseline
    # the posterior on delta = log f_assumed - log f_true moves toward the truth
    man = {json.loads(l)['id']: json.loads(l) for ds in ('av2', 'sunrgbd', 'arkitscenes', 'tum') for l in (root / 'campaign' / 'manifests' / f'{ds}_samples.jsonl').read_text().splitlines()}
    d_true = np.array([math.log(r['focal_assumed']) - math.log(man[r['view_id']]['K'][0] / (0.5 * math.hypot(*man[r['view_id']]['hw']))) for r in fz])
    d_hat = np.array([r['delta_hat'] for r in fz])
    assert np.mean(np.abs(d_hat - d_true)) < np.mean(np.abs(d_true - np.median(d_true))) * 1.2 + 0.02
    assert all(r['regime'] == 'U' and r['up_source'] == 'geocalib' for r in fz)


def test_refusal_and_baseline_fallback_paths(launched):
    root = launched['root']
    truth = json.loads((root / 'truth.json').read_text())
    fz = [r for r in L(root, 'pb_fuse_A.vitl_P-phys_K_known', 'fused.jsonl') if not r.get('skipped')]
    none = [r for r in fz if r['n_inliers'] == 0]
    assert len(none) >= 8 and all(r['y_final'] == r['y_base'] and 'no_anchor' in r['flags'] and not r['applied'] for r in none)
    giants = [r for r in fz if truth[r['view_id']]['atypical'] and r['n_inliers'] >= 1]
    assert giants and all(abs(r['y_final'] - r['y_base']) <= 0.10 + 1e-9 for r in giants)         # the single-category cap bounds the damage of a wrongly sized object
    assert any(('single_category_capped' in r['flags']) or ('disagrees_with_baseline_refused' in r['flags']) for r in giants)
    assert all(0.0 <= r['weight'] <= 1.0 for r in fz)
    skipped = [r for r in L(root, 'pb_fuse_A.vitl_P-phys_K_known', 'fused.jsonl') if r.get('skipped')]
    assert not skipped                                                                            # every arm solved: nothing silently dropped


def test_evaluation_aggregation_and_gate(launched):
    root = launched['root']
    e = J(root, 'pb_eval_A.vitl_P-phys_K_known', 'evaluation.json')
    fams = {f['family']: f for f in e['vs_foundation']['families']}
    assert set(fams) == {'av2_ring', 'sun_kv1', 'sun_kv2', 'arkit_ipad', 'tum_fr1'}
    assert [k for k, f in fams.items() if f['adequate']] == [k for k in fams if k != 'tum_fr1'] and e['vs_foundation']['n_adequate'] == 4
    g = e['session2_gate_vs_foundation']
    assert g['unresolved_families'] == ['tum_fr1'] and g['verdict'] in ('FAIL', 'INCOMPLETE') and g['criteria']['5'] is None and g['criteria']['6'] == 'not_applicable_deterministic'
    assert 'tau_g' in ' '.join(e['not_measured']) and e['protocol'].startswith('K intrinsics')
    # the K-regime cue should help clearly on the mock (it is informative by construction) relative to the raw foundation and the constant baseline
    assert e['vs_foundation']['aggregate'][0] < -0.02 and e['vs_constant_baseline']['aggregate'][0] < 0
    pc = e['pilot_criteria']
    assert pc['HB5_not_recognition'] in (True, False, None) and pc['stop_tau_g'] is None                          # unmeasured criteria stay None, never silently passed
    u = J(root, 'pb_eval_A.vitl_P-phys_U_solver', 'evaluation.json')
    assert u['regime'] == 'U' and u['n_refusals'].get('no_anchor', 0) >= 8
    pa = J(root, 'pa_eval_A.vitl', 'evaluation.json')
    assert set(pa['arms']) == {'geocalib', 'cons_L+G', 'cons_FG+G', 'cons_L+FG+G', 'known'} and pa['arms']['known']['session2_gate']['verdict'] == 'ORACLE_DIAGNOSTIC'
    assert all(v['session2_gate']['verdict'] in ('FAIL', 'INCOMPLETE') for k, v in pa['arms'].items() if k != 'known')


def test_pa_recomposition_used_resolved_depths_not_the_true_focal_grid(launched):
    root = launched['root']
    recs = [r for r in L(root, 'dense_A.vitl', 'eval_arms.jsonl') if not r.get('failed')]
    r0 = recs[0]
    assert {'solver', 'cons_L+G', 'cons_FG+G', 'cons_L+FG+G', 'cons', 'known', 'solver_lo', 'solver_hi', 'known_lo', 'known_hi', 'cons_lo', 'cons_hi', 'known_K'} <= set(r0['arms'])
    for r in recs:
        a = r['arms']
        assert a['solver_hi']['focal'] == pytest.approx(a['solver']['focal'] * math.exp(0.03)) and a['cons_lo']['focal'] == pytest.approx(a['cons']['focal'] * math.exp(-0.03))
    # consensus arm focals are the predicted ones (not the dataset focal): they differ from the known arm's focal
    assert np.mean([abs(math.log(r['arms']['cons']['focal'] / r['arms']['known']['focal'])) for r in recs]) > 1e-3


def test_mock_mode_never_imported_torch_or_touched_real_paths(launched):
    root = launched['root']
    for p in (root / 'runs').glob('*.log'):
        assert 'depthModelMax' not in p.read_text()
    from pilots.common import runtime as RT
    import conftest
    assert conftest.real_runs_listing() == conftest.REAL_RUNS_AT_START


def test_accounting_and_ledger_untouched_after_downloads(launched):
    root = launched['root']
    assert (root / 'campaign' / 'download_ledger.json').read_bytes() == launched['ledger_before']          # the (mock) shared ledger was never written
    att = AC.read_jsonl(root / 'runs' / 'download_attempts.jsonl')
    ok = [a for a in att if a['status'] == 'ok']
    assert len(ok) == 6 and all(a['bytes'] == a['expected_bytes'] for a in ok)
    prop = AC.read_jsonl(root / 'runs' / 'ledger_proposals.jsonl')
    assert len(prop) == 6 and {p['sha256'] for p in prop} == {a['sha256'] for a in json.loads((root / 'remote' / 'assets.json').read_text())['PA'] + json.loads((root / 'remote' / 'assets.json').read_text())['PB']}


def test_each_run_records_its_source_snapshot(launched):
    root = launched['root']
    cfg = J(root, 'dense_A.vitl', 'config.json')
    snap = cfg['source_snapshot']
    assert snap['n_files'] == 1 and len(snap['tree_digest']) == 64 and snap['pilots_code_digest'] == cfg['code_digest']
    assert (root / 'runs' / 'dense_A.vitl' / 'source_snapshot.tar.gz').exists()
    # the snapshot id is identical for every stage of the experiment (same tree, same pilot code)
    ids = {J(root, d, 'config.json')['source_snapshot']['tree_digest'] for d in ('pa_geocalib', 'dense_foundationgeo', 'pb_detect', 'pb_audit')}
    assert len(ids) == 1


def test_ensemble_evaluation_arms_constants_and_fallbacks(launched):
    root = launched['root']
    e = J(root, 'pa_eval_ensemble', 'evaluation.json')
    assert e['n_views_scored'] == 87 and e['n_failed'] == 0
    comp = e['composite_absrel_adequate_families']
    assert comp['E_known_ORACLE'] < comp['E0_solver']                                   # the mock's focal error costs accuracy; the oracle-intrinsics ensemble recovers it
    pf = e['per_family']
    for fam, m in pf['E0_solver'].items():
        assert m['n_views'] > 0 and 0 < m['absrel'] < 1 and m['catastrophic_rate'] == 0.0
    # the constant for a family never uses that family: leave-one-family-out medians of TRAIN views of the others
    consts = e['constants_loo']['E0_solver']
    assert set(consts) == set(pf['E0_solver']) and len({round(c, 9) for c in consts.values()}) > 1
    g = e['comparisons_vs_E0_solver']['E2_cons3']['session2_gate_partial']
    assert g['verdict'] in ('FAIL', 'INCOMPLETE') and g['criteria']['6'] == 'not_applicable_deterministic' and g['criteria']['5'] is None
    assert e['comparisons_vs_E0_solver']['E_known_ORACLE']['aggregate'] < 0
    assert e['protocol'].startswith('common') and 'oracle' not in ' '.join(e['comparisons_vs_E0_solver']['E2_cons3'].keys()).lower()


def test_tier1_stop_halts_the_launcher_before_the_expensive_stages_and_tier1_detections_are_reused(launched):
    root, stop = launched['root'], launched['stop_proc']
    assert stop.returncode != 0 and 'STOPPED at B4a (exit 3)' in stop.stdout and 'TIER-1 DECISION: STOP' in (root / 'runs' / 'B4a.log').read_text()
    dec = J(root, 'pb_audit_bal24', 'tier1_decision.json')
    assert dec['decision'] == 'STOP' and dec['S1'] is True and dec['S2'] is False and dec['n_categories_pass'] == 1
    t1 = records.read_jsonl(Path(root) / 'runs' / 'pb_detect_bal24' / 'detect_log.jsonl')
    assert len(t1) == 87 and J(root, 'pb_detect_bal24', 'stage_state.json')['status'] == 'complete'      # every mock family has <= 24 scene groups: the balanced tier covers the whole mock world
    n_det_calls = MM.count_calls('detector', Path(root))
    assert n_det_calls == 87 + 6                                                            # 87 views detected exactly once (Tier-1 views reused, not recomputed) + 6 calls of the B2 smoke (3 views x CPU+MPS)
    full = records.read_jsonl(Path(root) / 'runs' / 'pb_detect' / 'detect_log.jsonl')
    assert len({r['view_id'] for r in full}) == 87
