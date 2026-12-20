import io
import json
import contextlib
import math
import sys

import numpy as np
import pytest

from pilots.common import records, run_dense_pass as RD
from pilots.launch import check_dependencies as CD, sequence as SQ
from pilots.pb import detect_segment as DS, folds as FD, measure_fuse as MF, priors as PR, pipeline as PL, run_pb, stages as ST_
from pilots.pc import dav2_selector as SEL, dp2_cached as PC
from synth import Scene


# ---------------------------------------------------------------- PC-0 on synthetic cached views: structure measured, controls, deployability flag
def _views(kappa_shared=0.0, seed=0, per_fam=40, fams=('av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense')):
    rng = np.random.default_rng(seed)
    views = []
    for fi, f in enumerate(fams):
        for i in range(per_fam):
            gt = rng.uniform(1.0, 9.0, 300)
            shared = rng.normal(0, 0.08)
            y_l, y_fg = shared * kappa_shared + rng.normal(0, 0.06), shared * kappa_shared + rng.normal(0, 0.06)
            y_dp = shared * kappa_shared + rng.normal(0, 0.08)
            mk = lambda y: np.log(gt) - y + rng.normal(0, 0.02, 300)
            views.append({'view_id': f'{f}_{i}', 'dataset': 'av2' if f == 'av2_ring' else 'sunrgbd', 'family': f, 'gkey': f'{f}:{i // 2}', 'gt': gt, 'yx': rng.uniform(0, 1, (300, 2)),
                          'A.vitl': mk(y_l), 'foundationgeo': mk(y_fg), 'depthpro2-l': mk(y_dp)})
    return views


def test_pc0_measures_error_structure_and_controls_on_synthetic_cached_views():
    for kappa, label in ((0.0, 'independent'), (1.0, 'shared')):
        views = _views(kappa)
        rows = PC.build(views)
        es = PC.error_structure(rows)
        if kappa == 0.0:
            assert abs(es['pooled_corr']) < 0.35                                      # measured, here (by construction) weak
        else:
            assert es['pooled_corr'] > 0.5                                            # the same code REPORTS shared error instead of assuming independence
        lod = PC.lodo_fusion(rows, 'cue_raw', n_boot=100)
        assert len(lod['families']) == 4 and set(lod['betas']) == {'av2_ring', 'sun_kv1', 'sun_kv2', 'sun_realsense'}
        ctl = PC.controls(rows, 'cue_raw')
        if kappa == 0.0:
            assert lod['all_family_geomean'] < -0.002 and lod['all_family_geomean'] < ctl['shuffled_within_family'] - 0.002     # a real cue helps; its shuffled copy does not help as much
    p = PC.partial_within_family(PC.build(_views(0.0)), 'cue_raw', n_boot=100)
    assert all(v['corr'] > 0.3 for v in p.values() if not v.get('unresolved'))
    assert PC.NON_DEPLOYABLE.startswith('NON_DEPLOYABLE')


def test_location_weights_normalise_and_equalise_density():
    rng = np.random.default_rng(0)
    views = [{'dataset': 'av2', 'yx': np.column_stack([rng.beta(5, 1, 500), rng.uniform(0, 1, 500)])} for _ in range(5)]      # pixels concentrated at the bottom of the image
    W = PC.location_weights(views, bins=4)
    assert all(abs(w.sum() - 1) < 1e-9 for w in W)
    yx = np.concatenate([v['yx'] for v in views]); w = np.concatenate(W)
    assert w[yx[:, 0] < 0.5].sum() > 0.3                                             # the sparse top half is up-weighted relative to its raw share (~3 %)


def test_checkpoint_selector_has_no_dataset_input_and_states_provenance():
    import inspect
    assert set(inspect.signature(SEL.select_checkpoint).parameters) == {'ensemble_median_depth_m', 'threshold_m', 'provenance'}
    assert SEL.select_checkpoint(1.8, 8.0, 'a_priori')['checkpoint'] == 'indoor' and SEL.select_checkpoint(20.0, 8.0, 'dataset_fitted')['checkpoint'] == 'outdoor'
    assert SEL.select_checkpoint(float('nan'), 8.0, 'a_priori')['checkpoint'] == 'both'
    with pytest.raises(ValueError):
        SEL.select_checkpoint(5.0, 8.0, 'because the dataset is SUN')


# ---------------------------------------------------------------- PB file-level glue on synthetic dense/detection files
def test_measure_fuse_glue_with_files(tmp_path):
    sc = Scene(ell=0.12, h=192, w=256)
    f = sc.f
    dense = {'solver_lo': sc.depth(f * math.exp(-0.03)), 'solver': sc.depth(f), 'solver_hi': sc.depth(f * math.exp(0.03))}
    from pilots.common.deploy_geometry import downsample_depth
    np.savez_compressed(tmp_path / 'dense.npz', **{k: downsample_depth(v, 2) for k, v in dense.items()}, hw_grid=np.array([sc.h, sc.w]))
    full = np.kron(sc.mask, np.ones((2, 2), bool))                                     # the detector works on the ORIGINAL (2x larger) image
    np.savez_compressed(tmp_path / 'det.npz', boxes=np.array([[0, 0, 10, 10.0]]), scores=np.array([0.9]), labels=np.array(['person']),
                        masks=np.packbits(full.reshape(1, -1), axis=1), mask_hw=np.array(full.shape))
    pri = PR.priors_phys(PR.load_table())
    rec = MF.run_view('v', tmp_path / 'dense.npz', tmp_path / 'det.npz', g_cam=[0, 1, 0], arm_prefix='solver', focal_assumed=f, h=0.03, priors=pri, regime='K', y_base=0.0, sigma_base=0.15,
                      b_f=0.0, sigma_f=0.1, focal_cues=[])
    assert rec['n_instances'] == 1 and rec['objects'][0]['used'] and rec['objects'][0]['prior_variant'] == 'P-phys'
    assert rec['t_hat'] > 0.03                                                          # the person cue sees the under-scaled depth (ell = 0.12 > 0)
    none = MF.run_view('v2', tmp_path / 'dense.npz', tmp_path / 'missing.npz', [0, 1, 0], 'solver', f, 0.03, pri, 'K', 0.0, 0.15, 0.0, 0.1, [])
    assert none['y_final'] == 0.0 and 'no_anchor' in none['flags']


def test_vocabulary_is_dataset_independent_and_prompts_fit_the_token_limit():
    assert all(len(p.split(' . ')) <= DS.MAX_PHRASES_PER_PROMPT for p in DS.prompts())
    assert {ph for ps in DS.prompts() for ph in ps.strip(' .').split(' . ')} == set(DS.VOCAB)
    assert 'sun' not in ' '.join(DS.VOCAB).lower() and 'argoverse' not in ' '.join(DS.VOCAB).lower()


def test_lofo_constant_baseline_excludes_the_held_out_family():
    rows = [{'family': f, 'bucket': 'train', 'ystar': y} for f, y in (('A', 0.0), ('B', 0.5), ('C', -0.2)) for _ in range(50)] + [{'family': 'A', 'bucket': 'dev', 'ystar': 9.0}] * 20
    yb, sb, n = FD.baseline_constant(rows, 'A')
    assert yb == pytest.approx(np.median(np.r_[np.full(50, 0.5), np.full(50, -0.2)])) and n == 100          # neither family A (held out) nor any dev view enters
    assert FD.baseline_constant(rows, 'B')[0] == pytest.approx(np.median(np.r_[np.full(50, 0.0), np.full(50, -0.2)]))


def test_focal_arms_json_is_relative_to_the_arms_own_focal():
    arms = ST_.focal_arms_json([], {'cons_L+G': {'v1': 1.2}}, 'cons_L+G', 0.03, {'v1': 1.1})
    assert arms['cons'] == {'v1': 1.2} and arms['known'] == {'v1': 1.1}
    assert ST_.focal_arms_json([], None, 'x', 0.03, None, {'v1': 1.3})['geocalib'] == {'v1': 1.3}
    rel = arms['__relative__']
    assert set(rel) == {'solver_lo', 'solver_hi', 'known_lo', 'known_hi', 'cons_lo', 'cons_hi'} and rel['cons_lo'] == {'base': 'cons', 'delta': -0.03} and rel['solver_hi']['base'] == 'solver'


# ---------------------------------------------------------------- launch tooling
def test_sequence_plan_lists_every_step_and_never_runs(capsys):
    assert SQ.main(1, 'sequence') == 0
    out = capsys.readouterr().out
    assert all(s['id'] in out for s in SQ.table()) and 'PLAN ONLY' in out
    ids = [s['id'] for s in SQ.table()]
    assert ids.index('A1') < ids.index('A2') < ids.index('A4') < ids.index('A7.0b') and ids.index('B1') < ids.index('B3') < ids.index('B4') < ids.index('B5.0') < ids.index('B6.0')
    assert all(not s['heavy'] for s in SQ.table() if s['id'] in ('T0', 'D0'))
    for s in SQ.table():
        assert all(d in ids and ids.index(d) < ids.index(s['id']) for d in s['depends'])


def test_execute_refused_without_authorisation(capsys, monkeypatch):
    monkeypatch.setattr(SQ, 'already_done', lambda step: False)                       # independent of what the real runs/ directory already contains
    rc = SQ.main(3, 'sequence', '--execute', 'A2')
    assert rc == 2 and 'PREFLIGHT FAILED' in capsys.readouterr().out
    assert SQ.main(3, 'sequence', '--execute', 'ZZ') == 2


def test_cli_plans_do_not_load_models(capsys):
    assert RD.main(3, 'x', 'A.vitl', '--plan') == 0
    out = capsys.readouterr().out
    assert 'PLAN ONLY' in out and '"views"' in out
    from pilots.pa import run_geocalib as RG
    assert RG.main(2, 'x', '--plan') == 0
    assert run_pb.main(5, 'x', 'detect', '--smoke', '1') == 2                       # detect --execute-equivalent without authorisation: preflight fails, nothing loaded
    assert run_pb.main(2, 'x', 'audit') == 2                                        # every stage is wired now but needs authorisation + preflight


def test_dependency_report_is_read_only_and_flags_missing_pieces():
    rep = CD.report()
    assert rep['ready']['PC-0 (cached Depth Pro 2 analysis)'] is True
    a = rep['assets']
    assert rep['ready']['PA (GeoCalib)'] == (a['geocalib_weights']['present'] and a['geocalib_source']['present'] and rep['python_packages']['kornia'] is not None)
    assert rep['ready']['PB detect/segment'] == (a['groundingdino_weights']['present'] and a['sam2_weights']['present'])
    assert rep['planned_download_bytes']['total_requested_now'] < 2_000_000_000


def test_run_config_ties_results_to_code_and_thresholds(tmp_path):
    run = records.RunDir('t', root=tmp_path)
    run.write_config(kind='x')
    cfg = json.loads((run.path / 'config.json').read_text())
    assert len(cfg['code_digest']) == 64 and len(cfg['thresholds_sha256']) == 64
    w = run.jsonl('r.jsonl')
    w.write({'view_id': 'a', 'x': np.float32(1.5)})
    w.close()
    assert records.JsonlWriter(run.path / 'r.jsonl').done == {'a'}
