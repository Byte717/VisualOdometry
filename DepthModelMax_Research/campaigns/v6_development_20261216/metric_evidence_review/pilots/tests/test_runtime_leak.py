"""RUNTIME proof that deployment outputs do not change when evaluation-only information changes (the static scan alone is not accepted as proof).
World B differs from world A ONLY in evaluation-only data: ground-truth depth files, and the cache's GT pixels / locations / logD arrays. Everything deployed must be identical."""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from pilots.common import deploy_geometry as DG, eval_pass as EP, records, runtime as RT, v6io
from pilots.pa import run_geocalib as RG, run_pa_analysis as RPA
from pilots.common import run_dense_pass as RD
from pilots.pb import folds as FD, measure_fuse as MF, priors as PR, stages as S
from synth import FakeFM, Scene


def _tamper_eval_only(root, seed=1):
    import cv2
    rng = np.random.default_rng(seed)
    for p in (root / 'scratch' / 'data').rglob('*.png'):
        d = rng.integers(200, 4000, cv2.imread(str(p), cv2.IMREAD_UNCHANGED).shape).astype(np.uint16)
        cv2.imwrite(str(p), d)
    for p in (root / 'scratch' / 'cache').rglob('*.npz'):
        z = dict(np.load(p))
        z['gt'] = rng.uniform(0.5, 9, z['gt'].shape).astype(np.float32)
        z['yx'] = rng.uniform(0, 1, z['yx'].shape).astype(np.float32)
        z['logD_u'] = rng.normal(0, 1, z['logD_u'].shape).astype(np.float32)
        z['logD_k'] = rng.normal(0, 1, z['logD_k'].shape).astype(np.float32)
        np.savez_compressed(p, **z)


def _run_deployment(root, monkeypatch):
    monkeypatch.setenv('PILOTS_MOCK_ROOT', str(root))
    assert RG.main(2, 'x', '--execute') == 0
    S.focal_arms_stage('A.vitl')
    focal_file = RT.runs_dir() / 'pb_focal_arms_A.vitl' / 'focal_arms.json'
    assert RD.main(6, 'x', 'A.vitl', '--execute', '--focal-file', str(focal_file)) == 0
    S.detect_stage(str(RT.pilot_base() / 'weights' / 'grounding-dino-base'), str(RT.pilot_base() / 'weights' / 'sam2.1-hiera-large'), 'cpu')


def _stage_weights(root):
    for d in ('grounding-dino-base', 'sam2.1-hiera-large'):
        (root / 'scratch' / 'metric_evidence_pilots' / 'weights' / d).mkdir(parents=True, exist_ok=True)
        (root / 'scratch' / 'metric_evidence_pilots' / 'weights' / d / 'model.safetensors').write_bytes(b'x')
    (root / 'scratch' / 'metric_evidence_pilots' / 'weights').mkdir(exist_ok=True)
    (root / 'scratch' / 'metric_evidence_pilots' / 'weights' / 'geocalib-pinhole.tar').write_bytes(b'x')


def test_deployment_artifacts_are_bytewise_independent_of_evaluation_only_data(small_world, tmp_path, monkeypatch):
    A = small_world
    B = tmp_path / 'B'
    shutil.copytree(A, B)
    _tamper_eval_only(B)
    _stage_weights(A); _stage_weights(B)
    out = {}
    for name, root in (('A', A), ('B', B)):
        _run_deployment(root, monkeypatch)
        out[name] = root / 'runs'
    # 1) calibrator outputs: identical (they see RGB only)
    ga = [{k: v for k, v in r.items() if k != 'forward_s'} for r in records.read_jsonl(out['A'] / 'pa_geocalib' / 'geocalib.jsonl')]
    gb = [{k: v for k, v in r.items() if k != 'forward_s'} for r in records.read_jsonl(out['B'] / 'pa_geocalib' / 'geocalib.jsonl')]
    assert ga == gb and len(ga) == 15
    # 2) detections and masks: identical
    for p in sorted((out['A'] / 'pb_detect' / 'detections').glob('*.npz')):
        za, zb = np.load(p), np.load(out['B'] / 'pb_detect' / 'detections' / p.name)
        assert all(np.array_equal(za[k], zb[k]) for k in za.files)
    # 3) deployment depth maps of every arm (solver, known, finite-difference arms): bitwise identical although GT, GT pixel locations and cache arrays differ
    n = 0
    for p in sorted((out['A'] / 'dense_A.vitl' / 'dense').glob('*.npz')):
        za, zb = np.load(p), np.load(out['B'] / 'dense_A.vitl' / 'dense' / p.name)
        assert set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k], equal_nan=True) for k in za.files)
        n += 1
    assert n == 15
    # 4) ... while the EVALUATION side really did change (so the test is not vacuous)
    ea = {r['view_id']: r for r in records.read_jsonl(out['A'] / 'dense_A.vitl' / 'eval_arms.jsonl')}
    eb = {r['view_id']: r for r in records.read_jsonl(out['B'] / 'dense_A.vitl' / 'eval_arms.jsonl')}
    assert any(abs(ea[v]['arms']['solver']['absrel'] - eb[v]['arms']['solver']['absrel']) > 1e-3 for v in ea)
    assert all(ea[v]['arms']['solver']['focal'] == eb[v]['arms']['solver']['focal'] for v in ea)                    # the solver focal is a model output: unchanged
    # 5) the fused per-view result with a FIXED baseline (the baseline constant is training-fitted by design) is identical
    pri = PR.priors_phys(PR.load_table())
    for v in list(ea)[:15]:
        recs = []
        for root in (A, B):
            monkeypatch.setenv('PILOTS_MOCK_ROOT', str(root))
            g = records.read_latest(root / 'runs' / 'pa_geocalib' / 'geocalib.jsonl')
            gc = {x['view_id']: x for x in g}[v]
            f0 = ea[v]['arms']['known']['focal']
            recs.append(MF.run_view(v, root / 'runs' / 'dense_A.vitl' / 'dense' / f'{v}.npz', root / 'runs' / 'pb_detect' / 'detections' / f'{v}.npz', gc['g_cam'], 'known', f0, 0.03, pri, 'K',
                                    0.02, 0.1, 0.0, 0.1, []))
        assert json.dumps(recs[0], sort_keys=True) == json.dumps(recs[1], sort_keys=True)


def test_process_view_deployment_arms_ignore_gt_pixels_and_true_intrinsics():
    sc = Scene(ell=0.12, floor=True)
    fm, raw = FakeFM(), sc.raw(f_solver=sc.f * math.exp(-0.1))
    rng = np.random.default_rng(0)
    pred = {'solver': None, 'cons': sc.f * math.exp(0.02), 'cons_lo': ('rel', 'cons', -0.03), 'cons_hi': ('rel', 'cons', 0.03)}
    outs = []
    for seed in (1, 2):
        r = np.random.default_rng(seed)
        pick = r.choice(sc.h * sc.w, 300, replace=False)
        yx = np.stack([((pick // sc.w) + .5) / sc.h, ((pick % sc.w) + .5) / sc.w], 1)
        gt = r.uniform(0.5, 9, 300)                                                              # different GT values and GT locations
        Ktrue = (sc.f * 0.5 * math.hypot(sc.h, sc.w) * (1 + 0.3 * seed),) * 2 + (63.5, 47.5)      # a different 'true' intrinsics
        outs.append(EP.process_view(fm, raw, pred, Ktrue, yx, gt))
    (ra, da), (rb, db) = outs
    assert set(da) == set(db) == {'solver', 'cons', 'cons_lo', 'cons_hi'}
    for k in da:
        assert np.array_equal(da[k], db[k], equal_nan=True)                                       # the dense deployment products are identical
        assert ra['arms'][k]['focal'] == rb['arms'][k]['focal'] and ra['arms'][k]['shift'] == rb['arms'][k]['shift']
    assert ra['arms']['known_K']['focal'] != rb['arms']['known_K']['focal']                       # only the (evaluation-regime) known-camera arm reads K
    assert ra['arms']['solver']['absrel'] != rb['arms']['solver']['absrel']


def test_held_out_family_cannot_influence_its_own_fold_parameters():
    rng = np.random.default_rng(0)
    ys = [{'family': f, 'bucket': 'train', 'ystar': float(rng.normal(0.02 * i, 0.05))} for i, f in enumerate('ABC') for _ in range(40)]
    ys_tampered = [dict(r, ystar=r['ystar'] + 5.0) if r['family'] == 'B' else r for r in ys]
    assert FD.baseline_constant(ys, 'B') == FD.baseline_constant(ys_tampered, 'B')               # family B's own y* never enters B's baseline
    assert FD.baseline_constant(ys, 'A') != FD.baseline_constant(ys_tampered, 'A')               # but it does enter the OTHER folds (as training data)
    table = PR.load_table()
    hb1 = json.loads((RT.PILOTS / 'thresholds.json').read_text())['HB1']
    aud = [{'entry_id': 'door_height_us_customary', 'family': f, 'bucket': 'train', 'valid': True, 'log_extent': float(np.log(2.03) + rng.normal(0, 0.03))} for f in 'ABC' for _ in range(40)]
    aud_t = [dict(r, log_extent=r['log_extent'] + 1.0) if r['family'] == 'B' else r for r in aud]
    pa_, _ = FD.fold_priors(table, aud, 'P-phys+meas', 'B', hb1)
    pb_, _ = FD.fold_priors(table, aud_t, 'P-phys+meas', 'B', hb1)
    assert {k: (v.modes_log, v.tau) for k, v in pa_.items()} == {k: (v.modes_log, v.tau) for k, v in pb_.items()}
    assert FD.fold_priors(table, aud_t, 'P-phys', 'B', hb1)[0].keys() == PR.priors_phys(table).keys()   # P-phys never reads audit records at all


def test_consensus_focal_of_a_view_ignores_its_own_familys_truth():
    from pilots.pa import focal_pipeline as FP
    rows = [{'id': f'v{i}', 'family': 'ABC'[i // 30], 'gkey': f'g{i // 3}', 'hw': (480, 640), 'K': (500.0, 500.0, 320, 240)} for i in range(90)]
    rng = np.random.default_rng(0)
    ft = 500.0 / (0.5 * math.hypot(640, 480))
    src = {'s': {r['id']: ft * math.exp(-0.06 + rng.normal(0, 0.05)) for r in rows}, 'g': {r['id']: ft * math.exp(rng.normal(0, 0.04)) for r in rows}}
    base = FP.consensus_by_view(FP.estimator_table(rows, src, ['s', 'g']), {'sg': ['s', 'g']})['sg']['focal_by_view']
    rows2 = [dict(r, K=(r['K'][0] * 1.7,) + tuple(r['K'][1:])) if r['family'] == 'B' else r for r in rows]          # corrupt the TRUE focal of family B only
    alt = FP.consensus_by_view(FP.estimator_table(rows2, src, ['s', 'g']), {'sg': ['s', 'g']})['sg']['focal_by_view']
    assert all(base[r['id']] == alt[r['id']] for r in rows if r['family'] == 'B')                 # B's consensus focals are unchanged
    assert any(base[r['id']] != alt[r['id']] for r in rows if r['family'] != 'B')                 # (and the corrupted truth does propagate to the folds that train on B)
