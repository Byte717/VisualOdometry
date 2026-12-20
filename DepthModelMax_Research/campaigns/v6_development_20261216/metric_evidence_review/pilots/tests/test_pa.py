import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pilots.common import aggregate as AG, deploy_geometry as DG, eval_pass as EP, resolve as R, sampling as S
from pilots.pa import consensus as C, focal_pipeline as FP, geocalib_wrapper as GW, evaluate as PAE
from synth import FakeFM, Scene


# ---------------------------------------------------------------- consensus: no independence assumed, no leakage
def _sim(n_per=300, rho=0.0, sds=(0.09, 0.06), biases=(-0.06, 0.02), fam_bias_sd=0.0, n_fam=5, seed=0):
    rng = np.random.default_rng(seed)
    S_ = np.array([[1, rho], [rho, 1]]) * np.outer(sds, sds)
    E, fam = [], []
    for f in range(n_fam):
        e = rng.multivariate_normal(np.array(biases) + rng.normal(0, fam_bias_sd, 2), S_, n_per)
        E.append(e); fam += [f'f{f}'] * n_per
    return np.vstack(E), np.array(fam)


def test_independent_estimators_gain_correlated_do_not():
    for rho, expect_gain in ((0.0, True), (0.95, False)):
        E, fam = _sim(rho=rho)
        logf = E + 0.1                                        # log f_true = 0.1 for every view
        res = C.lofo(E, logf, fam, ['a', 'b'])
        gains = [r['consensus_rmse'] < min(r['single_rmse_bias_corrected']) * 0.95 for r in res.values()]
        assert all(gains) == expect_gain
        # the PREDICTED variance (from training covariance) agrees with the REALISED held-out error: independence is not assumed, it is checked
        r0 = next(iter(res.values()))
        assert r0['consensus_rmse'] ** 2 == pytest.approx(r0['fit'].predicted_var, rel=0.25)


def test_fit_never_sees_the_held_out_family():
    E, fam = _sim(seed=1)
    E2 = E.copy()
    E2[fam == 'f0'] += 5.0                                    # corrupt ONE family massively
    c_a = C.lofo(E, E + 0.1, fam, ['a', 'b'])['f0']['fit']
    c_b = C.lofo(E2, E2 + 0.1, fam, ['a', 'b'])['f0']['fit']
    assert np.allclose(c_a.bias, c_b.bias) and np.allclose(c_a.weights, c_b.weights)       # fold f0 is identical whatever f0's own errors are


def test_consensus_weights_valid_and_bias_corrected():
    E, fam = _sim(rho=0.9, sds=(0.05, 0.15))
    c = C.fit(E, fam, ['a', 'b'])
    assert (c.weights >= 0).all() and c.weights.sum() == pytest.approx(1) and np.allclose(c.bias, [-0.06, 0.02], atol=0.01)
    assert c.apply(np.array([[0.0, 0.0]]))[0] == pytest.approx(float(c.weights @ -c.bias))


def test_shrinkage_target_is_constant_correlation_not_independence():
    S_ = np.array([[1, .8], [.8, 1]])
    out = C.constant_correlation_shrink(S_, 0.5)
    assert out[0, 1] == pytest.approx(0.8)                    # target correlation = mean off-diagonal = 0.8; shrinking cannot invent independence


def test_estimator_table_and_family_diagnostics():
    rows = [{'id': f'v{i}', 'family': 'ABC'[i // 20], 'gkey': f'g{i // 3}', 'hw': (480, 640), 'K': (500.0, 500.0, 320, 240)} for i in range(60)]
    ft = 500.0 / (0.5 * math.hypot(640, 480))
    rng = np.random.default_rng(0)
    src = {'s': {r['id']: ft * math.exp(-0.06 + rng.normal(0, 0.05)) for r in rows}, 'g': {r['id']: ft * math.exp(rng.normal(0, 0.04)) for r in rows}}
    tab = FP.estimator_table(rows, src, ['s', 'g'])
    assert tab['err'].shape == (60, 2) and abs(tab['err'][:, 0].mean() + 0.06) < 0.03
    diag = FP.pairwise_diagnostics(tab, n_boot=50)
    assert {d['family'] for d in diag} == {'A', 'B', 'C'} and all(not d['adequate'] for d in diag)        # 10 groups < 20: unresolved
    out = FP.consensus_by_view(tab, {'sg': ['s', 'g']})
    assert set(out['sg']['focal_by_view']) == set(tab['view_ids'])


# ---------------------------------------------------------------- GeoCalib summary / conventions / weights integrity
def test_roll_pitch_from_down_vector():
    assert GW.roll_pitch_from_down_vector([0, 1, 0]) == pytest.approx((0.0, 0.0))                        # level, upright
    p, r = GW.roll_pitch_from_down_vector([0, math.cos(0.3), -math.sin(0.3)])
    assert p == pytest.approx(0.3) and r == pytest.approx(0.0)                                          # looking up by 0.3 rad
    p, r = GW.roll_pitch_from_down_vector([math.sin(0.2), math.cos(0.2), 0])
    assert r == pytest.approx(0.2) and p == pytest.approx(0.0)


def test_summarize_duck_typed_result():
    res = {'camera': SimpleNamespace(f=np.array([[1000.0, 1002.0]])), 'gravity': SimpleNamespace(vec3d=np.array([[0.0, -1.0, 0.0]]), rp=np.array([[0.0, 0.0]])),
           'focal_uncertainty': np.array([3.0]), 'covariance': {'x': np.eye(2)}}
    s = GW.summarize(res, (480, 640))
    assert s['f_norm'] == pytest.approx(1000.0 / (0.5 * math.hypot(640, 480))) and s['g_cam'] == [0.0, 1.0, 0.0] and s['g_raw_geocalib_vec3d'] == [0.0, -1.0, 0.0] and s['covariance_raw']['x'] == [[1.0, 0.0], [0.0, 1.0]]


def test_weight_file_verification(tmp_path):
    p = tmp_path / 'w.tar'
    p.write_bytes(b'abc' * 100)
    sha = hashlib.sha256(b'abc' * 100).hexdigest()
    assert GW.verify_weights(p, sha, 300) == sha
    with pytest.raises(ValueError):
        GW.verify_weights(p, '0' * 64)
    with pytest.raises(ValueError):
        GW.verify_weights(p, None, 299)


def test_kornia_stub_refuses_use():
    import sys
    had = 'kornia' in sys.modules
    if not had:
        assert GW.install_kornia_stub()
        with pytest.raises(RuntimeError):
            sys.modules['kornia'].geometry.transform.resize()
        del sys.modules['kornia']


# ---------------------------------------------------------------- deployment recomposition: re-solve at the PREDICTED focal (no cache grid, no true focal)
def test_process_view_resolves_at_predicted_focal_and_scores_separately():
    sc = Scene(ell=0.12)
    fm, raw = FakeFM(), sc.raw(f_solver=sc.f * math.exp(-0.15))              # the solver focal is wrong by -0.15 (log)
    rng = np.random.default_rng(0)
    pick = rng.choice(sc.h * sc.w, 400, replace=False)
    yx = np.stack([((pick // sc.w) + .5) / sc.h, ((pick % sc.w) + .5) / sc.w], 1)
    gt = sc.Z_true.ravel()[pick]
    pred = {'solver': None, 'cons': sc.f * math.exp(0.02), 'badfocal': sc.f * math.exp(0.3)}
    rec, dense = EP.process_view(fm, raw, pred, K_fed=True, yx=yx, gt=gt)
    a = rec['arms']
    assert set(a) == {'solver', 'cons', 'badfocal', 'known_K'} and all(v['ok'] for v in a.values())
    assert a['known_K']['ystar'] == pytest.approx(0.12, abs=0.01)                      # at the true focal the oracle scale is exactly the injected ell
    assert abs(a['cons']['ystar'] - 0.12) < abs(a['solver']['ystar'] - 0.12) < abs(a['badfocal']['ystar'] - 0.12) + 0.2
    assert abs(a['cons']['ystar'] - a['known_K']['ystar']) < 0.03
    assert a['cons']['absrel'] < a['badfocal']['absrel']
    assert set(dense) == {'solver', 'cons', 'badfocal'} and dense['cons'].dtype == np.float16 and dense['cons'].shape == (sc.h // 2, sc.w // 2)
    assert a['cons']['focal'] == pytest.approx(sc.f * math.exp(0.02))                  # the arm's focal is the one we passed, not anything read from the cache grid


def test_failed_solve_is_kept_not_dropped():
    class BadFM(FakeFM):
        def metric(self, raw, K=None, solver='lm', focal=None, scale_override=None):
            if focal is not None and focal > 2:
                return {'depth': None, 'valid_raw': None, 'valid_model': None, 'focal': focal, 'shift': float('nan'), 'z': None}
            return super().metric(raw, K, solver, focal)
    sc = Scene()
    arms = DG.depth_maps(BadFM(), sc.raw(), {'solver': None, 'huge': 3.0})
    assert arms['huge']['ok'] is False and arms['huge']['depth'] is None and arms['solver']['ok']


# ---------------------------------------------------------------- aggregation, gate plumbing
def test_family_table_and_aggregate():
    rng = np.random.default_rng(0)
    fam = np.repeat(['A', 'B', 'C'], 120)
    g = np.concatenate([np.arange(40).repeat(3) + 100 * i for i in range(3)])
    base = rng.uniform(0.08, 0.14, 360)
    new = base * np.where(fam == 'A', 0.9, np.where(fam == 'B', 0.95, 1.03))
    new = new * np.exp(rng.normal(0, 0.02, 360))
    ft = AG.family_table(base, new, fam, g, n_boot=300)
    assert [f.family for f in ft] == ['A', 'B', 'C'] and all(f.adequate for f in ft) and ft[0].rel_change < ft[1].rel_change < ft[2].rel_change
    agg, lo, hi, n = AG.aggregate(base, new, fam, g, n_boot=300)
    assert n == 3 and lo < agg < hi
    worst, frac = AG.worst_and_fraction(ft)
    assert worst > 0 and frac == pytest.approx(2 / 3)


def test_recomposition_report_runs_on_records():
    rng = np.random.default_rng(0)
    recs = []
    for f, shift in (('A', 0.9), ('B', 1.0)):
        for i in range(120):
            b = float(rng.uniform(0.08, 0.14))
            recs.append({'view_id': f'{f}{i}', 'family': f, 'gkey': f'{f}:{i // 3}', 'arms': {'solver': {'ok': True, 'absrel': b}, 'cons': {'ok': True, 'absrel': b * shift}}})
    recs.append({'view_id': 'x', 'family': 'A', 'failed': True, 'reason': 'boom'})
    out = PAE.recomposition(recs, ['cons'], n_boot=200)
    a = out['arms']['cons']
    assert out['n_failed_recorded'] == 1 and a['n_adequate'] == 2 and a['frac_improved'] == 0.5
    assert a['session2_gate']['verdict'] == 'FAIL' and 6 in a['session2_gate']['not_measured_or_not_applicable']          # gate G unchanged: fails (aggregate > -10 %)


def test_geocalib_vec3d_is_up_so_canonical_g_cam_is_its_negative():
    """A3 (real GeoCalib, 2026-12-17): level camera -> vec3d ~ (0,-1,0) and agrees with the GT floor normal (up) to 0.2-6 deg on well-posed views. g_cam must be the DOWN vector."""
    pitch_up_deg = 20.0
    a = math.radians(pitch_up_deg)
    up_vec3d = np.array([[0.0, -math.cos(a), -math.sin(a)]])          # camera pitched up by a: the up direction tilts toward -z... (Gravity.from_rp: vec3d_z = sin(pitch))
    res = {'camera': SimpleNamespace(f=np.array([[800.0, 800.0]])), 'gravity': SimpleNamespace(vec3d=up_vec3d)}
    s = GW.summarize(res, (480, 640))
    assert s['g_cam'][1] > 0.9 and np.linalg.norm(s['g_cam']) == pytest.approx(1.0)
    assert s['pitch_up_rad'] == pytest.approx(-a, abs=1e-9)                 # up vector tilted toward -z  <=>  optical axis pitched DOWN by a
