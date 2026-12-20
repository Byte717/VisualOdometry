import json
import math

import numpy as np
import pytest

from pilots.common import geometry as GEO, resolve as R
from pilots.pb import audit as AU, evaluate as PE, fuse as FU, objects as OB, pipeline as PL, priors as PR
from pilots.pb.priors import Prior
from synth import Scene

H = 0.03


# ---------------------------------------------------------------- geometry
def test_plane_fit_orientation_and_agreement():
    rng = np.random.default_rng(0)
    xz = rng.uniform(-2, 2, (800, 2))
    P = np.column_stack([xz[:, 0], np.full(800, 1.4) + rng.normal(0, 0.003, 800), 1.5 + (xz[:, 1] + 2)])        # floor 1.4 m BELOW the camera (y down)
    n, d, frac = GEO.fit_plane_ransac(P)
    up = GEO.orient_up(n)
    assert frac > 0.9 and GEO.angle_deg(up, [0, -1, 0]) < 2 and up[1] < 0


def test_vertical_extent_of_uniform_box_and_horizontal_extent():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(-0.25, 0.25, 4000), rng.uniform(-0.3, 1.38, 4000), np.full(4000, 3.0)])      # 1.68 m tall (y down), 0.5 m wide
    assert GEO.vertical_extent(X, [0, -1, 0])[0] == pytest.approx(1.68, rel=0.02)
    assert GEO.horizontal_extent(X, [0, -1, 0]) == pytest.approx(0.5, rel=0.03)
    tilted_up = GEO.unit([0, -math.cos(0.3), math.sin(0.3)])
    assert GEO.vertical_extent(X, tilted_up)[0] != pytest.approx(1.68, rel=0.02)         # a wrong gravity changes the measured height (sensitivity is real)


def test_object_validity_reasons():
    m = np.zeros((100, 100), bool); m[30:80, 40:60] = True
    assert GEO.object_validity(m, min_pixels=100, min_side_px=20) == []
    b = np.zeros((100, 100), bool); b[0:60, 40:60] = True
    assert 'touches_border' in GEO.object_validity(b, 100, 20)
    s = np.zeros((100, 100), bool); s[50:52, 50:52] = True
    assert {'too_few_pixels', 'too_short_in_pixels'} <= set(GEO.object_validity(s, 100, 20))


# ---------------------------------------------------------------- measured extents and measured elasticity (synthetic person of known height)
def _maps(sc, f):
    return ({'lo': sc.depth(f * math.exp(-H)), 'mid': sc.depth(f), 'hi': sc.depth(f * math.exp(H))}, {'lo': f * math.exp(-H), 'mid': f, 'hi': f * math.exp(H)})


def test_cue_equals_injected_log_scale_at_true_focal():
    sc = Scene(ell=0.12, h=160, w=200)
    depths, focals = _maps(sc, sc.f)
    me = OB.measure(depths, focals, sc.mask, sc.up, 'vertical', erode_px=1, min_pixels=100, min_side_px=15)
    assert me['valid'] and me['extent'] == pytest.approx(sc.obj_h * math.exp(-0.12), rel=0.03)
    pr = Prior('p', 'person', 'height', 'vertical', [math.log(1.68)], 0.06, 'P-phys')
    cue = OB.cue_from_measurement(me, pr, 0.04)
    assert cue.m_modes[0] == pytest.approx(0.12, abs=0.04) and cue.s == pytest.approx(math.hypot(0.06, 0.04))


def test_measured_elasticity_matches_independent_finite_difference_and_is_not_assumed():
    sc = Scene(ell=0.0, h=160, w=200, wall_z=1.0, extra_depth_spread=6.0)       # strong depth variation -> image elasticity < 1
    f = sc.f * math.exp(0.1)                                                       # the assumed focal is WRONG (+0.1 log); cues are measured at it
    d1, fo1 = _maps(sc, f)
    me = OB.measure(d1, fo1, sc.mask, sc.up, 'vertical', 1, 100, 15)
    hh = 0.08                                                                      # independent, wider finite difference
    e_hi = OB.measure({'lo': sc.depth(f * math.exp(-hh)), 'mid': d1['mid'], 'hi': sc.depth(f * math.exp(hh))}, {'lo': f * math.exp(-hh), 'mid': f, 'hi': f * math.exp(hh)}, sc.mask, sc.up)
    assert me['a'] == pytest.approx(e_hi['a'], abs=0.1)
    eps_img = PL.image_elasticity(d1['lo'], d1['hi'], fo1['lo'], fo1['hi'])
    assert 0.1 < eps_img < 0.7 and np.isfinite(me['a'])
    # identity a_j = 1 - eps_obj: size ~ pixels * z / f, so the elasticity of the extent follows the elasticity of the object's own depth under the shift re-solve
    near = Scene(ell=0.0, h=160, w=200)                                              # object at 3 m in front of a wall at 6 m
    dn, fn = _maps(near, near.f)
    a_near = OB.measure(dn, fn, near.mask, near.up)['a']
    m = near.mask
    eps_obj = (np.log(np.nanmedian(dn['hi'][m])) - np.log(np.nanmedian(dn['lo'][m]))) / (2 * H)
    assert a_near == pytest.approx(1 - eps_obj, abs=0.06) and a_near < -0.5           # the NEAR object moves MORE than the image median (eps_obj > 1), as the theory predicts


# ---------------------------------------------------------------- fusion
def _cues(rng, ell, delta, n_per_cat, cats, s, a_fn, tau_g, tau_cat, regime):
    g0 = rng.normal(0, tau_g)
    out = []
    for c in cats:
        uc = rng.normal(0, tau_cat)
        for j in range(n_per_cat):
            a = a_fn(rng)
            m = ell + (a * delta if regime == 'U' else 0.0) + g0 + uc + rng.normal(0, s)
            out.append(FU.Cue([m], a, s, c))
    return out


def test_fuse_is_calibrated_in_known_camera_regime():
    rng = np.random.default_rng(0)
    p = FU.FuseParams(tau_g=0.04, tau_cat=0.04, inlier_c=6.0)
    err, cover, sds, imp = [], 0, [], 0
    for _ in range(300):
        ell = rng.normal(0.05, 0.10)
        cues = _cues(rng, ell, 0.0, 2, ['person', 'door'], 0.08, lambda r: 0.5, 0.04, 0.04, 'K')
        r = FU.fuse(cues, [], y_base=0.05, sigma_base=0.10, eps=0.5, regime='K', params=p)
        err.append(r.t_hat - ell); sds.append(r.sd_t); cover += abs(r.t_hat - ell) <= 1.96 * r.sd_t
        imp += abs(r.t_hat - ell) < abs(0.05 - ell)
    err = np.array(err)
    assert np.std(err) / np.mean(sds) == pytest.approx(1.0, abs=0.25)               # posterior sd is honest
    assert cover / 300 > 0.90 and imp / 300 > 0.6                                     # coverage and improvement over the baseline
    assert np.sqrt(np.mean(err ** 2)) < 0.10


def test_common_error_is_not_averaged_away_and_neff_reports_it():
    rng = np.random.default_rng(1)
    cues = [FU.Cue([0.1 + rng.normal(0, 0.05)], 0.5, 0.05, c) for c in ('a', 'b', 'c', 'd')]
    lo = FU.fuse(cues, [], 0.0, 0.2, 0.5, 'K', params=FU.FuseParams(tau_g=0.0, tau_cat=0.0))
    hi = FU.fuse(cues, [], 0.0, 0.2, 0.5, 'K', params=FU.FuseParams(tau_g=0.15, tau_cat=0.0))
    assert hi.sd_t > lo.sd_t * 1.5 and hi.n_eff < lo.n_eff and lo.n_eff == pytest.approx(4.0, rel=0.35)


def test_gross_outlier_is_screened():
    cues = [FU.Cue([0.10], 0.5, 0.06, 'door'), FU.Cue([0.12], 0.5, 0.06, 'person'), FU.Cue([0.09], 0.5, 0.06, 'chair'), FU.Cue([0.11], 0.5, 0.06, 'table'), FU.Cue([0.95], 0.5, 0.06, 'toy')]
    r = FU.fuse(cues, [], y_base=0.0, sigma_base=0.3, eps=0.5, regime='K')
    assert r.n_inliers == 4 and abs(r.t_hat - 0.105) < 0.03
    mean_est = np.mean([c.m_modes[0] for c in cues])
    assert abs(mean_est - 0.105) > 0.1                                                # the plain mean would have been pulled away


def test_unknown_camera_focal_evidence_reduces_uncertainty_and_bias():
    rng = np.random.default_rng(2)
    ell, delta, eps = 0.05, -0.12, 0.5                                                 # the solver focal is too small
    mk = lambda: [FU.Cue([ell + a * delta + rng.normal(0, 0.05)], a, 0.07, c) for a, c in ((0.5, 'door'), (0.45, 'person'), (0.55, 'chair'))]
    cues = mk()
    t_true = ell - eps * delta
    blind = FU.fuse(cues, [], 0.0, 0.2, eps, 'U', b_f=0.0, sigma_f=0.15)
    informed = FU.fuse(cues, [FU.FocalCue(z=delta + 0.02, r=0.04, name='cal')], 0.0, 0.2, eps, 'U', b_f=0.0, sigma_f=0.15)
    assert informed.sd_t < blind.sd_t and abs(informed.t_hat - t_true) < abs(0.0 - t_true) and informed.delta_hat == pytest.approx(delta, abs=0.06)


def test_failure_rules_and_weight_ranges():
    p = FU.FuseParams()
    assert 'no_anchor' in FU.fuse([], [], 0.0, 0.1, 0.5, 'K').flags
    one_cat = [FU.Cue([0.5], 0.5, 0.05, 'door'), FU.Cue([0.5], 0.5, 0.05, 'door')]
    r = FU.fuse(one_cat, [], 0.0, 0.5, 0.5, 'K', params=p)
    assert 'single_category_capped' in r.flags and abs(r.y_final) <= 0.10 + 1e-9
    far = [FU.Cue([0.9], 0.5, 0.03, 'a'), FU.Cue([0.9], 0.5, 0.03, 'b')]
    r = FU.fuse(far, [], 0.0, 0.05, 0.5, 'K', params=p)
    assert 'disagrees_with_baseline_refused' in r.flags and r.y_final == 0.0 and not r.applied
    incons = [FU.Cue([0.0], 0.5, 0.01, 'a'), FU.Cue([0.0], 0.5, 0.01, 'a'), FU.Cue([0.3], 0.5, 0.01, 'b'), FU.Cue([0.3], 0.5, 0.01, 'b')]
    r = FU.fuse(incons, [], 0.15, 0.3, 0.5, 'K', params=FU.FuseParams(inlier_c=100.0, tau_g=0.0, tau_cat=0.0))
    assert 'cross_category_inconsistent_refused' in r.flags and r.y_final == 0.15
    weak = [FU.Cue([0.1], 0.5, 0.5, 'a'), FU.Cue([0.1], 0.5, 0.5, 'b')]
    r = FU.fuse(weak, [], 0.0, 0.05, 0.5, 'K', params=p)                              # cue much noisier than the baseline: no precision gain
    assert r.weight < 0.1 and abs(r.y_final) < 1e-3 and abs(r.sd_t - 0.05) < 0.002             # (weight ~ 0: the posterior is essentially the baseline)
    rng = np.random.default_rng(3)
    for _ in range(200):
        cs = [FU.Cue([rng.normal(0, 0.2)], rng.uniform(0, 1), rng.uniform(0.02, 0.3), rng.choice(['a', 'b', 'c'])) for _ in range(rng.integers(1, 6))]
        r = FU.fuse(cs, [], rng.normal(0, .1), rng.uniform(0.02, 0.3), 0.5, rng.choice(['K', 'U']), 0.0, 0.1)
        assert 0.0 <= r.weight <= 1.0 and np.isfinite(r.y_final)


def test_multimode_prior_picks_consistent_mode():
    c = [FU.Cue([0.10, 0.17], 0.5, 0.04, 'door'), FU.Cue([0.11], 0.5, 0.05, 'person'), FU.Cue([0.09], 0.5, 0.05, 'chair')]
    r = FU.fuse(c, [], 0.0, 0.3, 0.5, 'K')
    assert abs(r.t_hat - 0.10) < 0.03


# ---------------------------------------------------------------- priors: frozen table, variants, measured variability
def test_table_is_frozen_sourced_and_purity_enforced():
    t = PR.load_table(verify=True)
    ids = {e['id']: e for e in t['entries']}
    assert ids['person_adult_standing_height']['nominal_m'] == pytest.approx(1.68, abs=0.01) and ids['person_adult_standing_height']['log_sd_published'] == pytest.approx(0.06, abs=0.005)
    active = [e for e in t['entries'] if e['status'] == PR.ACTIVE_STATUS]
    assert all(e['source'] and e['source']['citation'] for e in active)
    assert all(e['source'] is None and e['nominal_m'] is None for e in t['entries'] if e['status'] == 'excluded_no_verified_source')       # nothing guessed
    assert ids['door_height_us_customary']['status'] == 'external_nominal_variability_must_be_measured' and ids['door_height_us_customary']['log_sd_published'] is None
    ph = PR.priors_phys(t)
    assert set(ph) == {'person_adult_standing_height', 'paper_sheet_long_edge'} and PR.assert_variant_purity(ph)
    assert len(ph['paper_sheet_long_edge'].modes_log) == 2


def test_table_modification_is_detected(tmp_path, monkeypatch):
    t = json.loads((PR.PB / 'size_table.json').read_text())
    t['entries'][0]['nominal_m'] = 1.75
    alt = tmp_path / 'pb'
    alt.mkdir()
    (alt / 'size_table.json').write_text(json.dumps(t))
    (alt / 'size_table.sha256').write_text((PR.PB / 'size_table.sha256').read_text())
    monkeypatch.setattr(PR, 'PB', alt)
    with pytest.raises(RuntimeError, match='changed after freezing'):
        PR.load_table()


def test_measured_variability_detects_real_spread_bias_and_family_shift():
    rng = np.random.default_rng(0)
    fam = np.array(['A'] * 150 + ['B'] * 150)
    x = np.concatenate([rng.normal(math.log(2.03), 0.03, 150), rng.normal(math.log(2.03) + 0.12, 0.10, 150)])             # family B has bigger doors and a wider spread
    m = PR.measure_variability(x, fam)
    assert m['enough'] and m['robust_sd'] > 0.06 and m['cross_family_spread'] > 0.035
    t = PR.load_table()
    out, excl = PR.priors_phys_meas(t, {'door_height_us_customary': m}, bias_limit=0.02)
    assert 'door_height_us_customary' in excl and 'measured centre differs' in excl['door_height_us_customary']        # centre is never corrected toward the data
    out2, excl2 = PR.priors_phys_meas(t, {'door_height_us_customary': PR.measure_variability(rng.normal(math.log(2.032), 0.05, 100), ['A'] * 50 + ['B'] * 50)})
    p = out2['door_height_us_customary']
    assert p.variant == 'P-phys+meas' and p.provenance['centre'] == 'physical_table' and 'dataset_fitted' in p.provenance['spread'] and p.tau > 0.04
    emp = PR.priors_emp(t, {'door_height_us_customary': m})
    assert emp['door_height_us_customary'].provenance['centre'].startswith('dataset_fitted')


def test_audit_gate_and_heldout_refusal():
    th = json.loads((PR.PB.parent / 'thresholds.json').read_text())['HB1']
    t = PR.load_table()
    rng = np.random.default_rng(0)
    recs = [{'entry_id': 'person_adult_standing_height', 'family': f, 'log_extent': float(rng.normal(math.log(1.68), 0.07))} for f in ('A', 'B', 'C') for _ in range(40)]
    recs += [{'entry_id': 'chair_total_height', 'family': f, 'log_extent': float(rng.normal(math.log(0.9), 0.1))} for f in ('A', 'B') for _ in range(40)]
    out = AU.audit(recs, t, th)
    assert out['per_entry']['person_adult_standing_height']['pass_external'] and out['n_pass_external'] == 1
    ch = out['per_entry']['chair_total_height']
    assert ch['pass_measured_only'] and not ch['pass_external'] and 'no_verified_external_centre' in ch['why_not_external']
    bad = [dict(r, log_extent=r['log_extent'] + 0.2) for r in recs if r['entry_id'] == 'person_adult_standing_height']
    assert 'bias_exceeds_limit' in AU.audit(bad, t, th)['per_entry']['person_adult_standing_height']['why_not_external']
    with pytest.raises(PermissionError):
        AU.train_only(recs, held_out_families=['B'])


def test_gt_extent_measurement_on_synthetic_scene():
    sc = Scene(ell=0.0, h=160, w=200)
    f_px = sc.f * 0.5 * math.hypot(sc.h, sc.w)
    K = (f_px, f_px, sc.w / 2 - 0.5, sc.h / 2 - 0.5)
    out = AU.measure_gt_extent(sc.Z_true, K, sc.mask, sc.up, 'vertical', erode_px=1)
    assert out['valid'] and out['extent'] == pytest.approx(1.68, rel=0.03)
    hole = AU.measure_gt_extent(np.where(sc.mask, 0.0, sc.Z_true), K, sc.mask, sc.up)
    assert not hole['valid'] and 'gt_depth_missing_in_mask' in hole['reasons']


# ---------------------------------------------------------------- end-to-end per-view pipeline (synthetic)
def test_view_record_end_to_end_recovers_log_scale_and_falls_back_without_cues():
    sc = Scene(ell=0.12, h=160, w=200)
    depths, focals = _maps(sc, sc.f)
    pri = {'person_adult_standing_height': Prior('person_adult_standing_height', 'person', 'height', 'vertical', [math.log(1.68)], 0.06, 'P-phys', {'centre': 'physical_table', 'spread': 'physical_table'})}
    inst = [{'entry_id': 'person_adult_standing_height', 'mask': sc.mask, 'score': 0.9}]
    rec = PL.view_record('v', depths, focals, inst, sc.up, pri, 'K', y_base=0.0, sigma_base=0.15, b_f=0.0, sigma_f=0.1, focal_cues=[], params=FU.FuseParams(tau_g=0.02, tau_cat=0.02))
    assert rec['n_inliers'] == 1 and rec['objects'][0]['used'] and rec['objects'][0]['prior_variant'] == 'P-phys'
    assert rec['t_hat'] == pytest.approx(0.12, abs=0.05) and 0.03 < rec['y_final'] <= 0.10 + 1e-9                  # unbiased cue (erosion margin restored), shrunk toward the baseline
    none = PL.view_record('v2', depths, focals, [], sc.up, pri, 'K', 0.0, 0.15, 0.0, 0.1, [])
    assert none['y_final'] == 0.0 and 'no_anchor' in none['flags']
    noprior = PL.view_record('v3', depths, focals, [{'entry_id': 'bed_length', 'mask': sc.mask, 'score': 0.9}], sc.up, pri, 'K', 0.0, 0.15, 0.0, 0.1, [])
    assert noprior['objects'][0]['why'] == 'no_prior_in_this_variant' and noprior['y_final'] == 0.0
    json.dumps(rec)                                                                 # record is JSON-serialisable


# ---------------------------------------------------------------- evaluation helpers and negative controls
def test_partial_corr_by_family_and_controls_on_synthetic_cue():
    rng = np.random.default_rng(0)
    n = 600
    fam = np.repeat(['A', 'B'], n // 2)
    g = np.arange(n) // 3
    ystar = rng.normal(0, 0.1, n)
    base = np.zeros(n)
    cue = ystar + rng.normal(0, 0.1, n)
    avail = rng.random(n) < 0.7
    out = PE.partial_by_family(cue, ystar, base, fam, g, avail, n_boot=200)
    assert all(v['partial'] > 0.5 and v['ci_lo'] > 0.3 and v['adequate'] for v in out.values())
    assert PE.tau_total(cue, ystar, avail) == pytest.approx(0.1, abs=0.02)
    sh = PE.shuffled_within_family(cue, fam)
    assert abs(PE.partial_by_family(sh, ystar, base, fam, g, avail, n_boot=100)['A']['partial']) < 0.2
    other = PE.other_frame_same_visit(cue, g, avail)
    assert np.nanmean(np.abs(other - ystar)) > np.nanmean(np.abs(cue - ystar)[~np.isnan(other)])                  # another frame carries less frame-specific evidence
    av = PE.availability([{'family': 'A', 'n_inliers': 2, 'n_categories': 2, 'applied': True}, {'family': 'A', 'n_inliers': 0, 'n_categories': 0, 'applied': False}])
    assert av['A']['ge1_frac'] == 0.5 and av['A']['applied_frac'] == 0.5
