"""Static-review items turned into executable checks: focal conventions, gravity direction, planar vs Euclidean depth, extent sensitivity to focal, correlated errors,
posterior covariance, AbsRel decision rule, failure and fallback behaviour."""
import math

import numpy as np
import pytest

from pilots.common import focal as F, geometry as GEO, resolve as R, stats as ST
from pilots.pb import fuse as FU, objects as OB
from synth import Scene


# ---------------------------------------------------------------- focal-length convention (MoGe: normalised by half the diagonal; uv = (pixel - size/2) / (0.5 diag))
def test_focal_convention_is_consistent_with_a_pixel_pinhole_camera():
    h, w, fx = 480, 640, 525.0
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, 200); Y = rng.uniform(-1, 1, 200); Z = rng.uniform(2, 6, 200)
    px = fx * X / Z + (w / 2 - 0.5)                      # pixel-centre convention (pixel j covers [j-0.5, j+0.5])
    py = fx * Y / Z + (h / 2 - 0.5)
    diag = math.hypot(h, w)
    u, v = ((px + 0.5) - w / 2) / (0.5 * diag), ((py + 0.5) - h / 2) / (0.5 * diag)
    f_norm = F.norm_from_px(fx, h, w)
    assert np.allclose(f_norm * X / Z, u) and np.allclose(f_norm * Y / Z, v)                  # u = f_norm * X / Z exactly
    uu, vv = R.uv_grid(h, w)                                                                    # uv_grid is the same normalisation evaluated at pixel centres
    assert uu[0, 0] == pytest.approx(((0 + 0.5) - w / 2) / (0.5 * diag)) and vv[-1, 0] == pytest.approx(((h - 1 + 0.5) - h / 2) / (0.5 * diag))
    # resolution independence: the same camera at half resolution has the same normalised focal
    assert F.norm_from_px(fx / 2, h // 2, w // 2) == pytest.approx(f_norm)


# ---------------------------------------------------------------- gravity direction
def test_gravity_sign_and_height_axis():
    down = np.array([0.0, 1.0, 0.0])                       # camera y is DOWN, so gravity points along +y
    up = -down
    P = np.array([[0, -1.0, 3], [0, 0.0, 3], [0, 0.5, 3]])        # higher in the world = more negative y
    h = P @ up
    assert h[0] > h[1] > h[2]                                    # heights increase upward
    assert GEO.orient_up(np.array([0, 0.9, 0.1]))[1] < 0 and GEO.orient_up(np.array([0, -0.9, 0.1]))[1] < 0     # plane normals are oriented to point up
    from pilots.pa.geocalib_wrapper import roll_pitch_from_down_vector
    p, r = roll_pitch_from_down_vector([0, math.cos(0.2), -math.sin(0.2)])              # optical axis pointing up by 0.2 rad
    assert p == pytest.approx(0.2) and r == pytest.approx(0.0)
    sc = Scene(floor=True, ell=0.0, h=120, w=160)
    up_est, frac = GEO.floor_up_from_depth(sc.depth(sc.f), sc.f)
    assert up_est is not None and GEO.angle_deg(up_est, [0, -1, 0]) < 3 and frac > 0.8       # dense-depth fallback recovers the vertical on a floor scene


# ---------------------------------------------------------------- planar depth vs Euclidean distance
def test_all_depths_are_planar_z_and_backprojection_uses_that_convention():
    # an object at the image edge: Euclidean range is larger than planar depth; extents computed with the planar convention are exact
    h, w, f = 96, 128, 1.1
    u, v = R.uv_grid(h, w)
    z = np.full((h, w), 4.0)                                                  # a fronto-parallel wall: planar depth constant
    X = R.backproject(z, f)
    assert np.allclose(X[..., 2], 4.0) and not np.allclose(np.linalg.norm(X, axis=-1), 4.0)    # |X| (Euclidean range) differs from z
    wrong = R.backproject(z / np.sqrt(1 + (u / f) ** 2 + (v / f) ** 2), f)                     # treating a Euclidean range map as planar depth would shrink the wall toward the edges
    cols = X[48, :, 0]
    assert abs((cols[-1] - cols[0]) - (wrong[48, -1, 0] - wrong[48, 0, 0])) > 0.05
    # known horizontal extent of a fronto-parallel rectangle recovered with planar depth
    m = (u > -0.2) & (u < 0.2) & (v > -0.1) & (v < 0.1)
    width = GEO.horizontal_extent(X[m], [0, -1, 0], coverage=1.0)
    assert width == pytest.approx(0.4 * 4.0 / f, rel=0.06)


# ---------------------------------------------------------------- object extent sensitivity to the assumed focal
def test_extent_sensitivity_matches_the_shift_resolve_theory():
    sc = Scene(ell=0.0, h=160, w=200)
    f = sc.f
    maps = {k: sc.depth(f * math.exp(d)) for k, d in (('lo', -0.03), ('mid', 0.0), ('hi', 0.03))}
    focals = {k: f * math.exp(d) for k, d in (('lo', -0.03), ('mid', 0.0), ('hi', 0.03))}
    me = OB.measure(maps, focals, sc.mask, sc.up)
    m = sc.mask
    eps_obj = (np.log(np.nanmedian(maps['hi'][m])) - np.log(np.nanmedian(maps['lo'][m]))) / 0.06
    assert me['a'] == pytest.approx(1 - eps_obj, abs=0.06)                                      # a_j = 1 - eps_obj (pixels fixed, size ~ z / f)
    # first-order check of the cue itself: m_j(delta) = m_j(0) + a_j * delta for a small delta
    d = 0.05
    maps2 = {k: sc.depth(f * math.exp(d + dd)) for k, dd in (('lo', -0.03), ('mid', 0.0), ('hi', 0.03))}
    focals2 = {k: f * math.exp(d + dd) for k, dd in (('lo', -0.03), ('mid', 0.0), ('hi', 0.03))}
    me2 = OB.measure(maps2, focals2, sc.mask, sc.up)
    assert (-math.log(me2['extent']) + math.log(me['extent'])) == pytest.approx(me['a'] * d, abs=0.01)


# ---------------------------------------------------------------- correlated measurement errors
def test_many_detections_of_one_category_cannot_manufacture_precision():
    base = [FU.Cue([0.10], 0.5, 0.08, 'chair'), FU.Cue([0.11], 0.5, 0.08, 'door')]
    p = FU.FuseParams(tau_g=0.0, tau_cat=0.0, nu=1e9)
    r2 = FU.fuse(base, [], 0.0, 0.5, 0.5, 'K', params=p)
    many = base + [FU.Cue([0.10 + 0.001 * i], 0.5, 0.08, 'chair') for i in range(12)]
    r14 = FU.fuse(many, [], 0.0, 0.5, 0.5, 'K', params=p)
    assert r14.sd_t > 0.7 * r2.sd_t                                                          # per-category n_eff is capped: 12 extra chairs do not shrink the posterior by sqrt(7)
    corr = FU.fuse(base, [], 0.0, 0.5, 0.5, 'K', params=FU.FuseParams(tau_g=0.1, tau_cat=0.0, nu=1e9))
    assert corr.sd_t > r2.sd_t * 1.3                                                         # a common error component floors the uncertainty
    assert 1.0 < r14.n_eff < 5 and r14.n_eff < r2.n_eff + 2                                    # 14 detections count as little more than 2-3 independent pieces of evidence


# ---------------------------------------------------------------- posterior covariance
def test_posterior_covariance_equals_the_information_matrix_inverse():
    rng = np.random.default_rng(0)
    a = np.array([0.4, 0.5, 0.6]); s = np.array([0.07, 0.09, 0.08]); cats = ['x', 'y', 'z']
    cues = [FU.Cue([0.05 + rng.normal(0, 0.01)], a[i], s[i], cats[i]) for i in range(3)]
    p = FU.FuseParams(tau_g=0.03, tau_cat=0.02, nu=1e12, inlier_c=100.0, cat_neff_cap=99.0)
    y_base, sb, eps, bf, sf, rf = 0.0, 0.12, 0.5, -0.05, 0.1, 0.06
    res = FU.fuse(cues, [FU.FocalCue(-0.03, rf)], y_base, sb, eps, 'U', bf, sf, p)
    # independent construction of the posterior
    A = np.column_stack([np.ones(3), a])
    S = np.diag(s ** 2) + 0.03 ** 2 * np.ones((3, 3)) + 0.02 ** 2 * np.eye(3)
    mean0 = np.array([y_base + eps * bf, bf])
    cov0 = np.array([[sb ** 2 + eps ** 2 * sf ** 2, eps * sf ** 2], [eps * sf ** 2, sf ** 2]])
    P = np.linalg.inv(cov0) + A.T @ np.linalg.inv(S) @ A + np.array([[0, 0], [0, 1 / rf ** 2]])
    C = np.linalg.inv(P)
    c = np.array([1.0, -eps])
    assert res.sd_t == pytest.approx(math.sqrt(c @ C @ c), rel=1e-6)
    m = np.array([cu.m_modes[0] for cu in cues])
    th = C @ (np.linalg.inv(cov0) @ mean0 + A.T @ np.linalg.inv(S) @ m + np.array([0, -0.03 / rf ** 2]))
    assert res.t_hat == pytest.approx(c @ th, abs=1e-6) and res.ell_hat == pytest.approx(th[0], abs=1e-6)
    # with no cues the posterior on t is exactly the baseline prior (the (ell, delta) parametrisation loses nothing)
    mean, cov = FU.prior_theta(y_base, sb, eps, bf, sf, 'U')
    assert c @ cov @ c == pytest.approx(sb ** 2) and c @ mean == pytest.approx(y_base)


# ---------------------------------------------------------------- AbsRel decision rule
@pytest.mark.parametrize('mu,v', [(0.0, 0.01), (0.05, 0.03), (-0.1, 0.06)])
def test_absrel_optimal_correction_is_mu_minus_variance(mu, v):
    rng = np.random.default_rng(0)
    X = rng.normal(mu, math.sqrt(v), 400_000)                      # log(g / p): the log-scale error of a view/pixel
    grid = np.linspace(mu - 0.25, mu + 0.1, 141)
    risk = [np.mean(np.abs(np.exp(a - X) - 1.0)) for a in grid]
    a_star = grid[int(np.argmin(risk))]
    assert a_star == pytest.approx(mu - v, abs=0.012)               # theory-review s2.1: tilted median, mu - variance (not mu)
    # the implementation's rule with kappa = 1 and pixel variance supplied equals that optimum
    res = FU.fuse([FU.Cue([mu], 0.5, 0.01, 'a'), FU.Cue([mu], 0.5, 0.01, 'b')], [], mu, 1.0, 0.5, 'K',
                  params=FU.FuseParams(tau_g=0.0, tau_cat=0.0, tilt_pix_var=0.0, single_category_cap=9.9, nu=1e9))
    assert res.a_star == pytest.approx(res.t_hat - res.sd_t ** 2, abs=1e-9)


def test_decision_never_leaves_the_valid_weight_range_and_equals_baseline_when_refused():
    rng = np.random.default_rng(1)
    for _ in range(300):
        cs = [FU.Cue([rng.normal(0, 0.3)], rng.uniform(-0.5, 1.5), rng.uniform(0.01, 0.4), rng.choice(list('abcd'))) for _ in range(rng.integers(0, 7))]
        yb, sb = rng.normal(0, 0.15), rng.uniform(0.02, 0.4)
        r = FU.fuse(cs, [FU.FocalCue(rng.normal(0, 0.1), rng.uniform(0.02, 0.2))] if rng.random() < 0.5 else [], yb, sb, rng.uniform(0.1, 1.2), rng.choice(['K', 'U']), rng.normal(0, 0.1), rng.uniform(0.02, 0.2))
        assert 0.0 <= r.weight <= 1.0 and np.isfinite([r.y_final, r.t_hat, r.sd_t]).all() and r.sd_t >= 0
        if not r.applied:
            assert r.y_final == yb                                    # refusal / no evidence = exact baseline
        assert min(yb, r.a_star) - 1e-9 <= r.y_final <= max(yb, r.a_star) + 1e-9          # a convex combination of baseline and decision: never an extrapolation


def test_corrupt_inputs_fall_back_to_the_baseline():
    sc = Scene(ell=0.1, h=160, w=200)
    maps = {k: sc.depth(sc.f) for k in ('lo', 'mid', 'hi')}
    maps['hi'] = None                                              # a failed re-solve
    from pilots.pb import pipeline as PL
    from pilots.pb.priors import Prior
    pri = {'p': Prior('p', 'person', 'height', 'vertical', [math.log(1.68)], 0.06, 'P-phys', {'centre': 'physical_table', 'spread': 'physical_table'})}
    foc = {k: sc.f for k in maps}
    rec = PL.view_record('v', maps, foc, [{'entry_id': 'p', 'mask': sc.mask, 'score': 0.9}], sc.up, pri, 'K', 0.03, 0.1, 0.0, 0.1, [])
    assert rec['y_final'] == 0.03 and 'elasticity_unavailable' in rec['flags'] and 'no_anchor' in rec['flags'] and rec['objects'][0]['used'] is False
