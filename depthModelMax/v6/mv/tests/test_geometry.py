"""Synthetic validation of the reprojection chain (no data, no models). A scene of planes/spheres is ray-cast analytically from two cameras with known R, t."""
import math

import pytest
import torch

from depthModelMax.v6.mv import geometry as G

DT = torch.float64
HW = (60, 80)
K = (70.0, 72.0, 39.3, 29.7)


def ray_dirs(h, w, K):
    u, v = G.pixel_grid(h, w, dtype=DT)
    return torch.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], torch.ones_like(u)], -1)


def render(T_wc, K, hw, spheres=(), plane_z=None):
    """Analytic ray cast in world coords: ground plane y_world = plane_z? We use planes n.x=d and spheres. Returns planar depth (H,W) (0 where no hit)."""
    h, w = hw
    d_cam = ray_dirs(h, w, K)
    R, t = T_wc[:3, :3], T_wc[:3, 3]
    d = d_cam @ R.T                                   # world ray directions (not unit; scaled so that cam z = 1)
    o = t.expand_as(d)
    best = torch.full((h, w), float('inf'), dtype=DT)
    for (n, off) in (plane_z or []):                  # plane n.x = off
        n = torch.as_tensor(n, dtype=DT)
        den = (d * n).sum(-1)
        s = (off - (o * n).sum(-1)) / torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
        best = torch.where((s > 0) & (s < best), s, best)
    for (c, r) in spheres:
        c = torch.as_tensor(c, dtype=DT)
        oc = o - c
        a = (d * d).sum(-1); b = 2 * (d * oc).sum(-1); cc = (oc * oc).sum(-1) - r * r
        disc = b * b - 4 * a * cc
        s = (-b - torch.sqrt(disc.clamp_min(0))) / (2 * a)
        best = torch.where((disc > 0) & (s > 0) & (s < best), s, best)
    depth = torch.where(torch.isfinite(best), best, torch.zeros_like(best))            # s is the camera-z coordinate because d has z_cam = 1
    return depth


def pose(yaw_deg=0.0, t=(0, 0, 0)):
    a = math.radians(yaw_deg)
    R = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]], dtype=DT)
    return G.make_pose(R, t)


SCENE = dict(plane_z=[((0, 0, 1), 8.0), ((1, 0, 0), 6.0), ((-1, 0, 0), 6.0)], spheres=[((0.5, 0.2, 5.0), 1.0), ((-2.0, 0.0, 6.5), 0.8)])


def test_unproject_project_roundtrip_and_pixel_centre():
    d = torch.rand(*HW, dtype=DT) * 5 + 1
    P = G.unproject(d, K)
    u, v, z = G.project(P, K)
    uu, vv = G.pixel_grid(*HW, dtype=DT)
    assert torch.allclose(u, uu, atol=1e-9) and torch.allclose(v, vv, atol=1e-9) and torch.allclose(z, d)
    # principal point pixel (centre convention) lies on the optical axis
    P0 = G.unproject(torch.full((3, 3), 2.0, dtype=DT), (1.0, 1.0, 1.0, 1.0))
    assert torch.allclose(P0[1, 1], torch.tensor([0.0, 0.0, 2.0], dtype=DT))
    assert G.colmap_K_to_centre((100., 100., 50.5, 40.5)) == (100., 100., 50.0, 40.0)


def test_identity_pose_gives_identity_warp():
    d = render(pose(), K, HW, **SCENE)
    out, hit = G.forward_warp_depth(d, K, K, torch.eye(4, dtype=DT), HW, d > 0)
    assert torch.allclose(out[hit], d[hit]) and hit[d > 0].all()


def test_two_view_warp_matches_raycast_exactly_where_visible():
    Tw_a, Tw_b = pose(0, (0, 0, 0)), pose(12, (0.8, 0.1, -0.6))        # b rotated 12 deg and translated
    da, db = render(Tw_a, K, HW, **SCENE), render(Tw_b, K, HW, **SCENE)
    T_ba = G.rel_pose(Tw_a, Tw_b)
    out = G.consistency(da, db, K, K, T_ba, da > 0, db > 0, occ_tol=0.02, band=0.2)
    inl = out['cls'] == 5
    assert inl.sum() > 1000
    assert out['log_ratio'][inl].abs().max() < 0.03          # edge taps are rejected (edge_tol); the median is ~1e-6
    assert out['log_ratio'][inl].abs().median() < 1e-3


def test_round_trip_a_to_b_to_a():
    Tw_a, Tw_b = pose(0, (0, 0, 0)), pose(-8, (-0.5, 0.0, -0.4))
    da = render(Tw_a, K, HW, **SCENE)
    T_ba = G.rel_pose(Tw_a, Tw_b)
    r = G.reproject(da, K, K, T_ba, HW, da > 0)
    P_b = G.transform(G.unproject(da, K), T_ba)
    P_back = G.transform(P_b, G.inv_pose(T_ba))
    assert torch.allclose(P_back, G.unproject(da, K), atol=1e-9)
    assert (r['valid']).sum() > 1000


def test_occlusion_is_detected_with_an_occluder():
    # b sits behind a small sphere that hides part of the far wall: a's far-wall points behind the sphere in b must be classified occluded
    scene = dict(plane_z=[((0, 0, 1), 9.0)], spheres=[((0.0, 0.0, 4.0), 0.7)])
    Tw_a, Tw_b = pose(0, (1.2, 0, 0)), pose(0, (-1.2, 0, 0))
    da, db = render(Tw_a, K, HW, **scene), render(Tw_b, K, HW, **scene)
    out = G.consistency(da, db, K, K, G.rel_pose(Tw_a, Tw_b), da > 0, db > 0, occ_tol=0.02, band=0.2)
    wall_a = da > 8.5
    assert (out['cls'][wall_a] == 3).sum() > 20                  # occluded in b
    inl = out['cls'] == 5
    assert out['log_ratio'][inl].abs().median() < 1e-3


def test_depth_is_planar_z_not_ray_length():
    # fronto-parallel wall at z=5: planar depth is constant 5 everywhere, ray length is not
    d = render(pose(), K, HW, plane_z=[((0, 0, 1), 5.0)])
    assert torch.allclose(d, torch.full(HW, 5.0, dtype=DT))
    P = G.unproject(d, K)
    assert not torch.allclose(P.norm(dim=-1), d)


def test_scale_signal_exists_only_through_translation():
    Tw_a = pose(0, (0, 0, 0))
    da = render(Tw_a, K, HW, **SCENE)
    # pure rotation (zero baseline): both-views scaling is invisible to the geometry (any s consistent)
    Tw_b0 = pose(10, (0, 0, 0))
    db0 = render(Tw_b0, K, HW, **SCENE)
    r0 = [G.scale_ambiguity_residual(da, db0, K, K, G.rel_pose(Tw_a, Tw_b0), s) for s in (0.7, 1.0, 1.4)]
    assert max(r0) < 5e-3
    # translated: scaling both depth maps but keeping the metric pose is penalised, minimum at s = 1
    Tw_b = pose(10, (0.9, 0.0, -0.7))
    db = render(Tw_b, K, HW, **SCENE)
    T_ba = G.rel_pose(Tw_a, Tw_b)
    res = {s: G.scale_ambiguity_residual(da, db, K, K, T_ba, s) for s in (0.7, 0.85, 1.0, 1.2, 1.5)}
    assert res[1.0] < 5e-3 and all(res[s] > 5 * max(res[1.0], 1e-3) for s in (0.7, 0.85, 1.2, 1.5))


def test_translation_and_scene_scaling_leave_images_unchanged():
    # the non-identifiability the owner warned about: scaling scene AND translation gives identical depth *ratios* and pixel locations
    lam = 3.0
    Tw_a, Tw_b = pose(0, (0, 0, 0)), pose(10, (0.9, 0.0, -0.7))
    da, db = render(Tw_a, K, HW, **SCENE), render(Tw_b, K, HW, **SCENE)
    scene2 = dict(plane_z=[(n, lam * o) for n, o in SCENE['plane_z']], spheres=[(tuple(lam * x for x in c), lam * r) for c, r in SCENE['spheres']])
    Tw_b2 = pose(10, (0.9 * lam, 0.0, -0.7 * lam))
    da2, db2 = render(Tw_a, K, HW, **scene2), render(Tw_b2, K, HW, **scene2)
    assert torch.allclose(da2, lam * da, atol=1e-8) and torch.allclose(db2, lam * db, atol=1e-8)
    # the cross-view residual of the scaled scene with its own (scaled) pose is as small as the original's
    o1 = G.consistency(da, db, K, K, G.rel_pose(Tw_a, Tw_b), da > 0, db > 0, occ_tol=0.02, band=0.2)
    o2 = G.consistency(da2, db2, K, K, G.rel_pose(Tw_a, Tw_b2), da2 > 0, db2 > 0, occ_tol=0.02, band=0.2)
    assert torch.allclose(o1['log_ratio'][o1['cls'] == 5], o2['log_ratio'][o2['cls'] == 5], atol=1e-9)


def test_gradient_flows_to_depth():
    Tw_a, Tw_b = pose(0), pose(6, (0.5, 0, -0.3))
    da = render(Tw_a, K, HW, **SCENE).clone().requires_grad_(True)
    db = render(Tw_b, K, HW, **SCENE)
    out = G.consistency(da, db, K, K, G.rel_pose(Tw_a, Tw_b), da > 0, db > 0)
    m = out['cls'] == 5
    out['log_ratio'][m].abs().mean().backward()
    assert da.grad is not None and da.grad.abs().sum() > 0


def test_quaternion_and_pose_conventions():
    R = G.quat_to_R([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])     # +90 deg about z (Hamilton, w first)
    assert torch.allclose(R @ torch.tensor([1.0, 0, 0], dtype=torch.float64), torch.tensor([0, 1.0, 0], dtype=torch.float64), atol=1e-12)
    T = G.make_pose(R, [1, 2, 3])
    assert torch.allclose(G.inv_pose(T) @ T, torch.eye(4, dtype=DT), atol=1e-12)
