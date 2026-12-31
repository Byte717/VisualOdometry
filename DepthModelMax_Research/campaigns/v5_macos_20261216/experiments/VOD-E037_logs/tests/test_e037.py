"""VOD-E037 driver tests (CPU, synthetic data; one test decodes the depth of one real train frame if present).
Run: E037_REPO=<repository> python -B -m pytest -p no:cacheprovider tests/test_e037.py"""
import contextlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gates_e037 as G  # noqa: E402
import heal_gt as D  # noqa: E402
import score_e037 as S  # noqa: E402

H, P, HF = D.H, D.P, D.H._headfit()


def bucket_group(lo, hi):
    from research_reset.data.interface import group_bucket
    return next(g for g in map(str, range(1000)) if lo <= group_bucket('Fam', g, 'vod1') <= hi)


def write_frame(tmp, depth, k, role='train', fid='f0', valid=None, rgb=None):
    group = bucket_group(0, 79) if role == 'train' else bucket_group(80, 99)
    rgb = np.zeros((*depth.shape, 3), np.uint8) if rgb is None else rgb
    np.savez(tmp / f'{fid}.npz', rgb=rgb, depth=depth.astype(np.float32),
             valid=np.isfinite(depth) & (depth > 0) if valid is None else valid, k=np.asarray(k, np.float32))
    from research_reset.data.interface import group_bucket
    rec = dict(id=fid, dataset='Fam', family='Fam', group=group, bucket=group_bucket('Fam', group, 'vod1'), role=role,
               split=role, npz=f'{fid}.npz', depth_type='planar', units='m', status='ok')
    man = tmp / 'frames.jsonl'
    man.write_text((man.read_text() if man.exists() else '') + json.dumps(rec) + '\n')
    return P.Frame(fid, tmp / f'{fid}.npz', 'Fam', group, rec['bucket'], role), man


def true_depth(x, y):
    """Metric depth as a function of the capped-image position (smooth, so resampling hardly matters)."""
    return 3.0 + 0.8 * np.sin(x / 90.0) + 0.6 * np.cos(y / 70.0) + 0.002 * x


# A camera, a crop with an aspect unlike the token grid's, and a teacher that is wrong in focal and scale.
CAP = (300, 420)                             # capped = native here (under 0.4 MP)
FX = 380.0
K = np.array([[FX / CAP[1], 0, .5], [0, FX / CAP[0], .5], [0, 0, 1.]])
CROP = (37, 21, 211, 296)


def camera_raw(focal, scale, shift, flip, hw=(208, 288), crop=CROP):
    """Raw head output on the native head grid of a model that sees the scene with half-diagonal focal `focal`: metric
    depth Z = scale x (z + shift), x = uv (z + shift) / focal."""
    y0, x0, ch, cw = crop
    gh, gw = hw
    diag = math.hypot(ch, cw)
    xc = (np.arange(gw) + .5) / gw * cw                     # position in the (possibly flipped) crop, pixels
    yc = (np.arange(gh) + .5) / gh * ch
    X, Y = np.meshgrid(xc, yc)
    Z = true_depth(x0 + (cw - X if flip else X), y0 + Y)
    zs = Z / scale                                          # z + shift
    z = zs - shift
    u, v = (2 * X - cw) / diag * zs / focal / z, (2 * Y - ch) / diag * zs / focal / z
    pts = torch.tensor(np.stack([u, v, np.log(z)]), dtype=torch.float32)[None]
    return dict(points=pts, mask=torch.full((1, 1, gh, gw), 6.0), normal=torch.randn(1, 3, gh, gw),
                log_scale=torch.tensor([math.log(scale)], dtype=torch.float32))


def scene_depth():
    r, c = np.mgrid[0:CAP[0], 0:CAP[1]]
    return true_depth(c + .5, r + .5)


def params(flip, crop=CROP, capped=CAP):
    return dict(crop=list(crop), capped_hw=list(capped), flip=flip)


F_GT = FX / (0.5 * math.hypot(CROP[2], CROP[3]))


@pytest.mark.parametrize('flip', [False, True])
def test_a_a_student_equal_to_the_true_camera_has_zero_points_and_scale_loss(flip):
    """Shift 0: the corrected target must equal the raw output of a model with the true focal and scale, built
    independently, and only then is that student's loss 0. Against the uncorrected teacher it is not."""
    teacher, student = camera_raw(F_GT * 0.85, 1.3, 0.0, flip), camera_raw(F_GT, 1.3, 0.0, flip)
    student['normal'] = teacher['normal']
    teacher['log_scale'] = teacher['log_scale'] + math.log(0.8)
    m = D.measure(teacher, scene_depth(), K, params(flip))
    assert m['fallback'] == ''
    tgt = D.corrected(teacher, m['s'], m['c'])
    terms = HF.frame_losses(student, tgt)
    assert float(terms['points']) < 2e-4 and float(terms['scale']) < 2e-4
    wrong = HF.frame_losses(student, teacher)
    assert float(wrong['points']) > 0.01 and float(wrong['scale']) > 0.2
    exact = HF.frame_losses(tgt, tgt)
    assert float(exact['points']) == 0.0 and float(exact['scale']) == 0.0


@pytest.mark.parametrize('flip', [False, True])
@pytest.mark.parametrize('wrong_f,wrong_scale,shift', [(0.85, 0.7, 0.4), (1.25, 1.5, -0.2)])
def test_b_solve_on_the_target_returns_f_gt_and_t_and_depth_error_is_zero(flip, wrong_f, wrong_scale, shift):
    raw = camera_raw(F_GT * wrong_f, 1.0, shift, flip)
    raw['log_scale'] = raw['log_scale'] + math.log(wrong_scale)
    m = D.measure(raw, scene_depth(), K, params(flip))
    assert m['fallback'] == '' and m['f_gt'] == pytest.approx(F_GT, rel=1e-12)
    assert m['f_T'] == pytest.approx(F_GT * wrong_f, rel=2e-3) and m['t_T'] == pytest.approx(shift, abs=5e-3)
    assert m['s'] == pytest.approx(wrong_f, rel=2e-3)                       # direction: f_T / f_gt
    assert m['c'] == pytest.approx(-math.log(wrong_scale), abs=3e-3)
    tgt = D.corrected(raw, m['s'], m['c'])
    points, mask, log_scale = D.decode_raw(tgt, CROP[2:])
    r = D.ma.recover_depth(points, mask, log_scale)                         # the harness readout
    assert float(r['focal']) == pytest.approx(F_GT, rel=1e-4)
    assert float(r['shift']) == pytest.approx(m['t_T'], abs=1e-4)
    i, j, z = D.map_gt(scene_depth(), CAP, CROP, flip)
    err = np.log(r['depth'][0].numpy()[i, j] / z)
    assert abs(np.median(err)) < 1e-5 and np.abs(err).max() < 0.02
    # the harness's focal metric on the crop is then 0
    fx_n = D.TE.focal_from_moge(float(r['focal']), *CROP[2:])
    assert fx_n * CROP[3] == pytest.approx(FX, rel=1e-4)


def test_b_the_solve_uses_the_crops_aspect_not_the_grids():
    """A wide crop on a square head grid: decoding at the grid's own aspect gives another focal."""
    crop = (10, 10, 120, 390)
    f = FX / (0.5 * math.hypot(120, 390))
    raw = camera_raw(f, 1.0, 0.3, False, hw=(160, 160), crop=crop)
    assert D.solve(raw, crop[2:])['focal'] == pytest.approx(f, rel=3e-3)
    assert abs(D.solve(raw, (160, 160))['focal'] / f - 1) > 0.02


def test_b_decode_equals_the_harness_decode():
    """moge_adapter.decode with stub heads returning the same raw maps."""
    raw = camera_raw(F_GT, 1.2, 0.2, False, hw=(64, 96))

    class M:
        points_head, normal_head, mask_head = (staticmethod(lambda f, v=v: [v]) for v in
                                               (raw['points'], raw['normal'], raw['mask']))
        neck = staticmethod(lambda levels: levels)
        scale_head = staticmethod(lambda cls: raw['log_scale'][:, None])

        @staticmethod
        def _remap_points(p):
            from moge.model.v2 import MoGeModel
            return MoGeModel._remap_points(SimpleNamespace(remap_output='exp'), p)
    D.ma.add_pinned_moge()
    enc = dict(features=torch.zeros(1, 1, 4, 6), cls=torch.zeros(1, 1), base_h=4, base_w=6, image_hw=CROP[2:])
    ref = D.ma.decode(M, enc)
    points, mask, log_scale = D.decode_raw(raw, CROP[2:])
    assert torch.equal(points, ref['points']) and torch.equal(mask, ref['mask'])
    assert torch.equal(log_scale, ref['log_scale'])


@pytest.mark.parametrize('seed', range(6))
def test_c_gt_mapping_is_exact_through_augment_moges_crop_and_flip(seed):
    h, w = 90, 130
    depth = np.arange(1, h * w + 1, dtype=np.float64).reshape(h, w)         # every pixel is identifiable
    x01 = torch.rand(1, 3, h, w)
    _, prm = H.augment_moge(x01, 60, np.random.default_rng(seed))
    y0, x0, ch, cw = prm['crop']
    i, j, z = D.map_gt(depth, prm['capped_hw'], prm['crop'], prm['flip'])
    got = np.zeros((ch, cw))
    got[i, j] = z
    want = depth[y0:y0 + ch, x0:x0 + cw]
    assert np.array_equal(got, want[:, ::-1] if prm['flip'] else want) and len(z) == ch * cw


def test_c_both_flips_were_covered():
    x = torch.rand(1, 3, 90, 130)
    assert {H.augment_moge(x, 60, np.random.default_rng(s))[1]['flip'] for s in range(6)} == {True, False}


@pytest.mark.parametrize('seed', range(4))
def test_c_mapping_through_the_cap_agrees_with_the_image_the_model_sees(seed, tmp_path):
    """RGB ramps that encode the native position go through moge_rgb01 and augment_moge themselves; the mapped GT pixel
    must sit where its colour is."""
    h0, w0 = 800, 1100
    r, c = np.mgrid[0:h0, 0:w0]
    rgb = np.stack([c * 255.0 / w0, r * 255.0 / h0, 0 * r], -1).round().astype(np.uint8)
    frame, _ = write_frame(tmp_path, np.ones((h0, w0)), np.eye(3), rgb=rgb)
    aug = H.AugConfig(brightness=0.0, contrast=0.0, saturation=0.0)
    x, prm = H.augment_moge(H.moge_rgb01(frame.path), 1200, np.random.default_rng(seed), aug)
    assert tuple(prm['capped_hw']) == D.capped_size(h0, w0, D.TE.MAX_AREA) != (h0, w0)
    seen = x * torch.tensor(H.MOGE_STD).view(1, 3, 1, 1) + torch.tensor(H.MOGE_MEAN).view(1, 3, 1, 1)
    ch, cw = prm['crop'][2:]
    seen = F.interpolate(seen, (ch, cw), mode='bilinear', align_corners=False)[0].numpy()
    sparse = np.zeros((h0, w0))
    sparse[5::37, 3::41] = 1 + (r * w0 + c)[5::37, 3::41]
    i, j, z = D.map_gt(sparse, prm['capped_hw'], prm['crop'], prm['flip'])
    rr, cc = np.divmod(z.astype(int) - 1, w0)
    inner = (i > 2) & (i < ch - 3) & (j > 2) & (j < cw - 3)
    assert inner.sum() > 100
    assert np.abs(seen[0, i, j] * w0 - (cc + .5))[inner].max() < 6           # 8-bit ramp: 4.3 px per level
    assert np.abs(seen[1, i, j] * h0 - (rr + .5))[inner].max() < 5


def test_c_focal_follows_the_cap_and_crop_and_ignores_the_flip():
    k = np.diag([0.8, 1.1, 1.0])
    assert D.gt_focal(k, 730, 548, 730) == pytest.approx(D.TE.moge_focal_from_fx(0.8, 548, 730), rel=1e-12)
    assert D.gt_focal(k, 730, 274, 365) == pytest.approx(2 * D.gt_focal(k, 730, 548, 730), rel=1e-12)


def test_d_sparse_labels_work_and_too_few_give_c_zero():
    raw = camera_raw(F_GT * 0.9, 1.0, 0.3, True)
    raw['log_scale'] = raw['log_scale'] + 0.25
    dense, rng = scene_depth(), np.random.default_rng(0)
    for n, fallback in ((3000, ''), (150, 'few_usable')):
        sparse = np.full(dense.shape, np.nan)
        pick = rng.choice(dense.size, n, replace=False)
        sparse.flat[pick] = dense.flat[pick]
        m = D.measure(raw, sparse, K, params(True))
        assert m['fallback'] == fallback and m['s'] == pytest.approx(0.9, rel=2e-3) and 0 < m['usable'] <= n
        assert m['c'] == (0.0 if fallback else pytest.approx(-0.25, abs=3e-3))


def test_usable_pixels_need_the_teacher_mask_and_positive_depth():
    raw = camera_raw(F_GT, 1.0, 0.3, False)
    full = D.measure(raw, scene_depth(), K, params(False))
    raw['mask'][..., :144] = -6.0
    half = D.measure(raw, scene_depth(), K, params(False))
    assert full['usable'] == full['gt_in_crop'] == CROP[2] * CROP[3]
    assert half['usable'] == pytest.approx(full['usable'] / 2, rel=0.02)


@pytest.mark.parametrize('case,label', [('range', 's_range'), ('mask', 'solve_degenerate'), ('nan', 'solve_nonfinite')])
def test_solve_fallbacks_give_s_one_and_c_zero(case, label):
    raw = camera_raw(F_GT * (2.3 if case == 'range' else 1.0), 1.0, 0.3, False)
    raw['log_scale'] = raw['log_scale'] + 0.5
    if case == 'mask':
        raw['mask'][:] = -6.0
    if case == 'nan':
        raw['points'][:] = math.nan
    m = D.measure(raw, scene_depth(), K, params(False))
    assert (m['fallback'], m['s'], m['c']) == (label, 1.0, 0.0) and label in D.S_FALLBACKS


def test_e_dev_select_is_refused_before_the_file_is_opened(tmp_path, monkeypatch):
    dev, man = write_frame(tmp_path, np.ones((8, 8)), np.eye(3), role='dev_select', fid='dev')
    train, _ = write_frame(tmp_path, np.ones((8, 8)), np.eye(3), fid='tr')
    gt = D.TrainGT(man)
    assert gt.load(train)[0].shape == (8, 8)
    monkeypatch.setattr(D.np, 'load', lambda *a, **k: pytest.fail('file opened'))
    lied = P.Frame(dev.id, dev.path, dev.dataset, dev.group, dev.bucket, 'train')           # wrong role on the frame
    swapped = P.Frame(train.id, dev.path, train.dataset, train.group, train.bucket, 'train')    # dev file, train id
    unknown = P.Frame('zz', train.path, '', '', 0, 'train')
    for f in (dev, lied, swapped, unknown):
        with pytest.raises(D.GTRefused):
            gt.load(f)
    # a manifest that calls a dev group 'train' is caught by the recomputed bucket
    man.write_text(man.read_text().replace('dev_select', 'train'))
    with pytest.raises(D.GTRefused):
        D.TrainGT(man).load(lied)


# -- the patch in heal's own code ----------------------------------------------------------------------------------------
class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(()))
        self.apps, self.taps = [0], [0]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """heal's real heads_loss, teacher_raw, TrainStream and training loop around a stub network: the teacher outputs a
    synthetic raw map, the student the same map plus w."""
    rgb = np.random.default_rng(0).integers(0, 255, (*CAP, 3), dtype=np.uint8)
    frame, man = write_frame(tmp_path, scene_depth(), K, rgb=rgb)
    raw = camera_raw(F_GT, 1.0, 0.3, False, hw=(48, 64))
    seen = []

    def heads_raw(heads, taps, final_norm, n_reg, grid, image_hw, checkpoint=False):
        w = taps[0]
        if isinstance(w, torch.nn.Parameter):
            return dict(raw, points=raw['points'] + w, log_scale=raw['log_scale'] + w)
        return raw
    monkeypatch.setattr(H, 'heads_raw', heads_raw)
    monkeypatch.setattr(H, 'teacher_states', lambda teacher, x: [torch.zeros(1)])
    monkeypatch.setattr(H, 'student_taps', lambda student, *a, **k: [student.w])
    real = HF.frame_losses
    monkeypatch.setattr(HF, 'frame_losses', lambda out, tgt: seen.append(tgt) or real(out, tgt))
    stream = H.TrainStream([frame], 60, 0, source='moge-vitl')
    teacher = SimpleNamespace(apps=[0], taps=[0], norm=None, base=SimpleNamespace(patch_size=14))
    orig = (H.TrainStream.sample, H.heads_loss, H.teacher_raw)
    made = []

    def corrector(mode, updates=500):
        c = D.Corrector(mode, D.TrainGT(man), tmp_path, 4, updates)
        c.install()
        made.append(c)
        return c
    yield SimpleNamespace(tmp=tmp_path, man=man, frame=frame, raw=raw, seen=seen, stream=stream, teacher=teacher,
                          student=Student(), corrector=corrector, orig=orig)
    for c in made:
        c.uninstall()
        c.sink.close()
    assert (H.TrainStream.sample, H.heads_loss, H.teacher_raw) == orig


def call(w, s=0, fn=None):
    _, x, prm = w.stream.sample(s)
    unit = {k: 1.0 for k in H.HEAD_TERMS}
    return (fn or H.heads_loss)(w.student, w.teacher, None, x, H.sample_image_hw(prm, x), unit, True, False,
                                torch.device('cpu'))


def test_f_identity_mode_returns_the_original_target_bit_for_bit(world):
    before = {k: v.clone() for k, v in world.raw.items()}
    world.corrector('identity')
    call(world)
    assert world.seen[-1].keys() == before.keys()
    assert all(torch.equal(world.seen[-1][k], before[k]) for k in before)
    row = D.read_samples(world.tmp / D.SAMPLES_FILE)[0]
    assert (float(row['s']), float(row['c'])) == (1.0, 0.0) and float(row['s_measured']) != 1.0     # the solve ran


def test_correct_mode_changes_points_and_scale_only_and_logs_what_it_applied(world):
    before = {k: v.clone() for k, v in world.raw.items()}
    world.corrector('correct')
    call(world, 5)
    tgt, row = world.seen[-1], D.read_samples(world.tmp / D.SAMPLES_FILE)[5]
    s, c = float(row['s']), float(row['c'])
    assert s != 1.0 and c != 0.0 and row['update'] == '2' and row['frame'] == 'f0' and row['fallback'] == ''
    assert torch.allclose(tgt['points'][:, :2], before['points'][:, :2] * s, rtol=1e-6)
    assert torch.equal(tgt['points'][:, 2], before['points'][:, 2])
    assert torch.allclose(tgt['log_scale'], before['log_scale'] + c)
    assert torch.equal(tgt['mask'], before['mask']) and torch.equal(tgt['normal'], before['normal'])
    assert all(torch.equal(world.raw[k], before[k]) for k in before)        # the teacher output is not edited in place


def test_the_no_gradient_u0_path_is_unchanged(world):
    me = SimpleNamespace(args=SimpleNamespace(accum=4), stream=world.stream, student=world.student,
                         teacher=world.teacher, heads=None, device=torch.device('cpu'), loss_device=torch.device('cpu'))
    plain = H.Healer.u0_head_terms(me)
    n = len(world.seen)
    world.corrector('correct')
    assert H.Healer.u0_head_terms(me) == plain
    assert all(t[k] is world.raw[k] for t in world.seen[n:] for k in world.raw) and len(world.seen) == 2 * n
    assert D.read_samples(world.tmp / D.SAMPLES_FILE) == {}                 # and no ground truth was read


def run_train(w, out, updates=2):
    """Healer.train itself, stopped by --stop-after-updates before any read or checkpoint."""
    w.student.w.data.zero_()
    out.mkdir()
    sinks = []

    def sink(name, fields):
        sinks.append(P.CsvSink(out / name, fields))
        return sinks[-1]
    a = SimpleNamespace(updates=500, reads='500', accum=4, max_hours=1.0, stop_after_updates=updates, lr=1e-2, warmup=0,
                        no_grad_ckpt=False, project_updates=20, project_hours=9, log_every=10, ckpt_minutes=1e9)
    me = SimpleNamespace(
        args=a, objective='heads', state=dict(update=0, reads_done=[], s_updates=[], projection=None),
        ckpt_dir=out, sink=sink, elapsed=lambda: 0.0, read_reserve_s=0.0, log=lambda m: None, stream=w.stream,
        opt=torch.optim.SGD(w.student.parameters(), lr=1e-2), student=w.student, teacher=w.teacher, heads=None,
        head_w=dict(weights={k: 1.0 for k in H.HEAD_TERMS}), head_ckpt=False, device=torch.device('cpu'),
        loss_device=torch.device('cpu'), params=list(w.student.parameters()), critical=contextlib.nullcontext,
        limits=H.GuardLimits(None, 10, None, None, None, None), progress=lambda **k: None,
        mem_max=dict(mps_driver=0, mps_current=0, phys_footprint=0))
    with pytest.raises(KeyboardInterrupt, match='--stop-after-updates'):
        H.Healer.train(me)
    for s in sinks:
        s.close()


def test_heals_training_loop_calls_the_patch(world):
    assert H.Healer.train.__globals__ is vars(H) and 'heads_loss' in H.Healer.train.__code__.co_names
    run_train(world, world.tmp / 'plain')
    n = len(world.seen)
    cor = world.corrector('identity')
    run_train(world, world.tmp / 'identity')
    cmp = G.compare_logs(world.tmp / 'identity', world.tmp / 'plain', 2)
    assert cmp['passed'] and cmp['bit_identical']                           # G37a in miniature
    assert len(world.seen) == 2 * n == 16
    assert sorted(D.read_samples(world.tmp / D.SAMPLES_FILE)) == list(range(8))
    cor.uninstall()
    cor2 = world.corrector('correct')
    run_train(world, world.tmp / 'correct')
    assert not G.compare_logs(world.tmp / 'correct', world.tmp / 'plain', 2)['passed']
    assert cor2.pending is None and cor2.armed is None


def test_a_gradient_call_without_a_drawn_sample_or_with_another_crop_is_an_error(world):
    _, x, prm = world.stream.sample(0)
    world.corrector('correct')
    unit = {k: 1.0 for k in H.HEAD_TERMS}
    with pytest.raises(RuntimeError, match='no train sample'):
        H.heads_loss(world.student, world.teacher, None, x, H.sample_image_hw(prm, x), unit)
    world.stream.sample(0)
    with pytest.raises(RuntimeError, match='is not the crop'):
        H.heads_loss(world.student, world.teacher, None, x, (3, 4), unit)


def test_more_than_five_percent_fallbacks_stop_the_run(world):
    world.raw['mask'][:] = -6.0                                             # every solve is degenerate
    world.corrector('correct', updates=10)                                  # 40 planned: the limit is 2
    call(world, 0), call(world, 1), call(world, 1)                          # a repeated sample counts once
    with pytest.raises(H.Stop) as e:
        call(world, 2)
    assert e.value.kind == 'stopped'
    again = D.Corrector('correct', D.TrainGT(world.man), world.tmp, 4, 10)
    assert sum(again.s_fallback.values()) == 3                              # counted again after a resume
    again.sink.close()


def test_resume_needs_the_same_gt_config(tmp_path):
    cfg = dict(gt_mode='correct', driver_sha256='a')
    with pytest.raises(D.Refused):
        D.prepare(tmp_path / 'e', cfg, resume=True)                         # never started by this driver
    D.prepare(tmp_path / 'e', cfg, resume=False)
    D.prepare(tmp_path / 'e', cfg, resume=True)
    for other in (dict(cfg, gt_mode='identity'), dict(cfg, driver_sha256='b')):
        with pytest.raises(D.Refused):
            D.prepare(tmp_path / 'e', other, resume=True)


def test_driver_arguments():
    base = ['run', '--exp-dir', 'x', '--manifest', 'm', '--trunk-source', 'moge-vitl', '--objective', 'heads']
    D.check_args(H.build_parser().parse_args(base))
    with pytest.raises(D.Refused):
        D.check_args(H.build_parser().parse_args(base[:-2]))
    with pytest.raises(D.Refused):
        D.check_args(H.build_parser().parse_args(['export', '--exp-dir', 'x', '--update', '1']))


def test_vodepth_identity_is_the_registered_one():
    assert D.TE.vodepth_digest()['combined'] == D.VODEPTH_IDENTITY


# -- gates and scorer ----------------------------------------------------------------------------------------------------
def test_gate_comparisons(tmp_path):
    head = 'update,samples,frames,loss,points,mask,scale,normal,lr,grad_norm\n'
    row = '{0},4,a;b,{1},1.0,1e-9,1.0,1.0,0.1,2.0\n'
    for name, loss in (('ref', 1.0), ('near', 1.0 + 5e-7), ('far', 1.0 + 5e-6)):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'train_log.csv').write_text(head + ''.join(row.format(u, loss) for u in (1, 2, 3)))
    assert G.compare_logs(tmp_path / 'ref', tmp_path / 'ref')['bit_identical']
    near = G.compare_logs(tmp_path / 'near', tmp_path / 'ref')
    assert near['passed'] and not near['bit_identical']
    assert not G.compare_logs(tmp_path / 'far', tmp_path / 'ref')['passed']
    w = {k: 1 for k in G.WEIGHT_KEYS}
    (tmp_path / 'ref' / 'weights.json').write_text(json.dumps(dict(w, time='a')))
    (tmp_path / 'near' / 'weights.json').write_text(json.dumps(dict(w, time='b')))
    (tmp_path / 'far' / 'weights.json').write_text(json.dumps(dict(w, weights=2)))
    assert G.compare_weights(tmp_path / 'near', tmp_path / 'ref')['passed']
    assert G.compare_weights(tmp_path / 'far', tmp_path / 'ref')['differing'] == ['weights']


def test_verdict_and_use_rules():
    def c(lb, ub, n=104):
        return dict(status='ok', n_frames=n, lb95_lp=lb, ub95_lp=ub)
    assert [S.verdict(x) for x in (c(-3, -.1), c(.1, 3), c(-1, 1), c(-3, -1, 103))] == \
        ['supported', 'refuted', 'inconclusive', 'not estimable']
    ok = S.use_rule('supported', c(-1, 3), c(-1, 2), S.PARAM_CAP)
    assert ok['use'] == 'development lead'
    assert S.use_rule('supported', c(-1, 3.1), c(-1, 2), 1)['use'].startswith('HYB221 stays')
    assert S.use_rule('inconclusive', c(-1, 1), c(.1, 1), 1)['use'].startswith('do not carry')
    assert S.use_rule('refuted', c(-1, 1), c(-1, 1), 1)['use'].startswith('do not carry')


def test_one_real_train_frame_decodes_on_cpu():
    man = D.REPO / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl'
    if not man.is_file():
        pytest.skip('cohort not present')
    frame = next(f for f in P.load_frames(man, None, (0, 79), ['train']) if f.dataset == 'Argoverse2')
    depth, k = D.TrainGT(man).load(frame)
    capped = D.capped_size(*depth.shape, D.TE.MAX_AREA)
    assert tuple(H.moge_rgb01(frame.path).shape[-2:]) == capped
    i, j, z = D.map_gt(depth, capped, (0, 0, *capped), False)
    assert len(z) == int((np.isfinite(depth) & (depth > 0)).sum()) > 200 and np.isfinite(z).all()
    assert 0.5 < D.gt_focal(k, capped[1], *capped) < 5
