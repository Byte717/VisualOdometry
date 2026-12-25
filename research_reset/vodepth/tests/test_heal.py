"""CPU tests of the P1f heal runner (research_reset/vodepth/heal.py) on tiny random ViTs (dim 64, 6 blocks).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests/test_heal.py -q
No real weights, downloads, MPS or real data: synthetic cohort files, tiny hub-format .pth files and every output live
under pytest's tmp_path.
"""
import json
import math
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402

DIM, HEADS, DEPTH = 64, 4, 6
CPU = torch.device('cpu')


def tiny_vit(depth=DEPTH, seed=0, dtype=torch.float64):
    """Random DINOv2-architecture ViT (patch 14, img 56) with non-trivial norms, biases and LayerScale."""
    torch.manual_seed(seed)
    base = T.build_vit('custom', img_size=56, embed_dim=DIM, depth=depth, num_heads=HEADS).double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in base.named_parameters():
            if not name.startswith('blocks.'):
                continue
            if p.ndim == 2:
                p.mul_(5.0)
            else:
                p.add_(0.2 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return base.to(dtype).requires_grad_(False)


def image(seed=0, h=56, w=70, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 3, h, w, generator=g, dtype=dtype)


# ------------------------------------------------------------------------------------------------------------------
# Trainable set
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('init', sorted(H.INIT_MODES))
def test_trainable_set_is_exactly_lora_bias_norm_layerscale(init):
    base = tiny_vit()
    spec = H.make_spec('F9', DEPTH, 4, init)
    assert spec.pairs == ((1, 2), (3, 4)) and spec.mode == H.INIT_MODES[init]
    student, teacher, info = H.build_models(base, spec, CPU)
    kinds = H.param_kinds(student)
    tied = H.tied_positions(student)
    assert tied == [1, 2, 3, 4]
    for name, p in student.named_parameters():
        kind = kinds[name]
        assert p.requires_grad == (kind in H.TRAINABLE_KINDS), name
        if p.requires_grad:
            parts = name.split('.')
            assert parts[0] == 'apps' and int(parts[1]) in tied
            leaf = parts[-2] + '.' + parts[-1]
            assert (parts[-1] in ('lora_A', 'lora_B') or leaf in {f'{m}.bias' for m in T.MATRICES}
                    or leaf in ('norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias', 'ls1.gamma', 'ls2.gamma')), name
    # shared matrices, untied boundary blocks and the embedding are frozen; the teacher is entirely frozen
    assert all(not p.requires_grad for sw in student.shared for p in sw.parameters())
    for i in (0, 5):
        assert student.apps[i] is teacher.apps[i] and not any(p.requires_grad for p in student.apps[i].parameters())
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not student.patch_embed.proj.weight.requires_grad and not student.norm.weight.requires_grad
    assert info['by_kind']['shared'] > 0 and info['by_kind']['boundary'] > 0 and info['by_kind']['embed'] > 0
    assert info['trainable'] == H.expected_trainable(DIM, 4 * DIM, 4, 4) == sum(
        p.numel() for p in student.parameters() if p.requires_grad)
    assert set(info['trainable_names']) == {n for n, p in student.named_parameters() if p.requires_grad}
    # the registered ViT-L count (module docstring): F9 at r = 64 -> 19,150,848
    assert H.expected_trainable(1024, 4096, 64, 18) == 19_150_848


def test_training_leaves_every_frozen_tensor_bitwise_unchanged():
    """Review addition: shared matrices, boundary blocks, embeddings, the teacher and the base model never move and
    never receive a gradient; every trainable tensor moves; the optimiser holds exactly the trainable set."""
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    frozen = {('student', n): p.detach().clone() for n, p in student.named_parameters() if not p.requires_grad}
    frozen.update({('teacher', n): p.detach().clone() for n, p in teacher.named_parameters()})
    frozen.update({('base', n): p.detach().clone() for n, p in base.named_parameters()})
    before = {n: p.detach().clone() for n, p in student.named_parameters() if p.requires_grad}
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in params}
    for s in range(3):
        opt.zero_grad(set_to_none=True)
        H.heal_loss(student, teacher, image(s, dtype=torch.float32))[0].backward()
        assert all(p.grad is None for p in base.parameters()) and all(p.grad is None for p in teacher.parameters())
        assert all(p.grad is None for p in student.parameters() if not p.requires_grad)
        opt.step()
    params_now = {('student', n): p for n, p in student.named_parameters()}
    params_now.update({('teacher', n): p for n, p in teacher.named_parameters()})
    params_now.update({('base', n): p for n, p in base.named_parameters()})
    assert all(torch.equal(params_now[k], v) for k, v in frozen.items())
    now = dict(student.named_parameters())
    assert all(not torch.equal(now[n], v) for n, v in before.items())


def test_cpu_layernorm_fix_keeps_the_trainable_set_and_values():
    base = tiny_vit()
    spec = H.make_spec('F9', DEPTH, 4, 'aligned+split')
    s0, t0, i0 = H.build_models(base, spec, CPU)
    s1, t1, i1 = H.build_models(base, spec, CPU, ln_fix=True)
    assert i1['ln_fix_modules'] == 8 and i0['ln_fix_modules'] == 0
    assert i1['trainable_names'] == i0['trainable_names'] and i1['trainable'] == i0['trainable']
    assert all(isinstance(s1.apps[i].norm1, H.CPULayerNorm) for i in H.tied_positions(s1))
    x = image()
    l0, _ = H.heal_loss(s0, t0, x)
    l1, _ = H.heal_loss(s1, t1, x)
    assert torch.allclose(l0, l1, rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------------------------------------
# Loss
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('mode', ['vanilla', 'aligned', 'aligned+split'])
def test_loss_is_zero_when_the_student_equals_the_teacher(mode):
    base = tiny_vit()
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 'full', mode), CPU)
    for reuse in (True, False):
        loss, terms = H.heal_loss(student, teacher, image(), reuse_prefix=reuse)
        assert abs(float(loss)) < 1e-10, terms
        assert all(abs(terms[k]) < 1e-10 for k in ('tap1', 'tap2', 'tap3', 'tap4', 'cls', 'pair'))
        assert all(abs(terms[f'cos{k}'] - 1) < 1e-10 for k in range(1, 5))


def test_loss_terms_follow_the_definition():
    """One-token worked example of term(f, g) (module docstring) and the composition of L_heal."""
    f = torch.tensor([[[9.0, 9.0], [1.0, 0.0]]])        # CLS, one patch token
    g = torch.tensor([[[1.0, 1.0], [2.0, 0.0]]])
    omc, rel = H.token_terms(f, g)
    assert float(omc) == pytest.approx(0.0) and float(rel) == pytest.approx(0.25)
    base = tiny_vit()
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'vanilla'), CPU)
    loss, terms = H.heal_loss(student, teacher, image(), pair_weight=0.5)
    expect = sum(terms[f'tap{k}'] for k in range(1, 5)) + terms['cls'] + 0.5 * terms['pair']
    assert float(loss) == pytest.approx(expect, rel=1e-12) and terms['pair'] > 0 and terms['tap4'] > 0
    loss0, terms0 = H.heal_loss(student, teacher, image(), pair_weight=0.0)
    assert terms0['pair'] == 0 and float(loss0) == pytest.approx(expect - 0.5 * terms['pair'], rel=1e-12)


def test_logged_tap_terms_match_p1_compare():
    """Review addition: the per-token terms of L_heal (cos_k, rel_k, CLS) equal p1.compare's fidelity numbers on the
    same tensors under the 'ln' tap norm (per-token ||g_j||^2 = d up to eps, so the mean of per-token ratios equals
    the tensor ratio), so train_log.csv, fidelity_per_image.csv and the S0 bar use one definition."""
    base = tiny_vit()
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'vanilla'), CPU)
    x = image(3)
    _, terms = H.heal_loss(student, teacher, x)
    states = H.teacher_states(teacher, x)
    refs = [P.norm_tap(states[t], 'ln', teacher.norm) for t in teacher.taps]
    taps = H.student_taps(student, teacher, states, x, ckpt=False)
    cmp = P.compare([P.norm_tap(t, 'ln', teacher.norm) for t in taps], refs)
    for k in range(1, 5):
        # p1.norm_tap casts to float32, the tiny model is float64: agreement to float32 rounding
        assert terms[f'cos{k}'] == pytest.approx(cmp[f'cos{k}'], abs=1e-6)
        assert terms[f'rel{k}'] == pytest.approx(cmp[f'rel{k}'], rel=1e-5) and terms[f'rel{k}'] > 0
    assert terms['cls'] == pytest.approx(1 - cmp['cls4'], abs=1e-6)


def test_gradient_check_spans_the_boundary_blocks_and_catches_a_wrong_gradient():
    """Review fix: the device-vs-CPU check runs the last tied pair AND the frozen boundary blocks after it (every
    tap-4 gradient crosses their LayerNorms), and a wrong gradient of any trainable kind fails it."""
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    x = image(dtype=torch.float32)
    res = H.gradient_check(student, teacher, x)
    # F9 on 6 blocks: pairs (1,2), (3,4); taps 2, 3, 5, 6; segment = applications 4..6 (B3, B4, boundary B5)
    assert res['passed'] and res['pair'] == [3, 4] and res['applications'] == [4, 6] and res['taps'] == [5, 6]
    assert set(res['rel_l2_by_kind']) == set(H.TRAINABLE_KINDS) and max(res['rel_l2_by_kind'].values()) < 1e-6
    assert res['loss_device'] == pytest.approx(res['loss_cpu'], rel=1e-6) and res['loss_cpu'] > 0
    assert all(p.grad is None for p in student.parameters())
    named = dict(student.named_parameters())
    for kind, name in (('lora', 'apps.3.attn.qkv.lora_A'), ('norm', 'apps.4.norm2.weight'),
                       ('layerscale', 'apps.4.ls2.gamma'), ('bias', 'apps.3.mlp.fc2.bias')):
        hook = named[name].register_hook(lambda g: 2.0 * g)       # a defective device gradient of one tensor
        try:
            bad = H.gradient_check(student, teacher, x)
        finally:
            hook.remove()
        assert not bad['passed'] and bad['rel_l2_by_kind'][kind] > H.GRAD_CHECK_TOL, (kind, bad['rel_l2_by_kind'])


def test_checkpoint_of_other_dinov2_weights_is_refused():
    H.check_weights_meta({'weights_l_sha256': 'a' * 64}, 'a' * 64, 'x.pt')
    H.check_weights_meta({}, 'a' * 64, 'x.pt')                      # written before the field existed
    with pytest.raises(ValueError, match='DINOv2-L'):
        H.check_weights_meta({'weights_l_sha256': 'b' * 64}, 'a' * 64, 'x.pt')


def test_gradient_checkpointing_gives_the_same_gradients():
    base = tiny_vit()
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    params = [p for p in student.parameters() if p.requires_grad]
    grads = []
    for ckpt in (False, True):
        for p in params:
            p.grad = None
        loss, _ = H.heal_loss(student, teacher, image(), ckpt=ckpt)
        loss.backward()
        grads.append([p.grad.clone() for p in params])
    assert all(torch.allclose(a, b, rtol=1e-10, atol=1e-14) for a, b in zip(*grads))
    assert all(p.grad is not None for p in params)          # every trainable kind receives a gradient


def test_loss_decreases_over_a_few_steps():
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'vanilla'), CPU)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.0)
    x = image(dtype=torch.float32)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss, _ = H.heal_loss(student, teacher, x)
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.7 * losses[0], losses
    assert not any(p.requires_grad for p in teacher.parameters())


def test_lr_warmup_then_constant():
    assert H.lr_at(1, 2e-4, 50) == pytest.approx(4e-6)
    assert H.lr_at(25, 2e-4, 50) == pytest.approx(1e-4)
    assert H.lr_at(50, 2e-4, 50) == H.lr_at(3000, 2e-4, 50) == 2e-4


# ------------------------------------------------------------------------------------------------------------------
# Checkpoints
# ------------------------------------------------------------------------------------------------------------------
def test_checkpoint_save_and_load_reproduce_the_trainable_and_optimiser_state(tmp_path):
    base = tiny_vit(dtype=torch.float32)
    spec = H.make_spec('F9', DEPTH, 2, 'aligned+split')
    student, teacher, _ = H.build_models(base, spec, CPU)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    for _ in range(2):
        opt.zero_grad()
        H.heal_loss(student, teacher, image(dtype=torch.float32))[0].backward()
        opt.step()
    nbytes, sha = H.save_checkpoint(tmp_path / 'c.pt', student, dict(update=2, spec_label=spec.label), opt)
    assert nbytes == (tmp_path / 'c.pt').stat().st_size and sha == H.sha256_file(tmp_path / 'c.pt')
    obj = torch.load(str(tmp_path / 'c.pt'), map_location='cpu', weights_only=True)     # plain tensors + primitives
    assert set(obj['trainable']) == {n for n, p in student.named_parameters() if p.requires_grad}
    # continue the original two steps; then restore into a fresh model and repeat: identical
    ref_student = student

    def two_more(s, o):
        for _ in range(2):
            o.zero_grad()
            H.heal_loss(s, teacher_of[s], image(1, dtype=torch.float32))[0].backward()
            o.step()
        return {n: p.detach().clone() for n, p in s.named_parameters() if p.requires_grad}

    base2 = tiny_vit(dtype=torch.float32)
    s2, t2, _ = H.build_models(base2, spec, CPU)
    o2 = torch.optim.AdamW([p for p in s2.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    meta = H.load_checkpoint(tmp_path / 'c.pt', s2, o2)
    assert meta['update'] == 2
    teacher_of = {ref_student: teacher, s2: t2}
    a, b = two_more(ref_student, opt), two_more(s2, o2)
    assert all(torch.equal(a[n], b[n]) for n in a)
    # a checkpoint of another spec is refused
    s3, _, _ = H.build_models(tiny_vit(dtype=torch.float32), H.make_spec('F9', DEPTH, 3, 'vanilla'), CPU)
    with pytest.raises(ValueError):
        H.load_checkpoint(tmp_path / 'c.pt', s3)


# ------------------------------------------------------------------------------------------------------------------
# Augmentation and the shared input tensor
# ------------------------------------------------------------------------------------------------------------------
def test_identity_augmentation_equals_p1_preprocess_and_load_rgb_matches_p1(tmp_path):
    rng = np.random.default_rng(0)
    for shape in ((42, 56), (56, 42), (50, 50)):
        rgb = (rng.random((3, *shape)) * 255).astype(np.uint8)              # channel-first, as some cohort files
        np.savez(tmp_path / 'f.npz', rgb=rgb, depth=np.ones(shape, np.float32))
        got = H.load_rgb(tmp_path / 'f.npz')
        assert np.array_equal(got, P.load_npz(tmp_path / 'f.npz')[0])
        x, params = H.augment(got, 1200, np.random.default_rng(1), H.IDENTITY_AUG)
        ref, grid = P.preprocess(got, 1200)
        assert torch.equal(x, ref) and tuple(params['grid']) == grid
    rgb = (rng.random((420, 560, 3)) * 255).astype(np.uint8)
    x, params = H.augment(rgb, 1200, np.random.default_rng(2))
    assert tuple(params['grid']) == (30, 40) and x.shape == (1, 3, 420, 560)          # the 4:3 1200-token geometry
    y0, x0, ch, cw = params['crop']
    assert 0.5 - 0.01 <= ch * cw / (420 * 560) <= 1.0 and abs(cw / ch - 560 / 420) < 0.02     # aspect kept


def _frames(tmp_path, n=5):
    frames = []
    rng = np.random.default_rng(3)
    for i in range(n):
        np.savez(tmp_path / f't{i}.npz', rgb=(rng.random((42, 56, 3)) * 255).astype(np.uint8))
        frames.append(P.Frame(f't{i}', tmp_path / f't{i}.npz', 'syn', f'g{i}'))
    return frames


def test_train_stream_is_seeded_and_stateless(tmp_path):
    frames = _frames(tmp_path)
    a, b = H.TrainStream(frames, 20, 0), H.TrainStream(list(reversed(frames)), 20, 0)
    for s in (0, 3, 7, 12, 4):                       # any order: the stream holds no state
        fa, xa, pa = a.sample(s)
        fb, xb, pb = b.sample(s)
        assert fa.id == fb.id and torch.equal(xa, xb) and pa == pb
    epoch0 = [a.frame_at(s).id for s in range(5)]
    assert sorted(epoch0) == sorted(f.id for f in frames)                  # one pass = every frame once
    c = H.TrainStream(frames, 20, 1)
    assert any(not torch.equal(a.sample(s)[1], c.sample(s)[1]) for s in range(5))   # the seed matters
    assert not torch.equal(a.sample(0)[1], a.sample(5)[1]) or a.frame_at(0).id != a.frame_at(5).id


def test_teacher_and_student_see_the_identical_tensor(tmp_path):
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    stream = H.TrainStream(_frames(tmp_path), 20, 0)
    _, x, _ = stream.sample(4)
    seen = []
    handle = base.patch_embed.register_forward_pre_hook(lambda m, inp: seen.append(inp[0]))
    try:
        l_shared, _ = H.heal_loss(student, teacher, x, reuse_prefix=True)
        assert len(seen) == 1 and seen[0] is x                     # one embedding of the one tensor, used by both
        seen.clear()
        l_sep, _ = H.heal_loss(student, teacher, x, reuse_prefix=False)
        assert len(seen) == 2 and seen[0] is x and seen[1] is x   # teacher and student each embed the same object
    finally:
        handle.remove()
    assert torch.equal(stream.sample(4)[1], x)                    # and it is the stream's sample 4, reproducibly
    assert torch.allclose(l_shared, l_sep, rtol=1e-6)


# ------------------------------------------------------------------------------------------------------------------
# Stop rules and rule 6
# ------------------------------------------------------------------------------------------------------------------
def test_stop_rules_trigger_on_synthetic_guard_readings():
    lim = H.GuardLimits(swap0_mib=1000.0)
    ok = dict(process_max_rss_bytes=3e9, mps_driver_allocated_bytes=8e9, free_pct=50, swap_used_mib=1500.0)
    assert H.guard_decision(ok, lim, 1) is None
    assert H.guard_decision(dict(ok, mps_driver_allocated_bytes=12.5e9), lim, 10)[0] == 'aborted'
    assert H.guard_decision(dict(ok, mps_driver_allocated_bytes=12.5e9), lim, 11) is None    # only before update 10
    assert H.guard_decision(dict(ok, mps_driver_allocated_bytes=25e9), lim, 500)[0] == 'aborted'
    assert H.guard_decision(dict(ok, process_max_rss_bytes=25e9), lim, 500)[0] == 'aborted'
    hit = H.guard_decision(dict(ok, free_pct=19), lim, 500)
    assert hit[0] == 'stopped' and 'free memory' in hit[1]
    hit = H.guard_decision(dict(ok, swap_used_mib=1000.0 + 769), lim, 500)
    assert hit[0] == 'stopped' and 'swap' in hit[1]
    assert H.guard_decision(dict(ok, swap_used_mib=1000.0 + 768), lim, 500) is None
    assert H.guard_decision(dict(process_max_rss_bytes=1e9, free_pct=None, swap_used_mib=None), lim, 1) is None
    off = H.GuardLimits(abort_driver_bytes=None, max_mem_bytes=None, min_free_pct=None, max_swap_growth_mib=None)
    assert H.guard_decision(dict(ok, mps_driver_allocated_bytes=99e9, free_pct=1), off, 1) is None


def _read(update, closure, gap=0.1, informative=True):
    return dict(update=update, closure=dict(point=closure, ci=[closure - 0.1, closure + 0.1]),
                gap=dict(point=gap, ci=[gap / 2, gap * 2], informative=informative))


def test_rule6_applies_the_registered_reading():
    assert H.rule6(_read(3000, 0.75), False, 'F9', 3000)['decision'] == 'pass'
    assert H.rule6(_read(3000, 0.70), False, 'F9', 3000)['decision'] == 'pass'               # >= 0.7
    r = H.rule6(_read(3000, 0.69), False, 'F9', 3000)
    assert r['decision'] == 'fail' and r['record'] == 'F9 failed; F8 not run (cap; owner ruling 6)'
    assert H.rule6(_read(2100, 0.9), True, 'F9', 3000)['decision'] == H.NOT_DECIDED            # truncated
    assert H.rule6(_read(3000, 0.9, informative=False), False, 'F9', 3000)['decision'] == H.NOT_DECIDED
    assert H.rule6(_read(3000, 0.9, gap=-0.1), False, 'F9', 3000)['decision'] == H.NOT_DECIDED  # anomalous
    assert H.rule6(None, False, 'F9', 3000)['decision'] == H.NOT_DECIDED
    assert 'T24' in H.rule6(_read(3000, 0.1), False, 'T22', 3000)['record']
    r = H.rule6(_read(3000, 0.5), False, 'F8', 3000)            # review fix: F8 has no milder successor
    assert r['decision'] == 'fail' and 'None' not in r['record'] and 'tied route stops' in r['route']
    assert '0.7' in H.RULE6_TEXT and H.NOT_DECIDED in H.RULE6_TEXT


def test_disk_check_uses_the_campaign_footprint_and_stops_only_on_the_cap(tmp_path, monkeypatch):
    """Review addition: the footprint branch (checkpoint folder inside the campaign scratch) was never exercised, and
    any error in it used to be reported as a registered 'stopped'."""
    from research_reset.vodepth import assets as A
    scratch = tmp_path / 'scratch'
    (scratch / 'vod').mkdir(parents=True)
    (scratch / 'blob.bin').write_bytes(b'x' * 1000)
    monkeypatch.setattr(H, 'SCRATCH', scratch)
    monkeypatch.setattr(A, 'SCRATCH', scratch)
    monkeypatch.setattr(A, 'DISK_CAP', 1500)
    monkeypatch.setattr(A, 'MIN_FREE', 0)
    args = H.build_parser().parse_args(['run', '--exp-dir', str(tmp_path / 'exp'), '--manifest', 'm.jsonl',
                                        '--ckpt-dir', str(scratch / 'vod' / 'ckpt'), '--min-disk-free-gb', '0'])
    h = H.Healer(args, tmp_path / 'exp')
    h._disk_check(500)                                   # the real assets.footprint: 1000 + 500 <= 1500
    with pytest.raises(H.Stop) as e:
        h._disk_check(501)
    assert e.value.kind == 'stopped' and 'disk cap' in str(e.value)
    monkeypatch.setattr(A, 'footprint', lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):              # a programming error is a failure, not a registered stop
        h._disk_check(1)
    args.ckpt_dir = str(tmp_path / 'elsewhere')          # outside the campaign scratch: footprint not consulted
    H.Healer(args, tmp_path / 'exp')._disk_check(1)


# ------------------------------------------------------------------------------------------------------------------
# End to end: p1d reference, heal run with reads, resume, closure CLI, truncation and stops
# ------------------------------------------------------------------------------------------------------------------
ARCH = json.dumps(dict(img_size=56, embed_dim=DIM, depth=DEPTH, num_heads=HEADS))
ARCH_B = json.dumps(dict(img_size=56, embed_dim=DIM, depth=4, num_heads=HEADS))


def _groups(dataset, lo, hi, n, start=0):
    out, k = [], start
    while len(out) < n:
        g = f'{dataset[:3]}{k}'
        k += 1
        if lo <= group_bucket(dataset, g, 'vod1') <= hi:
            out.append(g)
    return out


def _cohort(tmp_path):
    """2 families; dev_select: 3 groups x 2 frames each; train: 2 groups x 2 frames each. rgb HxWx3 uint8 (4:3),
    planar depth with an image-correlated structure, valid mask. Train files hold rgb ONLY (review addition): every
    heal run below then proves that training never reads a label."""
    rng = np.random.default_rng(0)
    recs = []
    for fam in ('ARKitScenes', 'Taskonomy'):
        (tmp_path / fam).mkdir(exist_ok=True)
        for role, (lo, hi), n in (('dev_select', (80, 89), 3), ('train', (0, 79), 2)):
            for g in _groups(fam, lo, hi, n):
                for j in range(2):
                    fid = f'{fam[:3]}_{g}_{j}'
                    yy, xx = np.mgrid[0:42, 0:56]
                    depth = (1.0 + 0.05 * yy + 0.03 * xx * (1 + j) + rng.random((42, 56))).astype(np.float32)
                    rgb = np.clip(np.stack([depth * 40, 255 - depth * 30, rng.random((42, 56)) * 255], -1), 0, 255)
                    valid = rng.random(depth.shape) > 0.2
                    labels = {} if role == 'train' else dict(depth=np.where(valid, depth, 0).astype(np.float32),
                                                             valid=valid)
                    np.savez_compressed(tmp_path / fam / f'{fid}.npz', rgb=rgb.astype(np.uint8), **labels)
                    recs.append(dict(id=fid, dataset=fam, family=fam, group=g, scene=g,
                                     bucket=group_bucket(fam, g, 'vod1'), role=role, split=role,
                                     npz=f'{fam}/{fid}.npz', status='ok'))
    man = tmp_path / 'frames.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    return man


@pytest.fixture()
def world(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')           # assets import/scratch_env overwrite these; monkeypatch restores them
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'USE_ASSETS', False)
    monkeypatch.setattr(H, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    man = _cohort(tmp_path)
    torch.save(tiny_vit(dtype=torch.float32).state_dict(), tmp_path / 'l.pth')
    torch.save(tiny_vit(depth=4, seed=7, dtype=torch.float32).state_dict(), tmp_path / 'b.pth')
    exp = tmp_path / 'exp'
    exp.mkdir()
    # the E004 p1d reference, through p1's own entry point
    argv = ['p1', 'p1d', '--manifest', str(man), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(tmp_path / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(tmp_path / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--folds', '3',
            '--draws', '200', '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--experiments-root', str(exp),
            '--exp-id', 'VOD-E904']
    assert P.main(len(argv), *argv) == 0
    ref = next(exp.glob('VOD-E904_*'))
    return dict(tmp=tmp_path, man=man, exp=exp, ref=ref)


def _heal(w, name, *extra):
    d = w['exp'] / name
    argv = ['heal', 'run', '--exp-dir', str(d), '--manifest', str(w['man']), '--layout', 'F9', '--rank', '2',
            '--init', 'aligned+split', '--updates', '4', '--reads', '2,4', '--accum', '2', '--warmup', '2',
            '--lr', '1e-3', '--device', 'cpu', '--weights-l', str(w['tmp'] / 'l.pth'), '--arch-l', ARCH,
            '--tokens', '20', '--folds', '3', '--draws', '200', '--ckpt-dir', str(w['tmp'] / 'ckpt' / name),
            '--min-disk-free-gb', '0', '--min-free-pct', '-1', '--max-swap-growth-mib', '-1',
            '--project-updates', '2', '--log-every', '1', *extra]
    return H.main(len(argv), *argv), d


def _summary(d):
    return json.loads((d / 'summary.json').read_text())


def _latest(w, name):
    return torch.load(str(w['tmp'] / 'ckpt' / name / 'latest.pt'), map_location='cpu', weights_only=True)


def test_heal_run_end_to_end_with_p1d_reference_resume_and_closure_cli(world):
    w = world
    rc, d = _heal(w, 'VOD-E905_heal', '--p1d-ref', str(w['ref']))
    assert rc == 0
    s = _summary(d)
    assert s['status'] == 'complete' and s['updates_done'] == 4 and not s['truncated']
    assert s['p1d_ref']['status'] == 'match' and s['p1d_ref']['hash_mine'] == s['p1d_ref']['hash_ref']
    assert s['grad_check']['passed'] and s['model']['trainable'] == H.expected_trainable(DIM, 4 * DIM, 2, 4)
    assert s['projection']['updates'] == 2 and s['projection']['s_per_update'] > 0
    assert [r['update'] for r in s['reads']] == [2, 4] and s['final_read']['update'] == 4
    assert s['rule6']['decision'] in ('pass', 'fail', H.NOT_DECIDED) and s['rule6']['rule'] == H.RULE6_TEXT
    assert s['healed_tap4_cos'] == s['final_read']['cos4']
    assert s['s0_gate_bar']['value'] == pytest.approx(min(0.95, s['healed_tap4_cos'] - 0.01))
    for name in ('config.json', 'command.txt', 'environment.json', 'stdout.txt', 'stderr.txt', 'exit.json',
                 'train_log.csv', 'closure.csv', 'per_image.csv', 'fidelity_per_image.csv', 'checkpoints.csv',
                 'probe_protocol.json', 'frames.csv', 'progress.json'):
        assert (d / name).exists(), name
    assert json.loads((d / 'exit.json').read_text())['exit'] == 0
    env = json.loads((d / 'environment.json').read_text())
    assert env['code_identity'] and env['vodepth_sha256_recursive']['combined'] and env['weights']['dinov2_vitl14']
    log = P.read_csv(d / 'train_log.csv')
    assert [int(r['update']) for r in log] == [1, 2, 3, 4] and float(log[0]['lr']) == pytest.approx(5e-4)
    assert all(math.isfinite(float(r['loss'])) for r in log)
    # G(L), G(B) came from the p1d reference, per image; the zero-shot F9|svd2|i3split row too
    ref_rows = P.read_csv(w['ref'] / 'per_image.csv')
    G = {c: np.mean([float(r['g']) for r in ref_rows if r['config'] == c]) for c in ('L', 'B', 'F9|svd2|i3split')}
    cl = {r['config']: r for r in P.read_csv(d / 'closure.csv')}
    assert float(cl['healed_u0004']['G_L']) == pytest.approx(G['L']) and float(cl['healed_u0004']['G_B']) == \
        pytest.approx(G['B'])
    assert float(cl['zeroshot:F9|svd2|i3split']['G']) == pytest.approx(G['F9|svd2|i3split'])
    gh, gl, gb = (float(cl['healed_u0004'][k]) for k in ('G', 'G_L', 'G_B'))
    assert float(cl['healed_u0004']['closure']) == pytest.approx((gb - gh) / (gb - gl))
    ck = P.read_csv(d / 'checkpoints.csv')
    assert {Path(r['path']).name for r in ck} >= {'u0002.pt', 'u0004.pt', 'latest.pt'}
    for r in ck:
        if Path(r['path']).name != 'latest.pt':
            assert H.sha256_file(Path(r['path'])) == r['sha256']
    assert not _latest(w, 'VOD-E905_heal')['optimizer'] is None
    assert torch.load(ck[0]['path'], weights_only=True)['optimizer'] is None      # milestones: trainable only
    meta = _latest(w, 'VOD-E905_heal')['meta']
    assert meta['weights_l_sha256'] == env['weights']['dinov2_vitl14']['sha256']
    assert meta['vodepth_sha256'] == env['vodepth_sha256_recursive']['combined'] == s['vodepth_sha256']
    assert cl['healed_u0004']['truncated'] == '0' and cl['healed_u0004']['final'] == '1'

    # without the reference: G(L) and G(B) recomputed by the same p1 functions give the same per-image values
    rc, d2 = _heal(w, 'VOD-E906_heal', '--weights-b', str(w['tmp'] / 'b.pth'), '--arch-b', ARCH_B, '--updates', '2', '--reads', '2')
    assert rc == 0 and _summary(d2)['p1d_ref']['status'] == 'none'
    mine = {(r['config'], r['image']): float(r['g']) for r in P.read_csv(d2 / 'per_image.csv')}
    theirs = {(r['config'], r['image']): float(r['g']) for r in ref_rows if r['config'] in ('L', 'B')}
    assert theirs and all(mine[k] == pytest.approx(v, rel=1e-6, abs=1e-9) for k, v in theirs.items())
    # and the healed read at update 2 equals the first run's (same seed, same stream)
    assert mine[('healed_u0002', ref_rows[0]['image'])] == pytest.approx(
        {(r['config'], r['image']): float(r['g']) for r in P.read_csv(d / 'per_image.csv')}[
            ('healed_u0002', ref_rows[0]['image'])], rel=1e-6)

    # interrupted after 3 updates, then resumed: the same final trainable state as the uninterrupted run
    rc, d3 = _heal(w, 'VOD-E907_heal', '--p1d-ref', str(w['ref']), '--stop-after-updates', '3')
    assert rc == 130 and _summary(d3)['status'] == 'interrupted' and _summary(d3)['updates_done'] == 3
    with pytest.raises(SystemExit, match='--resume'):                         # never overwritten without --resume
        _heal(w, 'VOD-E907_heal', '--p1d-ref', str(w['ref']))
    with pytest.raises(SystemExit, match='different configuration'):
        _heal(w, 'VOD-E907_heal', '--p1d-ref', str(w['ref']), '--resume', '--lr', '2e-3')
    rc, d3 = _heal(w, 'VOD-E907_heal', '--p1d-ref', str(w['ref']), '--resume')
    assert rc == 0 and _summary(d3)['status'] == 'complete' and _summary(d3)['updates_done'] == 4
    a, b = _latest(w, 'VOD-E905_heal'), _latest(w, 'VOD-E907_heal')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    assert [int(r['update']) for r in P.read_csv(d3 / 'train_log.csv')] == [1, 2, 3, 4]
    assert [r['update'] for r in _summary(d3)['reads']] == [2, 4]                  # the update-2 read is not repeated

    # the closure subcommand re-reads a saved checkpoint and reproduces the in-run read
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E905_heal' / 'u0002.pt')]
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0002']
    assert len(rows) == 2 and rows[1]['source'] == 'closure_cli'
    assert float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    rec = next((d / 'closure_reads').iterdir())
    assert json.loads((rec / 'summary.json').read_text())['status'] == 'complete'
    assert (rec / 'environment.json').exists() and _summary(d)['status'] == 'complete'   # the run's records stand


def test_wall_cap_truncates_and_reads_the_last_update(world, monkeypatch):
    w = world
    monkeypatch.setattr(H.Healer, 'elapsed', lambda self: 0.0 if self.state['update'] < 2 else 1e9)
    rc, d = _heal(w, 'VOD-E908_heal', '--p1d-ref', str(w['ref']), '--reads', '3,4', '--project-hours', '1e-9')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'truncated' and s['truncated'] and s['updates_done'] == 2
    assert s['projection']['over'] is True
    assert s['final_read']['update'] == 2 and s['final_read']['final'] == 1
    assert s['rule6']['decision'] == H.NOT_DECIDED and 'truncated' in s['rule6']['reason']
    assert any(Path(r['path']).name == 'final_u0002.pt' for r in s['checkpoints'])
    assert s['final_read']['truncated'] == 1


def test_stops_on_guard_and_non_finite_loss(world, monkeypatch):
    w = world
    real = H.memory_reading
    monkeypatch.setattr(H, 'memory_reading', lambda device, with_system=True: dict(
        real(device, with_system=False), mps_driver_allocated_bytes=13e9))
    rc, d = _heal(w, 'VOD-E909_heal', '--p1d-ref', str(w['ref']))
    s = _summary(d)
    assert rc == 3 and s['status'] == 'aborted' and s['stops'][0]['update'] == 1 and s['updates_done'] == 0
    assert s['rule6']['decision'] == H.NOT_DECIDED
    monkeypatch.setattr(H, 'memory_reading', real)

    real_loss = H.heal_loss

    def nan_at_update_2(student, teacher, x, *a, **k):
        loss, terms = real_loss(student, teacher, x, *a, **k)
        if nan_at_update_2.calls >= 2:           # accum 2: calls 0, 1 = update 1; call 2 = update 2
            terms = dict(terms, loss=float('nan'))
        nan_at_update_2.calls += 1
        return loss, terms
    nan_at_update_2.calls = 0
    monkeypatch.setattr(H, 'heal_loss', nan_at_update_2)
    rc, d = _heal(w, 'VOD-E910_heal', '--p1d-ref', str(w['ref']), '--no-grad-check')
    s = _summary(d)
    assert rc == 3 and s['status'] == 'nonfinite' and s['updates_done'] == 1 and s['stops'][0]['update'] == 2
    assert any(Path(r['path']).name == 'latest.pt' for r in s['checkpoints'])     # state of update 1 kept


def test_protocol_mismatch_is_detected(world):
    w = world
    rc, d = _heal(w, 'VOD-E911_heal', '--p1d-ref', str(w['ref']), '--min-patches', '9', '--updates', '1',
                  '--reads', '1', '--weights-b', str(w['tmp'] / 'b.pth'), '--arch-b', ARCH_B, '--no-grad-check')
    s = _summary(d)
    assert rc == 0 and s['p1d_ref']['status'] == 'mismatch' and 'min_patches' in s['p1d_ref']['differences']
    srcs = s['reads'][0]
    assert srcs['G_L'] is not None and srcs['G_B'] is not None           # recomputed instead of reused
    # a selection argument that leaves the image list identical is reported, not blocking (E004 --n-images 104)
    rc, d = _heal(w, 'VOD-E912_heal', '--p1d-ref', str(w['ref']), '--probe-n-images', '12', '--updates', '1',
                  '--reads', '1', '--no-grad-check')
    s = _summary(d)
    assert rc == 0 and s['p1d_ref']['status'] == 'match' and s['p1d_ref']['selection_differences'] == ['n_images']
    rc, d = _heal(w, 'VOD-E913_heal', '--p1d-ref', str(w['ref']), '--probe-n-images', '10', '--updates', '1',
                  '--reads', '1', '--no-grad-check')
    s = _summary(d)
    assert rc == 0 and s['p1d_ref']['status'] == 'mismatch' and 'images' in s['p1d_ref']['differences']


def test_a_signal_between_the_optimiser_step_and_the_counter_is_deferred(world, monkeypatch):
    """Review fix: SIGTERM used to raise immediately, so a signal after opt.step() but before the update counter saved
    stepped weights as the previous update and --resume applied that update twice."""
    w = world
    before, before_int = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    rc, _ = _heal(w, 'VOD-E914_heal', '--p1d-ref', str(w['ref']), '--no-grad-check')
    assert rc == 0
    real = H.backend.synchronize
    calls = []

    def sync_then_signal(device):
        real(device)
        calls.append(1)
        if len(calls) == 2:                      # update 2: after opt.step(), before the counter moves
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler), handler
            handler(signal.SIGTERM, None)        # what the interpreter runs when SIGTERM arrives at this point
    monkeypatch.setattr(H.backend, 'synchronize', sync_then_signal)
    rc, d = _heal(w, 'VOD-E915_heal', '--p1d-ref', str(w['ref']), '--no-grad-check')
    s = _summary(d)
    assert rc == 130 and s['status'] == 'interrupted' and s['updates_done'] == 2, s['stops']
    assert 'SIGTERM' in s['stops'][-1]['message']
    assert [int(r['update']) for r in P.read_csv(d / 'train_log.csv')] == [1, 2]
    assert _latest(w, 'VOD-E915_heal')['meta']['update'] == 2
    assert signal.getsignal(signal.SIGTERM) == before and signal.getsignal(signal.SIGINT) == before_int   # restored
    monkeypatch.setattr(H.backend, 'synchronize', real)
    rc, d = _heal(w, 'VOD-E915_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--resume')
    assert rc == 0 and _summary(d)['updates_done'] == 4
    assert [int(r['update']) for r in P.read_csv(d / 'train_log.csv')] == [1, 2, 3, 4]
    a, b = _latest(w, 'VOD-E914_heal'), _latest(w, 'VOD-E915_heal')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])


def test_resume_after_an_interrupted_milestone_read_keeps_the_milestone_and_its_sha256(world, monkeypatch):
    """Review fix: an interruption during a milestone's closure read used to make --resume rewrite u####.pt (new
    meta, new sha256), leaving a stale sha256 row in checkpoints.csv."""
    w = world
    real = H.Healer.closure_read

    def interrupt_once(self, *a, **k):
        monkeypatch.setattr(H.Healer, 'closure_read', real)
        raise KeyboardInterrupt('during the update-2 read')
    monkeypatch.setattr(H.Healer, 'closure_read', interrupt_once)
    rc, d = _heal(w, 'VOD-E916_heal', '--p1d-ref', str(w['ref']), '--no-grad-check')
    s = _summary(d)
    assert rc == 130 and s['updates_done'] == 2 and s['reads'] == []
    rc, d = _heal(w, 'VOD-E916_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--resume')
    s = _summary(d)
    assert rc == 0 and [r['update'] for r in s['reads']] == [2, 4] and s['status'] == 'complete'
    ck = P.read_csv(d / 'checkpoints.csv')
    assert sum(Path(r['path']).name == 'u0002.pt' for r in ck) == 1
    for r in ck:
        if Path(r['path']).name != 'latest.pt':
            assert H.sha256_file(Path(r['path'])) == r['sha256'], r
    u2 = next(r for r in ck if Path(r['path']).name == 'u0002.pt')
    cl = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0002']
    assert len(cl) == 1 and cl[0]['ckpt_sha256'] == u2['sha256']
    assert list(d.glob('environment.before_resume_*.json'))           # the first invocation's record is kept
