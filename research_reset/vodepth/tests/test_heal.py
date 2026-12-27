"""CPU tests of the P1f heal runner (research_reset/vodepth/heal.py) on tiny random ViTs (dim 64, 6 blocks).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests/test_heal.py -q
No real weights, downloads, MPS or real data: synthetic cohort files, tiny hub-format .pth files and every output live
under pytest's tmp_path. PINNED_PRE_WHITEN is checked bit for bit at 2 CPU threads (OMP_NUM_THREADS=MKL_NUM_THREADS=2,
the thread count it was computed at) and to a tolerance at any other thread count.
"""
import argparse
import hashlib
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


# ------------------------------------------------------------------------------------------------------------------
# Regression pin: the F9 / T22 code paths are unchanged by the layout-D addition
# ------------------------------------------------------------------------------------------------------------------
PINNED_PRE_D = {      # computed with heal.py at HEAD 88eb2ea before layout D existed (do not regenerate)
    'F9': dict(
        label='F9|svd2|i3split', trainable=12032, loss=2.767628384107113,
        terms=dict(
            cls=0.16838811404787324, cos1=0.8466519289455308, cos2=0.8042590912244393, cos3=0.8110625783707028,
            cos4=0.8041208565323678, loss=2.767628384107113, pair=0.3975236949666553, pair_max=0.5872227042410431,
            rel1=0.30669612298883536, rel2=0.39148179546548234, rel3=0.37787483113816045, rel4=0.39175828057314704,
            tap1=0.46004419404330454, tap2=0.5872227042410431, tap3=0.5668122527674577, tap4=0.5876374240407793),
        gc=dict(pair=[3, 4], applications=[4, 6], taps=[5, 6], loss_device=0.7279182497833148,
                loss_cpu=0.7279181427981243, passed=True),
        grads={
            'apps.1.attn.proj.bias': (0.18164956436310328, 0.7409910868853999),
            'apps.1.attn.proj.lora_A': (-1.3846310124604548, 1.1719424600904302),
            'apps.1.attn.proj.lora_B': (0.06049446895063466, 0.11427070258329636),
            'apps.1.attn.qkv.bias': (-0.5752487242415552, 0.3225593418673367),
            'apps.1.attn.qkv.lora_A': (0.002220916547622215, 1.2523614558337113),
            'apps.1.attn.qkv.lora_B': (0.4617502247015022, 0.42854624377657285),
            'apps.1.ls1.gamma': (0.3914502011958455, 0.1379927902408593),
            'apps.1.ls2.gamma': (0.20391552052347842, 0.0593647512322144),
            'apps.1.mlp.fc1.bias': (-0.06743185941258673, 0.2781231163764763),
            'apps.1.mlp.fc1.lora_A': (-0.1409389983300658, 0.06739727088475639),
            'apps.1.mlp.fc1.lora_B': (0.06742819477909473, 0.6535195288785334),
            'apps.1.mlp.fc2.bias': (-0.010840954275048026, 0.610278266166019),
            'apps.1.mlp.fc2.lora_A': (6.881926870026723, 1.228509187446272),
            'apps.1.mlp.fc2.lora_B': (0.005160061878376081, 0.22803630528786),
            'apps.1.norm1.bias': (0.3715304397697887, 0.15068789881482086),
            'apps.1.norm1.weight': (0.05621417844407907, 0.062345151511896305),
            'apps.1.norm2.bias': (-0.5129159511489458, 0.10278837971954417),
            'apps.1.norm2.weight': (0.17422171830398647, 0.08315912147974075),
            'apps.2.attn.proj.bias': (0.06931308107277065, 0.29400481918712756),
            'apps.2.attn.proj.lora_A': (0.9113336148976046, 0.38240811969204624),
            'apps.2.attn.proj.lora_B': (-0.04970106270477394, 0.16766698072244443),
            'apps.2.attn.qkv.bias': (0.28595280145836643, 0.19605724601509084),
            'apps.2.attn.qkv.lora_A': (-0.18616030507153947, 0.18532207725753425),
            'apps.2.attn.qkv.lora_B': (-0.6747023044224048, 0.6413123565689018),
            'apps.2.ls1.gamma': (0.08096671932602442, 0.034933936308282836),
            'apps.2.ls2.gamma': (-0.028993861898040596, 0.053325673795625715),
            'apps.2.mlp.fc1.bias': (-0.27712710812172614, 0.13319035121210124),
            'apps.2.mlp.fc1.lora_A': (-0.09482976704217116, 0.1100417047263404),
            'apps.2.mlp.fc1.lora_B': (0.298949414508154, 0.10960136166785166),
            'apps.2.mlp.fc2.bias': (0.13915073503067898, 0.21936985117722732),
            'apps.2.mlp.fc2.lora_A': (-5.934568121697985, 0.5443562013530067),
            'apps.2.mlp.fc2.lora_B': (-0.0952157532796384, 0.07543250161283463),
            'apps.2.norm1.bias': (0.2732520636189486, 0.07363568050428264),
            'apps.2.norm1.weight': (-0.02847039434410871, 0.0395699455846361),
            'apps.2.norm2.bias': (-0.1636877808108754, 0.0586086019175623),
            'apps.2.norm2.weight': (0.10354828972628119, 0.0265984098877003),
            'apps.3.attn.proj.bias': (0.12152782194409935, 0.09229975498188835),
            'apps.3.attn.proj.lora_A': (0.01549285216072771, 0.003711707387903189),
            'apps.3.attn.proj.lora_B': (0.1444563922489579, 0.12987126570673507),
            'apps.3.attn.qkv.bias': (0.047767137763416706, 0.03795466908337575),
            'apps.3.attn.qkv.lora_A': (-0.06218050382019425, 0.016346543351056834),
            'apps.3.attn.qkv.lora_B': (0.26313184517471344, 0.5368748696427762),
            'apps.3.ls1.gamma': (0.138831429543323, 0.015656093781290577),
            'apps.3.ls2.gamma': (-0.08280537263393531, 0.016536498634065144),
            'apps.3.mlp.fc1.bias': (-0.30936781873953667, 0.03629629003119824),
            'apps.3.mlp.fc1.lora_A': (-0.004262736378730855, 0.03670563039052405),
            'apps.3.mlp.fc1.lora_B': (-0.6172336417889928, 0.1367451710675134),
            'apps.3.mlp.fc2.bias': (-0.05634748007680483, 0.07384817388532738),
            'apps.3.mlp.fc2.lora_A': (0.6420436753713478, 0.06460759274028333),
            'apps.3.mlp.fc2.lora_B': (0.042714268557320335, 0.03703164083523786),
            'apps.3.norm1.bias': (0.11455296629877595, 0.023202677123731287),
            'apps.3.norm1.weight': (0.13127141373394866, 0.01348896124856178),
            'apps.3.norm2.bias': (-0.22767302272778422, 0.01916605834199601),
            'apps.3.norm2.weight': (-0.12211621228977816, 0.011775800420543311),
            'apps.4.attn.proj.bias': (0.029905685621168715, 0.06992223986498008),
            'apps.4.attn.proj.lora_A': (-0.28689833869051423, 0.04692934836692286),
            'apps.4.attn.proj.lora_B': (0.002097291238576847, 0.040047848369301975),
            'apps.4.attn.qkv.bias': (0.08690703817915646, 0.02955663885457912),
            'apps.4.attn.qkv.lora_A': (0.022672237339616166, 0.02369053281312609),
            'apps.4.attn.qkv.lora_B': (0.12410415521865262, 0.045473780978801163),
            'apps.4.ls1.gamma': (0.0868842049813041, 0.022002865385970755),
            'apps.4.ls2.gamma': (-0.2450478309707251, 0.01212321372176094),
            'apps.4.mlp.fc1.bias': (-0.42592868902188324, 0.04083748754013424),
            'apps.4.mlp.fc1.lora_A': (0.04323073672879421, 0.036894264741469125),
            'apps.4.mlp.fc1.lora_B': (0.12399545914160331, 0.006547031305447417),
            'apps.4.mlp.fc2.bias': (-0.05805499975703461, 0.06321254890842919),
            'apps.4.mlp.fc2.lora_A': (0.47314643587417454, 0.006331996038199382),
            'apps.4.mlp.fc2.lora_B': (-0.045553078025989936, 0.13132140148524832),
            'apps.4.norm1.bias': (-0.026800109766187213, 0.015597101040123615),
            'apps.4.norm1.weight': (0.16945837446174816, 0.010754628095193692),
            'apps.4.norm2.bias': (-0.22881179078362396, 0.02413204525748383),
            'apps.4.norm2.weight': (-0.23959074642389244, 0.017169728494659454),
        }),
    'T22': dict(
        label='T4|svd2|vanilla', trainable=6016, loss=4.436196519372993,
        terms=dict(
            cls=0.24154833388509345, cos1=0.7716508826180213, cos2=0.6781221656185877, cos3=0.6773323397969128,
            cos4=0.6920627449122747, loss=4.436196519372993, pair=0.65215291304721, pair_max=0.65215291304721,
            rel1=0.45669815839342454, rel2=0.6437555535757683, rel3=0.6453352301136948, rel4=0.6158744633035981,
            tap1=0.6850472757754031, tap2=0.9656333879571806, tap3=0.968002890316782, tap4=0.9238117183913233),
        gc=dict(pair=[1, 4], applications=[2, 4], taps=[2, 3, 4], loss_device=3.724231973954711,
                loss_cpu=3.7242318127488883, passed=True),
        grads={
            'apps.1.attn.proj.bias': (0.22783961985757564, 0.6005537246206845),
            'apps.1.attn.proj.lora_A': (-0.21480864088747964, 0.14323393864830272),
            'apps.1.attn.proj.lora_B': (-0.05733202419522217, 0.05191175660128059),
            'apps.1.attn.qkv.bias': (-0.35254001153629877, 0.24656902841212142),
            'apps.1.attn.qkv.lora_A': (0.033189270415141595, 0.49467128854430925),
            'apps.1.attn.qkv.lora_B': (-0.23722819713770088, 0.2943281771331948),
            'apps.1.ls1.gamma': (0.1097020552848511, 0.05990424149829113),
            'apps.1.ls2.gamma': (-0.14731897855292647, 0.04445402130016643),
            'apps.1.mlp.fc1.bias': (-0.03588670219011192, 0.1768327781851341),
            'apps.1.mlp.fc1.lora_A': (0.05827759418409502, 0.021889084438452354),
            'apps.1.mlp.fc1.lora_B': (0.03364749768241111, 0.08466175177744642),
            'apps.1.mlp.fc2.bias': (-0.13143714940724463, 0.4456661629359977),
            'apps.1.mlp.fc2.lora_A': (-0.0234946275975792, 0.28749714331564785),
            'apps.1.mlp.fc2.lora_B': (0.06554613234129206, 0.09471262217679621),
            'apps.1.norm1.bias': (0.11515940098901978, 0.11515121918014547),
            'apps.1.norm1.weight': (0.1611828393675292, 0.03855875135556892),
            'apps.1.norm2.bias': (-0.03786899902627491, 0.055179284693543995),
            'apps.1.norm2.weight': (-0.12878229419160386, 0.03219270848522439),
            'apps.2.attn.proj.bias': (-0.0161836476641887, 0.2412681107767417),
            'apps.2.attn.proj.lora_A': (0.010187079597617228, 0.09428952153747348),
            'apps.2.attn.proj.lora_B': (0.0037267883815780044, 0.030429813045455296),
            'apps.2.attn.qkv.bias': (-0.2538059397501741, 0.11079493014728921),
            'apps.2.attn.qkv.lora_A': (0.15116779630463223, 0.18943889716961648),
            'apps.2.attn.qkv.lora_B': (-0.3540502222712011, 0.24767629652223347),
            'apps.2.ls1.gamma': (-0.274669253118878, 0.019549202829376534),
            'apps.2.ls2.gamma': (-0.15098505660883255, 0.02398097079812806),
            'apps.2.mlp.fc1.bias': (-0.5307897513713037, 0.06768061135680634),
            'apps.2.mlp.fc1.lora_A': (0.01355275821960647, 0.006585638307148104),
            'apps.2.mlp.fc1.lora_B': (-0.40052832966165475, 0.09628391354666632),
            'apps.2.mlp.fc2.bias': (0.00770154505273235, 0.17606926942859547),
            'apps.2.mlp.fc2.lora_A': (1.9083810076345047, 0.09818275169371005),
            'apps.2.mlp.fc2.lora_B': (-0.014996123378360905, 0.048764244573222676),
            'apps.2.norm1.bias': (0.24612116499696174, 0.05427781968979627),
            'apps.2.norm1.weight': (-0.1581317180981883, 0.018303081263755773),
            'apps.2.norm2.bias': (-0.0595237662068412, 0.029509965321731894),
            'apps.2.norm2.weight': (-0.1750420859684652, 0.01401026689116675),
        }),
}


@pytest.mark.parametrize('case', ['F9', 'T22'])
def test_tied_loss_gradients_and_gradient_check_are_pinned_to_the_pre_layout_d_code(case):
    """F9 (adjacent pairs) and T22 (a pair around dropped blocks: the other pair-target branch) on the float64 tiny
    model: every loss term, every trainable gradient (sum and sum of squares) and the gradient check's segment and
    losses equal the values computed with heal.py before layout D was added (PINNED_PRE_D), to float64 rounding."""
    pin = PINNED_PRE_D[case]
    base = tiny_vit()
    spec = (H.make_spec('F9', DEPTH, 2, 'aligned+split') if case == 'F9'
            else H.make_spec('T22', DEPTH, 2, 'vanilla', (2, 3)))
    student, teacher, info = H.build_models(base, spec, CPU)
    assert spec.label == pin['label'] and info['trainable'] == pin['trainable']
    loss, terms = H.heal_loss(student, teacher, image(5), pair_weight=1.0, ckpt=True)
    loss.backward()
    assert float(loss) == pytest.approx(pin['loss'], rel=1e-12)
    assert set(terms) == set(pin['terms'])
    assert all(terms[k] == pytest.approx(v, rel=1e-12, abs=1e-15) for k, v in pin['terms'].items())
    grads = {n: p.grad for n, p in student.named_parameters() if p.requires_grad}
    assert set(grads) == set(pin['grads'])
    for n, (s, q) in pin['grads'].items():
        g = grads[n].double()
        scale = math.sqrt(q)
        assert float(g.sum()) == pytest.approx(s, abs=1e-10 * max(scale, 1e-30)), n
        assert float((g ** 2).sum()) == pytest.approx(q, rel=1e-10), n
    for p in student.parameters():
        p.grad = None
    gc = H.gradient_check(student, teacher, image(6))
    want = pin['gc']
    assert gc['pair'] == want['pair'] and gc['applications'] == want['applications'] and gc['taps'] == want['taps']
    assert gc['loss_device'] == pytest.approx(want['loss_device'], rel=1e-12)
    assert gc['loss_cpu'] == pytest.approx(want['loss_cpu'], rel=1e-6) and gc['passed'] == want['passed']


# ------------------------------------------------------------------------------------------------------------------
# Layout D: depth-pruned student (VOD-PREREG Amendment 6, E007)
# ------------------------------------------------------------------------------------------------------------------
def _d_trainable_names(positions):
    names = set()
    for i in positions:
        for owner, m in (('attn', 'qkv'), ('attn', 'proj'), ('mlp', 'fc1'), ('mlp', 'fc2')):
            names |= {f'apps.{i}.{owner}.{m}.{leaf}' for leaf in ('lora_A', 'lora_B', 'bias')}
        names |= {f'apps.{i}.{nm}.{leaf}' for nm in ('norm1', 'norm2') for leaf in ('weight', 'bias')}
        names |= {f'apps.{i}.ls1.gamma', f'apps.{i}.ls2.gamma'}
    return names


def test_layout_d_spec_keeps_the_drop_order_and_refuses_bad_drops():
    spec = H.make_pruned_spec(DEPTH, H.parse_drops('3,2'), 4)
    assert spec.name == spec.label == 'S3+2' and spec.blocks == (0, 1, 4, 5) and spec.pairs == () and spec.rank == 4
    assert spec.taps == T.variant('S2+3', DEPTH).taps == T.positional_taps((0, 1, 4, 5), [1, 2, 4, 5])
    with pytest.raises(ValueError, match='repeats'):
        H.parse_drops('2,2')
    for drops, rank in (([], 4), ([0], 4), ([5], 4), ([1, 2, 3, 4], 4), ([2], 'full'), ([2], 0)):
        with pytest.raises(ValueError):
            H.make_pruned_spec(DEPTH, drops, rank)
    assert 'D' in H.LAYOUTS
    r = H.rule6(_read(3000, 0.1), False, 'D', 3000)
    assert r['decision'] == 'not applicable' and r['reason'] == H.D_RULE6 and r['closure']['point'] == 0.1
    assert H.rule6(None, True, 'D', 3000)['decision'] == 'not applicable'


def test_layout_d_starts_exactly_at_the_pruned_trunk_with_the_specified_trainable_set():
    base = tiny_vit()
    spec = H.make_pruned_spec(DEPTH, [3, 2], 4)
    student, teacher, info = H.build_pruned_models(base, spec, CPU, seed=0)
    pruned = T.TyingBuilder(base).build(T.variant('S3+2', DEPTH))
    x = image(2)
    # zero-initialised LoRA B: the student IS the pruned trunk (taps and loss bit for bit)
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(student(x), pruned(x)))
    l_s, t_s = H.heal_loss(student, teacher, x)
    l_p, t_p = H.heal_loss(pruned, teacher, x)
    assert float(l_s) == float(l_p) and t_s == t_p and float(l_s) > 0
    assert t_s['pair'] == 0.0 and t_s['pair_max'] == 0.0                    # no local term for layout D
    assert float(l_s) == pytest.approx(sum(t_s[f'tap{k}'] for k in range(1, 5)) + t_s['cls'], rel=1e-12)
    # trainable = LoRA + matrix biases + norm1/norm2 + ls1/ls2 of every kept block of B1..B4 (here B1, B4)
    assert student.adapted == (1, 2) and H.tied_positions(student) == [1, 2]
    names = {n for n, p in student.named_parameters() if p.requires_grad}
    assert names == _d_trainable_names((1, 2)) == set(info['trainable_names'])
    assert info['trainable'] == H.expected_trainable(DIM, 4 * DIM, 4, 2) == sum(
        p.numel() for p in student.parameters() if p.requires_grad)
    assert set(info['by_kind']) == {'lora', 'bias', 'norm', 'layerscale', 'base_matrix', 'boundary', 'embed'}
    assert info['pruned']['adapted_blocks'] == [1, 4] and info['pruned']['drops'] == [3, 2]
    assert info['pruned']['pruned_trunk_params'] == pruned.unique_params()
    for i, k in ((1, 1), (2, 4)):
        for m in T.MATRICES:
            lin, orig = T._linear(student.apps[i], m), T._linear(base.blocks[k], m)
            assert lin.rank == 4 and lin.scale == 1.0 and torch.count_nonzero(lin.lora_B) == 0
            assert float(lin.lora_A.abs().max()) > 0
            assert float(lin.lora_A.abs().max()) <= 1 / math.sqrt(orig.weight.shape[1])
            # the original matrix is the frozen base tensor itself (no copy); the bias is a trainable copy
            assert lin.shared_weight.data_ptr() == orig.weight.data_ptr() and not lin.shared_weight.requires_grad
            assert lin.bias.data_ptr() != orig.bias.data_ptr() and torch.equal(lin.bias, orig.bias)
        assert student.apps[i].norm1 is not base.blocks[k].norm1
    # B0, B5 (last), the embedding and the final norm are the teacher's own frozen modules
    assert student.apps[0] is teacher.apps[0] is base.blocks[0] and student.apps[3] is base.blocks[5]
    assert not any(p.requires_grad for p in teacher.parameters())
    assert not student.patch_embed.proj.weight.requires_grad and not student.norm.weight.requires_grad
    # the LoRA initialisation is seeded
    s2, _, _ = H.build_pruned_models(base, spec, CPU, seed=0)
    s3, _, _ = H.build_pruned_models(base, spec, CPU, seed=1)
    a = student.apps[1].attn.qkv.lora_A
    assert torch.equal(a, s2.apps[1].attn.qkv.lora_A) and not torch.equal(a, s3.apps[1].attn.qkv.lora_A)
    # the registered ViT-L count for D17 at r = 64 (15 adapted applications)
    assert H.expected_trainable(1024, 4096, 64, 15) == 15_959_040


def test_layout_d_training_moves_only_the_trainable_set():
    """The adapted applications alias the base's original matrices, so the frozen base, teacher and matrices must stay
    bitwise unchanged while every trainable tensor moves (LoRA A from update 2, once B is non-zero)."""
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_pruned_models(base, H.make_pruned_spec(DEPTH, [2], 2), CPU)
    frozen = {('student', n): p.detach().clone() for n, p in student.named_parameters() if not p.requires_grad}
    frozen.update({('base', n): p.detach().clone() for n, p in base.named_parameters()})
    before = {n: p.detach().clone() for n, p in student.named_parameters() if p.requires_grad}
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    losses = []
    for s in range(4):
        opt.zero_grad(set_to_none=True)
        loss, _ = H.heal_loss(student, teacher, image(s % 2, dtype=torch.float32))
        loss.backward()
        assert all(p.grad is None for p in base.parameters()) and all(p.grad is None for p in teacher.parameters())
        opt.step()
        losses.append(float(loss))
    now = {('student', n): p for n, p in student.named_parameters()}
    now.update({('base', n): p for n, p in base.named_parameters()})
    assert all(torch.equal(now[k], v) for k, v in frozen.items())
    cur = dict(student.named_parameters())
    assert all(not torch.equal(cur[n], v) for n, v in before.items())
    assert losses[-1] < losses[0]


def test_layout_d_gradient_check_spans_the_last_block_and_catches_a_wrong_gradient():
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_pruned_models(base, H.make_pruned_spec(DEPTH, [3, 2], 2), CPU)
    x = image(dtype=torch.float32)
    res = H.gradient_check(student, teacher, x)
    # apps B0, B1', B4', B5; taps (2, 2, 3, 4): segment = applications 3..4 (adapted B4, frozen last block B5)
    assert res['passed'] and res['pair'] is None and res['adapted_block'] == 4 and res['applications'] == [3, 4]
    assert res['taps'] == [3, 4] and set(res['rel_l2_by_kind']) == set(H.TRAINABLE_KINDS)
    assert max(res['rel_l2_by_kind'].values()) < 1e-6 and res['loss_cpu'] > 0
    assert all(p.grad is None for p in student.parameters())
    named = dict(student.named_parameters())
    for kind, name in (('lora', 'apps.2.attn.qkv.lora_B'), ('norm', 'apps.2.norm2.weight'),
                       ('layerscale', 'apps.2.ls1.gamma'), ('bias', 'apps.2.mlp.fc1.bias')):
        hook = named[name].register_hook(lambda g: 2.0 * g)
        try:
            bad = H.gradient_check(student, teacher, x)
        finally:
            hook.remove()
        assert not bad['passed'] and bad['rel_l2_by_kind'][kind] > H.GRAD_CHECK_TOL, (kind, bad['rel_l2_by_kind'])


def test_layout_d_heal_run_end_to_end_resume_and_closure_cli(world):
    w = world
    d_args = ('--layout', 'D', '--drops', '3,2', '--p1d-ref', str(w['ref']))
    rc, d = _heal(w, 'VOD-E920_heal', *d_args)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 4 and s['spec'] == 'S3+2'
    assert s['model']['trainable'] == H.expected_trainable(DIM, 4 * DIM, 2, 2)
    assert s['model']['pruned']['adapted_blocks'] == [1, 4] and s['model']['by_kind'].get('shared') is None
    assert s['loss']['local_term'] == H.D_LOCAL_TERM and s['loss']['pair_weight_used'] is False
    assert s['rule6']['decision'] == 'not applicable' and s['grad_check']['passed'] and s['grad_check']['pair'] is None
    assert [r['update'] for r in s['reads']] == [2, 4] and s['p1d_ref']['status'] == 'match'
    assert json.loads((d / 'config.json').read_text())['registered']['rule6'] == H.D_RULE6
    log = P.read_csv(d / 'train_log.csv')
    assert [int(r['update']) for r in log] == [1, 2, 3, 4] and all(float(r['pair']) == 0.0 for r in log)
    assert all(math.isfinite(float(r['loss'])) for r in log)
    # interrupted after 3 updates and resumed: the same final trainable state
    rc, d2 = _heal(w, 'VOD-E921_heal', *d_args, '--stop-after-updates', '3')
    assert rc == 130 and _summary(d2)['updates_done'] == 3
    rc, d2 = _heal(w, 'VOD-E921_heal', *d_args, '--resume')
    assert rc == 0 and _summary(d2)['updates_done'] == 4
    a, b = _latest(w, 'VOD-E920_heal'), _latest(w, 'VOD-E921_heal')
    assert set(a['trainable']) == _d_trainable_names((1, 2))
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    # the closure subcommand rebuilds the D student from config.json and reproduces the in-run read
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E920_heal' / 'u0002.pt')]
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0002']
    assert len(rows) == 2 and float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    rec = next((d / 'closure_reads').iterdir())
    assert json.loads((rec / 'summary.json').read_text())['rule6']['decision'] == 'not applicable'


def test_layout_d_lora_a_gradient_is_exactly_zero_before_the_first_update():
    """Review addition (documents a limit of the layout-D gradient check, heal.py docstring): with B = 0 the gradient of
    every lora_A is exactly 0 at update 0 (dL/dA = B^T (.) = 0), while lora_B, biases, norms and LayerScale get non-zero
    gradients; after one optimiser step B != 0 and lora_A trains."""
    base = tiny_vit(dtype=torch.float32)
    student, teacher, _ = H.build_pruned_models(base, H.make_pruned_spec(DEPTH, [3], 2), CPU)
    loss, _ = H.heal_loss(student, teacher, image(1, dtype=torch.float32))
    loss.backward()
    kinds = H.param_kinds(student)
    by: dict = {}
    for n, p in student.named_parameters():
        if p.requires_grad:
            leaf = n.split('.')[-1]
            key = leaf if leaf in ('lora_A', 'lora_B') else kinds[n]
            by[key] = by.get(key, 0.0) + float((p.grad.double() ** 2).sum())
    assert by['lora_A'] == 0.0 and all(by[k] > 0 for k in ('lora_B', 'bias', 'norm', 'layerscale'))
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss, _ = H.heal_loss(student, teacher, image(1, dtype=torch.float32))
    loss.backward()
    assert sum(float((p.grad ** 2).sum()) for n, p in student.named_parameters() if n.endswith('lora_A')) > 0


def test_layout_d_with_the_mps_layernorm_fix_keeps_the_trainable_set_loss_and_gradients():
    """Review addition: E007 runs on MPS with --mps-ln-fix cpu, i.e. build_pruned_models(ln_fix=True). On the CPU that
    structure must swap norm1/norm2 of every adapted application (and nothing else) for CPULayerNorm, keep the
    trainable set and count, and give the same loss and gradients as without the fix."""
    base = tiny_vit(dtype=torch.float32)
    spec = H.make_pruned_spec(DEPTH, [3, 2], 2)
    plain, teacher, info0 = H.build_pruned_models(base, spec, CPU, ln_fix=False)
    fixed, _, info1 = H.build_pruned_models(base, spec, CPU, ln_fix=True)
    assert info1['ln_fix_modules'] == 2 * len(fixed.adapted) == 4 and info0['ln_fix_modules'] == 0
    assert all(isinstance(getattr(fixed.apps[i], nm), H.CPULayerNorm) for i in fixed.adapted
               for nm in ('norm1', 'norm2'))
    assert not any(isinstance(m, H.CPULayerNorm) for i, a in enumerate(fixed.apps) if i not in fixed.adapted
                   for m in a.modules())
    assert info1['trainable'] == info0['trainable'] and info1['trainable_names'] == info0['trainable_names']
    x = image(4, dtype=torch.float32)
    l0, t0 = H.heal_loss(plain, teacher, x)
    l1, t1 = H.heal_loss(fixed, teacher, x)
    l0.backward()
    l1.backward()
    assert float(l0) == float(l1) and t0 == t1
    g0 = {n: p.grad for n, p in plain.named_parameters() if p.requires_grad}
    g1 = {n: p.grad for n, p in fixed.named_parameters() if p.requires_grad}
    assert set(g0) == set(g1) and all(torch.equal(g0[n], g1[n]) for n in g0)


# ------------------------------------------------------------------------------------------------------------------
# --whiten on (activation-whitened initialisation from train-frame statistics) and the update-0 zero-shot read
# ------------------------------------------------------------------------------------------------------------------
PINNED_PRE_WHITEN = dict(     # computed with heal.py before --whiten and the update-0 read handling existed (working
    # tree after layout D) by _heal(w, 'VOD-E930_heal', '--p1d-ref', ref) at torch.get_num_threads() == 2
    # (OMP_NUM_THREADS=MKL_NUM_THREADS=2); do not regenerate
    threads=2, spec='F9|svd2|i3split', trainable=12032,
    loss=[2.758193254470825, 2.547260880470276, 2.242732048034668, 2.574018716812134],
    grad_norm=[4.218897819519043, 4.028371334075928, 3.4905128479003906, 3.602800130844116],
    frames=['Tas_Tas0_0;Tas_Tas1_0', 'ARK_ARK0_1;Tas_Tas0_1', 'ARK_ARK1_1;Tas_Tas1_1', 'ARK_ARK1_0;ARK_ARK0_0'],
    closure={
        'healed_u0002': (0.04756426546364267, 4.454713137302736),
        'healed_u0004': (0.04751019473988836, 4.545586004579332),
        'zeroshot:F9|svd2|i3split': (0.04762934171671537, 4.34534404997176),
    },
    g={
        'healed_u0002|ARK_ARK45_0': 0.04176637219138984,
        'healed_u0002|ARK_ARK45_1': 0.04253122661598506,
        'healed_u0002|ARK_ARK49_0': 0.053998397871138276,
        'healed_u0002|ARK_ARK49_1': 0.04730109991618051,
        'healed_u0002|ARK_ARK59_0': 0.0630095067308521,
        'healed_u0002|ARK_ARK59_1': 0.04112932073483063,
        'healed_u0002|Tas_Tas10_0': 0.042921081784341494,
        'healed_u0002|Tas_Tas10_1': 0.05383055021918113,
        'healed_u0002|Tas_Tas16_0': 0.047708754275519856,
        'healed_u0002|Tas_Tas16_1': 0.05267254044799037,
        'healed_u0002|Tas_Tas2_0': 0.05258505177083284,
        'healed_u0002|Tas_Tas2_1': 0.03131728300546982,
        'healed_u0004|ARK_ARK45_0': 0.042497384105462575,
        'healed_u0004|ARK_ARK45_1': 0.042717607092688015,
        'healed_u0004|ARK_ARK49_0': 0.053601262679352786,
        'healed_u0004|ARK_ARK49_1': 0.04691519916887368,
        'healed_u0004|ARK_ARK59_0': 0.0633677533219795,
        'healed_u0004|ARK_ARK59_1': 0.041187757715685724,
        'healed_u0004|Tas_Tas10_0': 0.042526674644423314,
        'healed_u0004|Tas_Tas10_1': 0.053984384089505476,
        'healed_u0004|Tas_Tas16_0': 0.04765066135365378,
        'healed_u0004|Tas_Tas16_1': 0.052402750003475364,
        'healed_u0004|Tas_Tas2_0': 0.052423936891679075,
        'healed_u0004|Tas_Tas2_1': 0.030846965811880962,
    },
    trainable_sha256='ea873283faf1391c84af17e137265a9f18b259894be6cb65b923a70471c1491e',
    trainable_sum=1036.5918339661584, trainable_sumsq=1321.333218981363,
    meta_keys=['config_sha256', 'elapsed_s', 'projection', 'reads_done', 's_updates', 'spec_label', 'stops',
               'truncated', 'update', 'vodepth_sha256', 'weights_l_sha256'],
    summary_keys=['checkpoints', 'code_changed_on_resume', 'elapsed_s', 'error', 'exit_code', 'experiment',
                  'final_read', 'grad_check', 'healed_tap4_cos', 'init', 'layout', 'loss', 'memory_max', 'model',
                  'optimiser', 'p1d_ref', 'planned_updates', 'probe_table', 'projection', 'rank', 'reads',
                  'reads_this_invocation', 'rule6', 's0_gate_bar', 'spec', 'status', 'stops', 'time', 'traceback',
                  'train_frames', 'truncated', 'updates_done', 'vodepth_sha256', 'wall_cap_hours', 'zero_shot'],
    config_keys=['abort_before', 'abort_gb', 'accum', 'arch_b', 'arch_l', 'aug_area_max', 'aug_area_min', 'aug_flip',
                 'aug_jitter', 'boot_seed', 'ckpt_dir', 'ckpt_minutes', 'device', 'draws', 'drops', 'exp_dir',
                 'f8_untie', 'fold_salt', 'folds', 'init', 'lambdas', 'layout', 'log_every', 'loss_device', 'lr',
                 'manifest', 'max_hours', 'max_mem_gb', 'max_swap_growth_mib', 'min_disk_free_gb', 'min_free_pct',
                 'min_patches', 'min_pixels', 'mps_ln_fix', 'no_augment', 'no_grad_check', 'no_grad_ckpt', 'p1d_ref',
                 'pair_weight', 'probe_n_images', 'probe_salt', 'project_hours', 'project_updates', 'rank',
                 'read_reserve_min', 'reads', 'registered', 'resume', 'ridge_penalty', 'seed', 'tap_norm', 'tokens',
                 'updates', 'warmup', 'weights_b', 'weights_l'],
)


def _trainable_digest(state):
    h = hashlib.sha256()
    for n in sorted(state):
        h.update(n.encode())
        h.update(state[n].contiguous().numpy().tobytes())
    return (h.hexdigest(), sum(float(state[n].double().sum()) for n in state),
            sum(float((state[n].double() ** 2).sum()) for n in state))


def _same(got, want, rel):
    """Exactly equal at the pinning thread count (the CPU run is deterministic there); to `rel` otherwise (the BLAS
    reduction order follows the thread count: 1 vs 2 threads moves the per-image G by ~1e-5 relative)."""
    if torch.get_num_threads() == PINNED_PRE_WHITEN['threads']:
        return got == want
    return got == pytest.approx(want, rel=rel)


def _per(d, configs):
    return {f"{r['config']}|{r['image']}": float(r['g']) for r in P.read_csv(d / 'per_image.csv')
            if r['config'] in configs}


def test_whiten_off_run_is_pinned_to_the_pre_whiten_code(world):
    """--whiten off (the default) reproduces the run of heal.py before --whiten existed: losses, gradient norms, frame
    stream, per-image G of every read, closure, the final trainable tensors (sha256 at the pinning thread count),
    checkpoint meta keys and frames.csv roles. No statistics are collected or written; only the new option keys are
    added to config.json and summary.json."""
    w, pin = world, PINNED_PRE_WHITEN
    rc, d = _heal(w, 'VOD-E930_heal', '--p1d-ref', str(w['ref']))
    assert rc == 0
    s = _summary(d)
    assert s['spec'] == pin['spec'] and s['model']['trainable'] == pin['trainable'] and s['whiten'] == {'mode': 'off'}
    log = P.read_csv(d / 'train_log.csv')
    assert len(log) == 4 and [r['frames'] for r in log] == pin['frames']
    assert all(_same(float(r['loss']), v, 1e-5) for r, v in zip(log, pin['loss']))
    assert all(_same(float(r['grad_norm']), v, 1e-5) for r, v in zip(log, pin['grad_norm']))
    g = _per(d, ('healed_u0002', 'healed_u0004'))
    assert set(g) == set(pin['g']) and all(_same(g[k], v, 1e-4) for k, v in pin['g'].items())
    cl = {r['config']: (float(r['G']), float(r['closure'])) for r in P.read_csv(d / 'closure.csv')}
    assert set(cl) == set(pin['closure'])
    assert all(_same(cl[k][0], v[0], 1e-4) and _same(cl[k][1], v[1], 1e-4) for k, v in pin['closure'].items())
    lat = _latest(w, 'VOD-E930_heal')
    sha, tot, sq = _trainable_digest(lat['trainable'])
    if torch.get_num_threads() == pin['threads']:
        assert sha == pin['trainable_sha256']
    assert tot == pytest.approx(pin['trainable_sum'], rel=1e-5) and sq == pytest.approx(pin['trainable_sumsq'], rel=1e-5)
    assert sorted(lat['meta']) == pin['meta_keys']                      # no stats_sha256 without --whiten on
    assert {r['role'] for r in P.read_csv(d / 'frames.csv')} == {'train', 'probe'}
    assert not any(r['kind'] == 'input_stats' for r in P.read_csv(d / 'checkpoints.csv'))
    assert not (w['tmp'] / 'ckpt' / 'VOD-E930_heal' / H.STATS_FILE).exists()
    cfg = json.loads((d / 'config.json').read_text())
    assert set(cfg) - set(pin['config_keys']) == {'whiten', 'stats_images'} and cfg['whiten'] == 'off'
    assert set(pin['config_keys']) <= set(cfg) and 'whiten' not in cfg['registered']
    assert set(s) - set(pin['summary_keys']) == {'whiten', 'zero_shot_u0', 'zero_shot_ref_skipped',
                                                  'restarted_at_update_0'}
    assert set(pin['summary_keys']) <= set(s)


def test_stats_frames_are_family_balanced_train_frames_and_every_other_frame_is_refused(tmp_path):
    man = _cohort(tmp_path)
    train = P.load_frames(man, None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])
    dev = P.load_frames(man, None, P.DEV_SELECT, ['dev_select'], None, P.SALT, None, [])
    assert len(train) == 8 and len(dev) == 12 and H.STATS_SALT == 'vod1-fid120' and H.STATS_DEFAULT_IMAGES == 48
    pick = H.select_stats_frames(train, 2)
    assert [f.id for f in pick] == [f.id for f in P.balanced_subset(train, 2, 'vod1-fid120')]
    assert P.subset_counts(pick) == {'ARKitScenes': 1, 'Taskonomy': 1}
    assert [f.id for f in H.select_stats_frames(list(reversed(train)), 2)] == [f.id for f in pick]   # deterministic
    assert len(H.select_stats_frames(train, 48)) == len(H.select_stats_frames(train, -1)) == 8
    for bad in (dev, train + dev[:1]):
        with pytest.raises(ValueError, match='train frames'):
            H.select_stats_frames(bad, 2)
    f0, d0 = train[0], dev[0]
    for frame in (P.Frame(f0.id, f0.path, f0.dataset, f0.group, f0.bucket, 'final'),    # train-bucket group, wrong role
                  P.Frame(d0.id, d0.path, d0.dataset, d0.group, None, 'train'),          # 'train' role, dev bucket group
                  P.Frame(f0.id, f0.path, f0.dataset, f0.group, 85, 'train'),            # manifest bucket disagrees
                  P.Frame('x', f0.path, '', '', None, 'train')):                         # bucket not verifiable
        with pytest.raises(ValueError, match='refused 1'):
            H.select_stats_frames([frame] + train[1:], 2)
    with pytest.raises(ValueError, match='>= 1'):
        H.select_stats_frames(train, 0)


def _p1_whitened(w, frame_ids, rank=2, tokens=20):
    """The p1c / p1d '+w' construction (p1.run_p1d): tying.collect_input_stats over p1.preprocess of the frames on every
    middle block, then TyingBuilder(stats=...) with p1d's max_cached and variant(..., whiten=True)."""
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, json.loads(ARCH))
    recs = {r['id']: r for r in map(json.loads, w['man'].read_text().splitlines())}
    xs = []
    for i in frame_ids:
        with np.load(w['man'].parent / recs[i]['npz']) as z:
            xs.append(P.preprocess(np.asarray(z['rgb']), tokens)[0])
    stats = T.collect_input_stats(base, iter(xs), range(1, DEPTH - 1))
    builder = T.TyingBuilder(base, stats=stats, max_cached=max([128] + [2 * rank]))
    return base, stats, builder.build(T.variant('F9', DEPTH, rank=rank, mode='i3split', whiten=True))


def test_whiten_on_builds_the_p1_whitened_trunk_from_train_frame_statistics(world):
    """--whiten on: statistics on the train frames only (recorded ids, file, digests), and the student is exactly the
    trunk p1d builds for '+w' from the same frames: same statistics, same initial trainable tensors (u0000.pt), same
    shared matrices, and the update-0 read gives the p1 trunk's per-image G."""
    w = world
    rc, d = _heal(w, 'VOD-E932_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--reads', '0,2,4')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['spec'] == 'F9|svd2|i3split+w' and s['grad_check']['passed']
    assert all(math.isfinite(float(r['loss'])) for r in P.read_csv(d / 'train_log.csv'))
    wi = s['whiten']
    rows = P.read_csv(d / 'frames.csv')
    train_ids = {r['id'] for r in rows if r['role'] == 'train'}
    probe_groups = {(r['dataset'], r['group']) for r in rows if r['role'] == 'probe'}
    stats_rows = [r for r in rows if r['role'] == 'stats']
    assert wi['mode'] == 'on' and wi['source'] == 'computed' and wi['n_frames'] == len(train_ids) == 8
    assert [r['id'] for r in stats_rows] == wi['frame_ids'] and set(wi['frame_ids']) <= train_ids
    assert not {(r['dataset'], r['group']) for r in stats_rows} & probe_groups and wi['blocks'] == [1, 2, 3, 4]
    assert all(r['bucket'] and int(r['bucket']) <= H.TRAIN_BUCKETS[1] for r in stats_rows)
    assert wi['ids_sha256'] == hashlib.sha256('\n'.join(wi['frame_ids']).encode()).hexdigest()
    assert wi['by_family'] == {'ARKitScenes': 4, 'Taskonomy': 4} and wi['stats_images_requested'] == 48
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['whiten'] == 'on' and cfg['stats_images'] == 48 and 'whiten' in cfg['registered']
    env = json.loads((d / 'environment.json').read_text())
    assert env['whiten_stats_frames']['ids_sha256'] == wi['ids_sha256']
    assert json.loads((d / 'whiten_stats.json').read_text()) == wi           # on record from setup on
    # the statistics file: recorded once; its content digest is the one in summary.json and in every checkpoint meta
    ck = P.read_csv(d / 'checkpoints.csv')
    st = [r for r in ck if r['kind'] == 'input_stats']
    assert len(st) == 1 and st[0]['path'] == wi['file'] and st[0]['sha256'] == wi['file_sha256']
    assert H.sha256_file(Path(wi['file'])) == wi['file_sha256']
    stats, meta = H.load_stats(Path(wi['file']))
    assert H.stats_sha256(stats) == meta['stats_sha256'] == wi['stats_sha256'] and meta['frame_ids'] == wi['frame_ids']
    for r in ck:
        if r['kind'] not in ('input_stats',) and Path(r['path']).name != 'latest.pt':
            assert torch.load(r['path'], weights_only=True)['meta']['stats_sha256'] == wi['stats_sha256']
    assert _latest(w, 'VOD-E932_heal')['meta']['stats_sha256'] == wi['stats_sha256']
    # the p1 path on the same frames: same statistics, same initial trainable tensors, same zero-shot G
    base, p1_stats, trunk = _p1_whitened(w, wi['frame_ids'])
    assert all(torch.equal(stats[k][m], p1_stats[k][m]) for k in wi['blocks'] for m in T.MATRICES)
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E932_heal' / 'u0000.pt'), weights_only=True)
    p1_params = dict(trunk.named_parameters())
    assert u0['meta']['update'] == 0 and len(u0['trainable']) == 72
    assert all(torch.equal(v, p1_params[n].detach()) for n, v in u0['trainable'].items())
    plain = dict(T.TyingBuilder(base).build(T.variant('F9', DEPTH, rank=2, mode='i3split')).named_parameters())
    assert not torch.equal(plain['apps.1.attn.qkv.lora_A'], p1_params['apps.1.attn.qkv.lora_A'])   # whitening acted
    pa = H.probe_args(argparse.Namespace(**cfg))
    probe = H.select_probe(Path(cfg['manifest']), pa)
    res = H.probe_g(trunk, probe, pa, CPU)
    g0 = {r['image']: float(r['g']) for r in P.read_csv(d / 'per_image.csv') if r['config'] == 'healed_u0000'}
    assert [g0[i] for i in probe.ids] == pytest.approx([float(v) for v in res['g']], rel=1e-6, abs=1e-12)
    assert s['zero_shot_u0']['update'] == 0 and s['zero_shot'] is None    # the plain p1d row is another spec
    # heal's own functions (train frames via load_rgb, tied blocks only) build the same full trunk, shared matrices
    # included, as the p1 path (frames via np.load, every middle block)
    spec = H.make_spec('F9', DEPTH, 2, 'aligned+split', whiten=True)
    frames = H.select_stats_frames(P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, []),
                                   48)
    assert [f.id for f in frames] == wi['frame_ids']
    builder = T.TyingBuilder(base, stats=H.collect_train_stats(base, frames, 20, H.tied_blocks(spec), CPU),
                             max_cached=128)
    student, _, _ = H.build_models(base, spec, CPU, builder=builder)
    mine = dict(student.named_parameters())
    assert set(mine) == set(p1_params) and all(torch.equal(mine[n], p1_params[n]) for n in mine)
    assert len(student.shared) == 2 and all(sw.w[m] is not None for sw in student.shared for m in T.MATRICES)


def test_a_p1d_whitened_row_is_not_reported_as_the_zero_shot_of_a_train_statistics_run(world):
    """p1d's '+w' rows use statistics of its own (dev_select) probe images, so heal --whiten on must not report that
    row as its zero-shot read. Also covers --updates 0: one zero-shot read, no gradient check, rule 6 not applicable,
    no S0 bar."""
    w = world
    argv = ['p1', 'p1d', '--manifest', str(w['man']), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(w['tmp'] / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(w['tmp'] / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--folds', '3',
            '--draws', '200', '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--experiments-root',
            str(w['exp']), '--exp-id', 'VOD-E933', '--whiten', 'on', '--stats-images', '-1']
    assert P.main(len(argv), *argv) == 0
    ref_w = next(w['exp'].glob('VOD-E933_*'))
    ref_rows = P.read_csv(ref_w / 'per_image.csv')
    assert any(r['config'] == 'F9|svd2|i3split+w' for r in ref_rows)
    rc, d = _heal(w, 'VOD-E934_heal', '--p1d-ref', str(ref_w), '--whiten', 'on', '--updates', '0', '--reads', '0')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 0 and s['p1d_ref']['status'] == 'match'
    assert 'dev_select' in s['zero_shot_ref_skipped'] and s['zero_shot'] is None
    assert [r['config'] for r in P.read_csv(d / 'closure.csv')] == ['healed_u0000']   # no 'zeroshot:' row
    assert [r['update'] for r in s['reads']] == [0] and s['final_read']['update'] == 0
    assert s['rule6']['decision'] == 'not applicable' and s['rule6']['reason'] == H.ZERO_SHOT_RULE6
    assert s['s0_gate_bar'] is None and s['healed_tap4_cos'] is None and s['grad_check']['passed'] is None
    assert P.read_csv(d / 'train_log.csv') == []
    g0 = {r['image']: float(r['g']) for r in P.read_csv(d / 'per_image.csv') if r['config'] == 'healed_u0000'}
    gw = {r['image']: float(r['g']) for r in ref_rows if r['config'] == 'F9|svd2|i3split+w'}
    assert set(g0) == set(gw) and g0 != pytest.approx(gw, rel=1e-6)       # other statistics, another trunk
    assert H.rule6(_read(0, 0.9), False, 'F9', 0)['decision'] == 'not applicable'


def test_whiten_resume_and_closure_use_the_recorded_statistics(world, monkeypatch):
    """--resume and the closure subcommand reload input_stats.pt instead of recomputing; the interrupted and resumed
    run ends with the uninterrupted run's tensors. A changed --whiten / --stats-images is refused on resume, a
    checkpoint built with other statistics is refused, and without the file the closure recomputes the same digest."""
    w = world
    wargs = ('--p1d-ref', str(w['ref']), '--whiten', 'on', '--no-grad-check')
    rc, d = _heal(w, 'VOD-E935_heal', *wargs)
    assert rc == 0
    rc, d2 = _heal(w, 'VOD-E936_heal', *wargs, '--stop-after-updates', '3')
    assert rc == 130 and _summary(d2)['updates_done'] == 3
    with pytest.raises(SystemExit, match=r"different configuration: \['whiten'\]"):
        _heal(w, 'VOD-E936_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--resume')
    with pytest.raises(SystemExit, match=r"different configuration: \['stats_images'\]"):
        _heal(w, 'VOD-E936_heal', *wargs, '--stats-images', '4', '--resume')
    real = H.collect_train_stats
    monkeypatch.setattr(H, 'collect_train_stats', lambda *a, **k: 1 / 0)      # reloaded, never recomputed
    rc, d2 = _heal(w, 'VOD-E936_heal', *wargs, '--resume')
    s, s2 = _summary(d), _summary(d2)
    assert rc == 0 and s2['updates_done'] == 4 and s2['whiten']['source'].startswith('loaded')
    assert s2['whiten']['stats_sha256'] == s['whiten']['stats_sha256'] and s2['whiten']['file'] == \
        str(w['tmp'] / 'ckpt' / 'VOD-E936_heal' / H.STATS_FILE)
    a, b = _latest(w, 'VOD-E935_heal'), _latest(w, 'VOD-E936_heal')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    assert sum(r['kind'] == 'input_stats' for r in P.read_csv(d2 / 'checkpoints.csv')) == 1
    # the closure subcommand rebuilds the whitened student from the recorded statistics and reproduces the read
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E935_heal' / 'u0002.pt')]
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0002']
    assert len(rows) == 2 and float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    # without the recorded file the closure recomputes the statistics (same digest; nothing written to the run)
    monkeypatch.setattr(H, 'collect_train_stats', real)
    Path(s['whiten']['file']).rename(Path(s['whiten']['file'] + '.moved'))
    n_ck = len(P.read_csv(d / 'checkpoints.csv'))
    argv[-1] = str(w['tmp'] / 'ckpt' / 'VOD-E935_heal' / 'u0004.pt')
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0004']
    assert len(rows) == 2 and float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    assert len(P.read_csv(d / 'checkpoints.csv')) == n_ck and not Path(s['whiten']['file']).exists()
    # a checkpoint built with other (or no) statistics is refused
    h = H.Healer(H.build_parser().parse_args(['run', '--exp-dir', str(w['tmp'] / 'x'), '--manifest', 'm']),
                 w['tmp'] / 'x')
    h.check_stats_meta({}, 'plain.pt')                                    # plain run, plain checkpoint
    with pytest.raises(ValueError, match='whitening statistics'):
        h.check_stats_meta({'stats_sha256': 'a' * 64}, 'whitened.pt')
    h.whiten_info = dict(stats_sha256='a' * 64)
    h.check_stats_meta({'stats_sha256': 'a' * 64}, 'same.pt')
    for meta in ({}, {'stats_sha256': 'b' * 64}):
        with pytest.raises(ValueError, match='whitening statistics'):
            h.check_stats_meta(meta, 'other.pt')


def test_a_run_recorded_before_the_whiten_options_resumes_unchanged(world):
    """VOD-E005's config.json predates --whiten / --stats-images: its resume must see them as the defaults it ran with,
    and must refuse to continue it as a whitened run."""
    w = world
    rc, d = _heal(w, 'VOD-E937_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--stop-after-updates', '2')
    assert rc == 130
    cfg = json.loads((d / 'config.json').read_text())
    del cfg['whiten'], cfg['stats_images']
    (d / 'config.json').write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match=r"different configuration: \['whiten'\]"):
        _heal(w, 'VOD-E937_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--resume', '--whiten', 'on')
    rc, d = _heal(w, 'VOD-E937_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--resume')
    assert rc == 0 and _summary(d)['updates_done'] == 4 and _summary(d)['whiten'] == {'mode': 'off'}


def test_update_0_read_is_the_zero_shot_before_any_optimiser_step(world, monkeypatch):
    """0 in --reads: the read runs before any optimiser step (no AdamW state, no logged update), u0000.pt is the initial
    state, the per-image G equals the p1d zero-shot row of the same spec (p1d's own entry point), and later reads and the
    final tensors equal the pinned run without that read. Interrupted during that read, --resume restarts at update 0."""
    w, pin = world, PINNED_PRE_WHITEN
    seen = []
    real = H.Healer.closure_read

    def spy(self, update, *a, **k):
        seen.append((update, len(self.opt.state), len(P.read_csv(self.out / 'train_log.csv'))))
        return real(self, update, *a, **k)
    monkeypatch.setattr(H.Healer, 'closure_read', spy)
    rc, d = _heal(w, 'VOD-E938_heal', '--p1d-ref', str(w['ref']), '--reads', '0,2,4')
    monkeypatch.setattr(H.Healer, 'closure_read', real)
    s = _summary(d)
    assert rc == 0 and [r['update'] for r in s['reads']] == [0, 2, 4] and s['zero_shot_u0']['update'] == 0
    assert [u for u, _, _ in seen] == [0, 2, 4] and seen[0] == (0, 0, 0) and seen[1][1] > 0 and seen[1][2] == 2
    assert s['rule6']['decision'] in ('pass', 'fail', H.NOT_DECIDED) and s['final_read']['update'] == 4
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, json.loads(ARCH))
    student, _, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E938_heal' / 'u0000.pt'), weights_only=True)
    init = {n: p.detach() for n, p in student.named_parameters() if p.requires_grad}
    assert u0['meta']['update'] == 0 and set(u0['trainable']) == set(init)
    assert all(torch.equal(u0['trainable'][n], v) for n, v in init.items())
    ref = {r['image']: float(r['g']) for r in P.read_csv(w['ref'] / 'per_image.csv') if r['config'] == pin['spec']}
    g0 = {r['image']: float(r['g']) for r in P.read_csv(d / 'per_image.csv') if r['config'] == 'healed_u0000'}
    assert set(g0) == set(ref) and all(g0[i] == pytest.approx(v, rel=1e-6, abs=1e-12) for i, v in ref.items())
    cl = {r['config']: float(r['G']) for r in P.read_csv(d / 'closure.csv')}
    assert cl['healed_u0000'] == pytest.approx(cl[f'zeroshot:{pin["spec"]}'], rel=1e-6)
    g = _per(d, ('healed_u0002', 'healed_u0004'))
    assert set(g) == set(pin['g']) and all(_same(g[k], v, 1e-4) for k, v in pin['g'].items())
    if torch.get_num_threads() == pin['threads']:
        assert _trainable_digest(_latest(w, 'VOD-E938_heal')['trainable'])[0] == pin['trainable_sha256']

    # interrupted during the update-0 read (no latest.pt, no logged update): --resume restarts at update 0
    def interrupt_once(self, *a, **k):
        monkeypatch.setattr(H.Healer, 'closure_read', real)
        raise KeyboardInterrupt('during the update-0 read')
    monkeypatch.setattr(H.Healer, 'closure_read', interrupt_once)
    rc, d2 = _heal(w, 'VOD-E939_heal', '--p1d-ref', str(w['ref']), '--reads', '0,2,4')
    s2 = _summary(d2)
    assert rc == 130 and s2['updates_done'] == 0 and s2['reads'] == []
    rc, d2 = _heal(w, 'VOD-E939_heal', '--p1d-ref', str(w['ref']), '--reads', '0,2,4', '--resume')
    s2 = _summary(d2)
    assert rc == 0 and [r['update'] for r in s2['reads']] == [0, 2, 4] and s2['restarted_at_update_0']
    assert sum(Path(r['path']).name == 'u0000.pt' for r in P.read_csv(d2 / 'checkpoints.csv')) == 1
    a, b = _latest(w, 'VOD-E938_heal'), _latest(w, 'VOD-E939_heal')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    # negative reads and a whitened layout D are refused (recorded as failed runs)
    rc, d3 = _heal(w, 'VOD-E940_heal', '--reads=-1,2')
    assert rc == 1 and _summary(d3)['status'] == 'failed' and '>= 0' in _summary(d3)['error']
    rc, d4 = _heal(w, 'VOD-E941_heal', '--layout', 'D', '--drops', '3', '--whiten', 'on')
    assert rc == 1 and 'layout D has no tied pair' in _summary(d4)['error']


def test_a_run_truncated_before_update_1_does_not_judge_rule_6_on_its_zero_shot_read(world):
    """Review regression: with 0 in --reads, a run whose wall cap ends it before update 1 used to take its update-0
    (zero-shot) read as the truncated final read: rule 6 recorded the unhealed student's closure as the 'truncated at
    update 0' read, and healed_tap4_cos / the S0 bar were derived from the zero-shot tap-4 cosine. Without a healed
    trunk there is no final read, as for a run without the update-0 read; the zero-shot read stays in zero_shot_u0."""
    w = world
    rc, d = _heal(w, 'VOD-E942_heal', '--p1d-ref', str(w['ref']), '--reads', '0,2,4', '--max-hours', '0.0001',
                  '--read-reserve-min', '0')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'truncated' and s['truncated'] and s['updates_done'] == 0
    assert [r['update'] for r in s['reads']] == [0] and s['zero_shot_u0']['update'] == 0
    assert s['final_read'] is None and s['rule6']['decision'] == H.NOT_DECIDED and 'update' not in s['rule6']
    assert s['healed_tap4_cos'] is None and s['s0_gate_bar'] is None


def test_a_run_truncated_at_a_read_milestone_still_judges_that_read(world, monkeypatch):
    """Unchanged by the review fix above: truncated by the wall cap right after the update-2 milestone read, the run's
    final read is that update-2 read (rule 6 and the S0 bar use it), not the update-0 zero-shot read."""
    w = world
    real = H.Healer.elapsed
    monkeypatch.setattr(H.Healer, 'elapsed', lambda self: real(self) + (1e9 if self.state['update'] >= 2 else 0.0))
    rc, d = _heal(w, 'VOD-E943_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--reads', '0,2,4')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'truncated' and s['updates_done'] == 2
    assert [r['update'] for r in s['reads']] == [0, 2] and s['final_read']['update'] == 2
    assert s['rule6']['decision'] == H.NOT_DECIDED and s['rule6']['update'] == 2
    assert 'truncated at update 2 of 4' in s['rule6']['reason']
    assert s['healed_tap4_cos'] == s['final_read']['cos4'] and s['s0_gate_bar']['from_update'] == 2


def test_a_restart_at_update_0_keeps_the_earlier_stop_records_and_wall_time(world, monkeypatch):
    """Review regression: the --resume restart at update 0 (no latest.pt, no logged update) used to drop the stop
    records and the wall time of the interrupted invocation, which a checkpoint carries on an ordinary resume."""
    w = world
    real = H.Healer.closure_read

    def interrupt_once(self, *a, **k):
        monkeypatch.setattr(H.Healer, 'closure_read', real)
        raise KeyboardInterrupt('during the update-0 read')
    monkeypatch.setattr(H.Healer, 'closure_read', interrupt_once)
    rc, d = _heal(w, 'VOD-E944_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--reads', '0,2,4')
    s1 = _summary(d)
    assert rc == 130 and s1['updates_done'] == 0 and [x['kind'] for x in s1['stops']] == ['interrupted']
    rc, d = _heal(w, 'VOD-E944_heal', '--p1d-ref', str(w['ref']), '--no-grad-check', '--reads', '0,2,4', '--resume')
    s2 = _summary(d)
    assert rc == 0 and s2['status'] == 'complete' and len(s2['restarted_at_update_0']) == 1
    assert s2['stops'] == s1['stops'] and s2['elapsed_s'] > s1['elapsed_s']
    assert _latest(w, 'VOD-E944_heal')['meta']['stops'] == s1['stops']


# ------------------------------------------------------------------------------------------------------------------
# --tie-metric {meanC, ps, psc}, --ps-eps and --rank-map (heal.py docstring "Tie metric and per-matrix rank maps")
# ------------------------------------------------------------------------------------------------------------------
RANK_MAP_DOC = {'default_rank': 2, 'pairs': {'1-2': {'qkv': 3, 'proj': 'untie'}, '3-4': {'fc1': 0}}, 'note': 'test'}


def _rank_map_file(w, doc=RANK_MAP_DOC, name='rank_map.json'):
    p = w['tmp'] / name
    p.write_text(json.dumps(doc))
    return p


def test_default_tie_options_leave_the_config_identity_unchanged(tmp_path):
    """Passing the defaults explicitly (--tie-metric meanC --ps-eps 1e-4) gives exactly the config (and so the
    config_sha256 and resume identity) of a run that does not mention them, i.e. of the code before they existed."""
    base = ['run', '--exp-dir', str(tmp_path / 'x'), '--manifest', 'm']
    a = H.core_config(H.build_parser().parse_args(base))
    b = H.core_config(H.build_parser().parse_args(base + ['--tie-metric', 'meanC', '--ps-eps', '1e-4']))
    assert a == b and not set(H.TIE_DEFAULTS) & set(a)
    c = H.core_config(H.build_parser().parse_args(base + ['--whiten', 'on', '--tie-metric', 'ps']))
    assert c['tie_metric'] == 'ps' and c['ps_eps'] == 1e-4 and c['rank_map'] is None and 'rank_map_sha256' not in c


def test_ps_heal_run_with_a_rank_map_records_its_knobs_and_resumes_only_with_them(world):
    """--whiten on --tie-metric ps --rank-map: the student is tying's PS construction with per-matrix ranks (an untied
    proj, a rank-0 fc1, a rank-3 qkv) on the recorded train-frame statistics (u0000.pt equals a direct build); label,
    config (tie options + rank-map file sha256), summary['model']['tie'] (metric, ridge, map, exact parameter
    accounting, per-matrix J) and the trainable count record it; --resume refuses another metric or an edited map."""
    w = world
    rm = _rank_map_file(w)
    args = ('--p1d-ref', str(w['ref']), '--whiten', 'on', '--tie-metric', 'ps', '--rank-map', str(rm),
            '--reads', '0,2,4')
    rc, d = _heal(w, 'VOD-E950_heal', *args, '--stop-after-updates', '3')
    assert rc == 130 and _summary(d)['updates_done'] == 3
    with pytest.raises(SystemExit, match=r"different configuration: \['tie_metric'\]"):
        _heal(w, 'VOD-E950_heal', *[a if a != 'ps' else 'psc' for a in args], '--resume')
    rm.write_text(json.dumps(dict(RANK_MAP_DOC, pairs={'1-2': {'qkv': 4}})))
    with pytest.raises(SystemExit, match=r"different configuration: \['rank_map_sha256'\]"):
        _heal(w, 'VOD-E950_heal', *args, '--resume')
    _rank_map_file(w)
    rc, d = _heal(w, 'VOD-E950_heal', *args, '--resume')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 4
    entries = T.parse_rank_map(RANK_MAP_DOC)[1]
    label = f'F9|svd2|i3split+w+ps@0.0001|rm{T.rank_map_digest(entries)[:10]}'
    assert s['spec'] == label and _latest(w, 'VOD-E950_heal')['meta']['spec_label'] == label
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['tie_metric'] == 'ps' and cfg['ps_eps'] == 1e-4 and cfg['rank_map'] == str(rm)
    assert cfg['rank_map_sha256'] == H.sha256_file(rm) and 'tie' in cfg['registered']
    tie = s['model']['tie']
    assert tie['metric'] == 'ps' and tie['ps_eps'] == 1e-4 and not tie['bias_refit']
    assert tie['rank_map']['file_sha256'] == H.sha256_file(rm) and tie['rank_map']['digest'] == T.rank_map_digest(entries)
    assert tie['rank_map']['n_untied'] == 1 and tie['rank_map']['default_rank'] == 2
    assert tie['planned_unique_params'] == tie['student_unique_params'] == s['model']['student_unique_params']
    rows = tie['per_matrix']
    assert [(r['pair'], r['matrix'], r['rank']) for r in rows] == \
        [('1-2', 'qkv', 3), ('1-2', 'fc1', 2), ('1-2', 'fc2', 2), ('3-4', 'qkv', 2), ('3-4', 'proj', 2),
         ('3-4', 'fc1', 0), ('3-4', 'fc2', 2)]
    assert all(r['metric'] == 'ps' and math.isfinite(r['J']) and 0 <= r['J'] <= r['J_total'] for r in rows)
    spec = H.make_spec('F9', DEPTH, 2, 'aligned+split', whiten=True, tie_metric='ps', rank_map=entries)
    assert s['model']['trainable'] == H.expected_trainable_spec(spec, DIM, 4 * DIM) != H.expected_trainable(
        DIM, 4 * DIM, 2, 4)
    assert s['model']['by_kind']['untied'] == 2 * DIM * DIM
    # u0000.pt is exactly tying's PS build from the recorded statistics
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, json.loads(ARCH))
    stats, _ = H.load_stats(Path(s['whiten']['file']))
    student, _, _ = H.build_models(base, spec, CPU, builder=T.TyingBuilder(base, stats=stats, max_cached=128))
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E950_heal' / 'u0000.pt'), weights_only=True)['trainable']
    init = {n: p.detach() for n, p in student.named_parameters() if p.requires_grad}
    assert set(u0) == set(init) and all(torch.equal(u0[n], v) for n, v in init.items())
    assert 'apps.1.attn.proj.lora_A' not in u0 and u0['apps.1.attn.qkv.lora_A'].shape[0] == 3
    assert 'apps.3.mlp.fc1.lora_A' not in u0 and 'apps.1.attn.proj.bias' in u0


def test_psc_heal_run_collects_input_means_and_the_closure_reloads_them(world):
    """--tie-metric psc: input_stats.pt is format v2 (statistics bit-identical to a meanC run's, plus means and token
    counts), means_sha256 is in summary['whiten'] and every checkpoint meta, the private biases are refit (they differ
    from ps's), and the closure subcommand rebuilds the same student from the recorded file."""
    w = world
    rc, d = _heal(w, 'VOD-E951_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--tie-metric', 'psc',
                  '--updates', '2', '--reads', '0,2', '--no-grad-check')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['spec'] == 'F9|svd2|i3split+w+psc@0.0001'
    wi = s['whiten']
    got = H.load_stats_moments(Path(wi['file']))
    assert got['format'] == H.STATS_FORMAT_V2 == wi['stats_format'] and got['means'] is not None
    assert H.means_sha256(got['means']) == wi['means_sha256'] == got['meta']['means_sha256']
    assert set(got['means']) == set(wi['blocks']) and wi['tokens_per_block']['1'] == 8 * 21     # 8 frames x 21 tokens
    stats, meta = H.load_stats(Path(wi['file']))                 # the v1 reader interface still works on v2
    assert H.stats_sha256(stats) == wi['stats_sha256']
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, json.loads(ARCH))
    frames = H.select_stats_frames(P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, []),
                                   48)
    assert H.stats_sha256(H.collect_train_stats(base, frames, 20, wi['blocks'], CPU)) == wi['stats_sha256']
    for r in P.read_csv(d / 'checkpoints.csv'):
        if r['kind'] != 'input_stats':
            assert torch.load(r['path'], weights_only=True)['meta']['means_sha256'] == wi['means_sha256']
    assert s['model']['tie']['bias_refit'] and {r['metric'] for r in s['model']['tie']['per_matrix']} == {'psc'}
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E951_heal' / 'u0000.pt'), weights_only=True)['trainable']
    spec = H.make_spec('F9', DEPTH, 2, 'aligned+split', whiten=True, tie_metric='ps')
    ps, _, _ = H.build_models(base, spec, CPU, builder=T.TyingBuilder(base, stats=stats, max_cached=128))
    ps_init = {n: p.detach() for n, p in ps.named_parameters() if p.requires_grad}
    assert set(u0) == set(ps_init) and not torch.equal(u0['apps.1.attn.qkv.bias'], ps_init['apps.1.attn.qkv.bias'])
    # closure rebuilds the psc student from the recorded statistics and means and reproduces the read
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E951_heal' / 'u0002.pt')]
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0002']
    assert len(rows) == 2 and float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    h = H.Healer(H.build_parser().parse_args(['run', '--exp-dir', str(w['tmp'] / 'x'), '--manifest', 'm']),
                 w['tmp'] / 'x')
    h.whiten_info = dict(stats_sha256=wi['stats_sha256'], means_sha256=wi['means_sha256'])
    with pytest.raises(ValueError, match='input means'):
        h.check_stats_meta({'stats_sha256': wi['stats_sha256']}, 'ps.pt')    # a ps checkpoint on psc statistics


def test_psc_refuses_a_recorded_statistics_file_without_means(world):
    """A v1 statistics file (no means; what meanC / ps runs and every run before psc wrote) still loads for meanC / ps
    but makes psc fail with a clear error instead of silently building something else."""
    w = world
    rc, d = _heal(w, 'VOD-E952_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--no-grad-check',
                  '--stop-after-updates', '1')
    assert rc == 130
    wi = _summary(d)['whiten']
    got = H.load_stats_moments(Path(wi['file']))
    assert got['format'] == H.STATS_FORMAT and got['means'] is None and 'means_sha256' not in wi
    assert 'stats_format' not in wi and 'means_sha256' not in _latest(w, 'VOD-E952_heal')['meta']   # meanC unchanged
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, json.loads(ARCH))
    stats, _ = H.load_stats(Path(wi['file']))
    T.TyingBuilder(base, stats=stats).build(H.make_spec('F9', DEPTH, 2, 'aligned+split', whiten=True,
                                                        tie_metric='ps'))
    cfg = json.loads((d / 'config.json').read_text())          # the same run continued as psc on its v1 file
    cfg.update(tie_metric='psc', ps_eps=1e-4, rank_map=None)
    (d / 'config.json').write_text(json.dumps(cfg))
    rc, d = _heal(w, 'VOD-E952_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--no-grad-check',
                  '--tie-metric', 'psc', '--resume')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed'
    assert 'needs per-block input means' in s['error'] and H.STATS_FORMAT in s['error']


@pytest.mark.parametrize('extra, msg', [
    (('--tie-metric', 'ps'), 'pass --whiten on'),
    (('--whiten', 'on', '--tie-metric', 'psc', '--init', 'aligned'), 'aligned+split'),
    (('--ps-eps', '1e-3'), '--tie-metric ps / psc only'),
    (('--whiten', 'on', '--tie-metric', 'ps', '--ps-eps', '0'), '--ps-eps must be'),
    (('--layout', 'D', '--drops', '3', '--tie-metric', 'ps', '--whiten', 'on'), 'layout D has no tied pair'),
    (('--layout', 'D', '--drops', '3', '--rank-map', 'MAP'), 'layout D has no tied pair'),
    (('--rank', '3', '--rank-map', 'MAP'), 'differs from the rank map default_rank 2'),
    (('--rank-map', 'BIG'), 'outside 0..16'),
    (('--rank-map', 'BADPAIR'), 'not tied pairs'),
])
def test_tie_options_are_refused_where_they_are_undefined(world, extra, msg):
    w = world
    maps = dict(MAP=_rank_map_file(w), BIG=_rank_map_file(w, {'pairs': {'3-4': {'proj': 17}}}, 'big.json'),
                BADPAIR=_rank_map_file(w, {'pairs': {'2-3': {'proj': 1}}}, 'bad.json'))
    extra = [str(maps.get(a, a)) for a in extra]
    rc, d = _heal(w, 'VOD-E953_heal', *extra)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s['error']


PINNED_PRE_PS = dict(       # computed with tying.py / heal.py before --tie-metric / --rank-map existed (the live-tree
    # files of 2026-12-25, equal to the code at this file's previous revision) by _heal(w, 'VOD-E960_heal', '--p1d-ref',
    # ref, '--whiten', 'on', '--reads', '0,2,4') at torch.get_num_threads() == 2; do not regenerate
    threads=2, spec='F9|svd2|i3split+w', trainable=12032,
    loss=[0.2947271317243576, 0.4089546650648117, 0.32171232253313065, 0.5986019819974899],
    grad_norm=[1.2466639280319214, 1.384435772895813, 1.3545341491699219, 2.269991874694824],
    frames=['Tas_Tas0_0;Tas_Tas1_0', 'ARK_ARK0_1;Tas_Tas0_1', 'ARK_ARK1_1;Tas_Tas1_1', 'ARK_ARK1_0;ARK_ARK0_0'],
    closure={'healed_u0000': (0.046704736548489854, 5.899263008356614),
             'healed_u0002': (0.046695071337289874, 5.915506649898513),
             'healed_u0004': (0.046727105232195205, 5.8616695329161)},
    trainable_sha256='002bc80f81d3d7df193f841c80b14ab6b6d145646675cf718b496a2e17e7059c',
    trainable_sum=1024.194054741456, trainable_sumsq=1351.5138441289482,
    u0_sha256='3d79a2a64da40fe264264a34e328a07dfe14cd4d013ed2aa822e27830a84ee8f',
    stats_sha256='98a5d84ec552c0fa29ccbb3dc02cd43e8fba3802a6b2834a57a78f70657863dc',
    stats_file_keys=['format', 'meta', 'stats'],
    stats_meta_keys=['blocks', 'device', 'frame_ids', 'salt', 'stats_sha256', 'time', 'tokens', 'weights_l_sha256'],
    whiten_keys=['blocks', 'by_family', 'device', 'file', 'file_bytes', 'file_sha256', 'frame_ids', 'frames_rule',
                 'ids_sha256', 'matrices', 'mode', 'n_frames', 'preprocessing', 'seconds', 'source', 'statistic',
                 'stats_images_requested', 'stats_sha256'],
    # tying level: TyingBuilder(tiny_vit(), stats of image(0), image(1) on blocks 1-4, float64).build(F9 r3 <mode>+w):
    # label, unique_params, sha256 over (name, bytes) of every parameter, and (sum, sum of squares) of all parameters
    tying={'i3split': ('F9|svd3|i3split+w', 253696, '776731eb312945f574ebcb107792755d9f0f7e99166134d000329de3b75016aa',
                       1657.3357993596665, 3776.4879371977936),
           'split': ('F9|svd3|split+w', 253696, '6b803e69f2e3b5ca44092f94bf4ab66f3d89279f7b8d15a84911d944438fa1e0',
                     1715.1233191121728, 3711.07526828106),
           'vanilla': ('F9|svd3|vanilla+w', 253696, 'b21f9a9cc6302bbb3bee5d3352b3c29ce438eafedc8671fdc9256eea08edf8b2',
                       1682.3211664748064, 3500.3430048990826)},
)


def test_whiten_on_meanc_run_is_pinned_to_the_pre_ps_code(world):
    """The default tie metric (meanC) with --whiten on reproduces heal.py / tying.py before --tie-metric and --rank-map
    existed: losses, gradient norms, frame stream, closure of every read, the initial and final trainable tensors, the
    statistics digest, the v1 statistics file layout, checkpoint meta keys, config and summary keys (beyond the
    PINNED_PRE_WHITEN additions) and summary['whiten'] keys; and tying's whitened builds bit for bit (sha256 at the
    pinning thread count, sums to 1e-9 otherwise)."""
    w, pin, old = world, PINNED_PRE_PS, PINNED_PRE_WHITEN
    exact = torch.get_num_threads() == pin['threads']
    rc, d = _heal(w, 'VOD-E960_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--reads', '0,2,4')
    s = _summary(d)
    assert rc == 0 and s['spec'] == pin['spec'] and s['model']['trainable'] == pin['trainable']
    log = P.read_csv(d / 'train_log.csv')
    assert [r['frames'] for r in log] == pin['frames']
    assert all(_same(float(r['loss']), v, 1e-5) for r, v in zip(log, pin['loss']))
    assert all(_same(float(r['grad_norm']), v, 1e-5) for r, v in zip(log, pin['grad_norm']))
    cl = {r['config']: (float(r['G']), float(r['closure'])) for r in P.read_csv(d / 'closure.csv')}
    assert set(cl) == set(pin['closure'])
    assert all(_same(cl[k][0], v[0], 1e-4) and _same(cl[k][1], v[1], 1e-4) for k, v in pin['closure'].items())
    lat = _latest(w, 'VOD-E960_heal')
    sha, tot, sq = _trainable_digest(lat['trainable'])
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E960_heal' / 'u0000.pt'), weights_only=True)['trainable']
    if exact:
        assert sha == pin['trainable_sha256'] and _trainable_digest(u0)[0] == pin['u0_sha256']
    assert tot == pytest.approx(pin['trainable_sum'], rel=1e-5) and sq == pytest.approx(pin['trainable_sumsq'], rel=1e-5)
    assert s['whiten']['stats_sha256'] == pin['stats_sha256'] and sorted(s['whiten']) == pin['whiten_keys']
    obj = torch.load(s['whiten']['file'], weights_only=True)
    assert obj['format'] == H.STATS_FORMAT and sorted(obj) == pin['stats_file_keys']
    assert sorted(obj['meta']) == pin['stats_meta_keys']
    assert sorted(lat['meta']) == sorted(old['meta_keys'] + ['stats_sha256'])
    cfg = json.loads((d / 'config.json').read_text())
    assert set(cfg) - set(old['config_keys']) == {'whiten', 'stats_images'}
    assert set(s) - set(old['summary_keys']) == {'whiten', 'zero_shot_u0', 'zero_shot_ref_skipped',
                                                 'restarted_at_update_0'}
    assert s['model']['tie']['metric'] == 'meanC' and s['model']['tie']['rank_map'] is None
    assert s['model']['tie']['planned_unique_params'] == s['model']['student_unique_params']
    base = tiny_vit()
    stats = T.collect_input_stats(base, [image(0), image(1)], [1, 2, 3, 4], acc_dtype=torch.float64)
    for mode, (label, n, digest, psum, psq) in pin['tying'].items():
        tr = T.TyingBuilder(base, stats=stats).build(T.variant('F9', DEPTH, rank=3, mode=mode, whiten=True))
        h = hashlib.sha256()
        for name, p in tr.named_parameters():
            h.update(name.encode())
            h.update(p.detach().contiguous().numpy().tobytes())
        assert tr.spec.label == label and tr.unique_params() == n
        assert sum(float(p.detach().sum()) for p in tr.parameters()) == pytest.approx(psum, rel=1e-9)
        assert sum(float((p.detach() ** 2).sum()) for p in tr.parameters()) == pytest.approx(psq, rel=1e-9)
        if exact:
            assert h.hexdigest() == digest, mode


def _core_config_sha256(cfg: dict) -> str:
    """sha256 of the core configuration recorded in config.json (core_config = config.json without 'resume' and
    'registered'), as Healer.save records it in every checkpoint meta."""
    core = {k: v for k, v in cfg.items() if k not in ('resume', 'registered')}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


def test_rank_map_checkpoints_keep_the_config_identity_the_run_was_built_with(world, monkeypatch):
    """Review fix (track A review, finding A-R1): every checkpoint's config_sha256 is the identity of config.json (its
    rank_map_sha256 included), i.e. of the map the run was built with. An edit of the rank-map file while the run is
    going must not change it: it used to be recomputed from the file on disk at every checkpoint, so checkpoints
    written after the edit recorded a configuration the run never used."""
    w = world
    rm = _rank_map_file(w)
    real = H.lr_at

    def edit_at_3(update, base_lr, warmup):
        if update == 3:             # same map, other bytes (the spec label and the build are unchanged)
            rm.write_text(json.dumps(dict(RANK_MAP_DOC, note='edited while the run is going')))
        return real(update, base_lr, warmup)

    monkeypatch.setattr(H, 'lr_at', edit_at_3)
    rc, d = _heal(w, 'VOD-E955_heal', '--p1d-ref', str(w['ref']), '--rank-map', str(rm), '--reads', '0,2,4',
                  '--no-grad-check')
    assert rc == 0 and _summary(d)['status'] == 'complete'
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['rank_map_sha256'] != H.sha256_file(rm)          # the file did change during the run
    metas = [torch.load(r['path'], map_location='cpu', weights_only=True)['meta']
             for r in P.read_csv(d / 'checkpoints.csv') if r['kind'] != 'input_stats']
    assert {m['update'] for m in metas} >= {0, 2, 4}
    assert {m['config_sha256'] for m in metas} == {_core_config_sha256(cfg)}


def test_rank_map_file_changed_after_config_json_is_refused(world, monkeypatch):
    """Review fix (track A review, finding A-R1): config.json records the rank-map file's sha256 before setup reads
    the map; a file that changed in between (here: a different map) is refused instead of building a student that
    config.json does not describe."""
    w = world
    rm = _rank_map_file(w)
    real = H.Healer.setup

    def edit_then_setup(self):
        rm.write_text(json.dumps(dict(RANK_MAP_DOC, pairs={'1-2': {'qkv': 1}})))
        return real(self)

    monkeypatch.setattr(H.Healer, 'setup', edit_then_setup)
    rc, d = _heal(w, 'VOD-E956_heal', '--p1d-ref', str(w['ref']), '--rank-map', str(rm), '--no-grad-check')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'changed after config.json' in s['error'], s.get('error')


def test_rank_map_rank_above_the_break_even_rank_is_refused_before_the_statistics_pass(world):
    """Review fix (track A review, finding A-R2): a rank-map rank outside 0..r* is refused before any work is recorded.
    It used to be refused only by the builder, after --whiten on had collected and recorded input_stats.pt (an MPS
    statistics pass on DINOv2-L), which also left a checkpoints.csv that makes the experiment directory unusable
    for the corrected map (a fresh start is refused without --resume, and --resume refuses the edited map)."""
    w = world
    big = _rank_map_file(w, {'pairs': {'3-4': {'proj': 17}}}, 'big.json')
    rc, d = _heal(w, 'VOD-E957_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--tie-metric', 'ps',
                  '--rank-map', str(big))
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'outside 0..16' in s['error'], s.get('error')
    assert not (d / 'checkpoints.csv').exists() and not (w['tmp'] / 'ckpt' / 'VOD-E957_heal' / H.STATS_FILE).exists()
    ok = _rank_map_file(w, {'pairs': {'3-4': {'proj': 16}}}, 'big.json')     # the corrected map, same directory
    rc, d = _heal(w, 'VOD-E957_heal', '--p1d-ref', str(w['ref']), '--whiten', 'on', '--tie-metric', 'ps',
                  '--rank-map', str(ok), '--updates', '0', '--reads', '0', '--no-grad-check')
    assert rc == 0 and _summary(d)['status'] == 'complete'


# ==================================================================================================================
# VOD-E017: --trunk-source moge-vitl, layout W (width plans), --harness-reads, --no-probe-reads
# ==================================================================================================================
import copy  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402

MOGE_LAYERS = [t - 1 for t in T.default_taps(DEPTH)]      # [1, 2, 4, 5]: the L_heal taps - 1
HIDDEN = 4 * DIM
W_KEEP = 200
ARCH_D = json.loads(ARCH)


def _moge_stack(d, out):
    return dict(dim_in=[d, 16, 8, 8, 4], dim_out=[None, None, None, None, out], dim_res_blocks=[d, 16, 8, 8, 4],
                num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none', res_block_hidden_norm='none',
                resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear'])


def tiny_moge(seed=0):
    """MoGeModel (pinned source) whose encoder backbone is MoGe's OWN vendored DinoVisionTransformer (not heal's) with
    the tiny architecture of ARCH (img 56, width 64, depth 6, 4 heads, hub kwargs) and non-trivial weights; tapped
    layers [1, 2, 4, 5] (= the L_heal taps - 1); tiny neck and heads. The global RNG is left untouched."""
    ma.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    from moge.model.modules.dinov2.models.vision_transformer import DinoVisionTransformer
    d = DIM
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        cfg = dict(encoder=dict(backbone='dinov2_vits14', intermediate_layers=MOGE_LAYERS, dim_out=d),
                   neck=dict(dim_in=[d + 2, 2, 2, 2, 2], dim_out=None, dim_res_blocks=[d, 16, 8, 8, 4],
                             num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none', res_block_hidden_norm='none',
                             resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear']),
                   points_head=_moge_stack(d, 3), mask_head=_moge_stack(d, 1), scale_head=dict(dims=[d, d, d, 1]),
                   remap_output='exp', num_tokens_range=[1200, 3600])
        m = MoGeModel(**cfg)
        bb = DinoVisionTransformer(img_size=56, patch_size=14, embed_dim=d, depth=DEPTH, num_heads=HEADS, mlp_ratio=4,
                                   init_values=1.0, ffn_layer='mlp', block_chunks=0, num_register_tokens=0,
                                   interpolate_antialias=False, interpolate_offset=0.1)
        m.encoder.output_projections = torch.nn.ModuleList([torch.nn.Conv2d(d, d, 1) for _ in range(4)])
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in bb.named_parameters():
            if name.startswith('blocks.'):
                if p.ndim == 2:
                    p.mul_(5.0)
                else:
                    p.add_(0.2 * torch.randn(p.shape, generator=g))
    m.encoder.backbone = bb
    m.encoder.dim_features = d
    return m.float().eval().requires_grad_(False)


def _rgb01(seed=0, h=42, w=56):
    return torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(seed))


def _backbone_input(model, x01, tokens):
    """The tensor moge_adapter.encode_layers feeds the backbone (captured by a forward pre-hook on its patch embedding:
    encode_layers calls get_intermediate_layers, not forward)."""
    seen = []
    h = model.encoder.backbone.patch_embed.register_forward_pre_hook(
        lambda mod, inp: seen.append(inp[0].detach().clone()))
    try:
        with torch.no_grad():
            ma.encode_layers(model, x01, tokens)
    finally:
        h.remove()
    assert len(seen) == 1
    return seen[0]


class FakeHarness:
    """harness.load_teacher / read_backbone / controls (the VOD-E017 heal-track contract) on the tiny teacher. Each call
    is recorded; a read also records the exported backbone's state and its encode_layers outputs INSIDE the teacher (the
    backbone swapped in, as read_backbone does) on a fixed image. status[label]: 'raise' raises, anything else is
    returned as the row status."""

    def __init__(self, model, x01, tokens=20):
        self.model, self.x01, self.tokens, self.calls, self.status = model, x01, tokens, [], {}

    def load_teacher(self, device):
        self.calls.append(dict(kind='load', device=str(device)))
        return TE.MoGeTeacher(copy.deepcopy(self.model))

    def controls(self, teacher, out_dir, manifest, device, tokens=1200, **row_opts):
        self.calls.append(dict(kind='controls', out_dir=str(out_dir), manifest=str(manifest), device=str(device),
                               tokens=tokens, backbone=HA.backbone_digest(teacher.m.encoder.backbone),
                               row_opts=row_opts))
        return {k: dict(status='complete', row_dir=str(Path(out_dir) / f'{k}_dev'), n_ok=3, seconds=0.1, label=k)
                for k in ('vitl', 'vitb')}

    def read_backbone(self, student_backbone, *, teacher, label, out_dir, manifest, device, tokens=1200,
                      max_minutes=None, identity=None, **row_opts):
        assert callable(getattr(student_backbone, 'get_intermediate_layers', None)) and hasattr(student_backbone,
                                                                                                'blocks')
        orig = teacher.m.encoder.backbone
        assert student_backbone is not orig
        teacher.m.encoder.backbone = student_backbone
        try:
            with torch.no_grad():
                enc = ma.encode_layers(teacher.m, self.x01, self.tokens)
        finally:
            teacher.m.encoder.backbone = orig
        self.calls.append(dict(kind='read', label=label, out_dir=str(out_dir), manifest=str(manifest),
                               device=str(device), tokens=tokens, identity=identity,
                               state={k: v.detach().clone() for k, v in student_backbone.state_dict().items()},
                               layers={k: v.clone() for k, v in enc['layers'].items()}, cls=enc['cls'].clone(),
                               params=sum(p.numel() for p in student_backbone.parameters()), row_opts=row_opts))
        st = self.status.get(label, 'complete')
        if st == 'raise':
            raise RuntimeError('fake harness failure')
        return dict(status=st, row_dir=str(Path(out_dir) / f'{label}_dev'), n_ok=3, seconds=0.2, label=label,
                    student_sha256=HA.backbone_digest(student_backbone))

    def reads(self):
        return [c for c in self.calls if c['kind'] == 'read']

    def kinds(self):
        return [c['kind'] for c in self.calls if c['kind'] != 'load']


@pytest.fixture()
def mworld(world, monkeypatch):
    """world + the tiny MoGe teacher behind harness.load_teacher (fake read_backbone / controls) and a fake
    teacher_eval.resolve_weights record of a real (tiny) checkpoint file."""
    w = world
    monkeypatch.setattr(HA, 'USE_ASSETS', False)
    model = tiny_moge(0)
    wfile = w['tmp'] / 'moge_tiny.pt'
    torch.save(model.state_dict(), wfile)
    sha = H.sha256_file(wfile)
    rec = dict(path=str(wfile), sha256=sha, expected_sha256=sha, source='test: fake teacher_eval.resolve_weights')
    monkeypatch.setattr(TE, 'resolve_weights', lambda key, weights, expect: dict(rec))
    fake = FakeHarness(model, _rgb01(5))
    monkeypatch.setattr(HA, 'load_teacher', fake.load_teacher, raising=False)
    monkeypatch.setattr(HA, 'controls', fake.controls, raising=False)
    monkeypatch.setattr(HA, 'read_backbone', fake.read_backbone, raising=False)
    return dict(w, model=model, fake=fake, weights=rec)


def _mheal(w, name, *extra):
    """A heal run on the MoGe trunk (no --weights-l: the trunk is the teacher's backbone)."""
    d = w['exp'] / name
    argv = ['heal', 'run', '--exp-dir', str(d), '--manifest', str(w['man']), '--trunk-source', 'moge-vitl',
            '--arch-l', ARCH, '--updates', '4', '--reads', '0,2,4', '--accum', '2', '--warmup', '2', '--lr', '1e-3',
            '--device', 'cpu', '--tokens', '20', '--folds', '3', '--draws', '200',
            '--ckpt-dir', str(w['tmp'] / 'ckpt' / name), '--min-disk-free-gb', '0', '--min-free-pct', '-1',
            '--max-swap-growth-mib', '-1', '--project-updates', '2', '--log-every', '1', *extra]
    return H.main(len(argv), *argv), d


def _harness_plan(w, exp_id, *extra, name='hplan'):
    """A real harness `plan` run (VOD-E014 W) on the tiny teacher (injected) over the world's train frames."""
    root = w['tmp'] / 'hplans'
    argv = ['plan', '--manifest', str(w['man']), '--tokens', '20', '--device', 'cpu', '--n-images', '4', '--pool', '4',
            '--fid-n-images', '4', '--keep', str(W_KEEP), '--criteria', 'act,flap', '--allocations', 'uniform,global',
            '--exp-id', exp_id, '--name', name, '--experiments-root', str(root), '--scratch', str(root / 'scratch'),
            '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', *extra]
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': w['model']}) == 0
    return root / f'{exp_id}_{name}'


def _moge_base(model):
    return H.map_teacher_backbone(model.encoder.backbone, ARCH_D)


def test_moge_trunk_mapping_is_strict_and_bit_exact():
    """The MoGe teacher backbone (MoGe's vendored DINOv2 class) is loaded strictly into heal's own ViT module: every
    block output and final-norm output is bit for bit equal on a non-square synthetic grid, the trunk digest is the
    harness's backbone digest, heal's untied teacher trunk reproduces encode_layers's tapped layers exactly, and another
    architecture, a non-fp32 backbone or a changed weight is caught."""
    m = tiny_moge(0)
    bb = m.encoder.backbone
    base = _moge_base(m)
    assert type(base) is not type(bb) and type(base).__name__ == type(bb).__name__ == 'DinoVisionTransformer'
    assert H.trunk_config(base) == H.trunk_config(bb)
    check = H.trunk_equality(bb, base, CPU)
    assert check['passed'] and check['max_abs_diff'] == 0.0 and check['layers'] == DEPTH
    assert H.trunk_digest(base) == HA.backbone_digest(bb)
    # heal's L_heal teacher trunk on the mapped base == the tapped layers of the teacher's own encode path
    x01 = _rgb01(1)
    x14 = _backbone_input(m, x01, 20)
    with torch.no_grad():
        enc = ma.encode_layers(m, x01, 20)
        teacher = T.TyingBuilder(base).build(T.variant('L', DEPTH)).eval()
        taps = teacher(x14)
    bh, bw = enc['base_h'], enc['base_w']
    for k, layer in enumerate(MOGE_LAYERS):
        assert teacher.taps[k] - 1 == layer
        normed = base.norm(taps[k])
        assert torch.equal(normed[:, 1:].permute(0, 2, 1).unflatten(2, (bh, bw)), enc['layers'][layer])
    assert torch.equal(base.norm(taps[-1])[:, 0], enc['cls'])
    # refusals
    with pytest.raises(ValueError, match='architecture differs'):
        H.map_teacher_backbone(bb, dict(ARCH_D, depth=DEPTH - 1))
    with pytest.raises(TypeError, match='not fp32'):
        H.map_teacher_backbone(copy.deepcopy(bb).half(), ARCH_D)
    other = _moge_base(m)
    with torch.no_grad():
        other.blocks[3].mlp.fc2.bias.add_(1e-3)
    assert not H.trunk_equality(bb, other, CPU)['passed']


def test_moge_preprocessing_equals_encode_layers_and_differs_from_p1_only_through_the_pixel_cap(tmp_path,
                                                                                                   monkeypatch):
    """Under the teacher's pixel cap heal's DINOv2 preprocessing (p1.preprocess) already equals the backbone input
    moge_adapter.encode_layers builds; the moge-vitl path (harness.rgb_input + moge_preprocess) equals it always,
    including when the cap resizes the image, where p1.preprocess differs. augment_moge draws the same random numbers as
    augment and gives the same tensor under the cap; with the identity augmentation it is moge_preprocess."""
    m = tiny_moge(0)
    rng = np.random.default_rng(3)
    path = tmp_path / 'f.npz'
    np.savez(path, rgb=rng.integers(0, 256, (42, 56, 3), dtype=np.uint8))
    for tokens in (20, 1200):
        x01 = H.moge_rgb01(path)
        assert torch.equal(x01, HA.rgb_input(path, TE.MAX_AREA))
        want = _backbone_input(m, x01, tokens)
        assert torch.equal(H.moge_preprocess(x01, tokens)[0], want)
        assert torch.equal(H.moge_input(path, tokens), want)
        assert torch.equal(P.preprocess(H.load_rgb(path), tokens)[0], want)         # under the cap: identical
    # a cap that resizes this image (1,200 px < 42 x 56): the moge path follows the harness, p1 does not
    monkeypatch.setattr(TE, 'MAX_AREA', 1200)
    x01 = H.moge_rgb01(path)
    assert tuple(x01.shape[-2:]) == (30, 40) and torch.equal(x01, HA.rgb_input(path, 1200))
    want = _backbone_input(m, x01, 20)
    assert torch.equal(H.moge_input(path, 20), want)
    p1x = P.preprocess(H.load_rgb(path), 20)[0]
    assert p1x.shape == want.shape and not torch.equal(p1x, want)
    monkeypatch.undo()
    # augmentation: same draws and, under the cap, the same tensor as heal's DINOv2 path
    x01 = H.moge_rgb01(path)
    for s in range(4):
        a, pa = H.augment(H.load_rgb(path), 20, np.random.default_rng([0, 0xA06, s]))
        b, pb = H.augment_moge(x01, 20, np.random.default_rng([0, 0xA06, s]))
        assert torch.equal(a, b) and {k: pb[k] for k in pa} == pa and pb['capped_hw'] == [42, 56]
    ident, _ = H.augment_moge(x01, 20, np.random.default_rng(0), H.IDENTITY_AUG)
    assert torch.equal(ident, H.moge_preprocess(x01, 20)[0])
    assert torch.equal(H.augment_moge(x01, 20, np.random.default_rng(0), H.AugConfig(enabled=False))[0], ident)


def test_width_trainable_accounting_and_match_trainable():
    """width_trainable = sum over blocks of expected_trainable(d, h_k, r, 1), asserted against the built student; the
    unique count is the pruned trunk + LoRA; --match-trainable takes the largest rank under the target (checked by
    building r and r + 1); the registered ViT-L numbers of E017."""
    assert H.expected_trainable(1024, 4096, 101, 18) == 30_062_592                   # F9 r101 (tied arm)
    hid = [2401] * 24
    mt = H.match_rank(1024, hid, 30_062_592)
    assert (mt['rank'], mt['trainable'], mt['next_trainable']) == (95, 29_954_280, 30_266_136)
    assert H.width_trainable(1024, hid, 1) - H.width_trainable(1024, hid, 0) == 311_856
    assert H.width_trainable(1024, hid, 0) == 327_960
    with pytest.raises(ValueError, match='even rank 1'):
        H.match_rank(1024, hid, 300_000)
    base = tiny_vit(dtype=torch.float32)
    st = WP.collect_neuron_stats(base, [image(s, dtype=torch.float32) for s in range(2)])
    ar = WP.arithmetic(sum(p.numel() for p in base.parameters()), WP.dims(base), list(range(DEPTH)), keep=W_KEEP)
    plans, _ = WP.make_plans(base, st, ar, ['flap'], ['global'], (True,))
    plan = plans[0]
    hidden = H.width_hidden(plan)
    assert sum(hidden) == DEPTH * W_KEEP and len(set(hidden)) > 1          # global allocation: unequal widths
    means = dict(mlp_mean=st['mlp_mean'])
    target = H.width_trainable(DIM, hidden, 3) + 5
    mt = H.match_rank(DIM, hidden, target)
    assert mt['rank'] == 3 and mt['slack'] == 5
    for r in (3, 4):
        student, teacher, info = H.build_width_models(base, plan, means, r)
        n = sum(p.numel() for p in student.parameters() if p.requires_grad)
        assert info['trainable'] == n == H.width_trainable(DIM, hidden, r)
        planned = WP.predicted_trunk(sum(p.numel() for p in base.parameters()), WP.dims(base), plan)
        assert info['student_unique_params'] == planned + H.width_lora_params(DIM, hidden, r)
        assert info['width']['merged_backbone'] == planned < sum(p.numel() for p in base.parameters())
        assert (n <= target) == (r == 3)
        kinds = H.param_kinds(student)
        assert {kinds[k] for k in info['trainable_names']} == {'lora', 'bias', 'norm', 'layerscale'}
        assert all(not p.requires_grad for p in teacher.parameters())
        assert student.spec.pairs == () and student.taps == teacher.taps and len(student.apps) == DEPTH
        bb = H.export_backbone(student, teacher)
        assert sum(p.numel() for p in bb.parameters()) == info['width']['merged_backbone']


def test_untouched_width_student_exports_the_teacher_backbone_bit_for_bit():
    """keep = all and LoRA B = 0: the exported DINOv2-style backbone reproduces the teacher's encode_layers outputs (all
    tapped layers, CLS, fused features) and its depth / mask outputs bit for bit when swapped into the teacher; the
    untouched F9 / D students' exports equal their own trunk's taps exactly."""
    m = tiny_moge(0)
    base = _moge_base(m)
    st = WP.collect_neuron_stats(base, [_backbone_input(m, _rgb01(s), 20) for s in range(2)])
    ar = WP.arithmetic(sum(p.numel() for p in base.parameters()), WP.dims(base), list(range(DEPTH)), keep=HIDDEN)
    plan = WP.make_plans(base, st, ar, ['flap'], ['uniform'], (True,))[0][0]
    assert plan.mlp_keep.all()
    student, teacher, info = H.build_width_models(base, plan, dict(mlp_mean=st['mlp_mean']), 2)
    assert info['trainable'] > 0 and all(isinstance(student.apps[i].mlp.fc1, T.TiedLinear) for i in range(DEPTH))
    bb = H.export_backbone(student, teacher)
    assert type(bb) is type(base) and bb is not base and bb.patch_embed is base.patch_embed and bb.norm is base.norm
    assert not any(isinstance(mod, T.TiedLinear) for mod in bb.modules())
    assert H.trunk_digest(bb) == HA.backbone_digest(m.encoder.backbone)                  # same state, bit for bit
    x01 = _rgb01(2)
    t2 = copy.deepcopy(m)
    t2.encoder.backbone = bb
    with torch.no_grad():
        a, b = ma.encode_layers(m, x01, 20), ma.encode_layers(t2, x01, 20)
        assert torch.equal(a['features'], b['features']) and torch.equal(a['cls'], b['cls'])
        assert all(torch.equal(a['layers'][k], b['layers'][k]) for k in MOGE_LAYERS)
        oa, ob = TE.MoGeTeacher(m)(x01, 20, None), TE.MoGeTeacher(t2)(x01, 20, None)
        assert torch.equal(oa['points'], ob['points']) and torch.equal(oa['mask'], ob['mask'])
    # a moved LoRA B is merged: W' = W + (alpha / r) B A, and the export follows the student's own taps
    with torch.no_grad():
        student.apps[2].mlp.fc1.lora_B.normal_(0, 0.05)
    bb = H.export_backbone(student, teacher)
    tl = student.apps[2].mlp.fc1
    assert tl.scale == 1.0 and torch.equal(bb.blocks[2].mlp.fc1.weight,
                                           tl.shared_weight + 1.0 * (tl.lora_B @ tl.lora_A))
    assert not torch.equal(bb.blocks[2].mlp.fc1.weight, base.blocks[2].mlp.fc1.weight)
    x14 = _backbone_input(m, x01, 20)
    with torch.no_grad():
        want = [base.norm(t) for t in student(x14)]
        got = bb.get_intermediate_layers(x14, n=MOGE_LAYERS, return_class_token=True)
    for (p, c), wt in zip(got, want):
        assert torch.allclose(p, wt[:, 1:], atol=1e-5) and torch.allclose(c, wt[:, 0], atol=1e-5)
    assert not torch.equal(got[-1][0], ma.encode_layers(m, x01, 20)['layers'][MOGE_LAYERS[-1]].flatten(2)
                           .transpose(1, 2))
    # a tied F9 student (its aligned+split LoRA is non-zero at build): the export follows its taps (merged LoRA:
    # equal up to float rounding); unadapted boundary blocks are the base's own modules; layout D is refused
    s9, t9, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    e9 = H.export_backbone(s9, t9)
    assert e9.blocks[0] is base.blocks[0] and e9.blocks[DEPTH - 1] is base.blocks[DEPTH - 1]
    with torch.no_grad():
        want = [base.norm(t) for t in s9(x14)]
        got = e9.get_intermediate_layers(x14, n=MOGE_LAYERS, return_class_token=True)
    assert all(torch.allclose(p, wt[:, 1:], atol=1e-4) and torch.allclose(c, wt[:, 0], atol=1e-4)
               for (p, c), wt in zip(got, want))
    sd, td, _ = H.build_pruned_models(base, H.make_pruned_spec(DEPTH, [3], 2), CPU)
    with pytest.raises(ValueError, match='applications and taps'):
        H.export_backbone(sd, td)


def _width_student_at(w, plan_dir, name, rank, ckpt=None):
    """An independent rebuild of a W student on the mapped MoGe trunk (plan from the plan run), optionally with a heal
    checkpoint loaded; returns (student, teacher, info, plan, means, base)."""
    base = _moge_base(w['model'])
    plans, means, _ = WP.load_plan_run(plan_dir, base)
    student, teacher, info = H.build_width_models(base, plans[name], means, rank)
    if ckpt is not None:
        H.load_checkpoint(ckpt, student)
    return student, teacher, info, plans[name], means, base


def test_layout_w_run_on_the_moge_trunk_with_harness_reads_end_to_end(mworld):
    """--trunk-source moge-vitl --layout W --width-plan (a real harness plan run, its selected plan) --match-trainable
    --harness-reads --no-probe-reads: the student starts exactly at the width-pruned teacher trunk, the trainable and
    unique counts are exact, controls run once before the first read, every read point (0 included) hands the harness
    the student with its LoRA merged (bit for bit the export of the milestone checkpoint), and everything is
    recorded (config, checkpoint meta, summary, harness_reads.csv)."""
    w = mworld
    plan_dir = _harness_plan(w, 'VOD-E960')
    ps = json.loads((plan_dir / 'summary.json').read_text())
    sel = ps['result']['selected']
    assert ps['status'] == 'complete' and ps['result']['teacher']['identity'] == \
        f'injected:{HA.backbone_digest(w["model"].encoder.backbone)}'
    base = _moge_base(w['model'])
    plans, means, _ = WP.load_plan_run(plan_dir, base)
    hidden = H.width_hidden(plans[sel])
    target = H.width_trainable(DIM, hidden, 3) + 7
    rc, d = _mheal(w, 'VOD-E961_heal', '--layout', 'W', '--width-plan', str(plan_dir), '--match-trainable', str(target),
                   '--harness-reads', '--no-probe-reads')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 4, s.get('error')
    mw = s['model']['width']
    assert mw['rank'] == 3 and mw['match_trainable']['rank'] == 3 and mw['match_trainable']['slack'] == 7
    assert s['model']['trainable'] == H.width_trainable(DIM, hidden, 3) == mw['trainable'] <= target
    assert mw['planned_backbone'] == WP.predicted_trunk(sum(p.numel() for p in base.parameters()), WP.dims(base),
                                                        plans[sel])
    assert s['model']['student_unique_params'] == mw['planned_backbone'] + H.width_lora_params(DIM, hidden, 3)
    assert mw['plan']['name'] == sel and mw['plan']['kind'] == 'harness' and mw['plan']['name_is_selected']
    assert mw['plan']['digest'] == plans[sel].digest() and mw['fc2_bias_checked']
    assert s['spec'] == f'W|{sel}|{plans[sel].digest()[:10]}|r3' and s['loss']['local_term'] == H.W_LOCAL_TERM
    assert s['rule6']['decision'] == 'not applicable' and s['rule6']['reason'] == H.W_RULE6
    assert s['trunk_source']['trunk_sha256'] == H.trunk_digest(base) and s['trunk_source']['equality']['passed']
    assert s['probe_reads'].startswith('skipped') and s['grad_check']['passed']
    # config / checkpoint records
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['trunk_source'] == 'moge-vitl' and cfg['width_plan'] == str(plan_dir) and cfg['harness_reads']
    assert cfg['match_trainable'] == target and cfg['no_probe_reads'] and 'width_plan_name' not in cfg
    assert cfg['width_plan_sha256'] == H.sha256_file(plan_dir / 'plan.npz')
    env = json.loads((d / 'environment.json').read_text())
    assert env['weights'][H.MOGE_WEIGHTS_KEY]['sha256'] == w['weights']['sha256']
    assert 'dinov2_vitl14' not in env['weights']
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E961_heal' / 'u0000.pt'), weights_only=True)
    assert u0['meta']['trunk_source'] == 'moge-vitl' and u0['meta']['trunk_sha256'] == H.trunk_digest(base)
    assert u0['meta']['width_plan_digest'] == plans[sel].digest() and u0['meta']['weights_l_sha256'] == \
        w['weights']['sha256']
    # reads: fidelity rows only (no probe G), at 0, 2 and 4
    rows = P.read_csv(d / 'closure.csv')
    assert [r['update'] for r in rows] == ['0', '2', '4'] and all(r['G'] == '' and r['cos4'] for r in rows)
    assert not (d / 'per_image.csv').exists()
    # harness: controls once, first; then one read per read point with the merged checkpoint weights
    fake = w['fake']
    assert fake.kinds() == ['controls', 'read', 'read', 'read']
    reads = fake.reads()
    assert [r['label'] for r in reads] == [f'VOD-E961_heal@u{u:04d}' for u in (0, 2, 4)]
    assert all(r['out_dir'] == str(d / H.HARNESS_DIR) and r['tokens'] == 20 and r['device'] == 'cpu' and
               r['manifest'] == str(w['man']) for r in reads)
    assert all(r['params'] == mw['planned_backbone'] for r in reads)
    # a per-run dump root (teacher_eval would name every run's control dumps 'harness_reads__L<tokens>_dev')
    dump = dict(dump_root=str(Path(TE.DUMP_ROOT) / 'heal' / 'VOD-E961_heal'))
    assert all(c['row_opts'] == dump for c in fake.calls if c['kind'] in ('read', 'controls'))
    assert s['harness_reads']['row_options'] == dict(controls=dump, read_backbone=dump)
    ck = {int(r['update']): r for r in P.read_csv(d / 'checkpoints.csv') if r['kind'] == 'milestone'}
    for r, u in zip(reads, (0, 2, 4)):
        assert r['identity']['ckpt_sha256'] == ck[u]['sha256'] and r['identity']['update'] == u
        assert r['identity']['trunk_sha256'] == H.trunk_digest(base) and r['identity']['spec'] == s['spec']
        student, teacher, _, plan, mns, b2 = _width_student_at(w, plan_dir, sel, 3, ck[u]['path'])
        exp = H.export_backbone(student, teacher).state_dict()
        assert set(exp) == set(r['state']) and all(torch.equal(exp[k], r['state'][k]) for k in exp)
        tl = student.apps[1].mlp.fc1
        assert torch.equal(r['state']['blocks.1.mlp.fc1.weight'], tl.shared_weight + 1.0 * (tl.lora_B @ tl.lora_A))
        if u == 0:      # update 0: exactly the width-pruned teacher trunk (widthprune.build_trunk), LoRA B = 0
            assert all(float(student.apps[i].mlp.fc2.lora_B.detach().abs().max()) == 0 for i in range(DEPTH))
            pruned = WP.build_trunk(b2, plan, mns)
            x14 = _backbone_input(w['model'], fake.x01, 20)
            with torch.no_grad():
                taps = pruned(x14)
            bh, bw = H.moge_grid(42, 56, 20)
            for k, layer in enumerate(MOGE_LAYERS):
                want = b2.norm(taps[k])[:, 1:].permute(0, 2, 1).unflatten(2, (bh, bw))
                assert torch.equal(r['layers'][layer], want)
        else:
            assert not torch.equal(r['state']['blocks.1.mlp.fc1.weight'], reads[0]['state']['blocks.1.mlp.fc1.weight'])
    hr = P.read_csv(d / H.HARNESS_CSV)
    assert [r['label'] for r in hr] == ['controls:vitb', 'controls:vitl'] + [r['label'] for r in reads]
    assert all(r['status'] == 'complete' for r in hr) and list(hr[0]) == H.HARNESS_FIELDS
    assert [r['ckpt_sha256'] for r in hr[2:]] == [ck[u]['sha256'] for u in (0, 2, 4)]
    assert s['harness_reads']['complete'] == [r['label'] for r in hr] and not s['harness_reads']['not_complete']
    # the training stream fed both trunks the teacher-harness input (moge path), one sample checked
    st = H.TrainStream([f for f in P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])],
                       20, 0, source='moge-vitl')
    f0, x0, p0 = st.sample(0)
    assert 'capped_hw' in p0 and x0.shape[-2:] == tuple(14 * v for v in H.moge_grid(42, 56, 20))
    # resume of a finished run with another trunk source is refused (config identity)
    with pytest.raises(SystemExit, match='different configuration'):
        _heal(w, 'VOD-E961_heal', '--resume')


def test_harness_read_failures_and_resume_repeat_only_the_missing_reads(mworld, monkeypatch):
    """An interrupted run resumes with the harness reads it has not done (no read and no control repeated); a failed
    harness row fails the run (exit 1, the row recorded) and --resume repeats exactly that read from its milestone;
    a raised error is recorded too."""
    w = mworld
    fake = w['fake']

    def strict_read(student_backbone, *, teacher, label, out_dir, manifest, device, tokens=1200, max_minutes=None,
                    identity=None):         # exactly the contract's signature: heal passes no row option then
        return fake.read_backbone(student_backbone, teacher=teacher, label=label, out_dir=out_dir, manifest=manifest,
                                  device=device, tokens=tokens, max_minutes=max_minutes, identity=identity)

    def strict_controls(teacher, out_dir, manifest, device, tokens=1200):
        return fake.controls(teacher, out_dir, manifest, device, tokens)

    monkeypatch.setattr(HA, 'read_backbone', strict_read)
    monkeypatch.setattr(HA, 'controls', strict_controls)
    args = ('--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--harness-reads', '--no-probe-reads')
    rc, d = _mheal(w, 'VOD-E962_heal', *args, '--stop-after-updates', '3')
    assert rc == 130 and _summary(d)['updates_done'] == 3
    assert [r['label'][-5:] for r in fake.reads()] == ['u0000', 'u0002'] and fake.kinds().count('controls') == 1
    assert all(c['row_opts'] == {} for c in fake.calls if c['kind'] in ('read', 'controls'))
    rc, d = _mheal(w, 'VOD-E962_heal', *args, '--resume')
    assert rc == 0 and _summary(d)['status'] == 'complete'
    assert [r['label'][-5:] for r in fake.reads()] == ['u0000', 'u0002', 'u0004']
    assert fake.kinds().count('controls') == 1
    hr = P.read_csv(d / H.HARNESS_CSV)
    assert [r['label'].split('@')[-1] for r in hr] == ['controls:vitb', 'controls:vitl', 'u0000', 'u0002', 'u0004']
    # the same schedule, the u0002 read returns 'failed': the run fails there; --resume repeats only that read
    fake.calls.clear()
    fake.status['VOD-E963_heal@u0002'] = 'failed'
    rc, d = _mheal(w, 'VOD-E963_heal', *args)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'status failed' in s['error'] and s['updates_done'] == 2
    hr = P.read_csv(d / H.HARNESS_CSV)
    assert [(r['label'][-5:], r['status']) for r in hr][-2:] == [('u0000', 'complete'), ('u0002', 'failed')]
    assert s['harness_reads']['not_complete'][0]['label'] == 'VOD-E963_heal@u0002'
    fake.status['VOD-E963_heal@u0002'] = 'raise'
    rc, d = _mheal(w, 'VOD-E963_heal', *args, '--resume')
    s = _summary(d)
    assert rc == 1 and 'fake harness failure' in s['error']
    assert P.read_csv(d / H.HARNESS_CSV)[-1]['status'] == 'failed'
    del fake.status['VOD-E963_heal@u0002']
    fake.calls.clear()
    rc, d = _mheal(w, 'VOD-E963_heal', *args, '--resume')
    assert rc == 0 and _summary(d)['status'] == 'complete'
    assert [r['label'][-5:] for r in fake.reads()] == ['u0002', 'u0004'] and 'controls' not in fake.kinds()
    ok = [r for r in P.read_csv(d / H.HARNESS_CSV) if r['status'] == 'complete']
    assert [r['label'].split('@')[-1] for r in ok] == ['controls:vitb', 'controls:vitl', 'u0000', 'u0002', 'u0004']
    # a memory stop inside the harness (p1.GuardError) stops the run (exit 3, status stopped)
    def guard(*a, **k):
        raise P.GuardError('memory pressure (synthetic)')

    monkeypatch.setattr(HA, 'read_backbone', guard)
    rc, d = _mheal(w, 'VOD-E964_heal', *args, '--updates', '2', '--reads', '0,2')
    s = _summary(d)
    assert rc == 3 and s['status'] == 'stopped' and P.read_csv(d / H.HARNESS_CSV)[-1]['status'] == 'stopped'


def test_tied_layout_on_the_moge_trunk_uses_moge_inputs_for_statistics_and_reads(mworld):
    """--trunk-source moge-vitl --layout F9 --whiten on --tie-metric ps (the E017 tied arm's options): the train-frame
    statistics are computed on the mapped teacher trunk from the teacher-harness inputs (equal to
    harness.collect_tie_stats on the teacher's own encode path), recorded with the trunk identity, and the
    student is tying's PS construction from them; probe reads (not skipped here) work on the MoGe trunk; harness reads
    run at every read point; the closure subcommand rebuilds the run from config.json."""
    w = mworld
    rc, d = _mheal(w, 'VOD-E965_heal', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on',
                   '--stats-images', '4', '--tie-metric', 'ps', '--harness-reads', '--reads', '0,4')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['spec'].startswith('F9|') and s['grad_check']['passed'], \
        s.get('error')
    wi = s['whiten']
    assert wi['trunk_source'] == 'moge-vitl' and wi['trunk_sha256'] == s['trunk_source']['trunk_sha256']
    assert wi['preprocessing'].startswith('moge_input')
    stats, meta = H.load_stats(Path(wi['file']))
    assert meta['trunk_source'] == 'moge-vitl' and meta['trunk_sha256'] == wi['trunk_sha256']
    base = _moge_base(w['model'])
    frames = H.select_stats_frames(P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, []),
                                   4)
    assert [f.id for f in frames] == wi['frame_ids']
    mine = T.collect_input_stats(base, (H.moge_input(f.path, 20) for f in frames), wi['blocks'])
    theirs = HA.collect_tie_stats(w['model'], (HA.rgb_input(f.path, TE.MAX_AREA) for f in frames), 20, wi['blocks'])
    plain = T.collect_input_stats(base, (H.stats_input(f, 20) for f in frames), wi['blocks'])
    for k in wi['blocks']:
        for m in T.MATRICES:
            assert torch.equal(stats[k][m], mine[k][m]) and torch.equal(stats[k][m], theirs[k][m])
            assert torch.equal(plain[k][m], mine[k][m])     # these frames are under the cap: the paths agree
    spec = H.make_spec('F9', DEPTH, 2, 'aligned+split', whiten=True, tie_metric='ps')
    builder = T.TyingBuilder(base, stats=stats, max_cached=128)
    student, _, _ = H.build_models(base, spec, CPU, builder=builder)
    u0 = torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E965_heal' / 'u0000.pt'), weights_only=True)
    ref = dict(student.named_parameters())
    assert all(torch.equal(v, ref[n].detach()) for n, v in u0['trainable'].items())
    assert u0['meta']['trunk_source'] == 'moge-vitl' and 'width_plan_digest' not in u0['meta']
    # probe G (L recomputed on the MoGe trunk: the DINOv2 p1d reference is another trunk) and the harness reads
    assert [r['update'] for r in s['reads']] == [0, 4] and s['reads'][-1]['G'] is not None
    assert s['p1d_ref']['status'] != 'match'
    assert [r['label'][-5:] for r in w['fake'].reads()] == ['u0000', 'u0004']
    # closure CLI: the moge trunk, statistics and source meta are rebuilt / checked from the run's records
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E965_heal' / 'u0004.pt')]
    assert H.main(len(argv), *argv) == 0
    rows = [r for r in P.read_csv(d / 'closure.csv') if r['config'] == 'healed_u0004']
    assert len(rows) == 2 and float(rows[1]['G']) == pytest.approx(float(rows[0]['G']), rel=1e-6)
    # a checkpoint from another trunk is refused
    meta = dict(u0['meta'], trunk_sha256='0' * 64)
    h = H.Healer.__new__(H.Healer)
    h.source, h.trunk_sha, h.width_info = 'moge-vitl', u0['meta']['trunk_sha256'], None
    with pytest.raises(ValueError, match='trunk_sha256'):
        h.check_source_meta(meta, 'x.pt')
    with pytest.raises(ValueError, match='trunk_source'):
        h.check_source_meta({k: v for k, v in u0['meta'].items() if k not in ('trunk_source', 'trunk_sha256')}, 'x.pt')


@pytest.mark.parametrize('extra, msg', [
    (('--harness-reads',), 'needs --trunk-source moge-vitl'),
    (('--layout', 'W'), 'needs --width-plan'),
    (('--width-plan', 'PLAN'), 'applies to --layout W only'),
    (('--match-trainable', '10'), 'applies to --layout W only'),
    (('--layout', 'W', '--width-plan', 'PLAN', '--whiten', 'on'), 'no tied pair'),
    (('--layout', 'W', '--width-plan', 'PLAN', '--match-trainable', '0'), 'must be >= 1'),
    (('--layout', 'W', '--width-plan', 'PLAN'), 'pass --trunk-source moge-vitl'),
])
def test_e017_options_are_refused_where_they_are_undefined(mworld, extra, msg):
    w = mworld
    plan_dir = w['tmp'] / 'fake_plan'
    plan_dir.mkdir(exist_ok=True)
    (plan_dir / 'summary.json').write_text(json.dumps(dict(status='complete', result=dict(phase='harness-plan'))))
    extra = [str(plan_dir) if a == 'PLAN' else a for a in extra]
    rc, d = _heal(w, 'VOD-E966_heal', *extra)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s['error']


@pytest.mark.parametrize('extra, msg', [
    (('--layout', 'D', '--drops', '3', '--rank', '2', '--harness-reads'), 'applications and taps'),
    (('--weights-l', 'X'), 'moge-vitl loads the pinned'),
    (('--layout', 'W', '--width-plan', 'WPLAN', '--rank', '2'), 'not a teacher-harness plan'),
])
def test_e017_moge_options_are_refused_where_they_are_undefined(mworld, extra, msg):
    w = mworld
    plan_dir = w['tmp'] / 'fake_wplan'
    plan_dir.mkdir(exist_ok=True)
    (plan_dir / 'summary.json').write_text(json.dumps(dict(command='plan', status='complete', result={})))
    extra = [str(plan_dir) if a == 'WPLAN' else str(w['tmp'] / 'l.pth') if a == 'X' else a for a in extra]
    rc, d = _mheal(w, 'VOD-E967_heal', *extra)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s['error']


def test_e017_defaults_leave_the_config_identity_unchanged(tmp_path):
    """Passing the VOD-E017 options at their defaults gives exactly the config (config_sha256, resume identity) of a run
    that does not mention them; a used option is recorded."""
    base = ['run', '--exp-dir', str(tmp_path / 'x'), '--manifest', 'm']
    a = H.core_config(H.build_parser().parse_args(base))
    b = H.core_config(H.build_parser().parse_args(base + ['--trunk-source', 'dinov2']))
    assert a == b and not set(H.NEW_DEFAULTS) & set(a) and 'width_plan_sha256' not in a
    c = H.core_config(H.build_parser().parse_args(base + ['--trunk-source', 'moge-vitl', '--no-probe-reads',
                                                          '--harness-reads']))
    assert c['trunk_source'] == 'moge-vitl' and c['no_probe_reads'] and c['harness_reads']
    assert set(c) - set(a) == {'trunk_source', 'no_probe_reads', 'harness_reads'}
    assert H.rule6(None, False, 'F9', 10, no_probe=True)['reason'] == H.NO_PROBE_RULE6
    assert H.rule6(None, False, 'W', 10)['reason'] == H.W_RULE6
    assert H.rule6(None, False, 'F9', 10)['decision'] != 'not applicable'


def test_width_plan_checks_refuse_tampered_foreign_or_mismatched_plans(mworld, tmp_path):
    """load_width_plan: the plan.npz sha256, the teacher identity, the plan name and the trunk source are checked;
    build_width_models refuses fc2 biases that differ from the plan's record; a ridge plan's student carries the
    compensated fc2 weights and starts exactly at widthprune.build_trunk."""
    import shutil
    w = mworld
    plan_dir = _harness_plan(w, 'VOD-E968', '--bias-comp', 'off,on,ridge', '--ridge-grid', '0.001')
    base = _moge_base(w['model'])
    ident = [f'injected:{H.trunk_digest(base)}']
    plan, means, rec, fc2 = H.load_width_plan(plan_dir, base, None, 'moge-vitl', ident, None)
    assert rec['kind'] == 'harness' and rec['name'] == rec['selected'] and fc2.shape == (DEPTH, DIM)
    with pytest.raises(ValueError, match='is not this run'):
        H.load_width_plan(plan_dir, base, None, 'moge-vitl', ['sha256:abc'], None)
    with pytest.raises(ValueError, match='not in the plan run'):
        H.load_width_plan(plan_dir, base, 'nope', 'moge-vitl', ident, None)
    with pytest.raises(ValueError, match='pass --trunk-source moge-vitl'):
        H.load_width_plan(plan_dir, base, None, 'dinov2', ident, None)
    bad = tmp_path / 'tampered'
    shutil.copytree(plan_dir, bad)
    with np.load(bad / 'plan.npz') as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays['fc2_bias'][0, 0, 0] += 1.0
    np.savez(bad / 'plan.npz', **arrays)
    with pytest.raises(ValueError, match='sha256'):
        H.load_width_plan(bad, base, None, 'moge-vitl', ident, None)
    with pytest.raises(ValueError, match='fc2 biases differ'):
        H.build_width_models(base, plan, means, 2, plan_fc2=fc2 + 1.0)
    # every plan of the run (plain, +bc, +ridge): built fc2 biases == plan.npz, start == widthprune.build_trunk
    names = WP.load_plan_run(plan_dir, base)[2]['names']
    ridge = [n for n in names if n.endswith('+ridge')]
    assert ridge and any(n.endswith('+bc') for n in names)
    x14 = _backbone_input(w['model'], _rgb01(4), 20)
    for n in names:
        p, mns, r, f2 = H.load_width_plan(plan_dir, base, n, 'moge-vitl', ident, None)
        student, teacher, info = H.build_width_models(base, p, mns, 2, plan_fc2=f2)
        assert info['width']['fc2_bias_checked'] and r['comp'] == (p.comp or None)
        with torch.no_grad():
            a, b = student(x14), WP.build_trunk(base, p, mns)(x14)
        assert all(torch.equal(u, v) for u, v in zip(a, b)), n
        if n in ridge:
            comp = WP.plan_comp(p)
            k = next(k for k in range(DEPTH) if not p.mlp_keep[k].all())
            assert torch.equal(student.apps[k].mlp.fc2.shared_weight,
                               torch.as_tensor(np.asarray(comp[k][0]), dtype=torch.float32))


def test_layout_w_on_the_dinov2_trunk_with_a_widthprune_plan(world):
    """Layout W on the default trunk: a widthprune plan run (DINOv2-L, its weights sha256 checked against --weights-l)
    builds the student exactly at widthprune.build_trunk; the run trains, reads fidelity and records the plan; a
    harness plan or another DINOv2 file is refused."""
    w = world
    argv = ['widthprune', 'plan', '--manifest', str(w['man']), '--tokens', '20', '--device', 'cpu', '--weights-l',
            str(w['tmp'] / 'l.pth'), '--arch-l', ARCH, '--min-free-pct', '-1', '--max-swap-growth-mib', '-1',
            '--experiments-root', str(w['exp']), '--n-images', '4', '--pool', '4', '--balance', '--fid-n-images', '2',
            '--keep', str(W_KEEP), '--exp-id', 'VOD-E969', '--name', 'wplan']
    assert WP.main(len(argv), *argv) == 0
    plan_dir = w['exp'] / 'VOD-E969_wplan'
    rc, d = _heal(w, 'VOD-E970_heal', '--layout', 'W', '--width-plan', str(plan_dir), '--rank', '2',
                  '--reads', '0,4', '--no-probe-reads')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    mw = s['model']['width']
    base = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, ARCH_D)
    plans, means, info = WP.load_plan_run(plan_dir, base)
    plan = plans[info['selected']]
    assert mw['plan']['kind'] == 'widthprune' and mw['plan']['name'] == info['selected'] and not mw['fc2_bias_checked']
    assert mw['plan']['checks']['weights_l_sha256'] == H.sha256_file(w['tmp'] / 'l.pth')
    assert s['model']['trainable'] == H.width_trainable(DIM, H.width_hidden(plan), 2)
    assert 'trunk_source' not in s and 'harness_reads' not in s and 'trunk_source' not in json.loads(
        (d / 'config.json').read_text())
    student, teacher, _ = H.build_width_models(base, plan, means, 2)
    H.load_checkpoint(w['tmp'] / 'ckpt' / 'VOD-E970_heal' / 'u0000.pt', student)
    x = H.stats_input(P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])[0], 20)
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(student(x), WP.build_trunk(base, plan, means)(x)))
    # refusals: a widthprune plan with another DINOv2 file; a widthprune plan on the moge trunk (load_width_plan)
    torch.save(tiny_vit(seed=3, dtype=torch.float32).state_dict(), w['tmp'] / 'l2.pth')
    argv = ['heal', 'run', '--exp-dir', str(w['exp'] / 'VOD-E971_heal'), '--manifest', str(w['man']), '--layout', 'W',
            '--width-plan', str(plan_dir), '--rank', '2', '--updates', '0', '--reads', '0', '--device', 'cpu',
            '--weights-l', str(w['tmp'] / 'l2.pth'), '--arch-l', ARCH, '--tokens', '20', '--ckpt-dir',
            str(w['tmp'] / 'ckpt' / 'VOD-E971_heal'), '--min-disk-free-gb', '0', '--min-free-pct', '-1',
            '--max-swap-growth-mib', '-1', '--no-probe-reads']
    assert H.main(len(argv), *argv) == 1
    assert 'plan DINOv2-L sha256' in _summary(w['exp'] / 'VOD-E971_heal')['error']
    with pytest.raises(ValueError, match='not a teacher-harness plan'):
        H.load_width_plan(plan_dir, base, None, 'moge-vitl', [], None)


# ==================================================================================================================
# Track HL adversarial review additions (VOD-E017). Each test below kills mutants of heal.py that the tests above let
# survive (the reviewer's mutation run): the moge-vitl input path used by the run itself above the teacher's pixel cap
# (the real cohort: 88 of 132 train frames exceed 400,000 px), --width-plan-name, the plan / config identity, the setup
# guards of the moge trunk, the hook safety net and the harness-read skip rule. One also pins a records fix: summary.json
# 'rank' of a --match-trainable run.
# ==================================================================================================================
def _rng_state(rng) -> str:
    return json.dumps(rng.bit_generator.state, sort_keys=True)


def test_moge_path_feeds_training_statistics_and_fidelity_when_the_pixel_cap_resizes(mworld, monkeypatch):
    """With a cap that resizes the frames (as harness.rgb_input does for the real cohort), a moge-vitl run takes EVERY
    input from the teacher-harness path: the training stream (augment_moge on the capped image, the DINOv2 path's
    random draws per sample), the whitening statistics (equal to the moge inputs' statistics, which here differ from
    p1.preprocess's) and the fidelity reads on the probe images. Also: rule 6 is 'not applicable' for a tied run with
    --no-probe-reads, and every harness read carries the code, statistics and teacher identities."""
    w = mworld
    monkeypatch.setattr(TE, 'MAX_AREA', 1200)          # 42 x 56 = 2,352 px frames -> 30 x 40 (harness.rgb_input)
    seen = dict(moge=[], aug_moge=[], aug=[])
    real_moge_input, real_aug_moge, real_aug = H.moge_input, H.augment_moge, H.augment

    def spy_moge_input(path, tokens, max_area=None):
        seen['moge'].append(str(path))
        return real_moge_input(path, tokens, max_area)

    def spy_aug_moge(x01, tokens, rng, aug=None, patch=14):
        seen['aug_moge'].append((tuple(x01.shape[-2:]), _rng_state(rng)))
        return real_aug_moge(x01, tokens, rng, aug, patch)

    def spy_aug(*a, **k):
        seen['aug'].append(1)
        return real_aug(*a, **k)

    monkeypatch.setattr(H, 'moge_input', spy_moge_input)
    monkeypatch.setattr(H, 'augment_moge', spy_aug_moge)
    monkeypatch.setattr(H, 'augment', spy_aug)
    rc, d = _mheal(w, 'VOD-E972_heal', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on',
                   '--stats-images', '4', '--updates', '2', '--reads', '0,2', '--harness-reads', '--no-probe-reads')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    moge_paths = list(seen['moge'])
    # training stream: the moge path only, on the capped image, with the registered per-sample draws (seed 0, samples
    # 0..3 of 2 updates x accum 2; the gradient check reads sample 0)
    assert not seen['aug'] and seen['aug_moge']
    assert {hw for hw, _ in seen['aug_moge']} == {(30, 40)}
    assert {st for _, st in seen['aug_moge']} == {_rng_state(np.random.default_rng([0, 0xA06, k])) for k in range(4)}
    # whitening statistics: the moge inputs of the recorded train frames (not the p1 inputs, which differ here)
    wi = s['whiten']
    frames = {f.id: f for f in P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, [])}
    sf = [frames[i] for i in wi['frame_ids']]
    assert all(str(f.path) in moge_paths for f in sf)
    stats, meta = H.load_stats(Path(wi['file']))
    base = _moge_base(w['model'])
    mine = T.collect_input_stats(base, (real_moge_input(f.path, 20) for f in sf), wi['blocks'])
    plain = T.collect_input_stats(base, (P.preprocess(H.load_rgb(f.path), 20)[0] for f in sf), wi['blocks'])
    assert all(torch.equal(stats[k][m], mine[k][m]) for k in wi['blocks'] for m in T.MATRICES)
    assert not all(torch.equal(stats[k][m], plain[k][m]) for k in wi['blocks'] for m in T.MATRICES)
    # fidelity reads (u0 and u2): the moge input of every kept probe image, once per read
    probe = [r['path'] for r in P.read_csv(d / 'frames.csv') if r['role'] == 'probe' and r['kept'] == '1']
    assert probe and all(moge_paths.count(p) == 2 for p in probe)
    # rule 6 is not read without the probe G (Amendment 15), also for a tied layout
    assert s['rule6']['decision'] == 'not applicable' and s['rule6']['reason'] == H.NO_PROBE_RULE6
    # harness-read identities
    reads = w['fake'].reads()
    assert [r['label'][-5:] for r in reads] == ['u0000', 'u0002'] and s['vodepth_sha256']
    for r in reads:
        ident = r['identity']
        assert ident['vodepth_sha256'] == s['vodepth_sha256'] and ident['stats_sha256'] == wi['stats_sha256']
        assert ident['teacher_weights_sha256'] == w['weights']['sha256'] and ident['trunk_source'] == 'moge-vitl'


def test_layout_w_width_plan_name_rank_record_and_plan_identity(mworld, tmp_path):
    """--width-plan-name builds the NAMED plan (not the run's selected one); summary.json 'rank' is the rank trained
    under --match-trainable (the ignored --rank argument is kept apart); every checkpoint carries the config identity
    of config.json (width_plan_sha256 included) and the plan digest; a checkpoint of another plan is refused; a plan file
    changed after the run refuses --resume; a plan run whose expected backbone disagrees with the plan is refused."""
    import shutil
    w = mworld
    src = _harness_plan(w, 'VOD-E973')
    plan_dir = tmp_path / 'plan_copy'
    shutil.copytree(src, plan_dir)
    base = _moge_base(w['model'])
    plans, means, info = WP.load_plan_run(plan_dir, base)
    sel = info['selected']
    other = next(n for n in info['names'] if n != sel and plans[n].digest() != plans[sel].digest())
    target = H.width_trainable(DIM, H.width_hidden(plans[other]), 2) + 1
    args = ('--layout', 'W', '--width-plan', str(plan_dir), '--width-plan-name', other, '--match-trainable',
            str(target), '--updates', '1', '--reads', '0,1', '--harness-reads', '--no-probe-reads')
    rc, d = _mheal(w, 'VOD-E974_heal', *args)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    mw = s['model']['width']
    assert mw['plan']['name'] == other and not mw['plan']['name_is_selected']
    assert mw['plan']['digest'] == plans[other].digest() and s['spec'] == f'W|{other}|{plans[other].digest()[:10]}|r2'
    assert mw['rank'] == mw['match_trainable']['rank'] == 2
    assert s['rank'] == 2 and s['rank_argument'] == '64'        # records fix: not the ignored --rank default
    student, teacher, _ = H.build_width_models(base, plans[other], means, 2)
    want = H.export_backbone(student, teacher).state_dict()
    got = w['fake'].reads()[0]['state']
    assert set(want) == set(got) and all(torch.equal(want[k], got[k]) for k in want)
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['width_plan_name'] == other and cfg['width_plan_sha256'] == H.sha256_file(plan_dir / 'plan.npz')
    metas = [torch.load(str(w['tmp'] / 'ckpt' / 'VOD-E974_heal' / f'u{u:04d}.pt'), weights_only=True)['meta']
             for u in (0, 1)]
    assert all(m['config_sha256'] == _core_config_sha256(cfg) for m in metas)
    assert all(m['width_plan_digest'] == plans[other].digest() and m['width_plan_name'] == other for m in metas)
    h = H.Healer.__new__(H.Healer)
    h.source, h.trunk_sha = 'moge-vitl', metas[0]['trunk_sha256']
    h.width_info = dict(digest=plans[sel].digest(), name=sel)
    with pytest.raises(ValueError, match='width_plan_digest'):
        h.check_source_meta(metas[0], 'u0000.pt')
    h.width_info = dict(digest=plans[other].digest(), name=other)
    h.check_source_meta(metas[0], 'u0000.pt')
    # the plan file changed after the run: --resume is refused by the config identity
    with np.load(plan_dir / 'plan.npz') as z:
        arrays = {k: z[k].copy() for k in z.files}
    np.savez(plan_dir / 'plan.npz', **arrays, extra=np.zeros(1))
    with pytest.raises(SystemExit, match='width_plan_sha256'):
        _mheal(w, 'VOD-E974_heal', *args, '--resume')
    # a plan run whose recorded expected backbone is not the plan's predicted count
    bad = tmp_path / 'bad_expected'
    shutil.copytree(src, bad)
    sj = json.loads((bad / 'summary.json').read_text())
    assert sj['result'].get('expected_backbone') is not None
    sj['result']['expected_backbone'] = int(sj['result']['expected_backbone']) + 1
    (bad / 'summary.json').write_text(json.dumps(sj))
    with pytest.raises(ValueError, match='predicted backbone'):
        H.load_width_plan(bad, base, None, 'moge-vitl', [f'injected:{H.trunk_digest(base)}'], None)


@pytest.mark.parametrize('case, msg', [('taps', 'teacher encoder taps'), ('norm', 'teacher encoder normalisation'),
                                       ('equality', 'not bit-exact'), ('record', 'resolved teacher record')])
def test_moge_trunk_setup_refuses_a_teacher_it_cannot_reproduce(mworld, monkeypatch, case, msg):
    """load_moge_base / setup refuse a teacher whose tapped layers are not the L_heal taps, whose input normalisation is
    not the moge path's, whose mapped trunk is not bit-exact, or whose checkpoint is not the resolved record."""
    w = mworld
    if case in ('taps', 'norm'):
        m = copy.deepcopy(w['model'])
        if case == 'taps':
            m.encoder.intermediate_layers = [0, 2, 4, 5]
        else:
            m.encoder.image_std.mul_(1.001)
        monkeypatch.setattr(w['fake'], 'model', m)
    elif case == 'equality':
        real = H.trunk_equality
        monkeypatch.setattr(H, 'trunk_equality', lambda bb, base, device: dict(real(bb, base, device), passed=False))
    else:
        rec = dict(w['weights'], sha256='0' * 64)
        monkeypatch.setattr(TE, 'resolve_weights', lambda key, weights, expect: dict(rec))
    rc, d = _mheal(w, f'VOD-E975_{case}', '--updates', '0', '--reads', '0', '--no-probe-reads')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s.get('error')


def test_hook_safety_net_and_harness_read_skip_rule(mworld, tmp_path):
    """remove_new_hooks removes exactly the forward (pre-)hooks added after hook_state (kwargs and always-call variants
    included, also on modules the export shares with the base) and keeps the caller's own; harness_read skips a read
    only when harness_reads.csv already holds a complete row of the same label AND checkpoint sha256."""
    w = mworld
    base = _moge_base(w['model'])
    s9, t9, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    bb = H.export_backbone(s9, t9)
    assert bb.norm is base.norm
    keep = bb.norm.register_forward_hook(lambda *a: None)
    before = H.hook_state(bb)
    bb.blocks[1].register_forward_hook(lambda *a: None)
    bb.norm.register_forward_hook(lambda *a: None)
    bb.patch_embed.register_forward_pre_hook(lambda mod, args, kwargs: None, with_kwargs=True)
    bb.blocks[0].register_forward_hook(lambda *a: None, always_call=True)
    assert H.remove_new_hooks(before, bb) == 4
    assert list(base.norm._forward_hooks) == [keep.id]
    assert not bb.blocks[0]._forward_hooks and not bb.blocks[1]._forward_hooks and not bb.patch_embed._forward_pre_hooks
    assert not bb.patch_embed._forward_pre_hooks_with_kwargs and not bb.blocks[0]._forward_hooks_always_called
    assert H.remove_new_hooks(before, bb) == 0
    keep.remove()
    # the skip rule, on a Healer stub around the same student (fake harness of mworld)
    h = H.Healer.__new__(H.Healer)
    h.args = argparse.Namespace(manifest=str(w['man']), tokens=20, device='cpu')
    h.out = tmp_path / 'VOD-E976_heal'
    h.out.mkdir()
    h.state, h.sinks, h.result, h.device = dict(update=0), {}, {}, CPU
    h.student, h.teacher, h.spec = s9, t9, s9.spec
    h.width_info = h.whiten_info = None
    h.source, h.trunk_sha, h.weights_sha, h.code_digest = 'moge-vitl', H.trunk_digest(base), {'l': 'w'}, 'c'
    for lab, sha in (('controls:vitb', ''), ('controls:vitl', ''), ('VOD-E976_heal@u0000', 'A')):
        h._harness_row(update='', label=lab, status='complete', ckpt_sha256=sha)
    fake = w['fake']
    h.harness_read(0, dict(path='u0000.pt', sha256='A'))
    assert not fake.reads()
    h.harness_read(0, dict(path='u0000.pt', sha256='B'))
    assert [r['identity']['ckpt_sha256'] for r in fake.reads()] == ['B'] and 'controls' not in fake.kinds()
    for snk in h.sinks.values():
        snk.close()


_HA_REAL = (HA.controls, HA.read_backbone)     # captured at import, before mworld swaps in the fake harness
_TIMING = {'forward_s', 'readout_s', 'rss_max', 'model'}


def _per_image(row_dir: Path) -> dict:
    return {(r['id'], r['mode']): r for r in P.read_csv(Path(row_dir) / 'per_image.csv')}


def test_zero_shot_harness_reads_through_the_real_harness_equal_the_harness_eval_rows(mworld, monkeypatch):
    """Against the REAL harness.controls / read_backbone (only teacher loading is injected): the u0 read of a layout-W
    heal run equals, per image and mode in every scored column, the harness's own `eval` row of the same plan (the
    VOD-E014 W row), and its control rows equal the eval's L row; a tied F9 i3split+w run's statistics are the eval's
    tied-row statistics (same sha256: same train frames, same order) and its u0 row agrees with the eval's tied row to
    float32 rounding (the merged LoRA export vs the builder's direct factors)."""
    w = mworld
    real_controls, real_read = _HA_REAL
    vitb = tiny_moge(1)
    opts = dict(bench_repeats=0, memlog='off', warmup=0)
    monkeypatch.setattr(TE, 'DUMP_ROOT', w['tmp'] / 'dumps')
    monkeypatch.setattr(HA, 'controls', lambda teacher, out_dir, manifest, device, tokens=1200, **kw: real_controls(
        teacher, out_dir, manifest, device, tokens, models={'vitb': vitb}, **opts, **kw))
    monkeypatch.setattr(HA, 'read_backbone', lambda bb, **kw: real_read(bb, **kw, **opts))
    plan_dir = _harness_plan(w, 'VOD-E977')
    root = w['tmp'] / 'hevals'
    argv = ['eval', '--manifest', str(w['man']), '--plan', str(plan_dir), '--tokens', '20', '--device', 'cpu',
            '--exp-id', 'VOD-E978', '--name', 'heval', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), '--tied', '--tied-rank', '2',
            '--min-free-pct', '-1', '--max-swap-growth-mib', '-1']
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': w['model'], 'vitb': vitb}) == 0
    edir = root / 'VOD-E978_heval'
    (wrow,), (trow,) = sorted(edir.glob('vitl-W*_dev')), sorted(edir.glob('vitl-F9*_dev'))
    runs = dict(W=('--layout', 'W', '--width-plan', str(plan_dir), '--rank', '2'),
                F9=('--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on', '--stats-images', '4'))
    for lay, extra in runs.items():
        rc, d = _mheal(w, f'VOD-E979_{lay}', *extra, '--updates', '0', '--reads', '0', '--harness-reads',
                       '--no-probe-reads')
        s = _summary(d)
        assert rc == 0 and s['status'] == 'complete', s.get('error')
        rows = {r['label']: r for r in s['harness_reads']['rows']}
        assert {k: rows[k]['status'] for k in rows} == dict.fromkeys(
            ['controls:vitb', 'controls:vitl', f'VOD-E979_{lay}@u0000'], 'complete')
        mine = _per_image(rows[f'VOD-E979_{lay}@u0000']['row_dir'])
        ref = _per_image(wrow if lay == 'W' else trow)
        assert mine.keys() == ref.keys() and len(mine) > 0
        cols = [c for c in next(iter(ref.values())) if c not in _TIMING]
        if lay == 'W':
            assert all(mine[k][c] == ref[k][c] for k in ref for c in cols)
            ctl, ref_l = _per_image(rows['controls:vitl']['row_dir']), _per_image(next(edir.glob('L*_dev')))
            assert ctl.keys() == ref_l.keys() and all(ctl[k][c] == ref_l[k][c] for k in ref_l for c in cols)
        else:
            tied_id = json.loads((trow / 'harness_row.json').read_text())['identity']
            assert s['whiten']['stats_sha256'] == tied_id['stats_sha256']
            n_num = 0
            for k in ref:
                for c in ('raw_absrel', 'oracle_absrel', 's_i', 'medalign_absrel', 'signed_log'):
                    if ref[k][c] == '' or mine[k][c] == '':
                        assert mine[k][c] == ref[k][c], (k, c)
                    else:
                        assert float(mine[k][c]) == pytest.approx(float(ref[k][c]), rel=1e-5, abs=1e-7), (k, c)
                        n_num += 1
            assert n_num >= len(ref)


# ==================================================================================================================
# VOD-E022b: --objective heads (output-level distillation through the frozen MoGe-2 neck and heads; heal.py docstring
# "Objective", VOD-PREREG Amendment 21)
# ==================================================================================================================
from research_reset.vodepth import headfit as HF  # noqa: E402

UNIT_W = {k: 1.0 for k in H.HEAD_TERMS}


def tiny_moge_n(seed=0):
    """tiny_moge(seed) plus a seeded normal head (MoGe-2 ViT-L has one), so every heads loss term is exercised."""
    m = tiny_moge(seed)
    ma.add_pinned_moge()
    from moge.model.modules.conv_stack import ConvStack
    with torch.random.fork_rng():
        torch.manual_seed(1000 + seed)
        m.normal_head = ConvStack(**_moge_stack(DIM, 3))
        m.normal_head.fp32_output_projection = True
    return m.float().eval().requires_grad_(False)


@pytest.fixture()
def hworld(world, monkeypatch):
    """mworld with the normal-head teacher (tiny_moge_n) behind harness.load_teacher and the fake reads."""
    w = world
    monkeypatch.setattr(HA, 'USE_ASSETS', False)
    model = tiny_moge_n(0)
    wfile = w['tmp'] / 'moge_tiny_n.pt'
    torch.save(model.state_dict(), wfile)
    sha = H.sha256_file(wfile)
    rec = dict(path=str(wfile), sha256=sha, expected_sha256=sha, source='test: fake teacher_eval.resolve_weights')
    monkeypatch.setattr(TE, 'resolve_weights', lambda key, weights, expect: dict(rec))
    fake = FakeHarness(model, _rgb01(5))
    monkeypatch.setattr(HA, 'load_teacher', fake.load_teacher, raising=False)
    monkeypatch.setattr(HA, 'controls', fake.controls, raising=False)
    monkeypatch.setattr(HA, 'read_backbone', fake.read_backbone, raising=False)
    return dict(w, model=model, fake=fake, weights=rec)


def _keep_all_width_student(m, base):
    st = WP.collect_neuron_stats(base, [_backbone_input(m, _rgb01(s), 20) for s in range(2)])
    ar = WP.arithmetic(sum(p.numel() for p in base.parameters()), WP.dims(base), list(range(DEPTH)), keep=HIDDEN)
    plan = WP.make_plans(base, st, ar, ['flap'], ['uniform'], (True,))[0][0]
    assert plan.mlp_keep.all()
    return H.build_width_models(base, plan, dict(mlp_mean=st['mlp_mean']), 2)


def _zero_grads(params):
    for p in params:
        p.grad = None


def test_heads_objective_keep_all_student_equals_the_teacher_bit_for_bit_with_zero_loss_and_gradients():
    """The neck receives exactly what MoGe-2's encoder hands it: heal's teacher raw outputs (heal's mapped trunk ->
    final norm -> CLS / patch split -> token grid -> frozen heads) equal headfit's target pipeline (encode_layers on the
    teacher + head_forward) bit for bit, the per-tap maps and the class token equal encode_layers's. A keep-all, LoRA
    B = 0 width student gives raw outputs == the teacher's bit for bit, every loss term exactly 0 and every trainable
    gradient exactly 0 (with and without trunk / head checkpointing); the frozen heads get no gradient. A compressed
    (tied F9) student has every term > 0."""
    m = tiny_moge_n(0)
    base = _moge_base(m)
    heads = HF.Heads(m).eval().requires_grad_(False)
    student, teacher, info = _keep_all_width_student(m, base)
    x01 = _rgb01(3)
    x, grid = H.moge_preprocess(x01, 20)
    assert torch.equal(x, _backbone_input(m, x01, 20)) and H.token_grid_of(x, 14) == grid
    hw = tuple(x01.shape[-2:])
    assert H.sample_image_hw({'crop': [0, 0, 42, 56]}, x) == hw == H.sample_image_hw(None, torch.zeros(1, 3, 42, 56))
    # the taps handed to the neck == encode_layers's (MoGe-2 DINOv2Encoder semantics), teacher outputs == headfit's
    with torch.no_grad():
        enc = ma.encode_layers(m, x01, 20)
        states = H.teacher_states(teacher, x)
        maps, cls = H.heads_inputs([states[t] for t in teacher.taps], teacher.norm, 0, grid)
        tgt = H.teacher_raw(teacher, heads, states, x, hw)
        tr = HF.trunk_outputs(m, m.encoder.backbone, x01, 20)
        ref = HF.head_forward(HF.Heads(m, copy_modules=False), [t[None] for t in tr['taps']], tr['cls'][None],
                              tr['image_hw'])
    assert all(torch.equal(mp, enc['layers'][layer]) for mp, layer in zip(maps, MOGE_LAYERS))
    assert torch.equal(cls, enc['cls']) and tr['image_hw'] == hw
    assert set(tgt) == set(ref) == {'points', 'mask', 'normal', 'log_scale'}
    assert all(torch.equal(tgt[k], ref[k]) for k in ref)
    params = [p for p in student.parameters() if p.requires_grad]
    for ckpt, head_ckpt in ((True, False), (False, True), (False, False)):
        _zero_grads(params)
        loss, terms, out, t2 = H.heads_loss(student, teacher, heads, x, hw, UNIT_W, ckpt, head_ckpt, 'cpu',
                                            return_outputs=True)
        assert all(torch.equal(out[k], tgt[k]) and torch.equal(t2[k], tgt[k]) for k in tgt)
        assert terms == dict(points=0.0, mask=0.0, scale=0.0, normal=0.0, loss=0.0) and float(loss.detach()) == 0.0
        loss.backward()
        assert all(p.grad is not None and float(p.grad.abs().max()) == 0.0 for p in params)
        assert all(p.grad is None and not p.requires_grad for p in heads.parameters())
        assert all(p.grad is None for p in teacher.parameters())
    # a compressed student: every term > 0, outputs differ
    s9, t9, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    loss, terms = H.heads_loss(s9, t9, heads, x, hw, UNIT_W)
    assert all(terms[k] > 0 for k in H.HEAD_TERMS) and terms['loss'] == pytest.approx(sum(terms[k] for k in
                                                                                         H.HEAD_TERMS), rel=1e-6)
    sd, td, _ = H.build_pruned_models(base, H.make_pruned_spec(DEPTH, [3], 2), CPU)
    with pytest.raises(ValueError, match='applications and taps'):
        H.heads_loss(sd, td, heads, x, hw, UNIT_W)


def test_heads_loss_is_headfits_loss_on_the_same_outputs_and_checkpointing_keeps_the_gradients(monkeypatch):
    """heads_loss calls headfit.frame_losses once on (student outputs, teacher outputs) and returns headfit.weighted of
    its terms with the given weights; the student outputs are those of the LoRA-merged export swapped into the teacher
    (headfit's own pipeline) up to the merge's float rounding; --head-checkpoint on and trunk checkpointing give the
    same gradients bit for bit on CPU."""
    m = tiny_moge_n(0)
    base = _moge_base(m)
    heads = HF.Heads(m).eval().requires_grad_(False)
    student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    x01 = _rgb01(4)
    x, _ = H.moge_preprocess(x01, 20)
    hw = tuple(x01.shape[-2:])
    seen = []
    real = HF.frame_losses

    def spy(out, tgt):
        seen.append(({k: (None if v is None else v.detach().clone()) for k, v in out.items()},
                     {k: (None if v is None else v.detach().clone()) for k, v in tgt.items()}))
        return real(out, tgt)

    monkeypatch.setattr(HF, 'frame_losses', spy)
    w = dict(points=1.0, mask=3.0, scale=0.25, normal=7.0)
    loss, terms, out, tgt = H.heads_loss(student, teacher, heads, x, hw, w, return_outputs=True)
    assert len(seen) == 1 and all(torch.equal(seen[0][0][k], out[k]) and torch.equal(seen[0][1][k], tgt[k])
                                  for k in out)
    want = real(*seen[0])
    assert {k: float(v) for k, v in want.items()} == {k: v for k, v in terms.items() if k != 'loss'}
    assert torch.equal(loss, HF.weighted(want, w)) and terms['loss'] == float(HF.weighted(want, w))
    assert terms['loss'] == pytest.approx(sum(w[k] * terms[k] for k in w), rel=1e-6)
    # the student path is the merged export inside the teacher (headfit.trunk_outputs + head_forward)
    bb = H.export_backbone(student, teacher)
    with torch.no_grad():
        tr = HF.trunk_outputs(m, bb, x01, 20)
        ref = HF.head_forward(HF.Heads(m, copy_modules=False), [t[None] for t in tr['taps']], tr['cls'][None],
                              tr['image_hw'])
    assert all(torch.allclose(out[k], ref[k], rtol=1e-4, atol=1e-5) for k in ref)
    # checkpointing (trunk and heads) is memory only
    params = [p for p in student.parameters() if p.requires_grad]
    grads = []
    for ckpt, head_ckpt in ((False, False), (True, False), (True, True)):
        _zero_grads(params)
        loss, _ = H.heads_loss(student, teacher, heads, x, hw, w, ckpt, head_ckpt)
        loss.backward()
        grads.append([p.grad.clone() for p in params])
    assert all(torch.equal(a, b) for g in grads[1:] for a, b in zip(grads[0], g))
    assert any(float(g.abs().max()) > 0 for g in grads[0])
    assert all(p.grad is None for p in heads.parameters())


@pytest.mark.parametrize('layout', ['F9', 'W'])
def test_heads_gradient_check_spans_the_heads_path_and_catches_a_wrong_gradient(layout):
    """gradient_check_heads: segment = the last tied pair's first application (W: the last adapted one) up to the last
    tap, then the final norm and the frozen neck / heads with the weighted heads loss; CPU vs CPU passes, the heads get
    no gradient, and a wrong gradient of any trainable kind fails it."""
    m = tiny_moge_n(0)
    base = _moge_base(m)
    heads = HF.Heads(m).eval().requires_grad_(False)
    if layout == 'F9':
        student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    else:
        student, teacher, _ = _keep_all_width_student(m, base)
        with torch.no_grad():               # move the LoRA off zero so every kind has a non-zero gradient
            for p in student.parameters():
                if p.requires_grad and p.ndim == 2:
                    p.add_(0.05 * torch.randn(p.shape, generator=torch.Generator().manual_seed(p.numel())))
    x01 = _rgb01(6)
    x, _ = H.moge_preprocess(x01, 20)
    res = H.gradient_check_heads(student, teacher, heads, x, tuple(x01.shape[-2:]), dict(UNIT_W, mask=2.0))
    if layout == 'F9':      # pairs (1,2), (3,4) on 6 blocks; taps 2, 3, 5, 6
        assert res['start_application'] == 4 and res['applications'] == [4, 6]
        assert res['taps_in_segment'] == [5, 6] and res['taps_before'] == [2, 3]
    else:
        assert res['start_application'] == 6 and res['applications'] == [6, 6]
        assert res['taps_in_segment'] == [6] and res['taps_before'] == [2, 3, 5]
    assert res['passed'] and set(res['rel_l2_by_kind']) == set(H.TRAINABLE_KINDS), res
    assert max(res['rel_l2_by_kind'].values()) < 1e-6 and res['loss_cpu'] > 0
    assert res['loss_device'] == pytest.approx(res['loss_cpu'], rel=1e-6)
    assert res['head_or_final_norm_grads'] == dict(device=0, cpu=0)
    assert all(p.grad is None for p in student.parameters()) and all(p.grad is None for p in heads.parameters())
    named = dict(student.named_parameters())
    last = res['start_application'] - 1
    for kind, name in (('lora', f'apps.{last}.mlp.fc1.lora_B'), ('norm', f'apps.{last}.norm1.weight'),
                       ('layerscale', f'apps.{last}.ls1.gamma'), ('bias', f'apps.{last}.attn.proj.bias')):
        hook = named[name].register_hook(lambda g: 2.0 * g)
        try:
            bad = H.gradient_check_heads(student, teacher, heads, x, tuple(x01.shape[-2:]), UNIT_W)
        finally:
            hook.remove()
        assert not bad['passed'] and bad['rel_l2_by_kind'][kind] > H.GRAD_CHECK_TOL, (kind, bad['rel_l2_by_kind'])


def _spy_healer(monkeypatch):
    """Record the Healer of a CLI run, with its student / teacher / heads state when training starts."""
    seen = {}
    orig = H.Healer.train

    def train(self):
        seen['h'] = self
        seen['student0'] = {n: p.detach().clone() for n, p in self.student.named_parameters()}
        seen['teacher0'] = {n: p.detach().clone() for n, p in self.teacher.named_parameters()}
        seen['trainable'] = {n for n, p in self.student.named_parameters() if p.requires_grad}
        return orig(self)

    monkeypatch.setattr(H.Healer, 'train', train)
    return seen


def _load_trainable(h, path):
    sd = torch.load(str(path), map_location='cpu', weights_only=True)['trainable']
    named = dict(h.student.named_parameters())
    with torch.no_grad():
        for n, v in sd.items():
            named[n].copy_(v)


def _heads_loss_at(h, path, n=8):
    """Mean weighted heads loss of the checkpoint's student over the run's first n training samples (no grad)."""
    _load_trainable(h, path)
    tot = 0.0
    with torch.no_grad():
        for s in range(n):
            _, x, prm = h.stream.sample(s)
            tot += H.heads_loss(h.student, h.teacher, h.heads, x, H.sample_image_hw(prm, x), h.head_w['weights'],
                                False)[1]['loss'] / n
    return tot


def _log_terms(row):
    return {k: float(row[k]) for k in H.HEAD_TERMS if row[k] != ''}


TIED_HEADS = ('--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten', 'on', '--stats-images', '4',
              '--tie-metric', 'ps', '--objective', 'heads', '--harness-reads', '--no-probe-reads')


def test_heads_objective_tied_run_end_to_end(hworld, monkeypatch):
    """--objective heads on the E017 tied arm's options (F9 i3split + whitened PS on the MoGe trunk) with --harness-reads
    --no-probe-reads: the weights are the Amendment 20 rule on this run's u0 first-batch terms (weights.json, in every
    checkpoint meta, the read identities and the summary); the train log carries points / mask / scale / normal / loss,
    each update's values being the means of headfit.frame_losses's outputs on its micro-samples; the gradient check
    covers the heads path; only the student's trainable set changes (teacher trunk, frozen trunk parts and the neck /
    heads stay bit-identical and gradient-free); harness reads and the closure subcommand still work."""
    w = hworld
    seen = _spy_healer(monkeypatch)
    calls = []
    real = HF.frame_losses

    def spy(out, tgt):
        r = real(out, tgt)
        calls.append({k: float(v.detach()) for k, v in r.items()})
        return r

    monkeypatch.setattr(HF, 'frame_losses', spy)
    rc, d = _mheal(w, 'VOD-E980_heal', *TIED_HEADS)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 4, s.get('error')
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['objective'] == 'heads' and 'head_checkpoint' not in cfg
    assert cfg['registered']['objective'].startswith('VOD-PREREG Amendment 21')
    # weights.json: the rule on this run's u0 first-batch terms (samples 0, 1 = update 1's), recorded everywhere
    wj = json.loads((d / H.HEAD_WEIGHTS_FILE).read_text())
    wsha = H.sha256_file(d / H.HEAD_WEIGHTS_FILE)
    rule = HF.weights_rule(wj['terms_u0'], 'auto')
    assert {k: wj[k] for k in rule} == json.loads(json.dumps(rule))
    assert set(wj['terms_u0']) == set(H.HEAD_TERMS) and all(v >= 0 for v in wj['terms_u0'].values())
    assert wj['terms_u0']['points'] > 0 and wj['terms_u0']['scale'] > 0     # (the tiny mask head can saturate)
    assert wj['reference_samples'] == [0, 1] and wj['loss_version'] == HF.LOSS_VERSION
    assert wj['config_sha256'] == _core_config_sha256(cfg)
    st = H.TrainStream(P.load_frames(w['man'], None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, []), 20, 0,
                       source='moge-vitl')
    assert wj['reference_frames'] == [st.frame_at(0).id, st.frame_at(1).id]
    u0_terms = {k: (calls[0][k] + calls[1][k]) / 2 for k in H.HEAD_TERMS}
    assert all(wj['terms_u0'][k] == pytest.approx(u0_terms[k], rel=1e-12) for k in H.HEAD_TERMS)
    # the log: heads terms in place of the tap terms; each update = mean of headfit.frame_losses on its 2 samples
    with (d / 'train_log.csv').open() as fh:
        assert fh.readline().strip().split(',') == H.HEADS_LOG_FIELDS
    log = P.read_csv(d / 'train_log.csv')
    assert [int(r['update']) for r in log] == [1, 2, 3, 4]
    train_calls = calls[4:]                 # 2 for the weights, 2 for the heads gradient check (device, cpu)
    assert len(train_calls) == 8
    ww = wj['weights']
    for u, r in enumerate(log, 1):
        pair = train_calls[2 * (u - 1): 2 * u]
        for k in H.HEAD_TERMS:
            assert float(r[k]) == pytest.approx(pair[0][k] / 2 + pair[1][k] / 2, rel=1e-12), (u, k)
        assert float(r['loss']) == pytest.approx(sum(ww[k] * float(r[k]) for k in H.HEAD_TERMS), rel=1e-6)
    assert _log_terms(log[0]) == pytest.approx(wj['terms_u0'], rel=1e-6)      # update 1 = the student as built
    h = seen['h']
    l0, l4 = (_heads_loss_at(h, w['tmp'] / 'ckpt' / 'VOD-E980_heal' / f'u{u:04d}.pt') for u in (0, 4))
    assert 0 < l4 < l0, (l0, l4)            # a few updates reduce the heads loss on the run's own first 8 samples
    # gradient check: the tap check and the heads path both ran and passed
    gcr = s['grad_check']
    assert gcr['passed'] and gcr['trunk_passed'] and gcr['heads']['passed'] and gcr['heads']['objective'] == 'heads'
    assert gcr['heads']['head_or_final_norm_grads'] == dict(device=0, cpu=0)
    # records: summary loss block, checkpoint metas, memory estimate, heads unchanged
    heads_sha = HF.heads_digest(HF.Heads(w['model']))
    lo = s['loss']
    assert lo['objective'] == 'heads' and lo['weights_sha256'] == wsha and lo['weights'] == wj
    assert lo['loss_version'] == HF.LOSS_VERSION and lo['heads']['sha256'] == heads_sha and lo['head_checkpoint'] == 'off'
    assert lo['heads']['params'] == sum(p.numel() for p in HF.Heads(w['model']).parameters())
    assert s['objective'] == 'heads' and s['heads_frozen'] == dict(sha256_setup=heads_sha, sha256_end=heads_sha,
                                                                   unchanged=True, grads=0)
    me = s['memory_estimate']
    assert me['driver_gb'] == pytest.approx(5.87 + 2.0 + 0.106 + 0.3, abs=0.01) and me['head_checkpoint'] == 'off'
    for r in P.read_csv(d / 'checkpoints.csv'):
        if r['kind'] == 'input_stats':
            continue
        meta = torch.load(r['path'], map_location='cpu', weights_only=True)['meta']
        assert meta['objective'] == 'heads' and meta['head_weights_sha256'] == wsha and meta['heads_sha256'] == \
            heads_sha and meta['loss_version'] == HF.LOSS_VERSION and meta['config_sha256'] == _core_config_sha256(cfg)
    # harness reads: controls once, then every read point; the identity names the objective and the weights
    fake = w['fake']
    assert fake.kinds() == ['controls', 'read', 'read', 'read']
    assert [r['label'] for r in fake.reads()] == [f'VOD-E980_heal@u{u:04d}' for u in (0, 2, 4)]
    assert all(r['identity']['objective'] == 'heads' and r['identity']['head_weights_sha256'] == wsha and
               r['identity']['head_weights'] == ww for r in fake.reads())
    assert [r['update'] for r in P.read_csv(d / 'closure.csv')] == ['0', '2', '4']       # fidelity reads unchanged
    # only the trainable set changed; the teacher trunk and the frozen neck / heads did not, and hold no gradient
    _load_trainable(h, w['tmp'] / 'ckpt' / 'VOD-E980_heal' / 'u0004.pt')
    now = dict(h.student.named_parameters())
    for n, v in seen['student0'].items():
        if n in seen['trainable']:
            continue
        assert torch.equal(now[n].detach(), v), n
    assert any(not torch.equal(now[n].detach(), seen['student0'][n]) for n in seen['trainable'])
    assert all(torch.equal(p.detach(), seen['teacher0'][n]) for n, p in h.teacher.named_parameters())
    ref = dict(HF.Heads(w['model']).named_parameters())
    assert all(torch.equal(p.detach(), ref[n]) and p.grad is None and not p.requires_grad
               for n, p in h.heads.named_parameters())
    assert {n for n, p in h.student.named_parameters() if p.requires_grad} == seen['trainable']
    assert s['model']['trainable'] == sum(now[n].numel() for n in seen['trainable'])
    # the closure subcommand rebuilds a heads run from its config
    argv = ['heal', 'closure', '--exp-dir', str(d), '--ckpt', str(w['tmp'] / 'ckpt' / 'VOD-E980_heal' / 'u0004.pt')]
    assert H.main(len(argv), *argv) == 0


def test_heads_objective_width_run_resume_is_bit_exact_and_mismatches_are_refused(hworld, monkeypatch):
    """Layout W (a real harness plan, --match-trainable) with --objective heads: 4 updates straight == 2 + resume 2 bit
    for bit (trainable state, AdamW state, train log, weights.json); --head-checkpoint on gives the same run bit for bit
    on CPU; --resume refuses another objective or head checkpointing (config), a weights.json that is not the rule on
    its recorded terms, and a consistent but different weights.json (checkpoint meta); the restored file then resumes."""
    w = hworld
    plan_dir = _harness_plan(w, 'VOD-E981')
    base = _moge_base(w['model'])
    plans, _, _ = WP.load_plan_run(plan_dir, base)
    sel = json.loads((plan_dir / 'summary.json').read_text())['result']['selected']
    target = H.width_trainable(DIM, H.width_hidden(plans[sel]), 2)
    W_HEADS = ('--layout', 'W', '--width-plan', str(plan_dir), '--match-trainable', str(target), '--objective', 'heads',
               '--harness-reads', '--no-probe-reads', '--lr', '1e-4')
    seen = _spy_healer(monkeypatch)
    rc, da = _mheal(w, 'VOD-E982_heal', *W_HEADS)
    sa = _summary(da)
    assert rc == 0 and sa['status'] == 'complete' and sa['spec'].startswith('W|') and sa['grad_check']['passed'], \
        sa.get('error')
    assert sa['model']['trainable'] == target and sa['grad_check']['heads']['applications'] == [DEPTH, DEPTH]
    la = P.read_csv(da / 'train_log.csv')
    assert float(la[0]['loss']) > 0
    l0, l4 = (_heads_loss_at(seen['h'], w['tmp'] / 'ckpt' / 'VOD-E982_heal' / f'u{u:04d}.pt') for u in (0, 4))
    assert 0 < l4 < l0, (l0, l4)            # a few updates reduce the heads loss on the run's own first 8 samples
    assert sa['heads_frozen']['unchanged'] and sa['heads_frozen']['grads'] == 0
    # --head-checkpoint on: same run bit for bit (memory only)
    rc, dc = _mheal(w, 'VOD-E983_heal', *W_HEADS, '--head-checkpoint', 'on')
    assert rc == 0 and json.loads((dc / 'config.json').read_text())['head_checkpoint'] == 'on'
    assert _summary(dc)['loss']['head_checkpoint'] == 'on' and _summary(dc)['memory_estimate']['driver_gb'] < \
        sa['memory_estimate']['driver_gb']
    a, c = _latest(w, 'VOD-E982_heal'), _latest(w, 'VOD-E983_heal')
    assert all(torch.equal(a['trainable'][n], c['trainable'][n]) for n in a['trainable'])
    assert [r['loss'] for r in P.read_csv(dc / 'train_log.csv')] == [r['loss'] for r in la]
    # 2 + 2 == 4
    rc, db = _mheal(w, 'VOD-E984_heal', *W_HEADS, '--stop-after-updates', '2')
    assert rc == 130 and _summary(db)['updates_done'] == 2
    wfile = db / H.HEAD_WEIGHTS_FILE
    good = wfile.read_bytes()
    wa = json.loads((da / H.HEAD_WEIGHTS_FILE).read_text())
    assert {k: json.loads(good)[k] for k in ('terms_u0', 'weights')} == {k: wa[k] for k in ('terms_u0', 'weights')}
    for extra, msg in (((), 'objective'), (('--objective', 'heads', '--head-checkpoint', 'on'), 'head_checkpoint')):
        args = [x for x in W_HEADS if x not in ('--objective', 'heads')] + list(extra) + ['--resume']
        with pytest.raises(SystemExit, match=f'different configuration.*{msg}'):
            _mheal(w, 'VOD-E984_heal', *args)
    # a weights.json that is not the rule on its recorded terms: refused before anything is loaded or trained
    doc = json.loads(good)
    bad = dict(doc, weights=dict(doc['weights'], points=doc['weights']['points'] * 2))
    wfile.write_text(json.dumps(bad))
    rc, _ = _mheal(w, 'VOD-E984_heal', *W_HEADS, '--resume')
    assert rc == 1 and 'recorded weights differ' in _summary(db)['error']
    assert [r['update'] for r in P.read_csv(db / 'train_log.csv')] == ['1', '2']      # nothing trained
    # a consistent but different weights.json (other u0 terms, the rule re-applied): the checkpoint meta refuses it
    other = dict(doc, terms_u0={k: v * 1.5 for k, v in doc['terms_u0'].items()})
    wfile.write_text(json.dumps(other))
    rc, _ = _mheal(w, 'VOD-E984_heal', *W_HEADS, '--resume')
    assert rc == 1 and 'head_weights_sha256' in _summary(db)['error'], _summary(db)['error']
    assert [r['update'] for r in P.read_csv(db / 'train_log.csv')] == ['1', '2']
    wfile.write_bytes(good)
    rc, db = _mheal(w, 'VOD-E984_heal', *W_HEADS, '--resume')
    sb = _summary(db)
    assert rc == 0 and sb['status'] == 'complete' and sb['updates_done'] == 4, sb.get('error')
    b = _latest(w, 'VOD-E984_heal')
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    sa_opt, sb_opt = a['optimizer']['state'], b['optimizer']['state']
    assert all(torch.equal(sa_opt[i][k], sb_opt[i][k]) for i in sa_opt for k in ('exp_avg', 'exp_avg_sq'))
    lb = P.read_csv(db / 'train_log.csv')
    assert [(r['update'], r['loss'], *(r[k] for k in H.HEAD_TERMS)) for r in lb] == \
        [(r['update'], r['loss'], *(r[k] for k in H.HEAD_TERMS)) for r in la]
    assert wfile.read_bytes() == good and sb['loss']['weights_sha256'] == H.sha256_file(wfile)


@pytest.mark.parametrize('runner, extra, msg', [
    ('dinov2', ('--objective', 'heads'), 'needs --trunk-source moge-vitl'),
    ('moge', ('--head-checkpoint', 'on'), 'applies to --objective heads only'),
    ('moge', ('--objective', 'heads', '--layout', 'D', '--drops', '3', '--rank', '2'), 'applications and taps'),
])
def test_heads_objective_options_are_refused_where_they_are_undefined(hworld, runner, extra, msg):
    w = hworld
    rc, d = (_heal if runner == 'dinov2' else _mheal)(w, 'VOD-E985_heal', *extra)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s['error']
    assert not (d / H.HEAD_WEIGHTS_FILE).exists()


def test_default_objective_leaves_config_records_and_log_unchanged(mworld, tmp_path):
    """--objective taps --head-checkpoint off (the defaults) give exactly the config identity of a run that does not
    mention them; a default MoGe-trunk run keeps the tap log, checkpoint metas without objective keys, a summary without
    the heads records and no weights.json."""
    base = ['run', '--exp-dir', str(tmp_path / 'x'), '--manifest', 'm']
    a = H.core_config(H.build_parser().parse_args(base))
    b = H.core_config(H.build_parser().parse_args(base + ['--objective', 'taps', '--head-checkpoint', 'off']))
    assert a == b and not set(H.E022_DEFAULTS) & set(a)
    c = H.core_config(H.build_parser().parse_args(base + ['--trunk-source', 'moge-vitl', '--objective', 'heads']))
    e = H.core_config(H.build_parser().parse_args(base + ['--trunk-source', 'moge-vitl', '--objective', 'heads',
                                                          '--head-checkpoint', 'on']))
    assert set(c) - set(a) == {'trunk_source', 'objective'} and set(e) - set(c) == {'head_checkpoint'}
    w = mworld
    rc, d = _mheal(w, 'VOD-E986_heal', '--layout', 'F9', '--rank', '2', '--updates', '2', '--reads', '0,2',
                   '--harness-reads', '--no-probe-reads')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    with (d / 'train_log.csv').open() as fh:
        assert fh.readline().strip().split(',') == H.LOG_FIELDS
    assert 'objective' not in s and 'heads_frozen' not in s and 'memory_estimate' not in s
    assert 'objective' not in s['loss'] and 'heads' not in s['grad_check']
    assert not (d / H.HEAD_WEIGHTS_FILE).exists() and 'objective' not in json.loads((d / 'config.json').read_text())
    for r in P.read_csv(d / 'checkpoints.csv'):
        meta = torch.load(r['path'], map_location='cpu', weights_only=True)['meta']
        assert not {'objective', 'head_weights_sha256', 'heads_sha256', 'loss_version'} & set(meta)
    assert all('objective' not in r['identity'] for r in w['fake'].reads())


# ------------------------------------------------------------------------------------------------------------------
# Track HO review additions (--objective heads): student taps of sliced / tied students, register tokens, frozen eval
# copy, gradient-check loss = training loss, run-level heads gradient-check gate, eval / checkpoint / optimiser set /
# train frames at run level, the frozen-heads milestone guard, and the weights.json resume refusals
# ------------------------------------------------------------------------------------------------------------------
import types  # noqa: E402


def _sliced_width_student(m, base, keep=W_KEEP):
    st = WP.collect_neuron_stats(base, [_backbone_input(m, _rgb01(s), 20) for s in range(2)])
    ar = WP.arithmetic(sum(p.numel() for p in base.parameters()), WP.dims(base), list(range(DEPTH)), keep=keep)
    plan = WP.make_plans(base, st, ar, ['flap'], ['uniform'], (True,))[0][0]
    assert not plan.mlp_keep.all()
    return H.build_width_models(base, plan, dict(mlp_mean=st['mlp_mean']), 2)


def _moved_lora(student, scale=0.05):
    with torch.no_grad():
        for n, p in student.named_parameters():
            if p.requires_grad and n.endswith('lora_B'):
                p.add_(scale * torch.randn(p.shape, generator=torch.Generator().manual_seed(p.numel())))


@pytest.mark.parametrize('kind', ['W-sliced', 'F9'])
def test_review_heads_student_path_reads_the_students_own_taps(kind):
    """A width-SLICED (keep 200 of 256) and a tied F9 student, LoRA moved off its init: heads_loss's student outputs are
    the frozen heads on the STUDENT's own trunk taps (bit for bit = heads_raw(student(x))), equal the LoRA-merged export
    swapped into the teacher (headfit's pipeline = what the harness reads) up to the merge's rounding, and differ from
    the targets; the targets are the heads on the UNPRUNED teacher's taps of the same x (bit for bit); prefix reuse off
    gives the same student outputs."""
    m = tiny_moge_n(0)
    base = _moge_base(m)
    heads = HF.Heads(m).eval().requires_grad_(False)
    if kind == 'F9':
        student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    else:
        student, teacher, _ = _sliced_width_student(m, base)
    _moved_lora(student)
    x01 = _rgb01(7)
    x, grid = H.moge_preprocess(x01, 20)
    hw = tuple(x01.shape[-2:])
    loss, terms, out, tgt = H.heads_loss(student, teacher, heads, x, hw, UNIT_W, return_outputs=True)
    _, _, out_np, tgt_np = H.heads_loss(student, teacher, heads, x, hw, UNIT_W, reuse_prefix=False,
                                        return_outputs=True)
    bb = H.export_backbone(student, teacher)
    with torch.no_grad():
        own = H.heads_raw(heads, student(x), base.norm, 0, grid, hw)
        teach = H.heads_raw(heads, teacher(x), base.norm, 0, grid, hw)
        tr = HF.trunk_outputs(m, bb, x01, 20)
        ref = HF.head_forward(HF.Heads(m, copy_modules=False), [t[None] for t in tr['taps']], tr['cls'][None],
                              tr['image_hw'])
    assert set(out) == {'points', 'mask', 'normal', 'log_scale'}
    assert all(torch.equal(out[k], own[k]) and torch.equal(out_np[k], own[k]) for k in own)
    assert all(torch.equal(tgt[k], teach[k]) and torch.equal(tgt_np[k], teach[k]) for k in teach)
    assert all(torch.allclose(out[k], ref[k], rtol=1e-4, atol=1e-5) for k in ref)
    assert not torch.allclose(out['points'], tgt['points']) and not torch.allclose(out['log_scale'], tgt['log_scale'])
    assert all(terms[k] > 0 for k in ('points', 'scale', 'normal')) and float(loss.detach()) > 0


def test_review_heads_inputs_follow_dinov2_get_intermediate_layers_with_register_tokens():
    """heads_inputs == DinoVisionTransformer.get_intermediate_layers(norm=True, return_class_token=True) + MoGe's grid
    reshape, also with register tokens (dropped) and for the class token of the LAST tap only."""
    ma.add_pinned_moge()
    from moge.model.modules.dinov2.models.vision_transformer import DinoVisionTransformer
    with torch.random.fork_rng():
        torch.manual_seed(3)
        bb = DinoVisionTransformer(img_size=56, patch_size=14, embed_dim=DIM, depth=4, num_heads=HEADS, mlp_ratio=4,
                                   init_values=1.0, ffn_layer='mlp', block_chunks=0, num_register_tokens=2).eval()
        with torch.no_grad():
            bb.register_tokens.normal_()
            bb.norm.weight.normal_()
            bb.norm.bias.normal_()
    x = torch.randn(1, 3, 42, 56, generator=torch.Generator().manual_seed(4))
    layers = [1, 3]
    with torch.no_grad():
        h = bb.prepare_tokens_with_masks(x)
        taps = []
        for i, blk in enumerate(bb.blocks):
            h = blk(h)
            if i in layers:
                taps.append(h)
        maps, cls = H.heads_inputs(taps, bb.norm, bb.num_register_tokens, (3, 4))
        want = bb.get_intermediate_layers(x, n=layers, return_class_token=True)
    assert len(maps) == 2 and all(mp.shape == (1, DIM, 3, 4) for mp in maps)
    assert all(torch.equal(mp, p.permute(0, 2, 1).unflatten(2, (3, 4))) for mp, (p, _) in zip(maps, want))
    assert torch.equal(cls, want[-1][1]) and not torch.equal(cls, want[0][1])


def test_review_kept_teacher_heads_are_a_frozen_eval_deep_copy_with_the_teachers_values():
    """Healer.keep_teacher_heads on a teacher left in TRAIN mode with gradients on: every module of the copy is in eval mode, no parameter
    requires a gradient, the values equal the teacher's but share no storage (training the copy cannot touch the
    teacher), the record carries the digest; wrong taps and another remap are refused."""
    m = tiny_moge_n(0).train().requires_grad_(True)     # the copy must freeze itself, whatever the teacher's state
    ns = types.SimpleNamespace(device=CPU, log=lambda msg: None)
    H.Healer.keep_teacher_heads(ns, TE.MoGeTeacher(m), MOGE_LAYERS)
    hd = ns.heads
    assert not any(mod.training for mod in hd.modules()) and not any(p.requires_grad for p in hd.parameters())
    assert not any(isinstance(mod, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm)) for mod in hd.modules())
    own = dict(m.named_parameters())
    for n, p in hd.named_parameters():
        q = own[HF.model_name(n)]
        assert torch.equal(p, q) and p.data_ptr() != q.data_ptr(), n
    assert ns.heads_info['sha256'] == HF.heads_digest(HF.Heads(m)) and ns.heads_info['trainable'] == 0
    assert ns.heads_info['params'] == sum(p.numel() for p in hd.parameters())
    with pytest.raises(ValueError, match='heal taps'):
        H.Healer.keep_teacher_heads(ns, TE.MoGeTeacher(m), [t + 1 for t in MOGE_LAYERS])
    m2 = tiny_moge_n(0)
    m2.remap_output = 'linear'
    with pytest.raises(ValueError, match="remap"):
        H.Healer.keep_teacher_heads(ns, TE.MoGeTeacher(m2), MOGE_LAYERS)


@pytest.mark.parametrize('kind', ['W-sliced', 'F9'])
def test_review_heads_gradient_check_loss_is_the_training_loss(kind):
    """gradient_check_heads evaluates exactly the training objective: its loss (device and CPU) equals heads_loss's
    weighted total on the same sample with the same (non-unit) weights, i.e. the segment, the student's own earlier
    taps, the final norm, the frozen heads, the targets and the weights are the training ones."""
    m = tiny_moge_n(0)
    base = _moge_base(m)
    heads = HF.Heads(m).eval().requires_grad_(False)
    if kind == 'F9':
        student, teacher, _ = H.build_models(base, H.make_spec('F9', DEPTH, 2, 'aligned+split'), CPU)
    else:
        student, teacher, _ = _sliced_width_student(m, base)
    _moved_lora(student)
    x01 = _rgb01(8)
    x, _ = H.moge_preprocess(x01, 20)
    hw = (40, 54)               # a crop's (h, w): the uv aspect follows image_hw in both
    w = dict(points=1.0, mask=3.0, scale=0.25, normal=7.0)
    res = H.gradient_check_heads(student, teacher, heads, x, hw, w)
    _, terms = H.heads_loss(student, teacher, heads, x, hw, w, False)
    assert res['passed'] and res['loss_cpu'] == pytest.approx(terms['loss'], rel=1e-6)
    assert res['loss_device'] == pytest.approx(terms['loss'], rel=1e-6)
    _, unit = H.heads_loss(student, teacher, heads, x, hw, UNIT_W, False)
    assert unit['loss'] != pytest.approx(terms['loss'], rel=1e-3)


def test_review_a_failing_heads_gradient_check_fails_the_run_even_when_the_tap_check_passes(hworld, monkeypatch):
    w = hworld
    real = H.gradient_check_heads
    monkeypatch.setattr(H, 'gradient_check_heads', lambda *a, **k: dict(real(*a, **k), passed=False))
    rc, d = _mheal(w, 'VOD-E990_heal', *TIED_HEADS)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'heads path' in s['error'], s.get('error')
    assert s['grad_check']['trunk_passed'] and not s['grad_check']['passed'] and not s['grad_check']['heads']['passed']
    assert not P.read_csv(d / 'train_log.csv')


def test_review_heads_run_keeps_the_heads_eval_and_frozen_and_trains_the_student_on_train_frames(hworld, monkeypatch):
    """Run level (tied F9, --head-checkpoint on): the kept heads are in eval mode at every head forward, the student
    path runs checkpointed (the flag reaches training) and the no-grad targets do not; the optimiser holds exactly the
    student's trainable set (no head, no final-norm parameter); the samples of weights.json and of every update are
    train-role frames, none a probe (dev_select) frame."""
    w = hworld
    seen = _spy_healer(monkeypatch)
    calls = []
    real = HF.head_forward

    def spy(heads, taps, cls, image_hw, checkpoint=False):
        calls.append(dict(checkpoint=bool(checkpoint), grad=torch.is_grad_enabled(),
                          training=any(mod.training for mod in heads.modules())))
        return real(heads, taps, cls, image_hw, checkpoint=checkpoint)

    monkeypatch.setattr(HF, 'head_forward', spy)
    rc, d = _mheal(w, 'VOD-E991_heal', *TIED_HEADS, '--head-checkpoint', 'on')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s.get('error')
    assert calls and not any(c['training'] for c in calls)
    ck = [c for c in calls if c['checkpoint']]
    assert len(ck) == 4 * 2 and all(c['grad'] for c in ck)          # 4 updates x accum 2: the student path only
    assert not any(c['checkpoint'] for c in calls if not c['grad'])  # targets / u0 terms: no grad, no checkpoint
    h = seen['h']
    opt_ids = {id(p) for g in h.opt.param_groups for p in g['params']}
    assert opt_ids == {id(p) for p in h.student.parameters() if p.requires_grad}
    assert not opt_ids & {id(p) for p in list(h.heads.parameters()) + list(h.teacher.norm.parameters())}
    roles = {}
    for r in P.read_csv(d / 'frames.csv'):
        roles.setdefault(r['role'], set()).add(r['id'])
    used = {f for r in P.read_csv(d / 'train_log.csv') for f in r['frames'].split(';')}
    used |= set(json.loads((d / H.HEAD_WEIGHTS_FILE).read_text())['reference_frames'])
    assert used and used <= roles['train'] and not used & roles.get('probe', set())


@pytest.mark.parametrize('change', ['value', 'grad'])
def test_review_a_changed_frozen_head_stops_the_run_at_the_next_milestone(hworld, monkeypatch, change):
    """The milestone guard: a kept head whose value changed, or that holds a gradient, stops the run (failed) at the
    next milestone checkpoint."""
    w = hworld
    real = H.heads_loss
    state = dict(n=0)

    def spy(student, teacher, heads, *a, **k):
        if torch.is_grad_enabled():         # the first training micro-sample (u0 terms run without gradients)
            state['n'] += 1
            if state['n'] == 1:
                p = next(heads.parameters())
                with torch.no_grad():
                    if change == 'value':
                        p.add_(1e-3)
                    else:
                        p.grad = torch.zeros_like(p)
        return real(student, teacher, heads, *a, **k)

    monkeypatch.setattr(H, 'heads_loss', spy)
    rc, d = _mheal(w, 'VOD-E992_heal', *TIED_HEADS)
    s = _summary(d)
    assert rc == 1 and 'frozen teacher neck / heads changed' in s['error'], s.get('error')
    assert [r['update'] for r in P.read_csv(d / 'train_log.csv')] == ['1', '2']


def test_review_resume_refuses_weights_of_another_config_or_loss_version_and_a_missing_file(hworld):
    """weights.json is restored, never recomputed: one recorded for another configuration or loss version, or a file
    deleted after training started, is refused before any update (the rebuilt student would give the same u0 terms, so
    only the refusal shows the file is not recomputed); the original file then resumes to completion."""
    w = hworld
    args = TIED_HEADS + ('--updates', '2', '--reads', '0,2')
    rc, d = _mheal(w, 'VOD-E993_heal', *args, '--stop-after-updates', '1')
    assert rc == 130 and _summary(d)['updates_done'] == 1
    wfile = d / H.HEAD_WEIGHTS_FILE
    good = wfile.read_bytes()
    doc = json.loads(good)
    for key, val in (('config_sha256', '0' * 64), ('loss_version', 'headfit-loss-0')):
        wfile.write_text(json.dumps(dict(doc, **{key: val})))
        rc, _ = _mheal(w, 'VOD-E993_heal', *args, '--resume')
        err = _summary(d)['error']
        assert rc == 1 and 'recorded weights differ' in err and key in err, err
        assert [r['update'] for r in P.read_csv(d / 'train_log.csv')] == ['1']
    wfile.unlink()
    rc, _ = _mheal(w, 'VOD-E993_heal', *args, '--resume')
    assert rc == 1 and 'missing but the run has trained' in _summary(d)['error'] and not wfile.exists()
    wfile.write_bytes(good)
    rc, _ = _mheal(w, 'VOD-E993_heal', *args, '--resume')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 2, s.get('error')
    assert wfile.read_bytes() == good and s['loss']['weights_sha256'] == H.sha256_file(wfile)


# ==================================================================================================================
# VOD-PREREG Amendment 26 section 5: --mask-weight-max (--objective heads; design record
# VOD-E022_diag/DESIGN_E022_next.md section 5.1, VOD-E027)
# ==================================================================================================================
# sha256 of core_config (json, sort_keys) for these argument lists, computed with the code before the option existed
# (code identity a793bdb9...): a default run keeps its config, config_sha256 and resume identity
A26_DEFAULT_ARGS = ('run', '--exp-dir', 'x', '--manifest', 'm')
A26_HEADS_ARGS = A26_DEFAULT_ARGS + ('--trunk-source', 'moge-vitl', '--objective', 'heads', '--layout', 'F9', '--rank',
                                     '101', '--whiten', 'on', '--tie-metric', 'ps', '--lr', '2e-5', '--updates', '250',
                                     '--reads', '0,100,250', '--harness-reads', '--no-probe-reads')
A26_PINNED_CONFIG_SHA = {A26_DEFAULT_ARGS: 'da8d8e9996aa09ea1fc9a9a3bbad6d89939a01d495f1646abc22f58126d8e9e0',
                         A26_HEADS_ARGS: 'ae6b8d6c17c67c6c84c4ffa0eda43696e1a7b50530dd842394250bf961b5dd5a'}


def _a26_campaign_file(*parts) -> Path:
    """A campaign record under this checkout, else under the repository providing depthModelMax (read-only; a staging
    copy of research_reset runs against the live records)."""
    rel = Path('DepthModelMax_Research', 'campaigns', 'v5_macos_20261216', 'experiments', *parts)
    roots = [ROOT]
    try:
        import depthModelMax
        roots += [Path(x).resolve().parent for x in depthModelMax.__path__]
    except Exception:  # noqa: BLE001
        pass
    return next((r / rel for r in roots if (r / rel).is_file()), ROOT / rel)


def _a26_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def test_a26_default_config_identity_is_unchanged_and_the_option_adds_one_key():
    """No --mask-weight-max: core_config equals that of a namespace without the attribute (the parser before the
    option existed) and its sha256 is the pinned pre-change value; --mask-weight-max 1 adds exactly that key."""
    for argv, pin in A26_PINNED_CONFIG_SHA.items():
        args = H.build_parser().parse_args(list(argv))
        assert args.mask_weight_max is None
        old = H.build_parser().parse_args(list(argv))
        del old.mask_weight_max
        cfg = H.core_config(args)
        assert 'mask_weight_max' not in cfg and cfg == H.core_config(old) and _a26_sha(cfg) == pin
    heads = H.core_config(H.build_parser().parse_args(list(A26_HEADS_ARGS)))
    capped = H.core_config(H.build_parser().parse_args(list(A26_HEADS_ARGS) + ['--mask-weight-max', '1']))
    assert set(capped) - set(heads) == {'mask_weight_max'} and capped['mask_weight_max'] == 1.0
    assert {k: v for k, v in capped.items() if k != 'mask_weight_max'} == heads
    assert set(H.A26_DEFAULTS) == {'mask_weight_max'} and H.A26_DEFAULTS['mask_weight_max'] is None


@pytest.mark.parametrize('name', ['VOD-E022_b1_heal_tied_heads', 'VOD-E022_b2_heal_width_heads'])
def test_a26_recorded_heads_runs_keep_their_config_identity(name):
    """b1's and b2's recorded commands, parsed by this parser, give their config.json (core keys) and the
    config_sha256 of their weights.json bit for bit; E027's command (b1's + --mask-weight-max 1) differs by that key
    only."""
    import shlex
    cfile = _a26_campaign_file(name, 'config.json')
    if not cfile.is_file():
        pytest.skip(f'{cfile} not present (campaign record)')
    exp = cfile.parent
    cfg = json.loads(cfile.read_text())
    first = next(line for line in (exp / 'command.txt').read_text().splitlines() if not line.startswith('#'))
    argv = [x for x in shlex.split(first.split(' -m research_reset.vodepth.heal ', 1)[1]) if x != '--resume']
    digests = (cfg.get('rank_map_sha256'), cfg.get('width_plan_sha256'))
    core = H.core_config(H.build_parser().parse_args(argv), *digests)
    want = {k: v for k, v in cfg.items() if k not in ('resume', 'registered')}
    assert core == want and 'mask_weight_max' not in core
    assert _a26_sha(core) == _core_config_sha256(cfg) == json.loads((exp / H.HEAD_WEIGHTS_FILE).read_text())[
        'config_sha256']
    e027 = H.core_config(H.build_parser().parse_args(argv + ['--mask-weight-max', '1']), *digests)
    assert {k: v for k, v in e027.items() if k != 'mask_weight_max'} == want and e027['mask_weight_max'] == 1.0


def test_a26_mask_weight_max_heads_run_records_and_resume(hworld):
    """--objective heads --mask-weight-max 1: a tiny CPU run completes its 2 updates; weights.json is the capped rule on
    the run's own u0 terms, which equal a default run's (G27a: same terms, same weights except mask = min(rule, 1)); the
    train loss uses the capped weights; config.json, the registration, summary.json['loss'] and the read identities
    record it, a default run records none of it. 1 + resume 1 == 2 bit for bit; --resume refuses another value or none
    (config) and a weights.json with another recorded cap, without its cap, or not the capped rule."""
    w = hworld
    args = TIED_HEADS + ('--updates', '2', '--reads', '0,2')
    cap = ('--mask-weight-max', '1')
    rc, d = _mheal(w, 'VOD-E996_heal', *args, *cap)
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 2, s.get('error')
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['mask_weight_max'] == 1.0 and cfg['registered']['mask_weight_max'].startswith('VOD-PREREG Amendment 26')
    wj = json.loads((d / H.HEAD_WEIGHTS_FILE).read_text())
    rule = HF.weights_rule(wj['terms_u0'], 'auto', mask_max=1.0)
    plain = HF.weights_rule(wj['terms_u0'], 'auto')
    assert {k: wj[k] for k in rule} == json.loads(json.dumps(rule))
    assert wj['mask_weight_max'] == 1.0 and wj['weights'] == dict(plain['weights'],
                                                                   mask=min(plain['weights']['mask'], 1.0))
    assert wj['rule'] == plain['rule'] + HF.MASK_CAP_RULE.format(m=1.0) and 'Amendment 26' in wj['registration']
    assert wj['config_sha256'] == _core_config_sha256(cfg)
    log = P.read_csv(d / 'train_log.csv')
    assert [int(r['update']) for r in log] == [1, 2]
    for r in log:
        assert float(r['loss']) == pytest.approx(sum(wj['weights'][k] * float(r[k]) for k in H.HEAD_TERMS), rel=1e-6)
    lo = s['loss']
    assert lo['mask_weight_max'] == 1.0 and lo['weights'] == wj
    assert lo['weights_sha256'] == H.sha256_file(d / H.HEAD_WEIGHTS_FILE)
    assert all(r['identity']['head_weights'] == wj['weights'] for r in w['fake'].reads())
    # the same command without the cap: the same u0 terms; weights equal except the mask weight; nothing recorded
    rc, dn = _mheal(w, 'VOD-E999_heal', *args)
    sn = _summary(dn)
    assert rc == 0 and sn['status'] == 'complete' and sn['updates_done'] == 2, sn.get('error')
    wn = json.loads((dn / H.HEAD_WEIGHTS_FILE).read_text())
    assert wn['terms_u0'] == wj['terms_u0'] and wn['reference_frames'] == wj['reference_frames']
    assert {k: wn[k] for k in plain} == json.loads(json.dumps(plain)) and 'mask_weight_max' not in wn
    assert {k: v for k, v in wn['weights'].items() if k != 'mask'} == {k: v for k, v in wj['weights'].items()
                                                                       if k != 'mask'}
    cn = json.loads((dn / 'config.json').read_text())
    assert 'mask_weight_max' not in cn and 'mask_weight_max' not in cn['registered']
    assert 'mask_weight_max' not in sn['loss'] and 'Amendment 26' not in wn['registration'] + wn['rule']
    assert {k: v for k, v in cfg.items() if k not in ('mask_weight_max', 'exp_dir', 'ckpt_dir', 'registered')} == \
        {k: v for k, v in cn.items() if k not in ('exp_dir', 'ckpt_dir', 'registered')}
    # 1 + resume 1 == 2, and the refusals (nothing trained by a refused resume)
    rc, db = _mheal(w, 'VOD-E997_heal', *args, *cap, '--stop-after-updates', '1')
    assert rc == 130 and _summary(db)['updates_done'] == 1
    for extra in (('--mask-weight-max', '2'), ()):
        with pytest.raises(SystemExit, match=r"different configuration: \['mask_weight_max'\]"):
            _mheal(w, 'VOD-E997_heal', *args, *extra, '--resume')
    wfile = db / H.HEAD_WEIGHTS_FILE
    good = wfile.read_bytes()
    doc = json.loads(good)
    pd = HF.weights_rule(doc['terms_u0'], 'auto')
    bad_docs = (
        (dict(doc, mask_weight_max=2.0, weights=HF.weights_rule(doc['terms_u0'], 'auto', mask_max=2.0)['weights'],
              rule=HF.weights_rule(doc['terms_u0'], 'auto', mask_max=2.0)['rule']), 'mask_weight_max'),
        (dict({k: v for k, v in doc.items() if k != 'mask_weight_max'}, weights=pd['weights'], rule=pd['rule']),
         'mask_weight_max'),
        (dict(doc, weights=dict(doc['weights'], mask=100.0)), 'not the rule'))
    for bad, key in bad_docs:
        wfile.write_text(json.dumps(bad))
        rc, _ = _mheal(w, 'VOD-E997_heal', *args, *cap, '--resume')
        err = _summary(db)['error']
        assert rc == 1 and 'recorded weights differ' in err and key in err, err
        assert [r['update'] for r in P.read_csv(db / 'train_log.csv')] == ['1']
    wfile.write_bytes(good)
    rc, _ = _mheal(w, 'VOD-E997_heal', *args, *cap, '--resume')
    sb = _summary(db)
    assert rc == 0 and sb['status'] == 'complete' and sb['updates_done'] == 2, sb.get('error')
    assert wfile.read_bytes() == good and sb['loss']['mask_weight_max'] == 1.0
    a, b = _latest(w, 'VOD-E996_heal'), _latest(w, 'VOD-E997_heal')
    assert set(a['trainable']) == set(b['trainable'])
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    assert [(r['update'], r['loss']) for r in P.read_csv(db / 'train_log.csv')] == [(r['update'], r['loss'])
                                                                                     for r in log]


@pytest.mark.parametrize('runner, extra, msg', [
    ('moge', ('--mask-weight-max', '1'), '--mask-weight-max caps the heads-loss mask weight: it applies to '
                                         '--objective heads only'),
    ('dinov2', ('--mask-weight-max', '1'), 'applies to --objective heads only'),
    ('moge', ('--objective', 'heads', '--mask-weight-max', '0'), 'finite number > 0'),
    ('moge', ('--objective', 'heads', '--mask-weight-max', '-1'), 'finite number > 0'),
    ('moge', ('--objective', 'heads', '--mask-weight-max', 'nan'), 'finite number > 0'),
])
def test_a26_mask_weight_max_is_refused_where_undefined(hworld, runner, extra, msg):
    w = hworld
    rc, d = (_heal if runner == 'dinov2' else _mheal)(w, 'VOD-E998_heal', *extra)
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and msg in s['error'], s['error']
    assert not (d / H.HEAD_WEIGHTS_FILE).exists() and not P.read_csv(d / 'train_log.csv')


def test_a26_a_binding_mask_cap_reaches_every_weighted_heads_loss_of_the_run(hworld, monkeypatch):
    """The tiny teacher's mask head saturates (u0 mask term 0, rule weight 1), so a cap of 1 does not bind there: with a
    binding cap (0.25) the weights.json mask weight is 0.25 and every weighted heads loss of the run (gradient check and
    training updates; the u0 terms are taken with unit weights) uses exactly the capped weights."""
    w = hworld
    seen = []
    real = HF.weighted

    def spy(terms, weights):
        seen.append(dict(weights))
        return real(terms, weights)

    monkeypatch.setattr(HF, 'weighted', spy)
    rc, d = _mheal(w, 'VOD-E990_heal', *TIED_HEADS, '--updates', '1', '--reads', '0,1', '--mask-weight-max', '0.25')
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete' and s['updates_done'] == 1, s.get('error')
    wj = json.loads((d / H.HEAD_WEIGHTS_FILE).read_text())
    plain = HF.weights_rule(wj['terms_u0'], 'auto')
    assert plain['weights']['mask'] > 0.25 and wj['weights'] == dict(plain['weights'], mask=0.25)
    assert wj['mask_weight_max'] == 0.25 and s['loss']['mask_weight_max'] == 0.25
    weighted_calls = [sw for sw in seen if sw != UNIT_W]
    assert len(seen) - len(weighted_calls) == 2                 # the u0 terms: update 1's 2 samples, unit weights
    assert len(weighted_calls) >= 2 + 2 and all(sw == wj['weights'] for sw in weighted_calls)


def test_a26_review_a_binding_cap_resumes_bit_exact_through_the_restore_recheck(hworld):
    """Review (tag mwm_review): E027's cap binds (rule w_mask 100, M = 1); the tiny world's cap of 1 does not (rule
    w_mask 1), so the capped resume above never exercises the restore re-check with a binding cap. With M = 0.25 (binds
    here): 1 + resume 1 == 2 straight bit for bit (trainable state, train log), so the re-check applies the recorded cap
    (weights_rule(terms_u0, 'auto', mask_max=<recorded>)); a file holding the recorded cap but the uncapped rule's
    weights is refused as 'not the rule' before any update; the restored file then completes."""
    w = hworld
    args = TIED_HEADS + ('--updates', '2', '--reads', '0,2', '--mask-weight-max', '0.25')
    rc, da = _mheal(w, 'VOD-E989_heal', *args)
    sa = _summary(da)
    assert rc == 0 and sa['status'] == 'complete' and sa['updates_done'] == 2, sa.get('error')
    wa = json.loads((da / H.HEAD_WEIGHTS_FILE).read_text())
    plain = HF.weights_rule(wa['terms_u0'], 'auto')
    assert plain['weights']['mask'] > 0.25 and wa['weights'] == dict(plain['weights'], mask=0.25)
    rc, db = _mheal(w, 'VOD-E988_heal', *args, '--stop-after-updates', '1')
    assert rc == 130 and _summary(db)['updates_done'] == 1
    wfile = db / H.HEAD_WEIGHTS_FILE
    good = wfile.read_bytes()
    doc = json.loads(good)
    assert doc['weights'] == wa['weights'] and doc['terms_u0'] == wa['terms_u0'] and doc['mask_weight_max'] == 0.25
    wfile.write_text(json.dumps(dict(doc, weights=plain['weights'])))      # the recorded cap, the uncapped weights
    rc, _ = _mheal(w, 'VOD-E988_heal', *args, '--resume')
    err = _summary(db)['error']
    assert rc == 1 and 'recorded weights differ' in err and 'not the rule' in err, err
    assert [r['update'] for r in P.read_csv(db / 'train_log.csv')] == ['1']
    wfile.write_bytes(good)
    rc, _ = _mheal(w, 'VOD-E988_heal', *args, '--resume')
    sb = _summary(db)
    assert rc == 0 and sb['status'] == 'complete' and sb['updates_done'] == 2, sb.get('error')
    assert wfile.read_bytes() == good and sb['loss']['mask_weight_max'] == 0.25 and sb['loss']['weights'] == doc
    a, b = _latest(w, 'VOD-E989_heal'), _latest(w, 'VOD-E988_heal')
    assert set(a['trainable']) == set(b['trainable'])
    assert all(torch.equal(a['trainable'][n], b['trainable'][n]) for n in a['trainable'])
    assert [(r['update'], r['loss']) for r in P.read_csv(db / 'train_log.csv')] == \
        [(r['update'], r['loss']) for r in P.read_csv(da / 'train_log.csv')]
