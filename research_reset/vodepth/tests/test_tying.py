"""CPU tests of the VO-Depth tying toolkit and the P1 runners on tiny random ViTs (dim 64, 4-6 blocks, float64).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest research_reset/vodepth/tests -q
No weights, downloads or real data are used; the runner smoke test writes only under pytest's tmp_path.
"""
import copy
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.data.interface import group_kfold  # noqa: E402

DIM, HEADS = 64, 4


def tiny_vit(depth=6, seed=0):
    """Random float64 DINOv2-architecture ViT (patch 14, img 56 -> 4 x 4 positions) with non-trivial norms, biases and
    LayerScale, and block weights scaled so every block changes the stream."""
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
    return base.requires_grad_(False)


def images(n=2, h=56, w=70, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, h, w, generator=g, dtype=torch.float64)


def max_rel(a, b):
    return float((a - b).abs().max() / b.pow(2).mean().sqrt())


# ------------------------------------------------------------------------------------------------------------------
# Exactness
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('mode', T.MODES)
def test_full_rank_tying_is_exact(mode):
    base = tiny_vit()
    b = T.TyingBuilder(base)
    x = images()
    L = b.build(T.variant('L', 6))
    ref = L(x)
    # the tap extractor reads the same stream as DINOv2's own intermediate-layer API
    gi = base.get_intermediate_layers(x, n=[t - 1 for t in L.taps], norm=False)
    assert all(torch.equal(r[:, 1:], g) for r, g in zip(ref, gi))
    trunk = b.build(T.variant('T6', 6, rank='full', mode=mode))
    out = trunk(x)
    assert len(out) == len(L.taps) == 4
    assert max(max_rel(o, r) for o, r in zip(out, ref)) <= 1e-10
    # the shared matrices really are shared: the two applications of a pair hold the same Parameter object
    a1, a2 = trunk.apps[1], trunk.apps[2]
    assert a1.attn.qkv.shared_weight is a2.attn.qkv.shared_weight
    assert a1.norm1 is not a2.norm1 and a1.attn.qkv.bias is not a2.attn.qkv.bias


def test_tied_forward_matches_merged_weights_at_low_rank():
    base = tiny_vit()
    b = T.TyingBuilder(base)
    trunk = b.build(T.variant('T6', 6, rank=8, mode='split'))
    lin = trunk.apps[3].mlp.fc1
    x = torch.randn(5, DIM, dtype=torch.float64)
    assert torch.allclose(lin(x), torch.nn.functional.linear(x, lin.effective_weight(), lin.bias), atol=1e-12)
    assert lin.scale == 1.0 and lin.rank == 8


def test_unique_params_match_plan_arithmetic():
    base = tiny_vit()
    b = T.TyingBuilder(base)
    for rank in (4, 8):
        trunk = b.build(T.variant('T6', 6, rank=rank))
        assert trunk.unique_params() == T.plan_trunk_params(DIM, 2, 2, rank, n_pos=17)
    assert b.build(T.variant('L', 6)).unique_params() == T.plan_trunk_params(DIM, 6, 0, 0, n_pos=17)
    # ViT-L numbers of Round 15 §1.2 (trunk rows 1-3)
    assert T.plan_trunk_params(1024, 2, 10, 32) == 2_010_112 + 25_196_544 + 136_622_080


# ------------------------------------------------------------------------------------------------------------------
# I3 alignment
# ------------------------------------------------------------------------------------------------------------------
def test_i3_alignment_preserves_function_float64():
    base = tiny_vit()
    blk = base.blocks[2]
    al = T.compute_alignment(base.blocks[1], blk, HEADS)
    new = T.aligned_block(blk, al, HEADS)
    x = torch.randn(3, 9, DIM, dtype=torch.float64)
    assert max_rel(new(x), blk(x)) <= 1e-12
    assert al.info['units_moved'] > 0           # random blocks: the alignment is not the identity
    assert T.TyingBuilder(base).alignment_exactness(1, 2, x) <= 1e-12


def _random_alignment(seed=3, hidden=4 * DIM):
    g = torch.Generator().manual_seed(seed)
    hd = DIM // HEADS
    q = torch.linalg.qr(torch.randn(HEADS, hd, hd, generator=g, dtype=torch.float64))[0]
    r = torch.linalg.qr(torch.randn(HEADS, hd, hd, generator=g, dtype=torch.float64))[0]
    return T.Alignment(np.random.default_rng(seed).permutation(HEADS), q, r,
                       np.random.default_rng(seed + 1).permutation(hidden))


def test_i3_recovers_a_hidden_permutation_and_rotation():
    """Block b = an exact symmetry-transformed copy of block a. I3 must undo the transform, so tying is lossless."""
    base = tiny_vit()
    Pa = T.block_params64(base.blocks[1])
    Pb = T.aligned_params(Pa, _random_alignment(), HEADS)
    assert T.relative_distance(Pa, Pb)['qkv'] > 0.5
    al = T.compute_alignment(Pa, Pb, HEADS)
    Pb2 = T.aligned_params(Pb, al, HEADS)
    assert max(T.relative_distance(Pa, Pb2).values()) <= 1e-8


def test_aligned_statistics_match_measured_statistics():
    base = tiny_vit()
    al = T.compute_alignment(base.blocks[1], base.blocks[2], HEADS)
    base2 = copy.deepcopy(base)
    base2.blocks[2] = T.aligned_block(base.blocks[2], al, HEADS)
    x = images(1)
    s1 = T.collect_input_stats(base, [x], [2], acc_dtype=torch.float64)[2]
    s2 = T.collect_input_stats(base2, [x], [2], acc_dtype=torch.float64)[2]
    s1a = T.align_stats(s1, al, HEADS)
    for m in T.MATRICES:
        assert torch.allclose(s1a[m], s2[m], atol=1e-10 * float(s2[m].abs().max())), m


def test_i3_lowers_tying_damage_on_a_disguised_copy():
    base = tiny_vit()
    with torch.no_grad():                        # block 2 := disguised copy of block 1 + small noise
        P = T.aligned_params(T.block_params64(base.blocks[1]), _random_alignment(), HEADS)
        for m in T.MATRICES:
            lin = T._linear(base.blocks[2], m)
            lin.weight.copy_(P[m + '.weight'] + 1e-3 * torch.randn_like(lin.weight))
            lin.bias.copy_(P[m + '.bias'])
    b = T.TyingBuilder(base)
    rows = b.residuals(1, 2, [0], modes=('vanilla', 'i3'))
    van = sum(r['weight_rel'] for r in rows if r['mode'] == 'vanilla')
    i3 = sum(r['weight_rel'] for r in rows if r['mode'] == 'i3')
    assert i3 < 1e-3 * van


# ------------------------------------------------------------------------------------------------------------------
# SVD LoRA and the 2r split
# ------------------------------------------------------------------------------------------------------------------
def _pair(out=48, inp=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(out, inp, generator=g, dtype=torch.float64),
            torch.randn(out, inp, generator=g, dtype=torch.float64))


def _residual(W, Ws, L):
    return float((W - Ws - (0 if L is None else L[1] @ L[0])).norm())


def test_svd_lora_error_decreases_with_rank():
    Wa, Wb = _pair()
    s = torch.linalg.svdvals(Wa - Wb)
    errs = []
    for r in (0, 1, 2, 4, 8, 16, 32):
        Ws, La, Lb = T.tie_matrix(Wa, Wb, r)
        ea, eb = _residual(Wa, Ws, La), _residual(Wb, Ws, Lb)
        assert abs(ea - eb) <= 1e-10
        assert abs(ea - float((s[r:] ** 2).sum().sqrt()) / 2) <= 1e-10     # Eckart-Young on D/2
        errs.append(ea)
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:-1])) and errs[-1] <= 1e-12
    Ws, La, Lb = T.tie_matrix(Wa, Wb, 'full')
    assert _residual(Wa, Ws, La) <= 1e-12 and _residual(Wb, Ws, Lb) <= 1e-12


def test_whitened_lora_is_optimal_in_the_whitened_metric():
    Wa, Wb = _pair()
    g = torch.Generator().manual_seed(5)
    Z = torch.randn(200, 32, generator=g, dtype=torch.float64) * torch.linspace(0.1, 3, 32, dtype=torch.float64)
    C = Z.T @ Z / 200
    prev = None
    for r in (2, 4, 8, 16):
        Ws, La, _ = T.tie_matrix(Wa, Wb, r, Ca=C, Cb=C, whiten=True)
        Wp, Lp, _ = T.tie_matrix(Wa, Wb, r)
        ew = T.whitened_error(Wa - Ws - La[1] @ La[0], C)
        ep = T.whitened_error(Wa - Wp - Lp[1] @ Lp[0], C)
        assert ew <= ep + 1e-10
        assert prev is None or ew < prev
        prev = ew
    S, _ = T.psd_sqrt(C, eps=0.0)
    E = Wa - Wb
    assert abs(T.whitened_error(E, C) - float((E @ S).norm() ** 2)) <= 1e-8 * T.whitened_error(E, C)


@pytest.mark.parametrize('whiten', [False, True])
def test_2r_split_reconstructs_rank_2r_exactly(whiten):
    g = torch.Generator().manual_seed(1)
    r = 3
    M = torch.randn(40, 24, generator=g, dtype=torch.float64)
    D = torch.randn(40, 2 * r, generator=g, dtype=torch.float64) @ torch.randn(2 * r, 24, generator=g,
                                                                              dtype=torch.float64)
    Wa, Wb = M + D / 2, M - D / 2
    Z = torch.randn(100, 24, generator=g, dtype=torch.float64)
    C = Z.T @ Z / 100 if whiten else None
    Ws, La, Lb = T.tie_matrix(Wa, Wb, r, split=True, Ca=C, Cb=C, whiten=whiten)
    assert La[0].shape[0] == r and Lb[0].shape[0] == r
    assert _residual(Wa, Ws, La) <= 1e-10 and _residual(Wb, Ws, Lb) <= 1e-10      # absolute, ||W|| ~ 30
    if not whiten:
        Wv, Va, _ = T.tie_matrix(Wa, Wb, r)
        assert _residual(Wa, Wv, Va) > 1e-3 * float(Wa.norm())      # vanilla at the same bytes is not exact


def test_2r_split_residual_formula_on_full_rank_difference():
    Wa, Wb = _pair(seed=2)
    s = torch.linalg.svdvals(Wa - Wb)
    for r in (1, 4, 8):
        Ws, La, Lb = T.tie_matrix(Wa, Wb, r, split=True)
        want = float((s[2 * r:] ** 2).sum().sqrt()) / 2
        assert abs(_residual(Wa, Ws, La) - want) <= 1e-10
        assert abs(_residual(Wb, Ws, Lb) - want) <= 1e-10


def test_builder_residuals_and_spectrum_tables():
    base = tiny_vit()
    stats = T.collect_input_stats(base, [images(1)], [1, 2], acc_dtype=torch.float64)
    b = T.TyingBuilder(base, stats=stats)
    rows = b.residuals(1, 2, [0, 4, 16, 'full'], modes=T.MODES)
    for mode in T.MODES:
        for m in T.MATRICES:
            seq = [r['white_rel'] for r in rows if r['mode'] == mode and r['matrix'] == m]
            assert all(x1 >= x2 - 1e-15 for x1, x2 in zip(seq, seq[1:])) and seq[-1] <= 1e-20
    sp = b.spectrum(1, 2, ks=(4, 8, 16))
    assert {(r['aligned'], r['whitened']) for r in sp} == {(False, False), (False, True), (True, False), (True, True)}
    assert all(0 < r['energy_4'] <= r['energy_8'] <= r['energy_16'] <= 1 + 1e-12 for r in sp)


# ------------------------------------------------------------------------------------------------------------------
# Variants, taps and prefix reuse
# ------------------------------------------------------------------------------------------------------------------
def test_variant_specs_follow_the_plan():
    t22 = T.variant('T22', 24, drops=(5, 9))
    assert t22.taps == (6, 11, 16, 22) and len(t22.blocks) == 22 and len(t22.pairs) == 10
    assert all(k not in t22.blocks for k in (5, 9)) and t22.pairs[2:4] == ((6, 7), (8, 10))
    t24 = T.variant('T24', 24)
    assert t24.taps == (6, 12, 18, 24) and len(t24.pairs) == 11 and t24.pairs[-1] == (21, 22)
    f9 = T.variant('F9', 24)
    assert f9.pairs == tuple((k, k + 1) for k in range(1, 18, 2))
    assert len(T.variant('F8', 24, f8_untie=(9, 10)).pairs) == 8
    s = T.variant('S5', 24)
    assert s.taps == (5, 11, 17, 23)        # positional taps: B5 skipped, its tap reads B4's output
    with pytest.raises(ValueError):
        T.variant('T22', 24, drops=(0, 5))


def test_prefix_reuse_matches_full_forward():
    base = tiny_vit()
    b = T.TyingBuilder(base)
    L = b.build(T.variant('L', 6))
    trunk = b.build(T.variant('P3-4', 6, rank=4, mode='i3split'))
    x = images(1)
    states = P.reference_pass(L, x)
    start = T.common_prefix(trunk, L)
    assert start == 3
    known = {t: states[t] for t in trunk.taps if t <= start}
    fast = T.run_apps(trunk, states[start], start, known)
    full = trunk(x)
    assert all(torch.equal(a, c) for a, c in zip(fast, full))


# ------------------------------------------------------------------------------------------------------------------
# Ridge probe and bootstrap
# ------------------------------------------------------------------------------------------------------------------
def _synthetic_probe(n_img=18, p=12, noise=0.05, informative=True, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=p)
    X, y, groups = [], [], []
    for i in range(n_img):
        Xi = rng.normal(size=(40, p)) + rng.normal(size=p)           # per-image feature offset
        target = Xi @ w if informative else rng.normal(size=40) * 3
        y.append(target + rng.normal() * 5 + noise * rng.normal(size=40))   # per-image constant: removed by SI-log
        X.append(Xi.astype(np.float32))
        groups.append(f'g{i // 3}')
    return X, y, groups


def test_ridge_probe_recovers_linear_signal():
    X, y, groups = _synthetic_probe()
    folds = group_kfold(groups, 3, salt='t')
    res = P.RidgeProbe([1e-6, 1e-4, 1e-2, 1.0]).fit_predict(X, y, folds)
    assert np.all(np.isfinite(res['g']))
    assert 0.02 < res['g'].mean() < 0.08                      # ~ the 0.05 noise level
    Xn, yn, _ = _synthetic_probe(informative=False)
    bad = P.RidgeProbe([1e-6, 1e-4, 1e-2, 1.0]).fit_predict(Xn, yn, folds)
    assert bad['g'].mean() > 2.0
    # groups never straddle folds
    assert all(len({f for f, g in zip(folds, groups) if g == grp}) == 1 for grp in set(groups))


def test_ridge_probe_matches_direct_solution():
    X, y, groups = _synthetic_probe(noise=0.5, seed=4)
    folds = np.array(group_kfold(groups, 3, salt='u'))
    lam = 0.3
    res = P.RidgeProbe([lam], penalty='scaled').fit_predict(X, y, folds)
    for f in range(3):
        tr = [i for i in range(len(X)) if folds[i] != f]
        Xc = np.concatenate([X[i] - X[i].mean(0) for i in tr]).astype(np.float64)
        yc = np.concatenate([y[i] - y[i].mean() for i in tr])
        var = (Xc ** 2).mean(0)
        with np.errstate(all='ignore'):        # numpy + macOS Accelerate sets spurious FP flags in matmul
            w = np.linalg.solve(Xc.T @ Xc + np.diag(lam * len(yc) * var), Xc.T @ yc)
        assert np.isfinite(w).all()
        for i in np.nonzero(folds == f)[0]:
            with np.errstate(all='ignore'):
                want = P.si_log_rmse((X[i] - X[i].mean(0)) @ w, y[i] - y[i].mean())
            assert abs(res['g'][i] - want) <= 1e-5 * want


def test_si_log_and_bootstrap():
    y = np.array([0.1, -0.2, 0.3])
    assert P.si_log_rmse(y + 7.0, y) == 0.0
    groups = ['a', 'a', 'b', 'c', 'c', 'c']
    d = np.full(6, 0.25)
    boot = P.group_bootstrap(groups, {'d': d, 'z': np.arange(6.0)}, draws=500, seed=1)
    assert np.allclose(boot['d'], 0.25)
    lo, hi = P.ci(boot['z'])
    assert 0 <= lo <= np.mean(np.arange(6.0)) <= hi <= 5


def test_patch_targets_and_preprocessing():
    depth = np.full((40, 60), 2.0, np.float32)
    depth[:, 30:] = 8.0
    valid = np.ones_like(depth, bool)
    valid[:20] = False
    y, idx, n = P.patch_targets(depth, valid, 2, 2)
    assert list(idx) == [2, 3] and np.allclose(y, np.log([2.0, 8.0])) and n == 20 * 60
    rgb = np.zeros((300, 400, 3), np.uint8)
    x, (hp, wp) = P.preprocess(rgb, 1200)
    assert x.shape == (1, 3, 14 * hp, 14 * wp) and abs(hp * wp - 1200) < 60 and wp > hp
    assert torch.allclose(x[0, :, 0, 0], -torch.tensor(P.MEAN) / torch.tensor(P.STD))


# ------------------------------------------------------------------------------------------------------------------
# Runner smoke test (P1a-P1d functions on a tiny model and synthetic cohort files)
# ------------------------------------------------------------------------------------------------------------------
def _cohort(tmp_path, n=12):
    rng = np.random.default_rng(0)
    recs = []
    for i in range(n):
        yy, xx = np.mgrid[0:42, 0:56]
        depth = (1.0 + 0.05 * yy + 0.02 * xx * (1 + i % 3)).astype(np.float32)
        valid = rng.random(depth.shape) > 0.3
        rgb = (rng.random((3, 42, 56)) * 255).astype(np.uint8)        # channel-first, like the S7 cohort files
        np.savez(tmp_path / f'f{i}.npz', rgb=rgb, depth=np.where(valid, depth, np.inf), valid=valid,
                 K=np.eye(3, dtype=np.float32))
        recs.append(dict(id=f'f{i}', npz=f'f{i}.npz', dataset='syn', group=f'g{i // 2}'))
    man = tmp_path / 'manifest.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    return man


def test_frame_loading_and_bucket_guard(tmp_path):
    man = _cohort(tmp_path)
    frames = P.load_frames(man, None, None)
    assert len(frames) == 12 and frames[0].path.is_file()
    kept = P.load_frames(man, None, (0, 99))
    assert len(kept) == 12 and all(f.bucket is not None for f in kept)
    assert len(P.load_frames(man, None, (80, 89))) < 12
    bad = tmp_path / 'nogroup.jsonl'
    bad.write_text(json.dumps(dict(id='f0', npz='f0.npz')))
    with pytest.raises(ValueError):
        P.load_frames(bad, None, (80, 89))
    sub = P.hashed_subset(frames, 5, 'vod1-fidelity')
    assert [f.id for f in sub] == [f.id for f in P.hashed_subset(list(reversed(frames)), 5, 'vod1-fidelity')]


def test_runners_smoke(tmp_path):
    man = _cohort(tmp_path)
    frames = P.load_frames(man, None, None)
    items, failures = P.prepare(frames, tokens=16, targets=True)
    assert not failures and len(items) == 12
    base = tiny_vit()
    cpu = torch.device('cpu')
    inf = float('inf')

    run = P.Run(P.allocate_dir('VOD-E901', 'p1a', False, tmp_path / 'exp'), ['p1a'], {'cmd': 'p1a'})
    try:
        res = P.run_p1a(run, base, items[:2], list(T.MODES), 'T6')
    finally:
        run.close()
    assert res['rule1']['passed'] and all(res['row5_exactness'].values())
    assert res['tap_extractor_max_abs'] == 0.0

    base32 = base.float()
    items32 = items
    run = P.Run(P.allocate_dir('VOD-E902', 'p1b', False, tmp_path / 'exp'), ['p1b'], {'cmd': 'p1b'})
    try:
        res = P.run_p1b(run, base32, items32[:4], cpu, 'ln', inf)
    finally:
        run.close()
    assert len(res['drops']) == 2 and 'decision' in res['rule2']
    assert len(P.read_csv(run.out / 'per_image.csv')) == 4 * 4 + 4 * 3
    (run.out / 'summary.json').write_text(json.dumps({'result': res}, default=P._jsonable))

    args = Namespace(tap_norm='ln', ranks='4,8', modes='vanilla,i3,split,i3split', decision_rank=8, drops=None,
                     p1b=str(run.out), analysis_pairs='all', stats_images=2, per_pair=True, per_pair_images=3,
                     per_pair_ranks='4,8', f8_untie='auto', variants='T6,F9,F8,D4,T4', max_rss_gb=None,
                     whiten='both')
    run = P.Run(P.allocate_dir('VOD-E903', 'p1c', False, tmp_path / 'exp'), ['p1c'], {'cmd': 'p1c'})
    try:
        res = P.run_p1c(run, base32, items32[:4], cpu, args, inf)
    finally:
        run.close()
    assert len(res['per_pair']) == 2 * 2 * 4 * 2                      # pairs x ranks x modes x {plain, whitened}
    assert res['row5']['exactness_ok'] and res['row5']['survivor_mode'] in T.MODES
    assert 'F9|svd8|i3split' in res['main'] and 'T6|svd4|vanilla' in res['main'] and 'F9|svd8|split+w' in res['main']
    assert all(v['rel_mean'] >= 0 for v in res['main'].values())
    for name in ('per_image.csv', 'per_pair.csv', 'spectrum.csv', 'residual.csv', 'alignment.csv', 'progress.json'):
        assert (run.out / name).exists(), name

    p1c_dir = run.out
    (p1c_dir / 'summary.json').write_text(json.dumps({'result': res}, default=P._jsonable))
    base_b = tiny_vit(depth=4, seed=7).float()
    args = Namespace(tap_norm='ln', ranks='4,8', modes='vanilla,split', drops=None, p1b=None, p1c=str(p1c_dir),
                     f8_untie='auto', variants='F9,F8', folds=3, lambdas='1e-3,1e-1', min_patches=2, draws=200,
                     seed=0, primary=None, max_rss_gb=None)
    run = P.Run(P.allocate_dir('VOD-E904', 'p1d', False, tmp_path / 'exp'), ['p1d'], {'cmd': 'p1d'})
    try:
        res = P.run_p1d(run, base32, base_b, items32, cpu, args, inf)
    finally:
        run.close()
    assert set(res['G']) >= {'L', 'B', 'F9|svd4|vanilla', 'F9|svd8|split', 'F8|svd8|vanilla'}
    assert all(math.isfinite(v) for v in res['G'].values())
    assert 'F9|vanilla' in res['rule4'] and res['n_groups'] == 6


def test_cli_end_to_end(tmp_path, monkeypatch):
    """The real entry point on tiny random models saved as hub-format .pth files (hidden --arch-* overrides)."""
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE'):
        monkeypatch.setenv(key, 'x')                 # restored by monkeypatch after scratch_env() overwrites them
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'USE_ASSETS', False)       # assets.setup() would create the real scratch folders
    monkeypatch.setattr(P, 'DEFAULT_L', ())          # never fall back to real weights inside a unit test
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    man = _cohort(tmp_path)
    torch.save(tiny_vit().float().state_dict(), tmp_path / 'l.pth')
    torch.save(tiny_vit(depth=4, seed=7).float().state_dict(), tmp_path / 'b.pth')
    arch = json.dumps(dict(img_size=56, embed_dim=DIM, depth=6, num_heads=HEADS))
    arch_b = json.dumps(dict(img_size=56, embed_dim=DIM, depth=4, num_heads=HEADS))
    exp = tmp_path / 'exp'
    common = ['--manifest', str(man), '--no-bucket-filter', '--tokens', '16', '--weights-l', str(tmp_path / 'l.pth'),
              '--arch-l', arch, '--min-free-pct', '-1', '--max-swap-growth-mib', '-1',     # host-state guards off
              '--experiments-root', str(exp)]

    def call(*args):
        argv = ['p1', *args]
        return P.main(len(argv), *argv)

    def summary(name):
        return json.loads(next(exp.glob(f'{name}_*')).joinpath('summary.json').read_text())

    assert call('p1a', *common, '--n-images', '2', '--variant', 'T6', '--exp-id', 'VOD-E801') == 0
    s = summary('VOD-E801')
    assert s['status'] == 'complete' and s['result']['rule1']['passed']
    d = next(exp.glob('VOD-E801_*'))
    for name in ('config.json', 'command.txt', 'stdout.txt', 'stderr.txt', 'environment.json', 'per_image.csv',
                 'p1a_exactness.csv', 'split_rank2r.csv'):
        assert (d / name).exists(), name
    env = json.loads((d / 'environment.json').read_text())
    assert env['code_identity'] and len(env['vodepth_sha256']['combined']) == 64 and env['git_head']
    assert s['result']['subset']['salt'] == 'vod1-fid120' and s['result']['subset']['n'] == 2
    first_env = (d / 'environment.json').read_bytes()
    assert call('p1a', *common, '--n-images', '2', '--variant', 'T6', '--exp-id', 'VOD-E801', '--resume') == 0
    assert (d / 'environment.json').read_bytes() == first_env and list(d.glob('environment.resume*.json'))
    assert call('p1b', *common, '--n-images', '4', '--device', 'cpu', '--exp-id', 'VOD-E802') == 0
    assert len(summary('VOD-E802')['result']['drops']) == 2
    p1b = str(next(exp.glob('VOD-E802_*')))
    assert call('p1c', *common, '--n-images', '4', '--device', 'cpu', '--p1b', p1b, '--variants', 'T6,F9,F8,T4,D4',
                '--ranks', '4,8', '--decision-rank', '8', '--stats-images', '2', '--per-pair-images', '2',
                '--exp-id', 'VOD-E803') == 0
    s = summary('VOD-E803')
    assert s['status'] == 'complete' and s['result']['row5']['survivor_mode'] in T.MODES
    p1c = str(next(exp.glob('VOD-E803_*')))
    assert call('p1d', *common, '--n-images', '12', '--device', 'cpu', '--p1b', p1b, '--p1c', p1c,
                '--weights-b', str(tmp_path / 'b.pth'), '--arch-b', arch_b, '--variants', 'F9,T4', '--ranks', '4,8',
                '--modes', 'vanilla', '--whiten', 'both', '--stats-images', '2', '--folds', '3', '--min-patches', '2',
                '--draws', '100',
                '--exp-id', 'VOD-E804') == 0
    s = summary('VOD-E804')
    assert s['status'] == 'complete' and 'F9|vanilla' in s['result']['rule4'] and 'F9|vanilla+w' in s['result']['rule4']
    assert s['result']['rule4_primary']['variant'] == 'F9'
    # a failure is recorded with a non-zero exit code, never silently
    assert call('p1a', *common[:-2], '--experiments-root', str(exp), '--weights-l', str(tmp_path / 'missing.pth'),
                '--exp-id', 'VOD-E805') == 1
    assert summary('VOD-E805')['status'] == 'failed'


# ------------------------------------------------------------------------------------------------------------------
# Regression tests for the review fixes (registered definitions: VOD-PREREG.md §3, §5, §6 and VOD-E004)
# ------------------------------------------------------------------------------------------------------------------
F9_TINY = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]


def _res_rows(pair, mode, nums, dens, rank='32'):
    return [dict(pair=pair, rank=rank, mode=mode, matrix=m, white_num=n, white_den=d, white_rel=n / d)
            for m, n, d in zip(T.MATRICES, nums, dens)]


def _per_pair(pair, tap4, rank=32):
    a, b = (int(v) for v in pair.split('-'))
    return [dict(pair=pair, a=a, b=b, rank=rank, mode=m, n_images=4, tap4=v, rel_mean=v) for m, v in tap4.items()]


def test_row5_whitened_residual_is_a_ratio_of_sums_and_kills_i3_to_vanilla():
    """R_p = sum num / sum den over both applications and the 4 matrices (not a sum of per-matrix ratios). Here the
    sum of ratios would give a 58% cut (I3 survives); the registered ratio of sums gives 5% (KILL I3). With I3 killed
    the registered survivor is vanilla, even though the plain split beats vanilla on every pair."""
    dens = [1.0, 1000.0, 1000.0, 1000.0]
    res, pp = [], []
    for a, b in F9_TINY:
        p = f'{a}-{b}'
        res += _res_rows(p, 'vanilla', [0.5, 100, 100, 100], dens) + _res_rows(p, 'i3', [0.05, 95, 95, 95], dens)
        pp += _per_pair(p, dict(vanilla=1.0, i3=0.9, split=0.8, i3split=0.7))
    out = P._row5(pp, res, F9_TINY, 32, 1e-14, True)
    want = 1 - (0.05 + 285) / (0.5 + 300)
    assert abs(out['i3']['median_whitened_cut'] - want) <= 1e-12 and want < 0.15
    assert out['i3']['decision'] == 'KILL I3' and out['survivor_mode'] == 'vanilla'
    assert out['split_vs_vanilla_diagnostic']['worse'] == 0
    assert len(out['pairs']) == 9 and out['pairs'][0]['cut'] == pytest.approx(want)


@pytest.mark.parametrize('n_worse, survivor', [(5, 'i3'), (4, 'i3split')])
def test_row5_split_is_compared_with_alignment_alone(n_worse, survivor):
    """'The split is worse when its tap-4 is higher than with alignment alone' (i3split vs i3), and it stops being
    the default when worse on >= 5/9 pairs (i3split beats vanilla on every pair here)."""
    dens = [1.0] * 4
    res, pp = [], []
    for k, (a, b) in enumerate(F9_TINY):
        p = f'{a}-{b}'
        res += _res_rows(p, 'vanilla', [0.4] * 4, dens) + _res_rows(p, 'i3', [0.2] * 4, dens)
        pp += _per_pair(p, dict(vanilla=1.0, i3=0.5, split=0.9, i3split=0.6 if k < n_worse else 0.4))
    out = P._row5(pp, res, F9_TINY, 32, 1e-14, True)
    assert out['i3']['decision'] == 'I3 survives' and out['split']['compared_against'] == 'i3'
    assert out['split']['worse'] == n_worse and out['survivor_mode'] == survivor


def test_row5_undecided_without_statistics_or_exactness():
    pp = [r for a, b in F9_TINY for r in _per_pair(f'{a}-{b}', dict(vanilla=1.0, i3=0.5, split=0.9, i3split=0.4))]
    assert P._row5(pp, [], F9_TINY, 32, 1e-14, False)['survivor_mode'] is None
    res = [r for a, b in F9_TINY for r in _res_rows(f'{a}-{b}', 'vanilla', [0.4] * 4, [1.0] * 4)
           + _res_rows(f'{a}-{b}', 'i3', [0.2] * 4, [1.0] * 4)]
    assert P._row5(pp, res, F9_TINY, 32, 1e-14, True)['survivor_mode'] == 'i3split'
    assert P._row5(pp, res, F9_TINY, 32, 1e-3, True)['survivor_mode'] is None       # float64 exactness failed


def test_parser_defaults_match_the_preregistration():
    ap = P.build_parser()
    a = ap.parse_args(['p1a'])
    assert (a.subset_salt, a.pool, a.n_images, a.balance) == ('vod1-fid120', 120, 8, True)
    b = ap.parse_args(['p1b'])
    assert (b.subset_salt, b.pool, b.n_images, b.balance) == ('vod1-fid120', 120, 120, True)
    c = ap.parse_args(['p1c'])
    assert (c.subset_salt, c.pool, c.balance, c.decision_rank, c.stats_images) == ('vod1-fid120', 120, True, 32, -1)
    d = ap.parse_args(['p1d'])
    assert (d.subset_salt, d.n_images, d.balance, d.fold_salt, d.boot_seed) == ('vod1-p1d', 240, False, 'vod1-probe',
                                                                                 20261224)
    assert [float(v) for v in d.lambdas.split(',')] == [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    assert d.ridge_penalty == 'plain' and d.draws == 10000
    for x in (a, b, c, d):
        assert x.min_free_pct == 20 and x.max_swap_growth_mib == 768 and x.tokens == 1200
    items = P.variant_items(c.variants, [32, 64], ['vanilla', 'i3', 'split', 'i3split'])
    assert ('F9', [32, 64], ['vanilla', 'i3', 'i3split']) in items and ('F8', [64], ['vanilla', 'i3', 'i3split']) in items
    assert ('T24', [32, 64], ['vanilla']) in items
    with pytest.raises(ValueError):
        P.variant_items('F9:bogus', [32], ['vanilla'])


def test_balanced_fidelity_subset():
    fr = [P.Frame(f'{d}{i}', Path('x'), d, f'g{i}') for d, n in (('A', 100), ('B', 100), ('C', 30)) for i in range(n)]
    sub = P.balanced_subset(fr, 120, 'vod1-fid120')
    assert len(sub) == 120 and P.subset_counts(sub) == {'A': 45, 'B': 45, 'C': 30}       # C's shortfall shared
    sub2 = P.balanced_subset(list(reversed(fr)), 120, 'vod1-fid120')
    assert [f.id for f in sub] == [f.id for f in sub2]                                  # order-independent
    key = P._hkey('vod1-fid120')
    assert [key(f) for f in sub] == sorted(key(f) for f in sub)                          # hash order: P1a = prefix
    even = P.balanced_subset([f for f in fr if f.dataset != 'C'] + fr[200:230], 90, 's')
    assert P.subset_counts(even) == {'A': 30, 'B': 30, 'C': 30}
    assert len(P.balanced_subset(fr, 1000, 's')) == len(fr)


def test_group_bootstrap_is_stratified_by_family_and_clusters_are_namespaced():
    # family A: 2 groups (value 1), family B: 3 groups (value 0), one image each. Stratified -> every draw has 2 A
    # groups and 3 B groups, so the mean is exactly 0.4. The same group id 'g' in two families is two clusters.
    groups = ['g', 'h', 'g', 'k', 'm']
    fams = ['A', 'A', 'B', 'B', 'B']
    boot = P.group_bootstrap(groups, {'v': np.array([1.0, 1, 0, 0, 0])}, draws=2000, seed=3, strata=fams)
    assert np.allclose(boot['v'], 0.4)
    plain = P.group_bootstrap(groups, {'v': np.array([1.0, 1, 0, 0, 0])}, draws=2000, seed=3)
    assert plain['v'].std() > 0.05


def test_ridge_plain_penalty_matches_direct_solution_and_survives_singular_features():
    X, y, groups = _synthetic_probe(noise=0.5, seed=4)
    folds = np.array(group_kfold(groups, 3, salt='u'))
    lam = 7.0
    res = P.RidgeProbe([lam]).fit_predict(X, y, folds)
    for f in range(3):
        tr = [i for i in range(len(X)) if folds[i] != f]
        Xc = np.concatenate([X[i] - X[i].mean(0) for i in tr]).astype(np.float64)
        yc = np.concatenate([y[i] - y[i].mean() for i in tr])
        with np.errstate(all='ignore'):
            w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ yc)
        for i in np.nonzero(folds == f)[0]:
            with np.errstate(all='ignore'):
                want = P.si_log_rmse((X[i] - X[i].mean(0)) @ w, y[i] - y[i].mean())
            assert abs(res['g'][i] - want) <= 1e-5 * want
    # LayerNorm-like taps: every row sums to exactly 0, so X^T X is singular; the smallest registered lambda must
    # still give finite results (a Cholesky solve of a float32-accumulated Gram can fail here)
    rng = np.random.default_rng(0)
    Xl = []
    for Xi in X:
        Z = Xi * 30 + rng.normal(size=Xi.shape)
        Xl.append(((Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)).astype(np.float16))
    out = P.RidgeProbe().fit_predict(Xl, y, folds)
    assert np.isfinite(out['g']).all() and set(out['lam_at_grid_edge']) == {0, 1, 2}


def test_rule4_anomalous_negative_gap_keeps_low_rank():
    ids = [f'i{k}' for k in range(12)]
    groups = [f'g{k // 2}' for k in range(12)]
    rng = np.random.default_rng(0)
    base = rng.normal(0.3, 0.01, 12)
    per = {'L': dict(zip(ids, base)), 'B': dict(zip(ids, base - 0.05)),          # B better than L: gap < 0
           'F9|svd32|vanilla': dict(zip(ids, base - 0.01)), 'F9|svd64|vanilla': dict(zip(ids, base - 0.04))}
    out = P.probe_summary(per, ids, groups, 500, 0, None, {}, (32, 64), strata=['A'] * 12)
    rec = out['rule4']['F9|vanilla']
    assert out['gap_B_minus_L']['informative'] and rec['rank'] == 32 and rec['decision'].startswith('anomalous')
    assert out['rule4_primary']['mode_source'].startswith('fallback')


def test_memory_guards(tmp_path, monkeypatch):
    run = P.Run(P.allocate_dir('VOD-E950', 'guard', False, tmp_path / 'exp'), ['p1b'], {'cmd': 'p1b'})
    try:
        cpu = torch.device('cpu')
        run.limits.update(min_free_pct=20, max_swap_growth_mib=768, swap0_mib=1000.0)
        monkeypatch.setattr(P, 'mac_memory', lambda: (1500.0, 50))
        P.check_guards(run, cpu, None)                                  # 500 MiB growth, 50% free: fine
        monkeypatch.setattr(P, 'mac_memory', lambda: (1900.0, 50))
        with pytest.raises(P.GuardError, match='swap grew'):
            P.check_guards(run, cpu, None)
        monkeypatch.setattr(P, 'mac_memory', lambda: (1000.0, 12))
        with pytest.raises(P.GuardError, match='free memory'):
            P.check_guards(run, cpu, None)
        monkeypatch.setattr(P, 'mac_memory', lambda: (None, None))      # unreadable: not a failure
        P.check_guards(run, cpu, None)
    finally:
        run.close()
    assert (run.out / 'stdout.txt').exists() and (run.out / 'stderr.txt').exists()


def test_p1b_greedy_cut_by_deadline_is_partial(tmp_path, monkeypatch):
    man = _cohort(tmp_path)
    items, _ = P.prepare(P.load_frames(man, None, None)[:3], tokens=16, targets=False)
    base = tiny_vit().float()
    real = P._fidelity_phase

    def cut_greedy(run, phase, *a, **k):
        return real(run, phase, *a, **k) if phase == 'single' else False
    monkeypatch.setattr(P, '_fidelity_phase', cut_greedy)
    run = P.Run(P.allocate_dir('VOD-E951', 'p1b', False, tmp_path / 'exp'), ['p1b'], {'cmd': 'p1b'})
    try:
        res = P.run_p1b(run, base, items, torch.device('cpu'), 'ln', float('inf'))
    finally:
        run.close()
    assert res['not_run'] and res['complete'] is False and 'drops' not in res
    assert (run.out / 'p1b_skip.csv').exists()


def test_p1a_split_rank2r_check_is_registered_and_detects_a_broken_split(monkeypatch):
    base = tiny_vit()
    ok = P.split_rank2r_check(base)
    assert ok['passed'] and ok['max_ratio'] <= 1e-10 and len(ok['rows']) == 4 * 2 * 2
    real = T.tie_matrix
    monkeypatch.setattr(T, 'tie_matrix', lambda Wa, Wb, r, split=False, **k: real(Wa, Wb, r, False))
    assert not P.split_rank2r_check(base)['passed']      # vanilla at rank r cannot hold a rank-2r difference


def test_loader_reads_cohort_py_frames_records(tmp_path):
    """The record layout written by research_reset/vodepth/cohort.py (convert / collect_done): id, dataset and family,
    group and scene, bucket, role and split, npz relative to the frames file folder, status; layout s7 = rgb HxWx3
    uint8 and planar depth on a coarser label grid with 0 = invalid. Non-'ok' records are skipped and reported;
    duplicated ids are refused."""
    from research_reset.data.interface import group_bucket
    rng = np.random.default_rng(1)
    (tmp_path / 'ARKitScenes').mkdir()
    recs, k = [], 0
    while sum(r['role'] == 'dev_select' for r in recs) < 3:
        g = str(40000 + k)
        k += 1
        b = group_bucket('ARKitScenes', g, 'vod1')
        role = 'dev_select' if 80 <= b <= 89 else ('train' if b < 80 else None)
        if role is None or (role == 'train' and any(r['role'] == 'train' for r in recs)):
            continue
        fid = f'{k:016x}'
        depth = np.where(rng.random((18, 24)) > 0.2, 1.5 + rng.random((18, 24)), 0).astype(np.float32)
        np.savez_compressed(tmp_path / 'ARKitScenes' / f'{fid}.npz', rgb=(rng.random((42, 56, 3)) * 255).astype(np.uint8),
                            depth=depth, valid=depth > 0, K=np.eye(3), K_rgb=np.eye(3), k=np.eye(3, dtype=np.float32))
        recs.append(dict(id=fid, dataset='ARKitScenes', family='ARKitScenes', group=g, scene=g, bucket=b, role=role,
                         split=role, npz=f'ARKitScenes/{fid}.npz', status='ok'))
    recs.append(dict(id='bad', dataset='ARKitScenes', group=recs[0]['group'], role='dev_select', bucket=recs[0]['bucket'],
                     status='failed', reason='HTTP 404'))
    man = tmp_path / 'frames.jsonl'
    man.write_text('\n'.join(json.dumps(r) for r in recs))
    skipped = []
    frames = P.load_frames(man, None, (80, 89), ['dev_select'], skipped=skipped)
    assert len(frames) == 3 and all(f.path.is_file() and f.role == 'dev_select' for f in frames)
    assert skipped == [dict(id='bad', status='failed', reason='HTTP 404')]
    items, failures = P.prepare(frames, 16, True)
    assert not failures and all(len(it.y) > 0 and np.isfinite(it.y).all() for it in items)
    man.write_text('\n'.join(json.dumps(r) for r in recs + recs[:1]))
    with pytest.raises(ValueError, match='duplicated'):
        P.load_frames(man, None, (80, 89), ['dev_select'])


def test_vit_l_trunk_parameter_counts_match_round17_and_prereg():
    non_trunk = 190_983_055 - 163_828_736                      # R15 §1.2 rows 5-11 (T22 r32 total - its trunk)
    assert T.plan_trunk_params(1024, 6, 9, 64) + non_trunk == 237_151_119          # R17 F9 r64 (DINOv2)
    assert T.plan_trunk_params(1024, 8, 8, 64) + non_trunk == 247_636_879          # VOD-PREREG F8-r64
    assert T.plan_trunk_params(1024, 6, 9, 32) + non_trunk == 227_713_935          # R15 F9 fallback
    assert T.plan_trunk_params(1024, 2, 11, 32) + non_trunk == 204_645_263         # R15 T24 r32


# ------------------------------------------------------------------------------------------------------------------
# ALG-2 PS / PSc tie metric and per-matrix rank maps (tying.py docstring "Tie metric", "Per-matrix rank maps")
# ------------------------------------------------------------------------------------------------------------------
def _spd(n, cond=1e3, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))[0]
    return (Q * torch.logspace(0, -math.log10(cond), n, dtype=torch.float64)) @ Q.T


def _ridged(C, eps):
    return T.ridge_moment(C, eps)[0]


@pytest.mark.parametrize('eps', [1e-6, 1e-4, 1e-2])
def test_ps_reproduces_the_meanc_split_when_both_statistics_are_equal(eps):
    """C_a = C_b = C: P = C'/2, so PS gives meanC+w's shared matrix and both deltas (same ridge eps: meanC's
    eps * mean eigenvalue of C-bar = eps tr(C)/d). Tolerance: max |difference| <= 1e-12 max |W| (float64; observed
    ~1e-14)."""
    Wa, Wb = _pair(out=24, inp=16, seed=4)
    C = _spd(16, seed=1)
    for r in (0, 1, 3, 8, 'full'):
        mc = T.PairTie.from_tie_matrix(T.tie_matrix(Wa, Wb, r, split=True, Ca=C, Cb=C, whiten=True, eps=eps))
        ps = T.ps_tie(Wa, Wb, r, C, C, eps=eps)
        tol = 1e-12 * float(Wa.abs().max())
        assert float((mc.Ws - ps.Ws).abs().max()) <= tol, r
        for u in 'ab':
            assert float((mc.delta(u) - ps.delta(u)).abs().max()) <= tol, (r, u)
        assert ps.bias_shift_a is None and ps.bias_shift_b is None
        if r == 0:
            assert ps.lora_a is None and torch.allclose(ps.Ws, (Wa + Wb) / 2, rtol=0, atol=tol)
    assert T.build_tie(Wa, Wb, 3, 'ps', C, C, eps=eps).info['metric'] == 'ps'


def test_ps_objective_is_the_tail_of_the_parallel_sum_spectrum_and_never_worse_than_meanc():
    """J_PS = sum_{i>2r} sigma_i^2(D P^1/2) on the ridged construction statistics, and J_PS <= J_meanC (same ridge, same
    bytes) on random SPD pairs; the docstring's worked example gives J_PS = 2 x 0.01/1.01 = 0.0198 vs J_meanC =
    0.505."""
    for seed in range(6):
        Wa, Wb = _pair(out=20, inp=12, seed=10 + seed)
        Ca, Cb = _spd(12, cond=10 ** (1 + seed % 3), seed=seed), _spd(12, cond=1e2, seed=100 + seed)
        for eps in (1e-6, 1e-3):
            Car, Cbr = _ridged(Ca, eps), _ridged(Cb, eps)
            P, _ = T.parallel_sum(Car, Cbr)
            assert torch.allclose(P, torch.linalg.inv(torch.linalg.inv(Car) + torch.linalg.inv(Cbr)), rtol=1e-9,
                                  atol=1e-12)
            Ph, _ = T._spd_sqrt_pair(P)
            s = torch.linalg.svdvals((Wa - Wb) @ Ph)
            for r in (1, 2, 4):
                ps = T.ps_tie(Wa, Wb, r, Ca, Cb, eps=eps)
                j_ps = T.pair_objective(Wa, Wb, ps, Car, Cbr)
                tail = float((s[2 * r:] ** 2).sum())
                assert j_ps == pytest.approx(tail, rel=1e-9) and ps.info['J'] == pytest.approx(tail, rel=1e-9)
                mc = T.build_tie(Wa, Wb, r, 'meanC', Ca, Cb, eps=eps)
                j_mc = T.pair_objective(Wa, Wb, mc, Car, Cbr)
                assert j_ps <= j_mc * (1 + 1e-12), (seed, eps, r)
                parts = T.pair_objective(Wa, Wb, ps, Car, Cbr, per_application=True)
                assert parts['J'] == pytest.approx(parts['a'] + parts['b']) == pytest.approx(j_ps)
    Ca, Cb, D = torch.diag(torch.tensor([1.0, 0.01], dtype=torch.float64)), \
        torch.diag(torch.tensor([0.01, 1.0], dtype=torch.float64)), torch.eye(2, dtype=torch.float64)
    ps = T.ps_tie(D, torch.zeros(2, 2, dtype=torch.float64), 0, Ca, Cb, eps=1e-12)
    mc = T.build_tie(D, torch.zeros(2, 2, dtype=torch.float64), 0, 'meanC', Ca, Cb, eps=1e-12)
    assert T.pair_objective(D, 0 * D, ps, Ca, Cb) == pytest.approx(2 * 0.01 / 1.01, rel=1e-6)       # 0.0198
    assert T.pair_objective(D, 0 * D, mc, Ca, Cb) == pytest.approx(0.505, rel=1e-6)


def test_alternating_least_squares_from_random_starts_never_beats_ps():
    """Global optimality of PS over (W_s, Delta_a, Delta_b) with rank(Delta_u) <= r: alternating exact minimisation
    (W_s closed form; Delta_u = trunc_r((W_u - W_s) C_u^1/2) C_u^-1/2) from 20 random starts never gets below J_PS by
    more than 1e-9 relative, and every ALS run is monotone (small dims)."""
    g = torch.Generator().manual_seed(7)
    Wa, Wb = _pair(out=10, inp=8, seed=21)
    Ca, Cb = _ridged(_spd(8, cond=1e2, seed=3), 1e-4), _ridged(_spd(8, cond=1e3, seed=4), 1e-4)
    r = 2
    j_ps = T.pair_objective(Wa, Wb, T.ps_tie(Wa, Wb, r, Ca, Cb, eps=1e-300), Ca, Cb)
    S = Ca + Cb
    best = math.inf
    for _ in range(20):
        Da = T.truncated_svd(torch.randn(10, 8, generator=g, dtype=torch.float64), r)
        Db = T.truncated_svd(torch.randn(10, 8, generator=g, dtype=torch.float64), r)
        Da, Db = (Da[0] * Da[1]) @ Da[2], (Db[0] * Db[1]) @ Db[2]
        hist = []
        for _ in range(200):
            Ws = torch.linalg.solve(S, (Ca @ (Wa - Da).T + Cb @ (Wb - Db).T)).T
            U, s_, Vt = T.truncated_svd(Wa - Ws, r, Ca, eps=0.0)
            Da = (U * s_) @ Vt
            U, s_, Vt = T.truncated_svd(Wb - Ws, r, Cb, eps=0.0)
            Db = (U * s_) @ Vt
            hist.append(T.whitened_error(Wa - Ws - Da, Ca) + T.whitened_error(Wb - Ws - Db, Cb))
        assert all(h2 <= h1 * (1 + 1e-10) for h1, h2 in zip(hist, hist[1:]))
        best = min(best, hist[-1])
    assert best >= j_ps * (1 - 1e-9)


def _moments(n=4000, d=12, shift=1.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64) * 0.4
    X = torch.randn(n, d, generator=g, dtype=torch.float64) @ A + shift * torch.randn(d, generator=g,
                                                                                         dtype=torch.float64)
    return X.T @ X / n, X.mean(0), X


def test_psc_preserves_the_mean_output_exactly_and_beats_ps_on_data_with_nonzero_means():
    """psc: (W_s + Delta_u) mu_u + b_u' = W_u mu_u + b_u (to float64 rounding), on the sample itself too; its expected
    output error (with the refit bias) is below PS's without refit and no worse than PS followed by the same bias
    refit (psc is the joint optimum in the centred metric)."""
    Wa, Wb = _pair(out=16, inp=12, seed=31)
    ba, bb = torch.randn(16, dtype=torch.float64), torch.randn(16, dtype=torch.float64)
    Ca, mua, Xa = _moments(seed=1)
    Cb, mub, Xb = _moments(seed=2)
    for r in (1, 3):
        psc = T.ps_tie(Wa, Wb, r, Ca, Cb, eps=1e-10, mu_a=mua, mu_b=mub, centred=True)
        ps = T.ps_tie(Wa, Wb, r, Ca, Cb, eps=1e-10)
        for u, W, b, mu, X in (('a', Wa, ba, mua, Xa), ('b', Wb, bb, mub, Xb)):
            b2 = b + psc.bias_shift(u)
            assert torch.allclose(psc.effective(u) @ mu + b2, W @ mu + b, rtol=0, atol=1e-12 * float(W.abs().max()))
            assert torch.allclose((X @ psc.effective(u).T + b2).mean(0), (X @ W.T + b).mean(0), rtol=0, atol=1e-10)
        j_psc = T.pair_objective(Wa, Wb, psc, Ca, Cb, mua, mub)
        j_ps = T.pair_objective(Wa, Wb, ps, Ca, Cb, mua, mub)
        refit = T.PairTie(ps.Ws, ps.lora_a, ps.lora_b, (Wa - ps.effective('a')) @ mua, (Wb - ps.effective('b')) @ mub)
        j_refit = T.pair_objective(Wa, Wb, refit, Ca, Cb, mua, mub)
        assert j_psc < 0.9 * j_ps and j_psc <= j_refit * (1 + 1e-9) and j_refit <= j_ps
        # the objective with the bias shift equals the empirical mean squared output error on the sample
        emp = sum(float(((X @ W.T + b) - (X @ psc.effective(u).T + b + psc.bias_shift(u))).pow(2).sum(1).mean())
                  for u, W, b, X in (('a', Wa, ba, Xa), ('b', Wb, bb, Xb)))
        assert j_psc == pytest.approx(emp, rel=1e-9)
    with pytest.raises(ValueError, match='input means'):
        T.ps_tie(Wa, Wb, 1, Ca, Cb, centred=True)
    with pytest.raises(ValueError, match='mu_a is needed'):
        T.pair_objective(Wa, Wb, psc, Ca, Cb)


def _capture_inputs(block, x):
    """Inputs of the four Linears of `block` on token stream x (B, N, d), flattened to (tokens, in)."""
    got, hs = {}, []
    for m in T.MATRICES:
        hs.append(T._linear(block, m).register_forward_pre_hook(
            lambda mod, inp, m=m: got.__setitem__(m, inp[0].reshape(-1, inp[0].shape[-1]))))
    block(x)
    for h in hs:
        h.remove()
    return got


@pytest.mark.parametrize('mode', ['split', 'i3split'])
def test_psc_builder_keeps_every_tied_linear_mean_output_and_the_parameter_count(mode):
    """Builder level, float64 tiny ViT: statistics with means on the images; every tied Linear of the psc trunk gives
    the same mean output as the original (I3-aligned for block b) Linear on the untied model's own inputs. The metric
    never changes unique_params or the trainable tensors' names and shapes."""
    base = tiny_vit()
    x = images(2)
    stats, means, counts = T.collect_input_stats(base, [x], [1, 2], acc_dtype=torch.float64, with_means=True)
    assert set(counts[1]) == set(T.MATRICES) and len({counts[1][m] for m in T.MATRICES}) == 1
    b = T.TyingBuilder(base, stats=stats, means=means)
    trunks = {m: b.build(T.variant('P1-2', 6, rank=2, mode=mode, whiten=True, tie_metric=m))
              for m in T.TIE_METRICS}
    assert len({t.unique_params() for t in trunks.values()}) == 1
    assert len({tuple((n, tuple(p.shape)) for n, p in t.named_parameters()) for t in trunks.values()}) == 1
    assert {r['metric'] for r in b.tie_log} == {'ps', 'psc'} and len(b.tie_log) == 8
    trunk = trunks['psc']
    h = base.prepare_tokens_with_masks(x)
    h1 = base.blocks[0](h)
    h2 = base.blocks[1](h1)
    ref_b = T.aligned_block(base.blocks[2], b.alignment(1, 2), HEADS) if mode == 'i3split' else base.blocks[2]
    for app, ref, hin in ((trunk.apps[1], base.blocks[1], h1), (trunk.apps[2], ref_b, h2)):
        xin = _capture_inputs(ref, hin)
        for m in T.MATRICES:
            got = T._linear(app, m)(xin[m]).mean(0)
            want = T._linear(ref, m)(xin[m]).mean(0)
            assert torch.allclose(got, want, rtol=0, atol=1e-9 * float(want.abs().max())), (m, mode)
    # without means psc is refused with a clear error; ps (and meanC) still build from the same statistics
    b2 = T.TyingBuilder(base, stats=stats)
    with pytest.raises(ValueError, match='per-block input means'):
        b2.build(T.variant('P1-2', 6, rank=2, mode=mode, whiten=True, tie_metric='psc'))
    b2.build(T.variant('P1-2', 6, rank=2, mode=mode, whiten=True, tie_metric='ps'))
    # collect_input_stats with means leaves C bit for bit unchanged
    plain = T.collect_input_stats(base, [x], [1, 2], acc_dtype=torch.float64)
    assert all(torch.equal(plain[k][m], stats[k][m]) for k in (1, 2) for m in T.MATRICES)
    assert torch.allclose(means[1]['qkv'], _capture_inputs(base.blocks[1], h1)['qkv'].mean(0), atol=1e-12)


def test_tie_metric_spec_rules_and_labels():
    base_kw = dict(rank=4, mode='i3split', whiten=True)
    assert T.variant('F9', 24, **base_kw).label == 'F9|svd4|i3split+w'                 # default label unchanged
    assert T.variant('F9', 24, tie_metric='ps', **base_kw).label == 'F9|svd4|i3split+w+ps@0.0001'
    assert T.variant('F9', 24, tie_metric='psc', ps_eps=1e-6, **base_kw).label == 'F9|svd4|i3split+w+psc@1e-06'
    with pytest.raises(ValueError, match='whiten=True'):
        T.variant('F9', 24, rank=4, mode='i3split', tie_metric='ps')
    with pytest.raises(ValueError, match='2r split'):
        T.variant('F9', 24, rank=4, mode='i3', whiten=True, tie_metric='ps')
    with pytest.raises(ValueError, match='tie_metric'):
        T.variant('F9', 24, tie_metric='pss', **base_kw)
    with pytest.raises(ValueError, match='ps_eps'):
        T.variant('F9', 24, tie_metric='ps', ps_eps=0.0, **base_kw)
    assert T.variant('L', 24).label == 'L'


def test_rank_map_parsing_digest_and_validation(tmp_path):
    doc = {'default_rank': 8, 'pairs': {'3-4': {'fc2': 'untie', 'qkv': 2}, '1-2': {'proj': 0}}, 'note': 'x'}
    default, entries = T.parse_rank_map(doc)
    assert default == 8 and entries == (((1, 2), 'proj', 0), ((3, 4), 'qkv', 2), ((3, 4), 'fc2', 'untie'))
    p = tmp_path / 'map.json'
    p.write_text(json.dumps(doc, indent=3))
    d2, e2, sha = T.load_rank_map(p)
    assert (d2, e2) == (default, entries) and len(sha) == 64
    other = {'pairs': {'1-2': {'proj': 0}, '3-4': {'qkv': 2, 'fc2': 'untie'}}}
    assert T.rank_map_digest(T.parse_rank_map(other)[1]) == T.rank_map_digest(entries)   # layout-independent
    spec = T.variant('F9', 6, rank=4, mode='i3split', rank_map=entries)
    assert spec.label == f'F9|svd4|i3split|rm{T.rank_map_digest(entries)[:10]}'
    assert spec.pair_ranks(3, 4) == {'qkv': 2, 'proj': 4, 'fc1': 4, 'fc2': 'untie'}
    assert T.variant('F9', 6, rank=4).pair_ranks(1, 2) is None
    for bad, msg in (({'pairs': {'1-2': {'qkv': -1}}}, 'integer >= 0'), ({'pairs': {'1-2': {'qkv': True}}}, 'integer'),
                     ({'pairs': {'1-2': {'attn': 2}}}, 'unknown matrix'), ({'pairs': {'1+2': {'qkv': 2}}}, '"a-b"'),
                     ({'pairs': {}, 'ranks': 1}, 'unknown keys'), ({'default_rank': 'x', 'pairs': {}}, 'default_rank'),
                     ({'pairs': {'1-2': {'qkv': 'full'}}}, 'integer >= 0 or')):
        with pytest.raises(ValueError, match=msg):
            T.parse_rank_map(bad)
    with pytest.raises(ValueError, match='not tied pairs'):
        T.variant('F9', 6, rank=4, rank_map=T.parse_rank_map({'pairs': {'2-3': {'qkv': 1}}})[1])
    base = tiny_vit()
    cap = T.break_even_rank(DIM, DIM)                                # proj 64 x 64 -> r* = 16
    assert cap == 16 and T.break_even_rank(1024, 1024) == 256 and T.break_even_rank(3072, 1024) == 384
    assert T.break_even_rank(1024, 4096) == T.break_even_rank(4096, 1024) == 409
    T.TyingBuilder(base).build(T.variant('F9', 6, rank=2, rank_map={(1, 2): {'proj': cap}}))
    with pytest.raises(ValueError, match='outside 0..16'):
        T.TyingBuilder(base).build(T.variant('F9', 6, rank=2, rank_map={(1, 2): {'proj': cap + 1}}))


RANK_MAPS = [
    {(1, 2): {'qkv': 'untie', 'fc1': 0, 'fc2': 5}, (3, 4): {'proj': 'untie', 'fc2': 'untie'}},
    {(1, 2): {m: 'untie' for m in T.MATRICES}},
    {(3, 4): {'qkv': 24, 'proj': 16, 'fc1': 25, 'fc2': 25}},             # every matrix at its r*
]


def _brute_force_params(module):
    """Count every distinct Parameter tensor reachable through any module's own _parameters (and check storages are
    distinct, so an untied matrix really holds its own weights)."""
    seen, ptrs, n = set(), set(), 0
    for mod in module.modules():
        for p in mod._parameters.values():
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            ptrs.add(p.data_ptr())
            n += p.numel()
    assert len(ptrs) == len(seen)
    return n


@pytest.mark.parametrize('k', range(len(RANK_MAPS)))
@pytest.mark.parametrize('mode', ['vanilla', 'i3split'])
def test_rank_map_parameter_accounting_matches_a_brute_force_count(k, mode):
    """unique_params of a rank-mapped trunk = tying.spec_trunk_params = a brute-force count of distinct Parameters:
    an untied matrix costs both private copies, rank r costs r (in + out) per application, rank 0 none."""
    base = tiny_vit()
    spec = T.variant('F9', 6, rank=3, mode=mode, rank_map=RANK_MAPS[k])
    trunk = T.TyingBuilder(base).build(spec)
    want = T.spec_trunk_params(spec, DIM, n_pos=17)
    assert trunk.unique_params() == want == _brute_force_params(trunk)
    # the uniform map-free spec agrees with the Round 15 plan arithmetic
    assert T.spec_trunk_params(T.variant('F9', 6, rank=3, mode=mode), DIM, n_pos=17) == \
        T.plan_trunk_params(DIM, 2, 2, 3, n_pos=17) == T.TyingBuilder(base).build(T.variant('F9', 6, rank=3,
                                                                                            mode=mode)).unique_params()
    lora = T.spec_lora_params(spec, DIM)
    for i, blk in enumerate(spec.blocks):
        if blk in lora:
            got = sum(p.numel() for n, p in trunk.apps[i].named_parameters() if n.split('.')[-1] in ('lora_A',
                                                                                                    'lora_B'))
            assert got == lora[blk], (blk, got, lora[blk])
    for sw, (a, b) in zip(trunk.shared, spec.pairs):
        ranks = spec.pair_ranks(a, b)
        for m in T.MATRICES:
            la, lb = (T._linear(trunk.apps[spec.blocks.index(u)], m) for u in (a, b))
            if ranks[m] == 'untie':
                assert m not in sw.w and la.shared_weight is not lb.shared_weight and la.rank == lb.rank == 0
            else:
                assert la.shared_weight is lb.shared_weight is sw.w[m] and la.rank == ranks[m]
    # the uniform-rank path is untouched: no 'untied' attribute and no rank-map label
    plain = T.TyingBuilder(base).build(T.variant('F9', 6, rank=3, mode=mode))
    assert all(not hasattr(sw, 'untied') for sw in plain.shared) and '|rm' not in plain.spec.label


def test_untying_every_matrix_of_a_pair_reproduces_the_untied_model_exactly():
    """All four matrices untied (block b I3-aligned, function-preserving) -> the trunk equals L to 1e-12; untying one
    matrix leaves that matrix's effective weight exactly the original."""
    base = tiny_vit()
    b = T.TyingBuilder(base)
    x = images()
    ref = b.build(T.variant('L', 6))(x)
    full = {(1, 2): {m: 'untie' for m in T.MATRICES}, (3, 4): {m: 'untie' for m in T.MATRICES}}
    out = b.build(T.variant('F9', 6, rank=2, mode='i3split', rank_map=full))(x)
    assert max(max_rel(o, r) for o, r in zip(out, ref)) <= 1e-12
    trunk = b.build(T.variant('F9', 6, rank=2, mode='i3split', rank_map={(1, 2): {'fc1': 'untie'}}))
    Pa, Pb = b.params(1, 2, True)
    assert torch.equal(trunk.apps[1].mlp.fc1.effective_weight(), Pa['fc1.weight'])
    assert torch.equal(trunk.apps[2].mlp.fc1.effective_weight(), Pb['fc1.weight'])
    assert not torch.equal(trunk.apps[1].mlp.fc2.effective_weight(), Pa['fc2.weight'])     # still tied at rank 2


def test_ps_rank_map_builds_each_matrix_at_its_own_rank():
    """Whitened PS with a rank map: each tied matrix gets its own LoRA rank, untied matrices stay private, and the
    PS construction of each (pair, matrix) is the pure function's on the builder's aligned inputs."""
    base = tiny_vit()
    stats = T.collect_input_stats(base, [images(1)], [1, 2, 3, 4], acc_dtype=torch.float64)
    b = T.TyingBuilder(base, stats=stats)
    rm = {(1, 2): {'qkv': 1, 'proj': 'untie', 'fc2': 6}}
    spec = T.variant('F9', 6, rank=3, mode='i3split', whiten=True, tie_metric='ps', rank_map=rm)
    trunk = b.build(spec)
    assert trunk.unique_params() == T.spec_trunk_params(spec, DIM, n_pos=17)
    assert [(r['pair'], r['matrix'], r['rank']) for r in b.tie_log] == \
        [('1-2', 'qkv', 1), ('1-2', 'fc1', 3), ('1-2', 'fc2', 6)] + [('3-4', m, 3) for m in T.MATRICES]
    inp = b.pair_inputs(1, 2, True)
    t = T.ps_tie(inp['Pa']['fc2.weight'], inp['Pb']['fc2.weight'], 6, inp['Ca']['fc2'], inp['Cb']['fc2'])
    assert torch.equal(trunk.apps[1].mlp.fc2.effective_weight(), t.effective('a'))
    assert torch.equal(trunk.apps[2].mlp.fc2.effective_weight(), t.effective('b'))
    # the whitened meanC split with the same map: each matrix is tie_matrix at its own rank on the mean statistics
    mc = b.build(T.variant('F9', 6, rank=3, mode='i3split', whiten=True, rank_map=rm))
    assert mc.unique_params() == trunk.unique_params()
    for m, r in (('qkv', 1), ('fc1', 3), ('fc2', 6)):
        Ws, LA, LB = T.tie_matrix(inp['Pa'][m + '.weight'], inp['Pb'][m + '.weight'], r, split=True, Ca=inp['Ca'][m],
                                  Cb=inp['Cb'][m], whiten=True)
        for app, L in ((mc.apps[1], LA), (mc.apps[2], LB)):
            lin = T._linear(app, m)
            assert lin.rank == r and torch.allclose(lin.effective_weight(), Ws + L[1] @ L[0], rtol=0, atol=1e-10)
    assert T._linear(mc.apps[1], 'proj').rank == 0 and 'proj' not in mc.shared[0].w


def test_ps_projects_statistics_with_rounding_size_negative_eigenvalues_onto_the_psd_cone():
    """fp32-accumulated or centred statistics can be slightly indefinite; when the ridge does not cover that, ridge_spd
    clamps the eigenvalues at 0 (as meanC's psd_sqrt does) and ridges again, so the construction stays finite and
    equals the PS tie of the projected statistics; ordinary statistics take the plain Cholesky path."""
    Wa, Wb = _pair(out=14, inp=10, seed=41)
    g = torch.Generator().manual_seed(2)
    Q = torch.linalg.qr(torch.randn(10, 10, generator=g, dtype=torch.float64))[0]
    e = torch.linspace(1.0, 0.1, 10, dtype=torch.float64)
    e[-1] = -0.05                                                  # well beyond the ridge 1e-6 tr(C)/d
    Cbad, Cok = (Q * e) @ Q.T, _spd(10, seed=6)
    t = T.ps_tie(Wa, Wb, 2, Cbad, Cok, eps=1e-6)
    assert t.info['psd_projected_a'] and not t.info['psd_projected_b']
    assert all(torch.isfinite(x).all() for x in (t.Ws, t.delta('a'), t.delta('b')))
    ref = T.ps_tie(Wa, Wb, 2, (Q * e.clamp_min(0)) @ Q.T, Cok, eps=1e-6)
    assert not ref.info['psd_projected_a']
    assert torch.allclose(t.effective('a'), ref.effective('a'), rtol=0, atol=1e-10 * float(Wa.abs().max()))
    assert T.pair_objective(Wa, Wb, t, T.ridge_spd(Cbad, 1e-6)[0], T.ridge_spd(Cok, 1e-6)[0]) == \
        pytest.approx(t.info['J'], rel=1e-8)
    with pytest.raises(ValueError, match='trace'):
        T.ps_tie(Wa, Wb, 2, torch.zeros(10, 10, dtype=torch.float64), Cok)


def test_check_rank_map_caps_refuses_exactly_what_the_builder_refuses():
    """Review fix (track A review, finding A-R2): check_rank_map_caps (the shape-only check a runner calls before any
    expensive work) and TyingBuilder.tie_pair apply the same rule 0..r* or 'untie', to listed and default ranks, with
    the same message; tiny ViT d = 64: qkv 24, proj 16, fc1 / fc2 25."""
    base = tiny_vit()
    caps = {m: T.break_even_rank(*s) for m, s in T.matrix_shapes(DIM).items()}
    assert caps == {'qkv': 24, 'proj': 16, 'fc1': 25, 'fc2': 25}
    T.check_rank_map_caps(T.variant('F9', 6, rank=40, mode='i3split'), DIM)          # no map: uniform rank unchecked
    for m, cap in caps.items():
        for r, ok in ((cap, True), (cap + 1, False), ('untie', True)):
            spec = T.variant('F9', 6, rank=2, mode='i3split', rank_map={(1, 2): {m: r}})
            if ok:
                T.check_rank_map_caps(spec, DIM)
                T.TyingBuilder(base).build(spec)
            else:
                with pytest.raises(ValueError, match=rf'\(1, 2\) {m}: rank {r} outside 0..{cap}') as e1:
                    T.check_rank_map_caps(spec, DIM)
                with pytest.raises(ValueError) as e2:
                    T.TyingBuilder(base).build(spec)
                assert str(e1.value) == str(e2.value)
    spec = T.variant('F9', 6, rank=17, mode='i3split', rank_map={(1, 2): {'qkv': 1}})   # default rank 17 > proj r* 16
    with pytest.raises(ValueError, match=r'\(1, 2\) proj: rank 17 outside 0..16'):
        T.check_rank_map_caps(spec, DIM)
    with pytest.raises(ValueError, match=r'\(1, 2\) proj: rank 17 outside 0..16'):
        T.TyingBuilder(base).build(spec)


# ------------------------------------------------------------------------------------------------------------------
# Composed pair MLP (VOD-E024; module docstring "Composed pair MLP")
# ------------------------------------------------------------------------------------------------------------------
HID = 4 * DIM
UNTIE_ATTN = {(1, 2): {'qkv': 'untie', 'proj': 'untie'}, (3, 4): {'qkv': 'untie', 'proj': 'untie'}}


def _stats_means(base, n=1):
    st, mu, _ = T.collect_input_stats(base, [images(n)], [1, 2, 3, 4], acc_dtype=torch.float64, with_means=True)
    return st, mu


def test_mlp_plan_parsing_digest_label_and_refusals(tmp_path):
    doc = {'pairs': {'3-4': {'kappa': 200, 'r1': 'untie', 'fc2': 7}, '1-2': {'kappa': 160, 'r1': 5, 'fc2': 'untie',
                                                                          'eps': 0.1}}, 'note': 'x'}
    plan = T.parse_mlp_plan(doc)
    assert [e.pair for e in plan] == [(1, 2), (3, 4)] and plan[0] == T.MlpPlanEntry((1, 2), 160, 5, 'untie')
    assert plan[1].eps == T.COMPOSED_RIDGE_EPS == 0.1 and plan[1].damp == T.COMPOSED_OBS_DAMP == 0.01
    p = tmp_path / 'composed.json'
    p.write_text(json.dumps({'format': 'x', 'mlp_plan': doc, 'pairs': {}}))       # a composed.json carries it
    got, sha = T.load_mlp_plan(p)
    assert got == plan and len(sha) == 64
    assert T.parse_mlp_plan(T.mlp_plan_doc(plan)) == plan
    dg = T.mlp_plan_digest(plan)
    assert dg == T.mlp_plan_digest({(3, 4): dict(kappa=200, r1='untie', fc2=7), '1-2': dict(kappa=160, r1=5,
                                                                                           fc2='untie')})
    kw = dict(rank=3, mode='i3split', whiten=True, tie_metric='ps')
    spec = T.variant('F9', 6, mlp_plan=plan, **kw)
    assert spec.label == f'F9|svd3|i3split+w+ps@0.0001|mp{dg[:10]}' and spec.mlp_entry(3, 4) == plan[1]
    assert spec.mlp_entry(2, 3) is None and spec.mlp_plan_digest == dg
    plain = T.variant('F9', 6, **kw)                              # no plan: label, fields and positional form unchanged
    assert plain.label == 'F9|svd3|i3split+w+ps@0.0001' and plain.mlp_plan == () and plain.mlp_plan_digest is None
    assert T.TieSpec('x', (0, 1), ((0, 1),), (1, 2), 2, 'split', True, 'ps', 1e-4, ()).mlp_plan == ()
    keep = tuple(range(0, 2 * 120, 2))
    with_keep = T.parse_mlp_plan({'pairs': {'1-2': {'kappa': 120, 'r1': 5, 'fc2': 3, 'keep': list(keep),
                                                    'keep_sha256': T.keep_sha256(keep)}}})
    assert with_keep[0].keep == keep and T.mlp_plan_digest(with_keep) != T.mlp_plan_digest(
        {'1-2': dict(kappa=120, r1=5, fc2=3)})
    assert T.keep_sha256(np.isin(np.arange(HID), keep)) == T.keep_sha256(list(keep))
    for bad, msg in (({'pairs': {'1-2': {'kappa': 4, 'r1': 1}}}, 'missing'),
                     ({'pairs': {'1-2': {'kappa': 0, 'r1': 1, 'fc2': 1}}}, 'kappa'),
                     ({'pairs': {'1-2': {'kappa': 4, 'r1': 1, 'fc2': 1, 'rank': 2}}}, 'unknown keys'),
                     ({'pairs': {'1-2': {'kappa': 4, 'r1': -1, 'fc2': 1}}}, 'integer >= 0'),
                     ({'pairs': {'1-2': {'kappa': 2, 'r1': 1, 'fc2': 1, 'keep': [3, 1]}}}, 'sorted'),
                     ({'pairs': {'1-2': {'kappa': 3, 'r1': 1, 'fc2': 1, 'keep': [1, 3]}}}, 'kappa is 3'),
                     ({'pairs': {'1-2': {'kappa': 2, 'r1': 1, 'fc2': 1, 'keep': [1, 3], 'keep_sha256': 'ab'}}},
                      'keep_sha256'),
                     ({'pairs': {'1-2': {'kappa': 2, 'r1': 1, 'fc2': 1, 'eps': -1}}}, 'eps'),
                     ({'pairs': {}, 'plan': 1}, 'unknown keys')):
        with pytest.raises(ValueError, match=msg):
            T.parse_mlp_plan(bad)
    with pytest.raises(ValueError, match='not tied pairs'):
        T.variant('F9', 6, mlp_plan={(2, 3): dict(kappa=4, r1=1, fc2=1)}, **kw)
    with pytest.raises(ValueError, match='ps or psc'):
        T.variant('F9', 6, rank=3, mode='i3split', whiten=True, mlp_plan=plan)
    with pytest.raises(ValueError, match='fc1 / fc2 of composed pairs'):
        T.variant('F9', 6, rank_map={(1, 2): {'fc2': 4}}, mlp_plan=plan, **kw)
    T.variant('F9', 6, rank_map={(1, 2): {'qkv': 4}}, mlp_plan=plan, **kw)          # attention entries are fine
    big = T.variant('F9', 6, mlp_plan={(1, 2): dict(kappa=HID + 1, r1=1, fc2=1)}, **kw)
    with pytest.raises(ValueError, match='kappa'):
        T.check_mlp_plan(big, DIM)
    over = T.variant('F9', 6, mlp_plan={(1, 2): dict(kappa=64, r1=17, fc2=1)}, **kw)
    with pytest.raises(ValueError, match=r'outside 0..16'):                        # r*(64, 64) = 16
        T.check_mlp_plan(over, DIM)


def test_composed_kappa_m_with_both_matrices_untied_is_the_teacher_application_bit_exact():
    """kappa = m, fc1 and fc2 untied (and attention untied): every composed application is exactly the teacher
    block (split, no alignment: torch.equal on every tap); with I3 alignment block b's MLP is the aligned teacher
    MLP exactly (and the teacher to rounding)."""
    base = tiny_vit()
    st, mu = _stats_means(base)
    b = T.TyingBuilder(base, stats=st, means=mu)
    x = images()
    ref = b.build(T.variant('L', 6))(x)
    full = {(1, 2): dict(kappa=HID, r1='untie', fc2='untie'), (3, 4): dict(kappa=HID, r1='untie', fc2='untie')}
    spec = T.variant('F9', 6, rank=3, mode='split', whiten=True, tie_metric='ps', rank_map=UNTIE_ATTN, mlp_plan=full)
    trunk = b.build(spec)
    assert all(torch.equal(o, r) for o, r in zip(trunk(x), ref))
    assert isinstance(trunk.apps[1].mlp, T.ComposedMLP) and trunk.apps[1].mlp.kappa == HID
    assert [r['keep_source'] for r in b.tie_log if r['matrix'] == 'mlp'] == ['all units (kappa = m)'] * 2
    spec_i3 = T.variant('F9', 6, rank=3, mode='i3split', whiten=True, tie_metric='ps', rank_map=UNTIE_ATTN,
                        mlp_plan=full)
    t3 = b.build(spec_i3)
    al = b.alignment(1, 2)
    ref_b = T.aligned_block(base.blocks[2], al, HEADS)
    h = torch.randn(2, 9, DIM, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    assert torch.equal(t3.apps[2].mlp(h), ref_b.mlp(h)) and torch.equal(t3.apps[1].mlp(h), base.blocks[1].mlp(h))
    assert max(max_rel(o, r) for o, r in zip(t3(x), ref)) <= 1e-12


COMPOSED_PLANS = [
    {(1, 2): dict(kappa=160, r1=5, fc2=7), (3, 4): dict(kappa=200, r1='untie', fc2='untie')},
    {(1, 2): dict(kappa=96, r1=0, fc2=0)},
    {(3, 4): dict(kappa=HID, r1=3, fc2='untie'), (1, 2): dict(kappa=128, r1='untie', fc2=12)},
]


def _n_pair(d, ranks, kappa_or_none, split=True):
    """Independent N_pair (ALG-2 synthesis #2): 2 (11 d + kappa) + sum_x [untie ? 2 o i : o i + (r_a + r_b)(o + i)],
    shapes qkv (3d, d), proj (d, d), fc1 (kappa, d), fc2 (d, kappa); kappa = m for a standard pair."""
    k = HID if kappa_or_none is None else kappa_or_none
    n = 2 * (11 * d + k)
    for m, (o, i) in dict(qkv=(3 * d, d), proj=(d, d), fc1=(k, d), fc2=(d, k)).items():
        r = ranks[m]
        if r == 'untie':
            n += 2 * o * i
        else:
            ra, rb = T.application_ranks(r, o, i, split)
            n += o * i + (ra + rb) * (o + i)
    return n


@pytest.mark.parametrize('k', range(len(COMPOSED_PLANS)))
@pytest.mark.parametrize('mode', ['split', 'i3split'])
def test_composed_parameter_accounting_matches_brute_force_and_the_n_pair_formula(k, mode):
    """unique_params of a composed trunk = spec_trunk_params = a brute-force count of distinct Parameters = the
    synthesis' N_pair formula; spec_lora_params = the LoRA tensors of each application; ViT-L worked example."""
    base = tiny_vit()
    st, mu = _stats_means(base)
    rm = {(1, 2): {'qkv': 'untie'}, (3, 4): {'proj': 2}}
    spec = T.variant('F9', 6, rank=3, mode=mode, whiten=True, tie_metric='ps', rank_map=rm, mlp_plan=COMPOSED_PLANS[k])
    trunk = T.TyingBuilder(base, stats=st, means=mu).build(spec)
    want = T.spec_trunk_params(spec, DIM, n_pos=17)
    assert trunk.unique_params() == want == _brute_force_params(trunk)
    embed = 3 * 14 * 14 * DIM + DIM + 17 * DIM + DIM + DIM + 2 * DIM
    full_block = 4 * DIM * DIM + 2 * DIM * HID + 11 * DIM + HID
    total = embed + 2 * full_block
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        ranks = dict(spec.pair_ranks(a, b))
        if e is not None:
            ranks.update(fc1=e.r1, fc2=e.fc2)
        total += _n_pair(DIM, ranks, None if e is None else e.kappa)
    assert total == want
    lora = T.spec_lora_params(spec, DIM)
    for i, blk in enumerate(spec.blocks):
        if blk in lora:
            got = sum(p.numel() for n, p in trunk.apps[i].named_parameters() if n.split('.')[-1] in ('lora_A',
                                                                                                    'lora_B'))
            assert got == lora[blk], (blk, got, lora[blk])
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        if e is None:
            continue
        ma, mb = trunk.apps[spec.blocks.index(a)].mlp, trunk.apps[spec.blocks.index(b)].mlp
        assert ma.kappa == mb.kappa == e.kappa and ma.fc1.effective_weight().shape == (e.kappa, DIM)
        assert mb.fc2.effective_weight().shape == (DIM, e.kappa)
        for m, r in (('fc1', e.r1), ('fc2', e.fc2)):
            la, lb = getattr(ma, m), getattr(mb, m)
            if r == 'untie':
                assert la.shared_weight is not lb.shared_weight and la.rank == lb.rank == 0
            else:
                assert la.shared_weight is lb.shared_weight and la.rank == min(r, la.shared_weight.shape[0] // 2)
    # ViT-L numbers: composed MLP cost (HYB_verify) and the 220,908,544 trunk with every pair composed at kappa = m
    c = T.composed_mlp_params(1024, 3072, 250, 'untie')
    assert c['total'] == 3_145_728 + 2 * 250 * 4_096 + 2 * 3_145_728 + 2 * (3_072 + 1_024)
    f9 = T.variant('F9', 24, rank=101, mode='i3split', whiten=True, tie_metric='ps')
    comp = T.variant('F9', 24, rank=101, mode='i3split', whiten=True, tie_metric='ps',
                     mlp_plan={p: dict(kappa=4096, r1=101, fc2=101) for p in f9.pairs})
    assert T.spec_trunk_params(f9, 1024) == T.spec_trunk_params(comp, 1024) == 220_908_544


def _empirical(n, m, seed, shift=0.7):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(m, m, generator=g, dtype=torch.float64) / math.sqrt(m)
    X = torch.randn(n, m, generator=g, dtype=torch.float64) @ A + shift * torch.randn(m, generator=g,
                                                                                         dtype=torch.float64)
    mu = X.mean(0)
    S = (X - mu).T @ (X - mu) / n
    return X, mu, S


def test_theorem1_pythagoras_identity_and_the_closed_form_is_the_numeric_optimum():
    """HYB Theorem 1 on sample moments: for exact Schur targets What (ridge eps 0) and ANY W_eff on K,
    mean ||W2 (h - mu) - W_eff (h_K - mu_K)||^2 = S(K) + tr((What - W_eff) Sigma_KK (What - W_eff)^T); hence the
    composed pair's closed form (Schur targets, then the PS tie in Sigma_KK) equals sum_u S_u(K) + the PS objective
    and no L-BFGS solution of the joint objective from random starts beats it."""
    from research_reset.vodepth import widthprune as WP
    d, m, n, kappa, r = 5, 9, 3000, 6, 1
    g = torch.Generator().manual_seed(11)
    keep = np.zeros(m, bool)
    keep[[0, 2, 3, 5, 7, 8]] = True
    K = torch.as_tensor(np.nonzero(keep)[0])
    Ws, data = [], []
    for u in range(2):
        W = torch.randn(d, m, generator=g, dtype=torch.float64)
        X, mu, S = _empirical(n, m, 20 + u)
        Ws.append(W)
        data.append((X, mu, S))
        A, lam, _ = WP.ridge_solve(W, keep, mu, S, 0.0)
        What = W[:, K] + A
        schur = WP.schur_residual(W, keep, S)
        for trial in range(3):
            Weff = What + 0.3 * torch.randn(d, kappa, generator=g, dtype=torch.float64) * (trial > 0)
            emp = float((((X - mu) @ W.T) - ((X[:, K] - mu[K]) @ Weff.T)).pow(2).sum(1).mean())
            E = What - Weff
            assert emp == pytest.approx(schur + float(((E @ S[K][:, K]) * E).sum()), rel=1e-9, abs=1e-12)
    tg = WP.ridge_targets_pair(Ws, [torch.zeros(d, dtype=torch.float64)] * 2, keep,
                               [(data[u][1], data[u][2]) for u in range(2)], eps=0.0)
    Skk = [data[u][2][K][:, K] for u in range(2)]
    tie = T.ps_tie(tg[0]['W'], tg[1]['W'], r, Skk[0], Skk[1], eps=1e-12)

    def total(Weffs):
        out = 0.0
        for u in range(2):
            X, mu, S = data[u]
            R = Ws[u].clone()
            R[:, K] = R[:, K] - Weffs[u]
            out = out + ((R @ S) * R).sum()
        return out
    closed = float(total([tie.effective('a'), tie.effective('b')]))
    schurs = sum(WP.schur_residual(Ws[u], keep, data[u][2]) for u in range(2))
    assert closed == pytest.approx(schurs + tie.info['J'], rel=1e-8)
    best = math.inf
    for seed in range(3):
        gg = torch.Generator().manual_seed(100 + seed)
        P_ = [torch.randn(d, kappa, generator=gg, dtype=torch.float64).requires_grad_(True)]
        P_ += [torch.randn(*s, generator=gg, dtype=torch.float64).mul(0.1).requires_grad_(True)
               for s in ((d, r), (r, kappa), (d, r), (r, kappa))]
        opt = torch.optim.LBFGS(P_, lr=1, max_iter=4000, tolerance_grad=1e-14, tolerance_change=1e-16,
                                history_size=50, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            v = total([P_[0] + P_[1] @ P_[2], P_[0] + P_[3] @ P_[4]])
            v.backward()
            return v
        for _ in range(5):
            opt.step(closure)
        best = min(best, float(closure().detach()))
        assert best >= closed * (1 - 1e-8)
    assert best == pytest.approx(closed, rel=1e-4)


def test_theorem2_row_pruning_never_raises_the_ps_tail():
    """Interlacing: the PS spectrum of the kept fc1 rows is termwise below the full one, so the PS objective of the
    pruned rows never exceeds the full objective at any rank (200 random instances, nested keep sets)."""
    g = torch.Generator().manual_seed(3)
    for trial in range(200):
        o, i = int(torch.randint(6, 14, (1,), generator=g)), int(torch.randint(3, 8, (1,), generator=g))
        Wa, Wb = (torch.randn(o, i, generator=g, dtype=torch.float64) for _ in range(2))
        Ca, Cb = (_spd(i, seed=1000 * trial + u) for u in range(2))
        perm = torch.randperm(o, generator=g)
        prev = None
        for kk in range(o, 0, -max(1, o // 4)):
            K = torch.sort(perm[:kk]).values
            Js = [T.ps_tie(Wa[K], Wb[K], r, Ca, Cb, eps=1e-6).info['J'] for r in range(0, i // 2 + 1)]
            if prev is not None:
                assert all(j <= p * (1 + 1e-9) + 1e-12 for j, p in zip(Js, prev)), trial
            prev = Js


def test_ps_tie_ranks_equals_ps_tie_at_every_rank():
    Wa, Wb = _pair(out=20, inp=14, seed=4)
    Ca, Cb = _spd(14, seed=1), _spd(14, seed=2)
    mua, mub = torch.randn(14, dtype=torch.float64), torch.randn(14, dtype=torch.float64)
    for cen in (False, True):
        ranks = [0, 2, 5, 'full']
        many = T.ps_tie_ranks(Wa, Wb, ranks, Ca + torch.outer(mua, mua), Cb + torch.outer(mub, mub), 1e-4, mua, mub,
                              centred=cen)
        for r, t in zip(ranks, many):
            one = T.ps_tie(Wa, Wb, r, Ca + torch.outer(mua, mua), Cb + torch.outer(mub, mub), 1e-4, mua, mub,
                           centred=cen)
            assert torch.equal(t.Ws, one.Ws) and t.info == one.info
            for u in 'ab':
                assert torch.equal(t.effective(u), one.effective(u))
                assert (t.bias_shift(u) is None) == (one.bias_shift(u) is None)
                if cen:
                    assert torch.equal(t.bias_shift(u), one.bias_shift(u))


@pytest.mark.parametrize('mode', ['split', 'i3split'])
def test_composed_builder_is_the_pure_function_and_keeps_the_mean_output(mode):
    """The builder's composed MLP is compose_pair_mlp on its aligned inputs (joint OBS keep set, ridge targets at
    eps 0.1); with fc1 untied the composed MLP of each application keeps the original MLP's mean output on the
    statistics tokens (ridge bias + PSc refit), and its effective fc2 / fc1 weights are the pure function's."""
    from research_reset.vodepth import widthprune as WP
    base = tiny_vit()
    x = images(1)
    st, mu = _stats_means(base)
    b = T.TyingBuilder(base, stats=st, means=mu)
    plan = {(1, 2): dict(kappa=150, r1='untie', fc2=4), (3, 4): dict(kappa=180, r1=6, fc2=5)}
    spec = T.variant('F9', 6, rank=3, mode=mode, whiten=True, tie_metric='ps', mlp_plan=plan)
    trunk = b.build(spec)
    aligned = mode == 'i3split'
    for (a, bb), e in zip(spec.pairs, spec.mlp_plan):
        Pa, Pb = b.params(a, bb, aligned)
        mua, Sa = b.fc2_moments(a)
        mub, Sb = b.fc2_moments(bb)
        if aligned:
            al = b.alignment(a, bb)
            Sb = T.align_stats({'fc2': Sb}, al, HEADS)['fc2']
            mub = T.align_means({'fc2': mub}, al, HEADS)['fc2']
        order, _, _ = WP.obs_path_joint([Pa['fc2.weight'], Pb['fc2.weight']], [Sa, Sb], HID - e.kappa, e.damp)
        keep = WP.keep_from_path(order, HID, e.kappa)
        tg = WP.ridge_targets_pair([Pa['fc2.weight'], Pb['fc2.weight']], [Pa['fc2.bias'], Pb['fc2.bias']], keep,
                                   [(mua, Sa), (mub, Sb)], eps=e.eps)
        K = torch.as_tensor(np.nonzero(keep)[0])
        ct = T.compose_pair_mlp(Pa, Pb, keep, e.r1, e.fc2, (st[a]['fc1'], st[bb]['fc1']),
                                {'a': (tg[0]['W'], tg[0]['b']), 'b': (tg[1]['W'], tg[1]['b'])},
                                (Sa[K][:, K], Sb[K][:, K]), (mua[K], mub[K]))
        apps = (trunk.apps[spec.blocks.index(a)].mlp, trunk.apps[spec.blocks.index(bb)].mlp)
        for u, app in zip('ab', apps):
            assert torch.equal(app.fc2.effective_weight(), ct.fc2_weight(u))
            assert torch.equal(app.fc1.effective_weight(), ct.fc1_weight(u))
            assert app.keep_sha256 == T.keep_sha256(keep)
        row = next(r for r in b.tie_log if r['matrix'] == 'mlp' and r['a'] == a)
        assert row['keep_source'] == 'joint OBS' and row['kappa'] == e.kappa and row['eps'] == 0.1
    # mean output preservation (fc1 untied: the hidden activations are the teacher's)
    h = base.prepare_tokens_with_masks(x)
    h1 = base.blocks[0](h)
    h2 = base.blocks[1](h1)
    ref_b = T.aligned_block(base.blocks[2], b.alignment(1, 2), HEADS) if aligned else base.blocks[2]
    for app, ref, hin in ((trunk.apps[1], base.blocks[1], h1), (trunk.apps[2], ref_b, h2)):
        z = ref.norm2(hin + ref.ls1(ref.attn(ref.norm1(hin))))
        got, want = app.mlp(z).reshape(-1, DIM).mean(0), ref.mlp(z).reshape(-1, DIM).mean(0)
        assert torch.allclose(got, want, rtol=0, atol=1e-9 * float(want.abs().max()))
    # a plan without fc2 means is refused clearly
    with pytest.raises(ValueError, match='fc2-input statistics and means'):
        T.TyingBuilder(base, stats=st).build(spec)


# ------------------------------------------------------------------------------------------------------------------
# VOD-E024 build: fc2 ridge eps validated on a fit/val split (TyingBuilder(mlp_ridge=...))
# ------------------------------------------------------------------------------------------------------------------
def _fv_moments(base, seed):
    """{block: (mu, Sigma)} of the fc2 inputs of blocks 1-4 on two images of one seed (population covariance)."""
    st, mu, _ = T.collect_input_stats(base, [images(2, seed=seed)], [1, 2, 3, 4], acc_dtype=torch.float64,
                                      with_means=True)
    return {k: (mu[k]['fc2'].reshape(-1), st[k]['fc2'] - torch.outer(mu[k]['fc2'].reshape(-1),
                                                                         mu[k]['fc2'].reshape(-1))) for k in st}


@pytest.mark.parametrize('mode', ['split', 'i3split'])
def test_composed_builder_validated_eps_is_ridge_targets_pair_with_the_grid(mode):
    """With mlp_ridge the fc2 targets of every composed application are widthprune.ridge_targets_pair with the grid on
    the (aligned) fit / val moments and the full moments (eps chosen per application on val, refitted on full); the
    builder's MLP is then compose_pair_mlp of those targets; the tie log records the chosen eps and the val rows; the
    default (mlp_ridge None) path is the entry eps and unchanged."""
    from research_reset.vodepth import widthprune as WP
    base = tiny_vit()
    st, mu = _stats_means(base)
    full, fit, val = _fv_moments(base, 0), _fv_moments(base, 11), _fv_moments(base, 12)
    grid = (1e-4, 1e-2, 1.0, math.inf)
    plan = {(1, 2): dict(kappa=150, r1='untie', fc2='untie'), (3, 4): dict(kappa=180, r1=6, fc2=5)}
    spec = T.variant('F9', 6, rank=3, mode=mode, whiten=True, tie_metric='ps', mlp_plan=plan)
    b = T.TyingBuilder(base, stats=st, means=mu, mlp_moments=full, mlp_ridge=dict(grid=grid, fit=fit, val=val))
    trunk = b.build(spec)
    aligned = mode == 'i3split'
    chosen = []
    for (a, bb), e in zip(spec.pairs, spec.mlp_plan):
        Pa, Pb = b.params(a, bb, aligned)
        (mua, Sa), (mub, Sb) = full[a], full[bb]
        fv = {'fit': [fit[a], fit[bb]], 'val': [val[a], val[bb]]}
        if aligned:
            al = b.alignment(a, bb)
            Sb = T.align_stats({'fc2': Sb}, al, HEADS)['fc2']
            mub = T.align_means({'fc2': mub}, al, HEADS)['fc2']
            for k in fv:
                m_, S_ = fv[k][1]
                fv[k][1] = (T.align_means({'fc2': m_}, al, HEADS)['fc2'], T.align_stats({'fc2': S_}, al, HEADS)['fc2'])
        order, _, _ = WP.obs_path_joint([Pa['fc2.weight'], Pb['fc2.weight']], [Sa, Sb], HID - e.kappa, e.damp)
        keep = WP.keep_from_path(order, HID, e.kappa)
        tg = WP.ridge_targets_pair([Pa['fc2.weight'], Pb['fc2.weight']], [Pa['fc2.bias'], Pb['fc2.bias']], keep,
                                   [(mua, Sa), (mub, Sb)], grid=grid, fit=fv['fit'], val=fv['val'])
        K = torch.as_tensor(np.nonzero(keep)[0])
        ct = T.compose_pair_mlp(Pa, Pb, keep, e.r1, e.fc2, (st[a]['fc1'], st[bb]['fc1']),
                                {'a': (tg[0]['W'], tg[0]['b']), 'b': (tg[1]['W'], tg[1]['b'])},
                                (Sa[K][:, K], Sb[K][:, K]), (mua[K], mub[K]))
        apps = (trunk.apps[spec.blocks.index(a)].mlp, trunk.apps[spec.blocks.index(bb)].mlp)
        for u, app in zip('ab', apps):
            assert torch.equal(app.fc2.effective_weight(), ct.fc2_weight(u))
            assert torch.equal(app.fc1.effective_weight(), ct.fc1_weight(u))
        row = next(r for r in b.tie_log if r['matrix'] == 'mlp' and r['a'] == a)
        assert row['eps'] is None and row['eps_plan'] == 0.1
        assert row['eps_chosen'] == [t['eps'] for t in tg] and all(x in grid for x in row['eps_chosen'])
        assert [len(r['val']) for r in row['ridge']] == [len(grid)] * 2 and 'validated' in row['eps_rule']
        chosen += row['eps_chosen']
    # the default path: the entry eps (0.1), no validation record
    b0 = T.TyingBuilder(base, stats=st, means=mu, mlp_moments=full)
    b0.build(spec)
    r0 = next(r for r in b0.tie_log if r['matrix'] == 'mlp')
    assert r0['eps'] == 0.1 and 'eps_chosen' not in r0 and all('val' not in x for x in r0['ridge'])
    # a grid without the val moments of a composed block is refused
    with pytest.raises(ValueError, match='mlp_ridge: no val moments'):
        T.TyingBuilder(base, stats=st, means=mu, mlp_moments=full,
                       mlp_ridge=dict(grid=grid, fit=fit, val={1: val[1]})).build(spec)


def test_e24r_compose_pair_mlp_fc2_psc_uses_each_applications_own_metric():
    """E24 review (mutant T4: swapping the two applications' Sigma_KK in compose_pair_mlp's fc2 PSc tie survived every
    test; the Theorem-1 test calls ps_tie directly). With clearly unequal metrics, the composed fc2 PSc of the ridge
    targets must (i) make W_s stationary for sum_u tr((What_u - W_s - Delta_u) S_u (.)^T) with S_u = application u's
    OWN ridged Sigma_u,KK: sum_u (What_u - W_eff,u) S_u = 0; (ii) equal the independent HYB closed form (ALG-2
    hyb_pair: P = S_a (S_a + S_b)^-1 S_b, Delta_a / -Delta_b = projections of D = What_a - What_b on eigenvectors
    1..r / r+1..2r of D P D^T, W_s = mid + F (S_a - S_b)(S_a + S_b)^-1 / 2); (iii) reach the PS tail info['J'];
    (iv) refit the bias so the mean output is kept: b2_u = bhat_u + (What_u - W_eff,u) mu_u,K."""
    d, m, kappa, r = 6, 11, 8, 2
    g = torch.Generator().manual_seed(24)
    f64 = dict(dtype=torch.float64)
    P = {u: {'fc1.weight': torch.randn(m, d, generator=g, **f64), 'fc1.bias': torch.randn(m, generator=g, **f64),
             'fc2.weight': torch.randn(d, m, generator=g, **f64), 'fc2.bias': torch.randn(d, generator=g, **f64)}
         for u in 'ab'}
    keep = np.zeros(m, bool)
    keep[[0, 1, 3, 4, 6, 7, 9, 10]] = True
    S = {}
    for u, scale in (('a', 1.0), ('b', 6.0)):          # very different metrics: a swap cannot go unnoticed
        X = torch.randn(kappa, 3 * kappa, generator=g, **f64)
        S[u] = scale * (X @ X.T) / (3 * kappa) + 0.05 * torch.eye(kappa, **f64)
    What = {u: torch.randn(d, kappa, generator=g, **f64) for u in 'ab'}
    bhat = {u: torch.randn(d, generator=g, **f64) for u in 'ab'}
    muK = {u: torch.randn(kappa, generator=g, **f64) for u in 'ab'}
    C1 = torch.eye(d, **f64)
    ct = T.compose_pair_mlp(P['a'], P['b'], keep, T.UNTIE, r, (C1, C1), {u: (What[u], bhat[u]) for u in 'ab'},
                            (S['a'], S['b']), (muK['a'], muK['b']))
    Sr = {u: T.ridge_spd(S[u], T.PS_EPS)[0] for u in 'ab'}
    assert not any(T.ridge_spd(S[u], T.PS_EPS)[2] for u in 'ab')
    We = {u: ct.fc2_weight(u) for u in 'ab'}
    grad = sum((What[u] - We[u]) @ Sr[u] for u in 'ab')
    assert float(grad.abs().max()) < 1e-10 * float(sum((What[u] @ Sr[u]).abs().max() for u in 'ab'))
    # (ii) the independent closed form
    Ca, Cb = Sr['a'], Sr['b']
    Pm = Ca @ torch.linalg.solve(Ca + Cb, Cb)
    Pm = (Pm + Pm.T) / 2
    D = What['a'] - What['b']
    lam, U = torch.linalg.eigh(D @ Pm @ D.T)
    U = U.flip(1)
    assert float(lam.flip(0)[2 * r - 1] - lam.flip(0)[2 * r]) > 1e-6          # distinct eigenvalues at the cut
    Da = U[:, :r] @ (U[:, :r].T @ D)
    Db = -(U[:, r:2 * r] @ (U[:, r:2 * r].T @ D))
    F_ = D - (Da - Db)
    Ws = (What['a'] - Da + What['b'] - Db) / 2 + F_ @ (Ca - Cb) @ torch.linalg.inv(Ca + Cb) / 2
    for u, Dl in (('a', Da), ('b', Db)):
        assert torch.allclose(We[u], Ws + Dl, rtol=0, atol=1e-10 * float(Ws.abs().max()))
    # (iii) the objective on the ridged metrics is the PS tail; (iv) mean-preserving bias refit
    J = sum(float(((What[u] - We[u]) @ Sr[u] * (What[u] - We[u])).sum()) for u in 'ab')
    assert J == pytest.approx(ct.fc2.info['J'], rel=1e-9) and J < ct.fc2.info['J_total']
    for u in 'ab':
        assert torch.allclose(We[u] @ muK[u] + ct.b2[u], What[u] @ muK[u] + bhat[u], rtol=0, atol=1e-12)
