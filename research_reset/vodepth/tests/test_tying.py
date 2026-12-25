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
