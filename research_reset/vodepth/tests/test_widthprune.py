"""CPU tests of the width-pruning tool (research_reset/vodepth/widthprune.py) on tiny random ViTs (dim 64, 4 heads of 16,
6 blocks, MLP hidden 256).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && \
     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest research_reset/vodepth/tests/test_widthprune.py -q
No real weights, downloads, MPS or real data: synthetic cohort files (train frames hold RGB only), tiny hub-format .pth
files and every output live under pytest's tmp_path.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import prune as PR  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
import test_heal as TH  # noqa: E402  (tiny_vit, image, the synthetic cohort)

DIM, HEADS, DEPTH = TH.DIM, TH.HEADS, TH.DEPTH
HD = DIM // HEADS
HIDDEN = 4 * DIM
CPU = torch.device('cpu')
ARCH, ARCH_B = TH.ARCH, TH.ARCH_B


def images(n=3, seed=0, dtype=torch.float64):
    return [TH.image(seed + i, dtype=dtype) for i in range(n)]


def full_trunk(base) -> int:
    return T.TyingBuilder(base).build(T.variant('L', DEPTH)).unique_params()


def untied(base):
    return T.TyingBuilder(base).build(T.variant('L', DEPTH))


def max_rel(a, b) -> float:
    return float(max(((x - y).abs().max() / y.abs().max()) for x, y in zip(a, b)))


# ------------------------------------------------------------------------------------------------------------------
# Statistics and criteria
# ------------------------------------------------------------------------------------------------------------------
def test_statistics_equal_a_direct_computation_over_every_token():
    base = TH.tiny_vit()
    xs = images(3)
    st = WP.collect_neuron_stats(base, xs, heads=True)
    rec = {}
    hooks = []
    for k, blk in enumerate(base.blocks):
        hooks.append(blk.mlp.fc2.register_forward_pre_hook(
            lambda m, i, k=k: rec.setdefault(('a', k), []).append(i[0].reshape(-1, i[0].shape[-1]))))
        hooks.append(blk.attn.proj.register_forward_pre_hook(
            lambda m, i, k=k: rec.setdefault(('z', k), []).append(i[0].reshape(-1, i[0].shape[-1]))))
    with torch.no_grad():
        for x in xs:
            untied(base)(x)
    for h in hooks:
        h.remove()
    assert int(st['n_images']) == 3 and list(st['n_tokens']) == [3 * 21] * DEPTH      # 4 x 5 patches + CLS, x 3
    for k in range(DEPTH):
        a = torch.cat(rec[('a', k)]).numpy()
        z = torch.cat(rec[('z', k)])
        np.testing.assert_allclose(st['mlp_abs'][k], np.abs(a).mean(0), rtol=1e-12)
        np.testing.assert_allclose(st['mlp_mean'][k], a.mean(0), rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(st['mlp_var'][k], a.var(0), rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(st['proj_mean'][k], z.numpy().mean(0), rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(st['proj_var'][k], z.numpy().var(0), rtol=1e-10, atol=1e-13)
        wo = base.blocks[k].attn.proj.weight.detach()
        g = base.blocks[k].ls1.gamma.detach()
        for hh in range(HEADS):
            o = z[:, hh * HD:(hh + 1) * HD] @ wo[:, hh * HD:(hh + 1) * HD].T          # head h's proj output
            assert st['head_norm'][k, hh] == pytest.approx(float(o.norm(dim=1).mean()), rel=1e-10)
            assert st['head_norm_ls'][k, hh] == pytest.approx(float((o * g).norm(dim=1).mean()), rel=1e-10)
    # criteria are the documented products
    cn = WP.column_norms(base, 'fc2', False)
    np.testing.assert_allclose(cn[2], base.blocks[2].mlp.fc2.weight.norm(dim=0).numpy(), rtol=1e-12)
    np.testing.assert_allclose(WP.mlp_scores(st, cn, 'act_w'), st['mlp_abs'] * cn, rtol=0)
    np.testing.assert_allclose(WP.mlp_scores(st, cn, 'flap'), st['mlp_var'] * cn ** 2, rtol=0)
    cl = WP.column_norms(base, 'fc2', True)
    np.testing.assert_allclose(cl[1], (base.blocks[1].ls2.gamma[:, None] * base.blocks[1].mlp.fc2.weight)
                               .norm(dim=0).numpy(), rtol=1e-12)


@pytest.mark.parametrize('criterion', ['act_w', 'flap'])
def test_a_neuron_with_a_zero_output_column_is_pruned_first(criterion):
    base = TH.tiny_vit()
    with torch.no_grad():
        base.blocks[2].mlp.fc2.weight[:, 17] = 0
        base.blocks[4].mlp.fc2.weight[:, 200] = 0
    st = WP.collect_neuron_stats(base, images(2))
    dm = WP.dims(base)
    ar = WP.arithmetic(full_trunk(base), dm, list(range(DEPTH)), keep=HIDDEN - 1)
    plans, scores = WP.make_plans(base, st, ar, [criterion], ['uniform', 'global_raw'], (False,))
    assert scores[criterion][2, 17] == 0.0 and scores[criterion][4, 200] == 0.0
    uni, glob = plans
    assert [p.name for p in plans] == [f'W{criterion}-uniform', f'W{criterion}-global_raw']
    assert not uni.mlp_keep[2, 17] and not uni.mlp_keep[4, 200]
    assert (uni.mlp_keep.sum(1) == HIDDEN - 1).all()
    # global on raw scores: 6 neurons pruned in all; the two zero-score neurons are the global minimum
    assert (~glob.mlp_keep).sum() == DEPTH and not glob.mlp_keep[2, 17] and not glob.mlp_keep[4, 200]
    # the 'act' criterion ignores the output column, so it need not prune them
    act = WP.mlp_scores(st, WP.column_norms(base), 'act')
    assert act[2, 17] > 0


def test_global_allocation_standardises_per_block_ranks_by_block_and_index_and_respects_the_floor():
    s = np.array([[1.0, 2.0, 3.0, 4.0],
                  [11.0, 12.0, 13.0, 14.0],
                  [5.0, 5.0, 5.0, 5.0]])
    # standardised: rows 0 and 1 have bit-identical z (same deviations); row 2 is constant (z = 0). Prune 3:
    # z = -1.34 at (0, 0) and (1, 0) (tie: block order), then z = -0.45 at (0, 1) (tie with (1, 1): block order)
    m = WP.global_mask(s, [0, 1, 2], 3, min_keep=1)
    assert sorted(zip(*np.nonzero(~m))) == [(0, 0), (0, 1), (1, 0)]
    # raw scores: the 3 smallest raw values are 1, 2, 3 (all in block 0)
    m = WP.global_mask(s, [0, 1, 2], 3, min_keep=1, standardised=False)
    assert sorted(zip(*np.nonzero(~m))) == [(0, 0), (0, 1), (0, 2)]
    # floor: at most 4 - 2 = 2 per block
    m = WP.global_mask(s, [0, 1, 2], 3, min_keep=2, standardised=False)
    assert sorted(zip(*np.nonzero(~m))) == [(0, 0), (0, 1), (2, 0)]
    with pytest.raises(ValueError, match='left unpruned'):
        WP.global_mask(s, [0], 3, min_keep=2)
    # uniform: ties broken by the lower index
    u = WP.uniform_mask(s, [2], 2)
    assert np.nonzero(~u[2])[0].tolist() == [0, 1] and u[:2].all()


# ------------------------------------------------------------------------------------------------------------------
# Bias compensation and the built trunk
# ------------------------------------------------------------------------------------------------------------------
def test_bias_compensation_is_exact_when_the_pruned_activations_are_constant():
    base = TH.tiny_vit()
    const = [3, 50, 51, 120, 255]
    with torch.no_grad():
        base.blocks[2].mlp.fc1.weight[const] = 0          # a_j = GELU(b_j) at every token: constant activations
    xs = images(4)
    st = WP.collect_neuron_stats(base, xs[:2])            # statistics on two images, checked on all four
    assert st['mlp_var'][2, const].max() < 1e-25
    dm = WP.dims(base)
    full = full_trunk(base)
    ar = WP.arithmetic(full, dm, [2], keep=HIDDEN - len(const))
    plain, bc = WP.make_plans(base, st, ar, ['flap'], ['uniform'], (False, True))[0]
    assert sorted(np.nonzero(~bc.mlp_keep[2])[0].tolist()) == const and bc.mlp_keep[[0, 1, 3, 4, 5]].all()
    assert (plain.mlp_keep == bc.mlp_keep).all() and bc.name == 'Wflap-uniform+bc' and plain.digest() != bc.digest()
    means = dict(mlp_mean=st['mlp_mean'])
    tb, tp = WP.build_trunk(base, bc, means), WP.build_trunk(base, plain, means)
    assert tb.unique_params() == WP.predicted_trunk(full, dm, bc) == full - len(const) * (2 * DIM + 1)
    assert tb.apps[0] is base.blocks[0] and tb.apps[2] is not base.blocks[2]
    assert tb.apps[2].attn is base.blocks[2].attn and tb.apps[2].mlp.fc1.out_features == HIDDEN - len(const)
    L = untied(base)
    with torch.no_grad():
        for x in xs:
            ref = L(x)
            assert max_rel(tb(x), ref) < 1e-12
            assert max_rel(tp(x), ref) > 1e-6
    # the base model is untouched
    assert base.blocks[2].mlp.fc1.out_features == HIDDEN and base.blocks[2].mlp.fc2.weight.shape == (DIM, HIDDEN)


def test_head_pruning_keeps_the_attention_function_and_compensation_is_exact_for_a_constant_head():
    base = TH.tiny_vit()
    blk = base.blocks[3]
    h = 1
    with torch.no_grad():                    # head 1's v rows = 0: v = b_v at every token, so z_1 = b_v exactly
        blk.attn.qkv.weight[2 * DIM + h * HD:2 * DIM + (h + 1) * HD] = 0
    x = torch.randn(1, 21, DIM, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    same = WP.pruned_attention(blk.attn, np.ones(HEADS, bool), None, False)
    with torch.no_grad():
        assert (same(x) - blk.attn(x)).abs().max() <= 1e-13 * blk.attn(x).abs().max()
    xs = images(3)
    st = WP.collect_neuron_stats(base, xs[:2], heads=True)
    hs = WP.head_scores(st, base, 'flap', False)
    assert hs[3, h] < 1e-20 and int(hs[3].argmin()) == h
    dm = WP.dims(base)
    full = full_trunk(base)
    ar = WP.arithmetic(full, dm, [3], keep=HIDDEN, heads_keep=HEADS - 1)
    assert ar['predicted_trunk'] == full - dm['head'] and dm['head'] == HD * (3 * (DIM + 1) + DIM)
    plain, bc = WP.make_plans(base, st, ar, ['act'], ['uniform'], (False, True), head_criterion='flap')[0]
    assert bc.head_keep[3].tolist() == [True, False, True, True] and bc.head_keep[[0, 1, 2, 4, 5]].all()
    assert bc.name == 'Wact-uniform+bc-h3'
    means = dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean'])
    tb, tp = WP.build_trunk(base, bc, means), WP.build_trunk(base, plain, means)
    assert tb.unique_params() == WP.predicted_trunk(full, dm, bc) == full - dm['head']
    assert isinstance(tb.apps[3].attn, WP.PrunedAttention) and tb.apps[3].attn.num_heads == HEADS - 1
    L = untied(base)
    with torch.no_grad():
        for im in xs:
            ref = L(im)
            assert max_rel(tb(im), ref) < 1e-12
            assert max_rel(tp(im), ref) > 1e-6
    with pytest.raises(ValueError, match='input means'):
        WP.build_trunk(base, bc, dict(mlp_mean=st['mlp_mean']))


def test_parameter_counts_of_built_plans_equal_the_prediction_and_the_vit_l_arithmetic():
    base = TH.tiny_vit()
    dm = WP.dims(base)
    full = full_trunk(base)
    assert full == T.plan_trunk_params(DIM, DEPTH, 0, 0, n_pos=17)
    assert dm == dict(depth=DEPTH, d=DIM, hidden=HIDDEN, heads=HEADS, head_dim=HD, neuron=2 * DIM + 1,
                      head=HD * (3 * (DIM + 1) + DIM))
    target = full - DEPTH * 64 * dm['neuron'] + 5          # 383.96 neurons needed -> 384 -> 64 per block -> keep 192
    ar = WP.arithmetic(full, dm, range(DEPTH), target=target)
    assert ar['uniform_keep'] == 192 and ar['n_pruned_total'] == 384 and ar['meets_target']
    assert ar['predicted_trunk'] == full - 384 * dm['neuron'] <= target
    assert WP.arithmetic(full, dm, range(DEPTH), target=target, multiple=64)['uniform_keep'] == 192
    t385 = full - 384 * dm['neuron'] - 1                  # 385 neurons -> 65 per block -> keep 191 -> 128
    assert WP.arithmetic(full, dm, range(DEPTH), target=t385)['uniform_keep'] == 191
    assert WP.arithmetic(full, dm, range(DEPTH), target=t385, multiple=64)['uniform_keep'] == 128
    st = WP.collect_neuron_stats(base, images(2), heads=True)
    plans, _ = WP.make_plans(base, st, ar, WP.CRITERIA, WP.ALLOCATIONS, (False,))
    assert len(plans) == 9 and len({p.name for p in plans}) == 9
    means = dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean'])
    for p in plans:
        built = WP.build_trunk(base, p, means).unique_params()
        assert built == WP.predicted_trunk(full, dm, p) == ar['predicted_trunk'], p.name
        assert (~p.mlp_keep).sum() == 384 and p.mlp_keep.sum(1).min() >= ar['min_keep_global'] == 32
        if p.allocation == 'uniform':
            assert (p.mlp_keep.sum(1) == 192).all()
    # with 3 of 4 heads kept everywhere, fewer neurons are pruned for the same target
    ar2 = WP.arithmetic(full, dm, range(DEPTH), target=target, heads_keep=3)
    assert ar2['head_saving'] == DEPTH * dm['head'] and ar2['uniform_keep'] > 192 and ar2['meets_target']
    for p in WP.make_plans(base, st, ar2, ['flap'], ['uniform', 'global'], (True,))[0]:
        assert WP.build_trunk(base, p, means).unique_params() == ar2['predicted_trunk'] <= target
    # one block, measured: 12 d^2 + 15 d minus the pruned units
    keep = np.ones(HIDDEN, bool)
    keep[:10] = False
    hk = np.array([True, False, True, True])
    blk = WP.pruned_block(base.blocks[0], keep, hk, st['mlp_mean'][0], st['proj_mean'][0], True)
    assert T.unique_params(blk) == 12 * DIM ** 2 + 15 * DIM - 10 * dm['neuron'] - dm['head']
    # ViT-L (VO-Depth cap): keep 2,401 of 4,096 per block, trunk 221,015,320
    vl = dict(depth=24, d=1024, hidden=4096, heads=16, head_dim=64, neuron=2049, head=262_336)
    al = WP.arithmetic(PR.VITL_TRUNK, vl, range(24))
    assert WP.TARGET_TRUNK == 221_021_839 == PR.TOTAL_CAP - PR.NON_TRUNK
    assert al['uniform_keep'] == 2401 and al['predicted_trunk'] == 221_015_320 and al['total'] == 248_169_639
    assert al['meets_target'] and al['meets_cap'] and al['vit_l']['match'] is True
    assert PR.VITL_TRUNK - 24 * 1694 * 2049 > WP.TARGET_TRUNK           # one neuron fewer per block misses it
    assert vl['head'] == 64 * (3 * 1025 + 1024) and PR.VITL_BLOCK == 12 * 1024 ** 2 + 15 * 1024


def test_identity_plan_built_by_slicing_equals_untied_l():
    base = TH.tiny_vit()
    st = WP.collect_neuron_stats(base, images(1), heads=True)
    ar = WP.arithmetic(full_trunk(base), WP.dims(base), range(DEPTH), keep=HIDDEN)
    p = WP.make_plans(base, st, ar, ['flap'], ['uniform'], (True,))[0][0]
    assert p.mlp_keep.all() and p.head_keep.all()
    t = WP.build_trunk(base, p, dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean']), force_copy=True)
    assert all(a is not b for a, b in zip(t.apps, base.blocks)) and t.unique_params() == full_trunk(base)
    with torch.no_grad():
        for x in images(2, seed=9):
            assert max_rel(t(x), untied(base)(x)) == 0.0


# ------------------------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------------------------
def _patch(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'USE_ASSETS', False)
    monkeypatch.setattr(H, 'USE_ASSETS', False)
    monkeypatch.setattr(PR, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    man = TH._cohort(tmp_path)                 # dev_select 12 frames (with labels); train 8 frames, RGB only
    torch.save(TH.tiny_vit(dtype=torch.float32).state_dict(), tmp_path / 'l.pth')
    torch.save(TH.tiny_vit(depth=4, seed=7, dtype=torch.float32).state_dict(), tmp_path / 'b.pth')
    exp = tmp_path / 'exp'
    exp.mkdir()
    guards = ['--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--experiments-root', str(exp)]
    common = ['--manifest', str(man), '--tokens', '20', '--device', 'cpu', '--weights-l', str(tmp_path / 'l.pth'),
              '--arch-l', ARCH, *guards]
    return dict(tmp=tmp_path, man=man, exp=exp, common=common, guards=guards)


@pytest.fixture()
def cohort(tmp_path, monkeypatch):
    return _patch(tmp_path, monkeypatch)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    w = _patch(tmp_path, monkeypatch)
    argv = ['p1', 'p1d', '--manifest', str(w['man']), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(tmp_path / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(tmp_path / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--folds', '3',
            '--draws', '200', *w['guards'], '--exp-id', 'VOD-E904']
    assert P.main(len(argv), *argv) == 0          # the E004 p1d reference stand-in, through p1's own entry point
    w['ref'] = next(w['exp'].glob('VOD-E904_*'))
    return w


def wp(*args):
    argv = ['widthprune', *args]
    return WP.main(len(argv), *argv)


def plan_cli(w, exp_id, *extra):
    return wp('plan', *w['common'], '--n-images', '4', '--pool', '4', '--balance', '--fid-n-images', '2',
              '--exp-id', exp_id, *extra)


def summary(w, exp_id):
    d = next(w['exp'].glob(f'{exp_id}_*'))
    return json.loads((d / 'summary.json').read_text()), d


@pytest.mark.parametrize('extra', [('--roles', 'dev_select'), ('--roles', 'train,dev_estimate'),
                                   ('--roles', 'final'), ('--bucket-range', '80-89'), ('--bucket-range', '0-89'),
                                   ('--criteria', 'act,magic')])
def test_plan_refuses_dev_and_final_frames_and_unknown_criteria_before_writing(cohort, extra):
    w = cohort
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        plan_cli(w, 'VOD-E970', *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before


def test_plan_cli_uses_train_rgb_only_counts_every_plan_and_resumes(cohort, monkeypatch):
    w = cohort
    base = TH.tiny_vit(dtype=torch.float32)
    full = full_trunk(base)
    target = full - DEPTH * 64 * (2 * DIM + 1)
    real = P._fidelity_phase
    seen = []

    def cut(run, phase, trunks, L, items, *a, **k):          # the 3rd plan is cut after one image
        name = next(iter(trunks))
        seen.append(name)
        if len(seen) == 3:
            real(run, phase, trunks, L, items[:1], *a, **k)
            return False
        return real(run, phase, trunks, L, items, *a, **k)
    monkeypatch.setattr(P, '_fidelity_phase', cut)
    assert plan_cli(w, 'VOD-E971', '--target-trunk', str(target)) == 0
    s, d = summary(w, 'VOD-E971')
    assert s['status'] == 'partial' and s['result']['selected'] is None and len(s['result']['not_run']) == 1
    monkeypatch.setattr(P, '_fidelity_phase', real)
    with pytest.raises(SystemExit, match='different configuration'):
        plan_cli(w, 'VOD-E971', '--target-trunk', str(target), '--resume', '--tokens', '24')
    sha1 = s['result']['plan_npz']['sha256']
    assert plan_cli(w, 'VOD-E971', '--target-trunk', str(target), '--resume') == 0
    s, d = summary(w, 'VOD-E971')
    res = s['result']
    assert s['status'] == 'complete' and res['stats']['reloaded'] is True
    assert res['plan_npz']['sha256'] == sha1 and res['plan_npz']['rewritten'] is False
    assert len(res['plans']) == 3 * 2 * 2 and res['all_match']
    assert all(r['measured_trunk'] == full - 384 * (2 * DIM + 1) and r['meets_target'] for r in res['plans'])
    assert res['arithmetic']['uniform_keep'] == 192 and res['predicted_mlp_hidden']['uniform'] == 192
    best = min(res['plans'], key=lambda r: r['rel_mean'])
    assert res['selected'] == best['name'] and res['labels_read'] is False and res['subset']['labels_read'] is False
    # frames: train only, buckets 0-79, stats and fidelity frames disjoint
    frames = P.read_csv(d / 'frames.csv')
    assert len(frames) == 6 and all(r['role'] == 'train' and int(r['bucket']) <= 79 for r in frames)
    assert [r['use'] for r in frames].count('stats') == 4 and len({r['id'] for r in frames}) == 6
    assert res['subset']['by_family'] == {'ARKitScenes': 2, 'Taskonomy': 2}
    # every fidelity row once (the cut plan resumed), values equal p1.compare on the built trunks
    rows = P.read_csv(d / 'per_image.csv')
    key = lambda r: (r['phase'], r['config'], r['image'])        # noqa: E731
    assert len(rows) == 12 * 2 and len({key(r) for r in rows}) == len(rows)
    plans, means, info = WP.load_plan_run(d, base)
    assert info['selected'] == res['selected'] and list(plans) == [r['name'] for r in res['plans']]
    loaded = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, P._arch(ARCH))
    fid = [P.Item(P.Frame(r['id'], Path(r['path'])), *P.preprocess(H.load_rgb(Path(r['path'])), 20))
           for r in frames if r['use'] == 'fid']
    p = plans[res['selected']]
    tr, L = WP.build_trunk(loaded, p, means), untied(loaded)
    with torch.no_grad():
        for it in fid:
            refs = [P.norm_tap(t, 'ln', L.norm) for t in L(it.x)]
            want = P.compare([P.norm_tap(t, 'ln', L.norm) for t in tr(it.x)], refs)['rel_mean']
            got = [float(r['rel_mean']) for r in rows if r['config'] == p.name and r['image'] == it.frame.id]
            assert got == [pytest.approx(want, rel=1e-6)]
    # records
    assert 'research_reset.vodepth.widthprune plan' in (d / 'command.txt').read_text()
    for name in ('config.json', 'stdout.txt', 'stderr.txt', 'environment.json', 'progress.json', 'plans.csv',
                 'block_keep.csv', 'fidelity.csv', 'overlap.csv', 'plan.npz', 'stats_meta.json'):
        assert (d / name).exists(), name
    stats = Path(json.loads((d / 'stats_meta.json').read_text())['path'])
    assert stats.exists() and stats.is_relative_to(w['tmp'] / 'scratch' / 'widthprune')
    assert len(P.read_csv(d / 'block_keep.csv')) == 12 * DEPTH
    # a changed plan.npz is refused
    bad = w['tmp'] / 'bad_plan'
    shutil.copytree(d, bad)
    with open(bad / 'plan.npz', 'ab') as f:
        f.write(b'\0')
    with pytest.raises(ValueError, match='sha256'):
        WP.load_plan_run(bad, base)


def test_probe_reuses_e004_rows_and_an_identity_plan_reproduces_p1d_l(world):
    w = world
    # identity plan (nothing pruned) and a pruned plan, both on train frames
    assert plan_cli(w, 'VOD-E972', '--keep', str(HIDDEN), '--criteria', 'act_w', '--allocations', 'uniform',
                    '--bias-comp', 'off') == 0
    s_id, d_id = summary(w, 'VOD-E972')
    assert s_id['status'] == 'complete' and s_id['result']['selected'] == 'Wact_w-uniform'
    assert s_id['result']['plans'][0]['rel_mean'] == 0.0
    target = full_trunk(TH.tiny_vit(dtype=torch.float32)) - DEPTH * 64 * (2 * DIM + 1)
    assert plan_cli(w, 'VOD-E973', '--target-trunk', str(target), '--criteria', 'act,flap', '--allocations',
                    'uniform', '--heads-keep', '3') == 0
    s_pr, d_pr = summary(w, 'VOD-E973')
    assert s_pr['status'] == 'complete' and all(r['match'] for r in s_pr['result']['plans'])
    probe = ['--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws', '200']
    assert wp('probe', *w['common'], '--plan', str(d_id), '--plans', 'all', *probe, '--exp-id', 'VOD-E980') == 0
    s, d = summary(w, 'VOD-E980')
    res = s['result']
    assert s['status'] == 'complete' and res['p1d_ref']['status'] == 'match' and res['refs'] == 'reuse'
    assert res['protocol_hash'] == res['p1d_ref']['hash_ref'] == res['p1d_ref']['hash_mine']
    assert set(res['reused']) == {'L', 'B', 'F9|svd2|i3split'} and res['selection_check']['shared_groups'] == []
    ref_rows = P.read_csv(w['ref'] / 'per_image.csv')
    ref_l = {r['image']: float(r['g']) for r in ref_rows if r['config'] == 'L'}
    rows = P.read_csv(d / 'per_image.csv')
    assert {r['config'] for r in rows} == {'Wact_w-uniform'} and len(rows) == 12
    for r in rows:                        # nothing pruned: the probe path reproduces p1.py p1d's G(L) image by image
        assert float(r['g']) == pytest.approx(ref_l[r['image']], rel=1e-9, abs=1e-12)
    assert res['table']['G']['Wact_w-uniform'] == pytest.approx(res['table']['G']['L'], rel=1e-9)
    fid = P.read_csv(d / 'fidelity_per_image.csv')
    assert len(fid) == 12 and all(float(r['rel_mean']) == 0.0 for r in fid)
    paired = {(p['x'], p['y']): p for p in res['paired']}
    assert set(paired) == {('Wact_w-uniform', 'L'), ('Wact_w-uniform', 'F9|svd2|i3split')}
    assert abs(paired[('Wact_w-uniform', 'L')]['point']) < 1e-9

    # the pruned plan, all rows, with the identity probe's row reused through --probe-refs (equal protocol hash)
    assert wp('probe', *w['common'], '--plan', str(d_pr), '--plans', 'all', *probe, '--probe-refs', str(d),
              '--exp-id', 'VOD-E981') == 0
    s2, d2 = summary(w, 'VOD-E981')
    r2 = s2['result']
    names = [r['name'] for r in s_pr['result']['plans']]
    assert s2['status'] == 'complete' and r2['probed'] == names and all(n.endswith('-h3') for n in names)
    assert r2['reused']['Wact_w-uniform'] == 'probe_ref' and r2['probe_refs'][0]['configs'] == ['Wact_w-uniform']
    G = r2['table']['G']
    assert set(G) == {'L', 'B', 'F9|svd2|i3split', 'Wact_w-uniform', *names}
    assert len(r2['paired']) == len(names) * 3
    for p in r2['paired']:
        assert p['point'] == pytest.approx(G[p['x']] - G[p['y']], rel=1e-9, abs=1e-12) and p['ci'][0] <= p['ci'][1]
    for n in names:
        m = r2['meta'][n]
        assert m['unique_params'] == m['plan']['measured_trunk'] and m['total_params'] == m['unique_params'] + PR.NON_TRUNK
        assert np.isfinite(G[n]) and n in r2['fidelity']
    for name in ('probe.csv', 'paired.csv', 'frames.csv', 'probe_protocol.json', 'probe_meta.json', 'fidelity.csv'):
        assert (d2 / name).exists(), name
    # protocol mismatch: refused (reuse) ...
    assert wp('probe', *w['common'], '--plan', str(d_id), *probe, '--min-patches', '9', '--exp-id', 'VOD-E982') == 1
    s3, _ = summary(w, 'VOD-E982')
    assert s3['status'] == 'failed' and 'mismatch' in s3['result']['error'] and 'recompute' in s3['result']['error']
    # ... and other probe rows are reused only under an equal hash
    with pytest.raises(ValueError, match='protocol hash'):
        WP.load_probe_refs([str(d)], '0' * 64, [r['image'] for r in rows])
    # a plan run whose frames are not train-only is refused before any row is computed
    bad = w['tmp'] / 'dev_plan'
    shutil.copytree(d_id, bad)
    fr = P.read_csv(bad / 'frames.csv')
    fr[0]['role'] = 'dev_select'
    P._write_table(bad / 'frames.csv', fr)
    assert wp('probe', *w['common'], '--plan', str(bad), *probe, '--exp-id', 'VOD-E983') == 1
    s4, d4 = summary(w, 'VOD-E983')
    assert 'not a train-only selection' in s4['result']['error'] and not P.read_csv(d4 / 'per_image.csv')


def test_probe_resume_computes_only_the_missing_rows_and_keeps_the_meta(world, monkeypatch):
    w = world
    target = full_trunk(TH.tiny_vit(dtype=torch.float32)) - DEPTH * 64 * (2 * DIM + 1)
    assert plan_cli(w, 'VOD-E974', '--target-trunk', str(target), '--criteria', 'flap', '--allocations',
                    'uniform,global') == 0
    _, dplan = summary(w, 'VOD-E974')
    probe = ['--plan', str(dplan), '--plans', 'all', '--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3',
             '--draws', '200', '--exp-id', 'VOD-E984']
    real = H.probe_g
    calls = []

    def stop_at_third(trunk, *a, **k):
        calls.append(trunk.spec.label)
        if len(calls) == 3:
            raise KeyboardInterrupt('test: stop at the third W row')
        return real(trunk, *a, **k)
    monkeypatch.setattr(H, 'probe_g', stop_at_third)
    assert wp('probe', *w['common'], *probe) == 130
    s1, d = summary(w, 'VOD-E984')
    assert s1['status'] == 'interrupted'
    first = {(r['config'], r['image']): r['g'] for r in P.read_csv(d / 'per_image.csv')}
    assert len(first) == 2 * 12 and len(P.read_csv(d / 'fidelity_per_image.csv')) == 2 * 12
    names = json.loads((dplan / 'summary.json').read_text())['result']['plans']
    names = [r['name'] for r in names]
    calls.clear()
    monkeypatch.setattr(H, 'probe_g', lambda trunk, *a, **k: (calls.append(trunk.spec.label), real(trunk, *a, **k))[1])
    assert wp('probe', *w['common'], *probe, '--resume') == 0
    s2, _ = summary(w, 'VOD-E984')
    assert s2['status'] == 'complete' and calls == names[2:]
    rows = P.read_csv(d / 'per_image.csv')
    key = lambda r: (r['config'], r['image'])        # noqa: E731
    assert len(rows) == 4 * 12 and len({key(r) for r in rows}) == len(rows)
    assert all(first[key(r)] == r['g'] for r in rows if key(r) in first)
    fid = P.read_csv(d / 'fidelity_per_image.csv')
    assert len(fid) == 4 * 12 and len({(r['config'], r['image']) for r in fid}) == len(fid)
    assert set(s2['result']['meta']) == set(names) and set(s2['result']['fidelity']) == set(names)
    calls.clear()
    assert wp('probe', *w['common'], *probe, '--resume') == 0 and calls == []


# ------------------------------------------------------------------------------------------------------------------
# Review regressions
# ------------------------------------------------------------------------------------------------------------------
def test_probe_refs_reuse_a_p1d_directory_under_the_protocol_check(world):
    """Review fix: --probe-refs used to require probe_protocol.json, so a p1.py p1d directory (VOD-E006b's F9+w row,
    E006c) failed with FileNotFoundError; under --refs recompute a reference directory's own L/B/F9 entered as extra
    rows (pair (W, L) twice); a repeated --plans name ran the fidelity phase twice."""
    w = world
    argv = ['p1', 'p1d', '--manifest', str(w['man']), '--roles', 'dev_select', '--tokens', '20', '--device', 'cpu',
            '--weights-l', str(w['tmp'] / 'l.pth'), '--arch-l', ARCH, '--weights-b', str(w['tmp'] / 'b.pth'),
            '--arch-b', ARCH_B, '--variants', 'F9@2:i3split', '--ranks', '2', '--modes', 'i3split', '--whiten', 'on',
            '--folds', '3', '--draws', '200', *w['guards'], '--exp-id', 'VOD-E906']
    assert P.main(len(argv), *argv) == 0          # an E006b stand-in: p1d with the whitened F9 row (no probe_protocol)
    e006b = next(w['exp'].glob('VOD-E906_*'))
    assert not (e006b / 'probe_protocol.json').exists()
    fw = 'F9|svd2|i3split+w'
    want = {r['image']: float(r['g']) for r in P.read_csv(e006b / 'per_image.csv') if r['config'] == fw}
    assert len(want) == 12
    assert plan_cli(w, 'VOD-E975', '--keep', str(HIDDEN), '--criteria', 'act_w', '--allocations', 'uniform',
                    '--bias-comp', 'off') == 0
    _, dplan = summary(w, 'VOD-E975')
    probe = ['--plan', str(dplan), '--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws', '200']
    assert wp('probe', *w['common'], *probe, '--plans', 'Wact_w-uniform,Wact_w-uniform', '--probe-refs', str(e006b),
              '--exp-id', 'VOD-E985') == 0
    s, d = summary(w, 'VOD-E985')
    res = s['result']
    assert s['status'] == 'complete' and res['probed'] == ['Wact_w-uniform']
    assert res['reused'] == {'L': f'p1d_ref:{w["ref"]}', 'B': f'p1d_ref:{w["ref"]}',
                             'F9|svd2|i3split': f'p1d_ref:{w["ref"]}', fw: 'probe_ref'}
    rec = res['probe_refs'][0]
    assert rec['kind'] == 'p1d' and rec['hash'] == res['protocol_hash'] and fw in rec['configs']
    assert {(p['x'], p['y']) for p in res['paired']} == {('Wact_w-uniform', y) for y in ('L', 'F9|svd2|i3split', fw)}
    assert len(res['paired']) == 3
    assert res['table']['G'][fw] == pytest.approx(float(np.mean([want[i] for i in want])), rel=1e-12)
    assert len(P.read_csv(d / 'fidelity_per_image.csv')) == 12 and len(P.read_csv(d / 'per_image.csv')) == 12
    # recompute: L, B, F9 computed here; the reference directory's own L, B are not extra rows
    assert wp('probe', *w['common'], *probe, '--plans', 'all', '--probe-refs', str(e006b), '--refs', 'recompute',
              '--weights-b', str(w['tmp'] / 'b.pth'), '--arch-b', ARCH_B, '--no-fidelity', '--exp-id', 'VOD-E986') == 0
    s2, _ = summary(w, 'VOD-E986')
    r2 = s2['result']
    assert s2['status'] == 'complete' and r2['reused'] == {fw: 'probe_ref'}
    pairs = [(p['x'], p['y']) for p in r2['paired']]
    assert sorted(pairs) == sorted(('Wact_w-uniform', y) for y in ('L', 'F9|svd2|i3split', fw))
    # identity plan, recomputed L: G equal image by image (paired difference 0)
    assert abs(next(p for p in r2['paired'] if p['y'] == 'L')['point']) < 1e-12
    # the p1d directory is checked against the full protocol: a changed protocol, or a bare hash, is refused
    mine = json.loads((d / 'probe_protocol.json').read_text())['protocol']
    ids = [row[0] for row in mine['images']]
    per, _, recs = WP.load_probe_refs([str(e006b)], mine, ids)
    assert per[fw] == want and recs[0]['kind'] == 'p1d'
    with pytest.raises(ValueError, match='mismatch'):
        WP.load_probe_refs([str(e006b)], dict(mine, min_patches=9), ids)
    with pytest.raises(ValueError, match='full protocol'):
        WP.load_probe_refs([str(e006b)], res['protocol_hash'], ids)


@pytest.mark.parametrize('change', ['means', 'masks'])
def test_plan_resume_is_refused_when_recomputed_plans_differ_from_plan_npz(cohort, monkeypatch, change):
    """Review fix: on --resume with the scratch statistics gone, statistics recomputed differently used to rewrite
    plan.npz (masks) or keep it while building with new means (+bc), and the fidelity rows already written were still
    reused for the plans of the same name."""
    w = cohort
    target = full_trunk(TH.tiny_vit(dtype=torch.float32)) - DEPTH * 64 * (2 * DIM + 1)
    real_fid = P._fidelity_phase
    seen = []

    def cut(run, phase, trunks, L, items, *a, **k):          # the 2nd plan is cut after one image: partial run
        seen.append(next(iter(trunks)))
        if len(seen) == 2:
            real_fid(run, phase, trunks, L, items[:1], *a, **k)
            return False
        return real_fid(run, phase, trunks, L, items, *a, **k)
    monkeypatch.setattr(P, '_fidelity_phase', cut)
    args = ('--target-trunk', str(target), '--criteria', 'act,flap', '--allocations', 'uniform')
    assert plan_cli(w, 'VOD-E976', *args) == 0
    s0, d = summary(w, 'VOD-E976')
    assert s0['status'] == 'partial'
    monkeypatch.setattr(P, '_fidelity_phase', real_fid)
    meta = json.loads((d / 'stats_meta.json').read_text())
    stats_path = Path(meta['path'])
    before = {n: (d / n).read_bytes() for n in ('plan.npz', 'per_image.csv', 'summary.json', 'stats_meta.json')}
    stats_path.unlink()                                       # scratch cleaned: the resume recomputes the statistics
    real_stats = WP.collect_neuron_stats

    def changed(*a, **k):
        st = real_stats(*a, **k)
        if change == 'means':                                 # same masks, other +bc compensation means
            st['mlp_mean'] = st['mlp_mean'] * (1 + 1e-9)
        else:                                                 # other masks
            st['mlp_abs'], st['mlp_var'] = st['mlp_abs'][:, ::-1].copy(), st['mlp_var'][:, ::-1].copy()
        return st
    monkeypatch.setattr(WP, 'collect_neuron_stats', changed)
    assert plan_cli(w, 'VOD-E976', *args, '--resume') == 1
    refused = list(d.glob('summary.refused*.json'))
    assert len(refused) == 1
    r = json.loads(refused[0].read_text())
    assert r['status'] == 'resume_refused' and 'does not match' in r['result']['error']
    assert {n: (d / n).read_bytes() for n in before} == before and not stats_path.exists()
    # the same statistics recomputed (CPU, deterministic): the resume completes on the recorded plans
    monkeypatch.setattr(WP, 'collect_neuron_stats', real_stats)
    assert plan_cli(w, 'VOD-E976', *args, '--resume') == 0
    s2, _ = summary(w, 'VOD-E976')
    res = s2['result']
    assert s2['status'] == 'complete' and res['plan_npz']['rewritten'] is False and not res['stats'].get('reloaded')
    assert (d / 'plan.npz').read_bytes() == before['plan.npz'] and stats_path.exists()
    rows = P.read_csv(d / 'per_image.csv')
    assert len(rows) == 4 * 2 and len({(r['config'], r['image']) for r in rows}) == len(rows)


# ------------------------------------------------------------------------------------------------------------------
# Second order: ridge (Schur) compensation and the OBS criterion (E011 H11c tooling)
# ------------------------------------------------------------------------------------------------------------------
# Plan digests of the default bias modes (plain, +bc) x every first-order criterion x allocation, 3 of 4 heads kept,
# on tiny_vit() with images 0-2 (keep 200 of 256), computed with the module as it was before the ridge / obs options
# existed: the second-order code must not move any of them (pinned regression).
PINNED_PRE_RIDGE_DIGESTS = '09c274d8c5566ad1292b8d248592a8275df21723efff667a4822e96a60f11755'
LEGACY_PLAN_NPZ_KEYS = ['allocations', 'bias_comp', 'criteria', 'digests', 'head_keep', 'mlp_keep_bits', 'mlp_mean',
                        'names', 'proj_mean', 'shape']


def _synthetic(n=3000, m=10, d=4, seed=0, affine=True):
    """Activations X (n, m) with unit 3 = 0.3 a_0 - 1.2 a_5 (+ 0.5 if affine), fc2 W (d, m), b (d)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, m, dtype=torch.float64, generator=g) @ torch.randn(m, m, dtype=torch.float64, generator=g) + 0.7
    X[:, 3] = 0.3 * X[:, 0] - 1.2 * X[:, 5] + (0.5 if affine else 0.0)
    W = torch.randn(d, m, dtype=torch.float64, generator=g)
    b = torch.randn(d, dtype=torch.float64, generator=g)
    return X, W, b


def _moments(X):
    mu = X.mean(0)
    return mu, (X - mu).T @ (X - mu) / X.shape[0]


def _direct_err(X, W, b, keep, Wk, bk, w=None):
    """mean over tokens of sum_i w_i (original - pruned)_i^2, computed token by token."""
    e = (X @ W.T + b) - (X[:, torch.as_tensor(keep)] @ Wk.T + bk)
    w = torch.ones(W.shape[0], dtype=torch.float64) if w is None else w
    return float(((e ** 2) * w).sum(1).mean())


def test_defaults_are_unchanged_pinned_digests_bias_comp_parsing_and_resume_config(tmp_path):
    base = TH.tiny_vit()
    st = WP.collect_neuron_stats(base, images(3), heads=True)
    ar = WP.arithmetic(full_trunk(base), WP.dims(base), list(range(DEPTH)), keep=200, heads_keep=3)
    plans, scores = WP.make_plans(base, st, ar, WP.CRITERIA, WP.ALLOCATIONS, WP.parse_bias_comp('both'),
                                  head_criterion='flap')
    got = {p.name: p.digest() for p in plans}
    assert len(got) == 18 and all(not p.comp and p.ridge is None for p in plans)
    assert WP._sha256_bytes(json.dumps(got, sort_keys=True).encode()) == PINNED_PRE_RIDGE_DIGESTS
    assert sorted(WP.plan_arrays(plans, st, WP.dims(base))) == LEGACY_PLAN_NPZ_KEYS and set(scores) == set(WP.CRITERIA)
    # --bias-comp: the historical values give the historical tuples; lists keep the order of first appearance
    for text, want in (('off', (False,)), ('on', (True,)), ('both', (False, True)), ('on,ridge', (True, 'ridge')),
                       ('ridge,both,off,ridge_u,ridge', ('ridge', False, True, 'ridge_u'))):
        assert WP.parse_bias_comp(text) == want and all(type(a) is type(b) for a, b in zip(WP.parse_bias_comp(text),
                                                                                           want))
        if text in WP.BIAS_MODES:
            assert WP.parse_bias_comp(text) == WP.BIAS_MODES[text]
    for bad in ('magic', 'on,ridgeu', ''):
        with pytest.raises(ValueError):
            WP.parse_bias_comp(bad)
    assert WP.parse_grid('1,inf,1e-3,1') == (1e-3, 1.0, float('inf'))
    for bad in ('-1', 'nan', 'x', ''):
        with pytest.raises(ValueError):
            WP.parse_grid(bad)
    # parser defaults: criteria / allocations / bias modes as before, every new knob at its documented default
    a = WP.build_parser().parse_args(['plan', '--manifest', 'M'])
    assert (a.criteria, a.allocations, a.bias_comp) == ('act,act_w,flap', 'uniform,global', 'both')
    assert WP.CRITERIA == ('act', 'act_w', 'flap') and WP.ALL_CRITERIA == WP.CRITERIA + ('obs',)
    assert {k: getattr(a, k) for k in WP.NEW_PLAN_DEFAULTS} == WP.NEW_PLAN_DEFAULTS
    # a run recorded before the options existed compares as if they had been given at their defaults
    old = {k: v for k, v in vars(a).items() if k not in WP.NEW_PLAN_DEFAULTS}
    (tmp_path / 'config.json').write_text(json.dumps(old, default=str))
    assert not set(WP.NEW_PLAN_DEFAULTS) & set(WP._resume_config(a, tmp_path))
    a.obs_damp = 0.5
    assert WP._resume_config(a, tmp_path)['obs_damp'] == 0.5


def test_ridge_worked_example_of_the_docstring():
    cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=torch.float64)       # units j (kept), p (pruned)
    mu = torch.zeros(2, dtype=torch.float64)
    W = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    keep = np.array([True, False])
    errs = {}
    for eps in (0.0, 1.0, float('inf')):
        A, lam, _ = WP.ridge_solve(W, keep, mu, cov, eps, True)
        errs[eps] = WP.ridge_errors(W, keep, [A], mu, mu, cov)[0]
        assert float(A[0, 0]) == pytest.approx({0.0: 1.6, 1.0: 0.8, float('inf'): 0.0}[eps], abs=1e-15)
    assert errs[float('inf')] == pytest.approx(4.0) and errs[0.0] == pytest.approx(1.44)
    assert errs[1.0] == pytest.approx(2.08)
    assert WP.schur_residual(W, keep, cov) == pytest.approx(1.44)


@pytest.mark.parametrize('center', [True, False])
def test_ridge_is_exact_as_lambda_goes_to_zero_when_a_pruned_unit_is_a_combination_of_kept_units(center):
    # centred: unit 3 = 0.3 a_0 - 1.2 a_5 + 0.5 (affine, the bias refit absorbs the constant); uncentred: no constant
    X, W, b = _synthetic(affine=center)
    Xnew, _, _ = _synthetic(n=500, seed=7, affine=center)                 # fresh tokens obeying the same relation
    keep = np.ones(10, bool)
    keep[3] = False
    mu, cov = _moments(X)
    errs = []
    for eps in (1e-2, 1e-5, 1e-8, 1e-12):
        A, _, solver = WP.ridge_solve(W, keep, mu, cov, eps, center)
        Wk, bk = WP.ridge_apply(W, b, keep, mu, A, center)
        assert solver == 'cholesky'
        errs.append((_direct_err(X, W, b, keep, Wk, bk), _direct_err(Xnew, W, b, keep, Wk, bk)))
    assert errs[0][0] > errs[1][0] > errs[2][0] > errs[3][0]               # monotone in lambda
    assert errs[-1][0] < 1e-18 and errs[-1][1] < 1e-18                     # exact in and out of sample
    # the refit moved W[:, 3] onto columns 0 and 5 with the relation's coefficients
    A, _, _ = WP.ridge_solve(W, keep, mu, cov, 1e-12, center)
    Wk, bk = WP.ridge_apply(W, b, keep, mu, A, center)
    np.testing.assert_allclose(Wk[:, 0], W[:, 0] + 0.3 * W[:, 3], rtol=1e-9)
    np.testing.assert_allclose(Wk[:, 4], W[:, 5] - 1.2 * W[:, 3], rtol=1e-9)        # column 5 is the 5th kept
    if center:
        np.testing.assert_allclose(bk, b + 0.5 * W[:, 3], rtol=1e-9)
    else:
        assert torch.equal(bk, b)
    # +bc (A = 0) is not exact here
    Wk0, bk0 = WP.ridge_apply(W, b, keep, mu, torch.zeros(4, 9, dtype=torch.float64), True)
    assert _direct_err(X, W, b, keep, Wk0, bk0) > 1.0


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_ridge_in_sample_error_equals_the_schur_formula_and_is_never_worse_than_bc(seed):
    g = torch.Generator().manual_seed(100 + seed)
    n, m, d = 800, 24, 6
    X = torch.nn.functional.gelu(torch.randn(n, m, dtype=torch.float64, generator=g)
                                 @ torch.randn(m, m, dtype=torch.float64, generator=g) + 0.3)
    W = torch.randn(d, m, dtype=torch.float64, generator=g)
    b = torch.randn(d, dtype=torch.float64, generator=g)
    w = torch.rand(d, dtype=torch.float64, generator=g) + 0.1                # LayerScale^2 row weights
    keep = np.ones(m, bool)
    keep[np.random.default_rng(seed).choice(m, 9, replace=False)] = False
    mu, cov = _moments(X)
    K, Pi = np.nonzero(keep)[0], np.nonzero(~keep)[0]
    # +bc in sample: the FLAP bias with the same means
    bc_bias = b + W[:, Pi] @ mu[Pi]
    e_bc = _direct_err(X, W, b, keep, W[:, K], bc_bias)
    e_bc_w = _direct_err(X, W, b, keep, W[:, K], bc_bias, w)
    assert WP.ridge_errors(W, keep, [None], mu, mu, cov)[0] == pytest.approx(e_bc, rel=1e-10)
    for eps in (0.0, 1e-6, 1e-3, 1e-1, 1.0, 10.0):
        A, lam, _ = WP.ridge_solve(W, keep, mu, cov, eps, True)
        Wk, bk = WP.ridge_apply(W, b, keep, mu, A, True)
        e = _direct_err(X, W, b, keep, Wk, bk)
        assert WP.ridge_errors(W, keep, [A], mu, mu, cov)[0] == pytest.approx(e, rel=1e-9)        # closed form
        assert WP.ridge_errors(W, keep, [A], mu, mu, cov, w)[0] == pytest.approx(
            _direct_err(X, W, b, keep, Wk, bk, w), rel=1e-9)
        assert e <= e_bc * (1 + 1e-12) and _direct_err(X, W, b, keep, Wk, bk, w) <= e_bc_w * (1 + 1e-12)
        assert float((X @ W.T + b - X[:, K] @ Wk.T - bk).mean(0).abs().max()) < 1e-10      # mean preserved
        if eps == 0.0:
            assert e == pytest.approx(WP.schur_residual(W, keep, cov), rel=1e-9)            # the Schur complement
    # the weights do not depend on the row weighting (each output row is its own least-squares problem)
    A1, _, _ = WP.ridge_solve(W * w.sqrt()[:, None], keep, mu, cov, 1e-3, True)
    A0, _, _ = WP.ridge_solve(W, keep, mu, cov, 1e-3, True)
    np.testing.assert_allclose(A1, A0 * w.sqrt()[:, None], rtol=1e-10)
    # out of sample: the closed-form validation error (fit means in the bias) equals the token-level error
    Xv = torch.nn.functional.gelu(torch.randn(300, m, dtype=torch.float64, generator=g) + 0.5)
    mv, cv = _moments(Xv)
    A, _, _ = WP.ridge_solve(W, keep, mu, cov, 1e-2, True)
    Wk, bk = WP.ridge_apply(W, b, keep, mu, A, True)
    assert WP.ridge_errors(W, keep, [A], mu, mv, cv, w)[0] == pytest.approx(_direct_err(Xv, W, b, keep, Wk, bk, w),
                                                                            rel=1e-9)
    Au, _, _ = WP.ridge_solve(W, keep, mu, cov, 1e-2, False)
    Wu, bu = WP.ridge_apply(W, b, keep, mu, Au, False)
    assert WP.ridge_errors(W, keep, [Au], torch.zeros_like(mu), mv, cv)[0] == pytest.approx(
        _direct_err(Xv, W, b, keep, Wu, bu), rel=1e-9)


def test_mlp_moments_equal_a_direct_computation_per_split_and_merged():
    base = TH.tiny_vit()
    xs = images(5)
    split = [0, 1, 0, 0, 1]
    mom = WP.collect_mlp_moments(base, xs, [1, 4], split, acc_dtype=torch.float64)
    rec = {}
    hooks = [base.blocks[k].mlp.fc2.register_forward_pre_hook(
        lambda mod, i, k=k: rec.setdefault(k, []).append(i[0].reshape(-1, i[0].shape[-1]))) for k in (1, 4)]
    with torch.no_grad():
        for x in xs:
            untied(base)(x)
    for h in hooks:
        h.remove()
    assert mom['blocks'] == [1, 4] and mom['splits'] == 2 and mom['n'][:, 1].tolist() == [63, 42]
    for k in (1, 4):
        per = rec[k]
        for which, idx in (('fit', [0, 2, 3]), ('val', [1, 4]), ('full', [0, 1, 2, 3, 4])):
            a = torch.cat([per[i] for i in idx])
            N, mu, cov = WP.block_moments(mom, k, which)
            assert N == a.shape[0]
            np.testing.assert_allclose(mu, a.mean(0), rtol=1e-10, atol=1e-13)
            np.testing.assert_allclose(cov, (a - a.mean(0)).T @ (a - a.mean(0)) / N, rtol=1e-9, atol=1e-12)
    # first-order statistics are unchanged and agree with the moments' means
    st = WP.collect_neuron_stats(base, xs)
    np.testing.assert_allclose(WP.block_moments(mom, 4, 'full')[1], st['mlp_mean'][4], rtol=1e-12, atol=1e-14)
    f32 = WP.collect_mlp_moments(base, xs, [4], split)                       # default float32 accumulators
    assert f32['m2'][0][4].dtype == torch.float32
    np.testing.assert_allclose(WP.block_moments(f32, 4, 'full')[2], WP.block_moments(mom, 4, 'full')[2],
                               rtol=1e-5, atol=1e-7)


def test_ridge_split_uses_whole_groups_of_the_stats_frames_and_is_deterministic():
    fr = [P.Frame(f'{f}{g}{i}', Path('x'), f, f'{f}{g}') for f in ('A', 'B', 'C') for g in range(4) for i in range(2)]
    s = WP.ridge_split(fr, 0.25, 'salt')
    assert s == WP.ridge_split(list(fr), 0.25, 'salt') and sum(s) == 6               # 24 frames -> 6, whole pairs
    val = {(f.dataset, f.group) for f, v in zip(fr, s) if v}
    fit = {(f.dataset, f.group) for f, v in zip(fr, s) if not v}
    assert not val & fit and {d for d, _ in val} == {'A', 'B', 'C'}                     # interleaved families
    assert sum(WP.ridge_split(fr[:4], 0.25, 'salt')) == 2                            # 2 groups: one of them
    assert sum(WP.ridge_split(fr[:4], 0.9, 'salt')) == 2                             # never empties the fit split
    with pytest.raises(ValueError, match='at least 2'):
        WP.ridge_split(fr[:2], 0.25, 'salt')
    with pytest.raises(ValueError, match='outside'):
        WP.ridge_split(fr, 1.0, 'salt')
    # eps choice: lowest validation error, ties (also when the closed form rounds below 0) to the larger eps
    assert WP.pick_eps([3.0, 1.0, 1.0, 2.0]) == 2 and WP.pick_eps([5.0, 4.0, 3.0]) == 2
    assert WP.pick_eps([-1e-17, -1e-17, 5.0]) == 1 and WP.pick_eps([0.0, 0.0]) == 1 and WP.pick_eps([1.0, 2.0]) == 0


def test_ridge_reproduces_the_trunk_when_pruned_units_are_affine_in_kept_units_and_lambda_is_validated():
    base = TH.tiny_vit()
    k, j, p, q = 2, 10, 77, 140
    with torch.no_grad():
        fc1 = base.blocks[k].mlp.fc1
        fc1.weight[p], fc1.bias[p] = fc1.weight[j].clone(), fc1.bias[j].clone()      # a_p = a_j at every token
        fc1.weight[q] = 0                                                              # a_q = GELU(b_q): constant
    xs = images(24)                                       # 24 x 21 = 504 tokens > 254 kept units
    st = WP.collect_neuron_stats(base, xs)
    mask = np.ones((DEPTH, HIDDEN), bool)
    mask[k, [p, q]] = False
    hk = np.ones((DEPTH, HEADS), bool)
    mom = WP.collect_mlp_moments(base, xs, [k], acc_dtype=torch.float64)
    rp = WP.Plan('Wx-uniform+ridge', 'flap', 'uniform', True, mask, hk, comp='ridge')
    WP.compensate_ridge(base, rp, mom, (1e-12,))
    bc = WP.Plan('Wx-uniform+bc', 'flap', 'uniform', True, mask, hk)
    means = dict(mlp_mean=st['mlp_mean'])
    tr, tb, L = WP.build_trunk(base, rp, means), WP.build_trunk(base, bc, means), untied(base)
    assert tr.unique_params() == tb.unique_params() == full_trunk(base) - 2 * (2 * DIM + 1)
    with torch.no_grad():
        for x in images(3, seed=50):                     # images not used for the moments
            ref = L(x)
            assert max_rel(tr(x), ref) < 1e-8 and max_rel(tb(x), ref) > 1e-6
    W = base.blocks[k].mlp.fc2.weight.detach()
    col = list(np.nonzero(mask[k])[0]).index(j)
    np.testing.assert_allclose(rp.ridge[k][0][:, col], (W[:, j] + W[:, p]).numpy(), rtol=1e-6, atol=1e-9)
    assert rp.ridge_info[0]['insample_rel'] < 1e-10 and rp.ridge_info[0]['val_rel'] is None   # single eps: no split
    # eps validated on a split of the statistics frames: the lowest validation error wins; then the refit on all
    split = [i % 4 == 3 for i in range(24)]
    mom2 = WP.collect_mlp_moments(base, xs, [k], [int(v) for v in split], acc_dtype=torch.float64)
    grid = WP.parse_grid(WP.RIDGE_GRID)
    rv = WP.Plan('Wx-uniform+ridge', 'flap', 'uniform', True, mask, hk, comp='ridge')
    WP.compensate_ridge(base, rv, mom2, grid)
    r = rv.ridge_info[0]
    errs = [v['val_err'] for v in r['val']]
    assert [v['eps'] for v in r['val']] == list(grid) and sum(v['chosen'] for v in r['val']) == 1
    pick = WP.pick_eps(errs)
    assert r['eps'] == grid[pick] and r['val_err'] == errs[pick] == pytest.approx(min(errs), abs=1e-12)
    assert r['val_rel'] < 1e-6 and r['val'][pick]['chosen'] == 1
    N, mu, cov = WP.block_moments(mom2, k, 'full')
    Wd = base.blocks[k].mlp.fc2.weight.detach().double()
    A, lam, _ = WP.ridge_solve(Wd, mask[k], mu, cov, r['eps'], True)
    np.testing.assert_allclose(rv.ridge[k][0], WP.ridge_apply(Wd, base.blocks[k].mlp.fc2.bias.detach().double(),
                                                              mask[k], mu, A, True)[0].numpy(), rtol=1e-12)
    assert r['lam'] == pytest.approx(lam) and N == 24 * 21
    # eps = inf is +bc exactly (A = 0, bias + W_P mu_P)
    ri = WP.Plan('Wx-uniform+ridge', 'flap', 'uniform', True, mask, hk, comp='ridge')
    WP.compensate_ridge(base, ri, mom, (float('inf'),))
    ti = WP.build_trunk(base, ri, means)
    with torch.no_grad():
        for x in images(2, seed=60):
            assert max_rel(ti(x), tb(x)) < 1e-13
    # --fold-ls changes only the selection metric (rows weighted by gamma2^2), never the arrays for a given eps
    rf = WP.Plan('Wx-uniform+ridge', 'flap', 'uniform', True, mask, hk, comp='ridge')
    WP.compensate_ridge(base, rf, mom, (1e-12,), fold_ls=True)
    assert rf.comp_digest == rp.comp_digest
    g2 = base.blocks[k].ls2.gamma.detach().double() ** 2
    assert WP._row_weights(base.blocks[k], False) is None and torch.equal(WP._row_weights(base.blocks[k], True), g2)
    rw = WP.Plan('Wx-uniform+ridge', 'flap', 'uniform', True, mask, hk, comp='ridge')
    WP.compensate_ridge(base, rw, mom2, grid, fold_ls=True)
    _, muf, covf = WP.block_moments(mom2, k, 'fit')
    _, muv, covv = WP.block_moments(mom2, k, 'val')
    for v in rw.ridge_info[0]['val']:
        A = WP.ridge_solve(Wd, mask[k], muf, covf, v['eps'], True)[0]
        assert v['val_err'] == pytest.approx(WP.ridge_errors(Wd, mask[k], [A], muf, muv, covv, g2)[0], rel=1e-9,
                                             abs=1e-18)
    paths, _, energy, _ = WP.obs_paths(base, mom2, [k], 6, 0.01, fold_ls=True)
    want = WP.obs_path(Wd, cov, 6, 0.01, row_w=g2)
    assert paths[k][0].tolist() == want[0].tolist() and np.allclose(paths[k][1], want[1], rtol=1e-12)
    assert energy[k] == pytest.approx(float(((Wd * g2.sqrt()[:, None]) @ cov * (Wd * g2.sqrt()[:, None])).sum()))


def test_obs_greedy_matches_brute_force_on_a_tiny_block():
    import itertools
    g = torch.Generator().manual_seed(3)
    m, d = 7, 3
    X = torch.randn(40, m, dtype=torch.float64, generator=g) @ torch.randn(m, m, dtype=torch.float64, generator=g)
    cov = _moments(X)[1]
    W = torch.randn(d, m, dtype=torch.float64, generator=g)
    order, inc, delta = WP.obs_path(W, cov, 5, damp=0.05)
    H = cov + delta * torch.eye(m, dtype=torch.float64)
    assert delta == pytest.approx(0.05 * float(cov.diagonal().mean()))

    def J(removed):
        return 0.0 if not removed else WP.schur_residual(W, ~np.isin(np.arange(m), list(removed)), H)
    removed = []
    for s in range(5):                    # every greedy step is the brute-force best single removal given the past
        cand = [jj for jj in range(m) if jj not in removed]
        js = [J(removed + [jj]) for jj in cand]
        assert order[s] == cand[int(np.argmin(js))]
        assert inc[s] == pytest.approx(min(js) - J(removed), rel=1e-9, abs=1e-12)
        removed.append(int(order[s]))
    assert inc.sum() == pytest.approx(J(removed), rel=1e-10)           # increments add up to the damped Schur residual
    # one removal: greedy is the global optimum
    assert order[0] == int(np.argmin([J([jj]) for jj in range(m)]))
    # several removals: never better than the brute-force optimum over all subsets (sanity), and equal to it when the
    # objective separates (diagonal covariance)
    best3 = min(J(list(c)) for c in itertools.combinations(range(m), 3))
    assert inc[:3].sum() >= best3 - 1e-12
    dcov = torch.diag(torch.rand(m, dtype=torch.float64, generator=g) + 0.1)
    od, idg, dd = WP.obs_path(W, dcov, 3, damp=0.05)
    Hd = dcov + dd * torch.eye(m, dtype=torch.float64)
    brute = min(itertools.combinations(range(m), 3),
                key=lambda c: WP.schur_residual(W, ~np.isin(np.arange(m), list(c)), Hd))
    assert sorted(od.tolist()) == sorted(brute)
    # row weights (--fold-ls) = the same path on gamma-scaled rows
    w = torch.rand(d, dtype=torch.float64, generator=g) + 0.5
    o1, i1, _ = WP.obs_path(W, cov, 4, 0.05, row_w=w)
    o2, i2, _ = WP.obs_path(W * w.sqrt()[:, None], cov, 4, 0.05)
    assert o1.tolist() == o2.tolist() and np.allclose(i1, i2, rtol=1e-12)


def test_obs_compaction_keeps_the_path_and_global_allocation_merges_block_paths():
    g = torch.Generator().manual_seed(4)
    m, d = 40, 5
    X = torch.nn.functional.gelu(torch.randn(30, m, dtype=torch.float64, generator=g) * 2)    # rank-deficient
    cov = _moments(X)[1]
    W = torch.randn(d, m, dtype=torch.float64, generator=g)
    o_c, i_c, dl = WP.obs_path(W, cov, 35, 0.01)                  # compacts at 30, 22, 16, 12, 9, 6 survivors
    o_n, i_n, _ = WP.obs_path(W, cov, 35, 0.01, compact=0.0)      # never compacts
    assert o_c.tolist() == o_n.tolist() and np.allclose(i_c, i_n, rtol=1e-8, atol=1e-12)
    keep = np.ones(m, bool)
    keep[o_c] = False
    assert i_c.sum() == pytest.approx(WP.schur_residual(W, keep, cov + dl * torch.eye(m, dtype=torch.float64)),
                                      rel=1e-9)
    with pytest.raises(ValueError, match='at least one'):
        WP.obs_path(W, cov, m, 0.01)
    # global: joint greedy = merge of the per-block paths by the next increment (ties: lower block), floor respected
    paths = {0: (np.array([3, 1, 2]), np.array([1.0, 5.0, 9.0])), 2: (np.array([0, 2]), np.array([1.0, 2.0]))}
    mk = WP.obs_global_mask(paths, 3, 4, 3)
    assert sorted(zip(*np.nonzero(~mk))) == [(0, 3), (2, 0), (2, 2)]
    mk = WP.obs_global_mask(paths, 3, 4, 3, norm={0: 1.0, 2: 0.1})     # block 2 increments x10: 10, 20
    assert sorted(zip(*np.nonzero(~mk))) == [(0, 1), (0, 2), (0, 3)]
    with pytest.raises(ValueError, match='left unpruned'):
        WP.obs_global_mask(paths, 3, 4, 6)
    assert (~WP.obs_uniform_mask(paths, 3, 4, 2)).sum(1).tolist() == [2, 0, 2]


def test_obs_and_ridge_plans_count_build_and_round_trip_through_plan_npz(tmp_path):
    base = TH.tiny_vit()
    xs = images(6)
    st = WP.collect_neuron_stats(base, xs, heads=True)
    dm = WP.dims(base)
    full = full_trunk(base)
    ar = WP.arithmetic(full, dm, [1, 3, 4], keep=200, heads_keep=3)
    fr = [P.Frame(f'f{i}', Path('x'), 'A', f'g{i % 3}') for i in range(6)]
    split = WP.ridge_split(fr)
    mom = WP.collect_mlp_moments(base, xs, ar['eligible_blocks'], split)
    info = {}
    plans, scores = WP.make_plans(base, st, ar, ['flap', 'obs'], list(WP.ALLOCATIONS), (True, 'ridge', 'ridge_u'),
                                  'flap', moments=mom, info=info)
    names = [p.name for p in plans]
    assert len(plans) == 18 and len(set(names)) == 18 and 'Wobs-global_raw+ridgeu-h3' in names
    assert 'Wflap-uniform+ridge-h3' in names and len(info['obs']) == 3 and len(info['ridge']) == 12 * 3
    by = {p.name: p for p in plans}
    for p in plans:
        assert WP.build_trunk(base, p, dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean'])).unique_params() \
            == WP.predicted_trunk(full, dm, p) == ar['predicted_trunk'], p.name
        assert (~p.mlp_keep).sum() == 3 * 56 and p.mlp_keep[[0, 2, 5]].all()
        assert p.mlp_keep.sum(1)[[1, 3, 4]].min() >= ar['min_keep_global']
        assert (p.ridge is not None) == bool(p.comp) and p.bias_comp == (p.comp != 'ridge_u')
    # masks do not depend on the bias mode; obs uniform = the first n of each block's path
    assert (by['Wobs-uniform+bc-h3'].mlp_keep == by['Wobs-uniform+ridge-h3'].mlp_keep).all()
    assert np.isfinite(scores['obs'][[1, 3, 4]]).sum(1).tolist() == [HIDDEN - ar['min_keep_global']] * 3
    assert np.isinf(scores['obs'][0]).all()
    for blk in (1, 3, 4):
        first = np.argsort(scores['obs'][blk], kind='stable')[:56]
        assert sorted(np.nonzero(~by['Wobs-uniform+bc-h3'].mlp_keep[blk])[0].tolist()) == sorted(first.tolist())
    # the obs selection minimises the damped residual better than flap at the same count (in sample, every block)
    for blk in (1, 3, 4):
        N, mu, cov = WP.block_moments(mom, blk, 'full')
        H = cov + info['obs'][[1, 3, 4].index(blk)]['delta'] * torch.eye(HIDDEN, dtype=torch.float64)
        Wd = base.blocks[blk].mlp.fc2.weight.detach()
        assert WP.schur_residual(Wd, by['Wobs-uniform+bc-h3'].mlp_keep[blk], H) <= \
            WP.schur_residual(Wd, by['Wflap-uniform+bc-h3'].mlp_keep[blk], H) * (1 + 1e-12)
    # digests: ridge plans hash their compensated arrays; plain / +bc as before
    assert by['Wflap-uniform+ridge-h3'].digest() != by['Wflap-uniform+bc-h3'].digest()
    rr = by['Wflap-uniform+ridge-h3']
    saved = rr.comp_digest
    rr.comp_digest = '0' * 64
    with pytest.raises(ValueError, match='digest'):
        WP.build_trunk(base, rr, dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean']))
    rr.comp_digest = saved
    # plan.npz round trip: kinds and content digests restored and checked; the arrays come from the scratch file
    arrays = WP.plan_arrays(plans, st, dm)
    assert {'comp', 'comp_digests', 'ridge_eps', 'ridge_lambda'} <= set(arrays)
    WP._atomic_npz(tmp_path / 'plan.npz', arrays)
    back, _, order = WP.read_plan_npz(tmp_path / 'plan.npz')
    assert order == names and all(back[n].digest() == by[n].digest() and back[n].comp == by[n].comp for n in names)
    bad = dict(arrays, comp_digests=np.array([('f' * 64 if c else '') for c in arrays['comp']]))
    WP._atomic_npz(tmp_path / 'bad.npz', bad)                 # a ridge plan's content digest is part of its digest
    with pytest.raises(ValueError, match='recorded digest'):
        WP.read_plan_npz(tmp_path / 'bad.npz')
    rec = WP.save_comp(tmp_path / 'r.npz', rr.ridge)
    back[rr.name].ridge_ref = dict(path=rec['path'], sha256=rec['sha256'])
    t1 = WP.build_trunk(base, back[rr.name], dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean']))
    t0 = WP.build_trunk(base, rr, dict(mlp_mean=st['mlp_mean'], proj_mean=st['proj_mean']))
    with torch.no_grad():
        x = images(1, seed=30)[0]
        assert max_rel(t1(x), t0(x)) == 0.0
    back[rr.name].ridge_ref = None
    with pytest.raises(ValueError, match='no file recorded'):
        WP.build_trunk(base, back[rr.name], {})
    with pytest.raises(ValueError, match='second moments'):
        WP.make_plans(base, st, ar, ['obs'], ['uniform'], (True,))


@pytest.mark.parametrize('extra', [('--bias-comp', 'magic'), ('--bias-comp', 'on,ridgeu'), ('--ridge-grid', '-1'),
                                   ('--ridge-val-frac', '1'), ('--obs-damp', '0'), ('--criteria', 'obs,magic')])
def test_plan_refuses_bad_second_order_options_before_writing(cohort, extra):
    w = cohort
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        plan_cli(w, 'VOD-E960', *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before


def test_plan_cli_with_obs_and_ridge_records_everything_and_probe_uses_the_compensated_weights(world):
    w = world
    base = TH.tiny_vit(dtype=torch.float32)
    target = full_trunk(base) - DEPTH * 64 * (2 * DIM + 1)
    assert plan_cli(w, 'VOD-E977', '--target-trunk', str(target), '--criteria', 'flap,obs', '--allocations', 'uniform',
                    '--bias-comp', 'on,ridge') == 0
    s, d = summary(w, 'VOD-E977')
    res = s['result']
    names = ['Wflap-uniform+bc', 'Wflap-uniform+ridge', 'Wobs-uniform+bc', 'Wobs-uniform+ridge']
    assert s['status'] == 'complete' and [r['name'] for r in res['plans']] == names and res['all_match']
    assert all(r['measured_trunk'] == full_trunk(base) - 384 * (2 * DIM + 1) for r in res['plans'])
    assert [r['comp'] for r in res['plans']] == ['bc', 'ridge', 'bc', 'ridge']
    so = res['second_order']
    assert so['knobs'] == dict(WP.NEW_PLAN_DEFAULTS) and so['bias_modes'] == ['True', 'ridge']
    assert so['ridge']['grid'][-1] == float('inf') and len(so['obs']['blocks']) == DEPTH
    # the validation split is part of the stats frames, never a fidelity frame
    frames = P.read_csv(d / 'frames.csv')
    stats_ids = {r['id'] for r in frames if r['use'] == 'stats'}
    fid_ids = {r['id'] for r in frames if r['use'] == 'fid'}
    sp = P.read_csv(d / 'ridge_split.csv')
    assert {r['id'] for r in sp} == stats_ids and set(so['ridge']['split']['val_frames']) <= stats_ids
    assert not set(so['ridge']['split']['val_frames']) & fid_ids and {r['split'] for r in sp} == {'fit', 'val'}
    for name in ('ridge_lambda.csv', 'ridge_blocks.csv', 'obs_blocks.csv', 'moments_meta.json'):
        assert (d / name).exists(), name
    assert len(P.read_csv(d / 'ridge_blocks.csv')) == 2 * DEPTH
    assert len(P.read_csv(d / 'ridge_lambda.csv')) == 2 * DEPTH * len(WP.parse_grid(WP.RIDGE_GRID))
    files = res['plan_npz']['ridge_files']
    assert sorted(files) == ['Wflap-uniform+ridge', 'Wobs-uniform+ridge']
    for f in files.values():
        p = Path(f['path'])
        assert p.exists() and p.is_relative_to(w['tmp'] / 'scratch' / 'widthprune') and T.sha256_file(p) == f['sha256']
    assert not list((w['tmp'] / 'scratch').rglob('*.pending'))
    # the fidelity rows of a ridge plan are those of the trunk rebuilt from plan.npz + the scratch file
    plans, means, info = WP.load_plan_run(d, base)
    loaded = T.load_dinov2(w['tmp'] / 'l.pth', 'vit_large', torch.float32, P._arch(ARCH))
    fid = [P.Item(P.Frame(r['id'], Path(r['path'])), *P.preprocess(H.load_rgb(Path(r['path'])), 20))
           for r in frames if r['use'] == 'fid']
    rows = P.read_csv(d / 'per_image.csv')
    L = untied(loaded)
    for n in ('Wflap-uniform+ridge', 'Wobs-uniform+ridge'):
        tr = WP.build_trunk(loaded, plans[n], means)
        with torch.no_grad():
            for it in fid:
                refs = [P.norm_tap(t, 'ln', L.norm) for t in L(it.x)]
                want = P.compare([P.norm_tap(t, 'ln', L.norm) for t in tr(it.x)], refs)['rel_mean']
                got = [float(r['rel_mean']) for r in rows if r['config'] == n and r['image'] == it.frame.id]
                assert got == [pytest.approx(want, rel=1e-6)]
    # --resume recomputes the moments (CPU: identical), keeps plan.npz and every row
    sha = res['plan_npz']['sha256']
    assert plan_cli(w, 'VOD-E977', '--target-trunk', str(target), '--criteria', 'flap,obs', '--allocations', 'uniform',
                    '--bias-comp', 'on,ridge', '--resume') == 0
    s2, _ = summary(w, 'VOD-E977')
    assert s2['status'] == 'complete' and s2['result']['plan_npz']['sha256'] == sha
    assert s2['result']['plan_npz']['rewritten'] is False and len(P.read_csv(d / 'per_image.csv')) == len(rows)
    # probe: all four rows, unchanged code path
    probe = ['--p1d-ref', str(w['ref']), '--f9-rank', '2', '--folds', '3', '--draws', '200']
    assert wp('probe', *w['common'], '--plan', str(d), '--plans', 'all', *probe, '--exp-id', 'VOD-E987') == 0
    sp_, dp = summary(w, 'VOD-E987')
    r = sp_['result']
    assert sp_['status'] == 'complete' and r['probed'] == names
    for n in names:
        meta = r['meta'][n]
        assert np.isfinite(r['table']['G'][n]) and meta['unique_params'] == meta['plan']['measured_trunk']
    # a missing compensated-weights file fails the probe of that plan, with the reason recorded
    Path(files['Wobs-uniform+ridge']['path']).unlink()
    assert wp('probe', *w['common'], '--plan', str(d), '--plans', 'Wobs-uniform+ridge', *probe,
              '--exp-id', 'VOD-E988') == 1
    s3, _ = summary(w, 'VOD-E988')
    assert s3['status'] == 'failed' and 'missing' in s3['result']['error']


def test_plan_resume_with_saved_moments_rebuilds_a_deleted_ridge_file_exactly(cohort):
    w = cohort
    args = ('--keep', '200', '--criteria', 'obs', '--allocations', 'uniform,global', '--bias-comp', 'ridge_u,ridge',
            '--save-moments', '--fold-ls')
    assert plan_cli(w, 'VOD-E978', *args) == 0
    s, d = summary(w, 'VOD-E978')
    meta = json.loads((d / 'moments_meta.json').read_text())
    assert s['status'] == 'complete' and Path(meta['path']).exists() and meta['dtype'] == 'float32'
    files = s['result']['plan_npz']['ridge_files']
    assert sorted(files) == sorted(['Wobs-uniform+ridgeu', 'Wobs-uniform+ridge', 'Wobs-global+ridgeu',
                                    'Wobs-global+ridge'])
    gone = files['Wobs-global+ridge']
    Path(gone['path']).unlink()
    assert plan_cli(w, 'VOD-E978', *args, '--resume') == 0
    s2, _ = summary(w, 'VOD-E978')
    res = s2['result']
    assert s2['status'] == 'complete' and res['second_order']['moments']['reloaded'] is True
    assert res['plan_npz']['rewritten'] is False and res['plan_npz']['sha256'] == s['result']['plan_npz']['sha256']
    new = res['plan_npz']['ridge_files']['Wobs-global+ridge']
    assert Path(new['path']).exists() and new['content_digest'] == gone['content_digest']
    # a changed knob is a different configuration
    with pytest.raises(SystemExit, match='different configuration'):
        plan_cli(w, 'VOD-E978', *args, '--resume', '--obs-damp', '0.5')


# ------------------------------------------------------------------------------------------------------------------
# Adversarial review (track E): corrections and coverage of paths the tests above could not fail on
# ------------------------------------------------------------------------------------------------------------------
import math  # noqa: E402


def test_review_obs_damped_residual_is_the_penalised_ridge_objective_not_the_ridge_error():
    # The docstring used to call the OBS damped Schur residual 'the +ridge error at lambda = delta'. It is the penalised
    # ridge objective at the absolute lambda = delta plus delta ||W_P||_F^2, strictly larger than that ridge error.
    X, W, b = _synthetic(n=2000, m=10, d=4, seed=5)
    X = X + 0.3 * torch.randn(X.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    mu, cov = _moments(X)
    order, inc, delta = WP.obs_path(W, cov, 4, damp=0.05)
    keep = np.ones(10, bool)
    keep[order] = False
    K = np.nonzero(keep)[0]
    eps = delta / float(cov[K][:, K].diagonal().mean())          # the absolute lambda = delta
    A, lam, _ = WP.ridge_solve(W, keep, mu, cov, eps, True)
    assert lam == pytest.approx(delta, rel=1e-12)
    err = WP.ridge_errors(W, keep, [A], mu, mu, cov)[0]
    pen = err + delta * float((A ** 2).sum()) + delta * float((W[:, ~keep] ** 2).sum())
    assert float(inc.sum()) == pytest.approx(pen, rel=1e-9)
    assert float(inc.sum()) > err * (1 + 1e-3)


@pytest.mark.parametrize('extra', [('--obs-damp', '0.05'), ('--save-moments',), ('--moment-dtype', 'float64'),
                                   ('--ridge-grid', '1e-3,inf'), ('--ridge-val-frac', '0.5'),
                                   ('--ridge-val-salt', 'other'),
                                   ('--bias-comp', 'ridge', '--ridge-grid', '0', '--ridge-val-frac', '0.5'),
                                   ('--bias-comp', 'ridge', '--ridge-grid', '0', '--ridge-val-salt', 'other'),
                                   ('--criteria', 'flap', '--bias-comp', 'ridge', '--obs-damp', '0.05')])
def test_review_second_order_knobs_that_cannot_act_are_refused_before_writing(cohort, extra):
    # review fix: these used to run to completion with the knob silently ignored (recorded as if it had acted)
    w = cohort
    before = sorted(p.name for p in w['exp'].iterdir())
    with pytest.raises(SystemExit, match='refused'):
        plan_cli(w, 'VOD-E961', '--keep', '200', *extra)
    assert sorted(p.name for p in w['exp'].iterdir()) == before


def test_review_second_order_knob_check_accepts_every_combination_where_the_knob_acts():
    ap = WP.build_parser()
    ok = [[], ['--criteria', 'obs', '--obs-damp', '0.05'], ['--criteria', 'obs', '--save-moments'],
          ['--criteria', 'flap', '--bias-comp', 'on,ridge', '--moment-dtype', 'float64'],
          ['--bias-comp', 'ridge_u', '--ridge-grid', '1e-3,inf', '--ridge-val-frac', '0.5', '--ridge-val-salt', 's'],
          ['--bias-comp', 'ridge', '--ridge-grid', '0'],
          ['--ridge-grid', 'inf,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1']]          # the default grid, written differently
    for extra in ok:
        WP.check_second_order_args(ap.parse_args(['plan', '--manifest', 'M', *extra]))


def _hooked_inputs(base, xs, k):
    rec = []
    h = base.blocks[k].mlp.fc2.register_forward_pre_hook(lambda mod, i: rec.append(i[0].reshape(-1, i[0].shape[-1])))
    with torch.no_grad():
        for x in xs:
            untied(base)(x)
    h.remove()
    return rec


def test_review_ridge_u_lambda_is_validated_with_uncentred_errors_token_by_token():
    base = TH.tiny_vit()
    k = 3
    xs = images(8)
    split = [0, 1, 0, 0, 1, 0, 0, 1]
    mom = WP.collect_mlp_moments(base, xs, [k], split, acc_dtype=torch.float64)
    per = _hooked_inputs(base, xs, k)
    Xf = torch.cat([per[i] for i, s in enumerate(split) if s == 0])
    Xv = torch.cat([per[i] for i, s in enumerate(split) if s == 1])
    mask = np.ones((DEPTH, HIDDEN), bool)
    mask[k, np.random.default_rng(3).choice(HIDDEN, 60, replace=False)] = False
    hk = np.ones((DEPTH, HEADS), bool)
    grid = (1e-3, 1e-1, float('inf'))
    pu = WP.Plan('Wx-uniform+ridgeu', 'flap', 'uniform', False, mask, hk, comp='ridge_u')
    WP.compensate_ridge(base, pu, mom, grid)
    W = base.blocks[k].mlp.fc2.weight.detach().double()
    b = base.blocks[k].mlp.fc2.bias.detach().double()
    K = np.nonzero(mask[k])[0]
    Cf = Xf.T @ Xf / Xf.shape[0]
    rows = pu.ridge_info[0]['val']
    for v, eps in zip(rows, grid):
        if math.isinf(eps):
            Wk, bk = W[:, K], b                                   # the plain plan (uncentred, bias unchanged)
        else:
            lam = eps * float(Cf[K][:, K].diagonal().mean())
            CKK = Cf[K][:, K] + lam * torch.eye(len(K), dtype=torch.float64)
            A = torch.linalg.solve(CKK, Cf[K][:, ~mask[k]] @ W[:, ~mask[k]].T).T
            Wk, bk = W[:, K] + A, b
        assert v['val_err'] == pytest.approx(_direct_err(Xv, W, b, mask[k], Wk, bk), rel=1e-8)
    assert rows[0]['val_ref'] == pytest.approx(_direct_err(Xv, W, b, mask[k], W[:, K], b), rel=1e-8)



def test_review_obs_global_divides_by_the_block_energy_and_global_raw_does_not():
    base = TH.tiny_vit()
    with torch.no_grad():
        base.blocks[2].mlp.fc2.weight.mul_(30.0)                 # raw increments of block 2 x 900
    xs = images(6)
    st = WP.collect_neuron_stats(base, xs)
    ar = WP.arithmetic(full_trunk(base), WP.dims(base), [1, 2, 4], keep=200)
    mom = WP.collect_mlp_moments(base, xs, ar['eligible_blocks'])
    plans, _ = WP.make_plans(base, st, ar, ['obs'], ['global', 'global_raw'], (True,), moments=mom)
    by = {p.allocation: p.mlp_keep for p in plans}
    cap = HIDDEN - ar['min_keep_global']
    paths, _, energy, _ = WP.obs_paths(base, mom, ar['eligible_blocks'], cap)
    cut = {k: (o[:cap], i[:cap]) for k, (o, i) in paths.items()}
    assert (by['global'] == WP.obs_global_mask(cut, DEPTH, HIDDEN, ar['n_pruned_total'], energy)).all()
    assert (by['global_raw'] == WP.obs_global_mask(cut, DEPTH, HIDDEN, ar['n_pruned_total'], None)).all()
    assert (~by['global_raw'][2]).sum() < (~by['global'][2]).sum()      # the scaled block is spared only when raw


def test_review_ridge_weights_are_refused_when_the_file_or_its_record_does_not_match(tmp_path):
    base = TH.tiny_vit()
    xs = images(4)
    st = WP.collect_neuron_stats(base, xs)
    dm = WP.dims(base)
    ar = WP.arithmetic(full_trunk(base), dm, [1, 3], keep=220)
    mom = WP.collect_mlp_moments(base, xs, [1, 3])
    plans, _ = WP.make_plans(base, st, ar, ['flap'], ['uniform'], ('ridge',), moments=mom, ridge_grid=(1e-3,))
    p = plans[0]
    path = tmp_path / 'ridge.npz'
    rec = WP.save_comp(path, p.ridge)
    p.ridge, p.ridge_ref = None, dict(path=rec['path'], sha256=rec['sha256'])
    assert WP.plan_comp(p).keys() == {1, 3}
    # the same arrays written another way: content digest unchanged, file sha256 changed -> refused
    arrays = {f'w{k}': w for k, (w, _) in WP.load_comp(path).items()}
    arrays.update({f'b{k}': b for k, (_, b) in WP.load_comp(path).items()})
    WP._atomic_npz(path, arrays, compress=True)
    assert WP.comp_digest(WP.load_comp(path)) == p.comp_digest
    with pytest.raises(ValueError, match='sha256 differs'):
        WP.plan_comp(p)
    # a plan run whose summary records another content digest for the ridge file than plan.npz -> refused on load
    run = tmp_path / 'run'
    run.mkdir()
    pr = WP._atomic_npz(run / WP.PLAN_FILE, WP.plan_arrays(plans, st, dm))
    files = {p.name: dict(path=str(path), sha256=T.sha256_file(path), content_digest='0' * 64)}
    (run / 'summary.json').write_text(json.dumps(dict(command='plan', status='complete', result=dict(
        plan_npz=dict(sha256=pr['sha256'], ridge_files=files), plans=[], names=[p.name]))))
    with pytest.raises(ValueError, match='does not match plan.npz'):
        WP.load_plan_run(run, base)
    files[p.name]['content_digest'] = p.comp_digest
    (run / 'summary.json').write_text(json.dumps(dict(command='plan', status='complete', result=dict(
        plan_npz=dict(sha256=pr['sha256'], ridge_files=files), plans=[], names=[p.name]))))
    back, _, _ = WP.load_plan_run(run, base)
    assert back[p.name].ridge_ref == dict(path=str(path), sha256=T.sha256_file(path))


def test_review_saved_moments_are_reloaded_only_for_the_same_frames_split_blocks_and_dtype(cohort):
    w = cohort
    args = ('--keep', '200', '--criteria', 'obs', '--allocations', 'uniform', '--bias-comp', 'ridge',
            '--save-moments')
    assert plan_cli(w, 'VOD-E962', *args) == 0
    s, d = summary(w, 'VOD-E962')
    meta_path = d / 'moments_meta.json'
    for key, value in (('split_sha256', '0' * 64), ('blocks', [0]), ('dtype', 'float64'), ('ids_sha256', 'x')):
        meta = json.loads(meta_path.read_text())
        good = meta[key]
        meta[key] = value
        meta_path.write_text(json.dumps(meta))
        assert plan_cli(w, 'VOD-E962', *args, '--resume') == 0
        s2, _ = summary(w, 'VOD-E962')
        assert s2['status'] == 'complete' and s2['result']['second_order']['moments'].get('reloaded') is not True, key
        assert json.loads(meta_path.read_text())[key] == good           # recomputed and re-recorded
        assert s2['result']['plan_npz']['sha256'] == s['result']['plan_npz']['sha256']
    assert plan_cli(w, 'VOD-E962', *args, '--resume') == 0             # untouched record: reloaded
    assert summary(w, 'VOD-E962')[0]['result']['second_order']['moments']['reloaded'] is True


def test_review_every_second_order_knob_reaches_the_computation_and_the_fid_overlap_is_recorded(cohort):
    w = cohort
    frames = P.load_frames(w['man'], None, PR._range('0-79'), ['train'], None, P.SALT, None, [])
    sfr = P.balanced_subset(frames, 4, P.FID_SALT)[:4]
    default = WP.ridge_split(sfr)
    salt = next(f'rv{i}' for i in range(200) if WP.ridge_split(sfr, 0.5, f'rv{i}') != default)
    want_split = WP.ridge_split(sfr, 0.5, salt)
    args = ('--keep', '200', '--criteria', 'obs', '--allocations', 'uniform', '--bias-comp', 'ridge',
            '--obs-damp', '0.05', '--moment-dtype', 'float64', '--ridge-val-frac', '0.5', '--ridge-val-salt', salt,
            '--ridge-grid', '1e-3,1e-1,inf', '--save-moments')
    assert plan_cli(w, 'VOD-E963', *args) == 0
    s, d = summary(w, 'VOD-E963')
    so = s['result']['second_order']
    assert s['status'] == 'complete' and so['knobs']['obs_damp'] == 0.05 and so['knobs']['ridge_val_salt'] == salt
    sp = P.read_csv(d / 'ridge_split.csv')
    assert [r['id'] for r in sp] == [f.id for f in sfr]
    assert [int(r['split'] == 'val') for r in sp] == want_split
    assert sorted({float(r['eps']) for r in P.read_csv(d / 'ridge_lambda.csv')}) == [1e-3, 1e-1, float('inf')]
    meta = json.loads((d / 'moments_meta.json').read_text())
    mom = WP.load_moments(Path(meta['path']))
    assert meta['dtype'] == mom['dtype'] == 'float64' and mom['m2'][0][0].dtype == torch.float64
    for r in P.read_csv(d / 'obs_blocks.csv'):
        _, _, cov = WP.block_moments(mom, int(r['block']), 'full')
        assert float(r['delta']) == pytest.approx(0.05 * float(cov.diagonal().mean()), rel=1e-12)
    rows = P.read_csv(d / 'frames.csv')
    sg = {(r['dataset'], r['group']) for r in rows if r['use'] == 'stats'}
    fg = [(r['dataset'], r['group']) for r in rows if r['use'] == 'fid']
    ov = so['fid_group_overlap']
    assert ov['n_fid_frames'] == len(fg) == 2 and ov['n_stats_groups'] == len(sg)
    assert ov['n_fid_frames_sharing_a_stats_group'] == sum(g in sg for g in fg)
    assert ov['n_shared_groups'] == len(set(fg) & sg)


# --- VOD-E023 (Amendment 23): block ranges and an exact global prune total (WL2) ------------------------------------
def test_blocks_arg_ranges_and_blocks_text_round_trip():
    assert WP._blocks_arg('', 24) == list(range(24))
    assert WP._blocks_arg('0,2,5', 24) == [0, 2, 5]                      # the historical comma list, unchanged
    assert WP._blocks_arg('0-21', 24) == list(range(22))
    assert WP._blocks_arg('5, 0-2,2', 24) == [0, 1, 2, 5]
    for bad in ('3-1', '0-24', '-1', 'x'):
        with pytest.raises(ValueError):
            WP._blocks_arg(bad, 24)
    for bl in ([0], list(range(22)), [0, 1, 2, 5], [3, 7, 8, 9, 23]):
        assert WP._blocks_arg(WP.blocks_text(bl), 24) == bl
    assert WP.blocks_text(range(22)) == '0-21' and WP.blocks_text([0, 1, 2, 5]) == '0-2,5' and WP.blocks_text([0]) == '0'


def test_arithmetic_exact_prune_total_and_the_default_dict_unchanged():
    """n_total: the global allocations prune exactly n_total units over the eligible blocks (WL2: 40,680 over blocks
    0..21 of ViT-L -> 221,015,320, the W-ridge total moved off blocks 22-23); without it the dict is the historical
    one (no new keys)."""
    vitl = dict(depth=24, d=1024, hidden=4096, heads=16, head_dim=64, neuron=2049, head=64 * (3 * 1025 + 1024))
    full = PR.VITL_TRUNK
    old = WP.arithmetic(full, vitl, list(range(24)), None, 2401, None, 1, WP.MIN_KEEP_FRAC)
    assert 'uniform_consistent' not in old and old['n_pruned_total'] == 24 * 1695 == 40_680
    assert old['predicted_trunk'] == 221_015_320
    wl2 = WP.arithmetic(full, vitl, list(range(22)), None, 2401, None, 1, WP.MIN_KEEP_FRAC, n_total=40_680)
    assert wl2['n_pruned_total'] == 40_680 and wl2['predicted_trunk'] == full - 40_680 * 2049 == 221_015_320
    assert wl2['eligible_blocks'] == list(range(22)) and wl2['min_keep_global'] == 512
    assert wl2['uniform_total'] == 22 * 1695 and wl2['uniform_consistent'] is False
    assert {k: v for k, v in wl2.items() if k not in ('eligible_blocks', 'n_total_source', 'uniform_total',
                                                       'uniform_consistent', 'vit_l')} == \
        {k: v for k, v in old.items() if k not in ('eligible_blocks', 'vit_l')}
    with pytest.raises(ValueError, match='n_total'):        # more than the floor allows: 22 x (4096 - 512) units
        WP.arithmetic(full, vitl, list(range(22)), None, 2401, None, 1, WP.MIN_KEEP_FRAC, n_total=22 * 3584 + 1)
    same = WP.arithmetic(full, vitl, list(range(24)), None, 2401, None, 1, WP.MIN_KEEP_FRAC, n_total=40_680)
    assert same['uniform_consistent'] is True and same['predicted_trunk'] == old['predicted_trunk']


def test_blocks_arg_refuses_a_descending_range_inside_a_list():
    """E23 review: a descending range is refused even when the rest of the list is valid ('0,3-1' is not '0')."""
    for bad in ('0,3-1', '3-1,5', '2-2,9-4'):
        with pytest.raises(ValueError, match='descending'):
            WP._blocks_arg(bad, 24)
    assert WP._blocks_arg('2-2', 24) == [2]


# --------------------------------------------------------------------------------------------------------------------
# VOD-E024: lockstep OBS and ridge targets of a tied pair (composed pair MLP)
# --------------------------------------------------------------------------------------------------------------------
def _pair_block(m=12, d=4, n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for u in range(2):
        X = torch.nn.functional.gelu(torch.randn(n, m, dtype=torch.float64, generator=g) * 1.5) + 0.2 * u
        W = torch.randn(d, m, dtype=torch.float64, generator=g)
        b = torch.randn(d, dtype=torch.float64, generator=g)
        mu, cov = _moments(X)
        out.append((X, W, b, mu, cov))
    return out


def test_obs_path_joint_with_one_application_is_obs_path_bit_for_bit():
    for seed in range(3):
        (X, W, b, mu, cov), _ = _pair_block(m=40, d=5, n=30, seed=seed)
        w = torch.rand(5, dtype=torch.float64) + 0.5
        for rw in (None, w):
            o1, i1, d1 = WP.obs_path(W, cov, 35, 0.01, row_w=rw)
            o2, i2, d2 = WP.obs_path_joint([W], [cov], 35, 0.01, row_ws=[rw])
            assert o1.tolist() == o2.tolist() and np.array_equal(i1, i2) and d2 == [d1]
    # two identical applications: the same path with doubled increments
    o1, i1, d1 = WP.obs_path(W, cov, 20, 0.01)
    o2, i2, d2 = WP.obs_path_joint([W, W.clone()], [cov, cov.clone()], 20, 0.01)
    assert o1.tolist() == o2.tolist() and np.allclose(i2, 2 * i1, rtol=1e-12) and d2 == [d1, d1]
    with pytest.raises(ValueError, match='at least one'):
        WP.obs_path_joint([W], [cov], 40)
    with pytest.raises(ValueError, match='same hidden width'):
        WP.obs_path_joint([W, W[:, :10]], [cov, cov[:10, :10]], 3)


def test_obs_path_joint_is_the_greedy_of_the_summed_damped_schur_residual():
    """Every lockstep step is the brute-force best single removal of sum_u S_u (damped Schur residual) given the past;
    the increments add up to it (also across compaction); keep_from_path keeps the complement."""
    (X0, W0, _, _, c0), (X1, W1, _, _, c1) = _pair_block(m=9, d=3, n=40, seed=5)
    order, inc, deltas = WP.obs_path_joint([W0, W1], [c0, c1], 6, damp=0.05)
    Hs = [c + dl * torch.eye(9, dtype=torch.float64) for c, dl in zip((c0, c1), deltas)]
    assert deltas == [pytest.approx(0.05 * float(c.diagonal().mean())) for c in (c0, c1)]

    def J(removed):
        keep = ~np.isin(np.arange(9), list(removed))
        return 0.0 if not removed else sum(WP.schur_residual(W, keep, H) for W, H in zip((W0, W1), Hs))
    removed = []
    for s in range(6):
        cand = [j for j in range(9) if j not in removed]
        js = [J(removed + [j]) for j in cand]
        assert order[s] == cand[int(np.argmin(js))]
        assert inc[s] == pytest.approx(min(js) - J(removed), rel=1e-9, abs=1e-12)
        removed.append(int(order[s]))
    assert inc.sum() == pytest.approx(J(removed), rel=1e-10)
    keep = WP.keep_from_path(order, 9, 5)
    assert keep.sum() == 5 and not keep[order[:4]].any()
    assert WP.keep_from_path(order, 9, 9).all()
    with pytest.raises(ValueError, match='removals'):
        WP.keep_from_path(order, 9, 2)
    (_, Wa, _, _, ca), (_, Wb, _, _, cb) = _pair_block(m=40, d=5, n=30, seed=8)
    oc, ic, _ = WP.obs_path_joint([Wa, Wb], [ca, cb], 35, 0.01)
    on, in_, dl = WP.obs_path_joint([Wa, Wb], [ca, cb], 35, 0.01, compact=0.0)
    assert oc.tolist() == on.tolist() and np.allclose(ic, in_, rtol=1e-8, atol=1e-12)
    keep = WP.keep_from_path(oc, 40, 5)
    assert ic.sum() == pytest.approx(sum(WP.schur_residual(W, keep, c + d_ * torch.eye(40, dtype=torch.float64))
                                         for W, c, d_ in zip((Wa, Wb), (ca, cb), dl)), rel=1e-9)


def test_ridge_targets_pair_is_ridge_solve_and_apply_per_application_and_validates_like_compensate_ridge():
    blk = _pair_block(m=12, d=4, n=400, seed=2)
    keep = np.ones(12, bool)
    keep[[1, 4, 7]] = False
    Ws, bs = [x[1] for x in blk], [x[2] for x in blk]
    mom = [(x[3], x[4]) for x in blk]
    tg = WP.ridge_targets_pair(Ws, bs, keep, mom, eps=0.1)
    for (X, W, b, mu, cov), t in zip(blk, tg):
        A, lam, solver = WP.ridge_solve(W, keep, mu, cov, 0.1)
        Wk, bk = WP.ridge_apply(W, b, keep, mu, A)
        assert torch.equal(t['A'], A) and torch.equal(t['W'], Wk) and torch.equal(t['b'], bk)
        assert t['lam'] == lam and t['eps'] == 0.1 and t['val'] == []
        # the centred bias keeps the mean output on the statistics sample
        assert torch.allclose((X[:, torch.as_tensor(keep)] @ Wk.T + bk).mean(0), (X @ W.T + b).mean(0), atol=1e-10)
    # a validated grid: fit / val moments of a sample split, pick_eps on ridge_errors, refit on the full moments
    grid = (1e-6, 1e-3, 1e-1)
    fit = [_moments(x[0][:200]) for x in blk]
    val = [_moments(x[0][200:]) for x in blk]
    tv = WP.ridge_targets_pair(Ws, bs, keep, mom, grid=grid, fit=fit, val=val)
    for i, (t, W) in enumerate(zip(tv, Ws)):
        As = [WP.ridge_solve(W, keep, fit[i][0], fit[i][1], g)[0] for g in grid]
        errs = WP.ridge_errors(W, keep, As, fit[i][0], val[i][0], val[i][1])
        assert t['eps'] == grid[WP.pick_eps(errs)] and [r['val_err'] for r in t['val']] == errs
        assert torch.equal(t['A'], WP.ridge_solve(W, keep, mom[i][0], mom[i][1], t['eps'])[0])
    with pytest.raises(ValueError, match='exactly one'):
        WP.ridge_targets_pair(Ws, bs, keep, mom)
    with pytest.raises(ValueError, match='fit and val'):
        WP.ridge_targets_pair(Ws, bs, keep, mom, grid=grid)
