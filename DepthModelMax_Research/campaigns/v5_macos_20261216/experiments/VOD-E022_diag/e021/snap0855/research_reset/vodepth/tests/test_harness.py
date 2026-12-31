"""CPU tests of the VOD-E014 teacher harness (research_reset/vodepth/harness.py) on a tiny random MoGe-2-shaped model
(pinned MoGe code, DINOv2 backbone of width 32, depth 8, 2 heads, MLP hidden 128; tiny neck and heads).

Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && \
     OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest research_reset/vodepth/tests/test_harness.py -q
No real weights, downloads, MPS or real data: synthetic cohort files under pytest's tmp_path; the ViT-L checks use a
meta-device backbone (no storage).
"""
import contextlib
import copy
import csv
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.data.interface import group_bucket  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402

DIM, DEPTH, HEADS = 32, 8, 2
HIDDEN = 4 * DIM
TOKENS = 48
KEEP = 80
IMG_H, IMG_W = 42, 56
CPU = torch.device('cpu')
FAMS = ('FamA', 'FamB')


@pytest.fixture(autouse=True)
def _no_assets(monkeypatch):
    monkeypatch.setattr(HA, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'USE_ASSETS', False)


# ------------------------------------------------------------------------------------------------------------------
# Tiny MoGe-2-shaped teacher
# ------------------------------------------------------------------------------------------------------------------
def _stack(d, out):
    return dict(dim_in=[d, 16, 8, 8, 4], dim_out=[None, None, None, None, out], dim_res_blocks=[d, 16, 8, 8, 4],
                num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none', res_block_hidden_norm='none',
                resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear'])


def tiny_moge(seed=0):
    """MoGeModel (pinned source) whose encoder backbone is a random DINOv2 DinoVisionTransformer of width 32, depth 8,
    with non-trivial norms, biases and LayerScale; intermediate layers [1, 3, 5, 7] (taps 2, 4, 6, 8)."""
    ma.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    from moge.model.modules.dinov2.models.vision_transformer import DinoVisionTransformer
    torch.manual_seed(seed)
    d = DIM
    cfg = dict(encoder=dict(backbone='dinov2_vits14', intermediate_layers=[1, 3, 5, 7], dim_out=d),
               neck=dict(dim_in=[d + 2, 2, 2, 2, 2], dim_out=None, dim_res_blocks=[d, 16, 8, 8, 4],
                         num_res_blocks=[0, 1, 1, 1, 0], res_block_in_norm='none', res_block_hidden_norm='none',
                         resamplers=['conv_transpose', 'conv_transpose', 'conv_transpose', 'bilinear']),
               points_head=_stack(d, 3), mask_head=_stack(d, 1), scale_head=dict(dims=[d, d, d, 1]),
               remap_output='exp', num_tokens_range=[1200, 3600])
    m = MoGeModel(**cfg)
    bb = DinoVisionTransformer(img_size=518, patch_size=14, embed_dim=d, depth=DEPTH, num_heads=HEADS, mlp_ratio=4,
                               init_values=1.0, ffn_layer='mlp', block_chunks=0, num_register_tokens=0,
                               interpolate_antialias=False, interpolate_offset=0.1)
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
    m.encoder.output_projections = torch.nn.ModuleList([torch.nn.Conv2d(d, d, 1) for _ in range(4)])
    return m.float().eval().requires_grad_(False)


def img14(model, x, tokens=TOKENS):
    """The backbone input of the teacher encode path (DINOv2Encoder.forward's first two lines)."""
    bh, bw = ma.token_grid(tokens, x.shape[-2], x.shape[-1])
    enc = model.encoder
    y = F.interpolate(x, (bh * 14, bw * 14), mode='bilinear', align_corners=False, antialias=True)
    return (y - enc.image_mean) / enc.image_std


def rgb(seed=0, h=IMG_H, w=IMG_W):
    return torch.rand(1, 3, h, w, generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------------------------------
# Synthetic cohort
# ------------------------------------------------------------------------------------------------------------------
_GROUPS = {}


def _grp(fam, split, g):
    key = (fam, split, str(g))
    if key not in _GROUPS:
        lo, hi = TE.BUCKET_RANGES[split]
        n = 0
        while not lo <= group_bucket(fam, f'{g}-{n}', 'vod1') <= hi:
            n += 1
        _GROUPS[key] = f'{g}-{n}'
    return _GROUPS[key]


def write_cohort(root: Path, n_train=4, n_dev_groups=2, n_dev_per_group=2):
    """Train frames (rgb plus labels that must never be read by `plan`) and dev_select frames (rgb, depth, k)."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
    k = np.array([[0.8, 0, 0.5], [0, 0.8 * IMG_W / IMG_H, 0.5], [0, 0, 1.0]])
    lines = []
    for fam in FAMS:
        for i in range(n_train):
            fid = f'{fam}-t{i}'
            grp = _grp(fam, 'train', f'tr{i}')
            np.savez(root / f'{fid}.npz', rgb=rng.integers(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8),
                     depth=np.full((IMG_H, IMG_W), 2.0, np.float32), valid=np.ones((IMG_H, IMG_W), bool), k=k)
            lines.append(dict(id=fid, dataset=fam, group=grp, role='train', bucket=group_bucket(fam, grp, 'vod1'),
                              npz=f'{fid}.npz'))
        for g in range(n_dev_groups):
            grp = _grp(fam, 'dev_select', f'dv{g}')
            for j in range(n_dev_per_group):
                fid = f'{fam}-d{g}{j}'
                depth = (2.0 + 0.05 * yy + 0.02 * xx + 0.3 * g + 0.1 * j).astype(np.float32)
                np.savez(root / f'{fid}.npz', rgb=rng.integers(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8),
                         depth=depth, k=k)
                lines.append(dict(id=fid, dataset=fam, group=grp, role='dev_select',
                                  bucket=group_bucket(fam, grp, 'vod1'), npz=f'{fid}.npz'))
    (root / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in lines))
    return root / 'frames.jsonl'


def plan_argv(manifest, root, *extra):
    return ['plan', '--manifest', str(manifest), '--tokens', str(TOKENS), '--device', 'cpu', '--n-images', '4',
            '--pool', '4', '--fid-n-images', '4', '--keep', str(KEEP), '--criteria', 'act,flap',
            '--allocations', 'uniform,global', '--exp-id', 'VOD-E900', '--name', 'hplan',
            '--experiments-root', str(root), '--scratch', str(root / 'scratch'), *extra]


def eval_argv(manifest, root, plan_dir, *extra):
    return ['eval', '--manifest', str(manifest), '--plan', str(plan_dir), '--tokens', str(TOKENS), '--device', 'cpu',
            '--exp-id', 'VOD-E901', '--name', 'heval', '--experiments-root', str(root), '--bench-repeats', '0',
            '--memlog', 'off', '--warmup', '0', '--dump-root', str(root / 'dumps'), *extra]


def run_cli(argv, models=None):
    args = HA.build_parser().parse_args(argv)
    return HA.execute(args, argv, models)


@pytest.fixture(scope='module')
def planned(tmp_path_factory):
    """One plan run on the tiny teacher (shared by several tests; they never modify it)."""
    root = tmp_path_factory.mktemp('plan')
    manifest = write_cohort(root / 'cohort')
    model = tiny_moge(0)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HA, 'USE_ASSETS', False)
        mp.setattr(P, 'USE_ASSETS', False)
        rc = run_cli(plan_argv(manifest, root / 'exp'), {'vitl': model})
    return dict(rc=rc, root=root, manifest=manifest, model=model, plan=root / 'exp' / 'VOD-E900_hplan')


# ------------------------------------------------------------------------------------------------------------------
# Structure and parameter counts
# ------------------------------------------------------------------------------------------------------------------
def meta_vitl(monkeypatch):
    ma.add_pinned_moge()
    from moge.model.modules.dinov2.hub.backbones import dinov2_vitl14
    orig = torch.linspace          # the constructor's drop-path schedule calls .item(), impossible on meta
    monkeypatch.setattr(torch, 'linspace', lambda *a, **k: orig(*a, **dict(k, device='cpu')))
    with torch.device('meta'):
        bb = dinov2_vitl14(pretrained=False)
    monkeypatch.setattr(torch, 'linspace', orig)
    return bb


def test_vitl_backbone_report_and_width_arithmetic(monkeypatch):
    bb = meta_vitl(monkeypatch)
    rep = HA.backbone_report(bb)
    assert rep['is_vitl'] and all(rep['vitl_checks'].values())
    assert rep['params'] == dict(full=304_368_640, embed=2_008_064, norm=2_048, block=12_598_272,
                                 blocks=24 * 12_598_272, sum_check=True)
    assert rep['registers'] == 0 and rep['act'] == 'GELU' and rep['neuron'] == 2049 and not rep['chunked']
    dm = WP.dims(bb)
    exp = HA.expected_backbone(rep['params']['full'], dm, 2401)
    assert exp == 304_368_640 - 24 * 2049 * (4096 - 2401) == 221_015_320 == WP.VITL_UNIFORM_TRUNK
    keep = np.ones((24, 4096), bool)
    keep[:, :1695] = False
    plan = WP.Plan('Wx', 'act', 'uniform', False, keep, np.ones((24, 16), bool))
    blocks = HA.compressed_blocks(bb, plan, {'mlp_mean': None})
    with HA.swapped_blocks(bb, blocks):
        assert HA.count_params(bb) == 221_015_320 == WP.predicted_trunk(304_368_640, dm, plan)
        assert tuple(bb.blocks[0].mlp.fc1.weight.shape) == (2401, 1024)
        assert tuple(bb.blocks[23].mlp.fc2.weight.shape) == (1024, 2401)
    assert HA.count_params(bb) == 304_368_640                          # restored
    arith = WP.arithmetic(304_368_640, dm, list(range(24)), None, 2401, None, 1, WP.MIN_KEEP_FRAC)
    assert arith['predicted_trunk'] == 221_015_320


def test_tiny_backbone_is_not_vitl_and_is_refused():
    rep = HA.backbone_report(HA.backbone_of(tiny_moge()))
    assert not rep['is_vitl'] and rep['depth'] == DEPTH and rep['hidden'] == HIDDEN and rep['params']['sum_check']
    with pytest.raises(ValueError, match='not the expected MoGe-2 ViT-L'):
        HA.require_vitl(rep)


# ------------------------------------------------------------------------------------------------------------------
# Hooks on the encode path
# ------------------------------------------------------------------------------------------------------------------
def test_mlp_stats_hooks_capture_the_encode_path_and_equal_widthprune():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    xs = [rgb(i) for i in range(3)]
    st = HA.collect_mlp_stats(model, xs, TOKENS)
    ref = WP.collect_neuron_stats(bb, [img14(model, x) for x in xs])       # same backbone input, widthprune's code
    bh, bw = ma.token_grid(TOKENS, IMG_H, IMG_W)
    assert list(st['n_tokens']) == [3 * (bh * bw + 1)] * DEPTH and int(st['n_images']) == 3
    for k in ('mlp_abs', 'mlp_mean', 'mlp_var'):
        np.testing.assert_allclose(st[k], ref[k], rtol=1e-9, atol=1e-12)
    # direct computation: the fc2 input (= GELU(fc1 x)) of every token of every image during moge_adapter.encode
    rec = {}
    hs = [blk.mlp.fc2.register_forward_pre_hook(lambda m, i, k=k: rec.setdefault(k, []).append(i[0][0]))
          for k, blk in enumerate(bb.blocks)]
    with torch.no_grad():
        for x in xs:
            ma.encode(model, x, TOKENS)
    for h in hs:
        h.remove()
    for k in range(DEPTH):
        a = torch.cat(rec[k]).double().numpy()
        assert a.shape[1] == HIDDEN
        np.testing.assert_allclose(st['mlp_abs'][k], np.abs(a).mean(0), rtol=1e-6)
        np.testing.assert_allclose(st['mlp_mean'][k], a.mean(0), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(st['mlp_var'][k], a.var(0), rtol=1e-5, atol=1e-7)
    for blk in bb.blocks:                                               # no hook left behind
        assert not blk.mlp.fc2._forward_pre_hooks


def test_taps_are_the_encode_path_residual_stream():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    x = rgb(5)
    taps = T.default_taps(DEPTH)
    got = HA.encode_taps(model, x, TOKENS, taps, 'ln')
    with torch.no_grad():
        h = bb.prepare_tokens_with_masks(img14(model, x))
        states = []
        for blk in bb.blocks:
            h = blk(h)
            states.append(h)
        for t, g in zip(taps, got):
            assert torch.equal(g, F.layer_norm(states[t - 1], (DIM,), eps=1e-6)[0].float())
        # 'final' tap norm of the last tap = MoGe-2's own normalised patch tokens of that layer (encode_layers)
        fin = HA.encode_taps(model, x, TOKENS, taps, 'final')
        enc = ma.encode_layers(model, x, TOKENS)
        last = enc['layers'][taps[-1] - 1][0].flatten(1).T
        assert torch.allclose(fin[-1][1:], last, atol=1e-6)
    assert all(not blk._forward_hooks for blk in bb.blocks)


def test_tie_stats_hooks_equal_tying_collect_input_stats():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    xs = [rgb(i) for i in range(2)]
    got = HA.collect_tie_stats(model, xs, TOKENS, [1, 2, 5])
    ref = T.collect_input_stats(bb, [img14(model, x) for x in xs], [1, 2, 5])
    assert sorted(got) == [1, 2, 5]
    for k in got:
        assert set(got[k]) == set(T.MATRICES)
        for m in T.MATRICES:
            assert torch.allclose(got[k][m], ref[k][m], rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------------------------------------------------------
# Slicing and bias compensation
# ------------------------------------------------------------------------------------------------------------------
def test_slicing_with_keep_all_preserves_outputs_exactly():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    x = rgb(3)
    with torch.no_grad():
        ref = ma.encode(model, x, TOKENS)
        ref_out = ma.decode(model, ref)
    full = HA.count_params(bb)
    keep = np.ones(HIDDEN, bool)
    mean = np.random.default_rng(0).normal(size=HIDDEN)
    blocks = [WP.pruned_block(b, keep, np.ones(HEADS, bool), mean, None, True) for b in bb.blocks]   # forced slices
    assert all(b is not o and b.mlp.fc1 is not o.mlp.fc1 for b, o in zip(blocks, bb.blocks))
    with HA.swapped_blocks(bb, blocks):
        assert HA.count_params(bb) == full == HA.expected_backbone(full, WP.dims(bb), HIDDEN)
        with torch.no_grad():
            got = ma.encode(model, x, TOKENS)
            got_out = ma.decode(model, got)
        assert torch.equal(got['features'], ref['features']) and torch.equal(got['cls'], ref['cls'])
        assert torch.equal(got_out['points'], ref_out['points']) and torch.equal(got_out['log_scale'],
                                                                                 ref_out['log_scale'])
    assert all(a is b for a, b in zip(bb.blocks, HA.backbone_of(model).blocks))
    # a plan that keeps everything returns the original modules (nothing is copied)
    plan = WP.Plan('Wall', 'act', 'uniform', True, np.ones((DEPTH, HIDDEN), bool), np.ones((DEPTH, HEADS), bool))
    assert all(a is b for a, b in zip(HA.compressed_blocks(bb, plan, {'mlp_mean': None}), bb.blocks))


def test_bias_compensation_matches_widthprune_formula_and_count():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    st = HA.collect_mlp_stats(model, [rgb(i) for i in range(2)], TOKENS)
    dm = WP.dims(bb)
    full = HA.count_params(bb)
    arith = WP.arithmetic(full, dm, list(range(DEPTH)), None, KEEP, None, 1, WP.MIN_KEEP_FRAC)
    plans, _ = WP.make_plans(bb, st, arith, ['flap'], ['uniform', 'global'], (False, True))
    fc2 = HA.plan_fc2_biases(bb, plans, st)
    assert fc2.shape == (4, DEPTH, DIM)
    for i, p in enumerate(plans):
        blocks = HA.compressed_blocks(bb, p, {'mlp_mean': st['mlp_mean']})
        np.testing.assert_array_equal(HA.built_fc2_biases(blocks), fc2[i])
        for k, blk in enumerate(bb.blocks):
            b0 = blk.mlp.fc2.bias.detach().double()
            if p.bias_comp:
                pr = np.nonzero(~p.mlp_keep[k])[0]
                want = b0 + blk.mlp.fc2.weight.detach().double()[:, pr] @ torch.as_tensor(st['mlp_mean'][k][pr])
            else:
                want = b0
            np.testing.assert_allclose(fc2[i, k], want.float().numpy(), rtol=0, atol=0)
            assert blocks[k].mlp.fc1.out_features == int(p.mlp_keep[k].sum())
        with HA.swapped_blocks(bb, blocks):
            assert HA.count_params(bb) == WP.predicted_trunk(full, dm, p) == HA.expected_backbone(full, dm, KEEP) \
                == full - DEPTH * (2 * DIM + 1) * (HIDDEN - KEEP)
    # bc with a constant pruned activation is exact token by token: zero the pruned fc1 rows, bias = const
    p = plans[1]
    assert p.bias_comp and p.allocation == 'uniform'
    with torch.no_grad():
        model2 = tiny_moge()
        bb2 = HA.backbone_of(model2)
        for k, blk in enumerate(bb2.blocks):
            pr = torch.as_tensor(np.nonzero(~p.mlp_keep[k])[0])
            blk.mlp.fc1.weight[pr] = 0.0
            blk.mlp.fc1.bias[pr] = 0.7
        ref = ma.encode(model2, rgb(9), TOKENS)['features']
        st2 = HA.collect_mlp_stats(model2, [rgb(1)], TOKENS)
        with HA.swapped_blocks(bb2, HA.compressed_blocks(bb2, p, {'mlp_mean': st2['mlp_mean']})):
            got = ma.encode(model2, rgb(9), TOKENS)['features']
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-5)


def test_rgb_input_equals_teacher_eval_prepare_frame(tmp_path):
    rng = np.random.default_rng(3)
    for name, (h, w), area in (('big', (60, 80), 1200), ('small', (30, 40), 400_000)):
        np.savez(tmp_path / f'{name}.npz', rgb=rng.integers(0, 255, (h, w, 3), dtype=np.uint8),
                 depth=np.full((h, w), 2.0, np.float32), k=np.eye(3))
        x = HA.rgb_input(tmp_path / f'{name}.npz', area)
        r, gt, k = TE.load_frame(dict(id=name, npz=f'{name}.npz'), tmp_path)
        want = torch.from_numpy(TE.prepare_frame(r, gt, k, area)[0])[None]
        assert x.shape == want.shape and torch.equal(x, want)


# ------------------------------------------------------------------------------------------------------------------
# plan / eval / analyze (CLI flow on the tiny teacher)
# ------------------------------------------------------------------------------------------------------------------
def test_plan_flow_selection_and_records(planned):
    assert planned['rc'] == 0
    out = planned['plan']
    s = json.loads((out / 'summary.json').read_text())
    res = s['result']
    assert s['status'] == 'complete' and s['command'] == 'plan' and res['phase'] == 'harness-plan'
    assert res['labels_read'] is False and res['all_match'] and len(res['plans']) == 8
    exp = HA.expected_backbone(HA.count_params(HA.backbone_of(planned['model'])), dict(depth=DEPTH, neuron=2 * DIM + 1,
                                                                                         hidden=HIDDEN), KEEP)
    assert res['expected_backbone'] == exp and {r['measured_backbone'] for r in res['plans']} == {exp}
    assert all(r['fc2_bias_match'] and r['n_fid_images'] == 4 for r in res['plans'])
    best = min(res['plans'], key=lambda r: r['rel_mean'])
    assert res['selected'] == best['name']
    rows = P.read_csv(out / 'per_image.csv')
    assert len(rows) == 8 * 4 and {r['config'] for r in rows} == {r['name'] for r in res['plans']}
    for r in res['plans']:
        mine = [float(x['rel_mean']) for x in rows if x['config'] == r['name']]
        assert r['rel_mean'] == pytest.approx(np.mean(mine))
    frames = P.read_csv(out / 'frames.csv')
    assert {f['role'] for f in frames} == {'train'} and [f['use'] for f in frames].count('stats') == 4
    assert not ({f['id'] for f in frames if f['use'] == 'stats'} & {f['id'] for f in frames if f['use'] == 'fid'})
    plans, means, names = WP.read_plan_npz(out / 'plan.npz')            # readable by widthprune
    assert names == [r['name'] for r in res['plans']] and res['plan_npz']['sha256'] == T.sha256_file(out / 'plan.npz')
    with np.load(out / 'plan.npz') as z:
        assert z['fc2_bias'].shape == (8, DEPTH, DIM)
    assert res['teacher']['injected'] and res['teacher']['identity'].startswith('injected:')
    assert res['protocol_hash'] == HA.protocol_hash(res['protocol'])
    for f in ('config.json', 'command.txt', 'stdout.txt', 'stderr.txt', 'environment.json', 'progress.json',
              'fidelity.csv', 'plans.csv', 'block_keep.csv', 'stats_meta.json'):
        assert (out / f).exists(), f
    assert 'research_reset.vodepth.harness plan' in (out / 'command.txt').read_text()
    assert Path(json.loads((out / 'stats_meta.json').read_text())['path']).is_file()


def test_plan_never_touches_depth_labels(tmp_path, monkeypatch):
    manifest = write_cohort(tmp_path / 'cohort')
    probe = np.load(next((tmp_path / 'cohort').glob('*.npz')))
    cls = type(probe)
    probe.close()
    seen = []
    orig = cls.__getitem__

    def spy(self, key):
        seen.append(key)
        return orig(self, key)
    monkeypatch.setattr(cls, '__getitem__', spy)

    def boom(*a, **k):
        raise AssertionError('a label reader was called by plan')
    for mod, name in ((TE, 'load_frame'), (TE, 'prepare_frame'), (P, 'load_npz'), (P, 'patch_targets')):
        monkeypatch.setattr(mod, name, boom)
    argv = plan_argv(manifest, tmp_path / 'exp', '--criteria', 'act', '--allocations', 'uniform', '--bias-comp', 'on')
    assert run_cli(argv, {'vitl': tiny_moge()}) == 0
    s = json.loads((tmp_path / 'exp' / 'VOD-E900_hplan' / 'summary.json').read_text())
    assert s['status'] == 'complete' and s['result']['selected'] == 'Wact-uniform+bc'
    assert seen and set(seen) == {'rgb'}                                  # only the rgb array was ever read


def test_plan_refuses_non_train_roles_before_writing(tmp_path):
    manifest = write_cohort(tmp_path / 'cohort')
    with pytest.raises(SystemExit, match='refused'):
        run_cli(plan_argv(manifest, tmp_path / 'exp', '--roles', 'dev_select'), {'vitl': tiny_moge()})
    with pytest.raises(SystemExit, match='refused'):
        run_cli(plan_argv(manifest, tmp_path / 'exp', '--bucket-range', '0-85'), {'vitl': tiny_moge()})
    assert not (tmp_path / 'exp').exists()


def test_eval_and_analyze_end_to_end(planned, tmp_path):
    root = tmp_path / 'exp'
    vitb = tiny_moge(7)
    rc = run_cli(eval_argv(planned['manifest'], root, planned['plan'], '--tied', '--tied-rank', '3'),
                 {'vitl': planned['model'], 'vitb': vitb})
    out = root / 'VOD-E901_heval'
    s = json.loads((out / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    res = s['result']
    psel = json.loads((planned['plan'] / 'summary.json').read_text())['result']['selected']
    assert res['plan']['name'] == psel and res['counts']['fc2_bias_match']
    assert res['counts']['compressed_backbone'] == res['counts']['expected_backbone']
    labels = [r['label'] for r in res['rows']]
    assert labels == [f'vitl-W{KEEP}', 'vitl-F9r3w', 'vitl', 'vitb']
    assert res['tied']['compressed_backbone'] == res['tied']['predicted_backbone'] == T.spec_trunk_params(
        T.variant('F9', DEPTH, rank=3, mode='i3split', whiten=True), DIM, HIDDEN)
    for r in res['rows']:
        assert r['status'] == 'complete'
        with open(r['per_image']) as fh:
            rd = csv.DictReader(fh)
            assert rd.fieldnames == list(TE.FIELDS)
            rows = list(rd)
        assert {x['model'] for x in rows} == {r['label']} and {x['split'] for x in rows} == {'dev_select'}
        assert len(rows) == 3 * 8 and all(x['status'] == 'ok' for x in rows)
        assert json.loads((Path(r['per_image']).parent / 'harness_row.json').read_text())['label'] == r['label']
    # the restored teacher is the unpruned one: its control equals a W-free re-run on the same model
    for blk in HA.backbone_of(planned['model']).blocks:
        assert blk.mlp.fc1.out_features == HIDDEN and not blk._forward_hooks
    # analyze
    rc = run_cli(['analyze', '--eval', str(out), '--exp-id', 'VOD-E902', '--name', 'han', '--experiments-root',
                  str(root), '--draws', '50'])
    an = root / 'VOD-E902_han'
    a = json.loads((an / 'summary.json').read_text())
    assert rc == 0 and a['status'] == 'complete', a['result'].get('error')
    ar = a['result']
    assert ar['subjects'] == [f'vitl-W{KEEP}', 'vitl-F9r3w'] and ar['common_mask']['excluded_frames'] == 0
    assert set(ar['hypotheses']) == set(ar['subjects'])
    assert ar['hypotheses'][f'vitl-W{KEEP}']['registered'] is True             # H14 is registered for W only
    assert ar['hypotheses']['vitl-F9r3w']['registered'] is False
    assert 'lead S0' not in ar['hypotheses']['vitl-F9r3w']['H14b']['use']
    for h in ar['hypotheses'].values():
        assert h['H14a']['verdict'] in ('supported', 'refuted', 'inconclusive')
        assert h['H14b']['verdict'] in ('supported', 'W_worse_than_B', 'inconclusive')
        assert h['H14c']['verdict'] in ('supported', 'refuted')
    # pooled point = family mean of log(M_W / M_L) over the analysis' own per-image rows (common mask)
    rows = list(csv.DictReader((an / 'per_image.csv').open()))
    want = []
    for fam in FAMS:
        m = {lab: np.mean([float(x['raw_absrel']) for x in rows if x['model'] == lab and x['mode'] == 'U'
                           and x['family'] == fam and x['status'] == 'ok']) for lab in (f'vitl-W{KEEP}', 'vitl')}
        want.append(math.log(m[f'vitl-W{KEEP}'] / m['vitl']))
    got = [c for c in ar['comparisons'] if c['subject'] == f'vitl-W{KEEP}' and c['ref'] == 'vitl' and c['mode'] == 'U'
           and c['metric'] == 'raw_absrel'][0]
    assert got['point'] == pytest.approx(np.mean(want), rel=1e-9, abs=1e-12) and got['lb95'] <= got['ub95']
    assert (an / 'comparisons.csv').exists() and (an / 'report.txt').exists() and (an / 'family_table.csv').exists()
    # --subjects W: only W and the references are read (the tied row shapes neither the common mask nor the tables)
    rc = run_cli(['analyze', '--eval', str(out), '--subjects', f'vitl-W{KEEP}', '--exp-id', 'VOD-E903', '--name', 'han',
                  '--experiments-root', str(root), '--draws', '50'])
    a2 = json.loads((root / 'VOD-E903_han' / 'summary.json').read_text())['result']
    assert rc == 0 and {r['model'] for r in a2['runs']} == {f'vitl-W{KEEP}', 'vitl', 'vitb'}
    assert list(a2['hypotheses']) == [f'vitl-W{KEEP}'] and a2['hypotheses'][f'vitl-W{KEEP}']['registered'] is True
    rows2 = list(csv.DictReader((root / 'VOD-E903_han' / 'per_image.csv').open()))
    assert {x['model'] for x in rows2} == {f'vitl-W{KEEP}', 'vitl', 'vitb'}


def test_eval_parameter_count_assertion_and_foreign_plan_refusal(planned, tmp_path):
    import shutil
    bad = tmp_path / 'badplan'
    shutil.copytree(planned['plan'], bad)
    s = json.loads((bad / 'summary.json').read_text())
    s['result']['keep'] = KEEP - 1                    # the recorded size no longer matches the masks
    (bad / 'summary.json').write_text(json.dumps(s))
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'e1', bad, '--no-controls'), {'vitl': planned['model']})
    r = json.loads((tmp_path / 'e1' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 1 and r['status'] == 'failed' and 'backbone params' in r['result']['error']
    assert all(b.mlp.fc1.out_features == HIDDEN for b in HA.backbone_of(planned['model']).blocks)   # restored
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'e2', planned['plan'], '--no-controls'),
                 {'vitl': tiny_moge(11)})                                  # another teacher
    r = json.loads((tmp_path / 'e2' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 1 and 'plan teacher' in r['result']['error']
    s = json.loads((planned['plan'] / 'summary.json').read_text())
    wp = tmp_path / 'wplan'
    shutil.copytree(planned['plan'], wp)
    s['result']['phase'] = 'width-plan'               # a widthprune DINOv2 plan
    (wp / 'summary.json').write_text(json.dumps(s))
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'e3', wp, '--no-controls'), {'vitl': planned['model']})
    r = json.loads((tmp_path / 'e3' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 1 and 'not a harness plan' in r['result']['error']


# ------------------------------------------------------------------------------------------------------------------
# analyze arithmetic on synthetic per-image rows
# ------------------------------------------------------------------------------------------------------------------
def _two_point(b, a, n_side=16):
    gt = np.full((n_side, n_side), 3.0)
    e = np.where(np.arange(gt.size).reshape(gt.shape) % 2 == 0, -a, a)
    return gt * np.exp(b + e), gt


def _write_rows(folder: Path, label: str, b_of, a=0.05, groups=3, per_group=2):
    """per_image.csv, dumps, config.json of one row; b_of(family, mode) -> log bias of the prediction."""
    folder.mkdir(parents=True, exist_ok=True)
    dump_dir = folder / 'dumps'
    dump_dir.mkdir(exist_ok=True)
    with (folder / 'per_image.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, TE.FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for fam in FAMS:
            for g in range(groups):
                grp = _grp(fam, 'dev_select', f'g{g}')
                for j in range(per_group):
                    fid = f'{fam}-{g}-{j}'
                    dump = {}
                    for mode in TE.MODES:
                        pred, gt = _two_point(b_of(fam, mode), a)
                        row, _ = TE.score_depth(pred, np.isfinite(pred), gt)
                        w.writerow(dict(row, id=fid, family=fam, group=grp, split='dev_select',
                                        bucket=group_bucket(fam, grp, 'vod1'), model=label, tokens=1200, mode=mode,
                                        kc_factor=1.0 if mode == 'Kc' else float('nan')))
                        dump[mode] = np.log(pred / gt).ravel()
                    TE.write_dump(dump_dir / f'{fid}.npz', dump, gt, 'float32')
    (folder / 'config.json').write_text(json.dumps(dict(dump_dir=str(dump_dir), decode_grid='image', max_area=400000,
                                                        min_pixels=50, grid_mismatch='error', device='cpu')))
    return folder / 'per_image.csv'


def _m(b, a=0.05):
    return (abs(math.exp(b - a) - 1) + abs(math.exp(b + a) - 1)) / 2


@pytest.mark.parametrize('case', ['A', 'B'])
def test_analyze_arithmetic_and_hypotheses_on_synthetic_rows(tmp_path, case):
    bw = {'A': {'FamA': 0.01, 'FamB': 0.03}, 'B': {'FamA': 0.07, 'FamB': 0.07}}[case]
    bb_ = {'A': 0.15, 'B': 0.07}[case]
    W = 'vitl-W2401'

    def b_w(fam, mode):
        return 0.0 if (case == 'B' and mode == 'K') else bw[fam]
    runs = [_write_rows(tmp_path / 'W', W, b_w), _write_rows(tmp_path / 'L', 'vitl', lambda f, m: 0.0),
            _write_rows(tmp_path / 'B', 'vitb', lambda f, m: bb_)]
    argv = ['analyze', '--runs', *map(str, runs), '--subjects', W, '--out', str(tmp_path / 'an'), '--draws', '200']
    assert run_cli(argv) == 0
    res = json.loads((tmp_path / 'an' / 'summary.json').read_text())['result']
    comp = {(c['subject'], c['ref'], c['mode'], c['metric']): c for c in res['comparisons']}
    # family mean of log(M_W / M_L): for |b| < a, M(b) = e^b sinh(a), so log M_W/M_L = b_W exactly
    want_l = np.mean([math.log(_m(bw[f]) / _m(0.0)) for f in FAMS])
    want_b = np.mean([math.log(_m(bw[f]) / _m(bb_)) for f in FAMS])
    if case == 'A':
        assert want_l == pytest.approx(0.02, abs=1e-12)
    for mode in ('U', 'Kc'):
        assert comp[(W, 'vitl', mode, 'raw_absrel')]['point'] == pytest.approx(want_l, abs=1e-6)
        assert comp[(W, 'vitb', mode, 'raw_absrel')]['point'] == pytest.approx(want_b, abs=1e-6)
    c = comp[(W, 'vitl', 'U', 'raw_absrel')]
    assert c['lb95'] == pytest.approx(c['point'], abs=1e-9) and c['ub95'] == pytest.approx(c['point'], abs=1e-9)
    # delta1 and |s_i| differences
    assert comp[(W, 'vitl', 'U', 'delta1')]['point'] == pytest.approx(0.0, abs=1e-12)     # every ratio within 1.25
    s_w = np.mean([abs(TE.ratio_metrics(np.sort((_two_point(bw[f], 0.05)[0] / 3.0).ravel()))['s_i']) for f in FAMS])
    s_l = abs(TE.ratio_metrics(np.sort((_two_point(0.0, 0.05)[0] / 3.0).ravel()))['s_i'])
    assert comp[(W, 'vitl', 'U', 'abs_s_i')]['point'] == pytest.approx(s_w - s_l, abs=1e-6)
    h = res['hypotheses'][W]
    if case == 'A':
        assert h['H14a']['verdict'] == 'supported' and h['H14b']['verdict'] == 'supported'
        assert h['H14c']['verdict'] == 'supported' and 'lead S0 trunk route' in h['H14b']['use']
    else:
        assert want_l > HA.H14A_MAX_LOG and want_b == 0.0
        assert h['H14a']['verdict'] == 'refuted' and h['H14b']['verdict'] == 'inconclusive'
        assert h['H14c']['K']['h14a'] == 'supported' and h['H14c']['verdict'] == 'refuted'
    assert res['settings']['seed'] == TE.SEED and res['settings']['mask'] == 'common'
    assert res['common_mask']['excluded_frames'] == 0


def test_verdict_rules():
    th = HA.H14A_MAX_LOG
    assert HA.verdict_h14a(dict(status='ok', point=0.0, lb95=-0.01, ub95=th)) == 'supported'
    assert HA.verdict_h14a(dict(status='ok', point=0.1, lb95=th + 1e-9, ub95=0.2)) == 'refuted'
    assert HA.verdict_h14a(dict(status='ok', point=0.04, lb95=0.0, ub95=0.06)) == 'inconclusive'
    assert HA.verdict_h14a(dict(status='ok', point=0.04)) == 'not_estimable'
    assert HA.verdict_h14b(dict(status='ok', point=-0.1, lb95=-0.2, ub95=-1e-9)) == 'supported'
    assert HA.verdict_h14b(dict(status='ok', point=0.1, lb95=1e-9, ub95=0.2)) == 'W_worse_than_B'
    assert HA.verdict_h14b(dict(status='ok', point=0.0, lb95=-0.1, ub95=0.1)) == 'inconclusive'
    assert HA.verdict_h14b(dict(status='missing data')) == 'not_estimable'


# ------------------------------------------------------------------------------------------------------------------
# Review (track HAR): row identity, guards, interrupts, memory release, registration labels
# ------------------------------------------------------------------------------------------------------------------
VOLATILE = {'model', 'forward_s', 'readout_s', 'mps_current_peak', 'mps_driver_peak', 'rss_max'}


def _rows_by_key(path):
    with open(path) as fh:
        return {(r['id'], r['mode']): r for r in csv.DictReader(fh)}


def _te_direct(manifest, out, model, *extra):
    """teacher_eval.run on `model` with the harness rows' settings (the reference the rows must reproduce)."""
    a = ['run', '--model', 'vitl', '--tokens', str(TOKENS), '--frames', str(manifest), '--splits', 'dev_select',
         '--out', str(out), '--device', 'cpu', '--bench-repeats', '0', '--memlog', 'off', '--warmup', '0',
         '--dump-dir', str(out.parent / f'dumps_{out.name}'), *extra]
    ns = TE.parser().parse_args(a)
    ns.argv = ['test', *a]
    assert TE.run(ns, teacher=TE.MoGeTeacher(model)) == 0
    return out / 'per_image.csv', Path(ns.dump_dir)


def _dumps_equal(d1: Path, d2: Path) -> bool:
    names = sorted(p.name for p in d1.glob('*.npz'))
    assert names and names == sorted(p.name for p in d2.glob('*.npz'))
    for n in names:
        with np.load(d1 / n) as a, np.load(d2 / n) as b:
            if set(a.files) != set(b.files) or not all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f')
                                                       for k in a.files):
                return False
    return True


def _fixed_memory(monkeypatch, swap=100.0, free_te=50, free_harness=50):
    """Deterministic macOS memory readings (swap MiB, free %) for teacher_eval's and the harness's guards."""
    monkeypatch.setattr(TE, 'mac_memory', lambda: (swap, free_te))
    monkeypatch.setattr(P, 'mac_memory', lambda: (swap, free_harness))


def test_keep_all_rows_equal_teacher_eval_bitwise_and_compressed_row_differs(planned, tmp_path, monkeypatch):
    """No silent no-op: (a) a keep-all plan whose blocks are physically re-sliced copies gives a W row identical,
    field by field and dump by dump, to teacher_eval.run on a fresh unpruned teacher, and so does the vitl control;
    (b) the registered keep-80 W row differs from it."""
    root = tmp_path / 'exp'
    argv = plan_argv(planned['manifest'], root, '--keep', str(HIDDEN), '--criteria', 'act', '--allocations',
                     'uniform', '--bias-comp', 'on')
    assert run_cli(argv, {'vitl': planned['model']}) == 0
    pdir = root / 'VOD-E900_hplan'
    assert json.loads((pdir / 'summary.json').read_text())['result']['expected_backbone'] == \
        HA.count_params(HA.backbone_of(planned['model']))
    copies = []

    def forced(bb, plan, means):          # every block re-sliced (fc1 rows / fc2 columns copied, +bc bias recomputed)
        out = [WP.pruned_block(b, plan.mlp_keep[k], plan.head_keep[k], means['mlp_mean'][k], None, plan.bias_comp)
               for k, b in enumerate(bb.blocks)]
        copies.append(all(n is not o and n.mlp.fc1 is not o.mlp.fc1 for n, o in zip(out, bb.blocks)))
        return out
    monkeypatch.setattr(HA, 'compressed_blocks', forced)
    rc = run_cli(eval_argv(planned['manifest'], root, pdir), {'vitl': planned['model'], 'vitb': tiny_moge(7)})
    out = root / 'VOD-E901_heval'
    assert rc == 0 and json.loads((out / 'summary.json').read_text())['status'] == 'complete' and copies == [True]
    ref_csv, ref_dumps = _te_direct(planned['manifest'], tmp_path / 'te_ref', tiny_moge(0))
    ref = _rows_by_key(ref_csv)
    assert len(ref) == 3 * 8 and all(r['status'] == 'ok' for r in ref.values())
    for row, label in ((f'vitl-W{HIDDEN}_dev', f'vitl-W{HIDDEN}'), (f'L{TOKENS}_dev', 'vitl')):
        got = _rows_by_key(out / row / 'per_image.csv')
        assert set(got) == set(ref)
        for k in ref:
            assert got[k]['model'] == label
            assert {f: got[k][f] for f in TE.FIELDS if f not in VOLATILE} == \
                   {f: ref[k][f] for f in TE.FIELDS if f not in VOLATILE}, (row, k)
        assert _dumps_equal(root / 'dumps' / f'VOD-E901_heval__{row}', ref_dumps)
    # (b) the compressed (keep 80) W row is not the teacher
    monkeypatch.undo()
    monkeypatch.setattr(HA, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'USE_ASSETS', False)
    root2 = tmp_path / 'exp2'
    rc = run_cli(eval_argv(planned['manifest'], root2, planned['plan'], '--no-controls'), {'vitl': planned['model']})
    assert rc == 0
    got = _rows_by_key(root2 / 'VOD-E901_heval' / f'vitl-W{KEEP}_dev' / 'per_image.csv')
    assert set(got) == set(ref)
    assert sum(got[k]['raw_absrel'] != ref[k]['raw_absrel'] for k in ref) >= len(ref) // 2
    assert not _dumps_equal(root / 'dumps' / f'VOD-E901_heval__vitl-W{HIDDEN}_dev',
                            root2 / 'dumps' / f'VOD-E901_heval__vitl-W{KEEP}_dev')


@pytest.mark.parametrize('opt,val,field,want', [('--min-free-pct', '-1', 'min_free_pct', -1),
                                                ('--min-free-pct', '20', 'min_free_pct', 20),
                                                ('--max-swap-growth-mib', '-1', 'max_swap_growth_mib', None)])
def test_eval_guard_options_reach_teacher_eval(planned, tmp_path, monkeypatch, opt, val, field, want):
    """Review fix: an explicit --min-free-pct (type float) was passed to teacher_eval as '20.0', which its int parser
    rejects (SystemExit before any row); a negative ('<0 = off', as p1) --max-swap-growth-mib disabled the harness
    guard but made every teacher_eval row stop at its first guard check (swap growth 0 > -1). teacher_eval records the
    'off' swap limit (inf) as null."""
    _fixed_memory(monkeypatch)
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan'], '--no-controls', '--limit', '2',
                           opt, val), {'vitl': planned['model']})
    out = tmp_path / 'exp' / 'VOD-E901_heval'
    s = json.loads((out / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error') or s['result'].get('not_run')
    cfg = json.loads((out / f'vitl-W{KEEP}_dev' / 'config.json').read_text())
    assert cfg[field] == want


def test_row_memory_stop_aborts_the_harness(planned, tmp_path, monkeypatch):
    """Review fix: a teacher_eval row stopped by its memory guard ('stopped_memory') must abort the harness (status
    aborted, exit 3) instead of loading the next teacher for the following rows."""
    _fixed_memory(monkeypatch, free_te=5)                   # teacher_eval sees 5% free (< 20%); the harness 50%
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan']),
                 {'vitl': planned['model'], 'vitb': tiny_moge(7)})
    out = tmp_path / 'exp' / 'VOD-E901_heval'
    s = json.loads((out / 'summary.json').read_text())
    assert rc == 3 and s['status'] == 'aborted' and 'stopped_memory' in s['result']['error']
    assert json.loads((out / f'vitl-W{KEEP}_dev' / 'summary.json').read_text())['status'] == 'stopped_memory'
    assert not (out / f'L{TOKENS}_dev').exists() and not (out / f'B{TOKENS}_dev').exists()
    assert all(b.mlp.fc1.out_features == HIDDEN for b in HA.backbone_of(planned['model']).blocks)   # restored


def test_row_interrupt_stops_the_harness(planned, tmp_path, monkeypatch):
    """Review fix: teacher_eval.run catches KeyboardInterrupt (SIGINT, or SIGTERM via the handler) and RETURNS 130;
    the harness recorded the row as 'interrupted' and went on to load and run the next rows."""
    _fixed_memory(monkeypatch)

    def boom(self, *a, **k):
        raise KeyboardInterrupt('test')
    monkeypatch.setattr(TE.MoGeTeacher, '__call__', boom)
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan']),
                 {'vitl': planned['model'], 'vitb': tiny_moge(7)})
    out = tmp_path / 'exp' / 'VOD-E901_heval'
    s = json.loads((out / 'summary.json').read_text())
    assert rc == 130 and s['status'] == 'interrupted'
    assert json.loads((out / f'vitl-W{KEEP}_dev' / 'summary.json').read_text())['status'] == 'interrupted'
    assert not (out / f'L{TOKENS}_dev').exists() and not (out / f'B{TOKENS}_dev').exists()
    assert all(b.mlp.fc1.out_features == HIDDEN for b in HA.backbone_of(planned['model']).blocks)   # restored


def test_main_turns_sigterm_into_an_interrupt(monkeypatch):
    """Review fix: teacher_eval.main maps SIGTERM to KeyboardInterrupt so partial results and summary.json are written;
    the harness (which calls teacher_eval.run, not main) must do the same, and restore the previous handler."""
    import signal
    seen = {}

    def fake_execute(args, argv, models=None):
        seen['handler'] = signal.getsignal(signal.SIGTERM)
        return 0
    monkeypatch.setattr(HA, 'execute', fake_execute)
    before = signal.getsignal(signal.SIGTERM)
    assert HA.main(1, 'harness', 'analyze', '--runs', 'x.csv', '--subjects', 'W', '--out', 'unused') == 0
    assert callable(seen['handler']) and seen['handler'] is not before
    with pytest.raises(KeyboardInterrupt):
        seen['handler'](signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) is before


def test_subject_backbone_released_before_controls(planned, tmp_path, monkeypatch):
    """Review fix: run_eval kept a reference to the subject teacher's backbone (`bb`) while the vitl and vitb controls
    were loaded and run: about 1.2 GB of ViT-L weights stayed on MPS and the controls' memory was not E003's."""
    import gc
    import weakref
    refs, alive = {}, []

    def fake_load(key, weights, sha, device):          # the production path (not an injected model)
        m = tiny_moge(0)
        refs['bb'] = weakref.ref(HA.backbone_of(m))
        return m, HA.injected_record(m)
    real = HA.run_row

    def fake_row(run, args, row, teacher, argv):
        if row['role'] == 'control':
            gc.collect()
            alive.append((row['label'], refs['bb']() is not None))
            return dict(row, status='complete', per_image=None)
        return real(run, args, row, teacher, argv)
    monkeypatch.setattr(HA, 'load_teacher', fake_load)
    monkeypatch.setattr(HA, 'run_row', fake_row)
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan'], '--limit', '2'), {})
    assert rc == 0 and alive == [('vitl', False), ('vitb', False)]


def test_resume_refuses_a_row_built_from_another_compressor(planned, tmp_path, monkeypatch):
    """Review fix: --resume of a partially written row must refuse when the row's compressor identity (plan sha256 /
    digest, tied statistics digest, teacher) differs from the one its existing frames were scored with; teacher_eval's
    own resume check sees only the label and the protocol."""
    _fixed_memory(monkeypatch)
    root = tmp_path / 'exp'
    argv = eval_argv(planned['manifest'], root, planned['plan'], '--no-controls', '--limit', '2')
    assert run_cli(argv, {'vitl': planned['model']}) == 0
    out = root / 'VOD-E901_heval'
    row = out / f'vitl-W{KEEP}_dev'
    s = json.loads((row / 'summary.json').read_text())
    s['status'] = 'truncated_time'                           # the row is resumed, not skipped
    (row / 'summary.json').write_text(json.dumps(s))
    assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 0        # same compressor: resumes
    assert json.loads((out / 'summary.json').read_text())['status'] == 'complete'
    rec = json.loads((row / 'harness_row.json').read_text())
    assert rec['identity']['plan_sha256'] == rec['plan']['sha256']
    # the row's swapped-in backbone is not the (restored) teacher's: the compressor was really applied
    assert rec['identity']['backbone_sha256'] != HA.backbone_digest(HA.backbone_of(planned['model']))
    rec['identity']['plan_sha256'] = '0' * 64                # the earlier frames came from another plan
    (row / 'harness_row.json').write_text(json.dumps(rec))
    s['status'] = 'truncated_time'
    (row / 'summary.json').write_text(json.dumps(s))
    assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 1
    refused = list(out.glob('summary.refused*.json'))
    assert refused and json.loads(refused[0].read_text())['status'] == 'resume_refused'
    assert 'identity' in json.loads(refused[0].read_text())['result']['error']


def test_eval_registration_label(planned, tmp_path, monkeypatch):
    """Review fix: an eval of a plan other than the selected one (or of an incomplete plan run) is a deviation from
    Amendment 11 (selection by held-out train rel_mean) and must not be labelled registered."""
    monkeypatch.setattr(HA, 'TOKENS', TOKENS)               # the tiny protocol stands in for 1200 tokens
    _fixed_memory(monkeypatch)
    names = [r['name'] for r in json.loads((planned['plan'] / 'summary.json').read_text())['result']['plans']]
    sel = json.loads((planned['plan'] / 'summary.json').read_text())['result']['selected']
    other = next(n for n in names if n != sel)
    for sub, extra, want in (('a', (), True), ('b', ('--plan-name', other), False)):
        rc = run_cli(eval_argv(planned['manifest'], tmp_path / sub, planned['plan'], '--no-controls', *extra),
                     {'vitl': planned['model']})
        res = json.loads((tmp_path / sub / 'VOD-E901_heval' / 'summary.json').read_text())['result']
        assert rc == 0 and res['registered'] is want, (sub, res.get('deviations'))


def test_analyze_registration_and_tied_subject_labels(tmp_path):
    """Review fixes: (1) rows scored with --limit (smoke) made an analysis labelled registered; (2) the H14 hypotheses
    and their registered uses ('width is the lead S0 trunk route') were also issued for the optional tied subject."""
    W, Tl = 'vitl-W2401', 'vitl-F9r101w'
    runs = [_write_rows(tmp_path / 'W', W, lambda f, m: 0.01), _write_rows(tmp_path / 'T', Tl, lambda f, m: 0.01),
            _write_rows(tmp_path / 'L', 'vitl', lambda f, m: 0.0),
            _write_rows(tmp_path / 'B', 'vitb', lambda f, m: 0.15)]
    base = ['analyze', '--runs', *map(str, runs), '--subjects', f'{W},{Tl}', '--w-subjects', W, '--draws', '10000']
    assert run_cli(base + ['--out', str(tmp_path / 'a1')]) == 0
    r1 = json.loads((tmp_path / 'a1' / 'summary.json').read_text())['result']
    assert r1['settings']['registered'] is True
    hw, ht = r1['hypotheses'][W], r1['hypotheses'][Tl]
    assert hw['registered'] is True and hw['H14b']['verdict'] == 'supported' and 'lead S0' in hw['H14b']['use']
    assert ht['registered'] is False and ht['H14b']['verdict'] == 'supported' and 'lead S0' not in ht['H14b']['use']
    cfg = json.loads((tmp_path / 'W' / 'config.json').read_text())
    (tmp_path / 'W' / 'config.json').write_text(json.dumps(dict(cfg, limit=2)))     # a smoke row
    assert run_cli(base + ['--out', str(tmp_path / 'a2')]) == 0
    r2 = json.loads((tmp_path / 'a2' / 'summary.json').read_text())['result']
    assert r2['settings']['registered'] is False and r2['settings']['row_deviations']


def test_plan_resume_after_deadline_completes_with_the_fresh_run_numbers(planned, tmp_path):
    """--max-minutes stops the plan before any fidelity row (status partial, no selection); --resume reloads the saved
    statistics (sha256 checked), keeps plan.npz and finishes with exactly the uninterrupted run's rows."""
    root = tmp_path / 'exp'
    argv = plan_argv(planned['manifest'], root)
    assert run_cli(argv + ['--max-minutes', '1e-6'], {'vitl': planned['model']}) == 0
    out = root / 'VOD-E900_hplan'
    s = json.loads((out / 'summary.json').read_text())
    assert s['status'] == 'partial' and s['result']['selected'] is None and not P.read_csv(out / 'per_image.csv')
    sha = T.sha256_file(out / 'plan.npz')
    assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 0
    s = json.loads((out / 'summary.json').read_text())
    ref = json.loads((planned['plan'] / 'summary.json').read_text())['result']
    assert s['status'] == 'complete' and s['result']['stats']['reloaded'] is True
    assert s['result']['plan_npz']['rewritten'] is False and T.sha256_file(out / 'plan.npz') == sha
    assert s['result']['selected'] == ref['selected']
    assert [(r['name'], r['rel_mean']) for r in s['result']['plans']] == [(r['name'], r['rel_mean'])
                                                                         for r in ref['plans']]


def test_paired_diff_bootstrap_equals_direct_group_resampling():
    """paired_diff (delta1 and |s_i|) against a per-draw re-implementation: groups drawn with replacement within the
    family, frame-weighted means of both rows on the drawn frames, difference; LB/UB = 5th/95th percentiles."""
    rng = np.random.default_rng(4)
    groups = ['g0', 'g0', 'g1', 'g2', 'g2', 'g2', 'g3']
    xa, xb = rng.normal(0.1, 0.3, len(groups)), rng.normal(0.0, 0.3, len(groups))

    class Stub:
        weighting = 'frame'

        def __init__(self):
            self.d = {k: {f'f{i}': dict(group=g, family='F', s_i=v[i]) for i, g in enumerate(groups)}
                      for k, v in (('a', xa), ('b', xb))}

        def _paired(self, kms, fam):
            return sorted(self.d['a'])

        def ok(self, key, mode):
            return self.d[key]
    for absolute in (False, True):
        res, boot = HA.paired_diff(Stub(), ('a', 'U'), ('b', 'U'), 'F', 's_i', 2000, 7, absolute)
        f = np.abs if absolute else (lambda v: v)
        ids = sorted(Stub().d['a'])
        va = f(np.array([Stub().d['a'][i]['s_i'] for i in ids]))
        vb = f(np.array([Stub().d['b'][i]['s_i'] for i in ids]))
        g = [Stub().d['a'][i]['group'] for i in ids]
        assert res['diff']['point'] == pytest.approx(va.mean() - vb.mean(), abs=1e-15)
        uniq = sorted(set(g))
        r = TE.stable_seed(7, f"diff|{('a', 'U')}|{('b', 'U')}|F|s_i|{int(absolute)}")
        picks = r.integers(len(uniq), size=(2000, len(uniq)))
        want = []
        for row in picks:
            cnt = np.bincount(row, minlength=len(uniq))[[uniq.index(x) for x in g]].astype(float)
            want.append((cnt @ va - cnt @ vb) / cnt.sum())
        np.testing.assert_allclose(boot, want, rtol=1e-12, atol=1e-15)
        assert res['diff']['lb95'] == pytest.approx(np.quantile(want, 0.05))
        assert res['diff']['ub95'] == pytest.approx(np.quantile(want, 0.95))


# ------------------------------------------------------------------------------------------------------------------
# VOD-E016 (Amendment 13): closed-form tap re-alignment (TRA)
# ------------------------------------------------------------------------------------------------------------------
def _moments(s, t, chunks=3):
    s, t = torch.as_tensor(s), torch.as_tensor(t)
    m = HA.Moments(s.shape[1], t.shape[1])
    for a, b in zip(torch.chunk(s, chunks), torch.chunk(t, chunks)):
        m.add(a, b)
    return m


def test_tra_fit_recovers_an_invertible_affine_map_and_sse_from_moments_is_exact():
    rng = np.random.default_rng(0)
    n, d = 400, 6
    t = rng.normal(size=(n, d)) * np.linspace(0.5, 3.0, d) + 1.5
    M = rng.normal(size=(d, d)) + 3 * np.eye(d)
    v = rng.normal(size=d)
    s = t @ M.T + v                                         # s = M t + v  ->  t = M^-1 s - M^-1 v
    m = _moments(s, t)
    assert m.n == n
    np.testing.assert_allclose(m.ss, s.T @ s, rtol=1e-12)
    np.testing.assert_allclose(m.ts, t.T @ s, rtol=1e-12)
    a, c, lam = HA.tra_fit(m, 1e-12)                       # lam -> 0
    Mi = np.linalg.inv(M)
    np.testing.assert_allclose(a, Mi, atol=1e-8)
    np.testing.assert_allclose(c, -Mi @ v, atol=1e-8)
    assert HA.tra_sse(m, a, c) / m.tt < 1e-14
    # the registered grid's smallest ratio is close, not exact (ridge toward 0 shrinks A)
    a4, c4, lam4 = HA.tra_fit(m, 1e-4)
    assert lam4 == pytest.approx(1e-4 * np.trace(np.cov(s.T, bias=True) * n) / d, rel=1e-9)
    assert 0 < HA.tra_sse(m, a4, c4) / m.tt < 1e-4
    # SSE from the moments equals the direct sum for arbitrary (A, c); identity SSE = sum ||t - s||^2
    A, C = rng.normal(size=(d, d)), rng.normal(size=d)
    direct = float(((t - (s @ A.T + C)) ** 2).sum())
    assert HA.tra_sse(m, A, C) == pytest.approx(direct, rel=1e-10)
    assert HA.tra_sse_identity(m) == pytest.approx(float(((t - s) ** 2).sum()), rel=1e-10)
    # the docstring's worked example: d = 1, s = t = (1, 3), prior zero -> A = 1/(1+r), c = 2r/(1+r)
    w = _moments(np.array([[1.0], [3.0]]), np.array([[1.0], [3.0]]), chunks=1)
    a1, c1, l1 = HA.tra_fit(w, 0.5)
    assert l1 == pytest.approx(1.0) and a1[0, 0] == pytest.approx(1 / 1.5) and c1[0] == pytest.approx(1 / 1.5)


def test_tra_identity_when_subject_equals_teacher():
    rng = np.random.default_rng(1)
    x = torch.as_tensor(rng.normal(size=(300, 5)) * [1, 2, 3, 4, 5] + 2.0)
    m_same, m_copy = HA.Moments(5, 5), HA.Moments(5, 5)
    m_same.add(x, x)                                        # the control path (one pass, s is t)
    m_copy.add(x, x.clone())
    np.testing.assert_array_equal(m_same.ss, m_same.ts)
    np.testing.assert_allclose(m_same.ts, m_copy.ts, rtol=1e-14)
    assert HA.tra_sse_identity(m_same) == pytest.approx(0.0, abs=1e-9)
    a, c, _ = HA.tra_fit(m_same, 1e-12)
    np.testing.assert_allclose(a, np.eye(5), atol=1e-9)
    np.testing.assert_allclose(c, 0.0, atol=1e-8)
    for r in HA.TRA_RATIOS:                                 # identity prior: A = I exactly for any ridge
        a, c, _ = HA.tra_fit(m_same, r, 'identity')
        np.testing.assert_allclose(a, np.eye(5), atol=1e-12)
        np.testing.assert_allclose(c, 0.0, atol=1e-10)
    maps, recs = HA.tra_select({'tap0': m_same}, {'tap0': m_same}, HA.TRA_RATIOS)
    assert recs[0]['ratio'] == 1e-4 and recs[0]['heldout_rel_before'] == pytest.approx(0.0, abs=1e-12)
    assert recs[0]['heldout_rel_after'] < 1e-6


def test_tra_selection_uses_only_the_selection_moments():
    """The ratio is chosen by the tap SSE on the disjoint selection (fidelity) moments, never in sample: with few noisy
    statistics tokens the in-sample SSE always prefers the smallest ridge, the held-out SSE a larger one."""
    rng = np.random.default_rng(3)
    d = 8
    B = rng.normal(size=(d, d))
    s_fit = rng.normal(size=(12, d))
    t_fit = s_fit @ B.T + 3.0 * rng.normal(size=(12, d))
    s_sel = rng.normal(size=(500, d))
    t_sel = s_sel @ B.T + 3.0 * rng.normal(size=(500, d))
    fit, sel = {'tap0': _moments(s_fit, t_fit)}, {'tap0': _moments(s_sel, t_sel)}
    _, recs = HA.tra_select(fit, sel, HA.TRA_RATIOS)
    held = {}
    for r in HA.TRA_RATIOS:
        a, c, _ = HA.tra_fit(fit['tap0'], r)
        held[r] = float(((t_sel - (s_sel @ a.T + c)) ** 2).sum())
    assert recs[0]['ratio'] == min(HA.TRA_RATIOS, key=lambda r: held[r]) != HA.TRA_RATIOS[0]
    _, in_sample = HA.tra_select(fit, fit, HA.TRA_RATIOS)  # selecting on the statistics frames would differ
    assert in_sample[0]['ratio'] == HA.TRA_RATIOS[0] != recs[0]['ratio']
    assert recs[0]['heldout_rel_by_ratio'][f'{recs[0]["ratio"]:g}'] == pytest.approx(
        held[recs[0]['ratio']] / float((t_sel ** 2).sum()), rel=1e-9)


def _random_maps(model, seed=0, scale=0.1):
    g = np.random.default_rng(seed)
    tapped, _, _ = HA.tra_targets(model)
    return {k: (np.eye(DIM) + scale * g.normal(size=(DIM, DIM)), scale * g.normal(size=DIM))
            for k in [f'tap{l}' for l in tapped] + ['cls']}


def test_tra_fold_equals_the_explicit_affine_wrapper_and_is_restored():
    model = tiny_moge(2)
    maps = _random_maps(model)
    x = rgb(4)
    state0 = {k: v.clone() for k, v in model.state_dict().items()}
    n0 = HA.count_params(model)
    with torch.no_grad():
        enc = ma.encode_layers(model, x, TOKENS)
        feats = []
        for proj, l in zip(model.encoder.output_projections, enc['tapped']):
            a, c = (torch.as_tensor(v, dtype=torch.float32) for v in maps[f'tap{l}'])
            u = torch.einsum('ij,bjhw->bihw', a, enc['layers'][l]) + c[None, :, None, None]
            feats.append(proj(u))
        a, c = (torch.as_tensor(v, dtype=torch.float32) for v in maps['cls'])
        want = ma.decode(model, enc, features=torch.stack(feats, 1).sum(1), cls=enc['cls'] @ a.T + c)
        with HA.tra_folded(model, maps):
            assert HA.count_params(model) == n0
            assert not torch.equal(model.encoder.output_projections[0].weight,
                                   state0['encoder.output_projections.0.weight'])
            got_enc = ma.encode(model, x, TOKENS)
            got = ma.decode(model, got_enc)
        assert torch.allclose(got_enc['features'], torch.stack(feats, 1).sum(1), rtol=1e-4, atol=1e-5)
        assert torch.allclose(got['points'], want['points'], rtol=1e-4, atol=1e-5)
        assert torch.allclose(got['log_scale'], want['log_scale'], rtol=1e-4, atol=1e-5)
        assert not torch.allclose(got['log_scale'], ma.decode(model, ma.encode(model, x, TOKENS))['log_scale'])
    assert HA.count_params(model) == n0
    assert all(torch.equal(v, state0[k]) for k, v in model.state_dict().items())       # bit-exact restore
    with pytest.raises(ValueError, match='unknown taps'):
        with HA.tra_folded(model, {'tap99': maps['cls']}):
            pass


def test_tra_refuses_consumers_that_cannot_be_folded_exactly():
    m1 = tiny_moge()
    m1.encoder.output_projections[1] = torch.nn.Conv2d(DIM, DIM, 3, padding=1)
    with pytest.raises(ValueError, match='TRA refused: output_projections\\[1\\]'):
        HA.tra_targets(m1)
    m2 = tiny_moge()
    m2.scale_head = torch.nn.Sequential(torch.nn.LayerNorm(DIM), *list(m2.scale_head))
    with pytest.raises(ValueError, match='scale head'):
        HA.tra_targets(m2)


def test_tra_moments_pair_teacher_and_subject_tokens_at_the_folded_consumers(monkeypatch):
    """Review (track TRA): the moments pair the UNCOMPRESSED teacher's tokens (t: the backbone's own blocks) with the
    subject's (s: the swapped-in blocks), never the reverse, and each key holds exactly the tokens its fold target
    consumes on the real MoGe forward: 'tap<l>' = the input of output_projections[i] for l = tapped[i], 'cls' = the
    scale_head input. Checked against forward pre-hooks on those consumers during model(image, tokens), independently
    of _tra_taps / encode_layers (a teacher/subject swap, a wrong tap layer or a patch token as 'cls' all fail here)."""
    model = tiny_moge(4)
    bb = HA.backbone_of(model)
    own = list(bb.blocks)
    g = torch.Generator().manual_seed(11)
    subject = []
    for blk in own:                                     # a compressed-backbone proxy: perturbed copies of the blocks
        b2 = copy.deepcopy(blk)
        with torch.no_grad():
            b2.mlp.fc1.weight.add_(0.5 * torch.randn(b2.mlp.fc1.weight.shape, generator=g))
        subject.append(b2)
    frames = [types.SimpleNamespace(id=f'x{i}') for i in range(3)]
    imgs = {f.id: rgb(100 + i) for i, f in enumerate(frames)}
    monkeypatch.setattr(HA, '_iter_items', lambda fr, tokens, max_area: (
        HA.Item(f, imgs[f.id], ma.token_grid(tokens, IMG_H, IMG_W)) for f in fr))
    moms, ids = HA.tra_collect(model, subject, frames, TOKENS, 0, CPU)
    assert ids == [f.id for f in frames] and all(a is b for a, b in zip(bb.blocks, own))     # blocks restored
    tapped, projs, _ = HA.tra_targets(model)
    consumers = [(f'tap{l}', p) for l, p in zip(tapped, projs)] + [('cls', model.scale_head)]

    def consumed(blocks):
        got = {k: [] for k, _ in consumers}
        hooks = [m.register_forward_pre_hook(
            lambda mod, inp, k=k: got[k].append((inp[0].flatten(2).transpose(1, 2) if inp[0].ndim == 4 else inp[0])
                                                .reshape(-1, DIM).double())) for k, m in consumers]
        try:
            with torch.no_grad(), (HA.swapped_blocks(bb, blocks) if blocks is not None else contextlib.nullcontext()):
                for f in frames:
                    model(imgs[f.id], TOKENS)
        finally:
            for h in hooks:
                h.remove()
        return {k: torch.cat(v).numpy() for k, v in got.items()}

    def close(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6 * float(np.abs(b).max()))

    teacher_tok, subject_tok = consumed(None), consumed(subject)
    assert sorted(moms) == sorted(teacher_tok)
    for k in teacher_tok:
        t, s, m = teacher_tok[k], subject_tok[k], moms[k]
        assert not np.allclose(t, s, atol=1e-3)                  # the subject really differs from the teacher here
        assert m.n == len(t) == len(s)
        close(m.ss, s.T @ s)
        close(m.ts, t.T @ s)
        close(m.s1, s.sum(0))
        close(m.t1, t.sum(0))
        assert m.tt == pytest.approx(float((t * t).sum()), rel=1e-6)


def _tra_argv(planned, root, *extra):
    return eval_argv(planned['manifest'], root, planned['plan'], '--tra', '--scratch', str(root / 'scratch'), *extra)


def test_tra_eval_rows_records_and_registered_analysis(planned, tmp_path, monkeypatch):
    _fixed_memory(monkeypatch)
    root = tmp_path / 'exp'
    model = planned['model']
    digest0 = HA.tra_target_digest(model)
    rc = run_cli(_tra_argv(planned, root), {'vitl': model, 'vitb': tiny_moge(7)})
    out = root / 'VOD-E901_heval'
    s = json.loads((out / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    res = s['result']
    W = f'vitl-W{KEEP}'
    assert [r['label'] for r in res['rows']] == [W, f'{W}+TRA', 'vitl+TRA', 'vitl', 'vitb']
    assert [r['role'] for r in res['rows']] == ['subject', 'subject', 'tra_control', 'control', 'control']
    assert res['experiment'] == 'VOD-E016' and res['tra']['deviations'] == []
    assert res['protocol']['tra']['prior'] == 'zero'
    assert HA.tra_target_digest(model) == digest0                                    # fold restored
    assert all(b.mlp.fc1.out_features == HIDDEN for b in HA.backbone_of(model).blocks)
    psum = json.loads((planned['plan'] / 'summary.json').read_text())['result']
    for lab in (f'{W}+TRA', 'vitl+TRA'):
        row = out / f'{lab}_dev'
        hr = json.loads((row / 'harness_row.json').read_text())
        fit = json.loads((row / 'tra_fit.json').read_text())
        assert hr['status'] == 'complete' and hr['tra_registered'] is True
        ident = hr['identity']['tra']
        assert ident['stats_sha256'] == fit['stats_sha256'] and ident['lambdas'] == fit['lambdas']
        assert ident['chosen_ratio'] == fit['chosen_ratio'] and set(fit['chosen_ratio'].values()) <= set(HA.TRA_RATIOS)
        assert fit['keys'] == ['tap1', 'tap3', 'tap5', 'tap7', 'cls'] and fit['labels_read'] is False
        assert fit['frames']['stats'] == psum['stats']['frames'] and fit['frames']['fid'] == psum['fid_frames']
        assert not set(fit['frames']['stats']) & set(fit['frames']['fid'])
        assert fit['params']['added'] == 0 and fit['folded_sha256'] != fit['unfolded_sha256'] == digest0
        assert Path(fit['moments']['path']).is_file() and str(root / 'scratch') in fit['moments']['path']
        with np.load(fit['moments']['path']) as z:
            assert HA._arrays_sha256({k: z[k] for k in z.files}) == fit['stats_sha256']
        for t in fit['taps']:
            assert t['n_fit'] > 0 and t['n_sel'] > 0 and t['lam'] > 0
            for k in ('fit_rel_before', 'fit_rel_after', 'heldout_rel_before', 'heldout_rel_after'):
                assert t[k] is not None and t[k] >= 0
        assert (row / 'tra_taps.csv').exists() and len(list(csv.DictReader((row / 'per_image.csv').open()))) == 3 * 8
    ctl = json.loads((out / 'vitl+TRA_dev' / 'tra_fit.json').read_text())
    assert all(t['fit_rel_before'] < 1e-12 for t in ctl['taps'])                    # s = t exactly
    assert all(t['fit_rel_after'] < 1e-3 for t in ctl['taps'] if t['key'] != 'cls')  # near identity on the taps
    wt = json.loads((out / f'{W}+TRA_dev' / 'tra_fit.json').read_text())
    assert all(t['fit_rel_after'] < t['fit_rel_before'] for t in wt['taps'])
    a = _rows_by_key(out / f'{W}_dev' / 'per_image.csv')
    b = _rows_by_key(out / f'{W}+TRA_dev' / 'per_image.csv')
    assert sum(a[k]['raw_absrel'] != b[k]['raw_absrel'] for k in a) >= len(a) // 2   # TRA is really applied
    # the registered read: --subjects W+TRA (common mask over W+TRA, L, B); H16c on the control's own read
    rc = run_cli(['analyze', '--eval', str(out), '--subjects', f'{W}+TRA', '--exp-id', 'VOD-E902', '--name', 'han',
                  '--experiments-root', str(root), '--draws', '50'])
    an = json.loads((root / 'VOD-E902_han' / 'summary.json').read_text())
    assert rc == 0 and an['status'] == 'complete', an['result'].get('error')
    ar = an['result']
    assert ar['experiment'] == 'VOD-E016' and {r['model'] for r in ar['runs']} == {f'{W}+TRA', 'vitl', 'vitb'}
    assert list(ar['h16c_reads']) == ['vitl+TRA'] and not ar['warnings']
    assert {r['model'] for r in ar['h16c_reads']['vitl+TRA']['runs']} == {'vitl+TRA', 'vitl'}
    h = ar['hypotheses'][f'{W}+TRA']
    assert h['family'] == 'H16' and h['registered'] is True and h['control'] == 'vitl+TRA'
    assert h['H16a']['verdict'] in ('supported', 'refuted') and h['H16a']['threshold_log'] == 0.35
    assert h['H16b']['verdict'] in ('supported', 'worse_than_B', 'inconclusive')
    assert h['H16c']['verdict'] in ('supported', 'refuted') and h['H16c']['point'] is not None
    reads = {c['read'] for c in ar['comparisons']}
    assert reads == {'main', 'h16c:vitl+TRA+vitl'}
    ctl_u = [c for c in ar['comparisons'] if c['read'] != 'main' and c['mode'] == 'U' and c['metric'] == 'raw_absrel']
    assert len(ctl_u) == 1 and ctl_u[0]['point'] == pytest.approx(h['H16c']['point'])
    assert (root / 'VOD-E902_han' / 'per_image_h16c_vitl+TRA.csv').exists()
    report = (root / 'VOD-E902_han' / 'report.txt').read_text()
    assert 'H16a:' in report and 'VOD-E016 registered read' in report and 'H14a' not in report
    # all rows (descriptive): W gets H14 (registered for W), W+TRA gets H16; the control never enters the main read
    rc = run_cli(['analyze', '--eval', str(out), '--exp-id', 'VOD-E903', '--name', 'han', '--experiments-root',
                  str(root), '--draws', '50'])
    a2 = json.loads((root / 'VOD-E903_han' / 'summary.json').read_text())['result']
    assert rc == 0 and a2['subjects'] == [W, f'{W}+TRA'] and 'vitl+TRA' not in {r['model'] for r in a2['runs']}
    assert a2['hypotheses'][W]['registered'] is True and 'H14a' in a2['hypotheses'][W]
    assert a2['hypotheses'][f'{W}+TRA']['family'] == 'H16'


def test_tra_reads_only_rgb_of_the_plan_train_frames_and_selects_on_fidelity_frames(planned, tmp_path, monkeypatch):
    """No GT anywhere in TRA: with the rows stubbed (no dev frame is scored), the whole --tra eval reads only the 'rgb'
    array of cohort files, only of the plan's train statistics and fidelity frames; the fit gets the statistics
    moments and the selection the fidelity moments; during the TRA row the fold and the W blocks are active."""
    _fixed_memory(monkeypatch)
    cohort = str(planned['root'] / 'cohort')
    probe = np.load(next((planned['root'] / 'cohort').glob('*.npz')))
    cls = type(probe)
    probe.close()
    seen, files = [], []
    orig = cls.__getitem__

    def spy(self, key):
        name = str(getattr(self.fid, 'name', ''))
        if name.startswith(cohort):
            seen.append(key)
            files.append(Path(name).stem)
        return orig(self, key)
    monkeypatch.setattr(cls, '__getitem__', spy)

    def boom(*a, **k):
        raise AssertionError('a label reader was called by TRA')
    for mod, name in ((TE, 'load_frame'), (TE, 'prepare_frame'), (P, 'load_npz'), (P, 'patch_targets')):
        monkeypatch.setattr(mod, name, boom)
    model = planned['model']
    digest0 = HA.tra_target_digest(model)
    rows_seen = []

    def stub_row(run, args, row, teacher, argv):
        rows_seen.append((row['label'], HA.tra_target_digest(model) != digest0,
                          sum(b.mlp.fc1.out_features for b in HA.backbone_of(model).blocks)))
        return dict(row, status='complete', per_image=None)
    monkeypatch.setattr(HA, 'run_row', stub_row)
    collected, selected = [], []
    real_collect, real_select = HA.tra_collect, HA.tra_select

    def spy_collect(model_, blocks, frames, *a, **k):
        moms, ids = real_collect(model_, blocks, frames, *a, **k)
        collected.append((ids, moms))
        return moms, ids

    def spy_select(fit, sel, *a, **k):
        selected.append((fit, sel))
        return real_select(fit, sel, *a, **k)
    monkeypatch.setattr(HA, 'tra_collect', spy_collect)
    monkeypatch.setattr(HA, 'tra_select', spy_select)
    rc = run_cli(_tra_argv(planned, tmp_path / 'exp', '--no-controls'), {'vitl': model})
    s = json.loads((tmp_path / 'exp' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    psum = json.loads((planned['plan'] / 'summary.json').read_text())['result']
    stats_ids, fid_ids = psum['stats']['frames'], psum['fid_frames']
    assert seen and set(seen) == {'rgb'}                                     # only the rgb array was ever read
    assert sorted(files) == sorted((stats_ids + fid_ids) * 2)               # W+TRA and the control, train only
    assert all('-t' in f for f in files)
    assert [ids for ids, _ in collected] == [stats_ids, fid_ids, stats_ids, fid_ids]
    assert len(selected) == 2
    for i, (fit, sel) in enumerate(selected):
        assert fit is collected[2 * i][1] and sel is collected[2 * i + 1][1]
    W = f'vitl-W{KEEP}'
    assert rows_seen == [(W, False, DEPTH * KEEP), (f'{W}+TRA', True, DEPTH * KEEP), ('vitl+TRA', True, DEPTH * HIDDEN)]
    assert HA.tra_target_digest(model) == digest0


def test_tra_resume_reloads_its_statistics_and_refuses_another_tra_identity(planned, tmp_path, monkeypatch):
    _fixed_memory(monkeypatch)
    root = tmp_path / 'exp'
    argv = _tra_argv(planned, root, '--no-controls', '--limit', '2')
    assert run_cli(argv, {'vitl': planned['model']}) == 0
    out = root / 'VOD-E901_heval'
    W = f'vitl-W{KEEP}+TRA'
    row = out / f'{W}_dev'
    fit0 = json.loads((row / 'tra_fit.json').read_text())
    s = json.loads((row / 'summary.json').read_text())
    s['status'] = 'truncated_time'                              # the row is resumed, not skipped
    (row / 'summary.json').write_text(json.dumps(s))
    assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 0
    assert json.loads((out / 'summary.json').read_text())['status'] == 'complete'
    fit1 = json.loads((row / 'tra_fit.json').read_text())
    assert fit1['reloaded'] is True and fit1['stats_sha256'] == fit0['stats_sha256']
    assert fit1['lambdas'] == fit0['lambdas'] and fit1['chosen_ratio'] == fit0['chosen_ratio']
    # review: the refused resume below reloads the same moments, so an equal stats_sha256 cannot show that the TRA
    # record was left alone; the files themselves must be byte-identical (a rewrite changes reloaded/stats_seconds)
    tra_records = {n: (row / n).read_bytes() for n in ('tra_fit.json', 'tra_taps.csv')}
    rec = json.loads((row / 'harness_row.json').read_text())
    rec['identity']['tra']['stats_sha256'] = '0' * 64           # the scored frames came from other TRA statistics
    (row / 'harness_row.json').write_text(json.dumps(rec))
    s['status'] = 'truncated_time'
    (row / 'summary.json').write_text(json.dumps(s))
    assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 1
    refused = list(out.glob('summary.refused*.json'))
    assert refused and 'identity' in json.loads(refused[0].read_text())['result']['error']
    assert json.loads((row / 'tra_fit.json').read_text())['stats_sha256'] == fit0['stats_sha256']   # not replaced
    assert {n: (row / n).read_bytes() for n in tra_records} == tra_records     # refused before any TRA record write
    # another prior is another identity and another row (label +TRAi), and a labelled deviation
    with pytest.raises(SystemExit, match='different configuration'):            # resume config check
        run_cli(argv + ['--resume', '--tra-prior', 'identity'], {'vitl': planned['model']})
    argv2 = _tra_argv(planned, tmp_path / 'exp2', '--no-controls', '--limit', '2', '--tra-prior', 'identity')
    assert run_cli(argv2, {'vitl': planned['model']}) == 0
    r2 = json.loads((tmp_path / 'exp2' / 'VOD-E901_heval' / 'summary.json').read_text())['result']
    assert [r['label'] for r in r2['rows']] == [f'vitl-W{KEEP}', f'vitl-W{KEEP}+TRAi', 'vitl+TRAi']
    assert r2['registered'] is False and any('TRA' in d for d in r2['deviations'])
    assert r2['rows'][1]['tra_registered'] is False


@pytest.mark.parametrize('case', ['pass', 'band', 'fail'])
def test_analyze_h16_verdicts_on_synthetic_rows(tmp_path, case):
    """H16a: point <= 0.35 (registered) and, reported alongside, <= log 1.35; H16b: UB(log W+TRA/B) < 0 in U;
    H16c: |point(L+TRA vs L)| < log 1.01 on the control's own read. With a = 0.5 and |b| < a, M = e^b sinh(a), so
    every log ratio equals the difference of the rows' log biases b."""
    b = dict(pass_=(0.02, 0.15, 0.005), band=(0.32, 0.32, 0.02), fail=(0.45, 0.10, -0.005))[
        'pass_' if case == 'pass' else case]
    bw, bb_, bc = b
    S, D = 'vitl-W2401+TRA', 'vitl-F9r101w+TRA'
    runs = [_write_rows(tmp_path / 'S', S, lambda f, m: bw, a=0.5),
            _write_rows(tmp_path / 'D', D, lambda f, m: bw, a=0.5),
            _write_rows(tmp_path / 'L', 'vitl', lambda f, m: 0.0, a=0.5),
            _write_rows(tmp_path / 'B', 'vitb', lambda f, m: bb_, a=0.5),
            _write_rows(tmp_path / 'C', 'vitl+TRA', lambda f, m: bc, a=0.5)]
    argv = ['analyze', '--runs', *map(str, runs), '--subjects', f'{S},{D}', '--out', str(tmp_path / 'an'),
            '--draws', '200']
    assert run_cli(argv) == 0
    res = json.loads((tmp_path / 'an' / 'summary.json').read_text())['result']
    assert 'vitl+TRA' not in {r['model'] for r in res['runs']} and list(res['h16c_reads']) == ['vitl+TRA']
    h, d = res['hypotheses'][S], res['hypotheses'][D]
    assert h['registered'] is True and d['registered'] is False and 'descriptive' in d['uses'][0]
    assert h['H16a']['point'] == pytest.approx(bw, abs=1e-6) and h['H16b']['point'] == pytest.approx(bw - bb_, abs=1e-6)
    assert h['H16c']['point'] == pytest.approx(bc, abs=1e-6)                   # float32 dumps / scores
    want = dict(pass_=('supported', 'supported', 'supported', 'supported'),
                band=('supported', 'refuted', 'inconclusive', 'refuted'),
                fail=('refuted', 'refuted', 'worse_than_B', 'supported'))['pass_' if case == 'pass' else case]
    got = (h['H16a']['verdict'], h['H16a']['verdict_at_log_1_35'], h['H16b']['verdict'], h['H16c']['verdict'])
    assert got == want
    assert (d['H16a']['verdict'], d['H16b']['verdict']) == (want[0], want[2])
    if case == 'pass':
        assert any('GPU S0 recipe' in u for u in h['uses'])
    if case == 'fail':
        assert any('VOD-E017' in u for u in h['uses']) and not any('GPU S0' in u for u in h['uses'])
    if case == 'band':
        assert h['uses'] == ['no registered use fires'] and len(h['notes']) == 2
    report = (tmp_path / 'an' / 'report.txt').read_text()
    assert 'H16 is registered for vitl-W2401+TRA only' in report and 'at log 1.35' in report
    # a missing control: H16c not estimable, warned, and the read is not registered
    assert run_cli(['analyze', '--runs', *map(str, runs[:4]), '--subjects', S, '--out', str(tmp_path / 'an2'),
                    '--draws', '200']) == 0
    r2 = json.loads((tmp_path / 'an2' / 'summary.json').read_text())['result']
    assert r2['hypotheses'][S]['H16c']['verdict'] == 'not_estimable' and r2['warnings']
    assert r2['settings']['registered'] is False


def test_tra_tied_row_is_descriptive(planned, tmp_path, monkeypatch):
    """--tied --tra adds <tied>+TRA after the tied row (needs tying.spec_trunk_params, i.e. the tying merge)."""
    _fixed_memory(monkeypatch)
    rc = run_cli(_tra_argv(planned, tmp_path / 'exp', '--no-controls', '--limit', '2', '--tied', '--tied-rank', '3'),
                 {'vitl': planned['model']})
    s = json.loads((tmp_path / 'exp' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    rows = s['result']['rows']
    W = f'vitl-W{KEEP}'
    assert [r['label'] for r in rows] == [W, f'{W}+TRA', 'vitl+TRA', 'vitl-F9r3w', 'vitl-F9r3w+TRA']
    assert rows[4]['compressor'] == 'T+TRA' and rows[4]['role'] == 'subject'
    assert all(b.mlp.fc1.out_features == HIDDEN for b in HA.backbone_of(planned['model']).blocks)


# ------------------------------------------------------------------------------------------------------------------
# VOD-E018 / VOD-E017 (Amendment 15): W-ridge / obs plans, tied ps / psc rows, the heal-track API, --rows analysis
# ------------------------------------------------------------------------------------------------------------------
def test_new_options_leave_the_default_plan_unchanged(planned):
    """Defaults: an E014 plan run is still VOD-E014, its protocol has no second-order knobs and no moments are
    collected; the second-order defaults are widthprune's except the CPU accumulator (float64 here)."""
    s = json.loads((planned['plan'] / 'summary.json').read_text())
    res = s['result']
    assert planned['rc'] == 0 and s['status'] == 'complete'
    assert res['experiment'] == 'VOD-E014' and 'second_order' not in res and 'second_order' not in res['protocol']
    assert 'ridge_files' not in res['plan_npz'] and not (planned['plan'] / 'moments_meta.json').exists()
    assert {k: v for k, v in HA.PLAN_SO_DEFAULTS.items() if k != 'moment_dtype'} == \
        {k: v for k, v in WP.NEW_PLAN_DEFAULTS.items() if k != 'moment_dtype'}
    assert HA.PLAN_SO_DEFAULTS['moment_dtype'] == 'float64'
    with open(planned['plan'] / 'plans.csv') as fh:
        assert 'fc2_weight_match' not in next(csv.reader(fh))


def test_mlp_moments_hooks_capture_the_encode_path_and_equal_widthprune():
    """collect_mlp_moments through moge_adapter.encode = widthprune.collect_mlp_moments on the same backbone input
    (per split: counts, float64 means, centred scatter), in float64 and in float32; no hook left behind."""
    model = tiny_moge()
    bb = HA.backbone_of(model)
    xs = [rgb(i) for i in range(4)]
    split = [0, 1, 0, 1]
    for dt in (torch.float64, torch.float32):
        got = HA.collect_mlp_moments(model, xs, TOKENS, [0, 3, 7], split, dt)
        ref = WP.collect_mlp_moments(bb, [img14(model, x) for x in xs], [0, 3, 7], split, dt)
        assert got['blocks'] == ref['blocks'] == [0, 3, 7] and got['splits'] == ref['splits'] == 2
        assert got['n_images'] == 4 and got['dtype'] == str(dt).replace('torch.', '')
        np.testing.assert_array_equal(got['n'], ref['n'])
        np.testing.assert_allclose(got['mean'], ref['mean'], rtol=1e-6, atol=1e-7)
        for s in range(2):
            for k in (0, 3, 7):
                assert got['m2'][s][k].dtype == dt
                assert torch.allclose(got['m2'][s][k], ref['m2'][s][k], rtol=1e-4, atol=1e-4)
    assert all(not b.mlp.fc2._forward_pre_hooks for b in bb.blocks)


@pytest.fixture(scope='module')
def ridge_planned(planned, tmp_path_factory):
    """A W-ridge / obs plan run (VOD-E018 W-ridge shape: criteria flap,obs x uniform,global, --bias-comp ridge) on the
    planned fixture's tiny teacher and cohort, second moments kept (--save-moments)."""
    root = tmp_path_factory.mktemp('ridge')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HA, 'USE_ASSETS', False)
        mp.setattr(P, 'USE_ASSETS', False)
        argv = plan_argv(planned['manifest'], root, '--criteria', 'flap,obs', '--bias-comp', 'ridge',
                         '--save-moments', '--ridge-grid', '1e-4,1e-2,inf')
        rc = run_cli(argv, {'vitl': planned['model']})
    pdir = root / 'VOD-E900_hplan'
    return dict(rc=rc, root=root, plan=pdir, summary=json.loads((pdir / 'summary.json').read_text()))


def test_ridge_obs_plan_equals_widthprune_on_the_same_moments(planned, ridge_planned):
    """The harness's W-ridge / obs plans are widthprune.make_plans on the harness's own statistics and second moments
    (moments through the teacher encode path, float64): masks, digests, compensated fc2 arrays (sidecar files) and
    eps / lambda records are bit-identical; plans.csv records the fc2 weight check; the run is labelled VOD-E018."""
    s = ridge_planned['summary']
    res = s['result']
    assert ridge_planned['rc'] == 0 and s['status'] == 'complete', res.get('error')
    assert res['experiment'] == 'VOD-E018' and 'Amendment 15' in res['registration']
    assert res['protocol']['second_order']['moment_dtype'] == 'float64'
    assert res['protocol']['second_order']['ridge_grid'] == '1e-4,1e-2,inf'
    so = res['second_order']
    assert so['ridge']['split']['n_val'] >= 1 and so['obs']['damp'] == WP.OBS_DAMP
    pdir = ridge_planned['plan']
    meta = json.loads((pdir / 'moments_meta.json').read_text())
    assert meta['dtype'] == 'float64' and meta['saved'] is True and meta['n_images'] == 4
    names = [r['name'] for r in res['plans']]
    assert sorted(names) == sorted(['Wflap-uniform+ridge', 'Wflap-global+ridge', 'Wobs-uniform+ridge',
                                    'Wobs-global+ridge'])
    with open(pdir / 'plans.csv') as fh:
        prow = list(csv.DictReader(fh))
    assert all(r['fc2_weight_match'] == 'True' and r['fc2_bias_match'] == 'True' for r in prow)
    # widthprune.make_plans on the same inputs (statistics and moments reloaded from the run's scratch copies)
    model = planned['model']
    bb = HA.backbone_of(model)
    sdir = ridge_planned['root'] / 'scratch' / pdir.name
    with np.load(sdir / 'neuron_stats.npz') as z:
        stats = {k: z[k].copy() for k in z.files if not k.startswith('score_')}
    mom = WP.load_moments(Path(meta['path']))
    assert T.sha256_file(Path(meta['path'])) == meta['sha256']
    dm = WP.dims(bb)
    full = HA.count_params(bb)
    arith = WP.arithmetic(full, dm, list(range(DEPTH)), None, KEEP, None, 1, WP.MIN_KEEP_FRAC,
                          non_trunk=HA.count_params(model) - full, cap=HA.PR.TOTAL_CAP)
    plans, _ = WP.make_plans(bb, stats, arith, ['flap', 'obs'], ['uniform', 'global'], ('ridge',), 'norm', False,
                             moments=mom, ridge_grid=WP.parse_grid('1e-4,1e-2,inf'), obs_damp=WP.OBS_DAMP)
    arrays = WP.plan_arrays(plans, stats, dm)
    with np.load(pdir / HA.PLAN_FILE) as z:
        got = {k: z[k] for k in z.files}
    assert set(got) == set(arrays) | {'fc2_bias'}
    for k in arrays:
        assert got[k].shape == arrays[k].shape, k
        assert np.array_equal(got[k], arrays[k], equal_nan=got[k].dtype.kind == 'f'), k
    files = res['plan_npz']['ridge_files']
    for p in plans:
        f = files[p.name]
        assert Path(f['path']).is_file() and Path(f['path']).parent == sdir
        assert T.sha256_file(Path(f['path'])) == f['sha256'] and f['content_digest'] == p.comp_digest
        comp = WP.load_comp(Path(f['path']))
        assert sorted(comp) == sorted(p.ridge)
        for k in comp:
            assert np.array_equal(comp[k][0], p.ridge[k][0]) and np.array_equal(comp[k][1], p.ridge[k][1])
    assert not list(sdir.glob('*.pending'))


def test_ridge_plan_eval_applies_the_compensated_fc2_weights(planned, ridge_planned, tmp_path, monkeypatch):
    """eval of a ridge plan builds fc2 from the plan's compensated arrays (weights AND biases, digest-checked); the
    row is labelled <W>+ridge and its identity carries the compensation digest. A build whose fc2 weights are not the
    plan's arrays is refused before any row."""
    _fixed_memory(monkeypatch)
    pdir = ridge_planned['plan']
    model = planned['model']
    bb = HA.backbone_of(model)
    plans, means, pinfo, fc2 = HA.load_plan(pdir, bb, HA.injected_record(model)['identity'])
    sel = plans[pinfo['selected']]
    blocks = HA.compressed_blocks(bb, sel, means)
    comp = WP.plan_comp(sel)
    for k, b in enumerate(blocks):
        if not sel.mlp_keep[k].all():
            assert np.array_equal(b.mlp.fc2.weight.numpy(), comp[k][0]) and np.array_equal(b.mlp.fc2.bias.numpy(),
                                                                                           comp[k][1])
    assert HA.built_comp_digest(blocks, sel) == sel.comp_digest
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', pdir, '--no-controls', '--limit', '2'),
                 {'vitl': model})
    s = json.loads((tmp_path / 'exp' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    row = s['result']['rows'][0]
    assert row['label'] == f'vitl-W{KEEP}+ridge' and row['counts']['fc2_weight_match'] is True
    assert row['identity']['comp'] == 'ridge' and row['identity']['comp_digest'] == sel.comp_digest
    assert s['result']['protocol']['plan_comp'] == 'ridge'
    # tampered fc2 weights (biases kept): refused by the digest check
    orig = HA.compressed_blocks

    def tampered(bb_, plan, means_):
        out = orig(bb_, plan, means_)
        for k, b in enumerate(out):
            if not plan.mlp_keep[k].all():
                with torch.no_grad():
                    b.mlp.fc2.weight.add_(1e-3)
                break
        return out
    monkeypatch.setattr(HA, 'compressed_blocks', tampered)
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp2', pdir, '--no-controls', '--limit', '2'),
                 {'vitl': model})
    s2 = json.loads((tmp_path / 'exp2' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 1 and s2['status'] == 'failed' and 'compensated arrays' in s2['result']['error']
    assert not s2['result'].get('rows')


def test_plan_refuses_second_order_knobs_where_they_cannot_act(planned, tmp_path):
    for extra in (('--obs-damp', '0.1'), ('--moment-dtype', 'float32'), ('--save-moments',),
                  ('--ridge-grid', '1e-3'), ('--bias-comp', 'ridgex'), ('--criteria', 'act,nope')):
        with pytest.raises(SystemExit, match='harness plan refused'):
            run_cli(plan_argv(planned['manifest'], tmp_path / 'exp', *extra), {'vitl': planned['model']})
    assert not (tmp_path / 'exp').exists()


def test_tie_stats_with_means_equal_tying_collect_input_stats():
    model = tiny_moge()
    bb = HA.backbone_of(model)
    xs = [rgb(i) for i in range(2)]
    C, mu, n = HA.collect_tie_stats(model, xs, TOKENS, [1, 2], with_means=True)
    rC, rmu, rn = T.collect_input_stats(bb, [img14(model, x) for x in xs], [1, 2], with_means=True)
    assert n == rn
    for k in (1, 2):
        for m in T.MATRICES:
            assert torch.allclose(C[k][m], rC[k][m], rtol=1e-5, atol=1e-6)
            assert mu[k][m].dtype == torch.float64 and torch.allclose(mu[k][m], rmu[k][m], rtol=1e-6, atol=1e-7)
    plain = HA.collect_tie_stats(model, xs, TOKENS, [1, 2])
    assert all(torch.equal(plain[k][m], C[k][m]) for k in (1, 2) for m in T.MATRICES)


def test_tied_vitl_count_and_labels_for_every_metric():
    """F9 r101 i3split+w: 220,908,544 backbone parameters on ViT-L for meanC, ps and psc (Amendment 15); labels."""
    ns = HA.build_parser().parse_args(['eval', '--manifest', 'x', '--plan', 'y', '--tied'])
    want = {'meanC': 'vitl-F9r101w', 'ps': 'vitl-F9r101w+ps', 'psc': 'vitl-F9r101w+psc'}
    for metric in T.TIE_METRICS:
        spec = HA.tied_spec(ns, 24, metric)
        assert spec.tie_metric == metric and HA.expected_tied_vitl(spec) == HA.TIED_VITL_TRUNK == 220_908_544
        assert T.spec_trunk_params(spec, 1024, 4096, n_pos=1370, patch=14) == 220_908_544
        assert HA.tied_label(spec) == want[metric]
    ns.tied_ps_eps = 1e-3
    assert HA.tied_label(HA.tied_spec(ns, 24, 'ps')) == 'vitl-F9r101w+ps@0.001'
    assert HA.tied_label(HA.tied_spec(ns, 24, 'psc'), 'base') == 'base+psc@0.001'
    ns.tied_rank = 64
    assert HA.expected_tied_vitl(HA.tied_spec(ns, 24, 'ps')) is None


def test_tied_ps_psc_rows_build_with_counts_and_identities(planned, tmp_path, monkeypatch):
    """--tied --tied-metrics meanC,ps,psc: one row each, statistics (with means for psc) collected once on the plan's
    statistics frames; every row's backbone count equals spec_trunk_params (the metric never changes it); the meanC
    row's identity is the historical one; ps / psc identities carry the metric, eps and (psc) the means digest."""
    _fixed_memory(monkeypatch)
    calls = []
    orig = HA.collect_tie_stats
    monkeypatch.setattr(HA, 'collect_tie_stats', lambda *a, **k: calls.append(k.get('with_means')) or orig(*a, **k))
    rc = run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan'], '--no-controls', '--limit', '2',
                           '--tied', '--tied-rank', '3', '--tied-metrics', 'meanC,ps,psc'), {'vitl': planned['model']})
    s = json.loads((tmp_path / 'exp' / 'VOD-E901_heval' / 'summary.json').read_text())
    assert rc == 0 and s['status'] == 'complete', s['result'].get('error')
    assert calls == [True]
    rows = s['result']['rows']
    assert [r['label'] for r in rows] == [f'vitl-W{KEEP}', 'vitl-F9r3w', 'vitl-F9r3w+ps', 'vitl-F9r3w+psc']
    bb = HA.backbone_of(planned['model'])
    dm = WP.dims(bb)
    counts = set()
    for r, metric in zip(rows[1:], ('meanC', 'ps', 'psc')):
        spec = HA.tied_spec(argparse_ns(tied_rank=3), DEPTH, metric)
        want = T.spec_trunk_params(spec, dm['d'], dm['hidden'], n_pos=int(bb.pos_embed.shape[1]), patch=14)
        assert r['counts']['compressed_backbone'] == r['counts']['predicted_backbone'] == want
        counts.add(want)
        assert r['status'] == 'complete' and r['compressor'] == 'T'
    assert len(counts) == 1
    ids = [r['identity'] for r in rows[1:]]
    assert 'tie_metric' not in ids[0] and 'means_sha256' not in ids[0]
    assert ids[1]['tie_metric'] == 'ps' and ids[1]['ps_eps'] == T.PS_EPS and 'means_sha256' not in ids[1]
    assert ids[2]['tie_metric'] == 'psc' and len(ids[2]['means_sha256']) == 64
    assert len({i['stats_sha256'] for i in ids}) == 1
    tr = s['result']['tied_rows']
    assert list(tr) == ['vitl-F9r3w', 'vitl-F9r3w+ps', 'vitl-F9r3w+psc'] and tr['vitl-F9r3w+psc']['tie_log']
    assert s['result']['tied']['label'] == 'vitl-F9r3w'
    assert s['result']['protocol']['tied_specs'][1].endswith('+ps@0.0001')
    assert all(b.mlp.fc1.out_features == HIDDEN for b in bb.blocks)


def argparse_ns(**kw):
    ns = HA.build_parser().parse_args(['eval', '--manifest', 'x', '--plan', 'y', '--tied'])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_tied_options_refused_where_they_cannot_act(planned, tmp_path):
    for extra in (('--tied-metrics', 'ps'), ('--tied', '--tied-metrics', 'ps,ps'), ('--tied', '--tied-ps-eps', '1e-3'),
                  ('--tied', '--tied-metrics', 'nope'), ('--tied-rank-map', str(tmp_path / 'none.json'))):
        with pytest.raises(SystemExit, match='harness eval refused'):
            run_cli(eval_argv(planned['manifest'], tmp_path / 'exp', planned['plan'], *extra),
                    {'vitl': planned['model']})
    assert not (tmp_path / 'exp').exists()


def test_resume_accepts_runs_recorded_before_the_new_options(tmp_path):
    args = argparse_ns()
    cfg = json.loads(json.dumps(vars(args), default=P._jsonable))
    out = tmp_path / 'run'
    out.mkdir()
    (out / 'config.json').write_text(json.dumps({k: v for k, v in cfg.items() if k not in HA.NEW_DEFAULTS}))
    HA._check_resume_config(out, vars(args))               # an E014 / E016 run resumes under the defaults
    args.tied_metrics = 'meanC,ps'
    with pytest.raises(SystemExit, match='tied_metrics'):
        HA._check_resume_config(out, vars(args))


def test_load_teacher_dual_form_and_teacher_backbone(monkeypatch):
    model = tiny_moge(0)
    seen = []

    def fake(model_key, weights, expect_sha, device):
        seen.append((model_key, weights, expect_sha, str(device)))
        return model, dict(weights={'sha256': 'f' * 64}, teacher={}, identity='sha256:' + 'f' * 64, injected=False)
    monkeypatch.setattr(HA, 'load_teacher_model', fake)
    t = HA.load_teacher('cpu')
    assert isinstance(t, TE.MoGeTeacher) and t.m is model and seen == [('vitl', None, 'pinned', 'cpu')]
    assert HA.teacher_backbone(t) is model.encoder.backbone
    assert t.harness_record['backbone_sha256'] == HA.backbone_digest(model.encoder.backbone)
    assert HA.load_teacher('vitb', 'w.pt', 'none', CPU)[0] is model and seen[-1] == ('vitb', 'w.pt', 'none', 'cpu')


def _api_opts(root):
    return dict(bench_repeats=0, memlog='off', warmup=0, dump_root=str(root / 'dumps'))


def test_read_backbone_reproduces_the_vitl_control_bitwise_and_restores_the_teacher(planned, tmp_path, monkeypatch):
    """controls() then read_backbone(deepcopy(teacher_backbone(teacher))): the read equals the vitl control row field
    by field and dump by dump; the teacher backbone object and state are restored, no hook is left, the student's
    training flags are restored; repeated reads in one process work; a different student under a used label is
    refused; existing controls are skipped under the same code identity and refused under another."""
    _fixed_memory(monkeypatch)
    model = tiny_moge(0)
    teacher = TE.MoGeTeacher(model)
    orig = HA.teacher_backbone(teacher)
    d0 = HA.backbone_digest(orig)
    out = tmp_path / 'reads'
    opts = _api_opts(tmp_path)
    ctl = HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, **opts)
    assert ctl['vitl']['status'] == ctl['vitb']['status'] == 'complete' and ctl['vitl']['n_ok'] == 8
    student = copy.deepcopy(orig).train()
    r = HA.read_backbone(student, teacher=teacher, label='copy', out_dir=out, manifest=planned['manifest'],
                         device='cpu', tokens=TOKENS, identity={'arm': 'test', 'update': 0}, **opts)
    assert r['status'] == 'complete' and r['n_ok'] == 8 and r['skipped'] is False and r['registered'] is False
    assert Path(r['row_dir']) == out / 'copy_dev' and r['student_sha256'] == d0
    assert HA.teacher_backbone(teacher) is orig and HA.backbone_digest(orig) == d0
    assert student.training and all(m.training for m in student.modules())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in student.modules())
    idj = json.loads((out / 'copy_dev' / 'identity.json').read_text())
    assert idj['label'] == 'copy' and idj['student_sha256'] == d0 and idj['identity'] == {'arm': 'test', 'update': 0}
    assert idj['code'] == HA.code_identity() and idj['restored'] is True and idj['teacher'] == f'injected:{d0}'
    got, ref = _rows_by_key(out / 'copy_dev' / 'per_image.csv'), _rows_by_key(out / f'L{TOKENS}_dev' / 'per_image.csv')
    assert set(got) == set(ref) and len(ref) == 24
    for k in ref:
        assert got[k]['model'] == 'copy' and ref[k]['model'] == 'vitl'
        assert {f: got[k][f] for f in TE.FIELDS if f not in VOLATILE} == \
               {f: ref[k][f] for f in TE.FIELDS if f not in VOLATILE}, k
    assert _dumps_equal(tmp_path / 'dumps' / 'reads__copy_dev', tmp_path / 'dumps' / f'reads__L{TOKENS}_dev')
    assert HA.row_code_identity(out / 'copy_dev') == HA.code_identity()
    # repeated use in one process: the same read is skipped; a perturbed student is another row
    again = HA.read_backbone(student, teacher=teacher, label='copy', out_dir=out, manifest=planned['manifest'],
                             device='cpu', tokens=TOKENS, identity={'arm': 'test', 'update': 0}, **opts)
    assert again['skipped'] is True and again['status'] == 'complete'
    other = copy.deepcopy(orig)
    with torch.no_grad():
        other.blocks[2].mlp.fc2.weight.mul_(1.5)
    with pytest.raises(HA.ResumeRefused, match='another row identity'):
        HA.read_backbone(other, teacher=teacher, label='copy', out_dir=out, manifest=planned['manifest'],
                         device='cpu', tokens=TOKENS, identity={'arm': 'test', 'update': 0}, **opts)
    r2 = HA.read_backbone(other, teacher=teacher, label='other', out_dir=out, manifest=planned['manifest'],
                          device='cpu', tokens=TOKENS, **opts)
    assert r2['status'] == 'complete' and HA.teacher_backbone(teacher) is orig and HA.backbone_digest(orig) == d0
    o = _rows_by_key(out / 'other_dev' / 'per_image.csv')
    assert sum(o[k]['raw_absrel'] != ref[k]['raw_absrel'] for k in ref) >= len(ref) // 2
    # a failing row still restores the teacher
    monkeypatch.setattr(TE, 'run', lambda ns, teacher=None: (_ for _ in ()).throw(RuntimeError('boom')))
    r3 = HA.read_backbone(copy.deepcopy(orig), teacher=teacher, label='boom', out_dir=out,
                          manifest=planned['manifest'], device='cpu', tokens=TOKENS, **opts)
    assert r3['status'] == 'failed' and HA.teacher_backbone(teacher) is orig
    with pytest.raises(ValueError, match='pass a copy'):
        HA.read_backbone(orig, teacher=teacher, label='self', out_dir=out, manifest=planned['manifest'],
                         device='cpu', tokens=TOKENS, **opts)
    with pytest.raises(ValueError, match='controls'):
        HA.read_backbone(copy.deepcopy(orig), teacher=teacher, label='vitl', out_dir=out,
                         manifest=planned['manifest'], device='cpu', tokens=TOKENS, **opts)
    monkeypatch.undo()
    _fixed_memory(monkeypatch)
    monkeypatch.setattr(HA, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'USE_ASSETS', False)
    # controls: skipped when present with this code identity, refused under another
    again = HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, **opts)
    assert again['vitl']['skipped'] and again['vitb']['skipped']
    env = out / f'B{TOKENS}_dev' / 'environment.json'
    e = json.loads(env.read_text())
    e['vodepth_sha256']['combined'] = '0' * 64
    env.write_text(json.dumps(e))
    with pytest.raises(HA.ResumeRefused, match='code identity'):
        HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, **opts)


# --- analyze --rows / --controls, code identities, H18 / H17 ---------------------------------------------------------
def _write_rows_g(folder: Path, label: str, b_of, a=0.5, groups=3, per_group=2, code='c0de'):
    """As _write_rows with b_of(family, group, mode), plus summary.json (complete) and environment.json (code)."""
    folder.mkdir(parents=True, exist_ok=True)
    dump_dir = folder / 'dumps'
    dump_dir.mkdir(exist_ok=True)
    with (folder / 'per_image.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, TE.FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for fam in FAMS:
            for g in range(groups):
                grp = _grp(fam, 'dev_select', f'g{g}')
                for j in range(per_group):
                    fid = f'{fam}-{g}-{j}'
                    dump = {}
                    for mode in TE.MODES:
                        pred, gt = _two_point(b_of(fam, g, mode), a)
                        row, _ = TE.score_depth(pred, np.isfinite(pred), gt)
                        w.writerow(dict(row, id=fid, family=fam, group=grp, split='dev_select',
                                        bucket=group_bucket(fam, grp, 'vod1'), model=label, tokens=1200, mode=mode,
                                        kc_factor=1.0 if mode == 'Kc' else float('nan')))
                        dump[mode] = np.log(pred / gt).ravel()
                    TE.write_dump(dump_dir / f'{fid}.npz', dump, gt, 'float32')
    (folder / 'config.json').write_text(json.dumps(dict(dump_dir=str(dump_dir), decode_grid='image', max_area=400000,
                                                        min_pixels=50, grid_mismatch='error', device='cpu')))
    (folder / 'summary.json').write_text(json.dumps(dict(status='complete')))
    (folder / 'environment.json').write_text(json.dumps(dict(vodepth_sha256=dict(files={}, combined=code))))
    return folder


def _const(b):
    return lambda f, g, m: b


def _an(tmp_path, name, *extra):
    argv = ['analyze', '--out', str(tmp_path / name), '--draws', '400', *extra]
    rc = run_cli(argv)
    return rc, json.loads((tmp_path / name / 'summary.json').read_text())


def test_analyze_rows_and_controls_pairing_and_code_identity_refusal(tmp_path):
    """--rows (row folders / folders of *_dev rows) + --controls: the paired reads equal --runs on the same CSVs;
    ref-labelled rows among --rows are ignored (recorded); rows of different code identities are refused unless
    --allow-mixed-code (recorded, not registered)."""
    W, R = 'vitl-W2401', 'vitl-W2401+ridge'
    a = _write_rows_g(tmp_path / 'evalA' / 'W_dev', W, _const(0.30))
    _write_rows_g(tmp_path / 'evalA' / 'stray_dev', 'vitl', _const(0.9))      # ignored: --controls gives the refs
    b = _write_rows_g(tmp_path / 'R_dev', R, lambda f, g, m: 0.10 + (0.02 if f == 'FamA' else 0.0))
    ctl = tmp_path / 'ctl'
    lrow = _write_rows_g(ctl / 'L1200_dev', 'vitl', _const(0.0))
    brow = _write_rows_g(ctl / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', f'{tmp_path / "evalA"},{b}', '--controls', str(ctl))
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    assert sorted(res['subjects']) == sorted([W, R]) and res['source']['code_mixed'] is False
    assert [x['label'] for x in res['source']['ignored_ref_rows']] == ['vitl']
    comp = {(c['subject'], c['ref'], c['mode'], c['metric']): c for c in res['comparisons']}
    assert comp[(R, 'vitl', 'U', 'raw_absrel')]['point'] == pytest.approx(0.11, abs=1e-6)
    assert comp[(W, 'vitb', 'U', 'raw_absrel')]['point'] == pytest.approx(0.15, abs=1e-6)
    rc, s2 = _an(tmp_path, 'an_runs', '--runs', *[str(p / 'per_image.csv') for p in (a, b, lrow, brow)],
                 '--subjects', f'{W},{R}')
    comp2 = {(c['subject'], c['ref'], c['mode'], c['metric']): c for c in s2['result']['comparisons']}
    for k, v in comp.items():
        assert (v['point'], v['lb95'], v['ub95']) == (comp2[k]['point'], comp2[k]['lb95'], comp2[k]['ub95']), k
    # without --controls: exactly one row per reference among --rows
    rc, s3 = _an(tmp_path, 'an3', '--rows', f'{a},{b},{lrow},{brow}')
    assert rc == 0 and s3['status'] == 'complete' and s3['result']['source']['controls'] is None
    rc, s4 = _an(tmp_path, 'an4', '--rows', f'{tmp_path / "evalA"},{b},{lrow},{brow}')
    assert rc == 1 and '2 rows labelled' in s4['result']['error']
    # mixed code identities: refused; --allow-mixed-code reads them, recorded and unregistered
    _write_rows_g(tmp_path / 'R2_dev', R, _const(0.10), code='other')
    rc, s5 = _an(tmp_path, 'an5', '--rows', f'{a},{tmp_path / "R2_dev"}', '--controls', str(ctl))
    assert rc == 1 and 'code identities' in s5['result']['error']
    rc, s6 = _an(tmp_path, 'an6', '--rows', f'{a},{tmp_path / "R2_dev"}', '--controls', str(ctl),
                 '--allow-mixed-code', '--draws', '10000')
    r6 = s6['result']
    assert rc == 0 and r6['source']['code_mixed'] is True and r6['source']['allow_mixed_code'] is True
    assert r6['settings']['registered'] is False and 'different code identities' in \
        (tmp_path / 'an6' / 'report.txt').read_text()
    rc, s7 = _an(tmp_path, 'an7', '--rows', f'{a},{b}', '--controls', str(ctl), '--draws', '10000')
    assert rc == 0 and s7['result']['settings']['registered'] is True
    for extra in (('--rows', str(a), '--eval', str(a)), ('--runs', str(a / 'per_image.csv'), '--controls', str(ctl)),
                  ('--runs', str(a / 'per_image.csv'), '--allow-mixed-code'), ('--rows', str(a), '--h17', 'x'),
                  ('--rows', str(a), '--h18', 'bogus=1'), ('--rows', str(a), '--h17-early', 'u0050')):
        with pytest.raises(SystemExit, match='harness analyze refused'):
            _an(tmp_path, 'bad', *extra)


H18_ROWS = dict(wbc=('vitl-W2401', 0.30), wridge=('vitl-W2401+ridge', 0.10), tmeanc=('vitl-F9r101w', 0.25),
                tps=('vitl-F9r101w+ps', 0.20), tpsc=('vitl-F9r101w+psc', 0.05))


@pytest.mark.parametrize('case', ['pass', 'mixed'])
def test_analyze_h18_verdicts_on_synthetic_rows(tmp_path, case):
    """H18a: UB(log ridge/bc) < 0; H18b: the lower of ps / psc (by point) vs meanC, UB < 0; H18c descriptive; E017 arms
    = the lowest width and tied rows by the U point. With a = 0.5 and |b| < a every log ratio is a difference of log
    biases b; group-varying biases make a bound straddle 0."""
    rows = dict(H18_ROWS)
    if case == 'mixed':     # ridge worse than bc (refuted); ps / psc straddle meanC (inconclusive); width lower
        rows.update(wridge=('vitl-W2401+ridge', 0.35), tps=('vitl-F9r101w+ps', None), tpsc=('vitl-F9r101w+psc', None))
    d = tmp_path / 'rows'
    for role, (lab, b) in rows.items():
        fn = _const(b) if b is not None else (lambda f, g, m: 0.25 + (0.15 if g == 0 else -0.05))
        _write_rows_g(d / f'{role}_dev', lab, fn)
    _write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', _const(0.0))
    _write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h18')
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    h = res['h18']
    assert res['experiment'] == 'VOD-E018' and not h['missing']
    assert all(v['registered'] is False for v in res['hypotheses'].values())      # H14 descriptive here
    comp = {(c['subject'], c['ref'], c['mode'], c['metric']): c for c in res['comparisons']}
    assert ('vitl-W2401+ridge', 'vitl-W2401', 'K', 'delta1') in comp
    if case == 'pass':
        assert h['H18a']['verdict'] == 'supported' and h['H18a']['point'] == pytest.approx(-0.20, abs=1e-6)
        assert h['H18b']['subject'] == 'vitl-F9r101w+psc' and h['H18b']['verdict'] == 'supported'
        assert h['H18b']['point'] == pytest.approx(-0.20, abs=1e-6) and h['H18b']['either_ub_below_0'] is True
        assert h['H18b']['each']['vitl-F9r101w+ps']['point'] == pytest.approx(-0.05, abs=1e-6)
        assert (h['H18c']['subject'], h['H18c']['ref'], h['H18c']['verdict']) == \
            ('vitl-F9r101w+psc', 'vitl-W2401+ridge', 'tied_lower')
        assert h['e017_arms'] == dict(width='vitl-W2401+ridge', tied='vitl-F9r101w+psc', rule=h['e017_arms']['rule'])
    else:
        assert h['H18a']['verdict'] == 'refuted'
        assert h['H18b']['verdict'] == 'inconclusive' and h['H18b']['either_ub_below_0'] is False
        assert h['e017_arms']['width'] == 'vitl-W2401' and h['H18c']['ref'] == 'vitl-W2401'
    report = (tmp_path / 'an' / 'report.txt').read_text()
    assert 'VOD-E018 hypotheses' in report and 'E017 width arm' in report
    # a missing row: reported, not estimable
    rc, s2 = _an(tmp_path, 'an2', '--rows', f'{d / "wbc_dev"},{d / "tmeanc_dev"}', '--controls', str(tmp_path / 'ctl'),
                 '--h18')
    h2 = s2['result']['h18']
    assert rc == 0 and h2['H18a']['verdict'] == 'not_estimable' and 'vitl-W2401+ridge' in h2['missing']


@pytest.mark.parametrize('case', ['pass', 'band', 'fail'])
def test_analyze_h17_verdicts_on_synthetic_rows(tmp_path, case):
    """H17a: the lower arm at u250 (point) is lower by paired UB < 0; H17b: the better arm's U log ratio vs L <= 0.20
    (point; log 1.20 reported too); H17c: each arm improves u100 -> u250 (UB < 0); slopes per 100 updates."""
    var = lambda base: (lambda f, g, m: base + (0.15 if g == 0 else -0.05))  # noqa: E731
    lv = dict(pass_=dict(W=(0.40, 0.25, 0.15), T=(0.45, 0.30, 0.10)),
              band=dict(W=(0.30, 0.22, 0.19), T=(0.40, 0.30, 0.30)),
              fail=dict(W=(0.30, 0.20, 'var'), T=(0.30, 0.20, 0.25)))['pass_' if case == 'pass' else case]
    d = tmp_path / 'rows'
    for arm, levels in lv.items():
        for tag, b in zip(('u0000', 'u0100', 'u0250'), levels):
            _write_rows_g(d / f'{arm}{tag}_dev', f'arm{arm}@{tag}', var(0.25) if b == 'var' else _const(b))
    _write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', _const(0.0))
    _write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h17',
                'armW@u0250,armT@u0250', *(('--draws', '10000') if case == 'pass' else ()))
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    h = res['h17']
    assert res['experiment'] == 'VOD-E017' and not h['missing']
    a, b, c = h['H17a'], h['H17b'], h['H17c']
    if case == 'pass':
        assert (a['subject'], a['ref'], a['verdict']) == ('armT@u0250', 'armW@u0250', 'supported')
        assert a['point'] == pytest.approx(-0.05, abs=1e-6) and h['better_arm'] == 'B'
        assert (b['verdict'], b['verdict_at_log_1_20']) == ('supported', 'supported')
        assert b['point'] == pytest.approx(0.10, abs=1e-6)
        assert c['verdict'] == 'supported'
        assert c['arms']['A']['slope_log_per_100_updates'] == pytest.approx(-0.10 / 1.5, abs=1e-6)
        assert c['arms']['B']['early_vs_zero']['point'] == pytest.approx(-0.15, abs=1e-6)
        assert h['registered'] is True and res['settings']['registered'] is True
        assert 'lead S0 trunk route' in h['uses'][0] and 'armT' in h['uses'][0] and 'size the GPU S0' in h['uses'][1]
    elif case == 'band':
        assert a['subject'] == 'armW@u0250' and a['verdict'] == 'supported'
        assert (b['verdict'], b['verdict_at_log_1_20']) == ('supported', 'refuted')
        assert (c['arms']['A']['verdict'], c['arms']['B']['verdict'], c['verdict']) == \
            ('supported', 'inconclusive', 'inconclusive')
    else:
        assert a['verdict'] == 'inconclusive' and h['uses'] == ['descriptive only (the analysis is not registered)']
        assert HA.hypotheses_h17({(x['subject'], x['ref'], x['mode'], x['metric']): dict(pooled=x)
                                  for x in res['comparisons']}, h['arms'], set(res['subjects']), 'vitl', 'vitb'
                                 )['uses'][0].endswith('both routes go forward to a GPU pilot')
        assert b['verdict'] == 'refuted'
        assert c['arms']['B']['verdict'] == 'refuted' and c['verdict'] == 'refuted'
    report = (tmp_path / 'an' / 'report.txt').read_text()
    assert 'VOD-E017 hypotheses' in report and 'H17c' in report


def test_e018_command_chain_end_to_end(planned, ridge_planned, tmp_path, monkeypatch):
    """The E018 chain on the tiny teacher: eval of the W-ridge plan with the three tied rows and the controls, eval of
    the W-bc plan with --no-controls, then analyze --rows of both eval directories with --h18 (same code identity)."""
    _fixed_memory(monkeypatch)
    root = tmp_path / 'exp'
    rc = run_cli(eval_argv(planned['manifest'], root, ridge_planned['plan'], '--tied', '--tied-rank', '3',
                           '--tied-metrics', 'meanC,ps,psc', '--name', 'ladder'),
                 {'vitl': planned['model'], 'vitb': tiny_moge(7)})
    assert rc == 0
    rc = run_cli(eval_argv(planned['manifest'], root, planned['plan'], '--no-controls', '--exp-id', 'VOD-E902',
                           '--name', 'wbc'), {'vitl': planned['model']})
    assert rc == 0
    a, b = root / 'VOD-E901_ladder', root / 'VOD-E902_wbc'
    assert [r['label'] for r in json.loads((a / 'summary.json').read_text())['result']['rows']] == \
        [f'vitl-W{KEEP}+ridge', 'vitl-F9r3w', 'vitl-F9r3w+ps', 'vitl-F9r3w+psc', 'vitl', 'vitb']
    roles = f'wbc=vitl-W{KEEP},wridge=vitl-W{KEEP}+ridge,tmeanc=vitl-F9r3w,tps=vitl-F9r3w+ps,tpsc=vitl-F9r3w+psc'
    rc = run_cli(['analyze', '--rows', f'{a},{b}', '--h18', roles, '--draws', '200', '--out', str(tmp_path / 'an')])
    res = json.loads((tmp_path / 'an' / 'summary.json').read_text())['result']
    assert rc == 0 and res['experiment'] == 'VOD-E018' and not res['h18']['missing']
    assert res['source']['code_mixed'] is False and len(set(res['source']['code_identities'].values())) == 1
    assert res['h18']['H18a']['verdict'] in ('supported', 'refuted', 'inconclusive')
    assert res['h18']['e017_arms']['width'] in (f'vitl-W{KEEP}', f'vitl-W{KEEP}+ridge')
    assert sorted(res['subjects']) == sorted(roles.replace('wbc=', '').replace('wridge=', '').replace(
        'tmeanc=', '').replace('tps=', '').replace('tpsc=', '').split(','))


# ------------------------------------------------------------------------------------------------------------------
# Track H2 review (VOD-E018 / E017): regression tests for the confirmed defects, plus tests that make vacuous
# assertions of the build fail on a broken implementation
# ------------------------------------------------------------------------------------------------------------------
# VOD-E020_wf_ps/rank_map.json (Amendment 17), entries copied verbatim (default_rank 101)
WF_PS_PAIRS = {'1-2': {'qkv': 15, 'proj': 0, 'fc1': 3, 'fc2': 11}, '3-4': {'qkv': 15, 'proj': 4, 'fc1': 32, 'fc2': 3},
               '5-6': {'qkv': 58, 'proj': 26, 'fc1': 88, 'fc2': 15}, '7-8': {'qkv': 64, 'proj': 51, 'fc1': 162, 'fc2': 47},
               '9-10': {'qkv': 83, 'proj': 164, 'fc1': 166, 'fc2': 51},
               '11-12': {'qkv': 130, 'proj': 181, 'fc1': 189, 'fc2': 86},
               '13-14': {'qkv': 140, 'proj': 'untie', 'fc1': 201, 'fc2': 131},
               '15-16': {'qkv': 152, 'proj': 'untie', 'fc1': 200, 'fc2': 120},
               '17-18': {'qkv': 163, 'proj': 164, 'fc1': 206, 'fc2': 101}}


def test_registered_wf_rank_map_is_the_amendment_17_row_with_the_registered_count(tmp_path):
    """Review fix (Amendment 17): the T-ps+wf map is pinned by its entry digest; with it the F9 r101 i3split+w ps tie
    must be 220,908,544 backbone parameters on ViT-L (the build check, as for the uniform tied rows), and its default
    label is the H18 role 'tpswf'."""
    p = tmp_path / 'rank_map.json'
    p.write_text(json.dumps(dict(default_rank=101, pairs=WF_PS_PAIRS, note='VOD-E020_wf_ps')))
    ns = argparse_ns(tied_metrics='ps', tied_rank_map=str(p))
    trm = HA.tied_rank_map(ns)
    assert trm['digest'] == HA.WF_PS_MAP_DIGEST
    spec = HA.tied_spec(ns, 24, 'ps', trm)
    T.check_rank_map_caps(spec, 1024, 4096)
    assert T.spec_trunk_params(spec, 1024, 4096, n_pos=1370, patch=14) == 220_908_544
    assert HA.expected_tied_vitl(spec) == HA.TIED_VITL_TRUNK
    assert HA.tied_label(spec) == HA.H18_DEFAULT_LABELS['tpswf'] == f'vitl-F9r101w+ps+rm{HA.WF_PS_MAP_DIGEST[:10]}'
    assert HA.tied_rank_map_deviations(trm, [(spec, 'x')], ns) == []
    other = dict(WF_PS_PAIRS, **{'1-2': {'qkv': 14, 'proj': 0, 'fc1': 3, 'fc2': 11}})
    p.write_text(json.dumps(dict(default_rank=101, pairs=other)))
    trm2 = HA.tied_rank_map(ns)
    spec2 = HA.tied_spec(ns, 24, 'ps', trm2)
    assert HA.expected_tied_vitl(spec2) is None and HA.tied_rank_map_deviations(trm2, [(spec2, 'x')], ns)


def _tiny_map(path: Path, pairs=None) -> str:
    path.write_text(json.dumps(dict(default_rank=3, pairs=pairs or {'1-2': {'qkv': 2, 'fc1': 5}, '3-4': {'proj': 0}},
                                    note='tiny')))
    _, entries, _ = T.load_rank_map(path)
    return T.rank_map_digest(entries)


def test_eval_registers_only_the_amendment_17_rank_map_row(planned, tmp_path, monkeypatch):
    """Review fix (Amendment 17): an eval whose only tied row is the ps tie with the registered rank map is registered
    (it was always labelled 'no rank map is registered', which also made any --rows analysis including it
    unregistered); the same map with another metric, or another map, remains a labelled deviation."""
    monkeypatch.setattr(HA, 'TOKENS', TOKENS)               # the tiny protocol stands in for 1200 tokens
    _fixed_memory(monkeypatch)
    dig = _tiny_map(tmp_path / 'wf.json')
    monkeypatch.setattr(HA, 'WF_PS_MAP_DIGEST', dig)
    monkeypatch.setattr(HA, 'WF_PS_MAP_DEFAULT_RANK', 3)
    lab = f'vitl-F9r3w+ps+rm{dig[:10]}'
    _tiny_map(tmp_path / 'other.json', {'1-2': {'qkv': 1}})
    for sub, metrics, mp, want in (('a', 'ps', 'wf.json', True), ('b', 'meanC,ps', 'wf.json', False),
                                   ('c', 'ps', 'other.json', False)):
        rc = run_cli(eval_argv(planned['manifest'], tmp_path / sub, planned['plan'], '--no-controls', '--tied',
                               '--tied-rank', '3', '--tied-metrics', metrics, '--tied-rank-map', str(tmp_path / mp)),
                     {'vitl': planned['model']})
        res = json.loads((tmp_path / sub / 'VOD-E901_heval' / 'summary.json').read_text())['result']
        assert rc == 0 and res['registered'] is want, (sub, res.get('deviations'))
        if sub == 'a':
            assert [r['label'] for r in res['rows']] == [f'vitl-W{KEEP}', lab]
            assert res['tied_rows'][lab]['rank_map']['registered'] is True
            assert res['rows'][1]['identity']['rank_map_digest'] == dig


def test_analyze_h18d_and_the_e017_tied_arm_include_t_ps_wf(tmp_path):
    """Review fix (Amendment 17): H18d T-ps+wf < T-ps (paired UB < 0) is read, and the E017 tied arm (and H18c's best
    tied row) is the lowest of T-meanC, T-ps, T-psc AND T-ps+wf. Without the T-ps+wf row H18d is not estimable and the
    row is listed as missing (the Amendment 15 'missing' list is unchanged)."""
    wf = HA.H18_DEFAULT_LABELS['tpswf']
    d = tmp_path / 'rows'
    for role, (lab, b) in dict(H18_ROWS, tpswf=(wf, 0.01)).items():
        _write_rows_g(d / f'{role}_dev', lab, _const(b))
    _write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', _const(0.0))
    _write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h18')
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    h = res['h18']
    assert not h['missing'] and not h['missing_a17'] and h['roles']['tpswf'] == wf
    assert (h['H18d']['subject'], h['H18d']['ref'], h['H18d']['verdict']) == (wf, 'vitl-F9r101w+ps', 'supported')
    assert h['H18d']['point'] == pytest.approx(-0.19, abs=1e-6)
    assert h['e017_arms']['tied'] == wf and h['H18c']['subject'] == wf
    assert h['H18c']['point'] == pytest.approx(-0.09, abs=1e-6)
    assert 'H18d' in (tmp_path / 'an' / 'report.txt').read_text()
    rc, s2 = _an(tmp_path, 'an2', '--rows', ','.join(str(d / f'{r}_dev') for r in H18_ROWS), '--controls',
                 str(tmp_path / 'ctl'), '--h18')
    h2 = s2['result']['h18']
    assert rc == 0 and not h2['missing'] and h2['missing_a17'] == [wf]
    assert h2['H18d']['verdict'] == 'not_estimable' and h2['e017_arms']['tied'] == 'vitl-F9r101w+psc'


def test_controls_refuse_a_row_written_under_another_protocol(planned, tmp_path, monkeypatch):
    """Review fix: controls() skipped any complete control row of the same code identity, so a smoke row (--limit 2)
    or a row of another manifest / teacher was returned as the complete control of a full read. The recorded row
    identity (teacher, code, protocol) must match, as read_backbone requires."""
    _fixed_memory(monkeypatch)
    teacher = TE.MoGeTeacher(tiny_moge(0))
    out = tmp_path / 'reads'
    opts = _api_opts(tmp_path)
    smoke = HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, limit=2,
                        **opts)
    assert smoke['vitl']['status'] == 'complete' and smoke['vitl']['n_ok'] == 2
    with pytest.raises(HA.ResumeRefused, match='row identity'):
        HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, **opts)
    again = HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)}, limit=2,
                        **opts)
    assert again['vitl']['skipped'] and again['vitb']['skipped']
    with pytest.raises(HA.ResumeRefused, match='row identity'):       # another vitb model under the same folder
        HA.controls(teacher, out, planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(8)}, limit=2, **opts)


def test_read_backbone_removes_teacher_eval_hooks_reads_in_eval_mode_and_checks_the_restore(planned, tmp_path,
                                                                                            monkeypatch):
    """teacher_eval's MemProbe hooks attach only on MPS, so on the CPU the build's 'no hook left' assertions held
    whatever read_backbone did. Here they are attached on the CPU too: read_backbone must remove exactly the hooks the
    read added (a caller's own hook stays), run the student in eval mode (a heal student's LoRA dropout must be off),
    and fail loudly if the teacher backbone's state changed during the read."""
    _fixed_memory(monkeypatch)
    monkeypatch.setattr(TE.MemProbe, 'attach',
                        lambda self, mods: setattr(self, 'handles', [m.register_forward_hook(self.sample)
                                                                     for m in mods]))
    model = tiny_moge(0)
    teacher = TE.MoGeTeacher(model)
    orig = HA.teacher_backbone(teacher)
    student = copy.deepcopy(orig).train()
    seen = []
    own = student.blocks[0].register_forward_pre_hook(lambda m, i: seen.append(m.training))
    r = HA.read_backbone(student, teacher=teacher, label='hooked', out_dir=tmp_path / 'reads',
                         manifest=planned['manifest'], device='cpu', tokens=TOKENS, limit=2, **_api_opts(tmp_path))
    assert r['status'] == 'complete' and seen and not any(seen)
    idj = json.loads((tmp_path / 'reads' / 'hooked_dev' / 'identity.json').read_text())
    assert idj['hooks_removed'] > 0
    assert list(student.blocks[0]._forward_pre_hooks) == [own.id] and not student.blocks[0]._forward_hooks
    assert not any(m._forward_hooks for m in student.modules())
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    assert student.training and all(m.training for m in student.modules())
    own.remove()
    # the teacher backbone changed during the read: refused after the restore
    real_run = TE.run

    def tamper(ns, teacher=None):
        with torch.no_grad():
            orig.blocks[1].mlp.fc2.weight.mul_(1.01)
        return real_run(ns, teacher=teacher)
    monkeypatch.setattr(TE, 'run', tamper)
    with pytest.raises(AssertionError, match='not restored'):
        HA.read_backbone(copy.deepcopy(orig), teacher=teacher, label='tampered', out_dir=tmp_path / 'reads',
                         manifest=planned['manifest'], device='cpu', tokens=TOKENS, limit=2, **_api_opts(tmp_path))
    assert HA.teacher_backbone(teacher) is orig


def test_ridge_plan_resume_reloads_the_saved_moments_and_reproduces_the_plans(planned, ridge_planned, tmp_path):
    """--save-moments: a --resume reloads the sha256-checked moments (no recollection) and gives exactly the
    uninterrupted run's plans; a changed moments file is recomputed, never trusted. Also: the second-order path reads
    only the RGB of the statistics frames (no depth label)."""
    root = tmp_path / 'exp'
    argv = plan_argv(planned['manifest'], root, '--criteria', 'flap,obs', '--bias-comp', 'ridge', '--save-moments',
                     '--ridge-grid', '1e-4,1e-2,inf')
    assert run_cli(argv + ['--max-minutes', '1e-6'], {'vitl': planned['model']}) == 0
    out = root / 'VOD-E900_hplan'
    assert json.loads((out / 'summary.json').read_text())['status'] == 'partial'
    calls = []
    orig = HA.collect_mlp_moments
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HA, 'collect_mlp_moments', lambda *a, **k: calls.append(1) or orig(*a, **k))
        assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 0
        s = json.loads((out / 'summary.json').read_text())
        meta = json.loads((out / 'moments_meta.json').read_text())
        assert s['status'] == 'complete' and meta['reloaded'] is True and not calls
        ref = ridge_planned['summary']['result']
        assert [(r['name'], r['rel_mean'], r['digest']) for r in s['result']['plans']] == \
            [(r['name'], r['rel_mean'], r['digest']) for r in ref['plans']]
        p = Path(meta['path'])
        b = bytearray(p.read_bytes())
        b[-100] ^= 1
        p.write_bytes(bytes(b))
        assert run_cli(argv + ['--resume'], {'vitl': planned['model']}) == 0
        assert calls == [1] and 'reloaded' not in json.loads((out / 'moments_meta.json').read_text())


def test_second_order_plan_never_touches_depth_labels(tmp_path, monkeypatch):
    manifest = write_cohort(tmp_path / 'cohort')
    probe = np.load(next((tmp_path / 'cohort').glob('*.npz')))
    cls = type(probe)
    probe.close()
    seen = []
    orig = cls.__getitem__
    cohort = str((tmp_path / 'cohort').resolve())

    def spy(self, key):         # cohort frame files only (the run's own plan / ridge / statistics npz are not labels)
        if str(Path(getattr(self.fid, 'name', '') or '').resolve()).startswith(cohort):
            seen.append(key)
        return orig(self, key)
    monkeypatch.setattr(cls, '__getitem__', spy)

    def boom(*a, **k):
        raise AssertionError('a label reader was called by plan')
    for mod, name in ((TE, 'load_frame'), (TE, 'prepare_frame'), (P, 'load_npz'), (P, 'patch_targets')):
        monkeypatch.setattr(mod, name, boom)
    argv = plan_argv(manifest, tmp_path / 'exp', '--criteria', 'flap,obs', '--allocations', 'uniform',
                     '--bias-comp', 'ridge', '--ridge-grid', '1e-4,inf')
    assert run_cli(argv, {'vitl': tiny_moge()}) == 0
    s = json.loads((tmp_path / 'exp' / 'VOD-E900_hplan' / 'summary.json').read_text())
    assert s['status'] == 'complete' and s['result']['experiment'] == 'VOD-E018'
    assert seen and set(seen) == {'rgb'}


def test_read_backbone_and_controls_return_the_failure_reason(planned, tmp_path, monkeypatch):
    """Review fix (cross-track contract): heal records res.get('error') or res.get('detail') of every harness read in
    harness_reads.csv, but a failed read returned neither (the reason was only in identity.json)."""
    _fixed_memory(monkeypatch)
    model = tiny_moge(0)
    teacher = TE.MoGeTeacher(model)
    monkeypatch.setattr(TE, 'run', lambda ns, teacher=None: (_ for _ in ()).throw(RuntimeError('boom-read')))
    r = HA.read_backbone(copy.deepcopy(HA.teacher_backbone(teacher)), teacher=teacher, label='boom',
                         out_dir=tmp_path / 'reads', manifest=planned['manifest'], device='cpu', tokens=TOKENS,
                         **_api_opts(tmp_path))
    assert r['status'] == 'failed' and 'boom-read' in r['error']
    c = HA.controls(teacher, tmp_path / 'reads', planned['manifest'], 'cpu', TOKENS, models={'vitb': tiny_moge(7)},
                    **_api_opts(tmp_path))
    assert c['vitl']['status'] == c['vitb']['status'] == 'failed' and 'boom-read' in c['vitb']['error']


def test_analyze_h17_issues_no_route_use_when_a_final_read_is_missing(tmp_path):
    """Review fix: with one arm's u250 read missing, H17a is not estimable, yet the registered use said 'H17a does not
    hold: both routes go forward to a GPU pilot', a route decision taken on a read that does not exist."""
    d = tmp_path / 'rows'
    for arm, levels in dict(W=(0.40, 0.25, 0.15), T=(0.45, 0.30, None)).items():
        for tag, b in zip(('u0000', 'u0100', 'u0250'), levels):
            if b is not None:
                _write_rows_g(d / f'{arm}{tag}_dev', f'arm{arm}@{tag}', _const(b))
    _write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', _const(0.0))
    _write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h17',
                'armW@u0250,armT@u0250', '--draws', '10000')
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    h = res['h17']
    assert h['registered'] is True and h['missing'] == ['armT@u0250']
    assert h['H17a']['verdict'] == 'not_estimable' and h['better_arm'] is None
    assert 'GPU pilot' not in h['uses'][0] and 'not estimable' in h['uses'][0] and 'armT@u0250' in h['uses'][0]


def test_analyze_h18_marks_an_e017_arm_chosen_without_all_candidates_as_provisional(tmp_path):
    """Review fix: the registered E017 arm choice is the lowest of ALL candidate rows (width: W-bc, W-ridge; tied:
    T-meanC, T-ps, T-psc, T-ps+wf). With a candidate not read, the arm was still announced as the E017 arm; it is now
    marked provisional and names the rows not read (the arms themselves are unchanged)."""
    d = tmp_path / 'rows'
    for role in ('wbc', 'tmeanc', 'tps', 'tpsc'):
        lab, b = H18_ROWS[role]
        _write_rows_g(d / f'{role}_dev', lab, _const(b))
    _write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', _const(0.0))
    _write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', _const(0.15))
    rc, s = _an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h18')
    h = s['result']['h18']
    assert rc == 0 and h['e017_arms']['width'] == 'vitl-W2401' and h['e017_arms']['tied'] == 'vitl-F9r101w+psc'
    assert 'provisional' in h['uses'][0] and 'vitl-W2401+ridge' in h['uses'][0]
    assert 'provisional' in h['uses'][1] and HA.H18_DEFAULT_LABELS['tpswf'] in h['uses'][1]


def test_e018_chain_with_the_amendment_17_row_is_registered_end_to_end(planned, ridge_planned, tmp_path, monkeypatch):
    """The amended E018 chain: ladder eval (W-ridge plan; T-meanC / T-ps / T-psc; controls), then the W-bc eval of the
    E014-style plan WITH the T-ps+wf row (--tied-metrics ps --tied-rank-map <registered map>, --no-controls; same
    statistics frames), then analyze --rows of both with --h18: no duplicate label, every H18 row read (H18d
    estimable), and the analysis is registered."""
    monkeypatch.setattr(HA, 'TOKENS', TOKENS)               # the tiny protocol stands in for 1200 tokens
    _fixed_memory(monkeypatch)
    dig = _tiny_map(tmp_path / 'wf.json')
    monkeypatch.setattr(HA, 'WF_PS_MAP_DIGEST', dig)
    monkeypatch.setattr(HA, 'WF_PS_MAP_DEFAULT_RANK', 3)
    root = tmp_path / 'exp'
    assert run_cli(eval_argv(planned['manifest'], root, ridge_planned['plan'], '--tied', '--tied-rank', '3',
                             '--tied-metrics', 'meanC,ps,psc', '--name', 'ladder'),
                   {'vitl': planned['model'], 'vitb': tiny_moge(7)}) == 0
    assert run_cli(eval_argv(planned['manifest'], root, planned['plan'], '--no-controls', '--exp-id', 'VOD-E902',
                             '--name', 'wbc', '--tied', '--tied-rank', '3', '--tied-metrics', 'ps', '--tied-rank-map',
                             str(tmp_path / 'wf.json')), {'vitl': planned['model']}) == 0
    a, b = root / 'VOD-E901_ladder', root / 'VOD-E902_wbc'
    for d in (a, b):
        assert json.loads((d / 'summary.json').read_text())['result']['registered'] is True
    ra, rb = (json.loads((d / 'summary.json').read_text())['result'] for d in (a, b))
    assert ra['tied_rows']['vitl-F9r3w+ps']['stats_sha256'] == rb['tied_rows'][f'vitl-F9r3w+ps+rm{dig[:10]}'][
        'stats_sha256']                                     # the same statistics frames in both invocations
    roles = (f'wbc=vitl-W{KEEP},wridge=vitl-W{KEEP}+ridge,tmeanc=vitl-F9r3w,tps=vitl-F9r3w+ps,tpsc=vitl-F9r3w+psc,'
             f'tpswf=vitl-F9r3w+ps+rm{dig[:10]}')
    rc = run_cli(['analyze', '--rows', f'{a},{b}', '--h18', roles, '--out', str(tmp_path / 'an')])
    res = json.loads((tmp_path / 'an' / 'summary.json').read_text())['result']
    h = res['h18']
    assert rc == 0 and not h['missing'] and not h['missing_a17'] and res['settings']['registered'] is True
    assert h['H18d']['verdict'] != 'not_estimable' and h['H18d']['subject'] == f'vitl-F9r3w+ps+rm{dig[:10]}'
    assert h['e017_arms']['tied'] in roles and 'provisional' not in ' '.join(h['uses'])
