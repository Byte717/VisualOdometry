"""Small synthetic regressions; no external access."""
from research_reset.prep.net import RangeFile


def test_adjacent_zip_members_across_partial_block():
    class Local:
        blob = bytes(range(30))

        def size_of(self, url):
            return len(self.blob)

        def get_range(self, url, start, end):
            return self.blob[start:end]

    fp = RangeFile(Local(), 'test')
    fp.BLOCK = 8
    assert fp.read(13) == Local.blob[:13]
    assert len(fp._cache[1]) == 8
    assert fp.read(12) == Local.blob[13:25]
    fp.seek(14)
    assert fp.read() == Local.blob[14:]


def test_manifest_and_learning_order():
    from .learn import order
    from .cache import rows
    r = rows()
    a, p, d = order(r, 61)
    b, q, e = order(r, 73)
    assert len(a) == len(set(a)) == 160 and p == q and d == e
    assert a != b and set(a) == set(b)
    scene = lambda i: (r[i]['dataset'], r[i]['scene'])
    assert not set(map(scene, a)).intersection(map(scene, d))
    assert len(set(map(scene, p))) == 32 == len(p) and len(d) == 128
    assert all(len(set(map(scene, a[j:j+40]))) == 40 for j in range(0, 160, 40))


def test_common_and_native_scale_metrics():
    import math
    import pytest
    import torch
    from .score import metrics
    z = torch.ones(10, 10)
    d = 2*z
    d[:2] = 4.
    common = d == 2
    rec = metrics(d, z, common, z.bool(), False)
    assert rec['valid'] == 80 and rec['native_valid'] == 100
    assert rec['raw'] == 1. and rec['aligned'] == 0 and rec['edge_f1'] is None
    assert rec['scale'] == pytest.approx(math.log(2))
    assert rec['native_raw'] == pytest.approx(1.4)


def test_scene_exclusion_precedes_dev_selection(tmp_path):
    from research_reset.evaluation.dev_eval import dev_frames
    for family in ('one', 'two'):
        (tmp_path/family).mkdir()
        (tmp_path/family/'.index.dev.txt').write_text('v1/f1\nv1/f2\nv2/f1\n')
    frames = dev_frames(tmp_path, ['one', 'two'], 3, exclude_groups=['one/v1', 'two/v2'])
    assert sorted(frames) == ['one/v2/f1', 'two/v1/f1', 'two/v1/f2']


def test_gpu_control_budget_and_backbone(monkeypatch):
    import json
    from .gpu import build, HERE
    from research_reset.training.run_experiment import primary_checkpoint, choose_tier, build_cfg
    from research_reset.training import preflight
    monkeypatch.setenv('RR_CKPT_VITL', '/staged/large.pt')
    for stage in ('short', 'extend'):
        cfg = build(stage, json.loads((HERE/'gpu.json').read_text()))
        assert primary_checkpoint(cfg, {'ckpt': 'base.pt'}) == '/staged/large.pt'
        assert len(cfg['eval']['exclude_groups']) == 72
        assert cfg['training']['num_tokens_range'] == [1728, 1728]
        assert build_cfg(cfg, 'L_high', 0, 80, {}, '', 1, 8, True, 'fp32')['model']['num_tokens_range'] == [3456]*2
        times = {'B1': 2, 'L_high': 4, 'XL_DA_concat': 5, 'XL_capacity_concat': 2.2}
        pf = {'throughput': {'step_s': times}, 'eval_s': 10}
        plan = choose_tier(cfg, pf, cfg['budget']['max_hours'], .2, 'auto')
        assert len(plan['runs']) == 5*len(cfg['seeds'])
        steps = {x['arm']: x['steps'] for x in plan['runs']}
        assert steps['equal_XL_DA_concat'] * 2 == steps['XL_DA_concat'] * 5
        assert not choose_tier(cfg, pf, .01, .2, 'auto')['fits']


def test_selected_pretrained_gpu_arm_on_cpu():
    import json
    import pytest
    import torch
    from .assets import WEIGHTS, TEMP, setup
    from .gpu import build, HERE
    from ..model import ma
    from research_reset.training.run_experiment import build_cfg
    from research_reset.training.trainer import build_model
    if not (TEMP/'src/depth_anything_3').is_dir() or not (WEIGHTS/'da3').is_file():
        pytest.skip('Staged DA3 code and checkpoint required')
    setup()
    cfg = build('short', json.loads((HERE/'gpu.json').read_text()))
    rgb = torch.rand(1, 3, 84, 112)
    expected = None
    for arm in ('B1', 'XL_capacity_concat', 'XL_DA_concat'):
        one = build_cfg(cfg, arm, 0, 80, {}, str(ma.CHECKPOINTS['moge2_vitl']), 1, 8, True, 'fp32')
        model, _ = build_model(one, 'cpu')
        blocks = model.encoder.backbone.blocks
        assert len(blocks) == 24 and [b.attn.qkv.weight.requires_grad for b in blocks] == [False]*20+[True]*4
        outputs = model.train()(rgb, 48)
        if expected is None:
            expected = {k: v.detach().clone() for k, v in outputs.items()}
            controls = {k for k, p in model.named_parameters() if p.requires_grad}
        else:
            assert controls == {k for k, p in model.named_parameters() if p.requires_grad and not k.startswith('adapter.')}
            for k in expected:
                torch.testing.assert_close(outputs[k], expected[k], rtol=0., atol=0.)
            assert sum(p.numel() for p in model.adapter.parameters()) == 414560
            (outputs['points'].abs().mean()+outputs['metric_scale'].log().mean()).backward()
            assert blocks[-1].attn.qkv.weight.grad.norm() > 0
            assert model.adapter.geometry.weight.grad.norm() > 0
        del outputs, blocks, model
