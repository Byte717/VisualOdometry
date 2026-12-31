"""VOD-E021 head re-fit (research_reset/vodepth/headfit.py; VOD-PREREG Amendment 19) on a tiny synthetic MoGe-2 teacher.

The world is test_e017_contract's (tiny cohort with dev_select intrinsics, faked weight loading through
teacher_eval.resolve_weights / moge_adapter.load_moge2, teacher_eval dumps and memory readings inside tmp_path, assets off)
with one change: the tiny teacher also has a normal head (MoGe-2 ViT-L has one), so every loss term is exercised. The
harness contract (load_teacher, read_model, controls, analyze) is the real one. CPU only, no real weights, no download.
Run: source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest
     research_reset/vodepth/tests/test_headfit.py -q
"""
import ast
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_heal as TH  # noqa: E402  (tiny MoGe-2 model helpers, the heal CLI helper; no tests imported)
import test_e017_contract as TC  # noqa: E402  (tiny cohort with intrinsics, the sign-fixed tiny teacher)
import test_harness as THA  # noqa: E402  (synthetic row writer for the analyze verdict test)
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import headfit as HF  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402

TOK = TC.TOK
SEEDS = TC.SEEDS
KEYS = TC.KEYS
VOLATILE = THA.VOLATILE


def tiny_teacher_n(seed):
    """test_e017_contract.tiny_teacher(seed) plus a normal head (seeded, global RNG untouched)."""
    m = TC.tiny_teacher(seed)
    ma.add_pinned_moge()
    from moge.model.modules.conv_stack import ConvStack
    with torch.random.fork_rng():
        torch.manual_seed(1000 + seed)
        m.normal_head = ConvStack(**TH._moge_stack(TH.DIM, 3))
        m.normal_head.fp32_output_projection = True
    return m.float().eval().requires_grad_(False)


@pytest.fixture()
def hw(tmp_path, monkeypatch):
    for key in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE', 'RR_CKPT_VITL', 'RR_CKPT_VITB'):
        monkeypatch.setenv(key, 'x')
    for mod in (P, H, HA, HF):
        monkeypatch.setattr(mod, 'USE_ASSETS', False)
    monkeypatch.setattr(P, 'SCRATCH', tmp_path / 'scratch')
    monkeypatch.setattr(P, 'DEFAULT_L', ())
    monkeypatch.setattr(P, 'DEFAULT_B', ())
    monkeypatch.delenv('VOD_DINOV2_L', raising=False)
    monkeypatch.delenv('VOD_DINOV2_B', raising=False)
    monkeypatch.setattr(TE, 'DUMP_ROOT', tmp_path / 'dumps')
    monkeypatch.setattr(TE, 'mac_memory', lambda: (100.0, 50))
    monkeypatch.setattr(P, 'mac_memory', lambda: (100.0, 50))
    man = TC._cohort_k(tmp_path)
    (tmp_path / 'exp').mkdir()
    recs, loads = {}, []
    for key, name in KEYS.items():
        f = tmp_path / f'{name}_tiny.pt'
        torch.save(tiny_teacher_n(SEEDS[name]).state_dict(), f)
        sha = H.sha256_file(f)
        recs[key] = dict(path=str(f), sha256=sha, expected_sha256=sha, source='test: fake resolve_weights')

    def fake_resolve_weights(model, weights, expect):
        assert weights is None and expect == 'pinned', (model, weights, expect)
        return dict(recs[model])

    def fake_load_moge2(name, device='cpu', verify=False):
        m = tiny_teacher_n(99)
        key = {v: k for k, v in KEYS.items()}[name]
        m.load_state_dict(torch.load(recs[key]['path'], map_location='cpu', weights_only=True), strict=True)
        loads.append((name, str(device)))
        m = m.to(device).eval()
        return m, dict(name=name, path=recs[key]['path'], params=sum(p.numel() for p in m.parameters()), sha256=None)

    monkeypatch.setattr(TE, 'resolve_weights', fake_resolve_weights)
    monkeypatch.setattr(ma, 'load_moge2', fake_load_moge2)
    return dict(tmp=tmp_path, man=man, exp=tmp_path / 'exp', recs=recs, loads=loads)


def _plan(w, kind='bc', keep=TH.W_KEEP):
    """A real harness `plan` on the tiny teacher (injected, as test_e017_contract._width_plan, but with this world's
    normal-head teacher; the plan identity is then 'injected:<backbone sha256>', the loaded teacher's backbone)."""
    root = w['tmp'] / 'hplans'
    argv = ['plan', '--manifest', str(w['man']), '--tokens', str(TOK), '--device', 'cpu', '--n-images', '4',
            '--pool', '4', '--fid-n-images', '4', '--keep', str(keep), '--allocations', 'uniform,global',
            '--exp-id', 'VOD-E921', '--name', f'wplan_{kind}{keep}', '--experiments-root', str(root), '--scratch',
            str(root / 'scratch'), '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', *TC.PLANS[kind]]
    assert HA.execute(HA.build_parser().parse_args(argv), argv, {'vitl': tiny_teacher_n(SEEDS['moge2_vitl'])}) == 0
    return root / f'VOD-E921_wplan_{kind}{keep}'


def _hf(w, name, *subjects, updates=4, reads='0,2,4', extra=()):
    d = w['exp'] / name
    argv = ['headfit', 'run', '--exp-dir', str(d), '--manifest', str(w['man']), '--device', 'cpu', '--tokens', str(TOK),
            '--updates', str(updates), '--reads', reads, '--batch', '2', '--lr', '1e-3', '--cache-root',
            str(w['tmp'] / 'hfcache'), '--min-free-pct', '-1', '--max-swap-growth-mib', '-1', '--min-disk-free-gb', '0',
            '--log-every', '1', *[x for s in subjects for x in ('--subject', s)], *extra]
    return HF.main(len(argv), *argv), d


def _csv(path):
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def _summary(d):
    return json.loads((d / 'summary.json').read_text())


def _rows_equal(a: Path, b: Path) -> bool:
    ra, rb = _csv(a / 'per_image.csv'), _csv(b / 'per_image.csv')
    cols = [c for c in ra[0] if c not in VOLATILE]
    return len(ra) == len(rb) and [[r[c] for c in cols] for r in ra] == [[r[c] for c in cols] for r in rb]


def _dump_dir(row: Path) -> Path:
    return Path(json.loads((row / 'config.json').read_text())['dump_dir'])


def _gt_spy(monkeypatch):
    """Records every label read (teacher_eval.load_frame, p1.load_npz / patch_targets, heal.select_probe) with the
    harness read it happened in (None outside harness.read_model / controls)."""
    calls, state = [], dict(read=None)
    for mod, name in ((TE, 'load_frame'), (P, 'load_npz'), (P, 'patch_targets'), (H, 'select_probe')):
        orig = getattr(mod, name)

        def spy(*a, _orig=orig, _name=name, **k):
            rec = a[0] if a and isinstance(a[0], dict) else {}
            calls.append(dict(fn=_name, read=state['read'], role=rec.get('role') or rec.get('split'), id=rec.get('id')))
            return _orig(*a, **k)
        monkeypatch.setattr(mod, name, spy)
    for name in ('read_model', 'controls'):
        orig = getattr(HA, name)

        def wrap(*a, _orig=orig, _name=name, **k):
            state['read'] = k.get('label', _name)
            try:
                return _orig(*a, **k)
            finally:
                state['read'] = None
        monkeypatch.setattr(HA, name, wrap)
    return calls


# ----------------------------------------------------------------------------------------------------------------------
# Unit level: head forward, loss, heads set, frozen trunk, firewall, caches
# ----------------------------------------------------------------------------------------------------------------------
def test_head_forward_is_decode_before_resize_and_remap_and_the_loss_is_zero_at_equality():
    """head_forward on the encode_layers taps, resized and remapped, IS moge_adapter.decode (bit for bit); the raw points
    channel 2 is log z (remap 'exp'); every loss term is exactly 0 with exactly zero gradients at equality, the mask
    term is the Bernoulli KL and the normal term 1 - cos."""
    m = tiny_teacher_n(0)
    x = TH._rgb01(3)
    enc = ma.encode(m, x, TOK)
    dec = ma.decode(m, enc)
    tr = HF.trunk_outputs(m, m.encoder.backbone, x, TOK)
    heads_t = HF.Heads(m, copy_modules=False)
    out = HF.head_forward(heads_t, [t[None] for t in tr['taps']], tr['cls'][None], tr['image_hw'])
    h, w = tr['image_hw']
    f = HF.head_grid_factor(heads_t)
    assert f == 16 and tuple(out['points'].shape[-2:]) == (f * tr['grid'][0], f * tr['grid'][1])
    up = {k: F.interpolate(out[k], (h, w), mode='bilinear', align_corners=False) for k in ('points', 'mask', 'normal')}
    assert torch.equal(m._remap_points(up['points'].permute(0, 2, 3, 1)), dec['points'])
    assert torch.equal(up['mask'].squeeze(1).sigmoid(), dec['mask'])
    assert torch.equal(F.normalize(up['normal'].permute(0, 2, 3, 1), dim=-1), dec['normal'])
    assert torch.equal(out['log_scale'], dec['log_scale'])
    assert heads_t.remap_output == 'exp'
    assert torch.allclose(up['points'][:, 2].exp(), dec['points'][..., 2], rtol=1e-6)     # raw channel 2 = log z
    # loss at equality: exactly 0, gradient exactly 0
    heads = HF.Heads(m).requires_grad_(True)
    tgt = {k: v.detach() for k, v in out.items()}
    o2 = HF.head_forward(heads, [t[None] for t in tr['taps']], tr['cls'][None], tr['image_hw'])
    terms = HF.frame_losses(o2, tgt)
    assert set(terms) == set(HF.LOSS_TERMS) and all(float(v) == 0.0 for v in terms.values())
    HF.weighted(terms, {k: 1.0 for k in HF.LOSS_TERMS}).backward()
    assert all(p.grad is None or not p.grad.any() for p in heads.parameters())
    # definitions on a perturbed output
    o3 = {k: (v + 0.3 * torch.randn(v.shape, generator=torch.Generator().manual_seed(1))) for k, v in tgt.items()}
    t3 = HF.frame_losses(o3, tgt)
    pt, ps = torch.sigmoid(tgt['mask']), torch.sigmoid(o3['mask'])
    kl = (pt * (pt.log() - ps.log()) + (1 - pt) * ((1 - pt).log() - (1 - ps).log())).mean()
    assert float(t3['mask']) == pytest.approx(float(kl), rel=1e-4, abs=1e-7) and float(t3['mask']) > 0
    cos = (F.normalize(o3['normal'], dim=1) * F.normalize(tgt['normal'], dim=1)).sum(1)
    assert float(t3['normal']) == pytest.approx(float((1 - cos).mean()), rel=1e-5)
    assert float(t3['points']) == pytest.approx(float((o3['points'] - tgt['points']).abs().mean()))
    assert float(t3['scale']) == pytest.approx(float((o3['log_scale'] - tgt['log_scale']).abs().mean()))


def test_heads_are_everything_outside_the_backbone_and_the_trunk_stays_frozen():
    """Trainable count = model - backbone, derived from the module (ViT-L constant: 330,901,544 - 304,368,640); the
    names are harness.head_param_names; a training step leaves every trunk parameter without a gradient and unchanged."""
    assert HF.VITL_HEADS == 330_901_544 - 304_368_640 == 26_532_904
    m = tiny_teacher_n(0)
    heads = HF.Heads(m)
    info = HF.check_heads(heads, m)
    bb = m.encoder.backbone
    want = sum(p.numel() for n, p in m.named_parameters() if not n.startswith('encoder.backbone.'))
    assert info['params'] == want == HA.count_params(m) - HA.count_params(bb) > 0
    assert set(HF.model_name(n) for n, _ in heads.named_parameters()) == set(HA.head_param_names(m))
    assert info['modules'] == ['encoder.output_projections', 'neck', 'points_head', 'normal_head', 'mask_head',
                               'scale_head'] and info['is_vitl'] is False
    # a trunk whose parameters WOULD take gradients: none flows into it, nothing of it changes
    sbb = HF.backbone_with_blocks(bb, [b for b in bb.blocks]).requires_grad_(True)
    before = HA.backbone_digest(sbb)
    heads.requires_grad_(True)
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-3, weight_decay=0.0)
    x = TH._rgb01(4)
    tr = HF.trunk_outputs(m, sbb, x, TOK)
    tgt = {k: v.detach() for k, v in HF.head_forward(HF.Heads(tiny_teacher_n(1)), [t[None] for t in tr['taps']],
                                                     tr['cls'][None], tr['image_hw']).items()}
    loss = HF.weighted(HF.frame_losses(HF.head_forward(heads, [t[None] for t in tr['taps']], tr['cls'][None],
                                                       tr['image_hw']), tgt), {k: 1.0 for k in HF.LOSS_TERMS})
    loss.backward()
    opt.step()
    assert all(p.grad is None for p in sbb.parameters()) and HA.backbone_digest(sbb) == before
    assert m.encoder.backbone is bb and HF.heads_digest(heads) != HF.heads_digest(HF.Heads(m, copy_modules=False))
    # activation checkpointing (--head-checkpoint on) changes memory only: outputs and gradients are bit-identical
    grads = []
    for ck in (False, True):
        hc = HF.Heads(tiny_teacher_n(2)).requires_grad_(True)
        o = HF.head_forward(hc, [t[None] for t in tr['taps']], tr['cls'][None], tr['image_hw'], checkpoint=ck)
        HF.weighted(HF.frame_losses(o, tgt), {k: 1.0 for k in HF.LOSS_TERMS}).backward()
        grads.append(({k: v.detach().clone() for k, v in o.items()}, {n: q.grad.clone() for n, q in hc.named_parameters()}))
    assert all(torch.equal(grads[0][0][k], grads[1][0][k]) for k in grads[0][0])
    assert grads[0][1].keys() == grads[1][1].keys() and all(torch.equal(grads[0][1][n], grads[1][1][n])
                                                            for n in grads[0][1])
    # buffers outside the backbone would be refused
    m2 = tiny_teacher_n(0)
    m2.neck.register_buffer('running', torch.zeros(1))
    with pytest.raises(ValueError, match='buffers'):
        HF.Heads(m2)


def test_firewall_refuses_dev_frames_group_overlap_and_misfiled_buckets(hw, tmp_path):
    train, info = HF.load_train_frames(hw['man'])
    dev = P.load_frames(hw['man'], None, None, ['dev_select'], None, P.SALT, None, [])
    assert info['n_train'] == 8 and info['n_dev_select'] == 12 and len(train) == 8
    planted = P.Frame(id=dev[0].id, path=dev[0].path, dataset=dev[0].dataset, group=dev[0].group, bucket=dev[0].bucket,
                      role='train')
    with pytest.raises(HF.FirewallError, match='not train-bucket'):      # a dev frame relabelled train (bucket 80-89)
        HF.check_firewall(train + [planted], dev)
    with pytest.raises(HF.FirewallError, match='share groups'):          # a dev_select frame of a train group
        HF.check_firewall(train, dev + [P.Frame(id='x', path=train[0].path, dataset=train[0].dataset,
                                                group=train[0].group, bucket=train[0].bucket, role='dev_select')])
    with pytest.raises(HF.FirewallError, match='share frame ids'):
        HF.check_firewall(train, [P.Frame(id=train[0].id, path=train[0].path, dataset='Other', group='zz',
                                          bucket=None, role='dev_select')])
    wrong = P.Frame(id=train[0].id, path=train[0].path, dataset=train[0].dataset, group=train[0].group,
                    bucket=(int(train[0].bucket) + 1) % 80, role='train')
    with pytest.raises(HF.FirewallError, match='not train-bucket'):      # manifest bucket != recomputed
        HF.check_firewall([wrong], dev)
    # the CLI refuses a planted manifest before loading any model or writing any read / cache
    recs = [json.loads(line) for line in hw['man'].read_text().splitlines()]
    k = next(i for i, r in enumerate(recs) if r['role'] == 'dev_select')
    recs[k] = dict(recs[k], role='train', split='train')
    bad = hw['tmp'] / 'planted.jsonl'
    bad.write_text('\n'.join(json.dumps(r) for r in recs))
    hw['man'] = bad
    rc, d = _hf(hw, 'VOD-E9F1_planted', 'vitl')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'FirewallError' in s['error']
    assert not (d / 'reads').exists() and not (hw['tmp'] / 'hfcache').exists() and hw['loads'] == []


def test_cache_verification_refuses_changed_files_and_other_identities(tmp_path):
    c = HF.FrameCache(tmp_path / 'c', 'trunk', dict(subject='SW-x', n=1))
    c.write('f1', dict(taps=np.ones((2, 3, 1, 1), np.float32), cls=np.zeros(3, np.float32)))
    c.finish(['f1'])
    assert HF.FrameCache(tmp_path / 'c', 'trunk', dict(subject='SW-x', n=1)).verify(['f1']) > 0
    with pytest.raises(HF.Refused, match='another identity'):
        HF.FrameCache(tmp_path / 'c', 'trunk', dict(subject='SW-y', n=1))
    p = tmp_path / 'c' / c.meta['files']['f1']['file']
    np.savez(p, taps=np.zeros((2, 3, 1, 1), np.float32), cls=np.zeros(3, np.float32))
    with pytest.raises(HF.Refused, match='missing or changed'):
        HF.FrameCache(tmp_path / 'c', 'trunk', dict(subject='SW-x', n=1)).verify(['f1'])
    with pytest.raises(ValueError, match='not inside'):
        HF.safe_remove(tmp_path / 'c', tmp_path / 'c' / 'sub')


def test_weights_rule_and_schedule():
    assert HF.weights_rule(None, 'auto')['applied'] == 'unit'
    w = HF.weights_rule(dict(points=0.5, mask=0.02, scale=0.1, normal=0.3), 'auto')
    assert w['applied'] == 'unit' and w['ratio'] == pytest.approx(25.0)
    w = HF.weights_rule(dict(points=0.5, mask=0.001, scale=0.1, normal=0.0), 'auto')
    assert w['applied'] == 'scaled' and w['weights'] == dict(points=1.0, mask=pytest.approx(100.0),
                                                             scale=pytest.approx(5.0), normal=1.0)     # clipped at R
    w = HF.weights_rule(dict(points=0.01, mask=0.02, scale=2.0), 'auto')
    assert w['weights'] == dict(points=1.0, mask=pytest.approx(0.5), scale=pytest.approx(0.01), normal=1.0)
    assert HF.weights_rule(dict(points=1.0, mask=1e-6), 'unit')['weights'] == {k: 1.0 for k in HF.LOSS_TERMS}
    assert HF.lr_at(1, 1e-4, 1000) == 1e-4 and HF.lr_at(501, 1e-4, 1000) == pytest.approx(5e-5)
    assert 0 < HF.lr_at(1000, 1e-4, 1000) < 1e-9
    # (review) the frame total is sum_k w_k term_k over the terms present, in LOSS_TERMS order
    terms = {k: torch.tensor(v) for k, v in dict(points=0.5, mask=0.25, scale=2.0, normal=0.125).items()}
    wk = dict(points=1.0, mask=4.0, scale=0.5, normal=8.0)
    assert float(HF.weighted(terms, wk)) == 0.5 + 1.0 + 1.0 + 1.0
    assert float(HF.weighted({k: v for k, v in terms.items() if k != 'normal'}, wk)) == 2.5
    # (review) registered knobs -> no deviation; every other value is recorded as one
    base = ['run', '--exp-dir', 'x', '--manifest', 'm', '--subject', 'vitl']
    assert HF.deviations_of(HF.build_parser().parse_args(base)) == []
    dev = HF.deviations_of(HF.build_parser().parse_args(base + ['--updates', '20', '--reads', '0,10,20', '--batch',
                                                                '2', '--loss-weights', 'unit', '--seed', '1']))
    assert dev == ['--updates 20 (registered 1000)', '--batch 2 (registered 4)', '--seed 1 (registered 0)',
                   '--loss-weights unit (registered auto)', '--reads 0,10,20 (registered 0,250,1000)']


def test_plan_of_another_teacher_is_refused(tmp_path):
    """(review) a width / tied subject's plan must have been made for THIS teacher: its recorded identity is the loaded
    teacher's ('sha256:<weights>') or the same backbone injected ('injected:<backbone sha256>')."""
    m = tiny_teacher_n(0)
    t = types.SimpleNamespace(m=m, harness_record=dict(identity='sha256:abc'))
    digest = HA.backbone_digest(m.encoder.backbone)
    for ident, ok in (('sha256:abc', True), (f'injected:{digest}', True), ('sha256:other', False),
                      ('injected:' + '0' * 64, False), (None, False)):
        d = tmp_path / str(abs(hash(str(ident))))
        d.mkdir()
        (d / 'summary.json').write_text(json.dumps(dict(result=dict(teacher=dict(identity=ident)))))
        if ok:
            assert HF._plan_identity(t, d) == ident
        else:
            with pytest.raises(ValueError, match='is not this teacher'):
                HF._plan_identity(t, d)


def test_read_model_refuses_foreign_heads_and_read_backbone_identity_is_unchanged(hw, monkeypatch):
    t = HA.load_teacher('cpu')
    bb = HF.backbone_with_blocks(HA.teacher_backbone(t), list(HA.teacher_backbone(t).blocks))
    hs = HF.Heads(t.m).state()
    bad = dict(hs)
    bad.pop(next(iter(bad)))
    with pytest.raises(ValueError, match='names differ'):
        HA.read_model(bb, teacher=t, label='x', out_dir=hw['tmp'] / 'r', manifest=hw['man'], device='cpu', tokens=TOK,
                      heads_state=bad)
    wrong = {k: (v.double() if i == 0 else v) for i, (k, v) in enumerate(hs.items())}
    with pytest.raises(ValueError, match='shape / dtype'):
        HA.read_model(bb, teacher=t, label='x', out_dir=hw['tmp'] / 'r', manifest=hw['man'], device='cpu', tokens=TOK,
                      heads_state=wrong)
    assert not (hw['tmp'] / 'r').exists()
    assert HA.state_digest(HA.teacher_backbone(t).state_dict()) == HA.backbone_digest(HA.teacher_backbone(t))
    # (review) read_backbone keeps its pre-E021 identity and records (no heads keys), and read_model with the teacher's
    # own heads scores exactly the read_backbone row; perturbed heads change the row; the teacher's heads are restored
    # after every read, a failing one included
    out = hw['tmp'] / 'r2'
    opts = dict(bench_repeats=0, memlog='off', warmup=0, dump_root=str(hw['tmp'] / 'dumps2'))
    rb = HA.read_backbone(bb, teacher=t, label='rb', out_dir=out, manifest=hw['man'], device='cpu', tokens=TOK,
                          identity={'k': 1}, **opts)
    idb = json.loads((out / 'rb_dev' / 'identity.json').read_text())
    assert rb['status'] == 'complete' and 'heads_sha256' not in rb
    assert set(idb['row_identity']) == {'kind', 'label', 'student_sha256', 'identity', 'teacher', 'code', 'protocol'}
    assert idb['row_identity']['kind'] == 'read_backbone' and idb['api'] == 'harness.read_backbone'
    assert not {'heads', 'heads_sha256', 'teacher_heads_sha256', 'heads_restored'} & set(idb)
    names = HA.head_param_names(t.m)
    own = lambda: HA.state_digest({n: p.detach() for n, p in t.m.named_parameters() if n in names})  # noqa: E731
    th0 = own()
    rm = HA.read_model(bb, teacher=t, label='rm', out_dir=out, manifest=hw['man'], device='cpu', tokens=TOK,
                       identity={'k': 1}, heads_state=hs, **opts)
    idm = json.loads((out / 'rm_dev' / 'identity.json').read_text())
    assert rm['status'] == 'complete' and rm['heads_sha256'] == HA.state_digest(hs) == th0
    assert idm['row_identity']['kind'] == 'read_model' and idm['api'] == 'harness.read_model'
    assert idm['row_identity']['heads_sha256'] == idm['row_identity']['teacher_heads_sha256'] == th0
    assert idm['heads_restored'] is True and idm['heads'] == dict(params=sum(v.numel() for v in hs.values()),
                                                                  tensors=len(hs))
    assert _rows_equal(out / 'rm_dev', out / 'rb_dev') and own() == th0
    pert = dict(hs)
    pert['points_head.output_blocks.4.bias'] = hs['points_head.output_blocks.4.bias'] + torch.tensor([0.0, 0.0, 0.05])
    rp = HA.read_model(bb, teacher=t, label='rp', out_dir=out, manifest=hw['man'], device='cpu', tokens=TOK,
                       heads_state=pert, **opts)
    assert rp['status'] == 'complete' and not _rows_equal(out / 'rp_dev', out / 'rb_dev') and own() == th0
    monkeypatch.setattr(TE, 'run', lambda ns, teacher=None: (_ for _ in ()).throw(RuntimeError('boom')))
    rf = HA.read_model(bb, teacher=t, label='rf', out_dir=out, manifest=hw['man'], device='cpu', tokens=TOK,
                       heads_state=pert, **opts)
    assert rf['status'] == 'failed' and own() == th0 and HA.teacher_backbone(t) is not bb
    assert json.loads((out / 'rf_dev' / 'identity.json').read_text())['heads_restored'] is True


# ----------------------------------------------------------------------------------------------------------------------
# End to end: vitl + width + tied subjects, the controls, reads, caches, GT spy, analyze --h21
# ----------------------------------------------------------------------------------------------------------------------
def test_headfit_end_to_end_vitl_width_tied(hw, monkeypatch):
    plan = _plan(hw, keep=64)          # a trunk with a real gap to L (keep 64 of 256 hidden units)
    calls = _gt_spy(monkeypatch)
    rc, d = _hf(hw, 'VOD-E9F2_hf', 'vitl', f'width:{plan}', f'tied:{plan}:meanC:rank=2',
                extra=('--keep-caches', '--batch', '8', '--lr', '1e-6'))     # full-batch, first-order steps
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    res = s['result']
    tags = res['subject_tags']
    sel = json.loads((plan / 'summary.json').read_text())['result']['selected']
    assert tags == ['SL', f'SW-{HA._safe(sel)}', 'ST-F9r2w']
    SL, SW, ST = tags
    reads = d / 'reads'
    lab = lambda t, u: f'{d.name}-{t}@u{u:04d}'  # noqa: E731
    # --- (1) the u0 read of S_L (heads untouched) IS the vitl control, row and per-pixel dumps --------------------------
    assert _rows_equal(reads / f'{lab(SL, 0)}_dev', reads / f'L{TOK}_dev')
    assert THA._dumps_equal(_dump_dir(reads / f'{lab(SL, 0)}_dev'), _dump_dir(reads / f'L{TOK}_dev'))
    # every subject's u0 read uses the teacher's own heads; a re-fit read changes the outputs of a compressed trunk
    for t in tags:
        i0 = json.loads((reads / f'{lab(t, 0)}_dev' / 'identity.json').read_text())
        i4 = json.loads((reads / f'{lab(t, 4)}_dev' / 'identity.json').read_text())
        assert i0['row_identity']['kind'] == 'read_model' and i0['api'] == 'harness.read_model'
        assert i0['identity']['heads_are_teacher'] is True and i0['heads_restored'] is True
        assert i0['heads_sha256'] == i0['teacher_heads_sha256'] == res['teacher']['heads_sha256']
        # (2) the trunk is frozen: same subject backbone sha256 at u0 and u4, the recorded identity's
        subj = json.loads((d / 'subjects' / t / 'subject.json').read_text())['identity']
        assert i0['student_sha256'] == i4['student_sha256'] == subj['backbone_sha256']
        assert i4['identity']['ckpt_sha256'] and i4['identity']['subject_identity'] == subj
        assert i4['identity']['loss_weights'] == json.loads((d / 'weights.json').read_text())['weights']
        if t != SL:
            assert i4['identity']['heads_are_teacher'] is False and not _rows_equal(reads / f'{lab(t, 0)}_dev',
                                                                                     reads / f'{lab(t, 4)}_dev')
    # S_L: zero gradients -> AdamW leaves the heads exactly the teacher's (the degenerate control; build note)
    i4 = json.loads((reads / f'{lab(SL, 4)}_dev' / 'identity.json').read_text())
    assert i4['identity']['heads_are_teacher'] is True and _rows_equal(reads / f'{lab(SL, 4)}_dev', reads / f'L{TOK}_dev')
    # (2) heads count, recorded
    assert res['heads']['params'] == HA.count_params(tiny_teacher_n(0)) - HA.count_params(
        tiny_teacher_n(0).encoder.backbone)
    # --- (3) / (4) train-set loss: exactly 0 for S_L at u0 (every term), > 0 for S_W, lower after the updates -----------
    ev = {(r['subject'], int(r['update'])): r for r in _csv(d / 'train_eval.csv')}
    assert float(ev[(SL, 0)]['loss']) == 0.0 and all(float(ev[(SL, 0)][f'loss_{k}']) == 0.0 for k in HF.LOSS_TERMS)
    assert float(ev[(SL, 4)]['loss']) == 0.0
    for t in (SW, ST):
        assert 0 < float(ev[(t, 4)]['loss']) < float(ev[(t, 0)]['loss'])
    log = [r for r in _csv(d / 'train_log.csv') if r['subject'] == SW]
    assert [int(r['update']) for r in log] == [1, 2, 3, 4] and all(math.isfinite(float(r['loss'])) for r in log)
    assert float(log[0]['lr']) == pytest.approx(1e-6) and float(log[-1]['lr']) == pytest.approx(HF.lr_at(4, 1e-6, 4))
    wts = json.loads((d / 'weights.json').read_text())
    assert wts['reference'] == SW and wts['mode'] == 'auto' and set(wts['terms_u0']) == set(HF.LOSS_TERMS)
    # --- (5) caches written once, sha256 recorded --------------------------------------------------------------------
    root = hw['tmp'] / 'hfcache' / d.name
    tc = json.loads((root / 'targets' / 'cache.json').read_text())
    assert tc['complete'] and len(tc['files']) == 8 and tc['writes'] == 8
    for t in tags:
        c = json.loads((root / 'trunk' / t / 'cache.json').read_text())
        assert c['complete'] and c['writes'] == 8 and all(len(v['sha256']) == 64 for v in c['files'].values())
    est = res['cache_estimate']
    assert 0 < est['targets'] <= tc['bytes'] <= est['targets'] + 8 * 4096
    # --- (review) the update rule, re-derived independently from the kept caches ---------------------------------------
    # frames: update u, sample j = the registered heal.TrainStream order (id-sorted frames, seed 0, (seed, 0x5EED, epoch))
    ids = sorted(r['id'] for r in _csv(d / 'frames.csv'))
    B, n = 8, len(ids)

    def frames_of(u):
        out = []
        for j in range(B):
            e, pos = divmod((u - 1) * B + j, n)
            out.append(ids[int(np.random.default_rng([0, 0x5EED, e]).permutation(n)[pos])])
        return out
    for t in tags:
        got = {int(r['update']): ast.literal_eval(r['frames']) for r in _csv(d / 'train_log.csv') if r['subject'] == t}
        assert got == {u: frames_of(u) for u in (1, 2, 3, 4)}, t
    assert wts['reference_frames'] == frames_of(1)          # the auto-weight reference batch IS the first update's
    # S_W's heads after 2 updates: a fresh AdamW (registered betas / eps, wd 0) on a copy of the teacher heads, the
    # cosine lr written out here, loss = sum_k w_k term_k (weights.json) averaged over the batch, gradients accumulated
    # frame by frame; bit for bit equal to the run's u0002.pt
    teacher = HA.load_teacher('cpu')
    w = wts['weights']
    heads = HF.Heads(teacher.m).requires_grad_(True)
    opt = torch.optim.AdamW(heads.parameters(), lr=1e-6, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    tcache, scache = root / 'targets', root / 'trunk' / SW
    tfiles = tc['files']
    sfiles = json.loads((scache / 'cache.json').read_text())['files']
    t0 = {}                     # the auto-weight u0 terms: teacher heads on S_W's trunk over the first update's frames
    for fid in frames_of(1):
        with np.load(scache / sfiles[fid]['file']) as z:
            taps = [torch.from_numpy(np.array(x))[None] for x in z['taps']]
            cls, hw2 = torch.from_numpy(np.array(z['cls']))[None], tuple(int(v) for v in z['image_hw'])
        with np.load(tcache / tfiles[fid]['file']) as z:
            tgt = {k: torch.from_numpy(np.array(z[k]))[None] for k in ('points', 'mask', 'normal')}
            tgt['log_scale'] = torch.from_numpy(np.asarray(z['log_scale']).reshape(1))
        with torch.no_grad():
            for k, v in HF.frame_losses(HF.head_forward(HF.Heads(teacher.m), taps, cls, hw2), tgt).items():
                t0[k] = t0.get(k, 0.0) + float(v) / B
    assert set(wts['terms_u0']) == set(t0) and all(wts['terms_u0'][k] == pytest.approx(t0[k], rel=1e-6, abs=1e-12)
                                                   for k in t0)
    for u in (1, 2):
        for g in opt.param_groups:
            g['lr'] = 1e-6 * 0.5 * (1.0 + math.cos(math.pi * (u - 1) / 4))
        opt.zero_grad(set_to_none=True)
        for fid in frames_of(u):
            with np.load(scache / sfiles[fid]['file']) as z:
                taps = [torch.from_numpy(np.array(x))[None] for x in z['taps']]
                cls, hw2 = torch.from_numpy(np.array(z['cls']))[None], tuple(int(v) for v in z['image_hw'])
            with np.load(tcache / tfiles[fid]['file']) as z:
                tgt = {k: torch.from_numpy(np.array(z[k]))[None] for k in ('points', 'mask', 'normal')}
                tgt['log_scale'] = torch.from_numpy(np.asarray(z['log_scale']).reshape(1))
            terms = HF.frame_losses(HF.head_forward(heads, taps, cls, hw2), tgt)
            assert set(terms) == set(HF.LOSS_TERMS)
            total = None
            for k in ('points', 'mask', 'scale', 'normal'):
                v = terms[k] * float(w[k])
                total = v if total is None else total + v
            (total / B).backward()
        opt.step()
    want = torch.load(root / 'ckpt' / SW / 'u0002.pt', weights_only=True)['heads']
    mine = heads.state()
    assert set(mine) == set(want) and all(torch.equal(mine[k], want[k]) for k in want)
    # (2) the cached trunk features ARE a live forward of the subject trunk through MoGe's own encoder (not
    # encode_layers): the rebuilt S_W backbone has the recorded sha256, and the teacher's output projections summed over
    # the cached taps equal model.encoder's fused feature map, with the same class token
    s_w = HF.resolve_subject(HF.parse_subject(f'width:{plan}'), teacher, TOK, hw['man'], 'cpu')
    sbb, ident = HF.build_width(teacher, s_w, TOK)
    assert ident['backbone_sha256'] == HA.backbone_digest(sbb) == json.loads(
        (d / 'subjects' / SW / 'subject.json').read_text())['identity']['backbone_sha256']
    paths = {r['id']: r['path'] for r in _csv(d / 'frames.csv')}
    for fid in ids[:2]:
        x = HA.rgb_input(Path(paths[fid]), TE.MAX_AREA)
        bh, bw = ma.token_grid(TOK, *x.shape[-2:])
        with torch.no_grad(), HF.backbone_in(teacher.m, sbb):
            feat, cls_live = teacher.m.encoder(x, bh, bw, return_class_token=True)
        with np.load(scache / sfiles[fid]['file']) as z:
            taps = [torch.from_numpy(np.array(v))[None] for v in z['taps']]
            cls_c = torch.from_numpy(np.array(z['cls']))[None]
        with torch.no_grad():
            feat_c = torch.stack([p(t) for p, t in zip(teacher.m.encoder.output_projections, taps)], dim=1).sum(dim=1)
        assert torch.equal(feat_c, feat) and torch.equal(cls_c, cls_live), fid
    assert HA.teacher_backbone(teacher) is not sbb and teacher.m.encoder.backbone is HA.teacher_backbone(teacher)
    # every read records the run's deviations from the registered knobs (here: updates, reads, batch, lr)
    dev = json.loads((reads / f'{lab(SW, 4)}_dev' / 'identity.json').read_text())['identity']['deviations']
    assert {'--updates 4 (registered 1000)', '--batch 8 (registered 4)', '--lr 1e-06 (registered 0.0001)',
            '--reads 0,2,4 (registered 0,250,1000)'} <= set(dev)
    # --- reads.csv: controls once, three reads per subject, all complete -------------------------------------------
    rr = _csv(d / 'reads.csv')
    assert sorted(r['label'] for r in rr) == sorted(['controls:vitb', 'controls:vitl'] +
                                                    [lab(t, u) for t in tags for u in (0, 2, 4)])
    assert all(r['status'] == 'complete' for r in rr)
    # --- (7) ground truth: only inside the harness reads, only dev_select frames; the probe is never prepared ----------
    assert calls and all(c['read'] is not None for c in calls)
    assert {c['role'] for c in calls if c['fn'] == 'load_frame'} == {'dev_select'}
    assert not any(c['fn'] == 'select_probe' for c in calls)
    # --- analyze --h21 through the harness (headfit rows accepted) --------------------------------------------------
    rc = HF.main(6, 'headfit', 'analyze', '--exp-dir', str(d), '--draws', '400')
    a = json.loads((d / 'analysis' / 'summary.json').read_text())
    assert rc == 0 and a['status'] == 'complete', a['result'].get('error')
    h = a['result']['h21']
    assert a['result']['experiment'] == 'VOD-E021' and h['missing'] == []
    assert h['roles']['L']['final'] == lab(SL, 4) and h['roles']['W']['zero'] == lab(SW, 0)
    assert h['roles']['T']['mid'] == lab(ST, 2)
    assert h['H21a']['verdict'] == 'supported' and h['H21a']['point'] == 0.0         # identical rows
    assert h['H21b']['verdict'] in TC.VERDICTS and h['H21c']['verdict'] in TC.VERDICTS
    assert set(h['H21d']['subjects']) == {'L', 'W', 'T'}
    assert 'VOD-E021 hypotheses' in (d / 'analysis' / 'report.txt').read_text()


def test_resume_is_bit_exact_caches_are_reused_and_mismatches_are_refused(hw):
    """(8) 2 + 2 updates (--stop-after-updates 2, then --resume) == 4 updates, bit for bit on the CPU; (5) the resumed
    run reuses the caches (no file rewritten); (9) a changed knob or subject identity is refused."""
    plan = _plan(hw)
    subj = f'width:{plan}'
    rc_a, da = _hf(hw, 'VOD-E9F3_full', subj, reads='0,4')
    assert rc_a == 0, _summary(da)['error']
    rc_b, db = _hf(hw, 'VOD-E9F3_split', subj, reads='0,4', extra=('--stop-after-updates', '2', '--keep-caches'))
    sb = _summary(db)
    assert rc_b == 3 and sb['status'] == 'stopped' and 'stop-after-updates' in sb['error']
    root = hw['tmp'] / 'hfcache' / db.name
    files = {p: p.stat().st_mtime_ns for p in root.rglob('*.npz')}
    writes = {p: json.loads(p.read_text())['writes'] for p in root.rglob('cache.json')}
    assert files and len(writes) == 2
    rc_c, _ = _hf(hw, 'VOD-E9F3_split', subj, reads='0,4', extra=('--keep-caches', '--resume'))
    assert rc_c == 0, _summary(db)['error']
    assert {p: p.stat().st_mtime_ns for p in root.rglob('*.npz')} == files
    assert {p: json.loads(p.read_text())['writes'] for p in root.rglob('cache.json')} == writes
    tag = _summary(da)['result']['subject_tags'][0]
    # (review) with B = 2 < 8 train frames: the auto-weight u0 terms are the teacher heads' per-term means on the
    # subject's cached trunk over exactly the FIRST update's frames (train_log row 1), recomputed here independently
    wts = json.loads((db / 'weights.json').read_text())
    first = ast.literal_eval(next(r for r in _csv(db / 'train_log.csv') if int(r['update']) == 1)['frames'])
    assert wts['reference'] == tag and wts['reference_frames'] == first and len(first) == 2
    teacher = HA.load_teacher('cpu')
    tfiles = json.loads((root / 'targets' / 'cache.json').read_text())['files']
    sfiles = json.loads((root / 'trunk' / tag / 'cache.json').read_text())['files']
    t0 = {}
    for fid in first:
        with np.load(root / 'trunk' / tag / sfiles[fid]['file']) as z:
            taps = [torch.from_numpy(np.array(x))[None] for x in z['taps']]
            cls, hw2 = torch.from_numpy(np.array(z['cls']))[None], tuple(int(v) for v in z['image_hw'])
        with np.load(root / 'targets' / tfiles[fid]['file']) as z:
            tgt = {k: torch.from_numpy(np.array(z[k]))[None] for k in ('points', 'mask', 'normal')}
            tgt['log_scale'] = torch.from_numpy(np.asarray(z['log_scale']).reshape(1))
        with torch.no_grad():
            for k, v in HF.frame_losses(HF.head_forward(HF.Heads(teacher.m), taps, cls, hw2), tgt).items():
                t0[k] = t0.get(k, 0.0) + float(v) / 2
    assert set(wts['terms_u0']) == set(t0) and all(wts['terms_u0'][k] == pytest.approx(t0[k], rel=1e-6, abs=1e-12)
                                                   for k in t0)
    ca = torch.load(hw['tmp'] / 'hfcache' / da.name / 'ckpt' / tag / 'u0004.pt', weights_only=True)
    cb = torch.load(root / 'ckpt' / tag / 'u0004.pt', weights_only=True)
    assert set(ca['heads']) == set(cb['heads']) and all(torch.equal(ca['heads'][k], cb['heads'][k]) for k in ca['heads'])
    la, lb = _csv(da / 'train_log.csv'), _csv(db / 'train_log.csv')
    assert [(r['update'], r['loss'], r['frames']) for r in la] == [(r['update'], r['loss'], r['frames']) for r in lb]
    assert not (hw['tmp'] / 'hfcache' / da.name / 'ckpt' / tag / 'latest.pt').exists()      # deleted at completion
    assert not (hw['tmp'] / 'hfcache' / da.name / 'trunk').exists() or not any(
        (hw['tmp'] / 'hfcache' / da.name / 'trunk').iterdir())
    # (9) refusals: another knob on --resume; a recorded subject identity that differs from the rebuilt one
    with pytest.raises(SystemExit, match='different configuration'):
        _hf(hw, 'VOD-E9F3_split', subj, reads='0,4', extra=('--keep-caches', '--resume', '--lr', '2e-3'))
    with pytest.raises(SystemExit, match='already holds'):
        _hf(hw, 'VOD-E9F3_split', subj, reads='0,4', extra=('--keep-caches',))
    sj = db / 'subjects' / tag / 'subject.json'
    rec = json.loads(sj.read_text())
    rec['identity']['plan_digest'] = '0' * 64
    sj.write_text(json.dumps(rec))
    (db / 'subjects' / tag / 'status.json').unlink()
    rc_d, _ = _hf(hw, 'VOD-E9F3_split', subj, reads='0,4', extra=('--keep-caches', '--resume'))
    sd = _summary(db)
    assert rc_d == 2 and sd['status'] == 'refused' and 'identity differs' in sd['error']


def test_a_read_of_a_trunk_that_is_not_the_cached_one_fails_the_run(hw, monkeypatch):
    """(review) the trunk a read scores must be the trunk whose features were cached and trained on: a read that reports
    another backbone sha256 than the subject's recorded one fails the run (nothing is silently mixed)."""
    import copy
    orig = HA.read_model

    def drifted(bb, **kw):
        bb2 = copy.deepcopy(bb)
        with torch.no_grad():
            next(iter(bb2.parameters())).add_(1e-3)
        return orig(bb2, **kw)
    monkeypatch.setattr(HA, 'read_model', drifted)
    rc, d = _hf(hw, 'VOD-E9F7_drift', 'vitl', updates=2, reads='0,2')
    s = _summary(d)
    assert rc == 1 and s['status'] == 'failed' and 'the read backbone sha256' in s['error'], s.get('error')
    rows = [r for r in _csv(d / 'reads.csv') if r['label'] == f'{d.name}-SL@u0000']
    assert [r['status'] for r in rows] == ['failed'] and 'the read backbone sha256' in rows[0]['error']


def test_resume_refuses_another_code_identity_and_repeats_a_failed_read(hw, monkeypatch):
    """(review) Amendment 18 section 2: --resume across code identities is refused before anything runs, also when the
    caches (which carry the code identity too) were deleted; a read that failed is not counted as done: --resume
    repeats it under the same label."""
    state = dict(fail=True)
    orig_run = TE.run

    def flaky(ns, teacher=None):
        if str(ns.model).endswith('@u0002') and state['fail']:
            state['fail'] = False
            raise RuntimeError('injected read failure')
        return orig_run(ns, teacher=teacher)
    monkeypatch.setattr(TE, 'run', flaky)
    rc, d = _hf(hw, 'VOD-E9F6_flaky', 'vitl', updates=2, reads='0,2')
    s = _summary(d)
    lab = f'{d.name}-SL@u0002'
    assert rc == 1 and s['status'] == 'failed' and 'status failed' in s['error'] and not state['fail']
    assert [r['status'] for r in _csv(d / 'reads.csv') if r['label'] == lab] == ['failed']
    # another code identity: refused up front, nothing read, nothing written to reads.csv
    real = HA.code_identity()
    import shutil
    shutil.rmtree(hw['tmp'] / 'hfcache' / d.name)
    monkeypatch.setattr(HA, 'code_identity', lambda: 'f' * 64)
    n_rows = len(_csv(d / 'reads.csv'))
    with pytest.raises(SystemExit, match='code identity'):
        _hf(hw, 'VOD-E9F6_flaky', 'vitl', updates=2, reads='0,2', extra=('--resume',))
    assert len(_csv(d / 'reads.csv')) == n_rows and not (hw['tmp'] / 'hfcache' / d.name).exists()
    monkeypatch.setattr(HA, 'code_identity', lambda: real)
    rc2, _ = _hf(hw, 'VOD-E9F6_flaky', 'vitl', updates=2, reads='0,2', extra=('--resume',))
    assert rc2 == 0, _summary(d)['error']
    assert [r['status'] for r in _csv(d / 'reads.csv') if r['label'] == lab] == ['failed', 'complete']
    assert (d / 'reads' / f'{lab}_dev' / 'per_image.csv').is_file()
    assert _rows_equal(d / 'reads' / f'{lab}_dev', d / 'reads' / f'L{TOK}_dev')     # S_L: still the vitl control


@pytest.mark.parametrize('layout', ['tied', 'width'])
def test_heal_subject_export_equals_heals_own_harness_read_export(hw, layout, monkeypatch):
    """(11) heal:<exp>@u0002 (the E017 tied arm: F9 aligned+split whitened; the width arm: layout W on a harness plan):
    the rebuilt, checkpoint-loaded, LoRA-merged export has the backbone sha256 heal's own --harness-reads read recorded
    for that checkpoint; its u0 head-fit read (teacher heads) is heal's own read row."""
    common = ('--updates', '2', '--reads', '0,2', '--harness-reads', '--no-probe-reads')
    if layout == 'tied':
        rc, dh = TH._mheal(hw, 'VOD-E9F4_T', '--layout', 'F9', '--rank', '2', '--init', 'aligned+split', '--whiten',
                           'on', '--stats-images', '4', *common)
    else:
        rc, dh = TH._mheal(hw, 'VOD-E9F4_W', '--layout', 'W', '--width-plan', str(_plan(hw)), '--rank', '2', *common)
    assert rc == 0, json.loads((dh / 'summary.json').read_text()).get('error')
    calls = _gt_spy(monkeypatch)    # (review) from here on (heal subject build + head fit): labels only inside reads
    s = HF.resolve_subject(HF.parse_subject(f'heal:{dh}@u0002'), None, TOK, hw['man'], 'cpu')
    assert s['tag'] == f'SE-{dh.name}-u0002'
    bb, ident = HF.build_heal(s, 'cpu', hw['tmp'] / 'healrec')
    rid = json.loads((dh / H.HARNESS_DIR / f'{dh.name}@u0002_dev' / 'identity.json').read_text())
    ck = [r for r in _csv(dh / 'checkpoints.csv') if r['path'].endswith('u0002.pt')][-1]
    assert ident['backbone_sha256'] == HA.backbone_digest(bb) == rid['student_sha256']
    assert ident['ckpt_sha256'] == ck['sha256'] == rid['identity']['ckpt_sha256'] and ident['heal_read']['match']
    assert ident['spec'] == rid['identity']['spec']
    assert bool(ident['stats_sha256']) == (layout == 'tied') and bool(ident['width_plan_digest']) == (layout == 'width')
    # a checkpoint whose bytes changed is refused
    s0 = HF.resolve_subject(HF.parse_subject(f'heal:{dh}@u0000'), None, TOK, hw['man'], 'cpu')
    p0 = Path([r for r in _csv(dh / 'checkpoints.csv') if r['path'].endswith('u0000.pt')][-1]['path'])
    good = p0.read_bytes()
    p0.write_bytes(good + b'\0')
    with pytest.raises(ValueError, match='sha256'):
        HF.build_heal(s0, 'cpu', hw['tmp'] / 'healrec0')
    p0.write_bytes(good)
    # the head-fit run on the heal subject: its u0 read IS heal's own u0002 harness read (same export, teacher heads)
    rc, d = _hf(hw, 'VOD-E9F4_hf', f'heal:{dh}@u0002', updates=2, reads='0,2')
    assert rc == 0, _summary(d)['error']
    row = d / 'reads' / f'{d.name}-SE-{dh.name}-u0002@u0000_dev'
    assert _rows_equal(row, dh / H.HARNESS_DIR / f'{dh.name}@u0002_dev')
    assert json.loads((row / 'identity.json').read_text())['student_sha256'] == rid['student_sha256']
    assert calls and all(c['read'] is not None for c in calls) and not any(c['fn'] == 'select_probe' for c in calls)
    assert {c['role'] for c in calls if c['fn'] == 'load_frame'} == {'dev_select'}


# ----------------------------------------------------------------------------------------------------------------------
# analyze --h21 verdict logic on synthetic rows (harness.hypotheses_h21)
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('case', ['both', 'b_only', 'control_fails'])
def test_analyze_h21_verdicts_on_synthetic_rows(tmp_path, case):
    """(10) H21a |x(S_L@final, L)| <= 0.03 and LB <= 0 <= UB; H21b S_W final < zero; H21c S_W final < B; H21d share
    (G0 - G1) / G0; uses by the Amendment 19 table; H21a failing makes every read descriptive."""
    sl_final = 0.05 if case == 'control_fails' else 0.0
    sw = dict(both=(0.30, 0.20, 0.10), b_only=(0.30, 0.25, 0.20), control_fails=(0.30, 0.20, 0.10))[case]
    lv = dict(SL=(0.0, 0.0, sl_final), SW=sw, ST=(0.40, 0.30, 0.20))
    d = tmp_path / 'rows'
    for t, levels in lv.items():
        for tag, b in zip(('u0000', 'u0250', 'u1000'), levels):
            THA._write_rows_g(d / f'{t}{tag}_dev', f'X-{t}@{tag}', THA._const(b))
    THA._write_rows_g(tmp_path / 'ctl' / 'L1200_dev', 'vitl', THA._const(0.0))
    THA._write_rows_g(tmp_path / 'ctl' / 'B1200_dev', 'vitb', THA._const(0.15))
    rc, s = THA._an(tmp_path, 'an', '--rows', str(d), '--controls', str(tmp_path / 'ctl'), '--h21',
                    'L=X-SL,W=X-SW,T=X-ST', '--draws', '10000')
    res = s['result']
    assert rc == 0 and s['status'] == 'complete', res.get('error')
    h = res['h21']
    assert res['experiment'] == 'VOD-E021' and h['missing'] == [] and h['registered'] is True
    a, b, c = h['H21a'], h['H21b'], h['H21c']
    assert (a['subject'], a['ref'], b['subject'], b['ref'], c['ref']) == ('X-SL@u1000', 'vitl', 'X-SW@u1000',
                                                                          'X-SW@u0000', 'vitb')
    sh = h['H21d']['subjects']
    assert sh['T']['share'] == pytest.approx(0.5, abs=1e-6) and sh['T']['share_mid'] == pytest.approx(0.25, abs=1e-6)
    if case == 'both':
        assert a['verdict'] == 'supported' and a['point'] == pytest.approx(0.0, abs=1e-9)
        assert b['verdict'] == 'supported' and b['point'] == pytest.approx(-0.20, abs=1e-6)
        assert c['verdict'] == 'supported' and c['point'] == pytest.approx(-0.05, abs=1e-6)
        assert sh['W']['share'] == pytest.approx(2 / 3, abs=1e-6) and h['confirmatory'] is True
        assert 'distils trunk and head jointly' in h['uses'][0]
    elif case == 'b_only':
        assert (a['verdict'], b['verdict'], c['verdict']) == ('supported', 'supported', 'refuted')
        assert 'necessary but not sufficient' in h['uses'][0]
    else:
        assert a['verdict'] == 'refuted' and a['point'] == pytest.approx(0.05, abs=1e-6) and h['confirmatory'] is False
        assert 'descriptive only' in h['uses'][0]
    assert h['uses'][-1].startswith('E021 never overrides')
    assert 'VOD-E021 hypotheses' in (tmp_path / 'an' / 'report.txt').read_text()
    # H21a's rule on edge pools
    assert HA.verdict_h21a(dict(status='ok', point=0.03, lb95=-0.01, ub95=0.05)) == 'supported'
    assert HA.verdict_h21a(dict(status='ok', point=0.01, lb95=0.005, ub95=0.02)) == 'refuted'
    assert HA.verdict_h21a(dict(status='ok', point=None)) == 'not_estimable'
    # (review) the bound is 3 log-points = 0.03 in natural log (pool points are natural-log ratios), both signs
    assert HA.H21A_MAX_LOG == 0.03
    assert HA.verdict_h21a(dict(status='ok', point=-0.03, lb95=-0.05, ub95=0.01)) == 'supported'
    assert HA.verdict_h21a(dict(status='ok', point=0.0301, lb95=-0.01, ub95=0.05)) == 'refuted'
    assert HA.verdict_h21a(dict(status='ok', point=-0.0301, lb95=-0.05, ub95=0.01)) == 'refuted'
    assert HA.verdict_h21a(dict(status='ok', point=0.0, lb95=0.0, ub95=0.0)) == 'supported'   # S_L bit-identical


def test_analyze_h21_options_are_refused_when_malformed(tmp_path):
    a = THA._write_rows_g(tmp_path / 'rows' / 'a_dev', 'X-SL@u0000', THA._const(0.0))
    for extra in (('--h21', 'L=X-SL'), ('--h21', 'L=X-SL,W=X-SL'), ('--h21', 'L=X-SL@u0000,W=X-SW'),
                  ('--h21-final', 'u0500'), ('--h21', 'L=X-SL,W=X-SW', '--h21-mid', 'u2000')):
        with pytest.raises(SystemExit):
            THA._an(tmp_path, 'an', '--rows', str(a), *extra)


# ----------------------------------------------------------------------------------------------------------------------
# VOD-PREREG Amendment 26 section 5: --mask-weight-max (design record VOD-E022_diag/DESIGN_E022_next.md section 5.1)
# ----------------------------------------------------------------------------------------------------------------------
# b1's recorded weights.json (VOD-E022_b1_heal_tied_heads; Amendment 21 / E022b), copied exactly (JSON floats round-trip)
A26_B1_TERMS_U0 = dict(points=0.009679018665337935, mask=3.5429259526154055e-09, scale=0.029974693432450294,
                       normal=0.0027101385639980435)
A26_B1_WEIGHTS = dict(points=1.0, mask=100.0, scale=0.3229063438847227, normal=3.57141099496377)
# the weights.json records the default (no cap) must reproduce exactly: b1, b2 (heal --objective heads) and E021 R0
# (the headfit smoke run VOD-E021_smoke: vitl + W-bc, 20 updates; G0 weights 1 / 100 / 0.855 / 4.985)
A26_RECORDS = {'b1': 'VOD-E022_b1_heal_tied_heads', 'b2': 'VOD-E022_b2_heal_width_heads', 'R0': 'VOD-E021_smoke'}


def test_a26_mask_weight_max_caps_the_mask_weight_after_the_rule():
    """weights_rule(terms_u0, mode, mask_max): after the rule, w_mask = min(w_mask, mask_max); mask_weight_max and the
    extended rule text are recorded only when mask_max is given; None returns exactly the rule's dict. On b1's recorded
    u0 terms mask_max = 1 gives {points 1, mask 1, scale 0.32290634.., normal 3.57141099..} (E027's expected weights)."""
    base = HF.weights_rule(A26_B1_TERMS_U0, 'auto')
    assert base['weights'] == A26_B1_WEIGHTS and base['applied'] == 'scaled' and 'mask_weight_max' not in base
    assert HF.weights_rule(A26_B1_TERMS_U0, 'auto', mask_max=None) == base
    assert HF.weights_rule(A26_B1_TERMS_U0, 'auto', None) == base
    cap = HF.weights_rule(A26_B1_TERMS_U0, 'auto', mask_max=1)
    assert cap['weights'] == dict(points=1.0, mask=1.0, scale=0.3229063438847227, normal=3.57141099496377)
    assert cap['weights']['scale'] == pytest.approx(0.32290634, abs=1e-8)
    assert cap['weights']['normal'] == pytest.approx(3.57141099, abs=1e-8)
    assert cap['mask_weight_max'] == 1.0 and isinstance(cap['mask_weight_max'], float)
    assert cap['rule'] == base['rule'] + HF.MASK_CAP_RULE.format(m=1.0)
    assert cap['rule'].startswith(base['rule'] + '; then w_mask = min(w_mask, M)') and 'Amendment 26' in cap['rule']
    assert list(cap) == list(base) + ['mask_weight_max']
    assert {k: v for k, v in cap.items() if k not in ('weights', 'rule', 'mask_weight_max')} == \
        {k: v for k, v in base.items() if k not in ('weights', 'rule')}
    assert json.loads(json.dumps(cap)) == cap
    assert base['weights'] == A26_B1_WEIGHTS            # the uncapped dict is not modified by a capped call
    # a cap above the rule's value changes no weight; any cap acts after the 1/R..R clip
    assert HF.weights_rule(A26_B1_TERMS_U0, 'auto', mask_max=1000.0)['weights'] == A26_B1_WEIGHTS
    assert HF.weights_rule(A26_B1_TERMS_U0, 'auto', mask_max=1e-3)['weights'] == dict(A26_B1_WEIGHTS, mask=1e-3)
    # the unit outcomes (no terms, mode unit, a span <= R): w_mask = min(1, M)
    assert HF.weights_rule(None, 'auto', mask_max=0.5)['weights'] == dict(points=1.0, mask=0.5, scale=1.0, normal=1.0)
    assert HF.weights_rule(A26_B1_TERMS_U0, 'unit', mask_max=2.0)['weights'] == {k: 1.0 for k in HF.LOSS_TERMS}
    w = HF.weights_rule(dict(points=0.5, mask=0.02, scale=0.1, normal=0.3), 'auto', mask_max=0.25)
    assert w['applied'] == 'unit' and w['weights'] == dict(points=1.0, mask=0.25, scale=1.0, normal=1.0)
    for bad in (0, 0.0, -1.0, float('nan'), float('inf'), 'x'):
        with pytest.raises(ValueError, match='finite number > 0'):
            HF.weights_rule(A26_B1_TERMS_U0, 'auto', mask_max=bad)
    assert HF.check_mask_weight_max('1') == 1.0 and HF.check_mask_weight_max(2) == 2.0


@pytest.mark.parametrize('name', sorted(A26_RECORDS))
def test_a26_no_cap_reproduces_the_recorded_weights_of_b1_b2_and_r0(name):
    """mask_max None (and omitted) reproduces every key the rule writes in the recorded weights.json of b1, b2 (heal
    --objective heads) and E021 R0 (headfit), bit for bit; mask_max = 1 on the same terms changes the mask weight only
    (G27a's expectation: the weights equal the record's except mask = 1)."""
    path = THA._campaign_file(A26_RECORDS[name], 'weights.json')
    if not path.is_file():
        pytest.skip(f'{path} not present (campaign record)')
    wj = json.loads(path.read_text())
    assert 'mask_weight_max' not in wj
    for rule in (HF.weights_rule(wj['terms_u0'], wj['mode']), HF.weights_rule(wj['terms_u0'], wj['mode'], mask_max=None)):
        assert 'mask_weight_max' not in rule
        assert {k: wj[k] for k in rule} == json.loads(json.dumps(rule))
        assert json.dumps({k: wj[k] for k in rule}, sort_keys=True) == json.dumps(rule, sort_keys=True)
        assert rule['weights'] == wj['weights'] and list(rule['weights']) == list(wj['weights'])
    cap = HF.weights_rule(wj['terms_u0'], wj['mode'], mask_max=1)
    assert wj['weights']['mask'] == 100.0 and cap['weights'] == dict(wj['weights'], mask=1.0)
    if name == 'b1':
        assert wj['terms_u0'] == A26_B1_TERMS_U0 and wj['weights'] == A26_B1_WEIGHTS


def test_a26_mask_weight_max_headfit_config_weights_and_resume(hw, monkeypatch):
    """headfit run --mask-weight-max M: absent = the config of a parser without the option (no key, no deviation);
    given = exactly one more config key and one deviation; refused unless finite and > 0. A run's weights.json is the
    capped rule on its own u0 terms (every weighted train / train-eval loss uses it, the reads record it); --resume
    refuses another value or none (config.json, before anything runs), a weights.json recorded with another cap
    (compute_weights), and a default run's config resumed with a cap; with the same value it completes the 2 updates."""
    seen_w = []
    real_weighted = HF.weighted

    def spy_weighted(terms, weights):
        seen_w.append(dict(weights))
        return real_weighted(terms, weights)
    monkeypatch.setattr(HF, 'weighted', spy_weighted)
    base = ['run', '--exp-dir', str(hw['exp'] / 'x'), '--manifest', str(hw['man']), '--subject', 'vitl']
    a = HF.build_parser().parse_args(base)
    assert a.mask_weight_max is None
    old = HF.build_parser().parse_args(base)
    del old.mask_weight_max                     # a namespace of the parser before the option existed
    ca = HF.core_config(a)
    assert 'mask_weight_max' not in ca and ca == HF.core_config(old)
    assert HF.deviations_of(a) == HF.deviations_of(old) == []
    b = HF.build_parser().parse_args(base + ['--mask-weight-max', '1'])
    cb = HF.core_config(b)
    assert {k: v for k, v in cb.items() if k != 'mask_weight_max'} == ca and cb['mask_weight_max'] == 1.0
    assert HF.deviations_of(b) == ['--mask-weight-max 1.0 (registered: no cap, Amendment 20 section 1)']
    for bad in ('0', '-2', 'nan', 'inf'):
        with pytest.raises(SystemExit, match='headfit run refused: --mask-weight-max must be a finite number > 0'):
            _hf(hw, 'VOD-E9FB_bad', 'vitl', extra=('--mask-weight-max', bad))
        assert not (hw['exp'] / 'VOD-E9FB_bad').exists()
    plan = _plan(hw)
    subj = f'width:{plan}'
    M = 1e-3                                    # < 1 / R: binds whatever the tiny trunk's rule weight is
    cap = ('--mask-weight-max', repr(M))
    rc, d = _hf(hw, 'VOD-E9FA_mwm', subj, updates=2, reads='0,2', extra=(*cap, '--stop-after-updates', '1',
                                                                           '--keep-caches'))
    s = _summary(d)
    assert rc == 3 and s['status'] == 'stopped' and 'stop-after-updates' in s['error'], s['error']
    cfg = json.loads((d / 'config.json').read_text())
    assert cfg['mask_weight_max'] == M
    wfile = d / 'weights.json'
    good = wfile.read_bytes()
    wts = json.loads(good)
    rule = HF.weights_rule(wts['terms_u0'], 'auto', mask_max=M)
    assert {k: wts[k] for k in rule} == json.loads(json.dumps(rule))
    assert wts['mask_weight_max'] == M and wts['weights'] == dict(HF.weights_rule(wts['terms_u0'], 'auto')['weights'],
                                                                   mask=M)
    assert wts['config_sha256'] == s['config_sha256']
    assert seen_w and all(sw == wts['weights'] for sw in seen_w)       # the capped weights reach every loss
    log = _csv(d / 'train_log.csv')
    assert [int(r['update']) for r in log] == [1]
    for r in log:                               # the train loss is sum_k w_k term_k with the capped weights
        assert float(r['loss']) == pytest.approx(sum(wts['weights'][k] * float(r[f'loss_{k}']) for k in HF.LOSS_TERMS),
                                                 rel=1e-6)
    # --resume: another value, or none, is refused up front (config.json)
    for extra in (('--mask-weight-max', '2'), ()):
        with pytest.raises(SystemExit, match=r"different configuration: \['mask_weight_max'\]"):
            _hf(hw, 'VOD-E9FA_mwm', subj, updates=2, reads='0,2', extra=('--keep-caches', '--resume', *extra))
    # a default run's config.json resumed with a cap: refused up front
    dd = hw['exp'] / 'VOD-E9FC_default'
    dd.mkdir()
    (dd / 'config.json').write_text(json.dumps(dict({k: v for k, v in cfg.items() if k != 'mask_weight_max'},
                                                    exp_dir=str(dd))))
    with pytest.raises(SystemExit, match=r"different configuration: \['mask_weight_max'\]"):
        _hf(hw, 'VOD-E9FC_default', subj, updates=2, reads='0,2', extra=('--keep-caches', '--resume', *cap))
    # a weights.json recorded with another cap (the config unchanged): refused by compute_weights before any update
    wfile.write_text(json.dumps(dict(wts, mask_weight_max=2.0)))
    rc, _ = _hf(hw, 'VOD-E9FA_mwm', subj, updates=2, reads='0,2', extra=(*cap, '--keep-caches', '--resume'))
    s = _summary(d)
    assert rc == 2 and s['status'] == 'refused' and 'recorded with --mask-weight-max 2.0' in s['error'], s['error']
    assert [int(r['update']) for r in _csv(d / 'train_log.csv')] == [1]
    wfile.write_bytes(good)
    rc, _ = _hf(hw, 'VOD-E9FA_mwm', subj, updates=2, reads='0,2', extra=(*cap, '--keep-caches', '--resume'))
    s = _summary(d)
    assert rc == 0 and s['status'] == 'complete', s['error']
    assert [int(r['update']) for r in _csv(d / 'train_log.csv')] == [1, 2] and wfile.read_bytes() == good
    tag = s['result']['subject_tags'][0]
    for u in (0, 2):
        i = json.loads((d / 'reads' / f'{d.name}-{tag}@u{u:04d}_dev' / 'identity.json').read_text())['identity']
        assert i['loss_weights'] == wts['weights'] and i['loss_weights_rule'] == wts['rule']
        assert '--mask-weight-max 0.001 (registered: no cap, Amendment 20 section 1)' in i['deviations']
