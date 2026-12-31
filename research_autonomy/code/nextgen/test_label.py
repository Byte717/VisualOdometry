"""Tests of label.py and shards.py with a made-up model (no weights, no GPU), and of the names added to models.py.
usage: python -m pytest test_label.py"""
import io
import json
import math
import os
import sys
import tarfile

import numpy as np
import pytest
import torch
from PIL import Image

os.environ.setdefault('USER', 'nobody')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import depth_guard  # noqa: E402
import label  # noqa: E402
import models  # noqa: E402
import shards  # noqa: E402


def ramp(h, w):
    """the made-up log depth: L = .5 + 1.5 x/w + .5 y/h at pixel centres (x, y in pixels)"""
    y, x = np.mgrid[:h, :w]
    return (.5+1.5*x/w+.5*y/h).astype(np.float32)


def expected(h, w, H, W):
    """the ramp at the centres of an H x W resize of an h x w photo"""
    y = (np.arange(H)+.5)*h/H-.5; x = (np.arange(W)+.5)*w/W-.5
    return .5+1.5*x[None, :]/w+.5*y[:, None]/h


def jpg(w, h, seed):
    rgb = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8); b = io.BytesIO(); Image.fromarray(rgb).save(b, 'JPEG', quality=95)
    return b.getvalue()


def meta(key, w, h, fov=None):
    return dict(key=key, source='test', licence='CC0', url='', w0=w, h0=h, w=w, h=h, exif=None, fov_x_exif=fov, phash='0'*16, split='train')


# shard 0: good photos of two sizes, one with holes, one the model refuses, one whose single valid pixel is lost by the resize, one broken JPEG
# shard 1: three good photos, one without an EXIF angle
SHARDS = {0: [('a_big', 640, 480, 60.), ('a_small', 300, 200, 70.), ('a_holes', 640, 480, 55.), ('a_bad', 320, 240, 50.), ('a_onepix', 640, 480, 50.), ('a_broken', 320, 240, 40.)],
          1: [('b_0', 480, 640, 65.), ('b_1', 512, 512, None), ('b_2', 800, 600, 75.)]}


def make_root(root, spec=SHARDS, source='test'):
    for i, photos in spec.items():
        shards.write_image_shard(shards.image_shard(root, i), [(k, meta(k, w, h, f) | dict(source=source), b'not a jpeg' if 'broken' in k else jpg(w, h, n))
                                                               for n, (k, w, h, f) in enumerate(photos)])
    return str(root)


class Net(torch.nn.Module):
    """records whether bf16 autocast is on inside forward"""
    def __init__(self):
        super().__init__(); self.seen = []

    def forward(self, x):
        self.seen.append(torch.is_autocast_enabled('cpu') and torch.get_autocast_dtype('cpu') == torch.bfloat16); return x


class Fake:
    """log depth = ramp; holes: left third NaN, a block of garbage values flagged invalid by zero depth; bad: BadDepth; onepix: one valid pixel the nearest resize skips;
    mask: its own mask drops the top half (the depth there stays finite); far: no mask, the top quarter at 5 km"""
    def __init__(self):
        self.calls = []; self.m = Net()

    def predict(self, rgb, K=None, where=None, return_mask=False, **kw):
        h, w = rgb.shape[:2]; key = where.split('/')[-1]; self.calls.append((key, None if K is None else np.array(K), kw)); self.m(torch.zeros(1))
        if 'bad' in key:
            raise depth_guard.BadDepth('fake', where, (h, w), (h, w), 0, h*w)
        d = np.exp(ramp(h, w)); mask = None
        if 'holes' in key:
            d[:, :w//3] = np.nan; d[100:200, 300:400] = 0.
        if 'onepix' in key:
            d[:] = np.nan; d[2, 2] = 3.
        if 'mask' in key:
            mask = np.ones((h, w), bool); mask[:h//2] = False
        if 'far' in key:
            d[:h//4] = 5000.
        return dict(depth=d, fov_x=60. if K is None else math.degrees(2*math.atan(w/(2*K[0, 0])))) | (dict(mask=mask) if return_mask else {})


@pytest.fixture
def fake(monkeypatch):
    f = Fake(); monkeypatch.setattr(models, 'load', lambda name, dev='cuda': f); return f


def run(root, *args):
    argv = ('label.py', '--teacher', 'moge2', '--root', root, '--device', 'cpu', *args)
    return label.main(len(argv), *argv)


def members(path):
    with tarfile.open(path) as tf:
        return [(ti.name, tf.extractfile(ti).read()) for ti in tf]


def test_resize_keeps_a_ramp_and_stops_bleeding():
    for h, w in ((750, 1000), (200, 300), (1600, 1200)):
        H, W = shards.label_size(h, w); assert max(H, W) == 512 and abs(H/W-h/w) < 2/512
        L = ramp(h, w); out, ok = shards.resize_log_depth(L, np.ones((h, w), bool), (H, W)); assert ok.all() and out.dtype == np.float32
        err = np.abs(out-expected(h, w, H, W)); assert err.max() < 2e-3 and err[3:-3, 3:-3].max() < 1e-4, err.max()     # a sampled triangle is not quite centred: <= .03 px
        pil = np.asarray(Image.fromarray(L).resize((W, H), Image.BILINEAR)); assert np.abs(out-pil).max() < 1e-5         # the same kernel as PIL's
        v = np.ones((h, w), bool); v[:, :w//3] = False; v[h//4:h//2, w//2:3*w//4] = False; Lg = np.where(v, L, 50.); Lg[0, -1] = np.nan
        out, ok = shards.resize_log_depth(Lg, v, (H, W)); e = expected(h, w, H, W)
        assert np.abs(out-e)[ok].max() < 8e-3 and (out[~ok] == 0).all()           # garbage (50) and NaN never enter a valid value
        rows = np.minimum(((np.arange(H)+.5)*h/H).astype(int), h-1); cols = np.minimum(((np.arange(W)+.5)*w/W).astype(int), w-1)
        assert (ok == (v & np.isfinite(Lg))[rows][:, cols]).all()                  # valid = nearest


def test_labels_format_counts_and_failures(tmp_path, fake, monkeypatch):
    wfile = tmp_path/'w.pt'; wfile.write_bytes(b'weights'); monkeypatch.setattr(models, 'weights', lambda name: [str(wfile)])
    root = make_root(tmp_path/'ng'); assert run(root, '--cam', 'U', '--shards', '0:3', '--max-fail', '1') == 0
    ldir = shards.label_dir(root, 'moge2', 'U'); done = shards.read_done(ldir); assert sorted(done) == [0, 1]   # shard 2 is absent
    m0 = members(shards.label_shard(root, 'moge2', 'U', 0)); assert [n for n, _ in m0] == ['a_big.npz', 'a_small.npz', 'a_holes.npz']
    for n, b in m0 + members(shards.label_shard(root, 'moge2', 'U', 1)):
        d = shards.decode_label(b); w, h = int(d['w']), int(d['h']); H, W = shards.label_size(h, w)
        assert set(d) == set(shards.LABEL_KEYS) and d['logd'].dtype == np.float16 and d['valid'].dtype == np.uint8 and d['logd'].shape == (H, W) == d['valid'].shape
        assert d['fov_x'].dtype == np.float32 and float(d['fov_x']) == 60. and str(d['teacher']) == 'moge2' and str(d['cam']) == 'U' and int(d['tokens']) == -1
        assert all(d[k].ndim == 0 for k in ('own_mask', 'fov_x', 'teacher', 'cam', 'tokens', 'w', 'h')) and max(H, W) == 512 and d['own_mask'].dtype == np.uint8 and int(d['own_mask']) == 0
        ok = d['valid'] == 1; err = np.abs(d['logd'].astype(np.float32)-expected(h, w, H, W))[ok]
        assert err.max() < (1.2e-2 if 'holes' in n else 4e-3), (n, err.max())     # float16 steps are <= .002 here
        assert (d['logd'][~ok] == 0).all()
        if 'holes' in n:
            assert not ok[:, :W//3-1].any() and ok.mean() > .5
    r = done[0]; assert (r['photos'], r['tried'], r['labelled'], r['failed'], r['skipped_no_exif']) == (6, 6, 3, 3, 0) and r['complete'] and r['tokens'] == -1
    assert r['weights'] == {'w.pt': shards.sha256_file(wfile)} and r['label_sha256'] == shards.sha256_file(shards.label_shard(root, 'moge2', 'U', 0)) and r['gpu'] == 'cpu'
    assert r['image_sha256'] == shards.sha256_file(shards.image_shard(root, 0)) and len(r['code_digest']) == 64 and set(r['code']) == {'label', 'models', 'shards', 'depth_guard'}
    f = {x['key']: x['reason'] for x in shards.read_failures(ldir)}; assert sorted(f) == ['a_bad', 'a_broken', 'a_onepix']
    assert f['a_bad'].startswith('BadDepth') and f['a_broken'].startswith('decode') and 'no valid pixel' in f['a_onepix']
    assert not [p for p in os.listdir(ldir) if p.endswith('.part')]
    assert shards.LabelShard(shards.label_shard(root, 'moge2', 'U', 1)).get('b_2')['w'] == 800             # random access by key
    assert [k for k, _, _ in shards.iter_images(shards.image_shard(root, 1))] == ['b_0', 'b_1', 'b_2']


def test_resume_skips_done_shards_and_redoes_partial_ones(tmp_path, fake, monkeypatch):
    root = make_root(tmp_path/'ng'); assert run(root, '--cam', 'U', '--shards', '1:2', '--limit', '2') == 0
    ldir = shards.label_dir(root, 'moge2', 'U'); assert shards.read_done(ldir) == {} and shards.read_done(ldir, complete_only=False)[1]['labelled'] == 2
    assert run(root, '--cam', 'U', '--shards', '0:2', '--max-fail', '1') == 0; done = shards.read_done(ldir); assert done[1]['labelled'] == 3 and done[1]['complete']
    path = shards.label_shard(root, 'moge2', 'U', 1); before = (open(path, 'rb').read(), open(os.path.join(ldir, 'done.jsonl')).read()); n = len(fake.calls)

    def no_load(name, dev='cuda'):
        raise AssertionError('loaded a model with nothing to do')
    monkeypatch.setattr(models, 'load', no_load)
    assert run(root, '--cam', 'U', '--shards', '0:2', '--max-fail', '1') == 0 and len(fake.calls) == n
    assert (open(path, 'rb').read(), open(os.path.join(ldir, 'done.jsonl')).read()) == before
    assert run(root, '--cam', 'U', '--shards', '0:2', '--tokens', '1800') == 2          # another token count is refused in the same label directory


def test_k_mode_uses_the_exif_angle_and_skips_photos_without_it(tmp_path, fake):
    root = make_root(tmp_path/'ng'); assert run(root, '--cam', 'K', '--shards', '1:2') == 0
    r = shards.read_done(shards.label_dir(root, 'moge2', 'K'))[1]; assert (r['photos'], r['tried'], r['labelled'], r['skipped_no_exif']) == (3, 2, 2, 1) and r['fov_k_max_dev_deg'] < 1e-9
    assert [c[0] for c in fake.calls] == ['b_0', 'b_2']
    for key, K, _ in fake.calls:
        _, w, h, fov = next(p for p in SHARDS[1] if p[0] == key)
        assert np.allclose(K, [[w/(2*math.tan(math.radians(fov)/2)), 0, w/2], [0, w/(2*math.tan(math.radians(fov)/2)), h/2], [0, 0, 1]])
        assert abs(models.fov_from_K(K, w)-fov) < 1e-9
        d = shards.LabelShard(shards.label_shard(root, 'moge2', 'K', 1)).get(key); assert str(d['cam']) == 'K' and float(d['fov_x']) == np.float32(fov)


def test_same_input_same_bytes(tmp_path, fake):
    a, b = make_root(tmp_path/'a'), make_root(tmp_path/'b')
    for r in (a, b):
        assert run(r, '--cam', 'U', '--shards', '0:2', '--max-fail', '1', '--workers', '3') == 0
    for i in (0, 1):
        assert open(shards.label_shard(a, 'moge2', 'U', i), 'rb').read() == open(shards.label_shard(b, 'moge2', 'U', i), 'rb').read()


def test_too_many_failures_stop_without_marking_done(tmp_path, fake):
    root = make_root(tmp_path/'ng'); assert run(root, '--cam', 'U', '--shards', '0:2') == 3              # 3 of 6 failed > 5%
    ldir = shards.label_dir(root, 'moge2', 'U'); assert shards.read_done(ldir, complete_only=False) == {} and shards.read_failures(ldir) == []
    lines = shards.read_jsonl(os.path.join(ldir, 'failures.jsonl')); assert len(lines) == 3 and all(x['stopped'] for x in lines)
    assert not os.path.exists(shards.label_shard(root, 'moge2', 'U', 0)) and not os.path.exists(shards.label_shard(root, 'moge2', 'U', 0)+'.part')


def test_a_shard_being_written_is_left_alone(tmp_path, fake):
    root = make_root(tmp_path/'ng'); busy = shards.ShardWriter(shards.label_shard(root, 'moge2', 'U', 1))
    try:
        assert run(root, '--cam', 'U', '--shards', '1:2') == 0 and shards.read_done(shards.label_dir(root, 'moge2', 'U')) == {}
    finally:
        busy.abort()


def test_writer_and_jsonl_survive_crashes(tmp_path):
    p = str(tmp_path/'x.tar')
    with pytest.raises(RuntimeError):
        with shards.ShardWriter(p) as w:
            w.add('k.npz', b'1'); raise RuntimeError
    assert not os.path.exists(p) and not os.path.exists(p+'.part')
    j = str(tmp_path/'done.jsonl'); open(j, 'w').write('{"shard": 1, "run": "a"}\n{"shard": 2, "ru'); shards.append_jsonl(j, [dict(shard=3, run='b')])
    assert [r['shard'] for r in shards.read_jsonl(j)] == [1, 3]
    with pytest.raises(ValueError):
        shards.check_label(dict(logd=np.zeros((2, 2), np.float32)))


def test_slurm_time():
    assert label.slurm_seconds('1-02:03:04') == 93784 and label.slurm_seconds('05:00') == 300 and label.slurm_seconds('2:00:00') == 7200


def test_new_model_names(monkeypatch):
    assert {'moge2_vitb', 'moge2_vits', 'depthpro2_h', 'da3metric_l'} <= set(models.NAMES)
    monkeypatch.delenv('NG_ALLOW_DEPTHPRO2', raising=False)
    with pytest.raises(PermissionError):
        models.build('depthpro2_h', 'cpu')
    if not os.path.isdir(models.HUB):              # da3metric_l is no longer a stub (EXTRA_MODELS.md); without the weights it stops before importing anything
        with pytest.raises(FileNotFoundError, match='da3metric_l'):
            models.build('da3metric_l', 'cpu')
    for n in ('moge2_vitb', 'moge2_vits'):
        assert models.REPOS[n] == (f'microsoft/moge-2-{n[-4:]}-normal', 'model.pt')
        if not os.path.isdir(models.HUB):
            with pytest.raises(FileNotFoundError):
                models.build(n, 'cpu')
    assert [os.path.basename(os.path.dirname(p)) for p in models.weights('depthpro2_h')] == ['DepthPro2-H', 'DepthPro2-focal']
    with pytest.raises(ValueError):
        models.weights('no_such_model')


def test_own_validity(tmp_path, fake):
    """valid = finite & > 0 & the model's own mask when it gives one (own_mask 1); without one, depth < 1000 m (own_mask 0)"""
    root = make_root(tmp_path/'ng', {0: [('c_mask', 640, 480, None), ('c_far', 640, 480, None), ('c_plain', 640, 480, None)]})
    assert run(root, '--cam', 'U', '--shards', '0:1') == 0
    L = shards.LabelShard(shards.label_shard(root, 'moge2', 'U', 0)); H, W = 384, 512
    m, f, p = L.get('c_mask'), L.get('c_far'), L.get('c_plain')
    assert int(m['own_mask']) == 1 and int(f['own_mask']) == 0 and int(p['own_mask']) == 0
    assert not m['valid'][:H//2].any() and m['valid'][H//2:].all() and (m['logd'][:H//2] == 0).all()        # finite depth under the model's mask is still not valid
    assert not f['valid'][:H//4].any() and f['valid'][H//4:].all() and p['valid'].all()
    assert shards.read_done(shards.label_dir(root, 'moge2', 'U'))[0]['own_mask'] == 1


def test_bf16_runs_under_autocast_and_settings_do_not_mix(tmp_path, fake, monkeypatch):
    root = make_root(tmp_path/'ng'); ldir = shards.label_dir(root, 'moge2', 'U')
    assert run(root, '--cam', 'U', '--shards', '1:2', '--dtype', 'bf16') == 0
    r = shards.read_done(ldir)[1]; assert r['dtype'] == 'bf16' and r['autocast_forward_calls'] == 3 and fake.m.seen == [True]*3
    assert run(root, '--cam', 'U', '--shards', '0:1', '--max-fail', '1') == 2                            # fp32 into a bf16 directory is refused
    f2 = Fake(); monkeypatch.setattr(models, 'load', lambda name, dev='cuda': f2)                       # one model per process, as on the cluster
    fp = make_root(tmp_path/'fp'); assert run(fp, '--cam', 'U', '--shards', '1:2') == 0 and f2.m.seen == [False]*3
    assert shards.read_done(shards.label_dir(fp, 'moge2', 'U'))[1]['dtype'] == 'fp32'


def test_smoke_fov_only_on_smoke_shards(tmp_path, fake):
    spec = {0: [('s_0', 640, 480, None), ('s_1', 480, 640, None)]}; root = make_root(tmp_path/'ng', spec, source='smoke')
    assert run(root, '--cam', 'K', '--shards', '0:1', '--smoke-fov', '60') == 0
    r = shards.read_done(shards.label_dir(root, 'moge2', 'K'))[0]; assert r['smoke_fov'] == 60. and (r['labelled'], r['skipped_no_exif']) == (2, 0)
    assert all(abs(models.fov_from_K(K, w) - 60.) < 1e-9 for (_, K, _), (_, w, _, _) in zip(fake.calls, spec[0]))
    assert run(root, '--cam', 'K', '--shards', '0:1') == 2                                                 # a real K run into the smoke directory is refused
    other = make_root(tmp_path/'real', spec)
    with pytest.raises(SystemExit):
        run(other, '--cam', 'K', '--shards', '0:1', '--smoke-fov', '60')
    assert not os.path.exists(shards.label_shard(other, 'moge2', 'K', 0)) and shards.read_done(shards.label_dir(other, 'moge2', 'K'), complete_only=False) == {}
    with pytest.raises(SystemExit):
        run(root, '--cam', 'U', '--shards', '0:1', '--smoke-fov', '60')


def test_u_refused_for_models_that_need_the_camera(tmp_path, fake, monkeypatch, capsys):
    """--cam U stops (exit 2, nothing written) for a name in models.NEEDS_K before loading it, and for a loaded model whose class says NEEDS_K; K mode runs"""
    root = make_root(tmp_path/'ng'); loads = []; monkeypatch.setattr(models, 'load', lambda name, dev='cuda': loads.append(name) or fake)
    assert 'da3metric_l' in models.NEEDS_K and models.DA3Metric.NEEDS_K
    da3 = lambda *a: label.main(len(a)+7, 'label.py', '--teacher', 'da3metric_l', '--root', root, '--device', 'cpu', *a)
    assert da3('--cam', 'U', '--shards', '0:2') == 2 and loads == [] and 'needs the camera' in capsys.readouterr().out
    assert not os.path.exists(shards.label_dir(root, 'da3metric_l', 'U'))
    fake.NEEDS_K = True
    assert run(root, '--cam', 'U', '--shards', '0:2') == 2 and loads == ['moge2'] and fake.calls == [] and 'needs the camera' in capsys.readouterr().out
    assert shards.read_done(shards.label_dir(root, 'moge2', 'U'), complete_only=False) == {} and not os.path.exists(shards.label_shard(root, 'moge2', 'U', 1))
    assert da3('--cam', 'K', '--shards', '1:2') == 0 and shards.read_done(shards.label_dir(root, 'da3metric_l', 'K'))[1]['labelled'] == 2


def test_models_return_mask_only_when_asked():
    """The wrappers of models.py answer as before; return_mask=True adds the model's own mask (MoGe-like, > .5) or None."""
    hw = (48, 64); rgb = np.zeros((*hw, 3), np.uint8); I = torch.eye(3); d = np.full(hw, 3., np.float32); mk = torch.zeros(hw); mk[24:] = .9

    def moge(with_mask):
        m = models.MoGeLike.__new__(models.MoGeLike); m.dev, m.key, m.name = 'cpu', 'depth', 'moge2'
        m.m = type('Net', (), dict(infer=lambda s, x, **k: dict(depth=torch.from_numpy(d.copy()), intrinsics=I) | (dict(mask=mk) if with_mask else {})))(); return m
    for w in (True, False):
        a, b = moge(w).predict(rgb), moge(w).predict(rgb, return_mask=True)
        assert set(a) == {'depth', 'fov_x'} and (a['depth'] == b['depth']).all() and a['fov_x'] == b['fov_x']
        assert (b['mask'] is None) if not w else (b['mask'].dtype == bool and not b['mask'][:24].any() and b['mask'][24:].all())
    u = models.Uni.__new__(models.Uni); u.dev, u.kind, u.name = 'cpu', 'unidepth', 'unidepth_v2'; p = torch.from_numpy(d.copy())[None].repeat(3, 1, 1)[None]
    u.m = type('Net', (), dict(infer=lambda s, x, c: dict(points=p, depth=p[:, 2:], intrinsics=I[None])))()
    a, b = u.predict(rgb), u.predict(rgb, return_mask=True); assert set(a) == {'depth', 'fov_x'} and b['mask'] is None and (a['depth'] == b['depth']).all()


def test_check_and_parity(tmp_path, fake, capsys):
    a, b = make_root(tmp_path/'a'), make_root(tmp_path/'b')
    for r in (a, b):
        assert run(r, '--cam', 'U', '--shards', '1:2') == 0
    da, db = shards.label_dir(a, 'moge2', 'U'), shards.label_dir(b, 'moge2', 'U')
    assert shards.main(3, 'shards.py', 'check', da) == 0 and 'CHECK OK' in capsys.readouterr().out
    o = shards.parity(da, db); assert o['photos'] == 3 and o['identical'] and o['d_size']['max'] == 0
    p = shards.label_shard(b, 'moge2', 'U', 1); items = list(shards.iter_labels(p)); os.unlink(p)
    with shards.ShardWriter(p) as w:                                                                       # B = A with log depth + .01 (a 1% larger scale)
        for k, d in items:
            v = d['valid'] == 1
            w.add(f'{k}.npz', shards.encode_label(np.where(v, d['logd'].astype(np.float32)+.01, 0), v, int(d['own_mask']), float(d['fov_x']), 'moge2', 'U', int(d['tokens']), int(d['w']), int(d['h'])))
    o = shards.parity(da, db); assert abs(o['d_size']['median']-.01) < 2e-3 and abs(o['d_logscale']['median']-.01) < 2e-3 and not o['identical']
    assert shards.main(3, 'shards.py', 'check', db) == 1                                                  # its sha256 no longer matches done.jsonl


def test_make_test_shard(tmp_path, fake):
    import make_test_shard as M
    src = tmp_path/'photos'; (src/'walk_b').mkdir(parents=True); (src/'walk_a').mkdir()
    rng = np.random.default_rng(1); pic = lambda w, h: Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    pic(2000, 1500).save(src/'walk_a'/'0_big.jpg', quality=90)                                           # resized to 1024 x 768
    pic(640, 480).save(src/'walk_a'/'1_small.jpg', quality=90)                                           # copied byte for byte
    ex = Image.Exif(); ex[0x0112] = 6; pic(640, 480).save(src/'walk_a'/'2_turned.jpg', quality=90, exif=ex.tobytes())   # stored upright: 480 x 640
    Image.fromarray(rng.integers(0, 60000, (480, 640), dtype=np.uint16)).save(src/'walk_b'/'3_depth.png')   # 16-bit: passed over
    Image.fromarray(rng.integers(0, 256, (480, 640), dtype=np.uint8)).save(src/'walk_b'/'4_mask.png')      # grey: passed over
    pic(800, 600).save(src/'walk_b'/'5_rgb.png'); (src/'notes.txt').write_text('x')
    root = str(tmp_path/'smoke'); assert M.main(5, 'make_test_shard.py', str(src), root, '--n', '4') == 0
    got = list(shards.iter_images(shards.image_shard(root, 0)))
    assert [(m['url'], m['w'], m['h'], m['w0'], m['h0']) for _, m, _ in got] == [('walk_a/0_big.jpg', 1024, 768, 2000, 1500), ('walk_a/1_small.jpg', 640, 480, 640, 480),
                                                                                ('walk_a/2_turned.jpg', 480, 640, 480, 640), ('walk_b/5_rgb.png', 800, 600, 800, 600)]
    assert all(rgb.shape == (m['h'], m['w'], 3) and m['source'] == 'smoke' and m['fov_x_exif'] is None and len(m['phash']) == 16 and shards.KEY_RE.match(k) for k, m, rgb in got)
    assert shards.ImageShard(shards.image_shard(root, 0)).get(got[1][0], decode=False)[1] == (src/'walk_a'/'1_small.jpg').read_bytes()
    first = open(shards.image_shard(root, 0), 'rb').read(); assert M.main(5, 'make_test_shard.py', str(src), root, '--n', '4') == 2       # no overwrite without --force
    assert M.main(6, 'make_test_shard.py', str(src), root, '--n', '4', '--force') == 0 and open(shards.image_shard(root, 0), 'rb').read() == first
    assert len(open(os.path.join(root, 'manifests', 'images.jsonl')).readlines()) == 4
    assert run(root, '--cam', 'K', '--shards', '0:1', '--smoke-fov', '60') == 0 and shards.read_done(shards.label_dir(root, 'moge2', 'K'))[0]['labelled'] == 4
    assert M.main(5, 'make_test_shard.py', str(src), str(tmp_path/'x'), '--n', '6') == 2                   # only 4 colour photos
