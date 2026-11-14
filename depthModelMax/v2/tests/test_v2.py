"""Unit tests for DepthModelMax V2 (CPU, no downloads).

  python -m unittest depthModelMax.v2.tests.test_v2 -v
"""

from __future__ import annotations

import http.server
import json
import math
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from depthModelMax.v2.data import common, nyu
from depthModelMax.v2.data.dataset import TrainDataset, WeightedDistributedSampler, build_splits
from depthModelMax.v2.losses import ABLATIONS, LossConfig, compute_losses, make_targets
from depthModelMax.v2.model import CurveFit, DepthModelV2, MixtureHead, ModelConfig, init_from_checkpoint, prepare_input


def tiny(head='direct', refiner=True, **kw):
    return DepthModelV2(ModelConfig(backbone='small', head=head, bins=16, refiner=refiner, pretrained=False,
                                    backbone_overrides={'depth': 4}, query_channels=16, query_dim=32, query_rank=4,
                                    query_heads=2, infer_queries=12, fit_candidates=128, mixture_components=6, **kw))


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static server honouring single Range requests (or ignoring them when ``ranges`` is False)."""
    ranges = True

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        rng = self.headers.get('Range')
        if rng and self.ranges:
            start, _, end = rng.replace('bytes=', '').partition('-')
            start, end = int(start), int(end) if end else len(data) - 1
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
            body = data[start:end + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(directory: Path, ranges: bool):
    handler = type('H', (RangeHandler,), {'ranges': ranges})
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), lambda *a, **k: handler(*a, directory=str(directory), **k))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_address[1]}'


def fake_nyu_zip(path: Path, counts=(6, 4), size=(48, 64)) -> None:
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, 'w') as z:
        for split, n in zip(('train', 'val'), counts):
            for i in range(n):
                rgb = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
                depth = rng.integers(500, 9000, size, dtype=np.uint16)  # millimetres
                depth[:4] = 0
                z.writestr(f'nyu-depth-png/images/{split}/nyu_{i:04d}.jpg', cv2.imencode('.png', rgb)[1].tobytes())
                z.writestr(f'nyu-depth-png/depth/{split}/nyu_{i:04d}.png', cv2.imencode('.png', depth)[1].tobytes())


class DownloadTests(unittest.TestCase):
    def test_resume_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'src').mkdir()
            payload = np.random.default_rng(1).bytes(3_000_000)
            (d / 'src' / 'f.bin').write_bytes(payload)
            for ranges in (True, False):
                server, url = serve(d / 'src', ranges)
                try:
                    dest = d / f'out{ranges}' / 'f.bin'
                    dest.parent.mkdir()
                    dest.with_name('f.bin.part').write_bytes(payload[:1_000_000])  # simulated interruption
                    common.download(f'{url}/f.bin', dest, expected_size=len(payload),
                                    md5=__import__('hashlib').md5(payload).hexdigest())
                    self.assertEqual(dest.read_bytes(), payload)
                finally:
                    server.shutdown()

    def test_md5_mismatch_kept_aside(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'src').mkdir()
            (d / 'src' / 'f.bin').write_bytes(b'x' * 1000)
            server, url = serve(d / 'src', True)
            try:
                with self.assertRaises(IOError):
                    common.download(f'{url}/f.bin', d / 'f.bin', md5='0' * 32)
                self.assertFalse((d / 'f.bin').exists())
                self.assertTrue(list(d.glob('f.bin.part.badmd5-*')))
            finally:
                server.shutdown()


class NyuRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.legacy = (self.root / 'legacyA', self.root / 'legacyB')
        self._orig = (nyu.LEGACY_ROOTS, nyu.COUNTS, nyu.ARCHIVE_SIZE)
        nyu.LEGACY_ROOTS = self.legacy
        nyu.COUNTS = {'train': 6, 'val': 4}
        self.legacy[1].mkdir(parents=True)
        fake_nyu_zip(self.legacy[1] / 'nyu-depth-png.zip')
        nyu.ARCHIVE_SIZE = (self.legacy[1] / 'nyu-depth-png.zip').stat().st_size

    def tearDown(self):
        nyu.LEGACY_ROOTS, nyu.COUNTS, nyu.ARCHIVE_SIZE = self._orig
        self.tmp.cleanup()

    def test_reuses_other_trainers_archive_and_units(self):
        # Training caches round each side to a multiple of 16 (cache_shape). Use a 4:3 archive whose training
        # scale lands exactly on that grid, like NYU's 480x640 -> 384x512 in production: 96x128 at short side
        # 48 -> 48x64, a real 2x downscale with the aspect ratio preserved exactly.
        archive = self.legacy[1] / 'nyu-depth-png.zip'
        fake_nyu_zip(archive, size=(96, 128))
        nyu.ARCHIVE_SIZE = archive.stat().st_size
        cache = self.root / 'cache'
        nyu.prepare(cache, train_short=48)
        tr, te = common.split_dir(cache, 'nyu', 'train'), common.split_dir(cache, 'nyu', 'test')
        self.assertTrue(common.validate_split(tr)[0] and common.validate_split(te)[0])
        meta = common.read_meta(te)
        self.assertTrue(meta['official_eval'])
        self.assertEqual((meta['height'], meta['width']), (96, 128))  # eval kept at native size
        meta_tr = common.read_meta(tr)
        self.assertEqual((meta_tr['height'], meta_tr['width']), (48, 64))  # short side 48, multiples of 16
        self.assertEqual(meta_tr['width'] / meta_tr['height'], 128 / 96)  # aspect kept
        self.assertEqual(common.cache_shape(480, 640, 384, 16), (384, 512))  # the production NYU cache, also exact
        depth = np.load(te / 'depth.npy').astype(np.float32)
        self.assertTrue(((depth == 0) | ((depth >= 0.5) & (depth <= 9.0))).all())  # millimetres -> metres
        self.assertTrue((depth[:, :4] == 0).all())  # invalid pixels stay invalid

    def test_detects_truncated_cache_and_regenerates(self):
        cache = self.root / 'cache'
        nyu.prepare(cache, train_short=32)
        tr = common.split_dir(cache, 'nyu', 'train')
        data = (tr / 'depth.npy').read_bytes()
        (tr / 'depth.npy').write_bytes(data[:len(data) // 2])
        self.assertFalse(common.validate_split(tr)[0])
        nyu.prepare(cache, train_short=32)
        self.assertTrue(common.validate_split(tr)[0])
        self.assertTrue(list(tr.parent.glob('train.invalid-*')))  # bad copy moved aside, not deleted

    def test_missing_marker_is_not_reused(self):
        cache = self.root / 'cache'
        nyu.prepare(cache, train_short=32)
        (common.split_dir(cache, 'nyu', 'test') / 'COMPLETE').unlink()
        self.assertFalse(common.validate_split(common.split_dir(cache, 'nyu', 'test'))[0])

    def test_corrupt_archive_rejected(self):
        archive = self.legacy[1] / 'nyu-depth-png.zip'
        blob = bytearray(archive.read_bytes())
        blob[200:260] = b'\0' * 60
        archive.write_bytes(bytes(blob))
        self.assertIsNone(nyu.find_archive(self.root / 'cache'))

    def test_official_test_never_trains(self):
        cache = self.root / 'cache'
        nyu.prepare(cache, train_short=32)
        train, val, _ = build_splits(cache, ['nyu'])
        self.assertTrue(all('test' not in str(s.path) for s in train + val))


def perturb(model, std=0.02):
    """Give zero-initialised layers small random weights so every path carries gradient (simulates training)."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if p.numel() and not p.abs().sum():
                p.add_(torch.randn(p.shape, generator=g) * std)
    return model


def batch(B=2, H=56, W=70, seed=0):
    torch.manual_seed(seed)
    depth = torch.exp(torch.rand(B, 1, H, W) * 3 - 0.5)               # 0.6 .. 12 m
    depth[:, :, :, W // 2:] *= 3                                       # a depth edge
    mask = torch.rand(B, 1, H, W) > 0.2
    return torch.randn(B, 3, H, W), depth * mask, mask, torch.full((B,), 0.1), torch.full((B,), 50.0)


def run_losses(model, cfg, x, depth, mask, lo, hi, decode='soft'):
    t = make_targets(depth, mask, lo, hi, cfg, model.log_min, model.log_max)
    if model.is_query_head:
        cam = camera_for(x.shape[0], x.shape[-2], x.shape[-1]) if model.config.camera_rays else None
        out = model(x, queries=t['recovery_queries'], extra_queries=t['supervision_queries'], decode=decode, camera=cam)
    else:
        out = model(x)
    return out, compute_losses(model, out, t, cfg)


class ModelLossTests(unittest.TestCase):
    def test_every_ablation_gives_finite_gradients(self):
        for name, ab in ABLATIONS.items():
            model = perturb(tiny(ab['head'], **ab.get('model', {})))
            cfg = LossConfig(**ab['loss'])
            x, depth, mask, lo, hi = batch()
            _, terms = run_losses(model, cfg, x, depth, mask, lo, hi)
            for k, v in terms.items():
                self.assertTrue(torch.isfinite(v), f'{name}/{k}')
            weights = {'l1log', 'silog', 'grad', 'coarse', 'ratio', 'consistency', 'aux', 'dist'}
            active = [k for k in weights if getattr(cfg, k) > 0 and k in terms]
            self.assertTrue(active, name)
            for k in active:
                model.zero_grad()
                _, terms = run_losses(model, cfg, x, depth, mask, lo, hi)
                terms[k].backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads, f'{name}/{k} produced no gradient')
                self.assertTrue(all(torch.isfinite(g).all() for g in grads), f'{name}/{k} non-finite gradient')

    def test_empty_mask_and_extreme_depths(self):
        for head in ('bins', 'query', 'mixture'):
            model = perturb(tiny(head))
            x, depth, mask, lo, hi = batch()
            cfg = LossConfig(ratio=0.5, dist=0.1 if head == 'bins' else 0.0, consistency=0.1 if head != 'bins' else 0.0)
            _, terms = run_losses(model, cfg, x, depth, torch.zeros_like(mask), lo, hi)
            self.assertTrue(all(torch.isfinite(v) for v in terms.values()), head)
            far = torch.where(mask, torch.full_like(depth, 1e4), depth)
            near = torch.where(mask, torch.full_like(depth, 1e-4), depth)
            edge = torch.where(mask, torch.full_like(depth, 299.0), depth)
            for d in (far, near, edge):
                model.zero_grad()
                _, terms = run_losses(model, cfg, x, d, mask, lo, hi)
                terms['total'].backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None), head)

    def test_ratio_response_matches_definition(self):
        model = tiny('direct', refiner=False)
        out = model(torch.randn(1, 3, 28, 28))
        q = torch.tensor([[0.5, 3.0, 40.0]])
        z = out['depth'].flatten()
        expected = torch.minimum(q[0][:, None] / z, z / q[0][:, None])
        self.assertTrue(torch.allclose(model.ratio_response(out, q)[0].flatten(1), expected, atol=1e-5))
        bins = tiny('bins', refiner=False)
        r = bins.ratio_response(bins(torch.randn(1, 3, 28, 28)), q)
        self.assertTrue(((r >= 0) & (r <= 1 + 1e-6)).all())

    def test_output_is_metric_range_and_shapes(self):
        for head in ('direct', 'query', 'mixture'):
            model = tiny(head)
            out = model(torch.randn(2, 3, 56, 84))
            self.assertEqual(out['depth'].shape, (2, 1, 56, 84))
            self.assertTrue((out['depth'] >= 0.05 - 1e-4).all() and (out['depth'] <= 300 + 1e-2).all())
            self.assertEqual(model.predict(torch.rand(1, 3, 50, 77)).shape, (1, 50, 77))
            if head != 'direct':
                self.assertEqual(out['S'].shape[:2], (2, model.config.infer_queries))
                for decode in ('soft', 'hard', 'hard_refined'):
                    self.assertEqual(model.predict(torch.rand(1, 3, 50, 77), decode=decode).shape, (1, 50, 77))


class QueryHeadTests(unittest.TestCase):
    """The learned query decoder must depend on q, and depth losses must reach it through the curve fit."""

    def test_fresh_initialization_depends_on_query_and_trains_distance_encoder(self):
        model = tiny('query')                       # no perturb(): the real initialization
        x, depth, mask, lo, hi = batch()
        model.eval()
        with torch.no_grad():
            S = model.query_responses(model.shared_features(x), torch.tensor([[0.3, 1.0, 3.0, 10.0, 60.0]]).expand(2, -1))
        self.assertGreater(float(S.std(1).mean()), 1e-5)
        self.assertTrue(((S > 0.1) & (S < 0.5)).all())   # starts near 0.27, far from saturation
        model.train()
        for cfg in (LossConfig(l1log=0, silog=0, grad=0, coarse=0, ratio=1.0), LossConfig(ratio=0)):
            model.zero_grad()
            _, terms = run_losses(model, cfg, x, depth, mask, lo, hi)
            terms['total'].backward()
            g = [p.grad for n, p in model.named_parameters() if n.startswith('query.distance.')]
            self.assertTrue(all(t is not None and torch.isfinite(t).all() for t in g))
            self.assertGreater(sum(float(t.abs().sum()) for t in g), 0.0)

    def test_responses_depend_on_query_distance(self):
        model = perturb(tiny('query'), std=0.2).eval()
        x = torch.randn(1, 3, 56, 70)
        sh = model.shared_features(x)
        q = torch.tensor([[0.5, 2.0, 8.0, 40.0]])
        S = model.query_responses(sh, q)
        self.assertGreater(float((S[:, 0] - S[:, 3]).abs().mean()), 1e-4)
        # d S / d log q through the learned computation (no depth is involved anywhere)
        log_q = q.log().requires_grad_(True)
        logits = model.query(sh['qf'], sh['basis'], sh['tokens'], log_q)
        (g,) = torch.autograd.grad(logits.sum(), log_q)
        self.assertTrue(torch.isfinite(g).all() and float(g.abs().min()) > 0)

    def test_shared_features_do_not_depend_on_queries(self):
        model = perturb(tiny('query')).eval()
        x = torch.randn(1, 3, 56, 70)
        a = model(x, queries=torch.tensor([[1.0, 5.0, 25.0]]))
        b = model(x, queries=torch.tensor([[1.0, 5.0, 25.0]]), extra_queries=torch.tensor([[3.0, 9.0]]))
        self.assertTrue(torch.allclose(a['S'], b['S'][:, :3], atol=1e-5))     # extra queries never change others
        self.assertTrue(torch.allclose(a['log_depth'], b['log_depth'], atol=1e-5))

    def _grads(self, model, cfg):
        x, depth, mask, lo, hi = batch()
        model.zero_grad()
        _, terms = run_losses(model, cfg, x, depth, mask, lo, hi)
        terms['total'].backward()
        return {n: (p.grad.abs().sum().item() if p.grad is not None else 0.0) for n, p in model.named_parameters()}

    def test_similarity_loss_reaches_distance_encoder_and_decoder(self):
        g = self._grads(perturb(tiny('query')), LossConfig(l1log=0, silog=0, grad=0, coarse=0, ratio=1.0))
        for prefix in ('query.distance.', 'query.context.', 'query.film0.', 'query.blocks.0.film.', 'query.coef.',
                       'query.out.', 'query.inp.', 'head_trunk.'):
            self.assertGreater(sum(v for n, v in g.items() if n.startswith(prefix)), 0, prefix)

    def test_depth_loss_backpropagates_through_curve_fit(self):
        for refiner in (False, True):
            g = self._grads(perturb(tiny('query', refiner=refiner)), LossConfig(l1log=1.0, silog=0, grad=0, coarse=0, ratio=0))
            for prefix in ('query.distance.', 'query.film0.', 'query.out.', 'query.coef.'):
                self.assertGreater(sum(v for n, v in g.items() if n.startswith(prefix)), 0, f'{prefix} refiner={refiner}')

    def test_mixture_with_one_component_is_the_ratio_curve(self):
        lq = torch.tensor([[math.log(0.5), 0.0, math.log(7.0)]])
        centers = torch.full((1, 3, 2, 2), math.log(2.0))
        weights = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1).expand(1, 3, 2, 2)
        S = MixtureHead.responses(centers, weights, lq)
        expected = torch.tensor([0.25, 0.5, 2 / 7]).view(1, 3, 1, 1).expand_as(S)
        self.assertTrue(torch.allclose(S, expected, atol=1e-6))


class CurveFitTests(unittest.TestCase):
    def setUp(self):
        self.lo, self.hi = math.log(0.05), math.log(300.0)
        self.fit = CurveFit(self.lo, self.hi, 256, 0.5)
        self.lq = torch.linspace(self.lo, self.hi, 32)[None]

    def ideal(self, lz):
        return torch.exp(-(self.lq[:, :, None] - lz[None, None]).abs())       # (1,Q,N)

    def test_ideal_curves_are_recovered_over_the_whole_range(self):
        # Pure-Python replica of this fit: refined soft 0.000% (0.1-150 m) for 4-64 queries, <= 0.9% within 1% of
        # the 0.05 m floor for <= 16 queries; hard 0.67% (16 queries) / 0.29% (32 queries).
        lz = torch.linspace(self.lo, self.hi, 400)
        mid = (lz > math.log(0.1)) & (lz < math.log(150))
        for Q in (16, 32):
            lq = torch.linspace(self.lo, self.hi, Q)[None]
            S = torch.exp(-(lq[:, :, None] - lz[None, None]).abs())
            for hard, tol_all, tol_mid in ((True, 0.02, 0.01), (False, 0.012, 0.002)):
                u = self.fit(S, lq, 0.1, 0.6, hard=hard)['u'][0].clamp(self.lo, self.hi)
                err = (u - lz).abs()
                self.assertLess(float(err.max()), tol_all, f'Q={Q} hard={hard}')
                self.assertLess(float(err[mid].max()), tol_mid, f'Q={Q} hard={hard}')

    def test_refinement_removes_softmin_bias(self):
        lq = torch.linspace(self.lo, self.hi, 16)[None]
        lz = torch.linspace(math.log(0.1), math.log(150), 300)
        S = torch.exp(-(lq[:, :, None] - lz[None, None]).abs())
        raw = CurveFit(self.lo, self.hi, 256, 0.5, refine_steps=0)(S, lq, 0.1, 0.6)['u'][0]
        refined = self.fit(S, lq, 0.1, 0.6)['u'][0]
        self.assertGreater(float((raw - lz).abs().max()), 0.015)       # the bias that refinement fixes (~2.6%)
        self.assertLess(float((refined - lz).abs().max()), 0.002)

    def test_soft_fit_is_differentiable_and_stable(self):
        lz = torch.linspace(self.lo, self.hi, 50)
        for S in (self.ideal(lz), torch.zeros(1, 32, 50), torch.ones(1, 32, 50), torch.rand(1, 32, 50),
                  (self.ideal(lz) + 0.05 * torch.randn(1, 32, 50)).clamp(0, 1), self.ideal(lz).bfloat16().float()):
            S = S.clone().requires_grad_(True)
            for sigma in (0.0, 0.05, 0.1, 0.3, 1.0):
                res = self.fit(S, self.lq, sigma, 0.6)
                self.assertTrue(all(torch.isfinite(v).all() for v in res.values()))
                (g,) = torch.autograd.grad(res['u'].sum() + res['err'].sum(), S)
                self.assertTrue(torch.isfinite(g).all())

    def test_chunking_matches_one_pass(self):
        S = torch.rand(2, 32, 1000)
        lq = self.lq.expand(2, -1)
        a = self.fit(S, lq, 0.1, 0.6, chunk=128)['u']
        b = self.fit(S, lq, 0.1, 0.6, chunk=10 ** 6)['u']
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


class QuerySamplingTests(unittest.TestCase):
    def test_recovery_queries_ignore_ground_truth(self):
        cfg = LossConfig()
        _, depth, mask, lo, hi = batch()
        outs = []
        for d in (depth, depth * 7):
            g = torch.Generator().manual_seed(5)
            t = make_targets(d, mask, lo, hi, cfg, math.log(0.05), math.log(300), generator=g)
            outs.append(t)
            self.assertEqual(t['recovery_queries'].shape, (2, cfg.recovery_queries))
            self.assertEqual(t['supervision_queries'].shape, (2, cfg.supervision_queries))
            self.assertTrue(((t['supervision_queries'] >= 0.05 - 1e-6) & (t['supervision_queries'] <= 300 + 1e-3)).all())
        self.assertTrue(torch.equal(outs[0]['recovery_queries'], outs[1]['recovery_queries']))
        self.assertFalse(torch.equal(outs[0]['supervision_queries'], outs[1]['supervision_queries']))

    def test_edges_found_and_empty_images_fall_back(self):
        cfg = LossConfig()
        _, depth, mask, lo, hi = batch()
        t = make_targets(depth, mask, lo, hi, cfg, math.log(0.05), math.log(300))
        self.assertTrue(t['edge'].any())
        t = make_targets(depth, torch.zeros_like(mask), lo, hi, cfg, math.log(0.05), math.log(300))
        self.assertTrue(torch.isfinite(t['supervision_queries']).all())


class InputScaleTests(unittest.TestCase):
    def test_inference_matches_training_pixel_scale(self):
        x, valid = prepare_input(torch.rand(1, 3, 480, 640), 384)   # NYU native -> cache scale 384x512, padded
        self.assertEqual(valid, (384, 512))
        self.assertEqual(tuple(x.shape[-2:]), (392, 518))
        x, valid = prepare_input(torch.rand(1, 3, 384, 512), 384)   # cached images are not resized at all
        self.assertEqual(valid, (384, 512))


class CheckpointTests(unittest.TestCase):
    def test_full_state_roundtrip_and_export(self):
        from depthModelMax.v2 import export as exporter
        from depthModelMax.v2.model import load_inference
        from depthModelMax.v2.train import FULL_FORMAT, INFER_FORMAT, atomic_save, load_full, rng_state, set_rng_state
        model = tiny()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model(torch.randn(1, 3, 28, 28))['depth'].mean().backward()
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / 'run'
            path = run / 'checkpoints' / 'latest.pt'
            atomic_save({'format': FULL_FORMAT, 'model': model.state_dict(), 'optimizer': opt.state_dict(), 'step': 7,
                         'rng': rng_state(), 'model_config': model.config.to_dict(), 'best': None}, path)
            a = torch.rand(3)
            blob = load_full(path)
            set_rng_state(blob['rng'])
            self.assertTrue(torch.equal(torch.rand(3), a))
            model2 = tiny()
            model2.load_state_dict(blob['model'])
            opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            opt2.load_state_dict(blob['optimizer'])
            for s1, s2 in zip(opt.state.values(), opt2.state.values()):
                self.assertTrue(torch.equal(s1['exp_avg'], s2['exp_avg']))
            atomic_save({'format': INFER_FORMAT, 'state_dict': model.state_dict(), 'step': 7, 'val': None,
                         'model_config': {**model.config.to_dict(), 'pretrained': False}}, run / 'checkpoints' / 'best_infer.pt')
            out = exporter.export(run, 'best', 'fp32')
            loaded = load_inference(out)
            x = torch.rand(1, 3, 28, 28)
            self.assertTrue(torch.allclose(loaded.predict(x), model.eval().predict(x), atol=1e-5))


class InitFromCheckpointTests(unittest.TestCase):
    def test_reuses_compatible_weights_from_direct_checkpoint(self):
        from depthModelMax.v2.train import INFER_FORMAT, atomic_save
        old = perturb(tiny('direct'))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'best_infer.pt'
            atomic_save({'format': INFER_FORMAT, 'state_dict': old.state_dict(), 'step': 1600, 'val': None,
                         'model_config': {**old.config.to_dict(), 'pretrained': False}}, path)
            before = path.read_bytes()
            new = tiny('query')
            report = init_from_checkpoint(new, path, log=lambda *_: None)
            self.assertEqual(path.read_bytes(), before)                     # checkpoint is only read
            skipped = init_from_checkpoint(tiny('query'), path, exclude=[r'^refiner\.'], log=lambda *_: None)
            self.assertFalse(any(n.startswith('refiner.') for n in skipped['reused_names']))
            self.assertIn('refiner', skipped['excluded'])
        sd_old, sd_new = old.state_dict(), new.state_dict()
        for name in ('backbone.blocks.0.attn.qkv.weight', 'fusion.0.out.body.1.weight', 'head_trunk.1.0.weight',
                     'rgb_full.0.weight', 'feat_reduce.weight', 'refiner.correction.weight'):
            self.assertIn(name, report['reused_names'])
            self.assertTrue(torch.equal(sd_old[name], sd_new[name]), name)
        first = 'refiner.body.0.0.weight'
        self.assertTrue(any(e.startswith(first) for e in report['extended']))
        self.assertTrue(torch.equal(sd_new[first][:, :sd_old[first].shape[1]], sd_old[first]))
        self.assertEqual(float(sd_new[first][:, sd_old[first].shape[1]:].abs().sum()), 0.0)
        self.assertIn('head_out.weight', report['unused_in_checkpoint'])
        self.assertTrue(all(n.startswith(('query.',)) for n in report['new_names']))

    def test_query_model_save_and_reload(self):
        from depthModelMax.v2 import export as exporter
        from depthModelMax.v2.model import load_inference
        from depthModelMax.v2.train import INFER_FORMAT, atomic_save
        model = perturb(tiny('query')).eval()
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / 'run'
            atomic_save({'format': INFER_FORMAT, 'state_dict': model.state_dict(), 'step': 3, 'val': None,
                         'model_config': {**model.config.to_dict(), 'pretrained': False}}, run / 'checkpoints' / 'best_infer.pt')
            loaded = load_inference(exporter.export(run, 'best', 'fp32'))
            x = torch.rand(1, 3, 40, 52)
            self.assertTrue(torch.allclose(loaded.predict(x), model.predict(x), atol=1e-5))
            self.assertTrue(torch.allclose(loaded.predict(x, decode='hard'), model.predict(x, decode='hard'), atol=1e-5))


class DeviceGuardTests(unittest.TestCase):
    def test_training_refuses_cpu_without_opt_in(self):
        from depthModelMax.v2.train import setup_dist
        if torch.cuda.is_available():
            self.skipTest('CUDA present')
        with self.assertRaises(SystemExit):
            setup_dist(False)
        self.assertEqual(setup_dist(True)[3].type, 'cpu')


class SamplerTests(unittest.TestCase):
    def test_resumable_stream(self):
        class Fake:
            offsets = np.array([0, 10, 1010])
        s = WeightedDistributedSampler(Fake(), [1, 1], 200, rank=0, world=2, seed=3)
        full = list(iter(s))
        s.set_state(0, 37)
        self.assertEqual(list(iter(s)), full[37:])
        first = np.array(full) < 10
        self.assertGreater(first.mean(), 0.3)  # weights, not dataset size, decide the mix

    def test_domain_balanced_stream(self):
        class Fake:
            offsets = np.array([0, 10, 1010])
            groups = [[np.arange(10)], [np.arange(900), np.arange(900, 1000)]]   # dataset 1: 900 indoor, 100 outdoor
        s = WeightedDistributedSampler(Fake(), [1, 1], 4000, rank=0, world=1, seed=3, domain_balance=True)
        items = np.array(list(iter(s)))
        second = items[items >= 10] - 10
        self.assertGreater((second >= 900).mean(), 0.4)   # the small domain gets ~half of its dataset's draws
        s.set_state(0, 123)
        self.assertEqual(list(iter(s)), items[123:].tolist())



class ResumeOnFewerGpusTests(unittest.TestCase):
    """2-GPU checkpoint -> 1 GPU: data stream, optimizer state, sticky arguments, resume snapshots (CPU only)."""

    class Fake:
        offsets = np.array([0, 10, 1010])

    def test_two_to_one_gpu_sees_the_same_images_per_step(self):
        from depthModelMax.v2.schedule import convert_offset, stream_epoch_size
        size = stream_epoch_size(999, 2)
        ranks = [WeightedDistributedSampler(self.Fake(), [1, 1], 999, rank=r, world=2, seed=3, stream_size=size)
                 for r in range(2)]
        o = 4 * 2 * 37                        # batch 4 x accum 2 per rank, 37 optimizer steps done
        for s in ranks:
            s.set_state(0, o)
        nxt2 = sorted(sum((list(iter(s))[:8] for s in ranks), []))
        one = WeightedDistributedSampler(self.Fake(), [1, 1], 999, rank=0, world=1, seed=3, stream_size=size)
        one.set_state(0, convert_offset(o, 2, 1))
        self.assertEqual(sorted(list(iter(one))[:16]), nxt2)

    def test_uneven_stream_gives_every_rank_the_same_length(self):
        ranks = [WeightedDistributedSampler(self.Fake(), [1, 1], 0, rank=r, world=2, seed=3, stream_size=1001)
                 for r in range(2)]
        self.assertEqual(len(list(iter(ranks[0]))), len(list(iter(ranks[1]))))
        self.assertEqual(len(ranks[0]), 501)

    def test_world_divisible_stream_is_unchanged(self):
        old = WeightedDistributedSampler(self.Fake(), [1, 1], 1000, rank=1, world=2, seed=5)
        new = WeightedDistributedSampler(self.Fake(), [1, 1], 1000, rank=1, world=2, seed=5, stream_size=1000)
        self.assertEqual(list(iter(old)), list(iter(new)))

    def _args(self, **kw):
        import argparse
        base = dict(lr=2e-4, lr_backbone=1e-5, weight_decay=0.01, llrd=1.0, fsdp=False)
        return argparse.Namespace(**{**base, **kw})

    def test_optimizer_state_survives_layout_change(self):
        from depthModelMax.v2.train import legacy_layout, load_optimizer, param_groups
        model = tiny('query')
        model.set_backbone_trainable(-1)
        groups, layout = param_groups(model, self._args())
        self.assertEqual(layout, legacy_layout(model))             # llrd 1: the original four groups, same order
        opt = torch.optim.AdamW(groups)
        for g in opt.param_groups:
            g['lr'] = 1e-3
        x, depth, mask, lo, hi = batch()
        model(x)['log_depth'].mean().backward()
        opt.step()
        osd = opt.state_dict()
        groups2, layout2 = param_groups(model, self._args(llrd=0.8))
        self.assertGreater(len(layout2), len(layout))
        lrs = {g['base_lr'] for g in groups2 if g['part'] == 'backbone'}
        self.assertGreater(max(lrs), min(lrs))                      # deeper blocks get larger rates
        opt2 = torch.optim.AdamW(groups2)
        opt2.layout = layout2
        load_optimizer(model, opt2, osd, self._args(llrd=0.8), layout)
        names = dict(model.named_parameters())
        old = {n: opt.state[names[n]] for g in layout for n in g if names[n] in opt.state}
        self.assertTrue(old)
        for n, st in old.items():
            self.assertTrue(torch.equal(opt2.state[names[n]]['exp_avg'], st['exp_avg']), n)
        self.assertEqual([g['base_lr'] for g in opt2.param_groups], [g['base_lr'] for g in groups2])

    def test_resume_arguments(self):
        from depthModelMax.v2.train import apply_saved_args, parse_args
        args = parse_args(['--run-dir', 'x', '--lr', '3e-4', '--canonical-focal', '443'])
        notes = apply_saved_args(args, {'lr': 2e-4, 'llrd': 0.9, 'backbone': 'large', 'crop': [336, 448]})
        self.assertIsNone(args.canonical_focal)        # older checkpoints were trained without a canonical camera
        self.assertEqual(args.lr, 3e-4)                # explicit wins (and is reported)
        self.assertEqual(args.llrd, 0.9)               # sticky: kept from the checkpoint
        self.assertTrue(any('CHANGED lr' in n for n in notes), notes)

    def test_resume_point_survives_checkpoint_rotation(self):
        from depthModelMax.v2.train import atomic_save, snapshot_resume_point
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / 'checkpoints'
            atomic_save({'step': 1}, ck / 'latest.pt')
            snap = snapshot_resume_point(ck, ck / 'latest.pt', 1)
            for step in (2, 3, 4):
                atomic_save({'step': step}, ck / 'latest.pt')
            self.assertEqual(torch.load(snap / 'latest.pt')['step'], 1)
            self.assertEqual(torch.load(ck / 'latest.prev.pt')['step'], 3)

    def test_agree_without_process_group(self):
        from depthModelMax.v2.train import agree
        self.assertEqual(agree(torch.device('cpu'), match=(5, 2), any_rank=(True,), rank0=(False, True)),
                         ((True,), (False, True)))


class CanonicalCameraTests(unittest.TestCase):
    def test_predict_converts_canonical_depth_with_the_focal_length(self):
        plain = tiny('query')
        canon = tiny('query', canonical_focal=443.0)
        canon.load_state_dict(plain.state_dict())
        x = torch.rand(1, 3, 30, 40)
        with self.assertRaises(ValueError):
            canon.eval().predict(x)
        base = plain.eval().predict(x, short_side=28)
        out = canon.predict(x, short_side=28, focal=500.0)        # 500 px at 40 px width -> 500 * 37/40 at input
        f_in = 500.0 * (37 / 40)
        self.assertTrue(torch.allclose(out, base * f_in / 443.0, rtol=1e-5))
        self.assertTrue(torch.allclose(plain.predict(x, short_side=28, focal=500.0), base))   # ignored by plain models

    def test_zoom_augmentation_is_metric_consistent(self):
        from depthModelMax.v2.data.dataset import Split
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rng = np.random.default_rng(0)
            np.save(d / 'rgb.npy', rng.integers(0, 255, (3, 64, 80, 3), dtype=np.uint8))
            np.save(d / 'depth.npy', np.full((3, 64, 80), 2.0, np.float16))
            meta = {'dataset': 'nyu', 'domain': 'indoor', 'min_depth': 1e-3, 'max_depth': 10.0, 'width': 80, 'height': 64}
            split = Split('nyu', d, meta, ['a', 'b', 'c'], np.arange(3))
            plain = TrainDataset([split], (56, 70))
            self.assertTrue(np.allclose(plain[0]['depth'].numpy(), 2.0))
            self.assertAlmostEqual(float(plain[0]['focal']), 518.8579 * 80 / 640, places=3)
            zoom = TrainDataset([split], (56, 70), scale_aug=0.2, scale_aug_prob=1.0)
            seen = set()
            for i in range(3):
                dep = zoom[i]['depth'].numpy()
                vals = np.unique(np.round(dep[dep > 0], 4))
                self.assertEqual(len(vals), 1)                    # one plane stays one depth
                self.assertTrue(2.0 / 1.2 - 1e-3 <= vals[0] <= 2.0 / 0.875 + 1e-3, vals)
                seen.add(float(vals[0]))
            self.assertEqual(zoom[0]['rgb'].shape, (3, 56, 70))



def camera_for(B, H, W, f=None):
    f = f or 0.9 * W
    return torch.tensor([[f, f, (W - 1) / 2, (H - 1) / 2]] * B, dtype=torch.float32)


class ArchitectureVariantTests(unittest.TestCase):
    """RayQuery / SpatialQuery / GeoSpatialQuery (CPU, tiny backbone, no downloads)."""

    VARIANTS = {'query': {}, 'ray_query': {'camera_rays': True}, 'spatial_query': {'spatial_query': True},
                'geospatial_query': {'camera_rays': True, 'spatial_query': True}}

    def test_every_variant_has_the_same_output_api(self):
        x = torch.randn(2, 3, 56, 70)
        q = torch.exp(torch.linspace(-1, 3, 12))[None].expand(2, -1)
        ref = None
        for name, flags in self.VARIANTS.items():
            m = perturb(tiny('query', **flags)).eval()
            with torch.no_grad():
                out = m(x, queries=q, camera=camera_for(2, 56, 70))
            shapes = {k: tuple(v.shape) for k, v in out.items() if isinstance(v, torch.Tensor)}
            ref = ref or shapes
            self.assertEqual(shapes, ref, name)
            self.assertTrue(all(torch.isfinite(v).all() for v in out.values() if isinstance(v, torch.Tensor)), name)
            self.assertGreater(float(out['S'].std(1).mean()), 0, f'{name}: responses must depend on the query')

    def test_flags_off_reproduce_the_historical_parameters(self):
        names = set(tiny('query').state_dict())
        self.assertFalse([n for n in names if n.startswith(('query.ray', 'query.cam_film', 'query.inp_c', 'query.fuse',
                                                            'upsampler'))])
        geo = set(tiny('query', camera_rays=True, spatial_query=True).state_dict())
        self.assertTrue(names <= geo)                                    # historical weights load into every variant

    def test_camera_is_required_and_changes_the_prediction(self):
        m = perturb(tiny('query', camera_rays=True)).eval()
        x = torch.randn(1, 3, 56, 70)
        with self.assertRaises(ValueError):
            m(x)
        with torch.no_grad():
            a = m(x, camera=camera_for(1, 56, 70))
            b = m(x, camera=camera_for(1, 56, 70, f=1.3 * 0.9 * 70))
        self.assertFalse(torch.allclose(a['log_depth'], b['log_depth']))
        self.assertFalse(torch.allclose(a['S'], b['S']))
        plain = perturb(tiny('query')).eval()
        with torch.no_grad():                                            # camera-free models ignore it
            self.assertTrue(torch.allclose(plain(x)['log_depth'], plain(x, camera=camera_for(1, 56, 70))['log_depth']))

    def test_gradients_reach_every_new_module(self):
        m = perturb(tiny('query', camera_rays=True, spatial_query=True))
        x = torch.randn(2, 3, 56, 70)
        out = m(x, queries=torch.exp(torch.linspace(-1, 3, 8))[None].expand(2, -1), camera=camera_for(2, 56, 70))
        (out['log_depth'].mean() + out['S'].mean()).backward()
        for name in ('query.ray.spatial.0.weight', 'query.ray.glob.0.weight', 'query.cam_film.weight', 'query.inp_c.0.weight',
                     'query.fuse_m.weight', 'query.fuse_f.weight', 'query.film_c.weight', 'upsampler.net.1.weight'):
            grad = dict(m.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertGreater(float(grad.abs().sum()), 0, name)

    def test_convex_upsampler_sub_pixel_layout(self):
        from depthModelMax.v2.model import ConvexUpsampler
        up = ConvexUpsampler(8)
        with torch.no_grad():   # rows with c'=0 (0 and 2 of each cell) take the cell above, rows 1 and 3 the cell itself
            for k in range(9):
                for sub in range(4):
                    up.net[-1].bias[k * 4 + sub] = 50.0 if (k == 1 and sub in (0, 1)) or (k == 4 and sub in (2, 3)) else 0.0
        h, w = 3, 4
        coarse = torch.arange(h * w, dtype=torch.float32).view(1, 1, h, w)
        out = up(coarse, torch.randn(1, 8, 2 * h, 2 * w), (4 * h, 4 * w))[0, 0]
        for i in range(h):
            above = coarse[0, 0, max(i - 1, 0)].repeat_interleave(4)
            here = coarse[0, 0, i].repeat_interleave(4)
            for r, want in ((0, above), (1, here), (2, above), (3, here)):
                self.assertTrue(torch.allclose(out[4 * i + r], want, atol=1e-4), (i, r))
        flat = ConvexUpsampler(8)(torch.full((1, 1, h, w), 2.5), torch.randn(1, 8, 2 * h, 2 * w), (4 * h, 4 * w))
        self.assertTrue(torch.allclose(flat, torch.full_like(flat, 2.5)))   # convex weights preserve constants

    def test_ray_slopes_match_the_camera_module(self):
        from depthModelMax.v2 import camera as cam
        from depthModelMax.v2.model import RayEncoder
        K = (61.0, 63.0, 34.2, 27.9)
        r = RayEncoder.slopes(torch.tensor([K]), (56, 70), (56, 70))[0]
        for u, v in ((0, 0), (69, 55), (34, 28), (10, 40)):
            rx, ry, _ = cam.ray(K, u, v)
            self.assertAlmostEqual(float(r[0, v, u]), rx, places=5)
            self.assertAlmostEqual(float(r[1, v, u]), ry, places=5)

    def test_predict_transforms_the_camera_to_the_model_input(self):
        m = perturb(tiny('query', camera_rays=True)).eval()
        K = m.input_camera((500.0, 520.0, 319.5, 239.5), 1, (480, 640), (28, 37), 'cpu')[0]
        self.assertAlmostEqual(float(K[0]), 500 * 37 / 640, places=4)
        self.assertAlmostEqual(float(K[3]), (239.5 + 0.5) * 28 / 480 - 0.5, places=4)
        with self.assertRaises(ValueError):
            m.predict(torch.rand(1, 3, 48, 64), short_side=28)
        d = m.predict(torch.rand(1, 3, 48, 64), short_side=28, camera=(60.0, 60.0, 31.5, 23.5))
        self.assertEqual(tuple(d.shape), (1, 48, 64))

    def test_train_items_carry_exact_intrinsics_and_zoom_modes(self):
        from depthModelMax.v2 import camera as cam
        from depthModelMax.v2.data.dataset import Split
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.save(d / 'rgb.npy', np.random.default_rng(0).integers(0, 255, (2, 64, 80, 3), dtype=np.uint8))
            np.save(d / 'depth.npy', np.full((2, 64, 80), 2.0, np.float16))
            meta = {'dataset': 'nyu', 'domain': 'indoor', 'min_depth': 1e-3, 'max_depth': 10.0, 'width': 80, 'height': 64}
            split = Split('nyu', d, meta, ['a', 'b'], np.arange(2))
            K = cam.intrinsics_for(meta)
            item = TrainDataset([split], (56, 70), augment=False)[0]
            self.assertTrue(np.allclose(item['camera'].numpy(), cam.crop(K, 5, 4), atol=1e-4))
            self.assertTrue(bool(item['camera_ok']))
            camz = TrainDataset([split], (56, 70), scale_aug=0.2, scale_aug_prob=1.0, zoom_mode='camera')
            canz = TrainDataset([split], (56, 70), scale_aug=0.2, scale_aug_prob=1.0, zoom_mode='canonical')
            for i in range(2):
                a, b = camz[i], canz[i]
                self.assertTrue(np.allclose(a['depth'].numpy()[a['depth'].numpy() > 0], 2.0))   # real zoom: depth kept
                self.assertNotAlmostEqual(float(a['camera'][0]), K[0], places=3)                # ... focal changes
                self.assertAlmostEqual(float(b['camera'][0]), K[0], places=3)                   # relabel: focal kept


class TrainingStabilityTests(unittest.TestCase):
    def test_gradual_unfreezing_and_selection_score(self):
        import argparse
        from depthModelMax.v2.train import backbone_blocks_for, selection_score
        a = argparse.Namespace(unfreeze_warmup_frac=0.15, unfreeze_warmup_blocks=8, unfreeze_blocks=-1)
        self.assertEqual(backbone_blocks_for(a, 2, 0, 1000), 0)
        self.assertEqual(backbone_blocks_for(a, 3, 149, 1000), 8)
        self.assertEqual(backbone_blocks_for(a, 3, 150, 1000), -1)
        res = {'nyu': {'abs_rel': 0.1, 'images': 5}, 'diode_outdoor': {'abs_rel': 0.4, 'images': 5}}
        self.assertAlmostEqual(selection_score(res, 'mean'), 0.25)
        self.assertAlmostEqual(selection_score(res, 'geomean'), 0.2)

    def test_backbone_weight_decay_group(self):
        import argparse
        from depthModelMax.v2.train import param_groups
        m = tiny('query', camera_rays=True, spatial_query=True)
        a = argparse.Namespace(lr=2e-4, lr_backbone=1e-5, weight_decay=0.01, backbone_weight_decay=0.0, llrd=0.85)
        groups, layout = param_groups(m, a)
        self.assertEqual(sum(len(g) for g in layout), len(list(m.parameters())))
        for g in groups:
            if g['part'] == 'backbone':
                self.assertEqual(g['weight_decay'], 0.0)
        self.assertTrue(any(g['part'] == 'new' and g['weight_decay'] == 0.01 for g in groups))


if __name__ == '__main__':
    unittest.main()
