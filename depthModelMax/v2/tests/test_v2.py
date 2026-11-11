"""Unit tests for DepthModelMax V2 (CPU, no downloads).

  python -m unittest depthModelMax.v2.tests.test_v2 -v
"""

from __future__ import annotations

import http.server
import json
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
from depthModelMax.v2.losses import ABLATIONS, LossConfig, compute_losses
from depthModelMax.v2.model import DepthModelV2, ModelConfig


def tiny(head='direct', refiner=True):
    return DepthModelV2(ModelConfig(backbone='small', head=head, bins=16, refiner=refiner, pretrained=False,
                                    backbone_overrides={'depth': 4}))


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


def fake_nyu_zip(path: Path, counts=(6, 4)) -> None:
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, 'w') as z:
        for split, n in zip(('train', 'val'), counts):
            for i in range(n):
                rgb = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
                depth = rng.integers(500, 9000, (48, 64), dtype=np.uint16)  # millimetres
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
        cache = self.root / 'cache'
        nyu.prepare(cache, train_short=32)
        tr, te = common.split_dir(cache, 'nyu', 'train'), common.split_dir(cache, 'nyu', 'test')
        self.assertTrue(common.validate_split(tr)[0] and common.validate_split(te)[0])
        meta = common.read_meta(te)
        self.assertTrue(meta['official_eval'])
        self.assertEqual((meta['height'], meta['width']), (48, 64))  # eval kept at native size
        self.assertEqual(common.read_meta(tr)['width'] / common.read_meta(tr)['height'], 64 / 48)  # aspect kept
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


class ModelLossTests(unittest.TestCase):
    def _batch(self, B=2, H=56, W=70):
        torch.manual_seed(0)
        depth = torch.rand(B, 1, H, W) * 9 + 0.5
        mask = torch.rand(B, 1, H, W) > 0.2
        return torch.randn(B, 3, H, W), depth * mask, mask, torch.full((B,), 0.1), torch.full((B,), 10.0)

    def test_every_ablation_gives_finite_gradients(self):
        for name, ab in ABLATIONS.items():
            model = tiny(ab['head'])
            # Make the zero-initialised output layers non-trivial so all paths carry gradient.
            torch.nn.init.normal_(model.head_out.weight, std=0.01)
            torch.nn.init.normal_(model.refiner.correction.weight, std=0.01)
            x, depth, mask, lo, hi = self._batch()
            out = model(x)
            terms = compute_losses(model, out, depth, mask, lo, hi, LossConfig(**ab['loss']))
            for k, v in terms.items():
                self.assertTrue(torch.isfinite(v), f'{name}/{k}')
            active = [k for k, v in LossConfig(**ab['loss']).to_dict().items()
                      if isinstance(v, float) and v > 0 and k in terms]
            for k in active:
                model.zero_grad()
                terms = compute_losses(model, model(x), depth, mask, lo, hi, LossConfig(**ab['loss']))
                terms[k].backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads, f'{name}/{k} produced no gradient')
                self.assertTrue(all(torch.isfinite(g).all() for g in grads), f'{name}/{k} non-finite gradient')

    def test_empty_mask_and_extreme_depths(self):
        model = tiny('bins')
        x, depth, mask, lo, hi = self._batch()
        cfg = LossConfig(ratio=0.5, dist=0.1)
        empty = torch.zeros_like(mask)
        terms = compute_losses(model, model(x), depth, empty, lo, hi, cfg)
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))
        far = torch.where(mask, torch.full_like(depth, 1e4), depth)
        near = torch.where(mask, torch.full_like(depth, 1e-4), depth)
        for d in (far, near):
            terms = compute_losses(model, model(x), d, mask, lo, hi, cfg)
            terms['total'].backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_ratio_response_matches_definition(self):
        model = tiny('direct', refiner=False)
        out = model(torch.randn(1, 3, 28, 28))
        q = torch.tensor([[0.5, 3.0, 40.0]])
        z = out['depth'].flatten()
        expected = torch.minimum(q[0][:, None] / z, z / q[0][:, None])
        self.assertTrue(torch.allclose(model.ratio_response(out, q).flatten(1), expected, atol=1e-5))
        bins = tiny('bins', refiner=False)
        r = bins.ratio_response(bins(torch.randn(1, 3, 28, 28)), q)
        self.assertTrue(((r >= 0) & (r <= 1 + 1e-6)).all())

    def test_output_is_metric_range_and_shapes(self):
        model = tiny()
        out = model(torch.randn(2, 3, 56, 84))
        self.assertEqual(out['depth'].shape, (2, 1, 56, 84))
        self.assertTrue((out['depth'] >= 0.05 - 1e-4).all() and (out['depth'] <= 300 + 1e-2).all())
        self.assertEqual(model.predict(torch.rand(1, 3, 50, 77)).shape, (1, 50, 77))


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


if __name__ == '__main__':
    unittest.main()
