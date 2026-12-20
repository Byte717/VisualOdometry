"""Registry: exact checkpoints, conventions, verification logic. Pure Python."""

import hashlib
import unittest
from pathlib import Path

from depthModelMax.v4 import registry as R
from depthModelMax.v4.tests._common import TempHome


class Registry(unittest.TestCase):
    def test_six_candidates_with_required_fields(self):
        self.assertEqual(set(R.REGISTRY), {'moge3_vitl', 'moge2_vitb_normal', 'moge2_vits_normal', 'da3_metric_large', 'unidepth_v2_vitl14', 'metric3d_v2_vit_large'})
        for c in R.REGISTRY.values():
            self.assertEqual(len(c.sha256), 64, c.id)
            int(c.sha256, 16)
            self.assertGreater(c.size_bytes, 1e8, c.id)
            self.assertTrue(c.license and c.source_url.startswith('https://') and c.code_commit and len(c.code_commit) == 40, c.id)
            self.assertIn(c.camera, R.CAMERA)
            self.assertIn(c.output, R.OUTPUTS)
            for f in ('unit', 'native_resolution', 'preprocessing', 'output_resolution', 'camera_normalization', 'unknown_camera' if c.camera != 'required' else 'unit'):
                self.assertTrue(getattr(c, f), (c.id, f))
            self.assertTrue(c.gt_free_inference)

    def test_camera_requirements_are_explicit(self):
        self.assertTrue(R.get('da3_metric_large').requires_intrinsics)
        self.assertTrue(R.get('metric3d_v2_vit_large').requires_intrinsics)
        for cid in ('moge3_vitl', 'moge2_vitb_normal', 'moge2_vits_normal', 'unidepth_v2_vitl14'):
            self.assertFalse(R.get(cid).requires_intrinsics)
            self.assertTrue(R.get(cid).unknown_camera)

    def test_canonical_depth_is_labelled_not_assumed_metric(self):
        for cid in ('da3_metric_large', 'metric3d_v2_vit_large'):
            self.assertEqual(R.get(cid).output, 'canonical_depth')
            self.assertIn('metric_m', R.get(cid).unit)
        for cid in ('moge3_vitl', 'unidepth_v2_vitl14'):
            self.assertEqual(R.get(cid).output, 'metric_depth')

    def test_licences_recorded(self):
        self.assertIn('NC', R.get('unidepth_v2_vitl14').license)
        self.assertIn('Apache', R.get('da3_metric_large').license)
        self.assertIn('MIT', R.get('moge3_vitl').license)

    def test_unknown_id(self):
        with self.assertRaises(KeyError):
            R.get('nope')

    def test_verify_missing_size_hash_and_ok(self):
        with TempHome() as home:
            hf = home / 'hf'
            self.assertEqual(R.verify('moge2_vits_normal', hf).state, 'missing')
            spec = R.get('moge2_vits_normal')
            d = hf / 'hub' / 'models--Ruicheng--moge-2-vits-normal' / 'snapshots' / spec.hf_revision
            d.mkdir(parents=True)
            (d / 'model.pt').write_bytes(b'x' * 10)
            st = R.verify('moge2_vits_normal', hf)
            self.assertEqual(st.state, 'hash_mismatch')                 # wrong size
            self.assertIn('size', st.reason)
            self.assertEqual(R.local_checkpoint('moge2_vits_normal', hf), d / 'model.pt')

    def test_verify_matches_hash_when_file_equals_official(self):
        with TempHome() as home:
            import dataclasses
            data = b'hello checkpoint'
            fake = dataclasses.replace(R.get('moge2_vits_normal'), sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
            old = R.REGISTRY['moge2_vits_normal']
            R.REGISTRY['moge2_vits_normal'] = fake
            try:
                d = home / 'hf' / 'hub' / 'models--Ruicheng--moge-2-vits-normal' / 'snapshots' / fake.hf_revision
                d.mkdir(parents=True)
                (d / 'model.pt').write_bytes(data)
                self.assertTrue(R.verify('moge2_vits_normal', home / 'hf').ok)
                (d / 'model.pt').write_bytes(b'HELLO checkpoint')      # same size, different bytes
                self.assertEqual(R.verify('moge2_vits_normal', home / 'hf').state, 'hash_mismatch')
            finally:
                R.REGISTRY['moge2_vits_normal'] = old

    def test_download_budget_refused_before_network(self):
        with self.assertRaises(RuntimeError):
            R.download('moge3_vitl', Path('/nonexistent'), max_bytes=1000)


if __name__ == '__main__':
    unittest.main()
