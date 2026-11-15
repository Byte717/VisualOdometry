"""The three experiment configurations and their comparability. Pure Python (runs anywhere).

    python -m unittest depthModelMax.v3.tests.test_config -v
"""

from __future__ import annotations

import unittest

from depthModelMax.v3 import config as C


class ConfigTests(unittest.TestCase):
    def test_three_experiments_with_required_run_ids(self):
        self.assertEqual([e.name for e in C.EXPERIMENTS], ['v3_direct_depth', 'v3_scale_depth', 'v3_geometry_former'])
        self.assertEqual([e.arch for e in C.EXPERIMENTS], ['direct', 'scale', 'geometry'])
        self.assertEqual({e.colour for e in C.EXPERIMENTS}, {'blue', 'purple', 'green'})

    def test_branch_flags(self):
        d, s, g = C.preset('direct'), C.preset('scale'), C.preset('geometry')
        self.assertEqual((d.scale_branch, d.surface_branch), (False, False))
        self.assertEqual((s.scale_branch, s.surface_branch), (True, False))
        self.assertEqual((g.scale_branch, g.surface_branch), (True, True))
        self.assertFalse(d.uses_camera)
        self.assertTrue(s.uses_camera and g.uses_camera)

    def test_only_branch_flags_differ(self):
        """Same backbone, widths, refinement, ranges, input scale: nothing else separates the three models."""
        dicts = [C.preset(a).to_dict() for a in C.ARCHS]
        differing = {k for k in dicts[0] if len({str(d[k]) for d in dicts}) > 1}
        self.assertEqual(differing, {'arch', 'scale_branch', 'surface_branch'})
        self.assertTrue(all(d['backbone'] == 'large' and d['pretrained'] for d in dicts))

    def test_surface_requires_scale(self):
        with self.assertRaises(ValueError):
            C.ModelConfig(arch='geometry', scale_branch=False, surface_branch=True)

    def test_branches_independently_configurable(self):
        c = C.preset('geometry', local_scale=False, focal_prior=False, surface_tokens=16)
        self.assertEqual((c.local_scale, c.focal_prior, c.surface_tokens), (False, False, 16))

    def test_roundtrip_and_unknown_keys(self):
        c = C.preset('scale')
        d = {**c.to_dict(), 'not_a_field': 1}
        self.assertEqual(C.ModelConfig.from_dict(d), c)
        self.assertEqual(C.LossConfig.from_dict(C.LossConfig().to_dict()), C.LossConfig())

    def test_zoom_labels_identical_for_all_three(self):
        """Primary comparison: physical camera zoom (K changes, Z unchanged) for every architecture."""
        self.assertEqual({C.zoom_mode_for(a) for a in C.ARCHS}, {'camera'})
        self.assertEqual(C.SHARED['zoom_mode'], 'camera')

    def test_canonical_relabel_only_as_explicit_ablation(self):
        shared = {**C.SHARED, 'zoom_mode': 'canonical'}
        self.assertEqual({C.zoom_mode_for(a, shared) for a in C.ARCHS}, {'canonical'})   # never per-architecture
        self.assertEqual(C.CANONICAL_ZOOM_ABLATION, 'canonical_zoom_relabel')
        with self.assertRaises(ValueError):
            C.zoom_mode_for('direct', {**C.SHARED, 'zoom_mode': 'other'})

    def test_shared_settings_match_v2_validation(self):
        """Internal validation images must be the V2 experiments' images (same datasets, seed, holdout size)."""
        self.assertEqual(C.SHARED['datasets'], 'nyu:1,diode:1.5,hypersim:1,vkitti2:0.5')
        self.assertEqual(C.SHARED['seed'], 17)
        self.assertEqual(C.SHARED['max_val'], 300)
        self.assertEqual(C.SHARED['global_batch'], 16)
        self.assertLess(C.SHARED['lr_backbone'], C.SHARED['lr'] / 10)   # conservative DINOv2 fine-tuning

    def test_extension_names(self):
        self.assertEqual(C.extension_name('v3_scale_depth'), 'v3_scale_depth_ext')
        self.assertEqual(C.by_name('v3_scale_depth_ext').arch, 'scale')

    def test_unfreeze_schedule_ends_with_all_blocks(self):
        fr = [f for f, _ in C.SHARED['unfreeze']]
        self.assertEqual(fr, sorted(fr))
        self.assertEqual(C.SHARED['unfreeze'][-1][1], -1)


if __name__ == '__main__':
    unittest.main()
