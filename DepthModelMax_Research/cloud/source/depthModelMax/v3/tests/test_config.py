"""The three experiment configurations and their comparability. Pure Python (runs anywhere).

    python -m unittest depthModelMax.v3.tests.test_config -v
"""

from __future__ import annotations

import json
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


class AblationTests(unittest.TestCase):
    """The optional experiments are registered, separately identified and never part of the three baselines."""

    def test_baselines_are_unchanged_and_new_features_default_off(self):
        self.assertFalse(C.ModelConfig().refine_edge_gate)
        self.assertEqual(C.LossConfig().normal, 0.0)
        for e in C.EXPERIMENTS:
            self.assertFalse(C.model_for(e.name).refine_edge_gate)
        self.assertEqual([e.name for e in C.EXPERIMENTS], ['v3_direct_depth', 'v3_scale_depth', 'v3_geometry_former'])
        self.assertNotIn('refine_edge_gate', C.SHARED)

    def test_registry(self):
        a = C.ABLATIONS['direct_edgegate']
        self.assertEqual((a.arch, a.baseline, a.run_name, a.model), ('direct', 'v3_direct_depth', 'v3_direct_edgegate', {'refine_edge_gate': True}))
        n = C.ABLATIONS['direct_normal']
        self.assertEqual((n.loss, n.model), ({'normal': 0.1}, {}))
        for ab in C.ABLATIONS.values():
            self.assertTrue(ab.run_name.startswith('v3_'))
            self.assertNotIn(ab.run_name, [e.name for e in C.EXPERIMENTS])

    def test_baseline_ids_are_reserved(self):
        gate = C.ABLATIONS['direct_edgegate']
        on = C.preset('direct', refine_edge_gate=True)
        off = C.preset('direct')
        lc = C.LossConfig()
        self.assertIn('reserved', C.identity_problem('v3_direct_depth', on, lc, None))
        self.assertIn('reserved', C.identity_problem('v3_direct_depth_ext', off, C.LossConfig(normal=0.1), None))
        self.assertIn('reserved', C.identity_problem('v3_direct_depth', on, lc, gate))
        self.assertIn('must run in', C.identity_problem('v3_direct_depth_x', on, lc, gate))
        self.assertIsNone(C.identity_problem('v3_direct_edgegate', on, lc, gate))
        self.assertIsNone(C.identity_problem('v3_direct_depth', off, lc, None))          # the real baseline is fine

    def test_matched_protocol_check(self):
        base = {'shared': {'crop': (336, 448), 'datasets': 'nyu:1,hypersim:1'}, 'zoom_mode': 'camera',
                'plan': {'total_steps': 100, 'stage2_steps': 20, 'stage3_steps': 80, 'val_every': 10},
                'train_rows': {'nyu': 700}, 'val_rows': {'nyu': 40}, 'model_config': {'arch': 'direct', 'refine_max': 0.3},
                'loss_config': {'metric': 1.0}}
        gate = C.ABLATIONS['direct_edgegate']
        cur = json.loads(json.dumps(base))
        cur['model_config']['refine_edge_gate'] = True
        cur['loss_config'] = C.LossConfig().to_dict()               # defaults filled in: not a difference
        self.assertEqual(C.matched_mismatches(base, cur, gate), [])
        bad = json.loads(json.dumps(cur))
        bad['train_rows']['hypersim'] = 900                          # a dataset enabled in only one run
        bad['shared']['crop'] = [300, 400]
        bad['plan']['total_steps'] = 50
        bad['zoom_mode'] = 'canonical'
        bad['loss_config']['normal'] = 0.1                           # a change the gate ablation does not declare
        bad['model_config']['refine_max'] = 0.5
        msgs = ' | '.join(C.matched_mismatches(base, bad, gate))
        for s in ('train_rows', 'shared.crop', 'plan.total_steps', 'zoom_mode', 'loss_config.normal', 'model_config.refine_max'):
            self.assertIn(s, msgs)
        self.assertNotIn('refine_edge_gate', msgs)                   # the declared change is allowed

    def test_warm_start_requires_a_control_with_the_same_extension(self):
        ext = {'parent': '/r/v3_direct_depth/checkpoints/final.pt', 'parent_step': 16800, 'parent_bytes': 7_000_000_000, 'peak': 0.3, 'warmup': 300}
        plan = {'total_steps': 100, 'stage2_steps': 0, 'stage3_steps': 100, 'val_every': 10, 'extension': ext}
        control = {'shared': {'seed': 17}, 'zoom_mode': 'camera', 'plan': plan, 'train_rows': {'nyu': 700}, 'val_rows': {'nyu': 40},
                   'args': {'extend_from': ext['parent']}, 'model_config': {'arch': 'direct'}, 'loss_config': {}}
        gate = C.ABLATIONS['direct_edgegate']
        cur = json.loads(json.dumps(control))
        cur['model_config']['refine_edge_gate'] = True
        self.assertEqual(C.matched_mismatches(control, cur, gate, warm_start=True, control=True), [])
        self.assertIn('needs a CONTROL', ' '.join(C.matched_mismatches(control, cur, gate, warm_start=True, control=False)))
        for key, value in (('parent', '/r/other.pt'), ('parent_step', 5), ('parent_bytes', 1), ('peak', 0.5)):
            bad = json.loads(json.dumps(cur))
            bad['plan']['extension'][key] = value
            self.assertIn(f'plan.extension.{key}', ' '.join(C.matched_mismatches(control, bad, gate, warm_start=True, control=True)), key)
        bad = json.loads(json.dumps(cur))
        bad['plan']['total_steps'] = 50                                  # fewer / more steps than the control: refused
        self.assertIn('plan.total_steps', ' '.join(C.matched_mismatches(control, bad, gate, warm_start=True, control=True)))
        bad = json.loads(json.dumps(cur))
        bad['shared']['seed'] = 18                                       # a different data order: refused
        self.assertIn('shared.seed', ' '.join(C.matched_mismatches(control, bad, gate, warm_start=True, control=True)))

    def test_legacy_model_config_without_the_gate_flag_is_the_baseline(self):
        legacy = {k: v for k, v in C.preset('direct').to_dict().items() if k != 'refine_edge_gate'}
        self.assertFalse(C.ModelConfig.from_dict(legacy).refine_edge_gate)
        self.assertEqual(C.ModelConfig.from_dict(legacy).to_dict(), C.preset('direct').to_dict())


if __name__ == '__main__':
    unittest.main()
