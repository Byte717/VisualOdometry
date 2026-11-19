"""Candidate configs: validity, identities of the ablation, immutability. Pure Python."""

import json
import unittest
from dataclasses import replace

from depthModelMax.v4 import config as C
from depthModelMax.v4.tests._common import TempHome
from depthModelMax.v4.common import Paths


class StandardCandidates(unittest.TestCase):
    def setUp(self):
        self.c = C.standard_candidates()

    def test_all_valid(self):
        for cid, cfg in self.c.items():
            self.assertEqual(C.problems(cfg), [], cid)

    def test_required_identities_exist(self):
        self.assertEqual(set(self.c), {'A0', 'A1', 'A2', 'A3', 'A3c', 'A4', 'A5', 'A6'})   # A7 is derived from the winner's recipe

    def test_a0_is_untouched_pretrained(self):
        a0 = self.c['A0']
        self.assertEqual(a0.train.steps, 0)
        self.assertFalse(a0.model.global_calib)
        self.assertEqual(a0.model.local, 'none')

    def test_a1_trains_only_calibration(self):
        a1 = self.c['A1']
        self.assertEqual(a1.train.train_groups, ('calib',))
        self.assertEqual(a1.train.encoder_blocks, 0)
        self.assertIsNone(a1.teacher)

    def test_a2_has_no_new_modules_a3_adds_calibration(self):
        self.assertFalse(self.c['A2'].model.global_calib)
        self.assertTrue(self.c['A3'].model.global_calib)
        self.assertEqual(C.matched_differences(self.c['A3'], self.c['A2']), ['model.global_calib', 'loss.calib', 'loss.reg', 'train.train_groups', 'baseline'])

    def test_stage4_candidates_differ_only_in_the_hypothesis(self):
        a4, a5, a6, a3c = (self.c[k] for k in ('A4', 'A5', 'A6', 'A3c'))
        self.assertEqual(set(C.matched_differences(a5, a4)) - {'baseline'}, {'model.local', 'loss.risk'})
        self.assertEqual(set(C.matched_differences(a5, a6)) - {'baseline'}, {'loss.risk'})
        self.assertEqual(a4.model.local, 'always')
        self.assertEqual(a5.model.local, 'gated')
        self.assertEqual(a6.loss.risk, 0.0)
        self.assertEqual(a3c.model.local, 'none')
        for cfg in (a3c, a4, a5, a6):                         # matched steps, data, parent rule
            self.assertEqual(cfg.train.steps, a4.train.steps)
            self.assertEqual(cfg.parent_rule, a4.parent_rule)
            self.assertEqual(cfg.data, a4.data)
            self.assertEqual(cfg.loss.gt, a4.loss.gt)

    def test_risk_requires_gate(self):
        bad = replace(self.c['A4'], loss=replace(self.c['A4'].loss, risk=0.3))
        self.assertTrue(any('risk' in p for p in C.problems(bad)))

    def test_untrained_candidate_cannot_carry_modules(self):
        bad = replace(self.c['A0'], model=replace(self.c['A0'].model, global_calib=True))
        self.assertTrue(C.problems(bad))

    def test_local_branch_must_train(self):
        bad = replace(self.c['A4'], train=replace(self.c['A4'].train, train_groups=('calib',)))
        self.assertTrue(any('local' in p for p in C.problems(bad)))

    def test_steps_multiple_of_val_every(self):
        bad = replace(self.c['A2'], train=replace(self.c['A2'].train, steps=1001))
        self.assertTrue(any('multiple' in p for p in C.problems(bad)))

    def test_derived_configs(self):
        steps = C.StepPlan()
        ft = C.derive_stage3(self.c['A3'], steps)
        self.assertEqual((ft.id, ft.parent, ft.stage, ft.train.encoder_blocks), ('A3ft', 'A3', 3, 4))
        self.assertEqual(C.problems(ft), [])
        self.assertLess(ft.train.lr_encoder, ft.train.lr_heads)           # discriminative learning rates
        a7 = C.derive_compact(self.c['A3'], steps)
        self.assertEqual(a7.model.student, 'moge2_vits_normal')
        self.assertEqual(a7.loss, self.c['A3'].loss)
        self.assertEqual(C.problems(a7), [])

    def test_step_plan_alignment(self):
        self.assertEqual(C.StepPlan().validate(), [])
        self.assertTrue(C.StepPlan(stage1=1001).validate())


class Frozen(unittest.TestCase):
    def test_freeze_roundtrip_and_immutability(self):
        with TempHome():
            P = Paths()
            cfg = C.standard_candidates()['A3']
            path = C.freeze(P.configs, cfg)
            self.assertEqual(C.freeze(P.configs, cfg), path)                      # idempotent
            self.assertEqual(C.load_frozen(path), cfg)
            with self.assertRaises(RuntimeError):                                  # a different config under the same id
                C.freeze(P.configs, replace(cfg, train=replace(cfg.train, lr_new=0.5)))

    def test_tampering_detected(self):
        with TempHome():
            P = Paths()
            path = C.freeze(P.configs, C.standard_candidates()['A2'])
            blob = json.loads(path.read_text())
            blob['config']['train']['lr_heads'] = 1.0
            path.write_text(json.dumps(blob))
            with self.assertRaises(RuntimeError):
                C.load_frozen(path)

    def test_invalid_config_not_frozen(self):
        with TempHome():
            with self.assertRaises(ValueError):
                C.freeze(Paths().configs, replace(C.standard_candidates()['A4'], loss=replace(C.standard_candidates()['A4'].loss, risk=1.0)))

    def test_digest_tracks_content(self):
        a = C.standard_candidates()['A2']
        self.assertEqual(a.digest(), C.from_dict(a.to_dict()).digest())
        self.assertNotEqual(a.digest(), replace(a, train=replace(a.train, lr_new=0.5)).digest())


class Campaign(unittest.TestCase):
    def test_defaults_valid(self):
        self.assertEqual(C.validate_campaign(C.CampaignConfig()), [])

    def test_rejects_bad(self):
        self.assertTrue(C.validate_campaign(C.CampaignConfig(budget_hours=1.0, final_reserve_hours=2.0)))
        self.assertTrue(C.validate_campaign(C.CampaignConfig(reject_after_fraction=0.05)))
        self.assertTrue(C.validate_campaign(C.CampaignConfig(gpus=(0, 0))))

    def test_download_limit_default_and_configurable(self):
        self.assertEqual(C.CampaignConfig().max_download_gb, 150.0)
        self.assertEqual(C.CampaignConfig(max_download_gb=40).max_download_gb, 40)
        self.assertEqual(C.campaign_from_dict(C.CampaignConfig(gpus=(0,)).to_dict()).gpus, (0,))


if __name__ == '__main__':
    unittest.main()
