"""Campaign-scoping regression checks with simulated observations; no ML imports or GPU work."""

import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4 import bench, cli, config, gpu, plan, preflight, registry, report, scheduler, train
from depthModelMax.v4.common import Paths


class ModelMaskReport(unittest.TestCase):
    def test_baseline_and_candidate_masks_are_reported_separately_from_scoring(self):
        state = {'bench': {'moge2_vitb_normal': {'evals': {'common/unknown': {'sets': {
            'diode_outdoor': {'model_mask_valid_fraction': 0.9874}}}}}},
            'dev': {'A1': {'primary': {'sets': {'nyu': {'model_mask_valid_fraction': 0.95}}}}},
            'tests': {'A1': {'evals': {'common/unknown': {'sets': {
                'diode_outdoor_test': {'model_mask_valid_fraction': 0.85}}}}}}}
        rendered = report.model_mask_report(state)
        self.assertIn('moge2_vitb_normal | common/unknown | diode_outdoor | 0.9874', rendered)
        self.assertIn('A1 | common/unknown | nyu | 0.9500', rendered)
        self.assertIn('A1 | test: common/unknown | diode_outdoor_test | 0.8500', rendered)
        self.assertIn('mask does not remove pixels from scoring', rendered)


class CampaignScope(unittest.TestCase):
    def test_default_candidates_keep_effective_batch_with_smaller_microbatch(self):
        candidates = config.standard_candidates()
        for candidate in candidates.values():
            self.assertEqual(candidate.train.batch, 2)
            self.assertEqual(candidate.train.accum, 8)
            self.assertEqual(candidate.train.batch * candidate.train.accum, 16)

    def test_initial_schedule_and_selection_exclude_optional_models(self):
        cfg = config.CampaignConfig()
        self.assertEqual(cfg.enabled_models, ('moge3_vitl', 'moge2_vitb_normal'))
        self.assertEqual(config.validate_campaign(cfg), [])
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, ['moge3_vitl'], {})
            scheduler.h_start(paths, state, 100)
            self.assertEqual({j['name'] for j in state['jobs'].values() if j['kind'] == 'bench'}, set(cfg.enabled_models))
            self.assertNotIn('eval:A0S', state['jobs'])
            state['stage4_done'] = True
            scheduler.h_stage5(paths, state, 101, cfg, None)
            self.assertEqual(state['candidates']['A7']['status'], 'skipped')
            self.assertNotIn('train:A7', state['jobs'])
            for cid in set(registry.REGISTRY) - set(cfg.enabled_models):
                self.assertIn('EXCLUDED', state['bench'][cid]['excluded'])
            state['campaign']['enabled_models'].append('moge2_vits_normal')
            scheduler.decide(paths, state, {}, 102)
            self.assertEqual(state['phase'], 'failed')
            self.assertIn('scope', state['abort_reason'])
        entries = {'A0': {'eligible': True, 'score': 0.2},
                   'da3_metric_large': {'eligible': True, 'score': 0.01},
                   'moge2_vits_normal': {'eligible': True, 'score': 0.02},
                   'A7': {'eligible': True, 'score': 0.03}}
        result = plan.select_winners(entries, cfg)
        self.assertEqual(result['accuracy'], 'A0')
        for cid in ('da3_metric_large', 'moge2_vits_normal', 'A7'):
            self.assertIn('EXCLUDED', result['ineligible'][cid])
            self.assertNotIn(cid, result['ranking'])

    def test_disabled_models_cannot_be_downloaded_or_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            for cid in set(registry.REGISTRY) - set(config.CampaignConfig().enabled_models):
                self.assertEqual(registry.verify(cid, paths.hf).state, 'excluded')
                with self.assertRaisesRegex(ValueError, 'EXCLUDED'):
                    registry.download(cid, paths.hf)
                with self.assertRaisesRegex(ValueError, 'EXCLUDED'):
                    bench.load_candidate(paths, cid, None)
            with self.assertRaisesRegex(ValueError, 'EXCLUDED'):
                train.load_base(paths, 'moge2_vits_normal', None)

    def test_cli_rejects_disabled_models_before_download_or_gpu_import(self):
        with patch.object(registry, 'download') as download, patch.dict('sys.modules', {'torch': None}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(['prepare', '--models', 'da3_metric_large']), 2)
            self.assertEqual(cli.main(['benchmark', '--candidates', 'moge2_vits_normal']), 2)
            download.assert_not_called()

    def test_incompatible_enabled_model_fails_but_disabled_is_not_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            seen = []
            def verify(cid, *args, **kwargs):
                seen.append(cid)
                return types.SimpleNamespace(ok=True)
            with patch.object(registry, 'verify', side_effect=verify), patch.object(preflight, 'verify_installed_source'):
                self.assertEqual(preflight.check_source_contracts(paths)[0], 'pass')
                self.assertEqual(set(seen), set(config.CampaignConfig().enabled_models))
                with self.assertRaisesRegex(RuntimeError, 'DA3 adapter remains intentionally disabled'):
                    preflight.check_source_contracts(paths, (*config.INITIAL_ENABLED_MODELS, 'da3_metric_large'))
            with patch.object(registry, 'verify', return_value=types.SimpleNamespace(ok=False, state='hash_mismatch', reason='fixture')):
                with self.assertRaisesRegex(RuntimeError, 'hash_mismatch'):
                    preflight.check_source_contracts(paths)

    def test_scoped_preflight_only_qualifies_executed_enabled_models(self):
        self._exercise_mock_preflight(fail_one=False)
        self._exercise_mock_preflight(fail_one=True)
        self._exercise_mock_preflight(fail_one=False, report_fails=True)

    def test_repeatability_warning_does_not_override_candidate_failure(self):
        for adapter_passes in (True, False):
            with self.subTest(adapter_passes=adapter_passes), tempfile.TemporaryDirectory() as tmp:
                paths = Paths(Path(tmp) / 'runs')
                success = ('pass', 'fixture')
                names = ('check_config', 'check_disk', 'check_dataset_reads', 'check_splits', 'check_report',
                         'check_source_contracts', 'check_process_recovery', 'check_budget_policies', 'check_gpu_lock',
                         'check_cuda', 'check_full_coverage', 'check_identity', 'measure', 'check_risk_gate',
                         'check_teacher_cache', 'check_export_parity', 'check_two_gpu_workers', 'check_resume')
                patches = {name: (lambda *args: success) for name in names}
                checks = {'moge3_vitl': 'loaded' if adapter_passes else 'same-call parity failed',
                          'moge2_vitb_normal': 'loaded', 'moge3_vitl_meta': {'unknown': {
                              'official_repeatability': {'status': 'warn', 'max': 0.01}}, 'known': {
                              'official_repeatability': {'status': 'warn', 'max': 0.003}}}}
                fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(empty_cache=lambda: None))
                order = []
                patches['check_two_gpu_workers'] = lambda *args: (order.append('two_gpu'), success)[1]
                patches['check_cuda'] = lambda *args: (order.append('cuda'), success)[1]
                with patch.object(preflight.sys, 'platform', 'linux'), patch.dict('sys.modules', {'torch': fake_torch}), \
                        patch.object(scheduler, 'supervisor_alive', return_value=None), \
                        patch.object(preflight, 'runtime_identity', return_value={'fixture': True}), \
                        patch.object(preflight, 'code_digest', return_value='digest'), \
                        patch.object(preflight, 'git_identity', return_value={}), \
                        patch.multiple(preflight, **patches), patch.object(preflight, 'check_models', return_value=checks), \
                        patch.object(gpu, 'acquire', return_value=(types.SimpleNamespace(release=lambda: None), {})), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = preflight.run(paths)
                self.assertEqual(result['passed'], adapter_passes)
                self.assertEqual(order, ['two_gpu', 'cuda'])
                rows = {row['name']: row for row in result['checks']}
                self.assertEqual(rows['candidate moge3_vitl']['status'], 'pass' if adapter_passes else 'fail')
                self.assertEqual(rows['official repeatability moge3_vitl unknown camera']['status'], 'warn')
                self.assertFalse(rows['official repeatability moge3_vitl unknown camera']['critical'])
                self.assertEqual(rows['official repeatability moge3_vitl known camera']['status'], 'warn')
                self.assertFalse(rows['official repeatability moge3_vitl known camera']['critical'])
                self.assertIn('MoGe-3 official inference repeatability', paths.report.read_text())

    def _exercise_mock_preflight(self, fail_one, report_fails=False):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            enabled = config.CampaignConfig().enabled_models
            called = []
            def model_checks(P, device, ids):
                called.extend(ids)
                return {cid: ('incompatible API' if fail_one and cid == enabled[0] else 'loaded') for cid in ids}
            fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(empty_cache=lambda: None))
            fake_lock = types.SimpleNamespace(release=lambda: None)
            success = ('pass', 'simulated fixture')
            names = ('check_config', 'check_disk', 'check_dataset_reads', 'check_splits', 'check_report', 'check_source_contracts',
                     'check_process_recovery', 'check_budget_policies', 'check_gpu_lock', 'check_cuda', 'check_full_coverage',
                     'check_identity', 'measure', 'check_risk_gate', 'check_teacher_cache', 'check_export_parity',
                     'check_two_gpu_workers', 'check_resume')
            patches = {name: (lambda *args: success) for name in names}
            with patch.object(preflight.sys, 'platform', 'linux'), patch.dict('sys.modules', {'torch': fake_torch}), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(preflight, 'runtime_identity', return_value={'fixture': True}), \
                    patch.object(preflight, 'code_digest', return_value='digest'), \
                    patch.object(preflight, 'git_identity', return_value={}), \
                    patch.multiple(preflight, **patches), patch.object(preflight, 'check_models', side_effect=model_checks), \
                    (patch.object(report, 'write_preflight', return_value=False) if report_fails else contextlib.nullcontext()), \
                    patch.object(gpu, 'acquire', return_value=(fake_lock, {})), contextlib.redirect_stdout(io.StringIO()):
                result = preflight.run(paths)
            self.assertEqual(tuple(called), enabled)
            self.assertEqual(result['passed'], not fail_one and not report_fails)
            rows = {r['name']: r for r in result['checks']}
            if report_fails:
                self.assertEqual(rows['preflight repeatability report written']['status'], 'fail')
            for cid in set(registry.REGISTRY) - set(enabled):
                self.assertEqual(rows[f'candidate {cid}']['status'], 'excluded')
                self.assertFalse(rows[f'candidate {cid}']['critical'])
            self.assertEqual(rows['upstream source and metric-depth contracts']['status'], 'fail' if fail_one else 'pass')
            if fail_one:
                self.assertEqual(rows['full intended evaluation coverage']['status'], 'skip')
                self.assertEqual(rows['checkpoint save/resume + SIGTERM recovery + foreign-config refusal']['status'], 'skip')
