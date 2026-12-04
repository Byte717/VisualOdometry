"""Small CPU-only checks of preflight gating; no model, NumPy, Torch, CUDA, or real child processes."""

import base64
import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4 import config, gpu, preflight, registry, scheduler
from depthModelMax.v4.common import Paths, write_json


class PreflightPolicies(unittest.TestCase):
    def test_resume_uses_other_configured_gpu_without_trusting_foreign_processes(self):
        inventory = [{'index': 0, 'uuid': 'GPU-aaaa'}, {'index': 1, 'uuid': 'GPU-bbbb'}]
        env = preflight.resume_gpu_environment(0, (0, 1), inventory)
        self.assertEqual(env['MAX_GPU_IDS'], '1')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(env['MAX_GPU_UUIDS'], 'GPU-bbbb')
        self.assertEqual(preflight.resume_gpu_environment(1, (0, 1), inventory)['MAX_GPU_IDS'], '0')
        with self.assertRaises(RuntimeError):
            preflight.resume_gpu_environment(0, (0, 1), inventory[:1])
        with self.assertRaises(RuntimeError):
            preflight.resume_gpu_environment(None, (0, 1), inventory)

    def test_dataset_check_requires_every_configured_training_cache_before_gpu_work(self):
        ready = {name: {'ready': True} for name in
                 ('nyu/train', 'diode/train', 'nyu/test', 'diode/val_indoor', 'diode/val_outdoor')}
        fake_datasets = types.ModuleType('depthModelMax.v4.datasets')
        fake_datasets.audit_caches = lambda _: {'caches': ready, 'issues': []}
        fake_numpy = types.ModuleType('numpy')
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(sys.modules, {'numpy': fake_numpy, 'depthModelMax.v4.datasets': fake_datasets}):
            with self.assertRaisesRegex(RuntimeError, r'hypersim/train.*vkitti2/train'):
                preflight.check_dataset_reads(Paths(Path(tmp) / 'runs'))

    def test_adapter_parity_and_official_repeatability_are_independent(self):
        measured = {'pixels': 196608, 'max': 0.010014860890805721, 'median': 0.0000068355123,
                    'mean': 0.0000163076543, 'p99': 0.0001506703,
                    'fraction_gt_0_2_percent': 8 / 196608, 'fraction_gt_1_percent': 1 / 196608}
        self.assertTrue(preflight.adapter_parity_valid(0.0))
        self.assertTrue(preflight.adapter_parity_valid(0.002))
        for value in (0.00201, math.nan, math.inf, -0.1):
            self.assertFalse(preflight.adapter_parity_valid(value))
        self.assertEqual(preflight.classify_moge3_repeatability(measured), 'warn')
        self.assertEqual(preflight.classify_moge3_repeatability({**measured, 'max': 0.03}), 'fail')
        self.assertEqual(preflight.classify_moge3_repeatability({**measured, 'fraction_gt_0_2_percent': 0.01}), 'fail')
        self.assertEqual(preflight.classify_moge3_repeatability({**measured, 'p99': 0.003}), 'fail')
        self.assertEqual(preflight.classify_moge3_repeatability({**measured, 'mean': math.nan}), 'fail')
        known = {'pixels': 196608, 'max': 0.0030590803, 'median': 0.0000064056,
                 'mean': 0.0000151546, 'p99': 0.0001365605,
                 'fraction_gt_0_2_percent': 2 / 196608, 'fraction_gt_1_percent': 0.0}
        self.assertEqual(preflight.classify_moge3_repeatability(known), 'warn')
        self.assertEqual(preflight.classify_moge3_repeatability({**known, 'fraction_gt_0_2_percent': 0.01}), 'fail')
        self.assertEqual(preflight.classify_moge3_repeatability({**known, 'max': 0.03}), 'fail')
        stable = {'pixels': 196608, 'max': 0.001, 'median': 0.0002, 'mean': 0.0002, 'p99': 0.0005,
                  'fraction_gt_0_2_percent': 0.0, 'fraction_gt_1_percent': 0.0}
        self.assertEqual(preflight.classify_moge3_repeatability(stable), 'pass')

    def test_capture_observes_official_output_before_adapter_mutation_and_restores_method(self):
        class FakeTensor:
            def __init__(self, value):
                self.value = value
            def detach(self):
                return self
            def clone(self):
                return FakeTensor(self.value)

        class FakeOfficial:
            def infer(self, image, **kwargs):
                return {'depth': FakeTensor(1), 'mask': FakeTensor(True)}

        class FakeEstimator:
            def __init__(self):
                self.model = FakeOfficial()
            def predict(self, image, intrinsics):
                out = self.model.infer(image, fov_x=intrinsics)
                out['depth'].value = 2
                return out

        estimator = FakeEstimator()
        original = estimator.model.infer
        prediction, call = preflight.capture_moge_adapter_call(estimator, 'image', 50)
        self.assertEqual(prediction['depth'].value, 2)
        self.assertEqual(call['depth'].value, 1)
        self.assertTrue(call['mask'].value)
        self.assertEqual(call['args'], ('image',))
        self.assertEqual(call['kwargs'], {'fov_x': 50})
        self.assertEqual(estimator.model.infer, original)

    def test_capture_requires_one_official_call(self):
        class FakeEstimator:
            def __init__(self):
                self.model = types.SimpleNamespace(infer=lambda *_: None)
            def predict(self, *_):
                return None
        with self.assertRaisesRegex(RuntimeError, 'exactly once'):
            preflight.capture_moge_adapter_call(FakeEstimator(), None, None)

    def test_disk_and_deadline_fixtures(self):
        self.assertEqual(preflight.check_budget_policies()[0], 'pass')

    def test_risk_check_requires_actual_gradient_evidence(self):
        check = preflight.Checks(Paths(Path(tempfile.gettempdir()) / 'v4-unused-fixture'))
        with self.assertRaises(RuntimeError):
            preflight.check_risk_gate(check)
        check.timings['moge2_vitb_normal'] = {'nonzero_residual': True, 'risk_gradient': True, 'finite_gradients': True,
                                              'gate_mean': 0.5, 'mean_abs_log_correction': 0.01}
        self.assertEqual(preflight.check_risk_gate(check)[0], 'pass')
        check.timings['moge2_vitb_normal']['nonzero_residual'] = False
        with self.assertRaises(RuntimeError):
            preflight.check_risk_gate(check)

    def test_source_requires_matching_commit_and_all_recorded_file_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'fixture'
            root.mkdir()
            source = root / '__init__.py'
            source.write_text('value = 1\n')
            digest = base64.urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest()).rstrip(b'=').decode()
            entry = types.SimpleNamespace(path=source, hash=types.SimpleNamespace(mode='sha256', value=digest))
            dist = types.SimpleNamespace(files=[entry], locate_file=lambda item: item.path,
                                         read_text=lambda _: json.dumps({'vcs_info': {'commit_id': 'commit'}}))
            with patch.object(preflight.importlib.metadata, 'packages_distributions', return_value={'fixture': ['fixture-dist']}, create=True), \
                    patch.object(preflight.importlib.metadata, 'distribution', return_value=dist), \
                    patch.object(preflight.importlib.util, 'find_spec', return_value=types.SimpleNamespace(submodule_search_locations=[str(root)])):
                preflight.verify_installed_source('fixture', 'commit')
                with self.assertRaises(RuntimeError):
                    preflight.verify_installed_source('fixture', 'wrong')
                source.write_text('value = 2\n')
                with self.assertRaises(RuntimeError):
                    preflight.verify_installed_source('fixture', 'commit')
                source.write_text('value = 1\n')
                (root / 'unrecorded.py').write_text('value = 3\n')
                with self.assertRaises(RuntimeError):
                    preflight.verify_installed_source('fixture', 'commit')

    def test_process_probe_refuses_non_linux_before_launch(self):
        with patch.object(preflight.sys, 'platform', 'darwin'), patch.object(preflight.subprocess, 'Popen') as popen:
            with self.assertRaises(RuntimeError):
                preflight.check_process_recovery(Path(tempfile.gettempdir()))
            popen.assert_not_called()

    def test_gpu_receipts_must_identify_distinct_actual_devices(self):
        inventory = {0: {'uuid': 'aaaa'}, 1: {'uuid': 'bbbb'}}
        receipts = {0: {'gpu': 0, 'lock': {'gpu': 0, 'uuid': 'aaaa'}, 'value': 1024.0},
                    1: {'gpu': 1, 'lock': {'gpu': 1, 'uuid': 'bbbb'}, 'value': 1024.0}}
        preflight.validate_gpu_probe_receipts((0, 1), inventory, receipts)
        receipts[1]['lock']['uuid'] = 'aaaa'
        with self.assertRaises(RuntimeError):
            preflight.validate_gpu_probe_receipts((0, 1), inventory, receipts)

    def test_resume_probe_refuses_surviving_group_without_signalling_it(self):
        proc = types.SimpleNamespace(pid=42, wait=lambda timeout: 0)
        with patch.object(preflight.subprocess, 'Popen'), patch.object(preflight.os, 'killpg') as killpg, \
                patch('depthModelMax.v4.lifecycle.group_alive', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'survived'):
                preflight.wait_preflight_process(proc, 1)
            killpg.assert_not_called()

    def test_unverified_da3_cannot_pass_source_contract_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            metric = next(s for s in registry.REGISTRY.values() if s.family == 'metric3d')
            responses = [subprocess.CompletedProcess([], 0, metric.code_commit), subprocess.CompletedProcess([], 0, '')]
            with patch.object(registry, 'verify', return_value=types.SimpleNamespace(ok=True)), \
                    patch.object(preflight, 'verify_installed_source'), \
                    patch.object(preflight.subprocess, 'run', side_effect=responses):
                with self.assertRaisesRegex(RuntimeError, 'DA3 adapter remains intentionally disabled'):
                    preflight.check_source_contracts(paths, ('moge3_vitl', 'moge2_vitb_normal', 'da3_metric_large'))

    def test_failed_cpu_prerequisite_records_gpu_checks_as_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            with patch.object(preflight.sys, 'platform', 'linux'), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(preflight, 'runtime_identity', return_value={'fixture': True}), \
                    patch.object(preflight, 'code_digest', return_value='digest'), \
                    patch.object(preflight, 'git_identity', return_value={}), \
                    patch.object(preflight, 'check_config', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_disk', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_dataset_reads', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_splits', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_report', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_source_contracts', side_effect=RuntimeError('unverified adapter')), \
                    patch.object(preflight, 'check_process_recovery', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_budget_policies', return_value=('pass', 'fixture')), \
                    patch.object(preflight, 'check_cuda') as cuda, patch.object(gpu, 'acquire') as acquire, \
                    contextlib.redirect_stdout(io.StringIO()):
                result = preflight.run(paths)
            self.assertFalse(result['passed'])
            rows = {row['name']: row for row in result['checks']}
            self.assertEqual(rows['enabled checkpoint and pinned source identity']['status'], 'fail')
            self.assertEqual(rows['upstream source and metric-depth contracts']['status'], 'skip')
            self.assertEqual(rows['CUDA']['status'], 'skip')
            self.assertEqual(rows['risk-gate gradient and collapse']['status'], 'skip')
            enabled = config.CampaignConfig().enabled_models
            self.assertTrue(all(rows[f'candidate {cid}']['status'] == 'skip' for cid in enabled))
            self.assertTrue(all(rows[f'candidate {cid}']['status'] == 'excluded' for cid in registry.REGISTRY if cid not in enabled))
            cuda.assert_not_called()
            acquire.assert_not_called()

    def test_valid_requires_every_critical_check_and_fresh_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp) / 'runs')
            cfg = config.CampaignConfig()
            required = preflight.required_checks(cfg)
            rows = [{'name': name, 'status': 'pass', 'critical': True} for name in required]
            rows += [{'name': f'candidate {cid}', 'status': 'excluded', 'critical': False}
                     for cid in registry.REGISTRY if cid not in cfg.enabled_models]
            result = {'passed': True, 'checks': rows, 'code_digest': 'digest', 'runtime_identity': {'fixture': 1}, 'timings': {}}
            with patch.object(preflight, 'code_digest', return_value='digest'), \
                    patch.object(preflight, 'runtime_identity', return_value={'fixture': 1}):
                write_json(paths.state / 'preflight.json', result)
                self.assertTrue(preflight.valid(paths)['ok'])
                result['checks'] = rows[:-1]
                write_json(paths.state / 'preflight.json', result)
                self.assertFalse(preflight.valid(paths)['ok'])
                result['checks'] = rows
                result['runtime_identity'] = {'fixture': 2}
                write_json(paths.state / 'preflight.json', result)
                self.assertFalse(preflight.valid(paths)['ok'])
