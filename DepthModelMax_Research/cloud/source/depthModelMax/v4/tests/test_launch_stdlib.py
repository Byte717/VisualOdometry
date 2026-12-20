"""Detached-start and monitor tests; no GPU, model or download."""

import contextlib
import fcntl
import io
import os
import select
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4 import cli, config, gpu, launch, preflight, registry, scheduler
from depthModelMax.v4.common import FileLock, Paths, read_json


class Startup(unittest.TestCase):
    def test_dataset_preparation_reuses_ready_caches_and_requests_only_missing_datasets(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'MAX_HOME': temp, 'MAX_DATA': str(Path(temp) / 'data')}):
            P = Paths(Path(temp) / 'runs')
            ready = {('nyu', 'train'), ('nyu', 'test'), ('diode', 'train'), ('diode', 'val_indoor'), ('diode', 'val_outdoor')}
            fake = types.ModuleType('depthModelMax.v4.datasets')
            fake.split_ready = lambda path: ((path.parent.name, path.name) in ready, 'fixture')
            def prepare(command, *, env, **kwargs):
                self.assertEqual(command[command.index('--datasets') + 1], 'hypersim,vkitti2')
                self.assertNotIn('--models', command)
                self.assertEqual(command[command.index('--max-download-gb') + 1], '150.0')
                self.assertEqual(env['MAX_DATA'], str(P.data))
                ready.update({('hypersim', 'train'), ('vkitti2', 'train')})
                return types.SimpleNamespace(returncode=0)
            with patch.object(launch.sys, 'platform', 'linux'), patch.dict(sys.modules, {'depthModelMax.v4.datasets': fake}), \
                    patch.object(launch.importlib.util, 'find_spec', return_value=object()), \
                    patch.object(launch.subprocess, 'run', side_effect=prepare) as run, contextlib.redirect_stdout(io.StringIO()):
                launch.prepare_required_datasets(P, config.CampaignConfig())
                self.assertEqual(run.call_count, 1)
                launch.prepare_required_datasets(P, config.CampaignConfig())
                self.assertEqual(run.call_count, 1)

    def test_dataset_preparation_preserves_existing_incomplete_caches(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'MAX_HOME': temp, 'MAX_DATA': str(Path(temp) / 'data')}):
            P = Paths(Path(temp) / 'runs')
            target = P.data / 'hypersim' / 'train'
            target.mkdir(parents=True)
            (target / 'keep').write_text('do not replace')
            fake = types.ModuleType('depthModelMax.v4.datasets')
            fake.split_ready = lambda path: (path.parent.name != 'hypersim', 'fixture')
            with patch.object(launch.sys, 'platform', 'linux'), patch.dict(sys.modules, {'depthModelMax.v4.datasets': fake}), \
                    patch.object(launch.subprocess, 'run') as run:
                with self.assertRaisesRegex(RuntimeError, 'incomplete dataset cache preserved'):
                    launch.prepare_required_datasets(P, config.CampaignConfig())
            run.assert_not_called()
            self.assertEqual((target / 'keep').read_text(), 'do not replace')

    def test_dataset_preparation_refuses_macos_before_import_or_download(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(launch.sys, 'platform', 'darwin'), \
                patch.object(launch.subprocess, 'run') as run:
            with self.assertRaisesRegex(RuntimeError, 'restricted to Linux'):
                launch.prepare_required_datasets(Paths(Path(temp) / 'runs'), config.CampaignConfig())
            run.assert_not_called()

    def test_explicit_preflight_prepares_data_first_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'MAX_HOME': temp}):
            args = cli.parser().parse_args(['--runs', str(Path(temp) / 'runs'), 'preflight', '--gpu', '0'])
            order = []
            def prepare(*args, **kwargs):
                order.append('data')
            def check(*args, **kwargs):
                order.append('preflight')
                return {'passed': True, 'checks': [], 'timings': {}}
            with patch.object(cli.sys, 'platform', 'linux'), patch.object(launch, 'lock_is_held', return_value=False), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(launch, 'prepare_required_datasets', side_effect=prepare), \
                    patch.object(preflight, 'run', side_effect=check), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.cmd_preflight(args), 0)
            self.assertEqual(order, ['data', 'preflight'])
            with patch.object(cli.sys, 'platform', 'linux'), patch.object(launch, 'lock_is_held', return_value=False), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(launch, 'prepare_required_datasets', side_effect=RuntimeError('fixture')), \
                    patch.object(preflight, 'run') as check, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.cmd_preflight(args), 1)
            check.assert_not_called()

    def test_detached_child_retains_the_lock_after_parent_closes_it(self):
        with tempfile.TemporaryDirectory() as temp:
            lock = FileLock(Path(temp) / 'startup.lock')
            self.assertTrue(lock.acquire())
            proc = subprocess.Popen([sys.executable, '-c', 'import sys; print("ready", flush=True); sys.stdin.read(1)'],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, start_new_session=True, pass_fds=(lock.f.fileno(),))
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 3)[0], 'fixture child did not start')
                self.assertEqual(proc.stdout.readline().strip(), 'ready')
                lock.release()
                competing = FileLock(Path(temp) / 'startup.lock')
                self.assertFalse(competing.acquire())
                proc.communicate('x', timeout=3)
                self.assertEqual(proc.returncode, 0)
                self.assertTrue(competing.acquire())
                competing.release()
            finally:
                lock.release()
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate(timeout=3)

    def test_start_detaches_and_passes_the_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            process = types.SimpleNamespace(pid=123)
            with patch.object(launch.sys, 'platform', 'linux'), patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(launch.subprocess, 'Popen', return_value=process) as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launch.start(P), 0)
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            self.assertEqual(len(popen.call_args.kwargs['pass_fds']), 1)
            self.assertEqual(popen.call_args.kwargs['env']['HF_HUB_OFFLINE'], '1')
            self.assertEqual(read_json(P.state / 'bootstrap.json')['phase'], 'starting')

    def test_existing_startup_or_supervisor_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            lock = FileLock(launch.bootstrap_lock(P))
            self.assertTrue(lock.acquire())
            try:
                with patch.object(launch.sys, 'platform', 'linux'), patch.object(scheduler, 'supervisor_alive', return_value=None), \
                        patch.object(launch.subprocess, 'Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(launch.start(P), 0)
                    popen.assert_not_called()
            finally:
                lock.release()
            with patch.object(launch.sys, 'platform', 'linux'), patch.object(scheduler, 'supervisor_alive', return_value={'pid': 1}), \
                    patch.object(launch.subprocess, 'Popen') as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launch.start(P), 0)
                popen.assert_not_called()

    def exercise_bootstrap(self, preflight_result, gpu_result=None, already_valid=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        P = Paths(Path(temp.name) / 'runs')
        P.state.mkdir(parents=True)
        fd = os.open(launch.bootstrap_lock(P), os.O_RDWR | os.O_CREAT, 0o600)
        devices = gpu_result if gpu_result is not None else {0: {'status': 'free'}, 1: {'status': 'free'}}
        with patch.object(launch.sys, 'platform', 'linux'), patch.dict(os.environ, {'V4_BOOTSTRAP_LOCK_FD': str(fd)}), \
                patch.object(scheduler, 'supervisor_alive', return_value=None), \
                patch.object(preflight, 'valid', return_value={'ok': already_valid, 'why': 'no preflight'}), \
                patch.object(launch, 'prepare_required_source'), \
                patch.object(launch, 'prepare_runtime_imports'), \
                patch.object(launch, 'prepare_required_models'), \
                patch.object(launch, 'prepare_required_datasets'), \
                patch.object(preflight, 'run', return_value=preflight_result) as preflight_run, \
                patch.object(gpu, 'snapshot', return_value=devices) as snapshot, \
                patch.object(cli, 'cmd_run', return_value=0) as campaign_run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = launch.bootstrap(P)
        return P, code, preflight_run, campaign_run, snapshot

    def test_missing_preflight_runs_then_starts_only_on_success(self):
        P, code, check, campaign, _ = self.exercise_bootstrap({'passed': True})
        self.assertEqual(code, 0)
        check.assert_called_once_with(P)
        campaign.assert_called_once()
        self.assertEqual(read_json(P.state / 'bootstrap.json')['phase'], 'running')

    def test_failed_preflight_never_starts_campaign(self):
        P, code, check, campaign, _ = self.exercise_bootstrap({'passed': False, 'checks': [
            {'name': 'checkpoint', 'critical': True, 'status': 'fail'}]})
        self.assertEqual(code, 1)
        check.assert_called_once()
        campaign.assert_not_called()
        self.assertIn('checkpoint', read_json(P.state / 'bootstrap.json')['message'])

    def test_skipped_preflight_checks_are_not_reported_as_failures(self):
        P, code, _, campaign, _ = self.exercise_bootstrap({'passed': False, 'checks': [
            {'name': 'checkpoint', 'critical': True, 'status': 'fail', 'detail': 'missing'},
            {'name': 'CUDA', 'critical': True, 'status': 'skip', 'detail': 'blocked'}]})
        self.assertEqual(code, 1)
        campaign.assert_not_called()
        message = read_json(P.state / 'bootstrap.json')['message']
        self.assertIn('checkpoint: missing', message)
        self.assertIn('1 checks could not run', message)
        self.assertNotIn('CUDA', message)

    def test_missing_pinned_source_is_installed_without_upgrading_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            def source_spec(name):
                return object() if name in ('utils3d_moge', 'triton') else None
            with patch.object(launch.importlib.util, 'find_spec', side_effect=source_spec), \
                    patch.object(launch.importlib.metadata, 'distribution', side_effect=launch.importlib.metadata.PackageNotFoundError), \
                    patch.object(launch.importlib, 'invalidate_caches'), \
                    patch.object(launch.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as pip, \
                    patch.object(preflight, 'verify_installed_source') as verify, contextlib.redirect_stdout(io.StringIO()):
                launch.prepare_required_source(P, config.CampaignConfig())
            command = pip.call_args.args[0]
            self.assertIn('--no-deps', command)
            self.assertFalse(any('torch' in value for value in command))
            self.assertTrue(any('microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a' in x for x in command))
            self.assertTrue(any('FlexGEMM.git@b2fadb29d41846c7981ade6801ffc689fae119cf' in x for x in command))
            self.assertFalse(any('utils3d-moge.git' in x for x in command))
            verify.assert_called_once_with('moge', registry.get('moge3_vitl').code_commit)

    def test_existing_unverified_source_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(launch.importlib.util, 'find_spec', return_value=object()), \
                patch.object(preflight, 'verify_installed_source', side_effect=RuntimeError('unverified')), \
                patch.object(launch.subprocess, 'run') as pip:
            with self.assertRaisesRegex(RuntimeError, 'unverified'):
                launch.prepare_required_source(Paths(Path(temp) / 'runs'), config.CampaignConfig())
            pip.assert_not_called()

    def test_present_distribution_without_importable_module_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(launch.importlib.util, 'find_spec', side_effect=lambda name: object() if name == 'triton' else None), \
                patch.object(launch.importlib.metadata, 'distribution', return_value=object()), \
                patch.object(launch.subprocess, 'run') as pip:
            with self.assertRaisesRegex(RuntimeError, 'preserve the environment'):
                launch.prepare_required_source(Paths(Path(temp) / 'runs'), config.CampaignConfig())
            pip.assert_not_called()

    def test_missing_triton_uses_the_existing_torch_exact_pin(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(launch.importlib.util, 'find_spec', side_effect=lambda name: None if name == 'triton' else object()), \
                patch.object(launch.importlib.metadata, 'requires', return_value=['triton==3.3.0; platform_system == "Linux"']), \
                patch.object(launch.importlib.metadata, 'distribution', side_effect=launch.importlib.metadata.PackageNotFoundError), \
                patch.object(launch.importlib, 'invalidate_caches'), \
                patch.object(launch.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as pip, \
                patch.object(preflight, 'verify_installed_source'), contextlib.redirect_stdout(io.StringIO()):
            launch.prepare_required_source(Paths(Path(temp) / 'runs'), config.CampaignConfig())
            self.assertIn('triton==3.3.0', pip.call_args.args[0])
            self.assertIn('--no-deps', pip.call_args.args[0])

    def test_missing_triton_without_a_torch_pin_does_not_guess(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(launch.importlib.util, 'find_spec', side_effect=lambda name: None if name == 'triton' else object()), \
                patch.object(launch.importlib.metadata, 'requires', return_value=[]), \
                patch.object(launch.subprocess, 'run') as pip:
            with self.assertRaisesRegex(RuntimeError, 'does not declare one exact Triton version'):
                launch.prepare_required_source(Paths(Path(temp) / 'runs'), config.CampaignConfig())
            pip.assert_not_called()

    def test_preflight_prints_check_name_before_running_it(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()) as out:
            def check():
                self.assertIn('[preflight] RUNNING example check', out.getvalue())
                return 'pass', 'done'
            preflight.Checks(Paths(Path(temp) / 'runs')).run('example check', check)
            self.assertIn('[preflight] PASS example check', out.getvalue())

    def test_missing_scipy_installs_with_existing_torch_and_numpy_versions_protected(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            installed = [types.SimpleNamespace(metadata={'Name': 'torch'}, version='2.7.1+cu128'),
                         types.SimpleNamespace(metadata={'Name': 'numpy'}, version='1.26.4')]
            def pip(command, **kwargs):
                constraint = Path(command[command.index('--constraint') + 1]).read_text()
                self.assertIn('torch==2.7.1+cu128\n', constraint)
                self.assertIn('numpy==1.26.4\n', constraint)
                self.assertIn('scipy>=1.8', command)
                self.assertNotIn('--upgrade', command)
                return types.SimpleNamespace(returncode=0)
            with patch.object(launch.importlib.util, 'find_spec', return_value=None), \
                    patch.object(launch.importlib.metadata, 'distribution', side_effect=launch.importlib.metadata.PackageNotFoundError), \
                    patch.object(launch.importlib.metadata, 'distributions', return_value=installed), \
                    patch.object(launch.subprocess, 'run', side_effect=pip) as run, \
                    patch.object(launch.importlib, 'invalidate_caches'), contextlib.redirect_stdout(io.StringIO()):
                launch.install_missing_runtime(P, 'scipy')
            run.assert_called_once()

    def test_runtime_import_probe_installs_missing_dependencies_and_retries_without_loading_models(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            responses = [types.SimpleNamespace(returncode=42, stdout='V4_MISSING_MODULE:scipy\n', stderr=''),
                         types.SimpleNamespace(returncode=42, stdout='V4_MISSING_MODULE:yaml\n', stderr=''),
                         types.SimpleNamespace(returncode=0, stdout='MoGe runtime imports available\n', stderr='')]
            with patch.object(launch.subprocess, 'run', side_effect=responses) as probe, \
                    patch.object(launch, 'install_missing_runtime') as install, contextlib.redirect_stdout(io.StringIO()):
                launch.prepare_runtime_imports(P)
            self.assertEqual(probe.call_count, 3)
            self.assertEqual([call.args[1] for call in install.call_args_list], ['scipy', 'yaml'])
            self.assertIn('importlib.import_module', probe.call_args.args[0][-1])
            self.assertNotIn('from_pretrained', probe.call_args.args[0][-1])

    def test_unknown_missing_module_never_invokes_pip(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(launch.subprocess, 'run') as pip:
            with self.assertRaisesRegex(RuntimeError, 'not in the supported'):
                launch.install_missing_runtime(Paths(Path(temp) / 'runs'), 'untrusted_unknown')
            pip.assert_not_called()

    def test_preflight_missing_dependency_is_installed_then_full_preflight_is_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            P.state.mkdir(parents=True)
            fd = os.open(launch.bootstrap_lock(P), os.O_RDWR | os.O_CREAT, 0o600)
            failure = {'passed': False, 'checks': [{'name': 'candidate', 'critical': True, 'status': 'fail',
                       'detail': "load failed: ModuleNotFoundError: No module named 'scipy'"}]}
            devices = {0: {'status': 'free'}, 1: {'status': 'free'}}
            with patch.object(launch.sys, 'platform', 'linux'), patch.dict(os.environ, {'V4_BOOTSTRAP_LOCK_FD': str(fd)}), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(preflight, 'valid', return_value={'ok': False, 'why': 'missing'}), \
                    patch.object(launch, 'prepare_required_source'), patch.object(launch, 'prepare_runtime_imports'), \
                    patch.object(launch, 'prepare_required_models'), patch.object(launch, 'prepare_required_datasets'), \
                    patch.object(launch, 'install_missing_runtime') as install, \
                    patch.object(gpu, 'snapshot', return_value=devices), \
                    patch.object(preflight, 'run', side_effect=[failure, {'passed': True}]) as check, \
                    patch.object(cli, 'cmd_run', return_value=0) as campaign, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(launch.bootstrap(P), 0)
            install.assert_called_once_with(P, 'scipy')
            self.assertEqual(check.call_count, 2)
            campaign.assert_called_once()

    def test_model_preparation_downloads_only_missing_enabled_checkpoints_then_restores_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            ccfg = config.CampaignConfig()
            first, second = ccfg.enabled_models
            verified = types.SimpleNamespace(state='verified', reason='ok', ok=True)
            missing = types.SimpleNamespace(state='missing', reason='missing', ok=False)
            calls = []
            def verify(cid, home):
                calls.append(cid)
                return missing if cid == first and calls.count(first) == 1 else verified
            def prepare(args, *, env, **kwargs):
                self.assertEqual(args[args.index('--datasets') + 1], '')
                self.assertEqual(args[args.index('--models') + 1], first)
                self.assertNotIn('HF_HUB_OFFLINE', env)
                self.assertNotIn('TRANSFORMERS_OFFLINE', env)
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                return types.SimpleNamespace(returncode=0)
            with patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}), \
                    patch.object(registry, 'verify', side_effect=verify), patch.object(launch.subprocess, 'run', side_effect=prepare), \
                    contextlib.redirect_stdout(io.StringIO()):
                launch.prepare_required_models(P, ccfg)
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')
            self.assertEqual(calls, [first, second, first, second])

    def test_bad_existing_checkpoint_is_preserved_and_blocks_prepare(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            bad = types.SimpleNamespace(state='hash_mismatch', reason='wrong hash', ok=False)
            with patch.object(registry, 'verify', return_value=bad), patch.object(launch.subprocess, 'run') as prepare:
                with self.assertRaisesRegex(RuntimeError, 'preserved'):
                    launch.prepare_required_models(P, config.CampaignConfig())
                prepare.assert_not_called()

    def test_verified_checkpoints_are_reused_without_download(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            verified = types.SimpleNamespace(state='verified', reason='ok', ok=True)
            with patch.object(registry, 'verify', return_value=verified), patch.object(launch.subprocess, 'run') as prepare, \
                    contextlib.redirect_stdout(io.StringIO()):
                launch.prepare_required_models(P, config.CampaignConfig())
                prepare.assert_not_called()

    def test_prepare_failure_restores_offline_and_blocks_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            missing = types.SimpleNamespace(state='missing', reason='missing', ok=False)
            with patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}), \
                    patch.object(registry, 'verify', return_value=missing), \
                    patch.object(launch.subprocess, 'run', return_value=types.SimpleNamespace(returncode=1)), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'preparation failed'):
                    launch.prepare_required_models(P, config.CampaignConfig())
                self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
                self.assertEqual(os.environ['TRANSFORMERS_OFFLINE'], '1')

    def test_bootstrap_does_not_run_preflight_or_campaign_when_preparation_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            P.state.mkdir(parents=True)
            fd = os.open(launch.bootstrap_lock(P), os.O_RDWR | os.O_CREAT, 0o600)
            with patch.object(launch.sys, 'platform', 'linux'), patch.dict(os.environ, {'V4_BOOTSTRAP_LOCK_FD': str(fd)}), \
                    patch.object(scheduler, 'supervisor_alive', return_value=None), \
                    patch.object(preflight, 'valid', return_value={'ok': False, 'why': 'missing'}), \
                    patch.object(launch, 'prepare_required_source'), \
                    patch.object(launch, 'prepare_runtime_imports'), \
                    patch.object(launch, 'prepare_required_models', side_effect=RuntimeError('download failed')), \
                    patch.object(preflight, 'run') as check, patch.object(cli, 'cmd_run') as campaign, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(launch.bootstrap(P), 1)
            check.assert_not_called()
            campaign.assert_not_called()
            self.assertIn('download failed', read_json(P.state / 'bootstrap.json')['message'])

    def test_busy_or_unknown_gpu_never_starts_preflight_or_campaign(self):
        for devices in ({0: {'status': 'busy', 'reason': 'foreign process'}, 1: {'status': 'free'}},
                        {1: {'status': 'free'}}):
            P, code, check, campaign, _ = self.exercise_bootstrap({'passed': True}, devices)
            self.assertEqual(code, 1)
            check.assert_not_called()
            campaign.assert_not_called()
            self.assertEqual(read_json(P.state / 'bootstrap.json')['phase'], 'failed')

    def test_valid_preflight_is_reused(self):
        _, code, check, campaign, snapshot = self.exercise_bootstrap({}, already_valid=True)
        self.assertEqual(code, 0)
        check.assert_not_called()
        snapshot.assert_not_called()
        campaign.assert_called_once()

    def test_wrong_inherited_lock_cannot_start_work(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            P.state.mkdir(parents=True)
            launch.bootstrap_lock(P).touch()
            fd = os.open(Path(temp) / 'different', os.O_RDWR | os.O_CREAT, 0o600)
            with patch.object(launch.sys, 'platform', 'linux'), patch.dict(os.environ, {'V4_BOOTSTRAP_LOCK_FD': str(fd)}), \
                    patch.object(preflight, 'run') as check, patch.object(cli, 'cmd_run') as campaign, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(launch.bootstrap(P), 1)
            check.assert_not_called()
            campaign.assert_not_called()


class Monitor(unittest.TestCase):
    def test_read_only_lock_probe_uses_shared_lock_and_detects_exclusive_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'monitor.lock'
            owner = FileLock(path)
            self.assertTrue(owner.acquire())
            try:
                self.assertTrue(launch.lock_is_held(path))
            finally:
                owner.release()
            with patch.object(launch.fcntl, 'flock', wraps=fcntl.flock) as flock:
                self.assertFalse(launch.lock_is_held(path))
                self.assertEqual(flock.call_args_list[0].args[1], fcntl.LOCK_SH | fcntl.LOCK_NB)

    def test_empty_monitor_is_read_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'not-created'
            text = launch.status_text(Paths(path))
            self.assertIn('No campaign running', text)
            self.assertFalse(path.exists())

    def test_monitor_reports_failure_and_campaign_status(self):
        with tempfile.TemporaryDirectory() as temp:
            P = Paths(Path(temp) / 'runs')
            launch.bootstrap_status(P, 'failed', 'fixture failed')
            self.assertIn('STARTUP FAILED', launch.status_text(P))
            launch.bootstrap_status(P, 'preflight', 'fixture interrupted')
            self.assertIn('STARTUP STOPPED during preflight', launch.status_text(P))
            P.campaign.write_text('{invalid')
            self.assertIn('CAMPAIGN STATE UNREADABLE', launch.status_text(P))
