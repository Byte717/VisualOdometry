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

from depthModelMax.v4 import cli, gpu, launch, preflight, scheduler
from depthModelMax.v4.common import FileLock, Paths, read_json


class Startup(unittest.TestCase):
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
