"""Safe repeated invocation of train_v3.sh (launch.main): no duplicates, no reset, no silent budget extension.
Pure Python: preflight, GPU and process functions are replaced by fakes.

    python -m unittest depthModelMax.v3.tests.test_launch -v
"""

from __future__ import annotations

import io
import platform
import unittest
from contextlib import redirect_stdout
from unittest import mock

from depthModelMax.v3 import launch as L
from depthModelMax.v3 import procs as Pr
from depthModelMax.v3 import scheduler as S
from depthModelMax.v3.tests._common import TempHome
from depthModelMax.v3.tests.test_scheduler import make_state


def run_main(*argv) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = L.main(list(argv))
    return code, buf.getvalue()


class RepeatedInvocationTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.home.__enter__()
        self.P = Pr.Paths()
        self.st = make_state(self.P, 1_000_000.0)
        S.save(self.P, self.st)
        self.before = Pr.read_json(self.P.state / 'state.json')

    def tearDown(self):
        self.home.__exit__()

    def test_running_experiment_is_left_alone(self):
        with mock.patch.object(S, 'supervisor_alive', return_value={'pid': 123}), \
                mock.patch.object(S, 'start_detached') as start, mock.patch.object(L, 'fresh') as fresh:
            code, out = run_main()
        self.assertEqual(code, 0)
        start.assert_not_called()
        fresh.assert_not_called()
        self.assertIn('already running', out)
        self.assertEqual(Pr.read_json(self.P.state / 'state.json'), self.before)

    def test_dead_scheduler_is_restarted_without_reset(self):
        with mock.patch.object(S, 'supervisor_alive', return_value=None), \
                mock.patch.object(S, 'start_detached', return_value=999) as start, mock.patch.object(L, 'fresh') as fresh:
            code, out = run_main()
        self.assertEqual(code, 0)
        start.assert_called_once()
        fresh.assert_not_called()
        after = Pr.read_json(self.P.state / 'state.json')
        self.assertEqual(after['deadline_epoch'], self.before['deadline_epoch'])
        self.assertEqual(after['jobs'], self.before['jobs'])
        self.assertIn('ORIGINAL deadline', out)

    def test_finished_experiment_is_not_restarted(self):
        self.st['finished'] = True
        S.save(self.P, self.st)
        with mock.patch.object(S, 'supervisor_alive', return_value=None), \
                mock.patch.object(S, 'start_detached') as start:
            run_main()
        start.assert_not_called()

    def test_status_never_starts_anything(self):
        with mock.patch.object(S, 'supervisor_alive', return_value=None), \
                mock.patch.object(S, 'start_detached') as start:
            code, out = run_main('--status')
        start.assert_not_called()
        self.assertIn('DepthModelMax V3 experiment', out)

    def test_concurrent_invocation_does_nothing(self):
        lock = Pr.FileLock(self.P.state / 'launch.lock')
        self.assertTrue(lock.acquire())
        try:
            with mock.patch.object(S, 'start_detached') as start, mock.patch.object(L, 'fresh') as fresh:
                code, out = run_main()
        finally:
            lock.release()
        self.assertEqual(code, 0)
        start.assert_not_called()
        fresh.assert_not_called()
        self.assertIn('another', out)

    def test_extra_hours_only_by_explicit_request(self):
        with mock.patch.object(S, 'supervisor_alive', return_value={'pid': 1}):
            run_main('--authorize-extra-hours', '3')
        self.assertEqual(Pr.read_json(self.P.state / 'state.json')['deadline_epoch'], self.before['deadline_epoch'])
        reqs = list((self.P.state / 'requests').glob('*.json'))
        self.assertEqual(len(reqs), 1)
        self.assertEqual(Pr.read_json(reqs[0])['hours'], 3)


class FreshStartTests(unittest.TestCase):
    def test_refuses_on_macos_and_creates_no_state(self):
        with TempHome():
            P = Pr.Paths()
            with mock.patch.object(platform, 'system', return_value='Darwin'):
                code, out = run_main()
            self.assertEqual(code, 2)
            self.assertIn('never on the Mac', out)
            self.assertFalse((P.state / 'state.json').exists())

    def test_busy_gpu_refuses_without_stopping_anything(self):
        with TempHome():
            P = Pr.Paths()
            probe = {'torch': '2.9.1', 'cuda': '12.8', 'available': True, 'count': 2, 'timm': '1', 'dinov2_ok': True,
                     'dinov2_params': 304_000_000,
                     'devices': [{'index': 0, 'uuid': 'a', 'total_gib': 24.0}, {'index': 1, 'uuid': 'b', 'total_gib': 24.0}]}
            inv = [{'index': 0, 'uuid': 'a', 'name': 'RTX 3090', 'temp': 40.0, 'power': 30.0},
                   {'index': 1, 'uuid': 'b', 'name': 'RTX 3090', 'temp': 40.0, 'power': 30.0}]
            fake = mock.Mock(returncode=0, stdout='PROBE ' + __import__('json').dumps(probe), stderr='')
            with mock.patch.object(platform, 'system', return_value='Linux'), \
                    mock.patch.object(L, 'run_py', return_value=fake), \
                    mock.patch.object(L, 'venv_python', return_value='python'), \
                    mock.patch.object(Pr, 'nvidia_inventory', return_value=inv), \
                    mock.patch.object(Pr, 'v2_claims', return_value={1: 'geospatial_query'}), \
                    mock.patch.object(Pr, 'v3_claims', return_value={}), \
                    mock.patch.object(Pr, 'compute_apps', return_value=[]), \
                    mock.patch('os.kill') as kill:
                code, out = run_main()
            self.assertEqual(code, 3)
            kill.assert_not_called()
            self.assertIn('./scripts/max stop --run geospatial_query', out)
            self.assertFalse((P.state / 'state.json').exists())
            report = (P.state / 'report.md').read_text()          # a preflight failure still produces the report
            self.assertIn('PREFLIGHT FAILED', report)
            self.assertIn('GPUs are not free', report)
            self.assertIn('geospatial_query', report)

    def test_probe_failure_report_has_command_traceback_and_recovery(self):
        with TempHome():
            P = Pr.Paths()
            r = mock.Mock(returncode=1, stdout='', stderr='Traceback (most recent call last):\n  File "<string>", line 2\nImportError: no torch\n')
            with mock.patch.object(platform, 'system', return_value='Linux'), \
                    mock.patch.object(L, 'venv_python', return_value='/venv/bin/python'), \
                    mock.patch.object(L.subprocess, 'run', return_value=r):
                code, out = run_main()
            self.assertEqual(code, 2)
            report = (P.state / 'report.md').read_text()
            self.assertIn('/venv/bin/python -c', report)
            self.assertIn('ImportError: no torch', report)
            self.assertIn('platform, environment, GPUs', report)
            self.assertIn('./scripts/train_v3.sh', report)
            self.assertEqual(Pr.read_json(P.state / 'failure.json')['where'], 'preflight: platform, environment, GPUs')
            self.assertFalse((P.state / 'state.json').exists())


class WorkerChoiceTests(unittest.TestCase):
    def test_choose_workers(self):
        w, why = L.choose_workers({'workers': {'2': 10.0, '4': 30.0, '6': 45.0}}, 12.0)
        self.assertEqual(w, 4)
        w, why = L.choose_workers({'workers': {'2': 10.0, '4': 12.0}}, 12.0)
        self.assertEqual(w, 4)
        self.assertTrue(why.startswith('WARNING'))


if __name__ == '__main__':
    unittest.main()
