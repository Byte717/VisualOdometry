"""V4 dashboard tests: standard-library fixtures, no model execution or GPU queries."""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4 import monitor
from depthModelMax.v4.common import FileLock, Paths, write_json


SYSTEM = {'gpus': [{'index': 0, 'name': 'RTX 3090', 'util': 80, 'mem_used_mib': 8192,
                    'mem_total_mib': 24576, 'temp': 70, 'power': 200, 'power_limit': 350}],
          'cpu': 25, 'cpus': 8, 'load': (1, 2, 3), 'mem': (10, 32)}


class Dashboard(unittest.TestCase):
    def test_collect_and_render_actual_v4_job_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            P = Paths(Path(tmp) / 'runs')
            write_json(P.campaign, {'phase': 'running', 'deadline_ts': 9999999999,
                                   'gpus': {'0': {'job': 'train:A1', 'observation': {'status': 'assigned', 'reason': 'V4 job'}}},
                                   'jobs': {'train:A1': {'state': 'running', 'kind': 'train', 'gpu': 0, 'prio': 1},
                                            'eval:A1': {'state': 'queued', 'kind': 'eval', 'gpu': None}}})
            job = P.job('train_A1')
            write_json(job / 'status.json', {'step': 10, 'total_steps': 100, 'best': 0.2, 'micro_batch': 2, 'accum': 4})
            rows = [{'kind': 'train', 'step': 20, 'gt': 0.4, 'teacher': 0.2, 'step_s': 1.2, 'vram_gib': 8},
                    {'kind': 'train', 'step': 30, 'gt': 0.3, 'teacher': 0.1, 'step_s': 1.1, 'vram_gib': 9},
                    {'kind': 'val', 'step': 10, 'score': 0.2, 'sets': {'nyu': {'abs_rel': 0.2, 'd1': 0.8}}}]
            (job / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            lock = FileLock(P.lock)
            self.assertTrue(lock.acquire())
            try:
                system = type('SystemFixture', (), {'read': lambda self: SYSTEM})()
                model = monitor.collect(P, system)
                output = monitor.plain(monitor.render(model, 150, 60, False))
            finally:
                lock.release()
            for expected in ('DepthModelMax V4', 'supervisor running', 'GPU 0', 'RTX 3090', '80%', '8.0/24.0 GiB',
                             'train:A1', 'eval:A1', '30/100', 'GT loss', 'teacher 0.100', 'validation @ 10', 'nyu',
                             'batch 2x4', 'Report:'):
                self.assertIn(expected, output)
            self.assertIn('30.0%', output)
            self.assertNotIn('40.0%', output)

    def test_preflight_failure_and_missing_campaign_remain_visible_and_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / 'missing'
            P = Paths(runs)
            system = type('SystemFixture', (), {'read': lambda self: {**SYSTEM, 'gpus': []}})()
            model = monitor.collect(P, system)
            self.assertIn('No campaign running', monitor.plain(monitor.render(model, 80, 40, False)))
            self.assertFalse(runs.exists())
            write_json(P.state / 'bootstrap.json', {'phase': 'failed', 'message': 'checkpoint missing'})
            (P.state / 'bootstrap.log').write_text('checkpoint missing\n')
            output = monitor.plain(monitor.render(monitor.collect(P, system), 80, 40, False))
            self.assertIn('STARTUP FAILED: checkpoint missing', output)
            self.assertIn('Recent startup output:', output)
            self.assertIn('checkpoint missing', output)

    def test_cli_once_ascii_and_no_model_or_gpu_execution(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'MAX_RUNS': tmp}), \
                patch.object(monitor.System, 'read', return_value={**SYSTEM, 'gpus': []}), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(monitor.main(3, 'monitor', '--once', '--ascii'), 0)
            self.assertIn('DepthModelMax V4', output.getvalue())
            self.assertTrue(output.getvalue().isascii())

    def test_preflight_distinguishes_failures_from_skipped_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            P = Paths(Path(tmp) / 'runs')
            write_json(P.state / 'bootstrap.json', {'phase': 'failed', 'message': 'Preflight did not pass'})
            write_json(P.state / 'preflight.json', {'checks': [
                {'name': 'checkpoint', 'status': 'fail', 'critical': True, 'detail': 'missing model'},
                {'name': 'CUDA', 'status': 'skip', 'critical': True, 'detail': 'blocked'},
                {'name': 'optional model', 'status': 'excluded', 'critical': False}]})
            system = type('SystemFixture', (), {'read': lambda self: {**SYSTEM, 'gpus': []}})()
            output = monitor.plain(monitor.render(monitor.collect(P, system), 80, 40, False))
            self.assertIn('FAILED checkpoint: missing model', output)
            self.assertIn('1 checks were not run', output)
            self.assertNotIn('FAILED CUDA', output)

    def test_monitor_shows_setup_and_current_preflight_check_before_gpu_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            P = Paths(Path(tmp) / 'runs')
            write_json(P.state / 'bootstrap.json', {'phase': 'preflight', 'message': 'Running required preflight on GPU 0.'})
            (P.state / 'bootstrap.log').write_text('[preflight] PASS source: verified\n[preflight] RUNNING CUDA\n')
            lock = FileLock(P.state / 'bootstrap.lock')
            self.assertTrue(lock.acquire())
            try:
                system = type('SystemFixture', (), {'read': lambda self: SYSTEM})()
                output = monitor.plain(monitor.render(monitor.collect(P, system), 100, 40, False))
            finally:
                lock.release()
            self.assertIn('STARTUP PREFLIGHT: Running required preflight on GPU 0.', output)
            self.assertIn('[preflight] RUNNING CUDA', output)
            self.assertLess(output.index('[preflight] RUNNING CUDA'), output.index('GPU 0 RTX'))

    def test_interactive_dashboard_draws_and_quits_without_stopping_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            drawn = []
            screen = types.SimpleNamespace(timeout=lambda _: None, getmaxyx=lambda: (30, 120), erase=lambda: None,
                                           addstr=lambda y, x, text, attr: drawn.append(text), refresh=lambda: None,
                                           getch=lambda: ord('q'))
            fake_curses = types.SimpleNamespace(curs_set=lambda _: None, error=type('error', (Exception,), {}),
                                               KEY_RESIZE=410, wrapper=lambda fn: fn(screen))
            with patch.dict(sys.modules, {'curses': fake_curses}), patch.object(monitor, 'styles', return_value={'': 0}), \
                    patch.object(monitor.System, 'read', return_value=SYSTEM):
                self.assertEqual(monitor.run_curses(Paths(Path(tmp) / 'runs'), 2, True), 0)
            self.assertIn('DepthModelMax V4', ''.join(drawn))
            self.assertIn('GPU 0', ''.join(drawn))


if __name__ == '__main__':
    unittest.main()
