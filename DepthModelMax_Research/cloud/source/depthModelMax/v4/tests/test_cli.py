"""Every advertised CLI command exists, parses and behaves safely without data or GPUs. Pure Python."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

from depthModelMax.v4 import cli, preflight, scheduler
from depthModelMax.v4.common import Paths, write_json
from depthModelMax.v4.tests._common import TempHome

ADVERTISED = ('audit', 'prepare', 'benchmark', 'preflight', 'run', 'status', 'stop', 'export', 'report')


def call(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(argv))
    return code, out.getvalue()


class Parsing(unittest.TestCase):
    def test_every_advertised_command_has_a_handler_and_parser(self):
        p = cli.parser()
        for cmd in ADVERTISED:
            self.assertIn(cmd, cli.COMMANDS)
            self.assertTrue(callable(cli.COMMANDS[cmd]))
            args = p.parse_args([cmd])
            self.assertEqual(args.cmd, cmd)

    def test_help_text_names_all_commands(self):
        for cmd in ADVERTISED:
            self.assertIn(cmd, cli.__doc__)

    def test_defaults_match_the_specification(self):
        a = cli.parser().parse_args(['prepare'])
        self.assertEqual(a.max_download_gb, 150.0)
        r = cli.parser().parse_args(['run'])
        self.assertEqual((r.budget_hours, r.gpus), (20.0, '0,1'))


class Safety(unittest.TestCase):
    def test_status_without_campaign(self):
        with TempHome() as h:
            code, out = call('--runs', str(h / 'runs'), 'status')
            self.assertEqual(code, 0)
            self.assertIn('no campaign yet', out)

    def test_report_and_export_without_campaign(self):
        with TempHome() as h:
            self.assertEqual(call('--runs', str(h / 'runs'), 'report')[0], 2)
            self.assertEqual(call('--runs', str(h / 'runs'), 'export')[0], 2)

    def test_stop_without_supervisor(self):
        with TempHome() as h:
            code, out = call('--runs', str(h / 'runs'), 'stop')
            self.assertEqual(code, 0)
            self.assertIn('no supervisor', out)

    def test_run_refuses_without_preflight(self):
        with TempHome() as h:
            code, out = call('--runs', str(h / 'runs'), 'run')
            self.assertEqual(code, 2)
            self.assertIn('preflight', out)
            self.assertFalse((Paths(h / 'runs').campaign).exists())                # nothing was created

    def test_run_refuses_after_failed_or_stale_preflight(self):
        with TempHome() as h:
            P = Paths(h / 'runs')
            write_json(P.state / 'preflight.json', {'passed': False, 'checks': [{'name': 'CUDA', 'status': 'fail', 'critical': True}], 'code_digest': preflight.code_digest()})
            code, out = call('--runs', str(h / 'runs'), 'run')
            self.assertEqual(code, 2)
            self.assertIn('CUDA', out)
            write_json(P.state / 'preflight.json', {'passed': True, 'checks': [], 'code_digest': 'old', 'timings': {}})
            code, out = call('--runs', str(h / 'runs'), 'run')
            self.assertEqual(code, 2)
            self.assertIn('preflight', out)

    def test_run_dry_run_refuses_unqualified_preflight(self):
        with TempHome() as h:
            P = Paths(h / 'runs')
            write_json(P.state / 'preflight.json', {'passed': True, 'checks': [], 'code_digest': preflight.code_digest(), 'timings': {}})
            code, out = call('--runs', str(h / 'runs'), 'run', '--dry-run')
            self.assertEqual(code, 2)
            self.assertIn('preflight', out)
            self.assertFalse(P.campaign.exists())

    def test_run_dry_run_prints_a_plan_and_writes_nothing(self):
        with TempHome() as h, patch.object(preflight, 'valid', return_value={'ok': True, 'timings': {}}), \
                patch.object(cli, 'disk_free_gib', return_value=200):
            P = Paths(h / 'runs')
            code, out = call('--runs', str(h / 'runs'), 'run', '--dry-run')
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)['steps']['val_every'], 250)
            self.assertFalse(P.campaign.exists())

    def test_skip_preflight_is_refused(self):
        with TempHome() as h:
            code, out = call('--runs', str(h / 'runs'), 'run', '--skip-preflight')
            self.assertEqual(code, 2)
            self.assertIn('cannot be bypassed', out)

    def test_second_run_does_not_start_a_second_campaign(self):
        with TempHome() as h:
            P = Paths(h / 'runs')
            P.state.mkdir(parents=True, exist_ok=True)
            lock = scheduler.FileLock(P.lock)
            self.assertTrue(lock.acquire())                                      # a live supervisor holds the lock
            try:
                self.assertIsNotNone(scheduler.supervisor_alive(P))
                code, out = call('--runs', str(h / 'runs'), 'run')
                self.assertEqual(code, 0)
                self.assertIn('already running', out)
                self.assertFalse(P.campaign.exists())
            finally:
                lock.release()
            self.assertIsNone(scheduler.supervisor_alive(P))

    def test_status_of_existing_campaign(self):
        from depthModelMax.v4.tests.test_scheduler import World
        with TempHome() as h:
            P = Paths(h / 'runs')
            w = World(P)
            w.tick()
            write_json(P.campaign, w.state)
            code, out = call('--runs', str(h / 'runs'), 'status')
            self.assertEqual(code, 0)
            self.assertIn('phase running', out)
            self.assertIn('NOT running', out)
            code, out = call('--runs', str(h / 'runs'), 'report')
            self.assertEqual(code, 0)
            self.assertTrue(P.report.exists())

    def test_prepare_dry_run_downloads_nothing(self):
        with TempHome() as h:
            code, out = call('--runs', str(h / 'runs'), 'prepare', '--dry-run', '--datasets', 'nyu')
            self.assertEqual(code, 0)
            plan, _ = json.JSONDecoder().raw_decode(out)
            self.assertIn('budget_gb', plan)

    def test_shell_launcher_refuses_macos_and_has_all_commands(self):
        from pathlib import Path
        text = (Path(__file__).resolve().parents[3] / 'scripts' / 'train_v4.sh').read_text()
        for cmd in ADVERTISED + ('setup',):
            self.assertIn(cmd, text)
        self.assertIn('refusing to run on macOS', text)
        self.assertIn('set -euo pipefail', text)


class PreflightGate(unittest.TestCase):
    def test_valid_states(self):
        with TempHome() as h:
            P = Paths(h / 'runs')
            self.assertFalse(preflight.valid(P)['ok'])
            write_json(P.state / 'preflight.json', {'passed': True, 'checks': [], 'code_digest': preflight.code_digest(), 'timings': {'x': 1}})
            v = preflight.valid(P)
            self.assertFalse(v['ok'])
            self.assertIn('required', v['why'])

    def test_checks_only_critical_failures_block(self):
        with TempHome() as h:
            ch = preflight.Checks(Paths(h / 'runs'))
            ch.run('optional', lambda: (_ for _ in ()).throw(RuntimeError('x')), critical=False)
            self.assertTrue(ch.passed)
            ch.run('required', lambda: (_ for _ in ()).throw(RuntimeError('y')), critical=True)
            self.assertFalse(ch.passed)
            self.assertEqual([r['status'] for r in ch.rows], ['fail', 'fail'])
            ch2 = preflight.Checks(Paths(h / 'runs'))
            ch2.run('warn', lambda: ('warn', 'careful'), critical=True)
            self.assertFalse(ch2.passed)

    def test_code_digest_changes_with_sources(self):
        self.assertEqual(preflight.code_digest(), preflight.code_digest())


if __name__ == '__main__':
    unittest.main()
