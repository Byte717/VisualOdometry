"""Consolidated report: sections, honesty about missing numbers, atomic writes, lock. Pure Python."""

import json
import threading
import unittest

from depthModelMax.v4 import report as R
from depthModelMax.v4 import scheduler as S
from depthModelMax.v4 import config as C
from depthModelMax.v4.common import Paths, write_json
from depthModelMax.v4.tests._common import TempHome
from depthModelMax.v4.tests.test_scheduler import World

SECTIONS = ('## Current phase and processes', '## Decisions', '## Pretrained baselines', '## Candidates', '## Geometry versus metric-scale errors', '## Training',
            '## GPSD hypothesis', '## Winners', '## Held-out test', '## Exports', '## Datasets and splits', '## Checkpoint provenance and licences', '## Budget',
            '## Failures and retries', '## Limitations and unresolved problems')


class Sections(unittest.TestCase):
    def test_fresh_state_has_every_section_and_no_invented_numbers(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.tick()
            text = R.build(P, w.state, w.now)
            for s in SECTIONS:
                self.assertIn(s, text)
            self.assertIn('Selection not frozen yet; the held-out test sets stay locked', text)
            self.assertIn('no held-out result yet', text)
            self.assertNotIn('Verdict: supported', text)
            self.assertIn('not checked', text)                    # checkpoint verification not yet run

    def test_finished_campaign_reports_winners_and_held_out_after_freeze(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.run()
            text = R.build(P, w.state, w.now)
            self.assertIn('Accuracy winner: moge3_vitl', text)
            self.assertIn('Verdict: supported', text)
            self.assertIn('A5', text)
            self.assertIn('Campaign state: **done**', text)
            self.assertIn('| A5 | evaluated |', text)
            self.assertIn('Context: V3 official evaluations', text)

    def test_missing_metrics_print_na_never_zero(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.state['candidates']['A2'] = {'status': 'evaluated', 'reason': ''}
            w.state['dev']['A2'] = {'score': None}
            text = R.build(P, w.state, w.now)
            row = [l for l in text.splitlines() if l.startswith('| A2 |')][0]
            self.assertIn('n/a', row)
            self.assertNotIn('0.0000', row)

    def test_failures_listed_with_message(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.tick()
            j = w.state['jobs']['bench:da3_metric_large']
            j.update(state='failed', attempts=3, exit_code=1, note='gave up')
            write_json(P.job('bench_da3_metric_large') / 'failure.json', {'type': 'ImportError', 'message': 'no module depth_anything_3'})
            text = R.build(P, w.state, w.now)
            self.assertIn('bench:da3_metric_large | failed | 3', text)
            self.assertIn('ImportError: no module depth_anything_3', text)

    def test_aborted_banner(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.state['phase'] = 'aborted'
            w.state['abort_reason'] = 'split leakage'
            self.assertIn('ABORTED: split leakage', R.build(P, w.state, w.now))

    def test_limitations_include_novelty_caveat(self):
        self.assertTrue(any('not been established' in x for x in R.LIMITATIONS))
        self.assertTrue(any('384 px' in x for x in R.LIMITATIONS))


class Writing(unittest.TestCase):
    def test_atomic_write_and_no_partial_file(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.tick()
            R.write(P, w.state)
            first = P.report.read_text()
            self.assertTrue(first.startswith('# DepthModelMax V4 report'))
            R.write(P, w.state)
            self.assertEqual(sorted(p.name for p in P.state.glob('report.md*')), ['report.md'])

    def test_concurrent_writers_never_corrupt(self):
        with TempHome():
            P = Paths()
            w = World(P)
            w.tick()
            errs = []

            def go():
                try:
                    for _ in range(10):
                        R.write(P, w.state)
                        text = P.report.read_text() if P.report.exists() else ''
                        if text and '## Limitations and unresolved problems' not in text:
                            errs.append('partial report')
                except Exception as error:  # noqa: BLE001
                    errs.append(repr(error))
            threads = [threading.Thread(target=go) for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            self.assertEqual(errs, [])

    def test_report_error_does_not_raise(self):
        with TempHome():
            P = Paths()
            R.write(P, {'broken': True})                          # malformed state: logged, never raised
            self.assertTrue((P.state / 'report_error.txt').exists())


class Helpers(unittest.TestCase):
    def test_formatting(self):
        self.assertEqual(R.f(None), 'n/a')
        self.assertEqual(R.f(0.123456), '0.1235')
        self.assertEqual(R.hms(3725), '1h02m')
        self.assertIn('_none_', R.table(['a'], []))


if __name__ == '__main__':
    unittest.main()
