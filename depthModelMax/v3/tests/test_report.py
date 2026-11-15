"""Comparison report and limitation diagnosis. Pure Python.

    python -m unittest depthModelMax.v3.tests.test_report -v
"""

from __future__ import annotations

import json
import unittest

from depthModelMax.v3 import procs as Pr
from depthModelMax.v3 import report as R
from depthModelMax.v3.tests._common import TempHome
from depthModelMax.v3.tests.test_monitor import fake_experiment, val_row


class ReportTests(unittest.TestCase):
    def test_report_sections_and_labels(self):
        with TempHome():
            P = Pr.Paths()
            st = fake_experiment(P)
            v2 = P.run('ray_query') / 'logs'
            v2.mkdir(parents=True)
            (v2 / 'validation.jsonl').write_text(json.dumps({'step': 5000, 'nyu': {'abs_rel': 0.12, 'd1': 0.86},
                                                             'diode_outdoor': {'abs_rel': 0.5}}) + '\n')
            path = R.write(P, st)
            text = path.read_text()
            for s in ('Step-matched comparison', 'Time-matched comparison', 'NOT step-matched', 'Historical V2 baselines',
                      'official benchmark result', 'not a leaderboard result', 'ray_query', 'Long-term targets'):
                self.assertIn(s, text, s)
            rep = Pr.read_json(P.state / 'report.json')
            self.assertEqual(rep['common_steps'], [1050, 2100])
            self.assertAlmostEqual(rep['v2']['ray_query']['score'], (0.12 * 0.5) ** 0.5)

    def test_diagnosis(self):
        rows = [val_row(1000 * (i + 1), 0.4 - 0.03 * i, i) for i in range(8)]
        d = ' '.join(R.diagnose('x', rows, {}, {'status': 'finished', 'attempts': 1}))
        self.assertIn('OPTIMISATION TIME', d)
        self.assertIn('OVERFITTING / DATA DIVERSITY', d)
        rows[-1]['splits']['nyu'].update(abs_rel=0.3, aligned_abs_rel=0.1, gate_mean=0.01, active_tokens=1.0)
        d = ' '.join(R.diagnose('x', rows, {'nonfinite': 3}, {'status': 'finished', 'attempts': 2}))
        for s in ('SCALE ESTIMATION', 'GATE COLLAPSE', 'TOKEN COLLAPSE', 'NUMERICS'):
            self.assertIn(s, d)
        self.assertEqual(R.diagnose('x', [], {}, None), ['no validation yet'])


if __name__ == '__main__':
    unittest.main()
