"""Dashboard rendering and read-only behaviour. Pure Python (fake state and logs in a temporary $MAX_HOME).

    python -m unittest depthModelMax.v3.tests.test_monitor -v
"""

from __future__ import annotations

import io
import os
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from depthModelMax.v3 import monitor as M
from depthModelMax.v3 import procs as Pr
from depthModelMax.v3 import scheduler as S
from depthModelMax.v3.tests._common import TempHome
from depthModelMax.v3.tests.test_scheduler import make_state

NVSMI = ('0, NVIDIA GeForce RTX 3090, GPU-aaa, 98, 15000, 24576, 84, 330.5, 350.0, 1695\n'
         '1, NVIDIA GeForce RTX 3090, GPU-bbb, 97, 14000, 24576, 70, 320.0, 350.0, 1800\n')


def val_row(step: int, score: float, hours: float) -> dict:
    sp = {k: {'abs_rel': score * f, 'd1': 0.8, 'rmse': 0.5, 'aligned_abs_rel': score * 0.7, 'scale_bias': 0.05,
              'g_err': 0.1, 'local_abs': 0.02, 'focal_sensitivity': 0.8, 'gate_mean': 0.4, 'active_tokens': 9.0,
              'token_entropy': 0.7, 'plane_valid_frac': 0.6, 'surface_abs_rel': 0.2, 'freeform_abs_rel': 0.18}
          for k, f in (('nyu', 1.0), ('diode_indoor', 1.2), ('diode_outdoor', 2.5))}
    return {'step': step, 'elapsed_h': hours, 'score': score, 'score_core': score, 'splits': sp,
            'generalisation_gap': {'nyu': {'ratio': 2.3, 'train_abs_rel': 0.05, 'val_abs_rel': 0.115}}}


def fake_experiment(P: Pr.Paths) -> dict:
    st = make_state(P, time.time() - 3600)
    st['jobs']['v3_direct_depth'].update(status='running', gpu=0, attempts=1)
    st['jobs']['v3_geometry_former'].update(status='running', gpu=1, attempts=1)
    S.save(P, st)
    for name, score in (('v3_direct_depth', 0.2), ('v3_geometry_former', 0.22)):
        run = P.run(name)
        (run / 'logs').mkdir(parents=True)
        (run / 'checkpoints').mkdir()
        Pr.write_json(run / 'status.json', {'state': 'training', 'step': 2100, 'total_steps': 16800, 'stage': 3, 'blocks': 8,
                                            'elapsed_h': 1.0, 'budget_left_h': 9.0, 'next_val_s': 600,
                                            'best': {'step': 2100, 'score': score, 'score_core': score}})
        with open(run / 'logs' / 'metrics.jsonl', 'w') as f:
            for i in range(30):
                f.write(__import__('json').dumps({'step': 25 * i, 'total': 1.0 - 0.01 * i, 'img_s': 7.5,
                                                  'reserved_gib': 17.2}) + '\n')
        with open(run / 'logs' / 'validation.jsonl', 'w') as f:
            for k, s in enumerate((1050, 2100)):
                f.write(__import__('json').dumps(val_row(s, score + 0.05 * (1 - k), 0.5 * (k + 1))) + '\n')
        with open(run / 'logs' / 'events.jsonl', 'w') as f:
            f.write(__import__('json').dumps({'time': '2026-11-15 10:00:00', 'kind': 'warning', 'text': 'GPU temperature 84 C'}) + '\n')
        (run / 'heartbeat').touch()
    return st


def snapshot(root: Path) -> dict:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for n in filenames + dirnames:
            p = Path(dirpath) / n
            st = p.lstat()
            out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        root = self.home.__enter__()
        self.root = root
        self.P = Pr.Paths()
        fake_experiment(self.P)
        nv = root / 'nvsmi.txt'
        nv.write_text(NVSMI)
        os.environ['_V3_TEST_NVSMI'] = str(nv)

    def tearDown(self):
        os.environ.pop('_V3_TEST_NVSMI', None)
        self.home.__exit__()

    def frame(self, width=170) -> str:
        return M.plain(M.render(M.collect(self.P, M.System()), width, 200, True))

    def test_panels_and_system(self):
        text = self.frame()
        for s in ('DirectDepth', 'ScaleDepth', 'GeometryFormer', 'RUNNING', 'QUEUED', 'GPU 0', 'GPU 1', 'NYU',
                  'DIODE out', 'budget left', 'combined', 'thermal warning', 'img/s', 'gate', 'g_err', 'Matched step 2,100'):
            self.assertIn(s, text, s)

    def test_narrow_terminal_stacks_panels(self):
        text = self.frame(80)
        self.assertTrue(all(len(line) <= 80 for line in text.splitlines()))
        self.assertIn('GeometryFormer', text)

    def test_ascii(self):
        text = M.plain(M.render(M.collect(self.P, M.System()), 150, 200, False))
        self.assertTrue(all(ord(c) < 128 for c in text))

    def test_read_only(self):
        before = snapshot(self.root)
        self.frame()
        buf = io.StringIO()
        with redirect_stdout(buf):
            M.main(['--once'])
        self.assertIn('DepthModelMax V3', buf.getvalue())
        self.assertEqual(snapshot(self.root), before)

    def test_states(self):
        self.assertEqual(M.run_state({'job': {'status': 'queued'}, 'exists': False}, 0), 'QUEUED')
        self.assertEqual(M.run_state({'job': {'status': 'running'}, 'status': {'state': 'training'}, 'exists': True,
                                      'heartbeat_age': 2000}, 0), 'STALLED?')
        self.assertEqual(M.run_state({'job': {'status': 'gave_up'}, 'status': {}, 'exists': True}, 0), 'FAILED')
        self.assertEqual(M.state_style('FAILED'), 'err')
        self.assertEqual(M.state_style('RUNNING'), 'ok')

    def test_no_experiment(self):
        (self.P.state / 'state.json').unlink()
        self.assertIn('No V3 experiment yet', self.frame())

    def test_unmatched_steps_are_labelled(self):
        run = self.P.run('v3_geometry_former')
        with open(run / 'logs' / 'validation.jsonl', 'w') as f:
            f.write(__import__('json').dumps(val_row(999, 0.3, 0.4)) + '\n')
        self.assertIn('NOT step-matched', self.frame())

    def test_quit_keys_documented(self):
        src = Path(M.__file__).read_text()
        self.assertIn("ord('q'), ord('Q'), 27, 3", src)
        self.assertIn('except KeyboardInterrupt', src)


if __name__ == '__main__':
    unittest.main()
