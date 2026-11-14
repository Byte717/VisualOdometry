"""Tests for the read-only dashboard (``./scripts/max watch``). Standard library only; no terminal needed.

  python3 -m unittest depthModelMax.v2.tests.test_dashboard -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v2 import cli, dashboard as D

REPO = Path(__file__).resolve().parents[3]
NVSMI = ('0, NVIDIA GeForce RTX 3090, GPU-aaaa, 96, 20500, 24576, 70, 300.1, 350.00\n'
         '1, NVIDIA GeForce RTX 3090, GPU-bbbb, 94, 19800, 24576, 68, [N/A], [N/A]\n')


def val(step, stage, score, nyu, din, dout):
    return {'step': step, 'stage': stage, 'score': score, 'nyu': {'abs_rel': nyu, 'd1': 0.86},
            'diode_indoor': {'abs_rel': din, 'd1': 0.65}, 'diode_outdoor': {'abs_rel': dout, 'd1': 0.52}}


def make_run(root: Path, name: str, gpu: int, step: int, vals: list[dict], alive: bool = True, world_rows: int = 0) -> Path:
    run = root / name
    (run / 'logs').mkdir(parents=True)
    (run / 'checkpoints').mkdir()
    (run / 'run_state.json').write_text(json.dumps({'state': 'running', 'supervisor_pid': os.getpid() if alive else 999999,
                                                    'gpu_ids': [gpu], 'gpu_names': ['NVIDIA GeForce RTX 3090']}))
    (run / 'status.json').write_text(json.dumps({'state': 'training', 'step': step, 'stage': 2, 'total_steps': 133596,
                                                 'gpu': [{'physical_id': gpu, 'name': 'NVIDIA GeForce RTX 3090',
                                                          'verified': True}]}))
    (run / 'config.json').write_text(json.dumps({'schedule': {'stage2_steps': 27600, 'stage3_steps': 105996,
                                                              'step_images': 16, 'budget_hours': 40},
                                                 'environment': {'world_size': 2 if world_rows else 1}}))
    rows = [{'step': step - 25 * (30 - i), 'stage': 2, 'total': 0.5 - 0.005 * i, 'img_s': 11.0 + 0.01 * i,
             'elapsed_h': 6.0, 'eta_h': 70.0, 'budget_left_h': 34.0, 'time': 't'} for i in range(30)]
    for r in rows[:world_rows]:
        r.pop('eta_h')
        r['img_s'] = 22.0
    (run / 'logs' / 'metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (run / 'logs' / 'validation.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in vals))
    (run / 'checkpoints' / 'latest.json').write_text(json.dumps({'step': step - 100, 'stage': 2,
                                                                 'saved': '2026-11-13 10:00:00', 'budget_hours': 40}))
    (run / 'logs' / 'current.log').write_text('[t] step 1\n[t] warning: at 11 img/s the remaining steps need more\n')
    return run


def snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob('*')}


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / 'vo_max'
        runs = self.home / 'runs'
        runs.mkdir(parents=True)
        self.nvsmi = Path(self.tmp.name) / 'nvsmi.csv'
        self.nvsmi.write_text(NVSMI)
        os.environ['_MAX_TEST_NVSMI'] = str(self.nvsmi)
        os.environ['MAX_HOME'] = str(self.home)
        make_run(runs, 'query_teacher', 0, 25400, [val(19644, 2, 0.2629, 0.1269, 0.1732, 0.4887)], world_rows=20)
        make_run(runs, 'query_teacher_v2', 1, 4100, [])
        self.P = cli.Paths()

    def tearDown(self):
        os.environ.pop('_MAX_TEST_NVSMI', None)
        os.environ.pop('MAX_HOME', None)
        self.tmp.cleanup()

    def model(self, names=('query_teacher', 'query_teacher_v2')):
        return D.collect(self.P, list(names), D.JsonlCache(), D.System())

    def text(self, width=180, names=('query_teacher', 'query_teacher_v2'), unicode=True):
        return D.plain(D.render(self.model(names), width, 1000, unicode))

    def test_every_line_has_the_terminal_width(self):
        m = self.model()
        for w in (40, 80, 101, 140, 220):
            for line in D.render(m, w, 1000):
                self.assertEqual(sum(len(t) for t, _ in line), max(40, w))

    def test_side_by_side_when_wide_and_stacked_when_narrow(self):
        wide = self.text(180).splitlines()
        self.assertTrue(any('query_teacher ' in ln and 'query_teacher_v2' in ln for ln in wide))
        narrow = self.text(90).splitlines()
        self.assertFalse(any('query_teacher ' in ln and 'query_teacher_v2' in ln for ln in narrow))

    def test_panel_contents_and_dashes_without_validation(self):
        out = self.text()
        for needle in ('RUNNING', 'physical 0', 'physical 1', 'verified', 'stage 2: backbone frozen', '25,400 / 133,596',
                       '0.2629', '0.1269', '0.1732', '0.4887', 'remaining (estimate)', 'no validation yet',
                       'latest.pt step 25,300', 'warning: at 11 img/s'):
            self.assertIn(needle, out)
        v2 = [ln for ln in self.text(90).splitlines() if 'NYU' in ln][-1]
        self.assertIn('-', v2)
        self.assertNotIn('0.1269', v2)

    def test_comparison_waits_for_both_and_flags_unequal_progress(self):
        self.assertIn('comparison appears once both runs have validated', self.text())
        with open(self.home / 'runs' / 'query_teacher_v2' / 'logs' / 'validation.jsonl', 'a') as f:
            f.write(json.dumps(val(4000, 2, 0.30, 0.15, 0.19, 0.52)) + '\n')
        out = self.text()
        self.assertIn('better now: query_teacher is lower by 0.0371', out)
        self.assertIn('not like-for-like: different steps (19,644 vs 4,000)', out)
        self.assertIn('img/s combined', out)
        self.assertIn('on 2-GPU DDP (query_teacher', out)

    def test_single_run_and_missing_run(self):
        out = self.text(names=('query_teacher',))
        self.assertIn('query_teacher', out)
        self.assertNotIn('Comparison', out)
        out = self.text(names=('query_teacher', 'not_there'))
        self.assertIn('no run directory yet', out)

    def test_system_section(self):
        out = self.text()
        self.assertIn('GPU 0', out)
        self.assertIn('util  96%', out)
        self.assertIn('20.0/24.0 GiB', out)
        self.assertIn('<- query_teacher', out)
        self.assertIn('<- query_teacher_v2', out)

    def test_ascii_mode_and_small_terminal(self):
        out = self.text(unicode=False)
        self.assertTrue(all(ord(c) < 128 for c in out.replace('°', '')))
        short = D.render(self.model(), 120, 12)
        self.assertEqual(len(short), 12)
        self.assertIn('enlarge', D.plain(short))

    def test_states(self):
        self.assertEqual(D.classify(True, {}, {'state': 'validating'}, True, False), 'VALIDATING')
        self.assertEqual(D.classify(True, {}, {'state': 'training'}, True, True), 'STOPPING')
        self.assertEqual(D.classify(False, {'state': 'running'}, {'state': 'training'}, True, False), 'FAILED')
        self.assertEqual(D.classify(False, {'state': 'stopped'}, {}, True, False), 'STOPPED')
        self.assertEqual(D.classify(False, {}, {'state': 'finished'}, True, False), 'FINISHED')
        self.assertEqual(D.classify(False, {}, {}, False, False), 'NOT STARTED')
        dead = self.home / 'runs' / 'dead'
        make_run(self.home / 'runs', 'dead', 0, 10, [], alive=False)
        self.assertEqual(D.read_run(self.P, 'dead', D.JsonlCache())['state'], 'FAILED')
        self.assertTrue(dead.exists())

    def test_watch_once_is_read_only(self):
        before = snapshot(self.home)
        env = {**os.environ, 'PYTHONPATH': str(REPO)}
        r = subprocess.run([sys.executable, '-m', 'depthModelMax.v2.cli', 'watch', '--once'], capture_output=True,
                           text=True, env=env, cwd=str(REPO), timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('query_teacher_v2', r.stdout)
        self.assertEqual(snapshot(self.home), before)            # nothing written, no lock files created



class ExperimentModeTests(unittest.TestCase):
    """./monitor.sh: three architecture experiments, the queue, and the historical baseline."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / 'vo_max'
        runs = self.home / 'runs'
        runs.mkdir(parents=True)
        self.nvsmi = Path(self.tmp.name) / 'nvsmi.csv'
        self.nvsmi.write_text(NVSMI)
        os.environ['_MAX_TEST_NVSMI'] = str(self.nvsmi)
        os.environ['MAX_HOME'] = str(self.home)
        ray = val(3000, 2, 0.21, 0.12, 0.17, 0.40)
        ray['score_metric'] = 'geomean'
        ray['nyu']['fit_abs_rel'] = 0.131
        ray['nyu']['focal_sensitivity'] = 0.83
        spa = val(3000, 2, 0.22, 0.125, 0.18, 0.42)
        spa['score_metric'] = 'geomean'
        make_run(runs, 'ray_query', 0, 3200, [ray])
        make_run(runs, 'spatial_query', 1, 3150, [spa])
        make_run(runs, 'query_teacher', 0, 25296, [val(19644, 2, 0.2629, 0.1269, 0.1732, 0.4887)], alive=False)
        q = runs / '_experiments'
        q.mkdir()
        (q / 'state.json').write_text(json.dumps({
            'plan': {'stage2_steps': 4000, 'stage3_steps': 30000, 'estimated_hours': 35.2, 'cap_hours': 47.5},
            'waiting': {'geospatial_query': 'queued: waits for the first free GPU'},
            'events': [{'time': '2026-11-14 10:00:00', 'text': 'ray_query: started on physical GPU 0'}]}))
        (q / 'supervisor.json').write_text(json.dumps({'pid': os.getpid(), 'heartbeat': '2026-11-14 10:00:00'}))
        self.P = cli.Paths()

    def tearDown(self):
        os.environ.pop('_MAX_TEST_NVSMI', None)
        os.environ.pop('MAX_HOME', None)
        self.tmp.cleanup()

    def frame(self, width=180):
        m = D.collect(self.P, [], D.JsonlCache(), D.System(), experiments=True)
        return m, D.plain(D.render(m, width, 1000))

    def test_queued_run_is_not_shown_as_running(self):
        m, out = self.frame()
        self.assertEqual([r['name'] for r in m['runs']], ['ray_query', 'spatial_query', 'geospatial_query'])
        geo = m['runs'][2]
        self.assertEqual(geo['state'], 'QUEUED')
        self.assertIn('QUEUED', out)
        self.assertIn('queued: waits for the first free GPU', out)
        self.assertIn('next geospatial_query (on the first GPU that frees up)', out)
        self.assertIn('supervisor running', out)
        self.assertIn('4,000 + 30,000 optimizer steps', out)

    def test_three_panels_side_by_side_with_features(self):
        _, out = self.frame(180)
        header = [ln for ln in out.splitlines() if 'RayQuery' in ln][0]
        self.assertIn('SpatialQuery', header)
        self.assertIn('GeoSpatialQuery', header)
        self.assertIn('camera-ray features', out)
        nyu = [ln for ln in out.splitlines() if 'NYU' in ln and 'RayQuery' not in ln][0]
        self.assertIn('0.1200   0.860   0.1310', nyu)                  # refined AbsRel, d1, curve-fit AbsRel
        self.assertIn('curve-fit AbsRel before the RGB refiner', out)
        self.assertIn('focal sensitivity 0.83', out)
        _, narrow = self.frame(100)
        self.assertFalse(any('RayQuery' in ln and 'GeoSpatialQuery' in ln for ln in narrow.splitlines()))

    def test_comparison_recomputes_a_common_metric_and_lists_the_baseline(self):
        _, out = self.frame()
        self.assertIn('recomputed because the runs select on different metrics', out)
        self.assertIn('(historical baseline)', out)
        self.assertIn('better now: ray_query', out)
        line = [ln for ln in out.splitlines() if ln.strip().startswith('query_teacher ')][0]
        self.assertIn('0.2206', line)                                  # geometric mean of 0.1269, 0.1732, 0.4887

    def test_monitor_once_is_read_only(self):
        before = snapshot(self.home)
        r = subprocess.run(['bash', str(REPO / 'depthModelMax' / 'v2' / 'monitor.sh'), '--once'], capture_output=True,
                           text=True, env={**os.environ, 'MAX_VENV': str(self.home / 'none')}, cwd='/', timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('GeoSpatialQuery', r.stdout)
        self.assertEqual(snapshot(self.home), before)


if __name__ == '__main__':
    unittest.main()
