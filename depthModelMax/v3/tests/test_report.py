"""The consolidated diagnostic report (_v3/report.md). Pure Python (fake state, logs and checkpoints metadata in a
temporary $MAX_HOME); runs anywhere including the MacBook.

    python -m unittest depthModelMax.v3.tests.test_report -v
"""

from __future__ import annotations

import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from depthModelMax.v3 import procs as Pr
from depthModelMax.v3 import report as R
from depthModelMax.v3.tests._common import TempHome
from depthModelMax.v3.tests.test_monitor import fake_experiment, val_row

TRACEBACK = '''[2026-11-15 10:00:00] info: step 100
Traceback (most recent call last):
  File "/x/train.py", line 10, in main
    micro()
  File "/x/model.py", line 22, in forward
    raise ValueError("bad shape")
ValueError: bad shape
[2026-11-15 10:00:01] info: exiting
'''
UNIT_FAIL = '''E.s
======================================================================
ERROR: test_a (mod.Cls)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "t.py", line 3, in test_a
    1/0
ZeroDivisionError: division by zero

======================================================================
FAIL: test_b (mod.Cls)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "t.py", line 9, in test_b
    self.assertEqual(1, 2)
AssertionError: 1 != 2

----------------------------------------------------------------------
Ran 3 tests in 0.5s

FAILED (failures=1, errors=1, skipped=1)
'''


def rich_experiment(P: Pr.Paths) -> dict:
    """fake_experiment + preflight artefacts, run configs, GPU samples, an official evaluation and a V2 baseline."""
    st = fake_experiment(P)
    pre = P.state / 'preflight-20261115-100000'
    pre.mkdir(parents=True)
    st['preflight_dir'] = str(pre)
    (pre / 'probe.log').write_text('PROBE ' + json.dumps({
        'python': '/venv/bin/python', 'torch': '2.9.1+cu128', 'cuda': '12.8', 'available': True, 'count': 2,
        'devices': [{'index': 0, 'name': 'RTX 3090', 'uuid': 'aaa', 'total_gib': 23.6, 'cc': '8.6'}], 'bf16': True,
        'timm': '1.0', 'dinov2_params': 304_000_000, 'dinov2_ok': True}) + '\n')
    Pr.write_json(pre / 'data_audit.json', {
        'root': '/data', 'issues': ['diode: 1 scene names appear in both train and val_indoor (e.g. [\'s1\']); check for leakage'],
        'notes': ['NYU has 795 frames'], 'validation': {'nyu': 40},
        'caches': {'nyu/train': {'ready': True, 'count': 795, 'hw': [384, 512], 'domain': 'indoor', 'depth_units': 'metres',
                                 'range_m': [0.001, 10.0], 'official_eval': False, 'intrinsics_at_cache': [415.0, 415.0, 255.5, 191.5],
                                 'intrinsics_quality': 'calibrated', 'mean_valid_fraction': 0.93,
                                 'sampled_depth_m': {'p1': 0.8, 'median': 2.4, 'p99': 8.0, 'max': 9.9}},
                   'hypersim/train': {'ready': False, 'why': 'missing COMPLETE marker'}},
        'training_splits': {'nyu': {'train': 700, 'train_by_domain': {'indoor': 700}, 'val': {'nyu': 40}, 'val_source': 'holdout',
                                    'guard_band': {'guard': 5, 'removed': 60}},
                            'diode': {'train': 1000, 'train_by_domain': {'indoor': 400, 'outdoor': 600}, 'val': {}, 'val_source': 'holdout'},
                            'hypersim': 'skipped: train split not ready (missing COMPLETE marker)'}})
    (pre / 'unit_tests.log').write_text('--- stderr ---\n' + UNIT_FAIL)
    (pre / 'gpu_tests_gpu0.log').write_text('--- stderr ---\n.....\nRan 5 tests in 9.0s\n\nOK\n')
    Pr.write_json(pre / 'bench_gpu0.json', {'archs': {'direct': {'checks': {'ok': True, 'parameters': {'total': 330_000_000, 'new': 26_000_000, 'backbone': 304_000_000, 'refiner': 100_000}},
                                                                   'selected': {'micro': 8, 'accum': 2, 'grad_ckpt': False, 'img_s': 7.4, 'peak_reserved_gib': 18.0}, 'eval_s_per_image': 0.12}}})
    R.stage(pre, 'platform', 'pass', 'torch 2.9.1', command=['python', '-c', 'PROBE'], log=pre / 'probe.log')
    R.stage(pre, 'unit tests', 'fail', 'unit tests failed (FAILED (failures=1))', command=['python', '-m', 'unittest', 'x'], log=pre / 'unit_tests.log')
    for name in ('v3_direct_depth', 'v3_geometry_former'):
        run = P.run(name)
        arch = 'direct' if 'direct' in name else 'geometry'
        Pr.write_json(run / 'config.json', {
            'code_version': 'v3-sgtt-1', 'arch': arch, 'git_commit': 'abcdef1234567890',
            'model_config': {'arch': arch, 'backbone': 'large', 'pretrained': True, 'width': 256, 'fine_ch': 128, 'context_layers': 2, 'refine_hidden': 32,
                             'refine_max': 0.3, 'convex_upsample': True, 'scale_branch': arch != 'direct', 'surface_branch': arch == 'geometry',
                             'scale_tokens': 8, 'scale_layers': 3, 'surface_tokens': 24, 'surface_layers': 3, 'local_scale': True, 'focal_prior': True},
            'loss_config': {'metric': 1.0}, 'shared': {'lr': 2e-4, 'lr_backbone': 1e-5, 'llrd': 0.85, 'weight_decay': 0.01, 'warmup': 300, 'clip': 1.0,
                                                       'ema': 0.999, 'global_batch': 16, 'crop': [336, 448], 'scale_aug': 0.35, 'scale_aug_prob': 0.5,
                                                       'camera_dropout': 0.1, 'nyu_guard': 5, 'select': 'geomean', 'lr_floor': 0.02, 'stage3_warmup': 1000,
                                                       'stage3_lr_scale': 0.5, 'unfreeze': [[0.0, 8]]},
            'plan': {'total_steps': 16800}, 'parameters': {'total': 330_000_000, 'trainable': 330_000_000, 'new': 26_000_000, 'backbone': 304_000_000},
            'zoom_mode': 'camera', 'data': {'weights': {'nyu': 1, 'diode': 1.5, 'hypersim': 1}, 'splits': {
                'nyu': {'train': 700, 'train_by_domain': {'indoor': 700}, 'val': {'nyu': 40}},
                'diode': {'train': 1000, 'train_by_domain': {'indoor': 400, 'outdoor': 600}, 'val': {}},
                'hypersim': 'skipped: train split not ready'}},
            'args': {'expected_img_s': 7.5}})
        with open(run / 'logs' / 'metrics.jsonl', 'w') as fh:
            for i in range(30):
                fh.write(json.dumps({'step': 25 * (i + 1), 'total': 1.0 - 0.01 * i, 'metric': 0.4 - 0.005 * i, 'coarse': 0.45 - 0.005 * i, 'edge': 0.6, 'local': 0.0,
                                     'diag_abs_rel': 0.2, 'grad_norm': 0.5 + 0.05 * i, 'img_s': 7.5, 'step_s': 2.1, 'peak_gib': 15.0, 'reserved_gib': 17.2,
                                     'gpu': {'temp': 84.0, 'util': 98.0, 'power_w': 330, 'sm_mhz': 1700, 'thermal_throttle': i == 3}}) + '\n')
        (run / 'logs' / 'train-20261115-100000.log').write_text(TRACEBACK + ('step 1 loss 0.5\n' * 50))
    ev = {'checkpoint': str(P.run('v3_direct_depth') / 'checkpoints' / 'best_infer.pt'), 'splits': {
        'nyu/test': {'images': 654, 'metric_native': {'abs_rel': 0.1006, 'rmse': 0.4, 'd1': 0.9}, 'metric_zoedepth': {'abs_rel': 0.1, 'd1': 0.9},
                     'scale_aligned_DIAGNOSTIC_ONLY': {'abs_rel': 0.08}, 'boundary': {'edge_abs_rel': 0.2, 'edge_f1': 0.4},
                     'scale_bias': 0.01, 'scale_spread': 0.05, 'latency_ms_median': 120.0, 'peak_inference_gib': 2.0},
        'diode/val_outdoor': {'images': 446, 'metric_native': {'abs_rel': 0.4302, 'rmse': 7.0, 'd1': 0.4}, 'latency_ms_median': 121.0}}}
    Pr.write_json(P.run('v3_direct_depth') / 'eval' / 'official_eval.json', ev)
    (P.run('v3_direct_depth') / 'checkpoints' / 'best_infer.pt').write_bytes(b'x' * 1024)
    v2 = P.run('ray_query') / 'logs'
    v2.mkdir(parents=True)
    (v2 / 'validation.jsonl').write_text(json.dumps({'step': 5000, 'nyu': {'abs_rel': 0.12, 'd1': 0.86}, 'diode_outdoor': {'abs_rel': 0.5}}) + '\n')
    return st


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.home.__enter__()
        self.P = Pr.Paths()

    def tearDown(self):
        self.home.__exit__()

    def text(self) -> str:
        return (self.P.state / 'report.md').read_text()

    def test_all_sections_labels_and_legacy_content(self):
        st = rich_experiment(self.P)
        path = R.write(self.P, st, 'test', force=True)
        self.assertEqual(path, self.P.state / 'report.md')
        t = self.text()
        for s in ('## A. Overall status', '## B. Environment and preflight', '## C. Dataset audit', '## D. Model architecture', '## E. Training health',
                  '## F. Actual accuracy', '## G. Architecture-specific diagnostics', '## H. Comparisons and conclusions', '## I. Failure investigation',
                  '[measured]', '[calculated]', '[unavailable]', '[hypothesis]', 'Matched optimizer steps', 'Matched wall-clock', 'NOT step-matched',
                  'Historical V2 results', 'NOT the same protocol', 'ray_query', 'Official held-out', 'NOT a leaderboard result', 'NOT a benchmark result',
                  'Top three measured bottlenecks', 'Hypotheses', 'Specific next experiments'):
            self.assertIn(s, t, s)
        self.assertNotIn('(section failed to render)', t)
        self.assertEqual(len(list(self.P.state.glob('report.md.tmp*'))), 0)
        rep = Pr.read_json(self.P.state / 'report.json')
        self.assertEqual(rep['common_steps'], [1050, 2100])
        self.assertAlmostEqual(rep['v2']['ray_query']['score'], (0.12 * 0.5) ** 0.5)

    def test_values_are_reported_without_invention(self):
        t = (R.write(self.P, rich_experiment(self.P), 'test', force=True), self.text())[1]
        self.assertIn('0.1006', t)                      # official NYU AbsRel
        self.assertIn('0.4302', t)
        self.assertIn('GPU 0', t)
        self.assertIn('abcdef123456', t)                # run commit
        self.assertIn('hypersim', t)
        self.assertIn('skipped', t.lower())             # silently-skipped dataset is surfaced
        self.assertIn('Datasets requested but NOT used', t)
        self.assertIn('1 scene names appear in both', t)
        self.assertIn('FAILED', t.upper())
        self.assertIn('AssertionError: 1 != 2', t)      # failing assertion shown in full
        self.assertIn('ZeroDivisionError', t)
        self.assertIn('| unit tests (CPU) | 3 | 0 | 2 | 1 |', t)
        self.assertIn('| CUDA tests (gpu0) | 5 | 5 | 0 | 0 |', t)
        self.assertIn('**Verdict: FAIL**', t)
        self.assertIn('Per-component gradient norms: [unavailable]', t)
        self.assertIn('clipping frequency [unavailable]', t)
        self.assertIn('thermal', t.lower())

    def test_traceback_extraction_is_complete(self):
        tbs = R.extract_tracebacks(TRACEBACK)
        self.assertEqual(len(tbs), 1)
        self.assertIn('File "/x/model.py", line 22', tbs[0])
        self.assertTrue(tbs[0].rstrip().endswith('ValueError: bad shape'))
        chained = 'Traceback (most recent call last):\n  File "a", line 1\n    x\nKeyError: 1\n\nDuring handling of the above exception, another exception occurred:\n\n' \
                  'Traceback (most recent call last):\n  File "b", line 2\n    y\nRuntimeError: boom\n'
        t = R.extract_tracebacks(chained)[0]
        self.assertIn('KeyError: 1', t)
        self.assertIn('RuntimeError: boom', t)

    def test_log_excerpts_are_capped_and_collapsed(self):
        lines = [f'step {i} loss 0.5 lr 0.001' for i in range(1000)] + ['ERROR final']
        out = R.squash(lines)
        self.assertLessEqual(len(out), R.MAX_LOG_LINES + 1)
        self.assertIn('ERROR final', out[-1])
        self.assertTrue(any('(x1000' in ln for ln in R.squash(lines[:1000])))

    def test_unittest_parsing(self):
        u = R.parse_unittest(UNIT_FAIL)
        self.assertEqual((u['ran'], u['failures'], u['errors'], u['skipped'], u['ok']), (3, 1, 1, 1, False))
        self.assertEqual(len(u['failing']), 2)

    def test_preflight_failure_still_creates_a_useful_report(self):
        pre = self.P.state / 'preflight-20261116-090000'
        pre.mkdir(parents=True)
        log = pre / 'probe.log'
        log.write_text('Traceback (most recent call last):\n  File "<string>", line 1\nImportError: no torch\n')
        R.stage(pre, 'platform', 'fail', 'PyTorch probe failed', command=['/venv/bin/python', '-c', 'PROBE'], log=log)
        R.record_failure(self.P.state, 'preflight: platform', 'PyTorch probe failed in /venv', command=['/venv/bin/python', '-c', 'PROBE'], log=log)
        R.write(self.P, None, 'preflight failure', force=True)
        t = self.text()
        self.assertIn('PREFLIGHT FAILED', t)
        self.assertIn('ImportError: no torch', t)
        self.assertIn('/venv/bin/python -c PROBE', t)
        self.assertIn('[hypothesis]', t)
        self.assertIn('./scripts/train_v3.sh', t)
        self.assertIn('nothing needs cleaning up', t)
        self.assertNotIn('(section failed to render)', t)

    def test_empty_home_does_not_crash(self):
        R.write(self.P, None, 'empty', force=True)
        self.assertIn('NO EXPERIMENT', self.text())

    def test_write_is_atomic(self):
        st = rich_experiment(self.P)
        R.write(self.P, st, 'first', force=True)
        before = self.text()
        with mock.patch('os.replace', side_effect=OSError('disk full')):
            self.assertIsNone(R.write(self.P, st, 'second', force=True))
        self.assertEqual(self.text(), before)                      # the previous complete report survives
        self.assertEqual(len(list(self.P.state.glob('report.md.tmp*'))), 0)
        with mock.patch.object(R, 'render', side_effect=RuntimeError('boom')):
            self.assertIsNone(R.write(self.P, st, 'third', force=True))
        self.assertEqual(self.text(), before)

    def test_a_broken_section_does_not_hide_the_others(self):
        st = rich_experiment(self.P)
        with mock.patch.object(R, 'sec_diag', side_effect=KeyError('x')):
            with mock.patch.object(R, 'SECTIONS', tuple((k, (R.sec_diag if k == 'G' else fn)) for k, fn in R.SECTIONS)):
                t = R.render(R.collect(self.P, st, 'test'))
        self.assertIn('(section failed to render)', t)
        self.assertIn('KeyError', t)
        self.assertIn('## H. Comparisons and conclusions', t)

    def test_min_interval_throttles_and_lock_serialises(self):
        st = rich_experiment(self.P)
        R.write(self.P, st, 'first', force=True)
        self.assertIsNone(R.write(self.P, st, 'periodic', min_interval=3600))
        lock = Pr.FileLock(self.P.state / 'report.lock')
        self.assertTrue(lock.acquire())
        try:
            self.assertIsNone(R.write(self.P, st, 'concurrent', force=True))
        finally:
            lock.release()

    def _versioned(self):
        """collect() stamps the 'data version' it saw; render() prints it: shows exactly which view a report was built from."""
        version = self.P.state / 'data_version'
        version.write_text('1')
        real_collect, real_render = R.collect, R.render

        def collect(P, st=None, trigger=''):
            D = real_collect(P, st, trigger)
            D['ver'] = version.read_text()
            return D

        def render(D):
            return real_render(D) + f'\nDATA VERSION {D["ver"]}\n'
        return version, collect, render

    def test_a_request_made_while_another_process_generates_is_not_lost(self):
        st = rich_experiment(self.P)
        version, collect, real_render = self._versioned()
        started, release, calls = threading.Event(), threading.Event(), {'n': 0}

        def render(D):
            calls['n'] += 1
            if calls['n'] == 1:
                started.set()
                release.wait(20)
            return real_render(D)
        with mock.patch.object(R, 'collect', collect), mock.patch.object(R, 'render', render):
            holder = threading.Thread(target=lambda: R.write(self.P, st, 'holder', force=True))
            holder.start()
            self.assertTrue(started.wait(20))                 # the holder has read data version 1 and is mid-generation
            version.write_text('2')                           # new data lands now
            t0 = time.time()
            self.assertIsNone(R.write(self.P, st, 'second writer', force=True))      # busy: returns at once, never waits
            self.assertLess(time.time() - t0, 5)
            release.set()
            holder.join(30)
        self.assertEqual(calls['n'], 2)                       # the holder regenerated for the request it saw
        self.assertIn('DATA VERSION 2', self.text())          # no stale report is left behind

    def test_concurrent_writers_never_leave_an_older_view_than_the_last_event(self):
        st = rich_experiment(self.P)
        version, collect, render = self._versioned()
        counter, lock = {'v': 1}, threading.Lock()

        def worker():
            for _ in range(5):
                with lock:
                    counter['v'] += 1
                    version.write_text(str(counter['v']))     # the event is on disk ...
                R.write(self.P, st, 'event', force=True)      # ... then the report is requested
        with mock.patch.object(R, 'collect', collect), mock.patch.object(R, 'render', render):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            [t.start() for t in threads]
            [t.join(60) for t in threads]
        self.assertEqual(counter['v'], 31)
        self.assertIn('DATA VERSION 31', self.text())         # the final report reflects the last event
        self.assertEqual(len(list(self.P.state.glob('report.md.tmp*'))), 0)
        self.assertTrue(self.text().rstrip().endswith('DATA VERSION 31'))

    def test_trainer_side_refresh_never_blocks_or_raises(self):
        gate, calls = threading.Event(), []

        def slow_write(P, st, trigger, min_interval, force):
            calls.append((trigger, force))
            gate.wait(20)
            raise RuntimeError('diagnostics failure')           # must not propagate anywhere
        R._WORKER.update(thread=None, next=None)
        with mock.patch.object(R, 'write', slow_write):
            t0 = time.time()
            R.refresh(self.P.runs, 'A', force=True)
            R.refresh(self.P.runs, 'B', force=True)
            R.refresh(self.P.runs, 'C', min_interval=600)         # throttled: must not replace the pending forced request
            R.refresh(self.P.runs, 'D', min_interval=600)
            self.assertLess(time.time() - t0, 2)                  # the caller (the training loop) was never blocked
            gate.set()
            th = R._WORKER['thread']
            if th is not None:
                th.join(20)
        self.assertEqual([c[0] for c in calls], ['A', 'B'])
        self.assertIsNone(R._WORKER['thread'])
        with mock.patch.object(R, 'write', side_effect=KeyboardInterrupt()):
            R.refresh(self.P.runs, 'E', wait=True, timeout=5)     # even a hostile failure is contained
        self.assertIsNone(R._WORKER['thread'])

    def test_run_failure_section(self):
        st = rich_experiment(self.P)
        run = self.P.run('v3_geometry_former')
        s = Pr.read_json(run / 'status.json')
        s.update(state='failed', reason='out of memory', step=1200)
        Pr.write_json(run / 'status.json', s)
        st['jobs']['v3_geometry_former'].update(status='gave_up', reason='failed 3 times')
        with open(run / 'logs' / 'events.jsonl', 'a') as fh:
            fh.write(json.dumps({'time': 't', 'kind': 'error', 'text': 'CUDA out of memory at step 1200'}) + '\n')
        (run / 'checkpoints' / 'latest.pt').write_bytes(b'x')
        R.write(self.P, st, 'error', force=True)
        t = self.text()
        self.assertIn('### Run `v3_geometry_former` -- FAILED', t)
        self.assertIn('GPU memory exhausted', t)
        self.assertIn('resume safe', t.lower())
        self.assertIn('checkpoint present: latest.pt', t)
        self.assertIn('bad shape', t)                        # complete traceback from the train log

    def test_ablation_run_is_listed_separately(self):
        st = rich_experiment(self.P)
        run = self.P.run('v3_direct_edgegate')
        (run / 'logs').mkdir(parents=True)
        Pr.write_json(run / 'config.json', {'arch': 'direct', 'tag': 'direct_edgegate', 'model_config': {'arch': 'direct', 'refine_edge_gate': True}})
        Pr.write_json(run / 'status.json', {'state': 'training', 'step': 5})
        R.write(self.P, st, 'test', force=True)
        t = self.text()
        self.assertIn('[direct_edgegate]', t)
        self.assertIn('learned edge-adaptive residual gate ON', t)

    def test_tolerates_missing_odd_and_corrupt_data(self):
        """Historical runs may lack fields, have null metrics, truncated log lines or odd types: still a full report."""
        st = rich_experiment(self.P)
        run = self.P.run('v3_direct_depth')
        with open(run / 'logs' / 'validation.jsonl', 'a') as fh:
            fh.write(json.dumps({'step': 3000, 'score': None, 'splits': {'nyu': {'abs_rel': None, 'aligned_abs_rel': 'x'}, 'diode_outdoor': None},
                                 'generalisation_gap': {'nyu': None}}) + '\n')
            fh.write('{"step": 3100, "splits": {"nyu": {"abs_rel": 0.1\n')                       # truncated line
        with open(run / 'logs' / 'metrics.jsonl', 'a') as fh:
            fh.write(json.dumps({'step': 'oops', 'total': 'nan', 'img_s': None, 'gn': 'bad', 'gpu': 'none'}) + '\n')
        Pr.write_json(run / 'status.json', {'state': 'training', 'step': 'x', 'best': 'weird', 'warnings': 'not-a-list'})
        (run / 'eval' / 'official_eval.json').write_text('{"splits": {"nyu/test": "not available (cache missing)"}}')
        (self.P.state / 'queue.log').write_text('garbage\n' * 5)
        R.write(self.P, st, 'odd', force=True)
        t = self.text()
        self.assertNotIn('(section failed to render)', t)
        self.assertIn('not available (cache missing)', t)

    def test_stage_upsert_and_never_raises(self):
        pre = self.P.state / 'pre'
        pre.mkdir(parents=True)
        R.stage(pre, 'a', 'running')
        R.stage(pre, 'a', 'pass', 'ok')
        rows = json.loads((pre / 'stages.json').read_text())
        self.assertEqual([r['status'] for r in rows], ['pass'])
        R.stage(Path('/nonexistent/x/y'), 'a', 'pass')              # must not raise
        R.record_failure(Path('/nonexistent/x/y'), 'w', 'm')

    def test_cli_regenerates_from_saved_data(self):
        rich_experiment(self.P)
        self.assertEqual(R.main([]), 0)
        self.assertTrue((self.P.state / 'report.md').is_file())
        os.remove(self.P.state / 'report.md')
        self.assertEqual(R.main(['--runs', str(self.P.runs)]), 0)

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

    def test_sampling_shares(self):
        sh = R.sampling_shares({'nyu': 1, 'diode': 1.5, 'hypersim': 1}, {'nyu': {'train_by_domain': {'indoor': 5}}, 'diode': {'train_by_domain': {'indoor': 1, 'outdoor': 2}},
                                                                         'hypersim': 'skipped'})
        self.assertAlmostEqual(sh['nyu']['share'], 1 / 2.5)
        self.assertAlmostEqual(sh['diode']['domains']['outdoor'], 0.3)
        self.assertNotIn('hypersim', sh)


if __name__ == '__main__':
    unittest.main()
