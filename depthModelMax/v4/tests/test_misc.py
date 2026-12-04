"""common / worker / export / train helpers / bench ranking that need neither GPU nor data."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v4 import bench, common, export, worker
from depthModelMax.v4 import train as T
from depthModelMax.v4.tests._common import TempHome

V4 = Path(common.__file__).resolve().parent


class Common(unittest.TestCase):
    def test_paths_layout(self):
        with TempHome() as h:
            P = common.Paths()
            self.assertEqual(P.state, h / 'runs' / '_v4')
            self.assertEqual(P.report, h / 'runs' / '_v4' / 'report.md')
            self.assertEqual(P.job('train_A2'), P.state / 'jobs' / 'train_A2')
            self.assertEqual(P.gpu_lock(1).name, 'gpu1.lock')
            self.assertEqual(common.Paths(h / 'other').state, h / 'other' / '_v4')

    def test_exception_classification(self):
        self.assertEqual(common.classify_exception(RuntimeError('CUDA out of memory. Tried to allocate')), common.EXIT_OOM)
        self.assertEqual(common.classify_exception(common.DataIntegrityError('leak')), common.EXIT_DATA)
        self.assertEqual(common.classify_exception(common.NonFiniteError('nan')), common.EXIT_NONFINITE)
        self.assertEqual(common.classify_exception(ValueError('x')), common.EXIT_FAILED)

    def test_exit_code_sets(self):
        self.assertTrue(common.EXIT_OOM in common.RETRYABLE and common.EXIT_DATA in common.NEVER_RETRY)
        self.assertFalse(common.RETRYABLE & common.NEVER_RETRY)

    def test_json_hash_is_order_independent(self):
        self.assertEqual(common.json_hash({'a': 1, 'b': [1, 2]}), common.json_hash({'b': [1, 2], 'a': 1}))
        self.assertNotEqual(common.json_hash({'a': 1}), common.json_hash({'a': 2}))

    def test_atomic_json_and_events(self):
        with TempHome():
            P = common.Paths()
            common.write_json(P.state / 'x.json', {'a': 1})
            self.assertEqual(common.read_json(P.state / 'x.json'), {'a': 1})
            self.assertEqual([p.name for p in P.state.iterdir() if '.tmp' in p.name], [])
            common.event(P, 'k', 'hello', extra=1)
            self.assertEqual(json.loads(P.events.read_text().splitlines()[0])['text'], 'hello')

    def test_git_identity_shape(self):
        g = common.git_identity()
        self.assertIn('commit', g)
        self.assertIn('v4_dirty', g)

    def test_sha256(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'abc')
            f.flush()
            self.assertEqual(common.sha256_file(Path(f.name)), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')


class Worker(unittest.TestCase):
    def test_bad_usage(self):
        self.assertEqual(worker.main([]), common.EXIT_BAD_USAGE)

    def test_every_kind_has_a_runner(self):
        self.assertEqual(set(worker.KINDS), {'bench', 'eval', 'teacher', 'test', 'export'})

    def test_compact_eval_drops_per_image_rows(self):
        ev = {'score': 0.2, 'abs_rel_by_domain': {'nyu': 0.1}, 'protocol': 'common', 'camera': 'unknown', 'seconds': 3,
              'sets': {'nyu': {'status': 'ok', 'abs_rel': 0.1, 'per_image': [{'id': 1}], 'images': 5, 'secret_extra': 1}}}
        c = worker.compact_eval(ev)
        self.assertNotIn('per_image', c['sets']['nyu'])
        self.assertNotIn('secret_extra', c['sets']['nyu'])
        self.assertEqual(c['sets']['nyu']['abs_rel'], 0.1)

    def test_failure_writes_classified_result(self):
        with TempHome() as h:
            jd = h / 'job'
            jd.mkdir()
            spec = jd / 'job.json'
            spec.write_text(json.dumps({'job': {'kind': 'test', 'id': 'test:x', 'spec': {'tag': 'x', 'selection_digest': 'd'}}, 'candidates': {}}))
            old = os.environ.get('MAX_HOME')
            try:
                code = worker.main([str(spec)])
            finally:
                if old is not None:
                    os.environ['MAX_HOME'] = old
            self.assertNotEqual(code, 0)
            self.assertTrue((jd / 'failure.json').exists())


class Export(unittest.TestCase):
    def test_inference_template_is_valid_python_without_repo_imports(self):
        tree = ast.parse(export.INFERENCE_PY)
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(any('depthModelMax' in (m or '') for m in mods))
        self.assertIn('estimators', mods)
        ast.parse(export.EXAMPLE_PY)

    def test_inference_template_never_loads_a_teacher(self):
        self.assertIn('teacher_loaded', export.INFERENCE_PY)
        self.assertNotIn('moge.model.v3 import', export.INFERENCE_PY)

    def test_shipped_modules_have_no_other_v4_imports(self):
        for name in ('estimators.py', 'gpsd.py'):
            tree = ast.parse((V4 / name).read_text())
            rel = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level > 0]
            self.assertTrue(all(n.module == 'estimators' for n in rel), (name, [n.module for n in rel]))

    def test_estimators_module_is_fully_standalone(self):
        tree = ast.parse((V4 / 'estimators.py').read_text())
        self.assertFalse([n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level > 0])


class TrainHelpers(unittest.TestCase):
    def test_args(self):
        a = T.parse_args(['--config', 'c.json', '--run-dir', 'r', '--smoke', '5', '--micro-batch', '2'])
        self.assertEqual((a.smoke, a.micro_batch, a.grad_checkpointing), (5, 2, False))

    def test_stopper_signals(self):
        with tempfile.TemporaryDirectory() as t:
            s = T.Stopper(Path(t))
            self.assertFalse(s())
            (Path(t) / 'STOP_REJECT').write_text('x')
            self.assertTrue(s.reject_requested() and s())
            (Path(t) / 'STOP_REJECT').unlink()
            self.assertFalse(s())
            s._h()
            self.assertTrue(s.term and s())

    def test_atomic_save_replaces_and_keeps_previous(self):
        import torch
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'ckpt' / 'latest.pt'
            T.atomic_save({'step': 1}, p, keep_prev=True)
            T.atomic_save({'step': 2}, p, keep_prev=True)
            self.assertEqual(torch.load(p)['step'], 2)
            self.assertEqual(torch.load(p.with_name('latest.pt.prev'))['step'], 1)
            self.assertEqual([x.name for x in p.parent.iterdir() if '.tmp-' in x.name], [])

    def test_trainer_help_runs_without_gpu_or_data(self):
        out = subprocess.run([sys.executable, '-m', 'depthModelMax.v4.train', '--help'], capture_output=True, text=True, cwd=str(V4.parents[1]), timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-300:])


class ParentLoading(unittest.TestCase):
    """Checkpoint metadata / compatibility: a parent may lack the new heads, never anything else."""

    def student(self):
        import torch.nn as nn
        m = nn.Module()
        m.base = nn.Linear(2, 2)
        m.heads = nn.Linear(2, 1)
        return m

    def save(self, tmp, state, **meta):
        import torch
        p = Path(tmp) / 'best.pt'
        torch.save({'model': state, 'config_digest': 'abc', **meta}, p)
        p.with_name(p.name + '.sha256').write_text(common.sha256_file(p) + '\n')
        return p

    def test_parent_without_new_heads_loads_and_reports(self):
        import torch
        with tempfile.TemporaryDirectory() as t:
            src = self.student()
            path = self.save(t, {k: v for k, v in src.state_dict().items() if k.startswith('base.')})
            dst = self.student()
            info = T.load_parent(dst, path)
            self.assertEqual(info['new_heads_initialised'], 2)
            self.assertEqual(info['parent_config_digest'], 'abc')
            self.assertEqual(len(info['sha256']), 64)
            self.assertTrue(torch.equal(dst.base.weight, src.base.weight))

    def test_foreign_keys_refused(self):
        with tempfile.TemporaryDirectory() as t:
            st = self.student().state_dict()
            st['mystery.weight'] = st['base.weight'].clone()
            with self.assertRaises(common.DataIntegrityError):
                T.load_parent(self.student(), self.save(t, st))

    def test_missing_base_weights_refused(self):
        with tempfile.TemporaryDirectory() as t:
            st = {k: v for k, v in self.student().state_dict().items() if k.startswith('heads.')}
            with self.assertRaises(common.DataIntegrityError):
                T.load_parent(self.student(), self.save(t, st))


class ReviewRegressions(unittest.TestCase):
    def test_gpu_busy_has_its_own_exit_code(self):
        from depthModelMax.v4 import gpu
        self.assertEqual(common.classify_exception(gpu.GpuBusy('x')), common.EXIT_GPU_BUSY)

    def test_selection_sets_must_cover_all_domains(self):
        import types
        sets = [types.SimpleNamespace(score_key=k) for k in ('nyu', 'diode_indoor')]
        with self.assertRaises(common.DataIntegrityError):
            worker.selection_sets(sets)

    def test_common_protocol_scales_the_short_side(self):
        import numpy as np
        import torch
        from depthModelMax.v4 import evaluation as E
        img, K = E.feed_image(np.zeros((200, 100, 3), np.uint8), 'common', (50.0, 50.0, 50.0, 100.0), torch.device('cpu'), short=50)   # portrait
        self.assertEqual(tuple(img.shape[-2:]), (100, 50))
        self.assertAlmostEqual(K[0], 25.0)

    def test_unverifiable_nyu_guard_is_an_error(self):
        from depthModelMax.v4 import datasets as D
        m = {'train': {'nyu': {'dataset': 'nyu', 'official': False, 'scenes': [], 'sources': []}}, 'dev': {}, 'test': {}, 'exact_duplicates': {}, 'nyu_guard_verified': False}
        self.assertTrue(any('guard band could not be verified' in e for e in D.check_leakage(m)))

    def test_stale_kill_timer_cleared_on_respawn(self):
        from depthModelMax.v4.tests.test_scheduler import World
        with TempHome():
            w = World(common.Paths())
            w.tick()
            jid = next(j['id'] for j in w.state['jobs'].values() if j['state'] == 'running')
            g = w.state['jobs'][jid]['gpu']
            w.state['jobs'][jid].update(state='queued', gpu=None, kill_ts=1.0)
            w.state['gpus'][str(g)]['job'] = None
            w.tick()
            self.assertNotIn('kill_ts', w.state['jobs'][jid])

    def test_teacher_guard_rejects_dev_rows(self):
        import types
        from depthModelMax.v4 import teacher as TT
        with self.assertRaises(common.DataIntegrityError):
            TT.assert_training_rows(types.SimpleNamespace(meta={}, path='p', name='diode'), [1, 2], dev_rows=[2])


class Ranking(unittest.TestCase):
    def results(self):
        return {'a': {'evals': {'common/unknown': {'score': 0.2}, 'common/known': {'score': 0.19}}}, 'b': {'evals': {'common/unknown': {'score': 0.15}}},
                'c': {'evals': {'common/known': {'score': 0.1}}}, 'd': {'excluded': 'no import'}, 'e': {'evals': {'common/unknown': {'score': float('inf')}}}}

    def test_rank_is_per_protocol_and_leaves_out_missing(self):
        r = self.results()
        self.assertEqual(bench.rank(r, 'common', 'unknown'), [('b', 0.15), ('a', 0.2)])
        self.assertEqual(bench.rank(r, 'common', 'known'), [('c', 0.1), ('a', 0.19)])

    def test_strongest_eligible_is_the_best_unknown_camera_model(self):
        self.assertEqual(bench.strongest_eligible(self.results()), 'b')       # 'c' scores better but needs intrinsics: not eligible as default
        self.assertIsNone(bench.strongest_eligible({'d': {'excluded': 'x'}}))

    def test_eval_matrix_respects_camera_requirements(self):
        from depthModelMax.v4 import registry
        self.assertEqual(set(bench.eval_matrix(registry.get('da3_metric_large'))), {('common', 'known'), ('native', 'known')})
        self.assertEqual(len(bench.eval_matrix(registry.get('moge3_vitl'))), 4)

    def test_sanity(self):
        import torch
        from depthModelMax.v4.estimators import Prediction
        good = Prediction(torch.full((8, 8), 3.0), torch.ones(8, 8, dtype=torch.bool), None, {})
        self.assertEqual(bench.sanity(good), [])
        mm = Prediction(torch.full((8, 8), 3000.0), torch.ones(8, 8, dtype=torch.bool), None, {})
        self.assertTrue(any('implausible' in e for e in bench.sanity(mm)))
        bad = Prediction(torch.full((8, 8), float('nan')), torch.ones(8, 8, dtype=torch.bool), None, {})
        self.assertTrue(any('non-finite' in e for e in bench.sanity(bad)))
        empty = Prediction(torch.full((8, 8), 3.0), torch.zeros(8, 8, dtype=torch.bool), None, {})
        self.assertTrue(any('valid' in e for e in bench.sanity(empty)))


class HeldOutLock(unittest.TestCase):
    """The held-out evaluation refuses to run without a frozen selection, with a different one, or twice for one model."""

    def run_test(self, P, digest, tag='A5'):
        return worker.run_test(P, {'spec': {'tag': tag, 'selection_digest': digest}}, P.state, None, {'candidates': {}})

    def test_locked_without_selection(self):
        with TempHome():
            with self.assertRaises(common.DataIntegrityError):
                self.run_test(common.Paths(), 'abc')

    def test_locked_on_digest_mismatch(self):
        with TempHome():
            P = common.Paths()
            common.write_json(P.state / 'selection.json', {'selection': {'digest': 'real'}})
            with self.assertRaises(common.DataIntegrityError) as cm:
                self.run_test(P, 'forged')
            self.assertIn('locked', str(cm.exception))

    def test_one_shot_per_model(self):
        with TempHome():
            P = common.Paths()
            common.write_json(P.state / 'selection.json', {'selection': {'digest': 'real'}})
            common.write_json(P.state / 'test_done' / 'A5.json', {'tag': 'A5'})
            with self.assertRaises(common.DataIntegrityError) as cm:
                self.run_test(P, 'real')
            self.assertIn('already evaluated', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
