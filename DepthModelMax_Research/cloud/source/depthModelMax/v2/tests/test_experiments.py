"""Experiment registry, comparability, step plan, and queue decisions. Standard library only.

  python3 -m unittest depthModelMax.v2.tests.test_experiments -v
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from depthModelMax.v2 import experiments as X

V2 = Path(__file__).resolve().parents[1]


def ablations() -> dict:
    """losses.ABLATIONS without importing torch (literal dict in the source)."""
    tree = ast.parse((V2 / 'losses.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'ABLATIONS':
            return {ast.literal_eval(k): _call(v) for k, v in zip(node.value.keys, node.value.values)}
    raise AssertionError('ABLATIONS not found')


def _call(node):  # dict(head=..., model=dict(...), loss=dict(...)) -> plain dict
    if isinstance(node, ast.Call):
        return {kw.arg: _call(kw.value) for kw in node.keywords}
    return ast.literal_eval(node)


class RegistryTests(unittest.TestCase):
    def test_three_experiments_differ_only_in_architecture_flags(self):
        ab = ablations()
        a, b, c = (ab[X.by_name(n).ablation] for n in ('ray_query', 'spatial_query', 'geospatial_query'))
        self.assertEqual(a['loss'], b['loss'])
        self.assertEqual(b['loss'], c['loss'])
        self.assertEqual(a['loss'], ab['query']['loss'])               # same losses as the historical query head
        self.assertEqual({a['head'], b['head'], c['head']}, {'query'})
        self.assertEqual(a['model'], {'camera_rays': True})
        self.assertEqual(b['model'], {'spatial_query': True})
        self.assertEqual(c['model'], {'camera_rays': True, 'spatial_query': True})

    def test_shared_settings_and_assignment(self):
        names = [e.name for e in X.enabled()]
        self.assertEqual(names, ['ray_query', 'spatial_query', 'geospatial_query'])
        self.assertEqual([e.gpu for e in X.enabled()], [0, 1, None])
        self.assertIn('query_control', [e.name for e in X.enabled(with_control=True)])
        plan = {'stage2_steps': 4000, 'stage3_steps': 30000}
        args = X.trainer_args(plan)
        for flag in ('--global-batch', '--seed', '--select-metric', '--stage3-steps', '--datasets', '--early-stop-patience'):
            self.assertIn(flag, args)
        self.assertNotIn('--canonical-focal', args)
        self.assertEqual(args[args.index('--scale-aug') + 1], '0')
        self.assertNotIn('--ablation', args)                           # the only per-run difference comes from the registry
        self.assertEqual(len(set(e.name for e in X.EXPERIMENTS)), len(X.EXPERIMENTS))
        self.assertEqual(set(X.LEGACY_RUNS) & set(names), set())

    def test_plan_uses_slowest_architecture_and_ends_on_validation(self):
        timings = {'ray_query': {'2': 1.0, '3': 2.0}, 'spatial_query': {'2': 1.1, '3': 2.4}, 'geospatial_query': {'2': 1.2, '3': 2.5}}
        plan = X.plan_steps(timings, 36)
        self.assertEqual(plan['slowest_step_s'], {'2': 1.2, '3': 2.5})
        for k in ('stage2_steps', 'stage3_steps'):
            self.assertEqual(plan[k] % X.VAL_EVERY, 0)
        self.assertLessEqual(plan['estimated_hours'], 36 * 1.01)
        self.assertGreaterEqual(plan['cap_hours'], plan['estimated_hours'] * X.CAP_FACTOR - 0.1)
        self.assertEqual(plan['images'], (plan['stage2_steps'] + plan['stage3_steps']) * 16)
        with self.assertRaises(ValueError):
            X.plan_steps({})


class PhaseTests(unittest.TestCase):
    def test_phase_of(self):
        P = X.phase_of
        self.assertEqual(P(True, {}, {}, False), 'running')
        self.assertEqual(P(False, {'state': 'finished'}, {}, True), 'finished')
        self.assertEqual(P(False, {}, {'state': 'finished'}, True), 'finished')
        self.assertEqual(P(False, {'state': 'stopped'}, {'reason': 'time budget reached'}, True), 'stopped_budget')
        self.assertEqual(P(False, {'state': 'stopped'}, {'reason': 'stop requested'}, True), 'stopped_user')
        self.assertEqual(P(False, {'state': 'failed'}, {}, True), 'failed')
        self.assertEqual(P(False, {'state': 'running'}, {'state': 'training'}, True), 'failed')   # died silently
        self.assertEqual(P(False, {}, {}, False), 'absent')


class DecideTests(unittest.TestCase):
    exps = X.enabled()

    def decide(self, phases, claims=None, book=None, ckpt=None, explicit=False):
        book = book or X.Bookkeeping()
        acts = X.decide(self.exps, phases, ckpt or {}, claims or {}, [0, 1], book, explicit=explicit)
        return [(a.kind, a.name, a.gpu) for a in acts], book

    def test_initial_launch_a_on_0_b_on_1_c_queued(self):
        acts, _ = self.decide({})
        self.assertEqual(acts, [('launch', 'ray_query', 0), ('launch', 'spatial_query', 1), ('wait', 'geospatial_query', None)])

    def test_legacy_on_both_gpus_blocks_everything(self):
        acts, _ = self.decide({}, claims={0: 'query_teacher', 1: 'query_teacher_v2'})
        self.assertTrue(all(k == 'wait' for k, _, _ in acts))

    def test_c_takes_the_first_freed_gpu(self):
        acts, _ = self.decide({'ray_query': 'running', 'spatial_query': 'finished'}, claims={0: 'ray_query'})
        self.assertEqual(acts, [('launch', 'geospatial_query', 1)])
        acts, _ = self.decide({'ray_query': 'finished', 'spatial_query': 'running'}, claims={1: 'spatial_query'})
        self.assertEqual(acts, [('launch', 'geospatial_query', 0)])

    def test_running_and_finished_are_never_touched(self):
        acts, _ = self.decide({'ray_query': 'running', 'spatial_query': 'running', 'geospatial_query': 'finished'},
                              claims={0: 'ray_query', 1: 'spatial_query'})
        self.assertEqual(acts, [])

    def test_failure_is_resumed_a_bounded_number_of_times(self):
        book = X.Bookkeeping()
        phases = {'ray_query': 'failed', 'spatial_query': 'running', 'geospatial_query': 'absent'}
        claims = {1: 'spatial_query'}
        acts, book = self.decide(phases, claims, book, ckpt={'ray_query': True})
        self.assertEqual(acts[0], ('resume', 'ray_query', 0))          # the resume takes GPU 0 before C does
        self.assertEqual(acts[1], ('wait', 'geospatial_query', None))
        book.retries['ray_query'] = X.MAX_RETRIES
        acts, book = self.decide(phases, claims, book, ckpt={'ray_query': True})
        self.assertEqual(acts[0], ('give_up', 'ray_query', None))
        self.assertEqual(acts[1], ('launch', 'geospatial_query', 0))   # the GPU goes to the queue instead
        acts, book = self.decide(phases, claims, book, ckpt={'ray_query': True})
        self.assertNotIn('ray_query', [n for _, n, _ in acts])          # given up: left alone
        acts, book = self.decide(phases, claims, book, ckpt={'ray_query': True}, explicit=True)
        self.assertEqual(acts[0], ('resume', 'ray_query', 0))          # ./train.sh grants a new attempt
        self.assertEqual(book.retries['ray_query'], 0)

    def test_failure_without_checkpoint_is_relaunched(self):
        acts, _ = self.decide({'ray_query': 'failed', 'spatial_query': 'running'}, {1: 'spatial_query'})
        self.assertEqual(acts[0], ('relaunch', 'ray_query', 0))

    def test_stopped_runs(self):
        phases = {'ray_query': 'stopped_user', 'spatial_query': 'stopped_budget', 'geospatial_query': 'running'}
        acts, _ = self.decide(phases, {0: 'geospatial_query'})
        self.assertEqual([k for k, _, _ in acts], ['wait', 'wait'])    # the supervisor respects a user's stop
        acts, _ = self.decide(phases, {0: 'geospatial_query'}, ckpt={'ray_query': True}, explicit=True)
        self.assertEqual(acts[0], ('resume', 'ray_query', 1))          # ./train.sh resumes it on the free GPU
        self.assertEqual(acts[1][0], 'wait')                           # a used-up budget is never auto-extended

    def test_pending(self):
        book = X.Bookkeeping(gave_up={'ray_query'})
        self.assertEqual(X.pending(self.exps, {'ray_query': 'failed', 'spatial_query': 'finished',
                                               'geospatial_query': 'finished'}, book), [])
        self.assertEqual(X.pending(self.exps, {'ray_query': 'running'}, X.Bookkeeping()),
                         ['ray_query', 'spatial_query', 'geospatial_query'])


if __name__ == '__main__':
    unittest.main()
