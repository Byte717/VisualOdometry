"""Scheduler decisions (pure), failure recovery, deadline handling, budget authorisation, and process records.
Pure Python apart from one short-lived ``sleep`` child process (no torch, no GPU).

    python -m unittest depthModelMax.v3.tests.test_scheduler -v
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

from depthModelMax.v3 import budget as B
from depthModelMax.v3 import procs as Pr
from depthModelMax.v3 import scheduler as S
from depthModelMax.v3.config import SHARED
from depthModelMax.v3.tests._common import TempHome

TIMINGS = {'direct': {'t2': 1.2, 't3': 2.0, 'val_s': 120.0}, 'scale': {'t2': 1.25, 't3': 2.1, 'val_s': 125.0},
           'geometry': {'t2': 1.4, 't3': 2.4, 'val_s': 140.0}}
GPUS = [{'index': 0, 'uuid': 'aaa', 'name': 'RTX 3090'}, {'index': 1, 'uuid': 'bbb', 'name': 'RTX 3090'}]


def make_state(P, now: float) -> dict:
    plan = B.plan(TIMINGS, SHARED, 20.0, 0.75, 2, None, {'direct': 0, 'scale': 1, 'geometry': 2})
    configs = {a: {'micro': 8, 'accum': 2, 'grad_ckpt': False, 't2': t['t2'], 't3': t['t3'], 'val_s': t['val_s'],
                   'img_s': 16 / t['t3'], 'workers': 6} for a, t in TIMINGS.items()}
    jobs, queues = S.initial_jobs(P, plan, configs, GPUS)
    return {'deadline_epoch': now + 20 * 3600, 'reserve_hours': 0.75, 'budget_hours': 20.0, 'plan': plan,
            'configs': configs, 'gpus': GPUS, 'jobs': jobs, 'queues': queues, 'extension': None, 'events': [],
            'finished': False}


def obs(**jobs) -> dict:
    return {'jobs': jobs, 'foreign': {}}


def kinds(acts, kind):
    return [a for a in acts if a['kind'] == kind]


class DecideTests(unittest.TestCase):
    def setUp(self):
        self.home = TempHome()
        self.home.__enter__()
        self.P = Pr.Paths()
        self.t0 = 1_000_000.0
        self.st = make_state(self.P, self.t0)

    def tearDown(self):
        self.home.__exit__()

    def run_job(self, name, gpu):
        self.st['jobs'][name].update(status='running', gpu=gpu, attempts=1, started_epoch=self.t0)

    def test_initial_launch_one_run_per_gpu(self):
        acts = S.decide(self.st, obs(), self.t0)
        launches = kinds(acts, 'launch')
        self.assertEqual(sorted((a['job'], a['gpu']) for a in launches),
                         [('v3_direct_depth', 0), ('v3_geometry_former', 1)])
        for a in launches:
            self.assertLessEqual(a['budget_hours'], 19.25)

    def test_foreign_process_blocks_a_gpu(self):
        acts = S.decide(self.st, {'jobs': {}, 'foreign': {1: 'pid 42 (9000 MiB)'}}, self.t0)
        self.assertEqual([a['job'] for a in kinds(acts, 'launch')], ['v3_direct_depth'])

    def test_running_jobs_are_never_touched(self):
        self.run_job('v3_direct_depth', 0)
        self.run_job('v3_geometry_former', 1)
        acts = S.decide(self.st, obs(v3_direct_depth={'alive': True}, v3_geometry_former={'alive': True}), self.t0 + 60)
        self.assertEqual(acts, [])

    def test_finished_run_starts_the_next_and_queues_evaluation(self):
        self.run_job('v3_direct_depth', 0)
        self.run_job('v3_geometry_former', 1)
        o = obs(v3_direct_depth={'alive': False, 'trainer_state': 'finished', 'has_best': True},
                v3_geometry_former={'alive': True})
        acts = S.decide(self.st, o, self.t0 + 9 * 3600)
        self.assertIn({'kind': 'mark', 'job': 'v3_direct_depth', 'status': 'finished', 'reason': 'plan complete'}, acts)
        self.assertEqual(kinds(acts, 'queue_eval'), [{'kind': 'queue_eval', 'of': 'v3_direct_depth'}])
        self.assertEqual([(a['job'], a['gpu']) for a in kinds(acts, 'launch')], [('v3_scale_depth', 0)])

    def test_failure_resumes_at_the_front_with_bounded_retries(self):
        self.run_job('v3_direct_depth', 0)
        o = obs(v3_direct_depth={'alive': False, 'trainer_state': 'training', 'has_ckpt': True})
        acts = S.decide(self.st, o, self.t0 + 3600)
        mark = kinds(acts, 'mark')[0]
        self.assertEqual((mark['status'], mark['front']), ('queued', True))
        self.assertIn(('v3_direct_depth', 0), [(a['job'], a['gpu']) for a in kinds(acts, 'launch')])
        self.st['jobs']['v3_direct_depth']['attempts'] = S.MAX_ATTEMPTS
        acts = S.decide(self.st, o, self.t0 + 3600)
        self.assertEqual(kinds(acts, 'mark')[0]['status'], 'gave_up')
        self.assertIn(('v3_scale_depth', 0), [(a['job'], a['gpu']) for a in kinds(acts, 'launch')])

    def test_oom_halves_micro_batch_keeping_global_batch(self):
        self.run_job('v3_geometry_former', 1)
        o = obs(v3_geometry_former={'alive': False, 'trainer_state': 'failed', 'reason': 'out of memory', 'exit_code': 3})
        mark = kinds(S.decide(self.st, o, self.t0 + 600), 'mark')[0]
        self.assertEqual((mark['micro'], mark['accum'], mark['grad_ckpt']), (4, 4, True))
        self.assertEqual(mark['micro'] * mark['accum'], 16)

    def test_pilot_failure_is_not_retried(self):
        self.run_job('v3_geometry_former', 1)
        o = obs(v3_geometry_former={'alive': False, 'trainer_state': 'failed', 'reason': 'pilot gate: loss rose', 'exit_code': 5})
        self.assertEqual(kinds(S.decide(self.st, o, self.t0 + 600), 'mark')[0]['status'], 'gave_up')

    def test_user_stop_is_left_alone(self):
        self.run_job('v3_direct_depth', 0)
        o = obs(v3_direct_depth={'alive': False, 'trainer_state': 'stopped', 'reason': 'stop requested'})
        acts = S.decide(self.st, o, self.t0 + 600)
        self.assertEqual(kinds(acts, 'mark')[0]['status'], 'stopped_user')

    def test_budget_stop_is_terminal(self):
        self.run_job('v3_direct_depth', 0)
        o = obs(v3_direct_depth={'alive': False, 'trainer_state': 'stopped', 'reason': 'budget: global deadline reached'})
        self.assertEqual(kinds(S.decide(self.st, o, self.t0 + 600), 'mark')[0]['status'], 'stopped_budget')

    def test_deadline_requests_stop_and_nothing_new_starts(self):
        self.run_job('v3_direct_depth', 0)
        late = self.t0 + 19.3 * 3600
        acts = S.decide(self.st, obs(v3_direct_depth={'alive': True}), late)
        self.assertEqual(kinds(acts, 'stop'), [{'kind': 'stop', 'job': 'v3_direct_depth', 'why': 'training deadline reached'}])
        self.assertFalse(kinds(acts, 'launch'))
        skipped = {a['job'] for a in kinds(acts, 'mark') if a['status'] == 'skipped'}
        self.assertEqual(skipped, {'v3_scale_depth', 'v3_geometry_former'})

    def test_extension_on_the_spare_gpu(self):
        for n in ('v3_direct_depth', 'v3_geometry_former'):
            self.st['jobs'][n].update(status='finished', attempts=1)
        self.run_job('v3_scale_depth', 0)
        o = obs(v3_scale_depth={'alive': True},
                v3_direct_depth={'scores': [0.3, 0.25, 0.22, 0.2, 0.19, 0.18], 'best': 0.18},
                v3_geometry_former={'scores': [0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], 'best': 0.2})
        acts = S.decide(self.st, o, self.t0 + 11 * 3600)
        ext = kinds(acts, 'create_extension')
        self.assertEqual(len(ext), 1)
        self.assertEqual((ext[0]['parent'], ext[0]['gpu']), ('v3_direct_depth', 1))
        self.assertLessEqual(ext[0]['hours'], 19.25 - 11 + 1e-6)

    def test_no_extension_too_late(self):
        for n in ('v3_direct_depth', 'v3_geometry_former'):
            self.st['jobs'][n].update(status='finished', attempts=1)
        self.run_job('v3_scale_depth', 0)
        o = obs(v3_scale_depth={'alive': True}, v3_direct_depth={'scores': [0.2], 'best': 0.2})
        self.assertFalse(kinds(S.decide(self.st, o, self.t0 + 18.5 * 3600), 'create_extension'))

    def test_eval_runs_on_a_free_gpu_and_has_a_time_limit(self):
        self.st['jobs']['eval:v3_direct_depth'] = {'name': 'eval:v3_direct_depth', 'kind': 'eval', 'arch': 'direct',
                                                   'run_dir': self.st['jobs']['v3_direct_depth']['run_dir'],
                                                   'status': 'queued', 'of': 'v3_direct_depth', 'attempts': 0}
        self.st['extension'] = {'decided': True}
        for n in ('v3_direct_depth', 'v3_geometry_former'):
            self.st['jobs'][n].update(status='finished', attempts=1)
        self.run_job('v3_scale_depth', 0)
        acts = S.decide(self.st, obs(v3_scale_depth={'alive': True}), self.t0 + 12 * 3600)
        self.assertEqual([(a['job'], a['gpu']) for a in kinds(acts, 'launch')], [('eval:v3_direct_depth', 1)])
        self.st['jobs']['eval:v3_direct_depth'].update(status='running', gpu=1, started_epoch=self.t0 + 12 * 3600, attempts=1)
        later = self.t0 + 12 * 3600 + (S.EVAL_TIMEOUT_MIN + 1) * 60
        acts = S.decide(self.st, obs(v3_scale_depth={'alive': True}, **{'eval:v3_direct_depth': {'alive': True}}), later)
        self.assertEqual(kinds(acts, 'terminate')[0]['job'], 'eval:v3_direct_depth')

    def test_finish_when_everything_settled(self):
        for n in self.st['jobs']:
            self.st['jobs'][n].update(status='finished')
        self.st['extension'] = {'decided': True}
        self.assertEqual(kinds(S.decide(self.st, obs(), self.t0 + 19.9 * 3600), 'finish'), [{'kind': 'finish'}])

    def test_classify(self):
        j = {'kind': 'initial'}
        self.assertEqual(S.classify(j, {'trainer_state': 'finished'})[0], 'finished')
        self.assertEqual(S.classify(j, {'trainer_state': 'stopped', 'reason': 'budget: run time budget used'})[0],
                         'stopped_budget')
        self.assertEqual(S.classify({**j, 'stop_requested': True}, {'trainer_state': 'stopped', 'reason': 'stop requested'})[0],
                         'stopped_budget')
        self.assertEqual(S.classify(j, {'trainer_state': 'training'})[0], 'failed')
        self.assertEqual(S.classify(j, {'trainer_state': 'failed', 'exit_code': 3})[0], 'failed_oom')


class StateTests(unittest.TestCase):
    def test_budget_extension_needs_an_explicit_request(self):
        with TempHome():
            P = Pr.Paths()
            st = make_state(P, 1000.0)
            dl = st['deadline_epoch']
            S.apply_requests(P, st)
            self.assertEqual(st['deadline_epoch'], dl)
            (P.state / 'requests').mkdir(parents=True)
            Pr.write_json(P.state / 'requests' / 'x.json', {'kind': 'authorize_extra_hours', 'hours': 2, 'time': 'now'})
            S.apply_requests(P, st)
            self.assertEqual(st['deadline_epoch'], dl + 7200)
            S.apply_requests(P, st)                        # applied once only
            self.assertEqual(st['deadline_epoch'], dl + 7200)

    def test_initial_jobs_follow_layout_and_shared_plan(self):
        with TempHome():
            P = Pr.Paths()
            st = make_state(P, 0.0)
            self.assertEqual(st['queues'], [['v3_direct_depth', 'v3_scale_depth'], ['v3_geometry_former']])
            plans = {str(j['plan']) for j in st['jobs'].values()}
            self.assertEqual(len(plans), 1)
            for j in st['jobs'].values():
                self.assertEqual(j['micro'] * j['accum'], 16)
                self.assertTrue(j['run_dir'].startswith(str(P.runs)))

    def test_new_extension_uses_a_new_directory_and_parent_final(self):
        with TempHome():
            P = Pr.Paths()
            st = make_state(P, 0.0)
            name = S.new_extension(st, P, 'v3_direct_depth', 8.0, 'test')
            j = st['jobs'][name]
            self.assertEqual(name, 'v3_direct_depth_ext')
            self.assertNotEqual(j['run_dir'], st['jobs']['v3_direct_depth']['run_dir'])
            self.assertTrue(j['parent_checkpoint'].endswith('v3_direct_depth/checkpoints/final.pt'))
            self.assertEqual(j['plan']['stage2_steps'], 0)
            self.assertGreater(j['plan']['total_steps'], 0)


class ProcessTests(unittest.TestCase):
    def test_spawn_records_v2_compatible_claim_and_liveness_by_cmdline(self):
        with TempHome():
            P = Pr.Paths()
            st = make_state(P, time.time())
            old = S.trainer_command
            S.trainer_command = lambda P_, st_, j, h: [sys.executable, '-c', 'import time; time.sleep(3)', Pr.TRAINER_MODULE,
                                                       j['run_dir']]
            try:
                pid = S.spawn(P, st, 'v3_direct_depth', 0, 1.0)
            finally:
                S.trainer_command = old
            run = Path(st['jobs']['v3_direct_depth']['run_dir'])
            rs = Pr.read_json(run / 'run_state.json')
            self.assertEqual((rs['state'], rs['trainer_pid'], rs['gpu_ids']), ('running', pid, [0]))
            self.assertTrue(Pr.v3_run_alive(run, rs))
            self.assertEqual(Pr.v3_claims(P), {0: 'v3_direct_depth'})
            self.assertFalse(Pr.process_matches(pid, 'some_other_run'))
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            self.assertFalse(Pr.v3_run_alive(run, rs))

    def test_gpu_env_isolates_one_physical_gpu(self):
        env = Pr.gpu_env(1, 'abc')
        self.assertEqual(env, {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '1', 'MAX_GPU_IDS': '1',
                               'MAX_GPU_UUIDS': 'abc'})

    def test_foreign_gpu_use(self):
        inv = [{'index': 0, 'uuid': 'u0'}, {'index': 1, 'uuid': 'u1'}]
        apps = [{'uuid': 'u1', 'pid': 7, 'mib': 9000.0}, {'uuid': 'u0', 'pid': 8, 'mib': 100.0},
                {'uuid': 'u0', 'pid': 9, 'mib': 5000.0}]
        self.assertEqual(sorted(Pr.foreign_gpu_use(inv, apps, {9})), [1])

    def test_lock_is_exclusive(self):
        with TempHome():
            P = Pr.Paths()
            a, b = Pr.FileLock(P.state / 'x.lock'), Pr.FileLock(P.state / 'x.lock')
            self.assertTrue(a.acquire())
            self.assertFalse(b.acquire())
            self.assertTrue(b.held_by_other())
            a.release()
            self.assertTrue(b.acquire())
            b.release()

    def test_atomic_json(self):
        with TempHome() as home:
            p = home / 'x' / 'y.json'
            Pr.write_json(p, {'a': 1})
            self.assertEqual(Pr.read_json(p), {'a': 1})
            self.assertEqual([f.name for f in p.parent.iterdir()], ['y.json'])


if __name__ == '__main__':
    unittest.main()
