"""Test the real launch planner and persisted scheduler transitions without importing Torch."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from depthModelMax.v4.common import EXIT_DATA, EXIT_GPU_BUSY, write_json
from depthModelMax.v5 import ablations, scheduler
from depthModelMax.v5.config import DEV_DOMAINS, STUDENTS, TEACHER, Paths, Recipe, digest
from depthModelMax.v5.data import _verify_no_overlap


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with patch.dict('os.environ', {'MAX_HOME': self.tmp.name, 'MAX_RUNS': self.tmp.name}):
            self.paths = Paths()
        models = {**{name: {'sha256': 'a' * 64} for name in STUDENTS.values()},
                  TEACHER: {'sha256': 'b' * 64, 'companions': {}}}
        self.receipt = {'data_digest': 'c' * 64, 'code_digest': 'd' * 64, 'checkpoints': models,
                        'adapters': {TEACHER: {'status': 'ok'}, 'da3_metric_large': {'status': 'excluded', 'reason': 'dependency issue'}},
                        'teacher_shards': 2, 'training': {key: {'average_step_s': 2.} for key in STUDENTS}}
        self.state = scheduler.create(self.paths, self.receipt, 168, (0, 1), at=10000.)

    def test_two_gpus_and_busy_gpu_retry(self):
        state = self.state
        obs = {'gpu_details': {0: {'uuid': 'gpu-first'}, 1: {'uuid': 'gpu-second'}}, 'foreign_gpus': []}
        effects = scheduler.decide(self.paths, state, obs, 10002.)
        self.assertEqual({e['gpu'] for e in effects}, {0, 1})
        self.assertTrue(all(e['job'].startswith('teacher:') for e in effects))
        first = effects[0]['job']
        obs['finished'] = {first: {'exit_code': EXIT_GPU_BUSY, 'result': {'status': 'gpu_busy', 'message': 'occupied'}}}
        obs['foreign_gpus'] = [effects[0]['gpu']]
        self.assertEqual(scheduler.decide(self.paths, state, obs, 10005.), [])
        self.assertEqual(state['jobs'][first]['state'], 'queued')
        self.assertEqual(state['jobs'][first]['attempts'], 0)

    def test_optional_frontier_failure_does_not_abort(self):
        state = self.state
        jid = scheduler._worker(state, 'final', 'optional', at=10002., optional=True)
        job = state['jobs'][jid]
        job.update(state='running', attempts=1, started_ts=10002.)
        scheduler._finish(self.paths, state, job, {'exit_code': EXIT_DATA, 'result': {'message': 'bad optional LFS hash'}}, 10009.)
        self.assertEqual(job['state'], 'failed')
        self.assertEqual(state['phase'], 'running')

    def test_matched_optimizer_to_continuation_and_final_roster(self):
        state = self.state
        ctl = state['plan']['capacity_policy']
        eligible = []
        for capacity in STUDENTS:
            name = f'G.{capacity}.s0'
            job = state['jobs'][f'train:{name}']
            recipe = Recipe(**state['candidates'][name]['recipe'])
            self.assertEqual(recipe.steps, ctl[capacity]['steps'])
            run = self.paths.job(f'train_{name}')
            checkpoint = run / 'ckpt' / 'latest.pt'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'only a scheduler fixture')
            checkpoint.with_name('latest.pt.sha256').write_text('f' * 64)
            result = {'status': 'finished', 'step': recipe.steps, 'latest': str(checkpoint), 'recipe_digest': recipe.identity()}
            job.update(state='running', attempts=1, started_ts=10010.)
            write_json(run / 'result.json', result)
            scheduler._finish(self.paths, state, job, {'exit_code': 0, 'result': result}, 10100.)
            eval_job = state['jobs'][f'dev:{name}']
            entry = eval_job['spec']['entry']
            self.assertEqual(entry['checkpoint'], str(checkpoint))
            eligible.append(entry)
            state['dev'][name] = {'entry': entry, 'score': .2 if capacity == 'vitb' else .19,
                                  'domains': {d: .2 for d in DEV_DOMAINS}}
        for job in state['jobs'].values():
            job['state'] = 'done'
        scheduler.decide(self.paths, state, {'foreign_gpus': [0, 1]}, 11000.)
        for entry in eligible:
            capacity = entry['recipe']['capacity']
            self.assertEqual(state['candidates'][f'main.{capacity}']['parent']['path'], entry['checkpoint'])
            cmd = scheduler.command(self.paths, state, state['jobs'][f'train:main.{capacity}'])
            self.assertIn('depthModelMax.v5.train', cmd)
            self.assertIn('--parent-digest', cmd)
            self.assertEqual(state['candidates'][f'main.{capacity}']['recipe']['steps'], 0)
        for job in state['jobs'].values():
            job['state'] = 'done'
        scheduler.decide(self.paths, state, {'foreign_gpus': [0, 1]}, 11500.)
        self.assertIn('profile:development', state['jobs'])
        state['jobs']['profile:development']['state'] = 'done'
        write_json(self.paths.job('profile_development') / 'result.json', {
            'profile_gpu': {'gpu': 0}, 'profiles': {x['id']: {'common/unknown': {
                'status': 'ok', 'latency_ms_median': 30. if x['recipe']['capacity'] == 'vitb' else 50.}} for x in eligible}})
        scheduler.decide(self.paths, state, {'foreign_gpus': [0, 1]}, 11600.)
        self.assertEqual(state['stage'], 'final evaluation')
        selected = json.loads((self.paths.state / 'selection.json').read_text())
        self.assertEqual(selected['digest'], digest(selected['selection']))
        self.assertEqual(selected['selection']['accuracy'], 'G.vitl.s0')
        for jid in ('final:moge3_vitl', 'export:accuracy', 'export:efficiency', 'profile:final'):
            self.assertEqual(state['jobs'][jid]['spec']['selection'], selected['digest'])
            self.assertIn('depthModelMax.v5.worker', scheduler.command(self.paths, state, state['jobs'][jid]))
        for job in state['jobs'].values():
            job['state'] = 'done'
        effects = scheduler.decide(self.paths, state, {'foreign_gpus': [0, 1]}, 11610.)
        self.assertEqual(effects, [{'op': 'spawn', 'job': 'paper:final', 'gpu': None}])
        self.assertIn('depthModelMax.v5.worker', scheduler.command(self.paths, state, state['jobs']['paper:final']))

    def test_plan_duration_and_capacities_are_frozen(self):
        state = self.state
        self.assertEqual(state['deadline_ts'] - state['started_ts'], 168 * 3600)
        self.assertEqual(set(state['candidates']), {arm.id for arm in ablations.MATCHED})
        for duration in (72, 120, 168):
            matched, train, policy = scheduler._duration_plan(self.receipt, duration, [0, 1])
            self.assertLess(matched, train)
            self.assertLess(train, duration * 3600)
            self.assertGreater(policy['vitl']['steps'], policy['vitl']['unfreeze_at'])
        self.assertEqual({arm.seed for arm in ablations.MATCHED if arm.arm == 'E' and arm.capacity == 'vitb'}, {0, 1, 2})

    def test_renamed_cross_dataset_image_cannot_leak_into_final_split(self):
        train = {'dataset': 'diode', 'split': 'train', 'scenes': ['outside-0'], 'rows': [17], 'rgb_sha256': ['same image']}
        final = {'dataset': 'eth3d', 'split': 'reserved', 'scenes': ['building-1'], 'rows': [1], 'rgb_sha256': ['same image']}
        from depthModelMax.v4.common import DataIntegrityError
        with self.assertRaises(DataIntegrityError):
            _verify_no_overlap({'train': [train], 'final': [final]})


def main(argc: int, *argv: str) -> int:
    return 0 if unittest.main(argv=list(argv[:argc]), exit=False).result.wasSuccessful() else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
