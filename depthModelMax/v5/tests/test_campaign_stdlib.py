"""Test the real launch planner and persisted scheduler transitions without importing Torch."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from depthModelMax.v4.common import DataIntegrityError, EXIT_DATA, EXIT_GPU_BUSY, read_json, write_json
from depthModelMax.v5 import ablations, launch, preflight, scheduler
from depthModelMax.v5.config import DEV_DOMAINS, STUDENTS, TEACHER, Paths, Recipe, digest
from depthModelMax.v5.data import ArchiveSet, _archive_camera, _verify_no_overlap


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with patch.dict('os.environ', {'MAX_HOME': self.tmp.name, 'MAX_RUNS': self.tmp.name, 'MAX_VENV': self.tmp.name}):
            self.paths = Paths()
        models = {**{name: {'sha256': 'a' * 64} for name in STUDENTS.values()},
                  TEACHER: {'sha256': 'b' * 64, 'companions': {}}}
        self.frozen = {'splits': {}, 'final': {}}
        self.protocol = {'campaign': 'test fixture'}
        self.receipt = {'data_digest': digest(self.frozen), 'code_digest': 'd' * 64, 'checkpoints': models,
                        'research_protocol_digest': digest(self.protocol),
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

    def test_transient_identity_uncertainty_does_not_stop_other_completed_job(self):
        state = self.state
        uncertain = scheduler._worker(state, 'final', 'uncertain', at=10000.)
        finished = scheduler._worker(state, 'final', 'finished', at=10000.)
        for jid in (uncertain, finished):
            state['jobs'][jid].update(state='running', attempts=1, started_ts=10000.)
        outcome = {'exit_code': 0, 'result': {'status': 'ok'}}
        observation = {'unresolved': {uncertain: 'process identity uncertain'}, 'finished': {finished: outcome}}
        self.assertEqual(scheduler.decide(self.paths, state, observation, 10005.), [])
        self.assertEqual(state['phase'], 'running')
        self.assertEqual(state['jobs'][finished]['state'], 'done')
        self.assertEqual(state['jobs'][uncertain]['state'], 'running')
        observation = {'finished': {uncertain: outcome}, 'foreign_gpus': [0, 1]}
        self.assertEqual(scheduler.decide(self.paths, state, observation, 10010.), [])
        self.assertEqual(state['phase'], 'running')
        self.assertEqual(state['jobs'][uncertain]['state'], 'done')
        self.assertNotIn('identity_uncertain_since', state)

    def test_worker_exit_between_process_checks_is_reconciled(self):
        state = self.state
        jid = scheduler._worker(state, 'final', 'example', at=10000.)
        job = state['jobs'][jid]
        job.update(state='running', attempts=1, started_ts=10000., pid=42, gpu=0, launch_token='example-token')
        state['gpus']['0']['job'] = jid
        directory = self.paths.job('final_example')
        identity = {'pid': 42, 'start_ticks': 10, 'boot_id': 'fixture'}
        write_json(directory / 'launch-example-token.json', {'token': 'example-token', 'identity': identity})
        write_json(directory / 'result.json', {'status': 'ok', 'launch_token': 'example-token'})
        supervisor = scheduler.Supervisor(self.paths)
        supervisor.children[jid] = SimpleNamespace(poll=Mock(side_effect=[None, 0]))
        free = {index: {'status': 'free', 'reason': 'free'} for index in (0, 1)}
        with (patch.object(scheduler.v4, 'check_campaign_budget'), patch.object(scheduler.v4, 'v2_claims', return_value={}),
              patch.object(scheduler.v4, 'v3_claims', return_value={}), patch.object(scheduler.v4.gpu, 'snapshot', return_value=free),
              patch.object(scheduler.v4.lifecycle, 'linux_identity', return_value=None),
              patch.object(scheduler.v4.lifecycle, 'group_alive', side_effect=[True, False])):
            first = supervisor.observe(state)
            self.assertIn(jid, first['unresolved'])
            self.assertEqual(scheduler.decide(self.paths, state, first, 10005.), [])
            second = supervisor.observe(state)
            self.assertEqual(second['finished'][jid]['exit_code'], 0)
            scheduler.decide(self.paths, state, {**second, 'foreign_gpus': [0, 1]}, 10010.)
        self.assertEqual(state['phase'], 'running')
        self.assertEqual(job['state'], 'done')
        self.assertNotIn('identity_uncertain_since', state)

    def test_persistent_identity_uncertainty_stops_scheduling(self):
        state = self.state
        jid = scheduler._worker(state, 'final', 'uncertain', at=10000.)
        state['jobs'][jid].update(state='running', attempts=1, started_ts=10000.)
        observation = {'unresolved': {jid: 'process identity uncertain'}}
        self.assertEqual(scheduler.decide(self.paths, state, observation, 10005.), [])
        self.assertEqual(scheduler.decide(self.paths, state, observation, 10034.), [])
        self.assertEqual(state['phase'], 'running')
        self.assertEqual(scheduler.decide(self.paths, state, observation, 10035.), [])
        self.assertEqual(state['phase'], 'failed')
        self.assertIn('process identity uncertain', state['abort_reason'])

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

    def _failed_final_state(self):
        state = self.state
        candidate = 'G.vitl.s0'
        entry = {'id': candidate, 'kind': 'student', 'recipe': state['candidates'][candidate]['recipe'],
                 'sha256': 'f' * 64, 'checkpoint': str(self.paths.job(f'train_{candidate}') / 'ckpt' / 'best.pt')}
        state['dev'][candidate] = {'entry': entry, 'score': .19, 'domains': {name: .2 for name in DEV_DOMAINS}}
        for job in state['jobs'].values():
            job['state'] = 'done'
        write_json(self.paths.job('profile_development') / 'result.json', {
            'profiles': {candidate: {'common/unknown': {'status': 'ok', 'latency_ms_median': 50.}}}})
        scheduler._freeze_selection(self.paths, state, 11600.)
        crashed = state['jobs'][f'final:{candidate}']
        crashed.update(state='running', attempts=1, started_ts=11601.)
        scheduler._finish(self.paths, state, crashed, {'exit_code': EXIT_DATA, 'result': {'message': 'unsupported camera'}}, 11602.)
        state['jobs']['profile:final'].update(state='cancelled', attempts=1, profile_device=0, note='campaign stopped')
        for jid in (f'final:{TEACHER}', 'export:accuracy', 'export:efficiency'):
            state['jobs'][jid]['state'] = 'done'
        return state

    def test_resume_final_bootstrap_dispatches_only_interrupted_final_jobs(self):
        state = self._failed_final_state()
        write_json(self.paths.campaign, state)
        self.paths.python.parent.mkdir(parents=True)
        self.paths.python.touch()
        write_json(self.paths.prepared, {**self.receipt, 'passed': True, 'hardware': {}, 'software': {}})
        write_json(self.paths.frozen_data, {'manifest': self.frozen, 'digest': self.receipt['data_digest']})
        write_json(self.paths.state / 'research_protocol.json', {'protocol': self.protocol, 'digest': digest(self.protocol)})
        selection = (self.paths.state / 'selection.json').read_bytes()
        with (patch.object(launch.sys, 'platform', 'linux'), patch.object(launch, 'Paths', return_value=self.paths),
              patch.object(launch, 'code_identity', return_value='e' * 64), patch.object(launch.time, 'time', return_value=11610.),
              patch.object(preflight, 'hardware_identity', return_value={}), patch.object(preflight, 'software_identity', return_value={}),
              patch.object(launch.subprocess, 'Popen') as child, redirect_stdout(StringIO())):
            argv = ('launch', 'start', '--resume-final')
            self.assertEqual(launch.main(len(argv), *argv), 0)
            detached = child.call_args.args[0]
            self.assertEqual(detached[2:5], ['depthModelMax.v5.launch', '_bootstrap', 'start'])
            self.assertIn('--resume-final', detached)
            self.assertTrue(child.call_args.kwargs['start_new_session'])
            child.reset_mock()
            child.return_value.wait.return_value = 0
            argv = tuple(detached[2:])
            self.assertEqual(launch.main(len(argv), *argv), 0)
        self.assertEqual(child.call_count, 1)
        self.assertEqual(child.call_args.args[0], [str(self.paths.python), '-m', 'depthModelMax.v5.scheduler'])
        self.assertTrue(child.call_args.kwargs['start_new_session'])
        resumed = read_json(self.paths.campaign)
        self.assertEqual(resumed['phase'], 'running')
        self.assertEqual(resumed['plan'], state['plan'])
        self.assertEqual(resumed['deadline_ts'], state['deadline_ts'])
        self.assertEqual(resumed['candidates'], state['candidates'])
        self.assertEqual((self.paths.state / 'selection.json').read_bytes(), selection)
        self.assertEqual(resumed['jobs']['export:accuracy'], state['jobs']['export:accuracy'])
        self.assertEqual(resumed['jobs'][f'final:{TEACHER}'], state['jobs'][f'final:{TEACHER}'])
        self.assertEqual(resumed['final_recoveries'][-1]['code_digest'], 'e' * 64)
        self.assertEqual(resumed['final_recoveries'][-1]['reason'], state['abort_reason'])
        self.assertNotIn('abort_reason', resumed)
        self.assertEqual(scheduler.decide(self.paths, resumed, {}, 11611.), [
            {'op': 'spawn', 'job': 'profile:final', 'gpu': 0}, {'op': 'spawn', 'job': 'final:G.vitl.s0', 'gpu': 1}])
        self.assertEqual(resumed['jobs']['final:G.vitl.s0']['attempts'], 2)

    def test_resume_final_rejects_timeout_and_unfinished_training(self):
        state = self._failed_final_state()
        with self.assertRaisesRegex(RuntimeError, 'deadline'):
            scheduler.resume_final(self.paths, state, state['deadline_ts'], 'e' * 64)
        state['jobs']['train:G.vitl.s0']['state'] = 'queued'
        with self.assertRaisesRegex(RuntimeError, 'unfinished earlier jobs'):
            scheduler.resume_final(self.paths, state, 11610., 'e' * 64)
        self.assertEqual(state['phase'], 'failed')
        self.assertEqual(state['jobs']['final:G.vitl.s0']['state'], 'failed')

    def test_resume_preserves_selected_evaluation_completed_during_shutdown(self):
        state = self._failed_final_state()
        selected = state['jobs']['final:G.vitl.s0']
        selected.update(state='done', result_status='ok', note='')
        selected_before = selected.copy()
        interrupted = state['jobs'][f'final:{TEACHER}']
        interrupted.update(state='cancelled', note='campaign stopped', attempts=1)
        scheduler.resume_final(self.paths, state, 11610., 'e' * 64)
        self.assertEqual(selected, selected_before)
        self.assertEqual(interrupted['state'], 'queued')
        self.assertEqual(interrupted['attempts'], 1)
        self.assertNotIn('final:G.vitl.s0', state['final_recoveries'][-1]['requeued'])

    def test_archive_keeps_depth_with_unsupported_camera(self):
        skewed = [[.8, .01, .5], [0., .9, .5], [0., 0., 1.]]
        record = {'name': 'ibims_final', 'depth_range': [.1, 10.], 'path': 'fixture.zip', 'rows': [0], 'image_ids': ['lab_11']}
        info = {'rows': [{'source': 'lab_11', 'scene': 'lab', 'files': ['rgb', 'gt'], 'normalized_k': skewed}],
                'archive': {'sha256': 'fixture'}}
        rgb, depth = SimpleNamespace(shape=(480, 640, 3)), SimpleNamespace(shape=(480, 640))
        reader = SimpleNamespace(read_image=Mock(return_value=rgb), read_depth=Mock(return_value=depth))
        archive = SimpleNamespace(read=Mock(return_value=b'fixture'))
        with patch.dict('sys.modules', {'moge.utils.io': reader}):
            eset = ArchiveSet(record, info)
            self.assertEqual(eset.sample(0, archive), (rgb, depth, None))
            depth.shape = (480, 320)
            with self.assertRaisesRegex(DataIntegrityError, 'RGB/GT shapes differ'):
                eset.sample(0, archive)

    def test_archive_preserves_supported_camera_pixel_convention(self):
        k = [[.8, 0., .5], [0., .9, .5], [0., 0., 1.]]
        self.assertEqual(_archive_camera(k, 480, 640), (512., 432., 319.5, 239.5))
        self.assertIsNone(_archive_camera(None, 480, 640))
        k[0][0] = float('nan')
        self.assertIsNone(_archive_camera(k, 480, 640))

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
        with self.assertRaises(DataIntegrityError):
            _verify_no_overlap({'train': [train], 'final': [final]})


def main(argc: int, *argv: str) -> int:
    return 0 if unittest.main(argv=list(argv[:argc]), exit=False).result.wasSuccessful() else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
