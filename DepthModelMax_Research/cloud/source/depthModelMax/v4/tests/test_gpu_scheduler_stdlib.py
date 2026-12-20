"""Lightweight scheduler and GPU-observation tests; no GPU, model, NumPy or Torch is used."""

import argparse
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, patch

from depthModelMax.v4 import cli, config, gpu, lifecycle, plan, preflight, registry, report, scheduler, storage
from depthModelMax.v4.common import EXIT_GPU_BUSY, FileLock, Paths, write_json


INVENTORY_BUSY = '0, GPU-aaaa, RTX 3090, 18944, 24576, 80\n1, GPU-bbbb, RTX 3090, 293, 24576, 0\n'
INVENTORY_FREE = '0, GPU-aaaa, RTX 3090, 120, 24576, 0\n1, GPU-bbbb, RTX 3090, 293, 24576, 0\n'
FOREIGN_PROCESS = 'GPU-aaaa, 4157672, 18944\n'


def answers(inventory, applications):
    return [subprocess.CompletedProcess([], 0, inventory), subprocess.CompletedProcess([], 0, applications)]


class GpuObservations(unittest.TestCase):
    def test_resume_gpu_selection_never_ignores_a_foreign_gpu_process(self):
        inventory = [{'index': 0, 'uuid': 'GPU-aaaa'}, {'index': 1, 'uuid': 'GPU-bbbb'}]
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            env = preflight.resume_gpu_environment(0, (0, 1), inventory)
            with patch.dict('os.environ', env), \
                    patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, FOREIGN_PROCESS)):
                lock, info = gpu.acquire(paths)
                self.assertEqual(info['gpu'], 1)
                lock.release()
            env = preflight.resume_gpu_environment(1, (0, 1), inventory)
            with patch.dict('os.environ', env), \
                    patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, FOREIGN_PROCESS)):
                with self.assertRaises(gpu.GpuBusy):
                    gpu.acquire(paths)

    def test_report_records_standalone_and_preflight_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            measured = {'pixels': 196608, 'max': 0.01001486, 'median': 0.0000068, 'mean': 0.0000163,
                        'p99': 0.00015067, 'fraction_gt_0_2_percent': 8 / 196608, 'fraction_gt_1_percent': 1 / 196608}
            write_json(paths.state / 'moge3_repeatability.json', {'image_sha256': 'imagehash', 'checkpoint_sha256': 'ckpthash',
                       'gpu': {'name': 'RTX 3090'}, 'modes': {'3': {'pairwise': {'1_vs_3': measured}}}})
            known = {**measured, 'max': 0.003059, 'fraction_gt_0_2_percent': 2 / 196608}
            write_json(paths.state / 'moge3_repeatability_known.json', {'image_sha256': 'knownimage', 'checkpoint_sha256': 'ckpthash',
                       'gpu': {'name': 'RTX 3090'}, 'modes': {'3': {'pairwise': {'2_vs_3': known}}}})
            write_json(paths.state / 'preflight.json', {'model_metrics': {'moge3_vitl': {
                       'unknown': {'official_repeatability': {**measured, 'status': 'warn'}},
                       'known': {'official_repeatability': {**known, 'status': 'warn'}}}}})
            state = scheduler.new_state(paths, config.CampaignConfig(), config.StepPlan(), 100, [], {})
            output = report.build(paths, state, now_ts=121)
        self.assertIn('MoGe-3 official inference repeatability', output)
        self.assertIn('imagehash', output)
        self.assertIn('ckpthash', output)
        self.assertIn('knownimage', output)
        self.assertIn('1_vs_3', output)
        self.assertIn('2_vs_3', output)
        self.assertIn('0.010015', output)
        self.assertIn('0.003059', output)
        self.assertIn('Scoped preflight known-camera repeatability', output)
        self.assertIn('**warn**', output)
        self.assertIn('do not establish stability across other images or devices', output)

    def test_preflight_report_updates_one_section_and_preserves_existing_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            paths.state.mkdir(parents=True)
            paths.report.write_text('# Existing report\n\n## Other section\n\nPreserve this content.\n')
            write_json(paths.state / 'preflight.json', {'model_metrics': {'moge3_vitl': {'unknown': {
                'official_repeatability': {'status': 'warn', 'max': 0.010015, 'p99': 0.00015,
                                           'fraction_gt_0_2_percent': 8 / 196608}}}}})
            self.assertTrue(report.write_preflight(paths))
            self.assertTrue(report.write_preflight(paths))
            output = paths.report.read_text()
        self.assertIn('Preserve this content.', output)
        self.assertEqual(output.count('## MoGe-3 official inference repeatability'), 1)
        self.assertIn('**warn**', output)
        self.assertIn('0.010015', output)

    def test_foreign_compute_and_light_idle_memory(self):
        with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, FOREIGN_PROCESS)):
            observed = gpu.snapshot([0, 1])
        self.assertEqual(observed[0]['status'], 'busy')
        self.assertIn('4157672', observed[0]['reason'])
        self.assertEqual(observed[1]['status'], 'free')
        with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, 'GPU-bbbb, 99, 1\n')):
            self.assertEqual(gpu.snapshot([0, 1])[1]['status'], 'busy')

    def test_unknown_or_unattributed_use_fails_closed(self):
        for apps in ('GPU-unknown, 123, 1\n', 'GPU-aaaa, unknown, 1\n'):
            with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, apps)):
                self.assertTrue(all(x['status'] == 'unknown' for x in gpu.snapshot([0, 1]).values()))
        with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'nvidia-smi')):
            self.assertTrue(all(x['status'] == 'unknown' for x in gpu.snapshot([0, 1]).values()))
        with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, '')):
            self.assertIn('unattributed', gpu.snapshot([0, 1])[0]['reason'])
        with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, '')):
            self.assertEqual(gpu.snapshot([0, 2])[0]['status'], 'unknown')

    def test_worker_rechecks_and_releases_lock_on_busy_or_wrong_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {'MAX_GPU_IDS': '1', 'MAX_GPU_UUIDS': 'GPU-bbbb'}):
            paths = Paths(Path(tmp))
            with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, 'GPU-bbbb, 99, 1\n')):
                with self.assertRaises(gpu.GpuBusy):
                    gpu.acquire(paths)
            lock = FileLock(paths.gpu_lock(1))
            self.assertTrue(lock.acquire())
            lock.release()
            with patch.dict('os.environ', {'MAX_GPU_UUIDS': 'GPU-other'}):
                with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, '')):
                    with self.assertRaises(gpu.GpuBusy):
                        gpu.acquire(paths)
            with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, '')):
                first, info = gpu.acquire(paths)
            self.assertEqual(info['uuid'], 'bbbb')
            with self.assertRaises(gpu.GpuBusy):
                gpu.acquire(paths)
            first.release()

    def test_sampled_availability_and_active_hours_do_not_hide_gaps(self):
        entry = {}
        gpu.record_observation(entry, 'busy', 'foreign PID 4157672', {'util': 80}, 100)
        gpu.record_observation(entry, 'assigned', 'V4 job', {'util': 50}, 120)
        gpu.record_observation(entry, 'free', 'available', {'util': 0}, 140)
        gpu.record_observation(entry, 'unknown', 'poll failed', {}, 240)
        self.assertEqual(entry['availability_seconds'], {'free': 40, 'busy': 20, 'assigned': 20, 'unknown': 60})
        self.assertEqual(entry['estimated_active_seconds'], 10)
        self.assertEqual(entry['util_sample_seconds'], 20)
        self.assertEqual([e['status'] for e in entry['availability_changes']], ['busy', 'assigned', 'free', 'unknown'])

    def test_report_includes_busy_reason_and_sampled_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            state = scheduler.new_state(paths, config.CampaignConfig(), config.StepPlan(), 100, [], {})
            gpu.record_observation(state['gpus']['0'], 'busy', 'foreign PID 4157672', {'util': 80}, 100)
            gpu.record_observation(state['gpus']['0'], 'busy', 'foreign PID 4157672', {'util': 80}, 120)
            output = report.build(paths, state, now_ts=121)
        self.assertIn('foreign PID 4157672', output)
        self.assertIn('estimated active h', output)
        self.assertIn('assigned worker GPU-hours', output)
        self.assertIn('do not reserve the device', output)


class DynamicScheduling(unittest.TestCase):
    def test_oom_retry_reduces_the_new_default_microbatch(self):
        job = {'kind': 'train', 'extra_args': []}
        scheduler.escalate(job, 4)
        self.assertEqual(job['extra_args'], ['--grad-checkpointing'])
        scheduler.escalate(job, 4)
        self.assertEqual(job['extra_args'], ['--grad-checkpointing', '--micro-batch', '1'])
        self.assertLess(int(job['extra_args'][-1]), config.TrainSpec().batch)
        self.assertEqual(config.TrainSpec().batch * config.TrainSpec().accum, 16)

    def test_storage_exhaustion_stops_owned_work_and_cannot_report_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            state = scheduler.new_state(paths, config.CampaignConfig(), config.StepPlan(), 100, [], {})
            scheduler.add_job(state, 'bench', 'A', 100)
            state['jobs']['bench:A'].update(state='running', pid=42, gpu=1)
            state['gpus']['1']['job'] = 'bench:A'
            effects = scheduler.decide(paths, state, {'resource_error': 'disk reserve exhausted'}, 101)
            self.assertEqual(state['phase'], 'incomplete')
            self.assertEqual([(e['op'], e['job']) for e in effects], [('kill', 'bench:A')])

    def test_campaign_storage_caps_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage, 'require_space') as space:
            root = Path(tmp)
            jobs, cache = root / 'jobs', root / 'cache'
            (jobs / 'train_A' / 'ckpt').mkdir(parents=True)
            cache.mkdir()
            (jobs / 'train_A' / 'ckpt' / 'latest.pt').write_bytes(b'1234')
            (cache / 'data').write_bytes(b'12345')
            storage.check_campaign_budget(root, jobs, cache, 1, 1)
            space.assert_called_with(root, 0)
            with self.assertRaises(OSError):
                storage.check_campaign_budget(root, jobs, cache, 1 / storage.GIB, 1)
            with self.assertRaises(OSError):
                storage.check_campaign_budget(root, jobs, cache, 1, 1 / storage.GIB)

    def test_incomplete_pretrained_is_never_selected_ranked_tested_or_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig()
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, [], {})
            pretrained = {'bad': {'eligible': True, 'score': 0.1, 'kind': 'pretrained'},
                          'good': {'eligible': True, 'score': 0.3, 'kind': 'pretrained'}}
            baseline = {'A0': {'eligible': True, 'score': 0.2, 'kind': 'baseline'}}
            def compare(a, b):
                return {'ok': False, 'why': 'different image IDs'} if 'bad' in (a, b) else {'ok': True, 'ci95': [-0.1, -0.01]}
            with patch.object(scheduler, 'learned_done', return_value=True), \
                    patch.object(scheduler, 'pretrained_entries', return_value=pretrained), \
                    patch.object(scheduler, 'learned_entries', return_value=baseline), \
                    patch.object(scheduler, 'write_json'):
                scheduler.h_select(paths, state, 101, cfg, compare)
            selected = state['selection']
            self.assertEqual(selected['strongest_pretrained'], 'good')
            self.assertIn('bad', selected['ineligible'])
            for field in ('eligible', 'ranking', 'pareto_front'):
                self.assertNotIn('bad', selected.get(field, []))
            self.assertNotIn('bad', (selected['accuracy'], selected['efficiency']))
            self.assertNotIn('test:bad', state['jobs'])
            self.assertFalse(any(j['kind'] == 'export' and j['spec']['tag'] == 'bad' for j in state['jobs'].values()))

    def test_no_paired_coverage_creates_no_reference_test_or_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig()
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, [], {})
            pretrained = {'p': {'eligible': True, 'score': 0.1, 'kind': 'pretrained'}}
            baseline = {'A0': {'eligible': True, 'score': 0.2, 'kind': 'baseline'}}
            with patch.object(scheduler, 'learned_done', return_value=True), \
                    patch.object(scheduler, 'pretrained_entries', return_value=pretrained), \
                    patch.object(scheduler, 'learned_entries', return_value=baseline), \
                    patch.object(scheduler, 'write_json'):
                scheduler.h_select(paths, state, 101, cfg, None)
            self.assertIsNone(state['selection']['strongest_pretrained'])
            self.assertIsNone(state['selection']['accuracy'])
            self.assertFalse(any(j['kind'] in ('test', 'export') for j in state['jobs'].values()))

    def test_single_gpu_priorities_keep_baselines_ahead_of_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig()
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, ['moge3_vitl'], {})
            scheduler.h_start(paths, state, 100)
            jobs = state['jobs']
            self.assertGreater(jobs['eval:A0']['prio'], jobs['bench:moge2_vitb_normal']['prio'])
            self.assertTrue(all(j['prio'] > jobs['train:A1']['prio'] for j in jobs.values() if j['kind'] == 'bench'))
            jobs['bench:moge3_vitl']['state'] = 'done'
            state['bench']['moge3_vitl'] = {'profile': {'ok': True}}
            scheduler.h_teacher(paths, state, 101, cfg)
            shards = [j for j in jobs.values() if j['kind'] == 'teacher']
            self.assertEqual(len(shards), 2)
            self.assertTrue(all(j['prio'] < jobs['train:A1']['prio'] for j in shards))

    def test_one_to_two_gpus_without_restarting_the_first_job(self):
        handlers = {name: DEFAULT for name in ('h_start', 'h_teacher', 'h_stage2', 'h_stage3', 'h_stage4', 'h_stage5', 'h_select', 'h_finish')}
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(scheduler, **handlers), \
                patch.object(scheduler, 'v2_claims', return_value={}), patch.object(scheduler, 'v3_claims', return_value={}):
            paths = Paths(Path(tmp))
            start = time.time()
            state = scheduler.new_state(paths, config.CampaignConfig(), config.StepPlan(), start, [], {})
            scheduler.add_job(state, 'bench', 'first', start, prio=2)
            scheduler.add_job(state, 'bench', 'second', start, prio=1)
            supervisor = scheduler.Supervisor(paths)
            with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_BUSY, FOREIGN_PROCESS)):
                first_observation = supervisor.observe(state)
            first_effects = scheduler.decide(paths, state, first_observation, start + 1)
            self.assertEqual([(e['op'], e['job'], e['gpu']) for e in first_effects], [('spawn', 'bench:first', 1)])
            token = state['jobs']['bench:first']['launch_token']
            with patch('depthModelMax.v4.gpu.subprocess.run', side_effect=answers(INVENTORY_FREE, '')):
                second_observation = supervisor.observe(state)
            second_effects = scheduler.decide(paths, state, second_observation, start + 2)
            self.assertEqual([(e['op'], e['job'], e['gpu']) for e in second_effects], [('spawn', 'bench:second', 0)])
            self.assertEqual(state['jobs']['bench:first']['state'], 'running')
            self.assertEqual(state['jobs']['bench:first']['gpu'], 1)
            self.assertEqual(state['jobs']['bench:first']['launch_token'], token)
            self.assertEqual(state['jobs']['bench:first']['attempts'], 1)

    def test_busy_requeues_do_not_consume_attempts_or_fail_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig(max_attempts=3)
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, [], {})
            scheduler.add_job(state, 'train', 'A1', 100, cid='A1')
            job = state['jobs']['train:A1']
            scheduler.set_cand(state, 'A1', 'training')
            for count in range(5):
                job.update(state='running', gpu=1, attempts=1, started_ts=100 + count * 40)
                state['gpus']['1']['job'] = job['id']
                scheduler.on_finished(state, job['id'], EXIT_GPU_BUSY, None, 101 + count * 40, cfg)
                self.assertEqual((job['state'], job['attempts']), ('queued', 0))
                self.assertEqual(state['candidates']['A1']['status'], 'training')
            self.assertEqual(job['busy_requeues'], 5)
            self.assertEqual(job['gpu_seconds'], 0)

    def test_restarted_supervisor_recovers_only_matching_busy_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig(max_attempts=3)
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, [], {})
            scheduler.add_job(state, 'train', 'A1', 100, cid='A1')
            job = state['jobs']['train:A1']
            job.update(state='running', gpu=1, pid=42, attempts=3, started_ts=100, launch_token='current')
            state['gpus']['1']['job'] = job['id']
            scheduler.set_cand(state, 'A1', 'training')
            directory = paths.job('train_A1')
            directory.mkdir(parents=True)
            (directory / 'launch-current.json').write_text(json.dumps({
                'token': 'current', 'identity': {'pid': 42, 'boot_id': 'boot', 'start_ticks': 1}}))
            failure = {'exit_code': EXIT_GPU_BUSY, 'message': 'foreign process on GPU', 'launch_token': 'previous'}
            (directory / 'failure.json').write_text(json.dumps(failure))
            supervisor = scheduler.Supervisor(paths)
            with patch.object(lifecycle, 'linux_identity', return_value=None), \
                    patch.object(lifecycle, 'group_alive', return_value=False), \
                    patch.object(scheduler, 'v2_claims', return_value={}), \
                    patch.object(scheduler, 'v3_claims', return_value={}), \
                    patch.object(gpu, 'snapshot', return_value={
                        0: {'status': 'free', 'reason': 'free'}, 1: {'status': 'free', 'reason': 'free'}}):
                stale = supervisor.observe(state)['finished'][job['id']]
                self.assertIsNone(stale['exit_code'])
                failure['launch_token'] = 'current'
                (directory / 'failure.json').write_text(json.dumps(failure))
                recovered = supervisor.observe(state)['finished'][job['id']]
            self.assertEqual(recovered['exit_code'], EXIT_GPU_BUSY)
            scheduler.on_finished(state, job['id'], recovered['exit_code'], recovered['result'], 200, cfg)
            self.assertEqual((job['state'], job['attempts']), ('queued', 2))
            self.assertEqual(state['candidates']['A1']['status'], 'training')
            self.assertIn('foreign process', job['note'])

    def test_single_gpu_step_and_overhead_planning(self):
        single = plan.plan_steps(18 * 3600, {}, concurrency=1)
        dual = plan.plan_steps(18 * 3600, {}, concurrency=2)
        self.assertLess(single.stage2, dual.stage2)
        self.assertLess(single.stage4, dual.stage4)
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(budget_hours=20.0, reserve_hours=1.75, max_download_gb=150,
                                      max_checkpoint_gb=120, max_teacher_cache_gb=60, gpus='0,1', seed=0)
            state = cli._plan_commit(Paths(Path(tmp)), args, {})
            legacy_models = tuple(registry.REGISTRY)
            campaign_config = config.CampaignConfig
            with patch.object(config, 'CampaignConfig', side_effect=lambda **kw: campaign_config(
                    **kw, enabled_models=legacy_models, benchmark_candidates=legacy_models)):
                legacy_state = cli._plan_commit(Paths(Path(tmp)), args, {})
        self.assertEqual(state['plan']['planning_gpu_concurrency'], 1)
        self.assertEqual(legacy_state['plan']['planning_gpu_concurrency'], 1)
        self.assertGreater(legacy_state['plan']['overhead_estimate_h'], 3)
        self.assertGreater(legacy_state['plan']['overhead_estimate_h'], state['plan']['overhead_estimate_h'])

    def test_time_limited_selection_preserves_fallback_and_prioritizes_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = Paths(Path(tmp))
            cfg = config.CampaignConfig()
            state = scheduler.new_state(paths, cfg, config.StepPlan(), 100, [], {})
            scheduler.add_job(state, 'train', 'A2', 100, cid='A2')
            entry = {'eligible': True, 'score': 0.2, 'kind': 'baseline'}
            with patch.object(scheduler, 'learned_done', return_value=False), \
                    patch.object(scheduler, 'pretrained_entries', return_value={}), \
                    patch.object(scheduler, 'learned_entries', return_value={'A0': entry}), \
                    patch.object(scheduler, 'write_json'):
                scheduler.h_select(paths, state, state['select_by_ts'], cfg, None)
            self.assertTrue(state['time_limited'])
            self.assertEqual(state['jobs']['train:A2']['state'], 'cancelled')
            self.assertEqual(state['selection']['accuracy'], 'A0')
            self.assertGreater(state['jobs']['export:accuracy:A0']['prio'], state['jobs']['test:A0']['prio'])
            self.assertEqual(state['jobs']['export:accuracy:A0']['deps'], ['test:A0'])

    def test_unattributable_process_group_is_never_safe_to_retry_or_signal(self):
        job = {'launch_token': 'token', 'pid': 42, 'started_ts': 100}
        receipt = {'token': 'token', 'identity': {'pid': 42, 'start_ticks': 1, 'boot_id': 'boot'}}
        with patch('depthModelMax.v4.lifecycle.os.killpg', side_effect=PermissionError):
            exists = lifecycle.group_alive(42)
        self.assertTrue(exists)
        self.assertEqual(lifecycle.reconcile_launch(job, receipt, None, exists, 500), 'uncertain')
