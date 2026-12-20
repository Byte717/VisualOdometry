"""Tests for scripts/max (depthModelMax.v2.cli). Standard library only: no torch, no GPU, no network.

  python3 -m unittest depthModelMax.v2.tests.test_cli -v

A fake trainer (a small Python script whose command line looks like the real
one) stands in for torchrun, so launch, status, stop, resume, failure, stale
state, duplicate launches, protected runs, corrupt checkpoints, and export are
exercised end to end in temporary directories. GPU facts are injected with
``_MAX_TEST_PROBE``; the real probe runs in the venv on the workstation.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from depthModelMax.v2 import cli

REPO = Path(__file__).resolve().parents[3]

FAKE_TRAINER = r'''
import json, os, signal, sys, time, zipfile
from pathlib import Path
args = sys.argv[1:]
run = Path(args[args.index('--run-dir') + 1])
mode = os.environ.get('FAKE_MODE', 'loop')
(run / 'checkpoints').mkdir(parents=True, exist_ok=True)
(run / 'logs').mkdir(parents=True, exist_ok=True)
stop = {'flag': False}
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('flag', True))
def status(state, step, **kw):
    tmp = run / 'status.json.tmp'
    tmp.write_text(json.dumps({'state': state, 'step': step, 'total_steps': 1000, 'pid': os.getpid(), **kw}))
    os.replace(tmp, run / 'status.json')
def save(step):
    tmp = run / 'checkpoints' / 'latest.pt.tmp'
    with zipfile.ZipFile(tmp, 'w') as z:
        z.writestr('archive/data.pkl', b'x' * 100)
    if (run / 'checkpoints' / 'latest.pt').exists():
        os.replace(run / 'checkpoints' / 'latest.pt', run / 'checkpoints' / 'latest.prev.pt')
    os.replace(tmp, run / 'checkpoints' / 'latest.pt')
    (run / 'checkpoints' / 'latest.json').write_text(json.dumps({'step': step, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}))
print('fake trainer', args, 'resume' if '--resume' in args else 'new', flush=True)
status('starting', 0)
if '--bench' in args:
    world = int(os.environ.get('FAKE_WORLD', '1'))
    (run / 'bench.json').write_text(json.dumps({'world': world, 'accum': 2, 'step_images': 16, 'stages': {
        '2': {'step_s': 0.7, 'img_s': 22.8, 'peak_gib': 9.0, 'local_step_s': 0.7},
        '3': {'step_s': 1.1, 'img_s': 14.5, 'peak_gib': 17.0, 'local_step_s': 1.1}}}))
    status('finished', 0, bench=True)
    sys.exit(0)
if mode == 'fail':
    print('Traceback (most recent call last):\n  File "train.py", line 1\nRuntimeError: CUDA error: out of memory', flush=True)
    sys.exit(3)
step = 0
while True:
    step += 1
    (run / 'heartbeat').touch()
    with open(run / 'logs' / 'metrics.jsonl', 'a') as f:
        f.write(json.dumps({'step': step, 'total': 1.0 / step, 'l1log': 0.5, 'time': 'now'}) + '\n')
    status('training', step)
    if step == 3:
        save(step)
        with open(run / 'logs' / 'validation.jsonl', 'a') as f:
            f.write(json.dumps({'step': 3, 'score': 0.2, 'nyu': {'abs_rel': 0.2, 'd1': 0.7, 'rmse': 0.5}}) + '\n')
    if mode == 'finish' and step >= 5:
        status('finished', step)
        sys.exit(0)
    if stop['flag'] or (run / 'STOP').exists():
        status('stopping', step)
        save(step)
        status('stopped', step, reason='stop requested')
        sys.exit(0)
    time.sleep(0.05)
'''


def fake_ckpt(path: Path, payload: bytes = b'weights') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('archive/data.pkl', payload)


NVSMI = ('0, NVIDIA GeForce RTX 3090, GPU-aaaa0000-0000-0000-0000-000000000000, 3, 10, 24576, 35, 30.5, 350.00\n'
         '1, NVIDIA GeForce RTX 3090, GPU-bbbb1111-1111-1111-1111-111111111111, 97, 21000, 24576, 71, 305.2, 350.00\n')


def healthy_facts(n=2, free=23.0) -> dict:
    return {'python': sys.executable, 'torch': '2.9.1+cu128', 'torch_cuda': '12.8', 'torchvision': '0.24.1+cu128',
            'driver_cuda': '12.8', 'driver': '570.86', 'cuda_available': True, 'device_count': n, 'gpu_processes': [],
            'devices': [{'index': i, 'name': 'NVIDIA GeForce RTX 3090', 'total_gib': 24.0, 'free_gib': free,
                         'compute_ok': True, 'bf16': True} for i in range(n)]}


class PureLogicTests(unittest.TestCase):
    def test_preflight_accepts_two_healthy_gpus(self):
        self.assertEqual(cli.preflight_problems(healthy_facts(), 2, 18, None, False), [])

    def test_preflight_refusals(self):
        cases = {
            'missing torch': ({'python': 'x', 'torch_error': 'ModuleNotFoundError'}, 'cannot be imported'),
            'cpu build': ({**healthy_facts(), 'torch_cuda': None}, 'CPU-only'),
            'old driver': ({**healthy_facts(), 'driver_cuda': '12.4'}, 'driver supports CUDA 12.4'),
            'no driver': ({**healthy_facts(), 'driver_cuda': None}, 'nvidia-smi'),
            'no cuda': ({**healthy_facts(), 'cuda_available': False, 'device_count': 0}, 'is_available() is False'),
            'one gpu': (healthy_facts(n=1), '2 GPUs expected but 1 visible'),
            'busy gpu': (healthy_facts(free=3.0), 'needs about 18 GiB'),
            'broken gpu': ({**healthy_facts(), 'devices': [{'index': 0, 'compute_ok': False, 'error': 'CUDA error'},
                                                           healthy_facts()['devices'][1]]}, 'allocation/matmul'),
        }
        for name, (facts, needle) in cases.items():
            problems = cli.preflight_problems(facts, 2, 18, None, False)
            self.assertTrue(any(needle in p for p in problems), f'{name}: {problems}')

    def test_preflight_checks_physical_identity_and_only_the_selected_gpu(self):
        facts = healthy_facts(n=1)
        facts['devices'][0]['uuid'] = 'bbbb1111'
        facts['gpu_processes'] = ['GPU-aaaa0000, 4242, python, 21000 MiB']                 # the OTHER GPU's run
        self.assertEqual(cli.preflight_problems(facts, 1, 18, None, False, ['GPU-BBBB1111'], [1]), [])
        wrong = cli.preflight_problems(facts, 1, 18, None, False, ['cccc2222'], [1])
        self.assertTrue(any('not the requested physical GPU 1' in p for p in wrong), wrong)
        tight = cli.preflight_problems(facts, 1, 23.5, None, False, ['bbbb1111'], [1])
        self.assertTrue(any('GPU 1 (' in p and '4242' not in p for p in tight), tight)

    def test_nvidia_inventory_parsing(self):
        import tempfile as tf
        with tf.NamedTemporaryFile('w', suffix='.csv', delete=False) as f:
            f.write(NVSMI.replace('30.5', '[N/A]'))
        old = os.environ.get('_MAX_TEST_NVSMI')
        os.environ['_MAX_TEST_NVSMI'] = f.name
        try:
            inv = cli.nvidia_inventory()
        finally:
            os.environ.pop('_MAX_TEST_NVSMI') if old is None else os.environ.__setitem__('_MAX_TEST_NVSMI', old)
            os.unlink(f.name)
        self.assertEqual([g['index'] for g in inv], [0, 1])
        self.assertEqual(inv[1]['uuid'], 'bbbb1111-1111-1111-1111-111111111111')
        self.assertIsNone(inv[0]['power'])
        self.assertEqual(inv[1]['util'], 97.0)
        self.assertEqual(cli.parse_gpu_ids('0, 1'), [0, 1])

    def test_preflight_detects_replaced_torch_and_cpu_mode(self):
        facts = {**healthy_facts(), 'torch': '2.14.1+cu130'}
        problems = cli.preflight_problems(facts, 2, 18, {'torch': '2.9.1+cu128'}, False)
        self.assertTrue(any('not the verified environment' in p for p in problems), problems)
        # also without any setup record: the pinned CUDA 12.8 build is required (CUDA 13 venv refused)
        cu130 = {**healthy_facts(), 'torch': '2.14.1+cu130', 'torch_cuda': '13.0', 'python': '/home/u/vo_max/venv/bin/python'}
        problems = cli.preflight_problems(cu130, 2, 18, None, False)
        self.assertTrue(any('expected 2.9.1+cu128' in p and 'venv-cu128' in p for p in problems), problems)
        self.assertTrue(any('driver supports CUDA 12.8' in p for p in problems), problems)
        self.assertEqual(cli.preflight_problems({**healthy_facts(0), 'cuda_available': False}, 1, 18, None, True), [])

    def test_environment_verification(self):
        reqs = {'timm': '1.0.22', 'numpy': '2.2.6', 'opencv-python-headless': '4.12.0.88'}
        good = {'torch': '2.9.1+cu128', 'torchvision': '0.24.1+cu128', 'torch_cuda': '12.8', 'timm': '1.0.22',
                'numpy': '2.2.6', 'cv2': '4.12.0', 'pip_check': [0, 'No broken requirements found.']}
        self.assertEqual(cli.env_problems(good, cli.PINS, reqs), [])
        bad = {**good, 'torch': '2.14.1+cu130', 'torch_cuda': '13.0', 'pip_check': [1, 'torchvision has requirement torch==2.9.1']}
        problems = cli.env_problems(bad, cli.PINS, reqs)
        self.assertTrue(any('torch is 2.14.1+cu130, expected 2.9.1+cu128' in p for p in problems), problems)
        self.assertTrue(any('pip check' in p for p in problems))
        self.assertTrue(any('CUDA 13.0' in p for p in problems))

    def test_checkpoint_integrity_and_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            ck = run / 'checkpoints'
            fake_ckpt(ck / 'latest.prev.pt')
            fake_ckpt(ck / 'latest.pt', b'y' * 5000)
            data = (ck / 'latest.pt').read_bytes()
            (ck / 'latest.pt').write_bytes(data[:len(data) // 2])          # interrupted write
            self.assertFalse(cli.checkpoint_ok(ck / 'latest.pt')[0])
            path, notes = cli.resumable_checkpoint(run)
            self.assertEqual(path.name, 'latest.prev.pt')
            self.assertTrue(notes and 'truncated' in notes[0])
            (ck / 'latest.prev.pt').write_bytes(b'garbage')
            self.assertIsNone(cli.resumable_checkpoint(run)[0])

    def test_signature_comparison(self):
        same = cli.compare_signatures({'a': [1, 2]}, {'a': [1, 2]})
        self.assertTrue(same['compatible'])
        diff = cli.compare_signatures({'head_out.weight': [1, 64, 3, 3], 'b': [3]}, {'query.out.weight': [1, 96, 1, 1], 'b': [4]})
        self.assertFalse(diff['compatible'])
        self.assertEqual(diff['counts'], [1, 1, 1])

    def test_run_names(self):
        with self.assertRaises(SystemExit):
            cli.run_path(cli.Paths(), '../teacher_v2')
        self.assertTrue(cli.protected('teacher_v2'))


class CliEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name) / 'vo_max'
        (self.home / 'runs').mkdir(parents=True)
        fake = Path(self.tmp.name) / 'fake_trainer.py'
        fake.write_text(FAKE_TRAINER)
        self.probe = Path(self.tmp.name) / 'probe.json'
        self.probe.write_text(json.dumps(healthy_facts()))
        self.nvsmi = Path(self.tmp.name) / 'nvsmi.csv'
        self.nvsmi.write_text(NVSMI)          # a fixed two-GPU inventory, also on the workstation
        self.env = {**os.environ, 'MAX_HOME': str(self.home), 'PYTHONPATH': str(REPO), '_MAX_TEST_PROBE': str(self.probe),
                    '_MAX_TEST_TRAINER': json.dumps([sys.executable, str(fake), 'depthModelMax.v2.train']),
                    'MAX_VENV': str(self.home / 'no_venv'), '_MAX_TEST_NVSMI': str(self.nvsmi)}
        self.env.pop('MAX_RUNS', None)
        self.env.pop('MAX_DATA', None)

    def tearDown(self):
        for run in (self.home / 'runs').iterdir():
            for pid in cli.trainer_pids(run):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.tmp.cleanup()

    def max(self, *args, env=None, timeout=60):
        return subprocess.run([sys.executable, '-m', 'depthModelMax.v2.cli', *args], capture_output=True, text=True,
                              env={**self.env, **(env or {})}, cwd=str(REPO), timeout=timeout)

    def wait_state(self, name, states, timeout=20):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.max('status', '--run', name).stdout
            if any(f'[{s}' in st for s in states):
                return st
            time.sleep(0.2)
        self.fail(f'{name} never reached {states}: {st}')

    def test_help_lists_every_command(self):
        out = self.max('help').stdout
        for c in ('setup', 'data', 'train --run', 'status', 'stop', 'resume', 'export', 'logs', 'profile', 'eval',
                  'validate', 'ablate', 'bench', '--gpus 1', '--hours H', 'watch', '--gpu-id 1'):
            self.assertIn(c, out)

    def test_gpu_checks_refuse_before_anything_starts(self):
        for facts, needle in ((healthy_facts(n=1), '2 GPUs expected'), ({'python': 'x', 'torch_error': 'No module named torch'}, 'cannot be imported'),
                              (healthy_facts(free=2.0), 'GiB free')):
            self.probe.write_text(json.dumps(facts))
            r = self.max('train', '--run', 'gpu_test', '--init-from', 'none')
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn('refusing to start', r.stdout)
            self.assertIn(needle, r.stdout)
            self.assertFalse((self.home / 'runs' / 'gpu_test' / 'run_state.json').exists())   # nothing was launched

    def test_train_status_duplicate_stop_resume_finish(self):
        r = self.max('train', '--run', 'q1', '--init-from', 'none')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        st = self.wait_state('q1', ['RUNNING'])
        self.assertIn('progressing', st)
        dup = self.max('train', '--run', 'q1', '--init-from', 'none')
        self.assertNotEqual(dup.returncode, 0)
        self.assertTrue('already running' in dup.stderr or 'already has checkpoints' in dup.stderr, dup.stderr)
        self.assertNotEqual(self.max('resume', '--run', 'q1').returncode, 0)          # cannot resume a live run
        t0 = time.time()
        stop = self.max('stop', '--run', 'q1', '--wait', '30')
        self.assertEqual(stop.returncode, 0, stop.stdout + stop.stderr)
        self.assertLess(time.time() - t0, 15)
        st = self.max('status', '--run', 'q1').stdout
        self.assertIn('[STOPPED', st)
        self.assertIn('last good: latest.pt', st)
        self.assertFalse((self.home / 'runs' / 'q1' / 'STOP').exists())              # no stale stop request
        again = self.max('train', '--run', 'q1')
        self.assertNotEqual(again.returncode, 0)
        self.assertIn('never overwritten', again.stderr)
        r = self.max('resume', '--run', 'q1', env={'FAKE_MODE': 'finish', '_MAX_TEST_RESUME_CHECK': json.dumps(
            {'compatible': True, 'head': 'query', 'backbone': 'large', 'step': 3, 'code_version': 'v2-query-1'})})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        st = self.wait_state('q1', ['FINISHED'])
        job = json.loads(sorted((self.home / 'runs' / 'q1' / 'launches').glob('*-resume.json'))[-1].read_text())
        self.assertIn('--resume', job['cmd'])
        self.assertNotIn('--init-from', job['cmd'])
        listing = self.max('status').stdout
        self.assertIn('q1', listing)

    def test_multi_gpu_env_and_one_gpu_resume_with_new_budget(self):
        r = self.max('train', '--run', 'qt', '--init-from', 'none')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.wait_state('qt', ['RUNNING'])
        job = json.loads(sorted((self.home / 'runs' / 'qt' / 'launches').glob('*-train.json'))[-1].read_text())
        self.assertEqual(job['gpus'], 2)
        self.assertEqual(job['env'].get('TORCH_NCCL_DUMP_ON_TIMEOUT'), '1')          # flight recorder on timeouts
        self.assertIn('nccl_trace_rank_', job['env']['TORCH_FR_DUMP_TEMP_FILE'])
        self.assertEqual(self.max('stop', '--run', 'qt', '--wait', '30').returncode, 0)
        facts = {'compatible': True, 'head': 'query', 'backbone': 'large', 'step': 25296, 'code_version': 'v2-query-1',
                 'stage': 2, 'step_in_stage': 25296, 'stage2_steps': 27600, 'stage3_steps': 106000, 'step_images': 16,
                 'world': 2, 'batch': 4, 'accum': 2, 'elapsed_hours': 5.1, 'budget_hours': 40.0,
                 'step_s': {'2': 0.7, '3': 1.1}}
        self.probe.write_text(json.dumps(healthy_facts(n=1)))                           # only one GPU free now
        r = self.max('resume', '--run', 'qt', '--gpus', '1', '--hours', '75',
                     env={'FAKE_MODE': 'finish', '_MAX_TEST_RESUME_CHECK': json.dumps(facts)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('accum -> 4', r.stdout)                                           # global batch 16 kept
        self.assertIn('new total 75', r.stdout)
        self.assertIn('rough estimate on 1 GPU', r.stdout)
        self.wait_state('qt', ['FINISHED'])
        job = json.loads(sorted((self.home / 'runs' / 'qt' / 'launches').glob('*-resume.json'))[-1].read_text())
        self.assertEqual(job['gpus'], 1)
        self.assertFalse(any(k.startswith('TORCH_NCCL') for k in job['env']))           # no NCCL on one GPU
        self.assertEqual(job['env']['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(job['gpu_ids'], [0])
        args = job['trainer_args']
        self.assertEqual(args[args.index('--budget-hours') + 1], '75.0')
        self.assertIn('--resume', args)

    def test_one_gpu_resume_without_budget_change_warns_when_it_cannot_finish(self):
        run = self.home / 'runs' / 'qt2'
        fake_ckpt(run / 'checkpoints' / 'latest.pt')
        facts = {'compatible': True, 'head': 'query', 'backbone': 'large', 'step': 25296, 'stage': 2,
                 'step_in_stage': 25296, 'stage2_steps': 27600, 'stage3_steps': 106000, 'step_images': 16, 'world': 2,
                 'batch': 4, 'accum': 2, 'elapsed_hours': 5.1, 'budget_hours': 40.0, 'step_s': {'2': 0.7, '3': 1.1}}
        r = self.max('resume', '--run', 'qt2', '--gpus', '1', env={'FAKE_MODE': 'finish',
                                                                   '_MAX_TEST_RESUME_CHECK': json.dumps(facts)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('does NOT fit', r.stdout)
        self.assertIn('--hours', r.stdout)
        self.wait_state('qt2', ['FINISHED'])
        job = json.loads(sorted((run / 'launches').glob('*-resume.json'))[-1].read_text())
        self.assertNotIn('--budget-hours', job['trainer_args'])                         # saved budget kept

    def test_two_independent_runs_on_separate_gpus(self):
        r = self.max('train', '--run', 'orig', '--gpus', '1', '--gpu-id', '1', '--init-from', 'none')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('physical GPU 1', r.stdout)
        self.wait_state('orig', ['RUNNING'])
        job = json.loads(next((self.home / 'runs' / 'orig' / 'launches').glob('*-train.json')).read_text())
        env = job['env']
        self.assertEqual((env['CUDA_DEVICE_ORDER'], env['CUDA_VISIBLE_DEVICES'], env['MAX_GPU_IDS']), ('PCI_BUS_ID', '1', '1'))
        self.assertEqual(env['MAX_GPU_UUIDS'], 'bbbb1111-1111-1111-1111-111111111111')
        self.assertIn('--workers', job['trainer_args'])                                   # CPU shared with another run
        state = json.loads((self.home / 'runs' / 'orig' / 'run_state.json').read_text())
        self.assertEqual(state['gpu_ids'], [1])
        self.assertNotIn('CUDA_VISIBLE_DEVICES=', ' '.join(job['cmd']))
        same = self.max('train', '--run', 'exp', '--gpus', '1', '--gpu-id', '1', '--init-from', 'none')
        self.assertNotEqual(same.returncode, 0)
        self.assertIn('physical GPU 1 is used by run orig', same.stderr)
        guess = self.max('train', '--run', 'exp', '--gpus', '1', '--init-from', 'none')
        self.assertNotEqual(guess.returncode, 0)
        self.assertIn('choose explicitly with --gpu-id (free: 0)', guess.stderr)
        both = self.max('train', '--run', 'exp', '--gpus', '2', '--init-from', 'none')
        self.assertNotEqual(both.returncode, 0)                                          # 2 GPUs would include GPU 1
        r = self.max('train', '--run', 'exp', '--gpus', '1', '--gpu-id', '0', '--init-from', 'none', '--preset', 'improved')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.wait_state('exp', ['RUNNING'])
        job = json.loads(next((self.home / 'runs' / 'exp' / 'launches').glob('*-train.json')).read_text())
        self.assertEqual(job['env']['CUDA_VISIBLE_DEVICES'], '0')
        args = job['trainer_args']
        for opt in ('--scale-aug', '--stage3-lr-scale', '--llrd', '--global-batch'):
            self.assertIn(opt, args)
        self.assertNotIn('--canonical-focal', args)
        st = self.max('status', '--run', 'exp').stdout
        self.assertIn('gpu      physical 0', st)
        busy = self.max('data')
        self.assertNotEqual(busy.returncode, 0)
        self.assertIn('runs are training from these caches', busy.stderr)
        self.assertEqual(self.max('stop', '--run', 'orig', '--wait', '30').returncode, 0)  # one stops ...
        self.assertIn('[RUNNING', self.max('status', '--run', 'exp').stdout)              # ... the other keeps going
        r = self.max('resume', '--run', 'orig', '--gpus', '1', '--gpu-id', '0', env={'_MAX_TEST_RESUME_CHECK': json.dumps(
            {'compatible': True, 'head': 'query', 'backbone': 'large', 'step': 3})})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('physical GPU 0 is used by run exp', r.stderr)
        self.assertEqual(self.max('stop', '--run', 'exp', '--wait', '30').returncode, 0)

    def test_unknown_gpu_and_mismatched_count_are_refused(self):
        r = self.max('train', '--run', 'x', '--gpus', '1', '--gpu-id', '3', '--init-from', 'none')
        self.assertIn('has GPUs [0, 1]', r.stderr)
        r = self.max('train', '--run', 'x', '--gpus', '2', '--gpu-id', '1', '--init-from', 'none')
        self.assertIn('names 1 GPU(s) but --gpus is 2', r.stderr)
        self.assertFalse((self.home / 'runs' / 'x' / 'run_state.json').exists())

    def test_bench_measures_each_gpu_count_without_touching_runs(self):
        r = self.max('bench', '--gpus', '1', '--gpus', '2', '--steps', '3', '--like', 'absent_run')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('img_s_stage2', r.stdout)
        bench = self.home / 'runs' / 'bench'
        summaries = list(bench.glob('*-summary.json'))
        self.assertEqual(len(summaries), 1)
        rows = json.loads(summaries[0].read_text())['rows']
        self.assertEqual([row['gpus'] for row in rows], [1, 2])
        for d in bench.iterdir():
            if d.is_dir():
                self.assertFalse((d / 'checkpoints').exists() and any((d / 'checkpoints').iterdir()))
                job = json.loads(next((d / 'launches').glob('*-bench.json')).read_text())
                self.assertIn('--bench', job['trainer_args'])

    def test_failed_run_status_explains_recovery(self):
        run = self.home / 'runs' / 'crashed'
        fake_ckpt(run / 'checkpoints' / 'latest.pt')
        (run / 'checkpoints' / 'latest.json').write_text(json.dumps({'step': 25296, 'saved': '2026-11-12 10:00:00'}))
        (run / 'checkpoints' / 'resume_points' / 'step0025296').mkdir(parents=True)
        (run / 'logs').mkdir(parents=True)
        (run / 'logs' / 'nccl_trace_rank_0').write_text('trace')
        (run / 'run_state.json').write_text(json.dumps({'state': 'failed', 'reason': 'trainer exited with code 1'}))
        st = self.max('status', '--run', 'crashed').stdout
        self.assertIn('[FAILED', st)
        self.assertIn('resume --run crashed --gpus 1', st)
        self.assertIn('step0025296', st)
        self.assertIn('nccl_trace_rank_0', st)

    def test_incompatible_resume_explains_init_option(self):
        run = self.home / 'runs' / 'old'
        fake_ckpt(run / 'checkpoints' / 'latest.pt')
        r = self.max('resume', '--run', 'old', env={'_MAX_TEST_RESUME_CHECK': json.dumps(
            {'compatible': False, 'counts': [120, 1, 0], 'missing': ['query.out.weight'], 'unexpected': ['head_out.weight'],
             'shape_mismatch': []})})
        self.assertEqual(r.returncode, 3)
        self.assertIn('exact resume of old is not possible', r.stderr)
        self.assertIn('--init-from old', r.stderr)

    def test_failure_is_reported_with_errors(self):
        r = self.max('train', '--run', 'bad', '--init-from', 'none', env={'FAKE_MODE': 'fail'})
        st = self.wait_state('bad', ['FAILED'])
        self.assertIn('out of memory', st)
        self.assertIn('exited with code 3', st)

    def test_killed_supervisor_is_not_reported_as_running(self):
        self.assertEqual(self.max('train', '--run', 'k1', '--init-from', 'none').returncode, 0)
        self.wait_state('k1', ['RUNNING'])
        rs = json.loads((self.home / 'runs' / 'k1' / 'run_state.json').read_text())
        os.killpg(os.getpgid(rs['supervisor_pid']), signal.SIGKILL)     # supervisor and trainer, like a reboot
        st = self.wait_state('k1', ['FAILED'])
        self.assertIn('gone without recording an outcome', st)
        self.assertEqual(json.loads((self.home / 'runs' / 'k1' / 'run_state.json').read_text())['state'], 'failed')

    def test_protected_run_is_never_written(self):
        run = self.home / 'runs' / 'teacher_v2'
        for name in ('best_infer.pt', 'latest.pt', 'latest.prev.pt'):
            fake_ckpt(run / 'checkpoints' / name, name.encode())
        (run / 'status.json').write_text(json.dumps({'state': 'stopped', 'step': 1650, 'total_steps': 30000}))
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file()}
        self.assertIn('protected', self.max('train', '--run', 'teacher_v2').stderr)
        self.assertIn('protected', self.max('resume', '--run', 'teacher_v2').stderr)
        self.assertIn('STOPPED', self.max('status', '--run', 'teacher_v2').stdout)
        self.assertIn('[protected]', self.max('status').stdout)
        r = self.max('train', '--run', 'from_teacher', env={'FAKE_MODE': 'finish'})            # --init-from auto
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(str(run / 'checkpoints' / 'best_infer.pt'), r.stdout)
        self.wait_state('from_teacher', ['FINISHED'])
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_corrupt_latest_resumes_from_previous(self):
        run = self.home / 'runs' / 'c1'
        fake_ckpt(run / 'checkpoints' / 'latest.prev.pt')
        (run / 'checkpoints' / 'latest.pt').write_bytes(b'PK\x03\x04 truncated')
        r = self.max('resume', '--run', 'c1', env={'FAKE_MODE': 'finish', '_MAX_TEST_RESUME_CHECK': json.dumps(
            {'compatible': True, 'head': 'query', 'backbone': 'large', 'step': 1})})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('latest.pt: unreadable', r.stdout)
        self.assertIn('no launch record', r.stdout)
        self.wait_state('c1', ['FINISHED'])
        job = json.loads(sorted((run / 'launches').glob('*-resume.json'))[-1].read_text())
        self.assertTrue(job['resumed_from'].endswith('latest.prev.pt'))

    def test_partial_state_files_do_not_break_status(self):
        run = self.home / 'runs' / 'p1'
        (run / 'logs').mkdir(parents=True)
        (run / 'run_state.json').write_text('{"state": "runn')
        (run / 'status.json').write_text('')
        r = self.max('status', '--run', 'p1')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('[NOT STARTED', r.stdout)

    def test_export_writes_outside_the_run(self):
        run = self.home / 'runs' / 'e1'
        fake_ckpt(run / 'checkpoints' / 'best_infer.pt')
        fakepy = Path(self.tmp.name) / 'fakepython'
        record = Path(self.tmp.name) / 'export_args.txt'
        fakepy.write_text(f'#!/bin/sh\necho "$@" > {record}\nfor a in "$@"; do last="$a"; done\ntouch "$last"\n')
        fakepy.chmod(0o755)
        r = self.max('export', '--run', 'e1', env={'_MAX_TEST_PYTHON': str(fakepy)})
        self.assertEqual(r.returncode, 0, r.stderr)
        args = record.read_text().split()
        out = Path(args[args.index('--out') + 1])
        self.assertTrue(out.is_relative_to(self.home / 'exports' / 'e1'))
        self.assertEqual(sorted(p.name for p in (run / 'checkpoints').iterdir()), ['best_infer.pt'])
        self.assertNotEqual(self.max('export', '--run', 'missing_run').returncode, 0)

    def test_setup_pins_torch_stack_and_constrains_later_installs(self):
        r = self.max('setup', '--dry-run', '--cpu')
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = [ln for ln in r.stdout.splitlines() if '$ ' in ln]
        torch_line = next(ln for ln in lines if 'torch==2.9.1' in ln)
        self.assertIn('torchvision==0.24.1', torch_line)                 # torchvision comes from the CUDA index too
        self.assertIn('download.pytorch.org/whl/cu128', torch_line)
        req_line = next(ln for ln in lines if 'requirements-max.txt' in ln)
        self.assertIn('-c', req_line.split())                            # later installs cannot replace torch
        self.assertIn('torch-constraints-no_venv.txt', req_line)        # constraints belong to the selected venv
        self.assertLess(lines.index(torch_line), lines.index(req_line))

    def test_data_refuses_concurrent_preparation(self):
        import fcntl
        data = self.home / 'data'
        data.mkdir(parents=True)
        with open(data / '.prepare.lock', 'a+') as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            r = self.max('data')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('another data preparation', r.stderr)

    def test_legacy_venv_is_never_selected(self):
        legacy = self.home / 'venv' / 'bin'
        legacy.mkdir(parents=True)
        (legacy / 'python').write_text('#!/bin/sh\necho legacy-python-used; exit 99\n')
        (legacy / 'python').chmod(0o755)
        env = {k: v for k, v in self.env.items() if k not in ('MAX_VENV', '_MAX_TEST_PROBE')}
        r = subprocess.run([str(REPO / 'scripts' / 'max'), 'help'], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn('legacy-python-used', r.stdout)
        self.assertIn(str(self.home / 'venv-cu128'), r.stdout)
        r = subprocess.run([str(REPO / 'scripts' / 'max'), 'train', '--run', 'x', '--init-from', 'none'],
                           capture_output=True, text=True, env=env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('no environment at', r.stderr)
        self.assertIn('is not used', r.stderr)                          # explains why ~/vo_max/venv was skipped
        self.assertFalse((self.home / 'runs' / 'x' / 'run_state.json').exists())
        good = self.home / 'venv-cu128' / 'bin'
        good.mkdir(parents=True)
        (good / 'python').symlink_to(sys.executable)
        r = subprocess.run([str(REPO / 'scripts' / 'max'), 'help'], capture_output=True, text=True, env=env)
        self.assertIn('venv-cu128 (present)', r.stdout)
        r = subprocess.run([str(REPO / 'scripts' / 'max'), 'help'], capture_output=True, text=True,
                           env={**env, 'MAX_VENV': str(self.home / 'venv')})          # explicit choice is honoured
        self.assertIn('legacy-python-used', r.stdout)

    def test_launcher_script_runs_help(self):
        r = subprocess.run([str(REPO / 'scripts' / 'max'), 'help'], capture_output=True, text=True,
                           env={**self.env, 'MAX_VENV': str(self.home / 'no_venv')})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('Normal workflow', r.stdout)


if __name__ == '__main__':
    unittest.main()
