"""Distributed regression tests for the NCCL-timeout fix and 2-GPU -> 1-GPU resume. WORKSTATION ONLY.

Skipped unless MAX_RUN_DIST_TESTS=1 (``./scripts/max validate`` sets it). They spawn processes, build tiny
models, and run real optimizer steps, so they are not meant for a laptop.

  MAX_RUN_DIST_TESTS=1 python -m unittest depthModelMax.v2.tests.test_distributed -v

1. Collective-level tests (2 CPU processes, gloo, 60 s timeout so a regression fails instead of hanging):
   * ranks with different smoke-test timings end up with one identical schedule (slowest rank, broadcast);
   * ranks whose stage lengths differ (the original bug) both raise RankDesync on the first step;
   * per-rank clocks that cross the time budget / checkpoint interval at different steps still stop and save
     at the same step on every rank (rank 0 decides).
2. End-to-end trainer test on a tiny synthetic NYU cache, through torchrun:
   * 2 processes train through the stage 2 -> 3 transition (with validation at the stage end and a checkpoint
     every step), then finish;
   * a second 2-process run stops at its time budget, and is resumed on ONE process with a new budget:
     global batch kept (accum doubled), resume point hard-linked, run finishes.
   Uses the GPUs when at least two are free, otherwise CPU/gloo (same code paths apart from the backend).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ENABLED = os.environ.get('MAX_RUN_DIST_TESTS') == '1'
REPO = Path(__file__).resolve().parents[3]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, scenario: str, out: str) -> None:
    import datetime
    import torch
    import torch.distributed as dist
    from depthModelMax.v2 import train as T
    from depthModelMax.v2.schedule import plan_schedule, schedule_fingerprint
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    dist.init_process_group('gloo', rank=rank, world_size=world, timeout=datetime.timedelta(seconds=60))
    dev = torch.device('cpu')
    result: dict = {'rank': rank}
    try:
        if scenario == 'schedule':
            local = {2: 0.7071 if rank == 0 else 0.7069, 3: 1.0791 if rank == 0 else 1.0790}
            slow = {st: {'step_s': T.all_max(t, dev)} for st, t in local.items()}
            planned = plan_schedule(slow, 40, 0.12, 16) if rank == 0 else None
            sched = T.broadcast_object(planned)
            T.agree(dev, match=schedule_fingerprint(sched))
            result['fingerprint'] = list(schedule_fingerprint(sched))
        elif scenario == 'desync':
            stage_steps = 100 + rank          # what per-rank schedules did
            try:
                T.agree(dev, match=(1, 2, stage_steps, 0, 0), any_rank=(False,), rank0=(False, False))
                result['raised'] = False
            except T.RankDesync as error:
                result['raised'] = True
                result['message'] = str(error)
        elif scenario == 'clocks':
            # rank 1's clock runs ahead; only rank 0's decides. Gradient-like all-reduces in between.
            budget, stop_at, saves = 10.0, None, []
            for step in range(1, 30):
                g = torch.ones(1000)
                dist.all_reduce(g)                                # stands in for DDP gradient buckets
                now = step * 0.5 + (3.0 if rank == 1 else 0.0)
                (stop,), (budget_hit, ckpt_due) = T.agree(dev, match=(step, 2, 100, 0, 0), any_rank=(False,),
                                                          rank0=(now > budget, step % 7 == (0 if rank == 0 else 3)))
                if ckpt_due:
                    saves.append(step)
                    dist.barrier()                                # what save() does
                if budget_hit:
                    stop_at = step
                    dist.barrier()
                    break
            result.update(stop_at=stop_at, saves=saves)
    finally:
        Path(out, f'{scenario}_{rank}.json').write_text(json.dumps(result))
        dist.destroy_process_group()


@unittest.skipUnless(ENABLED, 'set MAX_RUN_DIST_TESTS=1 (workstation only)')
class CollectiveTests(unittest.TestCase):
    def run_scenario(self, scenario: str) -> list[dict]:
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(_worker, args=(2, _free_port(), scenario, d), nprocs=2, join=True)
            return [json.loads(Path(d, f'{scenario}_{r}.json').read_text()) for r in range(2)]

    def test_one_schedule_for_all_ranks(self):
        a, b = self.run_scenario('schedule')
        self.assertEqual(a['fingerprint'], b['fingerprint'])

    def test_disagreeing_stage_length_is_detected_on_every_rank(self):
        a, b = self.run_scenario('desync')
        self.assertTrue(a['raised'] and b['raised'], (a, b))
        self.assertIn('ranks disagree', a['message'])

    def test_rank_local_clocks_do_not_split_decisions(self):
        a, b = self.run_scenario('clocks')
        self.assertEqual(a['stop_at'], 21)                       # rank 0: 21 * 0.5 > 10
        self.assertEqual((a['stop_at'], a['saves']), (b['stop_at'], b['saves']))
        self.assertEqual(a['saves'], [7, 14])


def _fake_nyu_cache(root: Path) -> Path:
    """Tiny NYU-format caches (train 32x48, test 48x64) built by the real preparation code from a fake archive."""
    from depthModelMax.v2.data import nyu
    from depthModelMax.v2.tests.test_v2 import fake_nyu_zip
    legacy = root / 'legacy'
    legacy.mkdir()
    fake_nyu_zip(legacy / 'nyu-depth-png.zip', counts=(24, 4))
    saved = (nyu.LEGACY_ROOTS, nyu.COUNTS, nyu.ARCHIVE_SIZE)
    try:
        nyu.LEGACY_ROOTS = (legacy,)
        nyu.COUNTS = {'train': 24, 'val': 4}
        nyu.ARCHIVE_SIZE = (legacy / 'nyu-depth-png.zip').stat().st_size
        cache = root / 'data'
        nyu.prepare(cache, train_short=32)
    finally:
        nyu.LEGACY_ROOTS, nyu.COUNTS, nyu.ARCHIVE_SIZE = saved
    return cache


@unittest.skipUnless(ENABLED, 'set MAX_RUN_DIST_TESTS=1 (workstation only)')
class TrainerEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = _fake_nyu_cache(cls.root)
        free = 0
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            free = min(torch.cuda.mem_get_info(i)[0] for i in range(2)) / 2**30
        cls.gpu = free > 6
        cls.env = {**os.environ, 'PYTHONPATH': str(REPO), 'OMP_NUM_THREADS': '2'}
        if not cls.gpu:
            cls.env['CUDA_VISIBLE_DEVICES'] = ''

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def trainer(self, run: Path, nproc: int, *extra: str) -> subprocess.CompletedProcess:
        base = ['--run-dir', str(run), '--data-root', str(self.data), '--datasets', 'nyu:1', '--backbone', 'small',
                '--backbone-depth', '2', '--no-pretrained', '--crop', '28x42', '--short-side', '32', '--batch', '2',
                '--workers', '0', '--smoke-steps', '2', '--log-every', '2', '--max-val', '4', '--query-channels', '16',
                '--recovery-queries', '8', '--fit-candidates', '64']
        if not self.gpu:
            base.append('--allow-cpu')
        if nproc > 1:
            cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node', str(nproc),
                   '-m', 'depthModelMax.v2.train', *base, *extra]
        else:
            cmd = [sys.executable, '-m', 'depthModelMax.v2.train', *base, *extra]
        return subprocess.run(cmd, capture_output=True, text=True, env=self.env, cwd=str(REPO), timeout=1800)

    def status(self, run: Path) -> dict:
        return json.loads((run / 'status.json').read_text())

    def test_two_ranks_cross_the_stage_transition(self):
        run = self.root / 'two'
        r = self.trainer(run, 2, '--stage2-steps', '4', '--stage3-steps', '4', '--val-every', '3',
                         '--ckpt-every-min', '0', '--hours', '5')
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-4000:])
        self.assertEqual(self.status(run)['state'], 'finished')
        side = json.loads((run / 'checkpoints' / 'latest.json').read_text())
        self.assertEqual((side['step'], side['world']), (8, 2))
        vals = [json.loads(x) for x in (run / 'logs' / 'validation.jsonl').read_text().splitlines()]
        self.assertIn(4, [v['step'] for v in vals])              # validation at the end of stage 2 on both ranks
        self.assertIn('schedule', r.stdout)

    def test_budget_stop_then_resume_on_one_process(self):
        run = self.root / 'budget'
        r = self.trainer(run, 2, '--stage2-steps', '6', '--stage3-steps', '6', '--val-every', '100',
                         '--hours', '0.0001')                    # 0.36 s: stops after the first step
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-4000:])
        st = self.status(run)
        self.assertEqual((st['state'], st.get('reason')), ('stopped', 'time budget reached'))
        stopped_at = json.loads((run / 'checkpoints' / 'latest.json').read_text())['step']
        r = self.trainer(run, 1, '--resume', '--budget-hours', '5')
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-4000:])
        self.assertIn('global batch 4 preserved', r.stdout)      # 2 ranks x 2 -> 1 rank x 2 x accum 2
        self.assertIn('GPU count changed 2 -> 1', r.stdout)
        self.assertEqual(self.status(run)['state'], 'finished')
        side = json.loads((run / 'checkpoints' / 'latest.json').read_text())
        self.assertEqual((side['step'], side['world'], side['step_images']), (12, 1, 4))
        self.assertTrue((run / 'checkpoints' / 'resume_points' / f'step{stopped_at:07d}' / 'latest.pt').is_file())
        resumes = [json.loads(x) for x in (run / 'logs' / 'resumes.jsonl').read_text().splitlines()]
        self.assertEqual((resumes[-1]['saved_world'], resumes[-1]['accum']), (2, 2))
        self.assertAlmostEqual(resumes[-1]['budget_hours'], 5.0)

    def test_bench_writes_no_checkpoint(self):
        run = self.root / 'bench'
        r = self.trainer(run, 1, '--bench', '--smoke-steps', '3', '--global-batch', '4')
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-4000:])
        b = json.loads((run / 'bench.json').read_text())
        self.assertEqual((b['world'], b['accum'], b['step_images']), (1, 2, 4))
        self.assertGreater(b['stages']['2']['img_s'], 0)
        self.assertFalse(any((run / 'checkpoints').iterdir()))


if __name__ == '__main__':
    np.seterr(all='ignore')
    unittest.main()
