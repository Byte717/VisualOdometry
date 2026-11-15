"""End-to-end trainer on a synthetic cache with a tiny model (torch, CPU). Lambda only.

Covers: single-process training of all three architectures, validation + best checkpoint, interruption and
resume (step continuity, elapsed time never reset, optimizer/EMA restored), refusal to overwrite a run, run
budget and global deadline stops, extension runs from a finished parent, and the global-batch guard.

    V3_LAMBDA_TESTS=1 python -m unittest depthModelMax.v3.tests.test_train -v
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from depthModelMax.v3.tests._common import lambda_only, tiny_model_overrides, write_synthetic_cache

SHARED = {'datasets': 'nyu:1', 'crop': [56, 70], 'max_val': 3, 'train_probe': 2, 'global_batch': 2, 'pilot_steps': 10_000,
          'val_count': 2, 'warmup': 2, 'stage3_warmup': 2, 'ckpt_minutes': 10_000, 'nyu_guard': 1, 'scale_aug': 0.2}
PLAN = {'total_steps': 6, 'stage2_steps': 2, 'stage3_steps': 4, 'val_every': 2, 'step_marks': [2, 4, 6]}


@lambda_only
class TrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        write_synthetic_cache(cls.root / 'data', n=15)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def train(self, run: str, arch: str = 'geometry', plan=None, *extra) -> int:
        from depthModelMax.v3 import train
        argv = ['--run-dir', str(self.root / run), '--arch', arch, '--data-root', str(self.root / 'data'),
                '--plan', json.dumps(plan or PLAN), '--shared', json.dumps(SHARED),
                '--model', json.dumps(tiny_model_overrides()), '--micro-batch', '1', '--accum', '2', '--workers', '0',
                '--allow-cpu', '--no-pretrained', '--backbone', 'test_tiny', '--log-every', '1', '--no-snapshots', *extra]
        return train.main(argv)

    def status(self, run: str) -> dict:
        return json.loads((self.root / run / 'status.json').read_text())

    def ckpt(self, run: str) -> dict:
        import torch
        return torch.load(self.root / run / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)

    def test_interrupt_resume_continues_without_resetting_time(self):
        self.assertEqual(self.train('geo', 'geometry', None, '--max-steps', '3'), 0)
        st = self.status('geo')
        self.assertEqual((st['state'], st['step']), ('stopped', 3))
        c1 = self.ckpt('geo')
        self.assertEqual(c1['step'], 3)
        e1 = c1['elapsed']
        self.assertGreater(e1, 0)
        with self.assertRaises(SystemExit):                    # never overwrites an existing run
            self.train('geo', 'geometry')
        time.sleep(0.2)
        self.assertEqual(self.train('geo', 'geometry', None, '--resume'), 0)
        st = self.status('geo')
        self.assertEqual((st['state'], st['step']), ('finished', 6))
        c2 = self.ckpt('geo')
        self.assertGreater(c2['elapsed'], e1)                  # elapsed carried over, not reset
        self.assertTrue(c2['optimizer']['state'])
        rows = [json.loads(x) for x in (self.root / 'geo' / 'logs' / 'validation.jsonl').read_text().splitlines()]
        self.assertGreaterEqual(len(rows), 3)
        self.assertEqual(sorted({r['step'] for r in rows})[-1], 6)
        self.assertTrue(all('nyu' in r['splits'] and r['splits']['nyu']['images'] > 0 for r in rows))
        self.assertIn('gate_mean', rows[-1]['splits']['nyu'])
        self.assertIn('nyu', rows[-1]['generalisation_gap'])
        for f in ('best_infer.pt', 'best_infer.json', 'final.pt', 'latest.prev.pt'):
            self.assertTrue((self.root / 'geo' / 'checkpoints' / f).exists(), f)
        from depthModelMax.v3.model import load_inference
        m = load_inference(self.root / 'geo' / 'checkpoints' / 'best_infer.pt')
        self.assertEqual(m.config.arch, 'geometry')
        cfg = json.loads((self.root / 'geo' / 'config.json').read_text())
        self.assertEqual(cfg['zoom_mode'], 'camera')
        self.assertIn('guard_band', cfg['data']['splits']['nyu'])
        # extension: a new run continuing the finished one; the parent is not modified
        parent_mtime = (self.root / 'geo' / 'checkpoints' / 'final.pt').stat().st_mtime
        ext_plan = {'total_steps': 2, 'stage2_steps': 0, 'stage3_steps': 2, 'val_every': 2, 'step_marks': [2]}
        self.assertEqual(self.train('geo_ext', 'geometry', ext_plan, '--extend-from',
                                    str(self.root / 'geo' / 'checkpoints' / 'final.pt')), 0)
        self.assertEqual(self.status('geo_ext')['state'], 'finished')
        self.assertEqual((self.root / 'geo' / 'checkpoints' / 'final.pt').stat().st_mtime, parent_mtime)
        er = [json.loads(x) for x in (self.root / 'geo_ext' / 'logs' / 'validation.jsonl').read_text().splitlines()]
        self.assertEqual(er[-1]['parent_step'], 6)

    def test_direct_and_scale_train(self):
        short = {'total_steps': 2, 'stage2_steps': 1, 'stage3_steps': 1, 'val_every': 2, 'step_marks': [2]}
        for arch in ('direct', 'scale'):
            self.assertEqual(self.train(f'{arch}_run', arch, short), 0)
            self.assertEqual(self.status(f'{arch}_run')['state'], 'finished')
        cfg = json.loads((self.root / 'direct_run' / 'config.json').read_text())
        self.assertEqual((cfg['zoom_mode'], cfg['ablation']), ('camera', None))     # same labels as ScaleDepth

    def test_canonical_zoom_is_a_labelled_ablation(self):
        short = {'total_steps': 1, 'stage2_steps': 1, 'stage3_steps': 0, 'val_every': 1, 'step_marks': [1]}
        self.assertEqual(self.train('abl_run', 'direct', short, '--zoom-mode', 'canonical'), 0)
        cfg = json.loads((self.root / 'abl_run' / 'config.json').read_text())
        self.assertEqual((cfg['zoom_mode'], cfg['ablation']), ('canonical', 'canonical_zoom_relabel'))
        self.assertEqual(self.status('abl_run')['ablation'], 'canonical_zoom_relabel')

    def test_run_budget_and_deadline_stop_cleanly(self):
        self.assertEqual(self.train('budget', 'direct', None, '--budget-hours', '0.0000001'), 0)
        st = self.status('budget')
        self.assertEqual(st['state'], 'stopped')
        self.assertTrue(st['reason'].startswith('budget'))
        self.assertTrue((self.root / 'budget' / 'checkpoints' / 'latest.pt').exists())
        self.assertEqual(self.train('deadline', 'direct', None, '--deadline', str(time.time() - 1)), 0)
        self.assertIn('global deadline', self.status('deadline')['reason'])

    def test_global_batch_is_enforced(self):
        from depthModelMax.v3 import train
        with self.assertRaises(SystemExit):
            train.main(['--run-dir', str(self.root / 'gb'), '--arch', 'direct', '--data-root', str(self.root / 'data'),
                        '--plan', json.dumps(PLAN), '--shared', json.dumps(SHARED), '--model', json.dumps(tiny_model_overrides()),
                        '--micro-batch', '2', '--accum', '2', '--workers', '0', '--allow-cpu', '--no-pretrained',
                        '--backbone', 'test_tiny'])


if __name__ == '__main__':
    unittest.main()
