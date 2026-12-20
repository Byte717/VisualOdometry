"""Physical GPU isolation for parallel single-GPU runs. WORKSTATION ONLY (needs 2 idle GPUs).

Skipped unless MAX_RUN_DIST_TESTS=1 and two CUDA GPUs are visible (``./scripts/max validate`` sets the
variable; it is skipped automatically while training runs occupy the GPUs).

  MAX_RUN_DIST_TESTS=1 ~/vo_max/venv-cu128/bin/python -m unittest depthModelMax.v2.tests.test_gpu_isolation -v

* CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES=N shows exactly physical GPU N (nvidia-smi numbering)
  as cuda:0, verified by UUID, for every GPU;
* the trainer's identity check rejects a wrong expected UUID before doing any work;
* two tiny trainers started at the same time on GPU 0 and GPU 1 (as scripts/max does) both finish, each
  records its own physical GPU, and their run directories stay separate.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v2 import cli

ENABLED = os.environ.get('MAX_RUN_DIST_TESTS') == '1'
REPO = Path(__file__).resolve().parents[3]


def _two_free_gpus() -> bool:
    inv = cli.nvidia_inventory()
    return len(inv) >= 2 and all((g['mem_used_mib'] or 0) < 2048 for g in inv[:2])


def isolated(i: int, uuid: str = '') -> dict:
    return {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(i),
            'MAX_GPU_IDS': str(i), 'MAX_GPU_UUIDS': uuid}


@unittest.skipUnless(ENABLED, 'set MAX_RUN_DIST_TESTS=1 (workstation only)')
class GpuIsolationTests(unittest.TestCase):
    def setUp(self):
        if not _two_free_gpus():
            self.skipTest('needs two idle GPUs (stop training runs first)')
        self.inv = cli.nvidia_inventory()

    def test_each_physical_gpu_is_cuda0_in_its_process(self):
        probe = ('import torch, json; p = torch.cuda.get_device_properties(0); '
                 'print(json.dumps([torch.cuda.device_count(), str(getattr(p, "uuid", ""))]))')
        for g in self.inv[:2]:
            out = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, env=isolated(g['index']),
                                 timeout=120)
            count, uuid = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertEqual(count, 1)
            self.assertEqual(cli.norm_uuid(uuid), g['uuid'], f'physical GPU {g["index"]}')

    def test_trainer_identity_check_rejects_the_wrong_gpu(self):
        code = ('import torch; from depthModelMax.v2.train import gpu_identity; '
                'print(gpu_identity(torch.device("cuda", 0)))')
        ok = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            env=isolated(1, self.inv[1]['uuid']), timeout=300)
        self.assertEqual(ok.returncode, 0, ok.stderr[-2000:])
        self.assertIn("'verified': True", ok.stdout)
        self.assertIn("'physical_id': 1", ok.stdout)
        bad = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                             env=isolated(1, self.inv[0]['uuid']), timeout=300)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn('GPU isolation check failed', bad.stdout + bad.stderr)

    def test_two_trainers_in_parallel_on_separate_gpus(self):
        from depthModelMax.v2.tests.test_distributed import _fake_nyu_cache
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = _fake_nyu_cache(root)
            procs = []
            for i in (0, 1):
                run = root / f'run{i}'
                cmd = [sys.executable, '-m', 'depthModelMax.v2.train', '--run-dir', str(run), '--data-root', str(data),
                       '--datasets', 'nyu:1', '--backbone', 'small', '--backbone-depth', '2', '--no-pretrained',
                       '--crop', '28x42', '--short-side', '32', '--batch', '2', '--global-batch', '4', '--workers', '2',
                       '--smoke-steps', '2', '--stage2-steps', '6', '--stage3-steps', '6', '--val-every', '3',
                       '--hours', '5', '--query-channels', '16', '--recovery-queries', '8', '--fit-candidates', '64',
                       '--scale-aug', '0.15' if i else '0']
                procs.append((i, run, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                       env=isolated(i, self.inv[i]['uuid']))))
            for i, run, p in procs:
                out, _ = p.communicate(timeout=1800)
                self.assertEqual(p.returncode, 0, out[-4000:])
                st = json.loads((run / 'status.json').read_text())
                self.assertEqual(st['state'], 'finished')
                self.assertEqual(st['gpu'][0]['physical_id'], i)
                self.assertTrue(st['gpu'][0]['verified'])
                side = json.loads((run / 'checkpoints' / 'latest.json').read_text())
                self.assertEqual((side['step'], side['gpu'][0]['physical_id'], side['step_images']), (12, i, 4))
                self.assertIn(f'using physical GPU {i} as cuda:0', out)
            self.assertFalse(any(p.name.startswith('latest.pt.tmp') for p in root.rglob('*')))


if __name__ == '__main__':
    unittest.main()
