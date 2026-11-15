"""CUDA tests, run by train_v3.sh on EACH physical GPU with that GPU isolated (CUDA_VISIBLE_DEVICES=<index>).

GPU placement and identity, bf16 autocast forward/backward of all three tiny models, fused AdamW, SDPA kernels,
channels-last, and a short single-GPU training run through the real trainer. Skipped without CUDA.

    V3_LAMBDA_TESTS=1 CUDA_VISIBLE_DEVICES=0 MAX_GPU_UUIDS=<uuid> python -m unittest depthModelMax.v3.tests.test_gpu -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from depthModelMax.v3.tests._common import HEAVY, tiny_model_overrides, write_synthetic_cache


def cuda_ok() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


@unittest.skipUnless(HEAVY and cuda_ok(), 'CUDA test: runs on the Lambda GPUs via train_v3.sh')
class GpuTests(unittest.TestCase):
    def test_isolation_and_identity(self):
        import torch
        self.assertEqual(torch.cuda.device_count(), 1, 'exactly one GPU must be visible to a V3 process')
        want = (os.environ.get('MAX_GPU_UUIDS') or '').split(',')[0].lower().replace('gpu-', '')
        got = str(torch.cuda.get_device_properties(0).uuid).lower().replace('gpu-', '')
        if want:
            self.assertEqual(got, want)

    def test_bf16_forward_backward_all_architectures(self):
        import torch
        from depthModelMax.v3.config import LossConfig, preset
        from depthModelMax.v3.losses import compute_losses, targets
        from depthModelMax.v3.model import SGTT
        dev = torch.device('cuda:0')
        self.assertTrue(torch.cuda.is_bf16_supported())
        x = torch.randn(2, 3, 56, 84, device=dev)
        K = torch.tensor([[60.0, 60.0, 41.5, 27.5]] * 2, device=dev)
        depth = torch.rand(2, 1, 56, 84, device=dev) * 4 + 1
        for arch in ('direct', 'scale', 'geometry'):
            m = SGTT(preset(arch, **tiny_model_overrides())).to(dev).to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
            with torch.autocast('cuda', torch.bfloat16):
                out = m(x.contiguous(memory_format=torch.channels_last), K)
            T = compute_losses(out, targets(depth, torch.ones_like(depth, dtype=torch.bool), LossConfig()), LossConfig(), K[:, 0])
            self.assertTrue(bool(torch.isfinite(T['total'])), arch)
            self.assertEqual(out['log_depth'].dtype, torch.float32, arch)          # depth outputs stay float32
            T['total'].backward()
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None), arch)
            opt.step()

    def test_sdpa_kernels_available(self):
        import torch
        self.assertTrue(torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled())

    def test_single_gpu_training_run(self):
        from depthModelMax.v3 import train
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_synthetic_cache(root / 'data', n=12)
            shared = {'datasets': 'nyu:1', 'crop': [56, 70], 'max_val': 2, 'train_probe': 1, 'global_batch': 2,
                      'pilot_steps': 10_000, 'warmup': 1, 'stage3_warmup': 1, 'ckpt_minutes': 10_000, 'nyu_guard': 0}
            plan = {'total_steps': 4, 'stage2_steps': 2, 'stage3_steps': 2, 'val_every': 2, 'step_marks': [2, 4]}
            code = train.main(['--run-dir', str(root / 'run'), '--arch', 'geometry', '--data-root', str(root / 'data'),
                               '--plan', json.dumps(plan), '--shared', json.dumps(shared),
                               '--model', json.dumps(tiny_model_overrides()), '--micro-batch', '1', '--accum', '2',
                               '--workers', '2', '--no-pretrained', '--backbone', 'test_tiny', '--no-snapshots',
                               '--channels-last'])
            self.assertEqual(code, 0)
            st = json.loads((root / 'run' / 'status.json').read_text())
            self.assertEqual((st['state'], st['step']), ('finished', 4))
            self.assertTrue(st['gpu'].get('verified') or not os.environ.get('MAX_GPU_UUIDS'))


if __name__ == '__main__':
    unittest.main()
