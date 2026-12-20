"""Exact forward FLOPs (torch FlopCounterMode, matmul+conv) of MoGe-2 ViT-B and model-only (no supervised loss) fwd+bwd time on this device.
usage: s3_flops_modelonly.py [device=mps]"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from research_reset.training import compat  # noqa: E402


def main(argc: int, *argv: str) -> int:
    dev = dict(a.split('=') for a in argv[1:]).get('device', 'mps')
    compat.install()
    from torch.utils.flop_counter import FlopCounterMode
    from research_reset.models import moge_adapter as MA
    rows = []
    shapes = {'vitb': 'moge2_vitb'}
    for tag, name in shapes.items():
        model, _ = MA.load_moge2(name, 'cpu'); model.train()
        for (H, W) in ((512, 512), (768, 1024)):
            for nt in (1200, 2400):
                x = torch.rand(1, 3, H, W)
                with torch.no_grad(), FlopCounterMode(display=False) as fc:
                    model(x, num_tokens=nt)
                fwd = fc.get_total_flops()
                rows.append({'model': tag, 'hw': [H, W], 'tokens': nt, 'fwd_gflops_per_image': fwd / 1e9})
                print(rows[-1], flush=True)
    # model-only fwd+bwd time with a surrogate scalar loss on the chosen device
    model, _ = MA.load_moge2('moge2_vitb', dev); model.train()
    modes = {'frozen_encoder': lambda n: '.backbone.' in n, 'last4': lambda n: '.backbone.' in n and not any(f'blocks.{i}.' in n for i in (8, 9, 10, 11)) , 'full': lambda n: False}
    for mode, frz in modes.items():
        for n_, p in model.named_parameters():
            p.requires_grad_(not frz(n_))
        for nt in (1200, 2400):
            x = torch.rand(2, 3, 704, 704, device=dev)
            ts = []
            for i in range(4):
                t0 = time.perf_counter()
                o = model(x, num_tokens=nt)
                l = o['points'].mean() + o['normal'].mean() + o['mask'].mean() + o['metric_scale'].mean()
                l.backward(); model.zero_grad(set_to_none=True)
                if dev == 'mps':
                    torch.mps.synchronize()
                ts.append(time.perf_counter() - t0)
            rows.append({'mode': mode, 'tokens': nt, 'batch': 2, 'hw': [704, 704], 'model_only_fwd_bwd_s_median': sorted(ts[1:])[1], 'device': dev})
            print(rows[-1], flush=True)
    (ROOT / 'research_reset/experiments/S3_engineering' / f'flops_modelonly_{dev}.json').write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
