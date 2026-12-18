"""Parameter and inference-overhead measurement of the candidate modules on the real MoGe-2 checkpoints (MacBook MPS,
fp32, batch 1).  MacBook latency only; not comparable with GPU latency.  Writes experiments/E011_overhead/overhead.json."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.models.modules import ModifiedMoGe, count_params  # noqa: E402


def main(argc: int, *argv: str) -> int:
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    out = {}
    img = torch.rand(1, 3, 384, 512, device=dev)
    for name in ('moge2_vitb', 'moge2_vitl'):
        base, info = MA.load_moge2(name, dev)
        res = {'base_params': info['params']}
        for variant in ('base', 'local', 'glx', 'glx_noscale', 'glx_oneway', 'field'):
            m = ModifiedMoGe(base, variant).to(dev).eval()
            n_new = count_params(m.module) if m.module is not None else (count_params(m.field) if m.field is not None else 0)
            times = []
            with torch.no_grad():
                for i in range(12):
                    torch.mps.synchronize() if dev == 'mps' else None
                    t = time.perf_counter()
                    enc = MA.encode(base, img, 1800)
                    dec = m.forward_features(enc)
                    MA.recover_depth(dec['points'], dec['mask'], dec['log_scale'])
                    torch.mps.synchronize() if dev == 'mps' else None
                    if i >= 2:
                        times.append(time.perf_counter() - t)
            times.sort()
            res[variant] = {'new_params': n_new, 'new_params_frac': n_new / info['params'], 'median_s': times[len(times) // 2]}
            del m
        for v in res:
            if isinstance(res[v], dict):
                res[v]['latency_overhead_vs_base'] = res[v]['median_s'] / res['base']['median_s'] - 1
        out[name] = res
        del base
        if dev == 'mps':
            torch.mps.empty_cache()
    p = ROOT / 'research_reset' / 'experiments' / 'E011_overhead'
    p.mkdir(parents=True, exist_ok=True)
    (p / 'overhead.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
