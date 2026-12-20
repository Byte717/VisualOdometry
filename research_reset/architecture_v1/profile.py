"""S5_02: one production-grid example per arm, full synthetic losses, no optimization."""
from __future__ import annotations

import gc
import json
import resource
import subprocess
import time

import numpy as np
import torch

from research_reset.training.run_experiment import build_cfg
from research_reset.training.trainer import build_model, compute_loss
from .config import experiment
from .local import code_identity, params, ma
from .scenes import render


def main(argc: int, *argv: str) -> int:
    import utils3d
    start = time.monotonic()
    torch.set_num_threads(4)
    batch = render(96, 672, 896)
    z = batch['depth'][0].numpy()
    n, mask = utils3d.np.depth_map_to_normal_map(z, intrinsics=batch['intrinsics'][0].numpy(),
                                                 mask=np.isfinite(z), edge_threshold=88)
    batch['normal'] = torch.from_numpy(np.where(mask[..., None], n, np.nan)).float()[None]
    exp = experiment('screen')
    print(json.dumps(dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                          code_identity=code_identity(), seed=51, scene=96, hw=list(z.shape), tokens=1200,
                          device='mps', loss_device='cpu', precision='fp32', torch=torch.__version__,
                          weights={k: ma.sha256_file(p) for k, p in ma.CHECKPOINTS.items()})), flush=True)
    for arm in ('B1', 'attention', 'ordered'):
        torch.manual_seed(51)
        cfg = build_cfg(exp, arm, 51, 160, {}, str(ma.CHECKPOINTS['moge2_vitb']), 1, 16, True, 'fp32')
        model, _ = build_model(cfg, 'mps')
        model.train()
        torch.manual_seed(51)
        t = time.monotonic()
        out = model(batch['image'].to('mps'), 1200)
        cpu = {k: v.cpu() for k, v in out.items()}
        if arm == 'B1':
            ref = {k: v.detach() for k, v in cpu.items()}
        parity = max(float((cpu[k].detach()-v).abs().max()) for k, v in ref.items())
        loss, terms = compute_loss(cpu, batch, cfg['loss'], 'cpu')
        loss.backward()
        grads = {name: p.grad.norm() for name, p in model.named_parameters() if p.grad is not None}
        norm = torch.stack(list(grads.values())).norm().item()
        thaw = grads['encoder.backbone.blocks.11.attn.qkv.weight'].item()
        assert parity == 0 and np.isfinite(norm) and thaw > 0
        assert not any(k.startswith(('dense_encoder.', 'encoder.backbone.blocks.7.')) for k in grads)
        route = {}
        if arm != 'B1':
            for layer in ('geometry', 'scale'):
                route[layer] = grads[f'adapter.{layer}.weight'].item()
                assert route[layer] > 0
        print(json.dumps(dict(arm=arm, **params(model), parity=parity, grad_norm=norm, final_block=thaw,
                              routes=route, loss=loss.item(), terms=terms, seconds=time.monotonic()-t,
                              elapsed=time.monotonic()-start, driver_bytes=torch.mps.driver_allocated_memory(),
                              peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                         allow_nan=False), flush=True)
        if torch.mps.driver_allocated_memory() > 10_000_000_000 or time.monotonic()-start > 300:
            raise RuntimeError('Resource bound reached')
        del model, cpu, out, loss, grads
        gc.collect()
        torch.mps.empty_cache()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
