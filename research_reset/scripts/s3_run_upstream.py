"""Run the UNMODIFIED upstream `moge/train/train_moge12.py` (pinned copy, real `pipeline` + `accelerate`) for a few steps and
record per-micro-batch losses (pre-division by the accumulation steps), data-batch checksums and the saved checkpoint path.

usage: s3_run_upstream.py <config.json> <workspace> <init_checkpoint.pt> <num_iterations> <accum> <batch_forward> <out.json> [grad_ckpt=0|1] [seed=0]
Environment: forced to CPU, one thread (deterministic comparison).  The model/optimiser/loss code is entirely upstream.
"""
import json
import os
import sys
from pathlib import Path

if os.environ.get('S3_DEVICE', 'cpu') == 'cpu':
    os.environ['ACCELERATE_USE_CPU'] = '1'        # deterministic comparison; on a GPU host set S3_DEVICE=cuda
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argc: int, *argv: str) -> int:
    cfg, ws, init, n_it, accum, bs, out = argv[1:8]
    gc = int(argv[8]) if argc > 8 else 0
    seed = int(argv[9]) if argc > 9 else 0
    import torch
    if os.environ.get('S3_DEVICE', 'cpu') == 'cpu':
        torch.set_num_threads(1)
    from research_reset.training import compat
    compat.install()
    assert compat.REAL_PIPELINE[0], 'the genuine `pipeline` package must be importable (use the session-3 venv)'
    import accelerate
    import moge.train.dataloader as DL
    import moge.train.train_moge12 as T

    losses, sums = [], []
    orig_bw = accelerate.Accelerator.backward

    def bw(self, loss, *a, **k):
        losses.append(float(loss.detach()))
        return orig_bw(self, loss, *a, **k)
    accelerate.Accelerator.backward = bw
    orig_get = DL.TrainDataLoaderPipeline.get

    def get(self):
        b = orig_get(self)
        sums.append(float(b['image'].double().sum()))
        return b
    DL.TrainDataLoaderPipeline.get = get
    args = ['--config', cfg, '--workspace', ws, '--initial_checkpoint', init, '--checkpoint', 'none', '--batch_size_forward', bs,
            '--gradient_accumulation_steps', accum, '--enable_gradient_checkpointing', str(bool(gc)), '--precision', 'fp32', '--enable_ema', 'true',
            '--num_iterations', n_it, '--checkpoint_every', n_it, '--rolling_checkpoint_every', '0', '--log_every', '0', '--gc_every', '0',
            '--seed', str(seed), '--find_unused_parameters', 'false']
    try:
        T.main.main(args=args, standalone_mode=False)
        status = 'ok'
    except SystemExit as e:
        status = f'exit {e.code}'
    Path(out).write_text(json.dumps({'status': status, 'losses': losses, 'batch_image_sums': sums, 'workspace': ws}))
    print('upstream run', status, 'micro-batch losses', losses)
    return 0 if status in ('ok', 'exit 0') else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
