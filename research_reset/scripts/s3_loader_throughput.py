"""Throughput of the UNMODIFIED upstream threaded `TrainDataLoaderPipeline` (real `pipeline` package) on the converted real samples.
usage: s3_loader_throughput.py [batches=30] [batch=8]   (CPU only; reports samples/s at the published area range 250k-1M px)"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.training import compat  # noqa: E402


def main(argc: int, *argv: str) -> int:
    n = int(argv[1]) if argc > 1 else 30
    bs = int(argv[2]) if argc > 2 else 8
    compat.install()
    assert compat.REAL_PIPELINE[0], 'needs the real pipeline package'
    import copy
    from moge.train.dataloader import TrainDataLoaderPipeline
    sys.path.insert(0, str(ROOT / 'research_reset/scripts'))
    import s3_engineering_validation as V
    cfg = V.base_cfg(str(V.SCRATCH / 'moge_data'), bs=bs, area=(250000, 1000000))
    pipe = TrainDataLoaderPipeline(copy.deepcopy(cfg['data']), bs, workspace=V.SCRATCH / 'ws_loader', seed=0)
    out = {}
    with pipe:
        pipe.get()                                    # warm-up / fill the buffer
        t0 = time.time()
        for _ in range(n):
            pipe.get()
        dt = time.time() - t0
    out = {'batches': n, 'batch_size': bs, 'samples_per_s': n * bs / dt, 'seconds': dt, 'area_range': [250000, 1000000], 'profile': pipe.profile()[-1500:]}
    (ROOT / 'research_reset/experiments/S3_engineering/loader_throughput.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'profile'}), '\n', out['profile'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
