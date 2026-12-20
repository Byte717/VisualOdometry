"""Short-lived Lambda-only GPU ownership probe, launched by the authorized preflight."""

from __future__ import annotations

import argparse
import time
from pathlib import Path


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args(argv[1:argc])
    import torch
    from . import gpu
    from .common import Paths, write_json
    lock, info = gpu.acquire(Paths())
    if lock is None or not torch.cuda.is_available():
        raise RuntimeError('GPU probe could not acquire its assigned GPU')
    try:
        x = torch.ones(1024, device='cuda:0')
        torch.cuda.synchronize()
        write_json(args.directory / f'gpu{args.gpu}.ready.json', {'gpu': args.gpu, 'lock': info, 'value': float(x.sum())})
        deadline = time.monotonic() + 120
        while not (args.directory / 'release').exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('two-GPU probe was not released')
            time.sleep(0.1)
        return 0
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
