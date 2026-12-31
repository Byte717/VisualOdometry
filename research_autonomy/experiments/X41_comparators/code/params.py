"""X41: parameter counts of the compared models, sum(p.numel() for p in net.parameters()) after models.load(name, 'cpu') (weights sha256-checked by models.py where pinned).
MoGe-3 needs CUDA (FlexGEMM) and is not counted here: EXTRA_MODELS.md has its count measured on the GPU. No photo is opened.
usage: python params.py <code dir with models.py> [--dev=cuda] <name> ...     one JSON line per model (FoundationGeo's code needs CUDA)"""
import gc
import json
import sys
import time


def main(argc: int, *argv: str) -> int:
    if argc < 3: print(__doc__); return 2
    sys.path.insert(0, argv[1]); import models
    dev = next((a.split('=', 1)[1] for a in argv[2:] if a.startswith('--dev=')), 'cpu')
    for name in [a for a in argv[2:] if not a.startswith('--')]:
        t = time.time()
        try:
            g = models.load(name, dev); n = sum(p.numel() for p in g.m.parameters()); o = dict(model=name, params=int(n), device=dev, seconds=round(time.time()-t, 1))
        except Exception as e: o = dict(model=name, error=f'{type(e).__name__}: {e}'[:300])
        print(json.dumps(o), flush=True); g = None; gc.collect()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
