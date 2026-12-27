"""Memory and time of O3 blocks at the registered size, without using more data: the 6 smoke train frames are repeated
under invented ids and groups.  The refitted weights are thrown away; nothing here is a result.  No label is read.

  E035_REPO=<repo> python tests/memcheck_refit.py [N_FRAMES=132] [FIRST=13] [LAST=FIRST]      (from the driver folder)"""
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import e035lib as L


def main(argc: int, *argv: str) -> int:
    a = [int(v) for v in argv[1:4]]
    n, first = (a + [132, 13][len(a):])[:2]
    blocks = tuple(range(first, (a[2] if len(a) > 2 else first) + 1))
    P = L.Paths(L.repo_root(), True)
    L.use_repo(P.repo)
    import torch
    import e035model as M
    import e035o3 as O
    guard = L.Guard(P)
    guard.headroom('memcheck', 9_000_000_000)
    base, _ = L.smoke_folds(L.split_frames(P)[0])
    frames = [dict(base[i % 6], id=f'copy{i}', group=f'copy{i // 4}') for i in range(n)]
    inner = {f['id']: (i // 4) % 3 for i, f in enumerate(frames)}
    teacher = M.setup(P)
    h0 = M.load_h0(P, teacher)
    low = [100]

    def watched(label, **k):
        low[0] = min(low[0], L.mac_memory()[1])
        guard(label, **k)
    t = time.time()
    O.refit(teacher, h0, frames, inner, watched, blocks)
    L.log(f'NOT A RESULT: {n} copies, blocks {blocks}: {time.time() - t:.0f} s, max rss '
          f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB, MPS driver '
          f'{torch.mps.driver_allocated_memory() / 1e9:.1f} GB, lowest free memory {low[0]}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
