"""Makes the tables behind claim 2 again from files that are in Git (Table 5, columns 1, 2 and 4; abstract: 7.9 [5.4, 10.7] and -15.3 [-19.7, -11.7]).
It runs the frozen program experiments/X6_claim1/evidence/recount_x7/recount.py unchanged except for three places: the errors come from results/dimed_errors/errors_44runs.npz instead of the public raw files
(that folder was temporary), the repository is found from this file, and no JSON is written. Then it compares every line with the stored output. Exit 0 only if both seeds give the stored output back, byte for byte.
usage: python code/claim2_recount.py"""
import contextlib
import hashlib
import io
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OLD = f'{ROOT}/experiments/X6_claim1/evidence/recount_x7'; FROZEN = 'd8a9097838c219e885c19066295218aad7d69cab24665904811074cc5a28915f'


def swap(s, a, b): assert s.count(a) == 1, (s.count(a), a[:80]); return s.replace(a, b)


def run(seed):
    src = open(f'{OLD}/recount.py').read(); assert hashlib.sha256(src.encode()).hexdigest() == FROZEN, 'the frozen program was changed'
    z = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz'); ds, fn, runs, E = z['ds'].astype(str), z['fn'].astype(str), z['runs'].astype(str).tolist(), z['E']

    def stored(run_, s): k = ds == s; e = E[k, runs.index(run_)]; g = np.isfinite(e); return dict(zip(fn[k][g].tolist(), e[g].tolist())), int((~g).sum())
    src = swap(src, "\nE, P, miss = {}, {}, []", "\nread = STORED\nE, P, miss = {}, {}, []"); a = src.index("REPO = '"); src = src[:a]+f'REPO = {ROOT!r}'+src[src.index('\n', a):]; a = src.index('json.dump(out, open('); src = src[:a]
    o = io.StringIO(); keep = sys.argv; sys.argv = ['recount.py', str(seed)]
    try:
        with contextlib.redirect_stdout(o): exec(compile(src, 'recount.py', 'exec'), {'STORED': stored, '__name__': 'recount'})
    finally: sys.argv = keep
    return o.getvalue()


def main(argc: int, *argv: str) -> int:
    ok = True
    for seed in (0, 1):
        new, old = run(seed).splitlines(), open(f'{OLD}/out{seed}.txt').read().splitlines(); bad = [(a, b) for a, b in zip(new, old) if a != b]; same = not bad and len(new) == len(old); ok &= same
        print(f'seed {seed}: {len(new)} lines, stored {len(old)}, different {len(bad)}: {"the same" if same else "DIFFERENT"}'); [print('  new', a[:200], '\n  old', b[:200]) for a, b in bad[:4]]
        print('  '+next(x for x in new if x.startswith('mean7'))[:120])
    return 0 if ok else 1


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
