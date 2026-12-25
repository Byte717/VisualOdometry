"""Pinned twin of A1 task G13_test_not_run__a: compute -> assemble."""
import argparse
import os
import shutil


def _load(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '.py')
    ns = {'__name__': name, '__file__': path}
    exec(compile(open(path).read(), path, 'exec'), ns)
    return ns


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for a in ('--root', '--bundle', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv[1:])
    ra = os.path.join(os.path.abspath(args.root), 'research_autonomy')
    out = os.path.abspath(args.out)
    work = os.path.join(out, 'work')
    os.makedirs(work, exist_ok=True)
    c = _load('compute')
    c['RA'], c['OUT'] = ra, work
    c['main'](1, 'compute')
    a = _load('assemble')
    a['OUT'] = work
    a['TASKS'] = os.path.join(ra, 'audits/A1_replication/recompute/TASKS.json')
    a['main'](1, 'assemble')
    shutil.move(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
