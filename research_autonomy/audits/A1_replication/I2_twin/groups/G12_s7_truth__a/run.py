"""Pinned twin of A1 task G12_s7_truth__a: counts -> misfit -> assemble -> compact."""
import argparse
import os
import sys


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
    for name in ('count_s4', 'misfit', 'assemble', 'compact'):
        ns = _load(name)
        ns['ROOT'] = ra
        ns['X14'] = os.path.join(ra, 'experiments/X14_old_truth')
        ns['OUT'] = work
        if name == 'compact':
            ns['main'](1, name)
            os.replace(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
        else:
            ns['main'](1, name)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
