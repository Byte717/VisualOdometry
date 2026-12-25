"""Pinned twin of A1 group G14b_misc. Intermediates go to OUT/work."""
import argparse
import os
import runpy


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for n in ('--root', '--bundle', '--out'):
        ap.add_argument(n, required=True)
    a = ap.parse_args(argv[1:])
    g = {'ROOT': os.path.abspath(a.root), 'BUNDLE': os.path.abspath(a.bundle), 'OUT_DIR': os.path.abspath(a.out)}
    os.makedirs(os.path.join(g['OUT_DIR'], 'work'), exist_ok=True)
    here = os.path.dirname(os.path.abspath(argv[0]))
    for name in ('recompute_g14b', 'build_return'):
        runpy.run_path(os.path.join(here, name + '.py'), init_globals=g)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
