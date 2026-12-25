"""Pinned twin of A1 group G14a_records. Intermediates go to OUT/work."""
import argparse
import os
import runpy


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for n in ('--root', '--bundle', '--out'):
        ap.add_argument(n, required=True)
    a = ap.parse_args(argv[1:])
    out = os.path.abspath(a.out)
    os.makedirs(os.path.join(out, 'work'), exist_ok=True)
    here = os.path.dirname(os.path.abspath(argv[0]))
    for name in ('records', 'table7', 'gate2', 'lens', 'pa1_classes', 'x11_runs', 'assemble'):
        ns = runpy.run_path(os.path.join(here, name + '.py'))
        args = (name, os.path.abspath(a.root), os.path.abspath(a.bundle), out)
        rc = ns['main'](len(args), *args)
        if rc:
            return rc
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
