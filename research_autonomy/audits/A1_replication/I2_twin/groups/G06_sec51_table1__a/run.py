"""Twin entry for A1 task G06_sec51_table1__a: run.py --root R --bundle B --out O."""
import argparse
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for k in ('--root', '--bundle', '--out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv[1:])
    os.environ['A1_ROOT'] = os.path.abspath(a.root)
    os.environ['A1_BUNDLE'] = os.path.abspath(a.bundle)
    os.environ['A1_OUT'] = os.path.abspath(a.out)
    os.environ['A1_WORK'] = os.path.join(os.path.abspath(a.out), 'work')
    os.makedirs(os.environ['A1_WORK'], exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, HERE)
    for name in ['recompute_g06a', 'check_choice_places', 'build_recomputed']:
        importlib.import_module(name)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
