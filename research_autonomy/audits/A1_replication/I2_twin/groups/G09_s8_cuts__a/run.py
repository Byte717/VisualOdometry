"""A1-I2 pinned twin of task G09_s8_cuts__a. Runs the replicator's programs (copied here) on raw inputs only."""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def step(env, work, script, *args):
    subprocess.run([sys.executable, '-I', os.path.join(HERE, script), *args], env=env, cwd=work,
                   check=True, stdout=subprocess.DEVNULL)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(list(argv[1:]))
    root, bundle, out = (os.path.abspath(x) for x in (a.root, a.bundle, a.out))
    work = os.path.join(out, 'work')
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, TWIN_ROOT=root, TWIN_BUNDLE=os.path.join(bundle, 'G09_s8_cuts__a'), TWIN_OUT=work,
               OMP_NUM_THREADS='1')
    for s in ('geom.py', 'table_s5.py', 'parity.py', 'build.py', 'finalize.py'):
        step(env, work, s)
    shutil.copyfile(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
