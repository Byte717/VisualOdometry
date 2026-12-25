"""A1-I2 pinned twin of task G11_cameras. Runs the replicator's programs (copied here) on raw inputs only."""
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
    env = dict(os.environ, TWIN_ROOT=root, TWIN_BUNDLE=os.path.join(bundle, 'G11_cameras'), TWIN_OUT=work,
               OMP_NUM_THREADS='1')
    src = os.path.join(bundle, 'G11_cameras')
    with open(os.path.join(src, 'diode_names_raw.txt')) as f:
        names = [l.strip().removeprefix('./') for l in f if l.startswith('./')]
    with open(os.path.join(work, 'diode_names.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')
    shutil.copytree(os.path.join(src, 'match'), os.path.join(work, 'match'), dirs_exist_ok=True)
    for s in ('pairs_from_names.py', 'fit_local.py', 'diode_aggregate.py', 'hammer_eth3d.py',
              'hammer_runs_fixed.py', 'build_return.py'):
        step(env, work, s)
    shutil.copyfile(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
