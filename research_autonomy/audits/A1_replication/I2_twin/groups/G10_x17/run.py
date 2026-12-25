"""A1-I2 pinned twin of task G10_x17. Runs the replicator's programs (copied here) on raw inputs only."""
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
    env = dict(os.environ, TWIN_ROOT=root, TWIN_BUNDLE=os.path.join(bundle, 'G10_x17'), TWIN_OUT=work,
               OMP_NUM_THREADS='1')
    pts = os.path.join(bundle, 'G10_x17', 'points')
    step(env, work, 'compute.py', os.path.join(root, 'research_autonomy/results/x17/records.jsonl'), pts,
         os.path.join(root, 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv'),
         os.path.join(root, 'research_autonomy/results/dimed_errors/errors_44runs.npz'), work)
    step(env, work, 'compute_alt.py', pts, work)
    step(env, work, 'make_output.py', work)
    shutil.copyfile(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
