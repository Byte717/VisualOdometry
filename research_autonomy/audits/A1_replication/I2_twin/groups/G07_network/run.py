"""Twin entry for A1 group G07_network: recompute from raw inputs (see inputs.json)."""
import os
import shutil
import subprocess
import sys

STEPS = ['fit_constant', 'bench', 'gate', 'lobo', 'lobo_drop_refit', 'small_net', 'counts', 'assemble']
FINAL = 'recomputed.json'


def main(argc: int, *argv: str) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    for name in ('--root', '--bundle', '--out'):
        ap.add_argument(name, required=True)
    a = ap.parse_args(list(argv[1:]))
    out = os.path.abspath(a.out)
    work = os.path.join(out, 'work')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
    for name in os.listdir(src):
        if name.endswith('.py'):
            shutil.copy(os.path.join(src, name), work)
    env = dict(os.environ, A1_ROOT=os.path.abspath(a.root), A1_BUNDLE=os.path.abspath(a.bundle), A1_WORK=work, PYTHONHASHSEED='0')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    for step in STEPS:
        with open(os.path.join(work, step + '.log'), 'w') as log:
            code = subprocess.run([sys.executable, '-s', '-P', '-B', os.path.join(work, step + '.py')], cwd=work, env=env,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            print('step %s failed, see %s' % (step, os.path.join(work, step + '.log')), file=sys.stderr)
            return 1
    shutil.copyfile(os.path.join(work, FINAL), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
