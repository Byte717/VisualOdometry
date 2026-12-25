"""Twin entry for A1 group G08b_s8_whole_text__b: recompute from raw inputs (see inputs.json)."""
import os
import shutil
import subprocess
import sys

STEPS = ['counts', 'middle', 'stats', 'assemble']
FINAL = 'recomputed.json'


def write_rounded(src: str, dst: str) -> None:
    """GAPS.md: the stored row values are the assembled ones cut to 5 significant digits (seed SD: 3)."""
    import json
    with open(src) as f:
        data = json.load(f)
    for item in data['items']:
        for digits, keys in ((5, ('point', 'lo', 'hi')), (3, ('lo_sd', 'hi_sd'))):
            for key in keys:
                if isinstance(item.get(key), float):
                    item[key] = float('%.*g' % (digits, item[key]))
    with open(dst, 'w') as f:
        json.dump(data, f, indent=1)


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
    write_rounded(os.path.join(work, FINAL), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
