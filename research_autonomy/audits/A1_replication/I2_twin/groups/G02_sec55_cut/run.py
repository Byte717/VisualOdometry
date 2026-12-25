"""Pinned blind twin of A1 group G02_sec55_cut: raw inputs -> OUT/recomputed.json."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

TASK = 'G02_sec55_cut'
STEPS = ['compute.py', 'compute2.py', 'compute3.py', 'compute4.py', 'x15_width.py', 'finalize.py']
HERE = os.path.dirname(os.path.abspath(__file__))

# Child launcher: any file opened under ROOT or BUNDLE must be a pinned input, this group's code or in OUT.
LAUNCH = """
import json, os, runpy, sys
cfg = json.loads(os.environ['A1_GUARD'])
def hook(ev, args):
    if ev == 'open' and isinstance(args[0], str):
        p = os.path.realpath(args[0])
        if any(p.startswith(r) for r in cfg['roots']) and p not in cfg['files'] \\
                and not any(p.startswith(r) for r in cfg['dirs']):
            raise RuntimeError('unpinned file opened: ' + p)
sys.addaudithook(hook)
script = sys.argv[1]
sys.argv = [script]
runpy.run_path(script, run_name='__main__')
"""


def main(argc: int, *argv: str) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    for name in ('--root', '--bundle', '--out'):
        ap.add_argument(name, required=True)
    a = ap.parse_args(list(argv[1:]))
    root, bundle, out = (os.path.realpath(p) for p in (a.root, a.bundle, a.out))
    files = []
    for item in json.load(open(os.path.join(HERE, 'inputs.json'))):
        path = os.path.join(root if item['base'] == 'root' else bundle, item['path'])
        if not os.path.isfile(path):
            raise SystemExit('MISSING INPUT: ' + item['path'])
        with open(path, 'rb') as f:
            if hashlib.sha256(f.read()).hexdigest() != item['sha256']:
                raise SystemExit('CHANGED INPUT: ' + item['path'])
        files.append(os.path.realpath(path))
    work = os.path.join(out, 'work')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    env = dict(os.environ, A1_RA=os.path.join(root, 'research_autonomy'), A1_WORK=work,
               A1_GUARD=json.dumps({'roots': [root + os.sep, bundle + os.sep], 'files': files,
                                    'dirs': [HERE + os.sep, out + os.sep]}))
    for step in STEPS:
        with open(os.path.join(work, step[:-3] + '.log'), 'w') as log:
            rc = subprocess.run([sys.executable, '-I', '-B', '-c', LAUNCH, os.path.join(HERE, step)],
                                env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            sys.stderr.write(open(log.name).read()[-3000:])
            raise SystemExit('%s: %s failed with status %d' % (TASK, step, rc))
    shutil.copyfile(os.path.join(work, 'recomputed.json'), os.path.join(out, 'recomputed.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
