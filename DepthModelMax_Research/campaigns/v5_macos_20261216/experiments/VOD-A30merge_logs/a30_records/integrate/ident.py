"""Replica of teacher_eval.vodepth_digest()['combined'] (read-only): live, staging, and a scratch copy of LIVE with
exactly the three A30 merge files copied in from vodstage6. Also checks the replica against the real function on live."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LIVE = Path('/Users/Shared/Code/Projects/VisualOdometry/research_reset/vodepth')
STAGE = Path('/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth')
SCRATCH = Path('/private/tmp/claude-502/s/825626827942/scratchpad/a30/integrate/merged_replica/research_reset/vodepth')
FILES = ['heal.py', 'tests/test_heal_x.py', 'tests/test_heal_x_review_a.py']


def digest(root: Path):
    files = {}
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root)
        if '__pycache__' in rel.parts or p.suffix == '.pyc':
            continue
        if p.is_symlink():
            files[str(rel)] = 'symlink:' + os.readlink(p)
        elif p.is_file():
            files[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return files, hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def main(argc: int, *argv: str) -> int:
    lf, lc = digest(LIVE)
    sf, sc = digest(STAGE)
    print('live combined   ', lc, len(lf), 'files')
    print('staging combined', sc, len(sf), 'files')
    for k in sorted(set(lf) | set(sf)):
        if lf.get(k) != sf.get(k):
            print('  differs', k, (lf.get(k) or 'ABSENT')[:16], (sf.get(k) or 'ABSENT')[:16])
    extra = sorted(set(lf) ^ set(sf))
    print('files only in one tree:', extra)
    # scratch copy of live + exactly the merge files
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    shutil.copytree(LIVE, SCRATCH, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for f in FILES:
        (SCRATCH / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(STAGE / f, SCRATCH / f)
    shutil.copy2(LIVE.parent / '__init__.py', SCRATCH.parent / '__init__.py')   # outside vodepth: not digested
    mf, mc = digest(SCRATCH)
    print('merged replica  ', mc, len(mf), 'files')
    print('merged == staging tree:', mc == sc)
    # the real function on live (read-only; bytecode off) must equal the replica's live value
    real = subprocess.run([sys.executable, '-B', '-c', 'from research_reset.vodepth import teacher_eval as TE; '
                           'print(TE.vodepth_digest()["combined"])'],
                          cwd='/Users/Shared/Code/Projects/VisualOdometry', capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                                   PYTHONPATH='/Users/Shared/Code/Projects/VisualOdometry'))
    print('real vodepth_digest on live:', real.stdout.strip().splitlines()[-1:] , 'rc', real.returncode)
    # the real function on the merged replica: run teacher_eval from the replica tree
    real2 = subprocess.run([sys.executable, '-B', '-c', 'from research_reset.vodepth import teacher_eval as TE; '
                            'print(TE.__file__); print(TE.vodepth_digest()["combined"])'],
                           cwd=str(SCRATCH.parents[1]), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                                    PYTHONPATH=f'{SCRATCH.parents[1]}:/Users/Shared/Code/Projects/VisualOdometry'))
    print('real vodepth_digest on replica:', real2.stdout.strip().splitlines()[-2:], 'rc', real2.returncode,
          real2.stderr.strip().splitlines()[-1:] if real2.returncode else '')
    for f in FILES:
        print(f'{f:28s} live {(lf.get(f) or "ABSENT")}  merged {mf[f]}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
