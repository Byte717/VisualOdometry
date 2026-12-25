"""A1-I2: run the pinned blind twin and compare it with a draft.

usage: python -I run_twin.py --root ROOT --bundle BUNDLE --list LIST.json --out OUT [--baseline COMPARE_FINAL.json]
                             [--make-manifest] [--tasks T1,T2]
1. Checks the sha256 of every input in MANIFEST.json and stops (exit 2) at the first missing or changed one.
2. Runs every group's run.py into OUT/runs/<task>/ (CPU, OMP_NUM_THREADS=1, nice 15) and times it.
3. Merges the rows (a computed row wins over a 'cannot' row of the same id) and applies tools/compare.py to --list.
4. Prints class counts and, with --baseline, the share of rows whose class equals the baseline's.
No network is used."""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
A1 = os.path.dirname(HERE)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def groups(sel):
    gs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(HERE, 'groups', '*', 'run.py')))
    return [g for g in gs if not sel or g in sel]


def manifest(root, bundle, gs, make):
    path = os.path.join(HERE, 'MANIFEST.json')
    if make:
        m = {}
        for g in gs:
            for x in json.load(open(os.path.join(HERE, 'groups', g, 'inputs.json'))):
                # the hash pinned in inputs.json (recorded when the group was verified) is authoritative
                m[x['base'] + ':' + x['path']] = x['sha256']
        json.dump(dict(inputs=m), open(path, 'w'), indent=1, sort_keys=True)
        print('manifest written:', len(m), 'inputs')
    m = json.load(open(path))['inputs']
    need = set()
    for g in gs:
        for x in json.load(open(os.path.join(HERE, 'groups', g, 'inputs.json'))):
            need.add(x['base'] + ':' + x['path'])
    missing_from_manifest = sorted(need - set(m))
    if missing_from_manifest:
        sys.exit(f'STOP: input not in MANIFEST.json: {missing_from_manifest[0]}')
    m = {k: v for k, v in m.items() if k in need}
    for key, want in sorted(m.items()):
        base, rel = key.split(':', 1)
        p = os.path.join(root if base == 'root' else bundle, rel)
        if not os.path.exists(p):
            sys.exit(f'STOP: input missing: {key}')
        if sha(p) != want:
            sys.exit(f'STOP: input changed: {key}')
    return len(m)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for a in ('--root', '--bundle', '--list', '--out'):
        ap.add_argument(a, required=True)
    ap.add_argument('--baseline')
    ap.add_argument('--tasks', default='')
    ap.add_argument('--make-manifest', action='store_true')
    a = ap.parse_args(argv[1:])
    gs = groups([t for t in a.tasks.split(',') if t])
    n_in = manifest(a.root, a.bundle, gs, a.make_manifest)
    print('inputs verified:', n_in)
    env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONHASHSEED='0')
    times, rows = {}, {}
    for g in gs:
        out = os.path.join(a.out, 'runs', g)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        r = subprocess.run(['nice', '-n', '15', sys.executable, '-I', os.path.join(HERE, 'groups', g, 'run.py'),
                            '--root', a.root, '--bundle', a.bundle, '--out', out], env=env)
        times[g] = round(time.time() - t0, 1)
        f = os.path.join(out, 'recomputed.json')
        if r.returncode != 0 or not os.path.exists(f):
            sys.exit(f'STOP: group {g} failed (exit {r.returncode})')
        for x in json.load(open(f))['items']:
            old = rows.get(x['id'])
            if old is None or (old.get('status') != 'computed' and x.get('status') == 'computed'):
                rows[x['id']] = x
    merged = os.path.join(a.out, 'merged', 'ALL')
    os.makedirs(merged, exist_ok=True)
    json.dump(dict(group='ALL', items=list(rows.values())), open(os.path.join(merged, 'recomputed.json'), 'w'), indent=1)
    cmp_out = os.path.join(a.out, 'COMPARE.json')
    subprocess.run([sys.executable, '-I', os.path.join(A1, 'tools', 'compare.py'), a.list,
                    os.path.join(a.out, 'merged'), cmp_out], check=True)
    C = json.load(open(cmp_out))
    rep = dict(times=times, total_seconds=round(sum(times.values()), 1), n_rows=len(rows))
    if a.baseline:
        B = {r['id']: r['cls'] for r in json.load(open(a.baseline))}
        scope = [r for r in C if r['kind'] in 'RCA']
        same = [r for r in scope if B.get(r['id']) == r['cls']]
        rep.update(in_scope=len(scope), same_class=len(same), share=len(same) / max(1, len(scope)),
                   changed=[dict(id=r['id'], baseline=B.get(r['id']), twin=r['cls']) for r in scope if B.get(r['id']) != r['cls']])
    json.dump(rep, open(os.path.join(a.out, 'TWIN_REPORT.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'changed'}, indent=1))
    if a.baseline:
        print('changed rows:', len(rep['changed']), rep['changed'][:40])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
