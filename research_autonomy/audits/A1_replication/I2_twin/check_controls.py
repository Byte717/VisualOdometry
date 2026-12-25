"""A1-I2 controls after the twin runs: determinism (run 1 vs run 2), fail-loud (missing and changed input) and the
12 planted edits (PLANTS.json) against the rebound planted copy. Writes CONTROLS.json."""
import filecmp
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A1 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(A1)))


def main(argc: int, *argv: str) -> int:
    out = {}
    # determinism
    r1 = sorted(glob.glob(os.path.join(HERE, 'out_run1', 'runs', '*', 'recomputed.json')))
    diff = [p for p in r1 if not filecmp.cmp(p, p.replace('out_run1', 'out_run2'), shallow=False)]
    out['determinism'] = dict(groups=len(r1), not_identical=[p.split('/')[-2] for p in diff], passed=not diff and len(r1) > 0)
    # fail loud: a scratch bundle holding one group's inputs, then one removed, then one changed
    g = 'G06_sec51_table1__a'
    sb = os.path.join(HERE, 'scratch', 'failloud_bundle')
    shutil.rmtree(sb, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, 'bundle', g), os.path.join(sb, g))
    files = sorted(p for p in glob.glob(os.path.join(sb, g, '**', '*'), recursive=True) if os.path.isfile(p))
    victim = files[0]
    cmd = [sys.executable, '-I', os.path.join(HERE, 'run_twin.py'), '--root', ROOT, '--bundle', sb, '--list',
           os.path.join(A1, 'LIST.json'), '--out', os.path.join(HERE, 'scratch', 'failloud_out'), '--tasks', g]
    ok = subprocess.run(cmd, capture_output=True, text=True)
    os.rename(victim, victim + '.gone')
    miss = subprocess.run(cmd, capture_output=True, text=True)
    os.rename(victim + '.gone', victim)
    with open(victim, 'ab') as f:
        f.write(b' ')
    chg = subprocess.run(cmd, capture_output=True, text=True)
    rel = os.path.relpath(victim, sb)
    out['fail_loud'] = dict(victim=rel, intact_exit=ok.returncode,
                            missing_exit=miss.returncode, missing_msg=(miss.stderr or miss.stdout).strip().splitlines()[-1:],
                            changed_exit=chg.returncode, changed_msg=(chg.stderr or chg.stdout).strip().splitlines()[-1:])
    out['fail_loud']['passed'] = (ok.returncode == 0 and miss.returncode != 0 and chg.returncode != 0
                                  and rel in ' '.join(out['fail_loud']['missing_msg'])
                                  and rel in ' '.join(out['fail_loud']['changed_msg']))
    shutil.rmtree(sb, ignore_errors=True)
    # planted edits
    pl = os.path.join(HERE, 'scratch', 'COMPARE_planted.json')
    subprocess.run([sys.executable, '-I', os.path.join(A1, 'tools', 'compare.py'), os.path.join(HERE, 'scratch', 'LIST_planted.json'),
                    os.path.join(HERE, 'out_run1', 'merged'), pl], check=True, capture_output=True)
    P = {r['id']: r for r in json.load(open(pl))}
    B = {r['id']: r for r in json.load(open(os.path.join(HERE, 'out_run1', 'COMPARE.json')))}
    plants = json.load(open(os.path.join(HERE, 'PLANTS.json')))
    res = []
    for p in plants:
        got = P[p['row']]['cls']
        res.append(dict(p, before=B[p['row']]['cls'], after=got, ok=(got == p['expected'] and B[p['row']]['cls'] != got)))
    planted_ids = {p['row'] for p in plants}
    other = [k for k in P if k not in planted_ids and P[k]['kind'] in 'RCA' and B[k]['kind'] in 'RCA' and P[k]['cls'] != B[k]['cls']]
    out['plants'] = dict(results=res, flagged=sum(r['ok'] for r in res), n=len(res), other_rows_changed=other,
                         passed=all(r['ok'] for r in res) and not other)
    out['passed'] = all(out[k]['passed'] for k in ('determinism', 'fail_loud', 'plants'))
    json.dump(out, open(os.path.join(HERE, 'CONTROLS.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: (v['passed'] if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    print('plants', out['plants']['flagged'], 'of', out['plants']['n'], '; other rows changed', len(other))
    print('fail loud', out['fail_loud']['missing_msg'], out['fail_loud']['changed_msg'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
