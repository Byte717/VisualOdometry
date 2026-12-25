"""Review round 2 of RESULT_T2.md: structural SPEC checks not covered by recompute.py (read-only on the records).

Usage: cd verify/T2_r2 && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python spec_checks.py > spec_checks.log
"""
import glob
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def main(argc: int, *argv: str) -> int:
    fails = 0

    def chk(label, want, got):
        nonlocal fails
        ok = want == got
        fails += not ok
        print(f"{'ok      ' if ok else 'MISMATCH'} {label}: want {want!r} got {got!r}")

    fr = load('t2_frontier_mlp64_s*.jsonl')
    pl = [r for r in fr if r['arm'] == 'plain']
    chk('frontier plain widths', [16, 24, 32, 48, 64, 96, 128], sorted({r['width'] for r in pl}))
    chk('frontier plain depths', [1, 2, 3, 5, 8], sorted({r['depth'] for r in pl}))
    chk('frontier plain nets per task', {t: 35 for t in ('planted', 'global', 'digits2', 'digits10')},
        {t: len({(r['width'], r['depth']) for r in pl if r['task'] == t}) for t in ('planted', 'global', 'digits2',
                                                                                     'digits10')})
    lp = [r for r in fr if r['arm'] == 'loop']
    chk('frontier loop widths', [16, 32, 64], sorted({r['width'] for r in lp}))
    chk('frontier seeds', [0, 1, 2, 3, 4], sorted({r['seed'] for r in fr}))
    chk('frontier figure exists', True, os.path.exists(os.path.join(ROOT, 'figures', 't2_frontier.png')))
    c2 = load('t2_cap-stage2_mlp32_s*.jsonl')
    g = Counter((r['N'], r['arm']) for r in c2)
    chk('capacity stage-2 grid: 9 runs (3 lr x 3 seeds) per (N, arm)', {k: 9 for k in g}, dict(g))
    chk('capacity stage-2 lrs per (N, arm)', True,
        all(sorted({r['lr'] for r in c2 if (r['N'], r['arm']) == k}) == [0.01, 0.03, 0.1] for k in g))
    chk('capacity runs all 10,000 steps', True, all(r['steps'] == 10000 for r in load('t2_cap-*_mlp32_s*.jsonl')))
    c1 = load('t2_cap-stage1_mlp32_s*.jsonl')
    chk('capacity stage 1: 96 configs x 3 tuning seeds per N', {2000: 288, 4000: 288},
        dict(Counter(r['N'] for r in c1)))
    chk('capacity stage-1 T values', [2, 3, 4], sorted({r['T'] for r in c1}))
    # sc-plain-same parameters: equal for rep, +1 for add (final rows)
    for arch in ('mlp64', 'mlp32'):
        fin = load(f't2_final_{arch}_s*.jsonl')
        for t in ('planted', 'global', 'digits2', 'digits10'):
            loop = next(r for r in fin if r['task'] == t and r['arm'] == 'loop')
            same = next(r for r in fin if r['task'] == t and r['arm'] == 'plain-same')
            v = loop['variant']
            if v in ('rep', 'add'):
                chk(f'{arch} {t} {v}: loop params - plain-same params', 0 if v == 'rep' else 1,
                    loop['params'] - same['params'])
                pp = next(r for r in fin if r['task'] == t and r['arm'] == 'plain-param')
                chk(f'{arch} {t} {v}: plain-param is the plain-same net', same['depth'], pp['depth'])
    # stage 2: identical grid for loop and controls, per (arch, task)
    for arch in ('mlp64', 'mlp32'):
        s2 = load(f't2_stage2_{arch}_s*.jsonl')
        grids = defaultdict(set)
        for r in s2:
            grids[(r['task'], r['arm'])].add((r['lr'], r['steps'], r['seed']))
        ref = {(lr, st, s) for lr in (0.01, 0.03, 0.1) for st in (2000, 4000) for s in (100, 101, 102)}
        chk(f'{arch} stage-2 grids identical to lr x steps x tuning seeds for every (task, arm)', True,
            all(v == ref for v in grids.values()) and len(grids) == 16)
        # the 2000-step row of each run comes from the same 4000-step run
        chk(f'{arch} stage-2 rows: run_steps 4000 and shared_run', True,
            all(r['run_steps'] == 4000 and r['shared_run'] for r in s2))
    # the r1 pick rows agree with the run rows
    picks = load('t2_picks.jsonl')
    dup = Counter(json.dumps({k: v for k, v in r.items() if k not in ('code', 't')}, sort_keys=True) for r in picks)
    chk('duplicate pick rows in t2_picks.jsonl', 0, sum(v > 1 for v in dup.values()))
    fin = load('t2_final_*_s*.jsonl') + load('t2_fresh_*_s*.jsonl')
    bad = 0
    for p in picks:
        if p['kind'] in ('final_recipe', 'fresh_recipe'):
            ph = p['kind'].split('_')[0]
            q = [r for r in fin if r['phase'] == ph and r['arch'] == p['arch'] and r['task'] == p['task']
                 and r['arm'] == p['arm']]
            bad += not q or any((r['lr'], r['steps'], r['cfg']) != (p['lr'], p['steps'], p['cfg']) for r in q)
    chk('pick rows (final/fresh) that disagree with the run rows', 0, bad)
    print(f'FAILS: {fails}')
    print('EXIT=0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
