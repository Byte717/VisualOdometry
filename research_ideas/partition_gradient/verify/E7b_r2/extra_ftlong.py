"""Review round 2 of E7b, exploratory (reviewer's check; changes no verdict).

Symmetric companion of extra_rival.py: if the small-dense rival gains from steps beyond the SPEC grid, does
the +ft arm also gain from recovery tuning beyond R = 1000? Picked arm at beta 0.05 (seed+kfac-dW-q8 on
planted and global, seed+kfac-dW-q4 on digits10), lr {0.001, 0.003} (planted, global) or {0.01} (digits10),
val at R in {1000, 4000, 16000}, tuning seeds 100-102 (val only). If a longer R is better on val, the arm is
then evaluated once on final seeds 0-9 at that (lr, R), and compared with the extended rival of
extra_rival.jsonl (or the recorded rival when the extended pick equals it).

Uses my reimplementation in rerun.py (which reproduces every builder row it was compared with).

Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python ../verify/E7b_r2/extra_ftlong.py
Output: verify/E7b_r2/extra_ftlong.jsonl, verify/E7b_r2/extra_ftlong_out.txt
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rerun as RR  # noqa: E402  (also puts code/ on sys.path)
import common as C  # noqa: E402

CODE = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:16]
ARM = {'digits10': 'seed+kfac-dW-q4', 'planted': 'seed+kfac-dW-q8', 'global': 'seed+kfac-dW-q8'}
LRS = {'digits10': [0.01], 'planted': [0.001, 0.003], 'global': [0.001, 0.003]}
RS = [1000, 4000, 16000]


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.1f} [{ci['lo']:+.1f}, {ci['hi']:+.1f}] {ci['wins']}/{ci['n']}"


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    lines = []

    def say(s):
        lines.append(s)
        print(s, flush=True)

    wr = open(os.path.join(HERE, 'extra_ftlong.jsonl'), 'a', buffering=1)
    tune_rows = [r for r in C.read_jsonl('e7b_posthoc_tune') if r['kind'] == 'ft_tune' and r['beta'] == 0.05]
    small = C.read_jsonl('e7b_small')
    ext = {}
    p = os.path.join(HERE, 'extra_rival.jsonl')
    if os.path.exists(p):
        with open(p) as f:
            for l in f:
                r = json.loads(l)
                ext[(r['task'], r['seed'])] = r
    say('# Exploratory: +ft with recovery tuning longer than R = 1000 (val picks on tuning seeds; test once)\n')
    for task in ('digits10', 'planted', 'global'):
        arm = ARM[task]
        val = {}
        for s in (100, 101, 102):
            net = RR.Base(task, s)
            _, _, parts = RR.lowrank(net, arm, 0.05)
            for lr in LRS[task]:
                t0 = time.time()
                out, fin, _ = RR.tune_run(net, parts, lr, max(RS), set(RS))
                rec = [r for r in tune_rows if r['task'] == task and r['seed'] == s and r['arm'] == arm and r['lr'] == lr]
                repro = bool(rec) and rec[0]['val_by_R']['1000'] == out[1000][0]
                for R in RS:
                    val.setdefault((lr, R), []).append(out[R][0])
                wr.write(json.dumps(dict(kind='ftlong_tune', task=task, seed=s, arm=arm, lr=lr,
                                         val_by_R={str(R): out[R][0] for R in RS}, finite=fin, repro_R1000=repro,
                                         secs=round(time.time() - t0, 1), code=CODE)) + '\n')
        m = {k: float(np.mean(v)) for k, v in val.items()}
        say(f'- {task} ({arm}) mean val: ' + '; '.join(f'lr {lr} R {R}: {m[(lr, R)]:.4f}' for lr, R in sorted(m)))
        best = max(m, key=lambda k: (m[k], -RS.index(k[1])))
        say(f'  val pick over the extended R grid: lr {best[0]}, R {best[1]}')
        if best[1] == 1000:
            say('  R = 1000 stays best on val: no test run')
            continue
        lr, R = best
        ft = {}
        for s in range(10):
            net = RR.Base(task, s)
            _, _, parts = RR.lowrank(net, arm, 0.05)
            out, fin, _ = RR.tune_run(net, parts, lr, R, {R}, test_at={R})
            ft[s] = out[R][1]
            wr.write(json.dumps(dict(kind='ftlong_final', task=task, seed=s, arm=arm, lr=lr, R=R, val=out[R][0],
                                     test=out[R][1], finite=fin, code=CODE)) + '\n')
        say(f'  +ft (lr {lr}, R {R}) test mean {np.mean(list(ft.values())):.3f}')
        rivals = {}
        if any(k[0] == task for k in ext):
            st = ext[(task, 0)]['steps']
            rivals[f'extended rival small-dense {st} + {R} steps (not run; {st} + 1000 used)'] = {
                s: ext[(task, s)]['test_plus1000'] for s in range(10)}
            rivals[f'extended rival small-dense {st} steps'] = {s: ext[(task, s)]['test'] for s in range(10)}
        rivals['recorded HB6 rival small-dense 8000 + 1000'] = {
            r['seed']: r['test'] for r in small if r['kind'] == 'rival' and r['task'] == task and r['beta'] == 0.05 and r['R'] == 1000}
        for name, rv in rivals.items():
            ci = C.paired_ci([100 * (ft[s] - rv[s]) for s in range(10)])
            say(f'  +ft (lr {lr}, R {R}) - {name}: {fmt(ci)} {mark(ci)}')
    wr.close()
    with open(os.path.join(HERE, 'extra_ftlong_out.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
