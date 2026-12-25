"""Review round 1 of E9: does a finer decay grid for the compression side change HE9 at the primary cell?
(Exploratory, added by the reviewer after the results were seen.)

1. Tuning seeds 100-102, val only, all-bytes beta 0.05: compression arms (3 arms x b in {3, 4, 8}) at extra decays
   planted / global: lambda in {1e-4, 3e-4}; digits10: lambda 5e-3 was probed in extra.py (count 1049 for W-q b4).
2. For every task: the best configuration over the pre-registered grid plus the extra decays (counts on val, the SPEC's
   tie order). If it differs from the pre-registered pick, train the final seeds 0-9 at its decay and report its
   test and the exploratory HE9 difference against the pre-registered rival pick.

Reuses my reimplementation in rerun.py. Run: cd code && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python
../verify/E9_r1/extra2.py   -> verify/E9_r1/extra2.jsonl, 'EXIT 0' at the end.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import rerun as RR  # noqa: E402

TUNE, FINAL = [100, 101, 102], list(range(10))
ARMS, BITS = ['W-q', 'seed-q', 'seedA-q'], [3, 4, 8]
NV = {'digits10': 359, 'planted': 3000, 'global': 3000}
RIVAL = {'digits10': ('small-q8', 20, 0.01, 4000, 1e-2), 'planted': ('small', 11, 0.01, 8000, 0.0),
         'global': ('small', 11, 0.03, 8000, 0.0)}


def rd(name):
    with open(os.path.join(ROOT, 'results', name + '.jsonl')) as f:
        return [json.loads(l) for l in f if l.strip()]


def mark(ci):
    if ci['mean'] <= -0.5 and ci['hi'] < 0:
        return 'FAILS, HURTS'
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'WORKS'
    if ci['hi'] < 0.5:
        return 'FAILS'
    return 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    import torch
    torch.set_num_threads(1)
    out = open(os.path.join(HERE, 'extra2.jsonl'), 'a', buffering=1)

    def w(**r):
        r['t'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        out.write(json.dumps(r) + '\n')

    tune = [r for r in rd('e9_comp_tune') if r['kind'] == 'arm' and r['beta'] == 0.05 and r['acct'] == 'all']
    cands = {}
    for r in tune:
        k = (r['task'], r['lam'], r['arm'], r['b'])
        cands.setdefault(k, []).append(r)
    cnt = {k: (sum(int(round(r['val'] * NV[k[0]])) for r in v), float(np.mean([r['bytes'] for r in v])))
           for k, v in cands.items()}
    # digits10 extra decays from extra.py
    for r in (json.loads(l) for l in open(os.path.join(HERE, 'extra_comp.jsonl')) if l.strip()):
        k = ('digits10', r['lam'], r['arm'], r['b'])
        cands.setdefault(k, []).append(r)
    for k, v in cands.items():
        if k[0] == 'digits10' and k[1] in (3e-3, 5e-3):
            assert sorted(x['seed'] for x in v) == TUNE
            cnt[k] = (sum(int(round(x['val'] * NV['digits10'])) for x in v), float(np.mean([x['bytes'] for x in v])))
    for task in ('planted', 'global'):
        for lam in (1e-4, 3e-4):
            res = {}
            for s in TUNE:
                net = RR.Net(task, lam, s)
                for arm in ARMS:
                    for b in BITS:
                        o = net.arm(arm, b, 0.05, 'all', False)
                        w(kind='probe', task=task, lam=lam, seed=s, arm=arm, b=b, a_T=net.a_T, **o)
                        res.setdefault((arm, b), []).append(o)
            for (arm, b), v in res.items():
                cnt[(task, lam, arm, b)] = (sum(int(round(o['val'] * NV[task])) for o in v),
                                            float(np.mean([o['bytes'] for o in v])))
    for task in ('digits10', 'planted', 'global'):
        ks = [k for k in cnt if k[0] == task]
        best = sorted(ks, key=lambda k: (-cnt[k][0], k[1], cnt[k][1], ARMS.index(k[2]) * 3 + BITS.index(k[3])))
        grid = [k for k in best if k[1] in (0.0, 1e-3, 1e-2, 3e-2)]
        print(f'{task}: pre-registered grid pick {grid[0]} count {cnt[grid[0]][0]}; with the extra decays: '
              + '; '.join(f'{k} {cnt[k][0]}' for k in best[:4]), flush=True)
        if best[0] == grid[0]:
            continue
        task_, lam, arm, b = best[0]
        tests = {}
        for s in FINAL:
            net = RR.Net(task, lam, s)
            o = net.arm(arm, b, 0.05, 'all', True)
            tests[s] = o['test']
            w(kind='probe_final', task=task, lam=lam, seed=s, arm=arm, b=b, a_T=net.a_T, **o)
        kind, wd, lr, st, lr_lam = RIVAL[task]
        rows = [r for f in ('e9_small_final_f0', 'e9_small_final_f1') for r in rd(f) if r['kind'] == 'final'
                and r['task'] == task and r['small_kind'] == kind and r['width'] == wd and r['lr'] == lr and
                r['steps'] == st and r['lam'] == lr_lam]
        riv = {r['seed']: r['test'] for r in rows}
        pick = {r['seed']: r['test'] for r in rd('e9_comp_final') if r['kind'] == 'arm' and r['task'] == task and
                r['beta'] == 0.05 and r['acct'] == 'all' and (r['lam'], r['arm'], r['b']) == grid[0][1:]}
        ci = C.paired_ci([100 * (tests[s] - riv[s]) for s in FINAL])
        ci2 = C.paired_ci([100 * (tests[s] - pick[s]) for s in FINAL])
        print(f'  probe pick {best[0]}: mean test {np.mean(list(tests.values())):.4f} (pre-registered pick '
              f'{np.mean(list(pick.values())):.4f}); probe - rival {ci["mean"]:+.2f} [{ci["lo"]:+.2f}, {ci["hi"]:+.2f}] '
              f'{ci["wins"]}/10 {mark(ci)}; probe - pre-registered pick {ci2["mean"]:+.2f} [{ci2["lo"]:+.2f}, '
              f'{ci2["hi"]:+.2f}]', flush=True)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
