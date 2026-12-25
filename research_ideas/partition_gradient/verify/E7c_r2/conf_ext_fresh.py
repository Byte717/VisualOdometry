"""Review E7c round 2 (exploratory, not pre-registered): do the extended-grid results of RESULT_E7c section 10.4
hold on fresh seeds 10-19?

Question. On global, the RESULT states that budget use explains all of the HC1 gain (pre-registered grid:
lora-gboth - lora-ufill -1.2 FAILS), while with the extended grid lora-gboth beats lora-ufill by +1.0 WORKS and the
gradient directions add +1.3 WORKS. Seeds 10-19 took no part in any pick. Here the extended-grid picks (val, tuning
seeds 100-102, recorded in results/e7c_fill_ext_s*.jsonl as kind 'pick') are run on seeds 10-19 for the cells whose
extended-grid pick differs from the pre-registered pick. Cells whose pick is the same reuse the builder's fresh rows
(results/e7c_fill_fresh_s*.jsonl, same recipe, same seeds), whose sample was rerun bit for bit by rerun.py.

Builder's code (e7c_fill.make), verified bit-exact against the records. Records: conf_ext_fresh.jsonl (this folder).
Usage (from this folder): conf_ext_fresh.py run <shard> <nshards> | conf_ext_fresh.py analyze
"""
import json
import math
import os
import sys
import time
import warnings
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402
import e7c_fill as F  # noqa: E402
import e7c_run as E  # noqa: E402

FRESH = list(range(10, 20))
TASKS = ['planted', 'global']
ARMS = ['lora-u', 'lora-galloc', 'lora-gboth', 'lora-ufill', 'lora-ginit-fill']
OUT = os.path.join(HERE, 'conf_ext_fresh.jsonl')
PAIRS = [('lora-gboth', 'lora-u', 'HC1'), ('lora-ufill', 'lora-u', 'budget spend only'),
         ('lora-galloc', 'lora-ufill', 'gradient ranks, random V'), ('lora-gboth', 'lora-ginit-fill', 'gradient ranks, gradient V'),
         ('lora-ginit-fill', 'lora-ufill', 'gradient directions, fill ranks'), ('lora-gboth', 'lora-galloc', 'directions given gradient ranks'),
         ('lora-gboth', 'lora-ufill', 'all gradient information')]


def ext_picks():
    pk = {}
    for f in ('e7c_fill_ext_s0', 'e7c_fill_ext_s1'):
        for r in C.read_jsonl(f):
            if r['kind'] == 'pick':
                pk[(r['task'], r['arm'])] = (tuple(r['pre']), tuple(r['ext']))
    return pk


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else 'FAILS' if c['hi'] < 0.5 else 'UNCLEAR'


def run(shard, nsh):
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    pk = ext_picks()
    jobs = [(t, a, s) for t in TASKS for a in ARMS for s in FRESH if pk[(t, a)][0][:2] != pk[(t, a)][1][:2]]
    code = C.code_identity(__file__, os.path.join(ROOT, 'code', 'e7c_fill.py'), os.path.join(ROOT, 'code', 'e7c_run.py'),
                           os.path.join(ROOT, 'code', 'common.py'), os.path.join(ROOT, 'code', 'e6c_kfac.py'),
                           os.path.join(ROOT, 'code', 'e6d_alloc.py'))
    with open(OUT, 'a', buffering=1) as f:
        for j, (t, a, s) in enumerate(jobs):
            if j % nsh != shard:
                continue
            lr, st, tv = pk[(t, a)][1]
            base = dict(kind='fresh_ext', task=t, beta=0.1, arm=a, lr=lr, steps=st, tune_val=tv, seed=s, grid='ext', code=code)
            t0 = time.time()
            try:
                D = C.TASKS[t](s)
                net, bat, info = F.make(a, D, s, 0.1, lr, st)
                E.check_budget(info)
                C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, st, lr)
                va, vl = C.evaluate(net, D['Xva'], D['yva'], D['n_out'])
                te, tl = C.evaluate(net, D['Xte'], D['yte'], D['n_out'])
                row = dict(base, val=va, val_loss=vl, test=te, test_loss=tl, diverged=not (math.isfinite(vl) and E.finite(net)),
                           wall_s=round(time.time() - t0, 2), **info)
            except Exception as e:
                row = dict(base, val=None, test=None, error=f'{type(e).__name__}: {e}')
            f.write(json.dumps(row) + '\n')
            print(t, a, s, row.get('test'), flush=True)


def analyze():
    pk = ext_picks()
    X = defaultdict(dict)
    for r in (json.loads(x) for x in open(OUT) if x.strip()):
        assert not r.get('error'), r
        X[(r['task'], r['arm'])][r['seed']] = r['test']
    src = {}
    fresh = C.read_jsonl('e7c_fill_fresh_s0') + C.read_jsonl('e7c_fill_fresh_s1')
    for t in TASKS:
        for a in ARMS:
            if pk[(t, a)][0][:2] == pk[(t, a)][1][:2]:
                rr = [r for r in fresh if r['task'] == t and r['arm'] == a]
                assert all((r['lr'], r['steps']) == pk[(t, a)][1][:2] for r in rr)
                X[(t, a)] = {r['seed']: r['test'] for r in rr}
                src[(t, a)] = 'builder fresh rows (same recipe)'
            else:
                src[(t, a)] = 'new runs (conf_ext_fresh.jsonl)'
            assert sorted(X[(t, a)]) == FRESH, (t, a, sorted(X[(t, a)]))
            m = sum(X[(t, a)].values()) / 10
            print(f'- {t} {a}: ext pick lr {pk[(t, a)][1][0]} / {pk[(t, a)][1][1]}; seeds 10-19 mean test {m:.4f} ({src[(t, a)]})')
    print('\n| difference (extended-grid picks, seeds 10-19) | isolates | planted | global |')
    print('|---|---|---|---|')
    for a1, a2, what in PAIRS:
        cells = []
        for t in TASKS:
            c = C.paired_ci([100 * (X[(t, a1)][s] - X[(t, a2)][s]) for s in FRESH])
            cells.append(f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']} {mark(c)}")
        print(f'| {a1} - {a2} | {what} | ' + ' | '.join(cells) + ' |')
    # pooled with seeds 0-9 of the builder's extended-grid analysis
    ext_f = [r for f in ('e7c_fill_ext_s0', 'e7c_fill_ext_s1') for r in C.read_jsonl(f) if r['kind'] == 'final']
    fin = C.read_jsonl('e7c_final_primary_s0') + C.read_jsonl('e7c_final_primary_s1') + C.read_jsonl('e7c_fill_final_s0') + \
        C.read_jsonl('e7c_fill_final_s1')
    Y = defaultdict(dict)
    for t in TASKS:
        for a in ARMS:
            if pk[(t, a)][0][:2] == pk[(t, a)][1][:2]:
                Y[(t, a)] = {r['seed']: r['test'] for r in fin if r['task'] == t and r['beta'] == 0.1 and r['arm'] == a}
            else:
                Y[(t, a)] = {r['seed']: r['test'] for r in ext_f if r['task'] == t and r['arm'] == a}
            Y[(t, a)].update(X[(t, a)])
            assert sorted(Y[(t, a)]) == list(range(20))
    print('\n| difference (extended-grid picks, seeds 0-19 pooled) | isolates | planted | global |')
    print('|---|---|---|---|')
    for a1, a2, what in PAIRS:
        cells = []
        for t in TASKS:
            c = C.paired_ci([100 * (Y[(t, a1)][s] - Y[(t, a2)][s]) for s in range(20)])
            cells.append(f"{c['mean']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['wins']}/{c['n']} {mark(c)}")
        print(f'| {a1} - {a2} | {what} | ' + ' | '.join(cells) + ' |')
    print('EXIT 0')


def main(argc: int, *argv: str) -> int:
    if argv[1] == 'run':
        run(int(argv[2]), int(argv[3]))
    else:
        analyze()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
