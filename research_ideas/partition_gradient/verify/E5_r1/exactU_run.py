"""Reviewer sensitivity check (exploratory): E5b realloc / realloc_inv and E5c freeze with an ACCURATE
usefulness (8-point Gauss-Legendre line integral per 10-step block, e5_exactU.py) instead of the
builder's 2-point trapezoid. Everything else is the builder's code and protocol: LR from {0.01, 0.03, 0.1}
picked on val with tuning seeds 100-102, steps from the builder's plain_tmg choice, final seeds 0-9,
test read once per (arm, seed). Comparisons use the builder's final rows (same data, init, batches).

Usage: exactU_run.py run <task> <arm,arm,...> | report
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import common as C  # noqa: E402
import e5_exactU as V  # noqa: E402

BUILDER = 'a21eaa02d927729d'


def run(task, arms):
    rec = C.Recorder(V.NAME, V.CODE_PATHS + [os.path.abspath(__file__)])
    ch = V._choices([r for r in C.read_jsonl('e5_training') if r.get('code') == BUILDER], BUILDER, task)
    steps = ch['plain_tmg']['steps']
    for arm in arms:
        val = {}
        for lr in V.LRS:
            v = []
            for s in V.TUNE_SEEDS:
                r = V.train(task, arm, s, lr, steps)
                rec.write(kind='tune', task=task, arm=arm, seed=s, lr=lr, steps=steps, **r)
                v.append(r['val_acc'])
            val[lr] = float(np.mean(v))
            print(f'tune {task} {arm} lr {lr} val {val[lr]:.4f}', flush=True)
        best = max(V.LRS, key=lambda a: (val[a], -V.LRS.index(a)))
        rec.write(kind='choice', task=task, arm=arm, lr=best, steps=steps, table={str(k): v for k, v in val.items()})
        for s in V.FINAL_SEEDS:
            r = V.train(task, arm, s, best, steps, read_test=True)
            rec.write(kind='final', task=task, arm=arm, seed=s, lr=best, steps=steps, **r)
            print(f'final {task} {arm} seed {s} lr {best} val {r["val_acc"]:.4f} test {r["test_acc"]:.4f} '
                  f'{r.get("frozen_at", r.get("widths"))}', flush=True)
    return 0


def report():
    mine = [r for r in C.read_jsonl(V.NAME) if r.get('kind') == 'final']
    main = [r for r in C.read_jsonl('e5_training') if r.get('kind') == 'final' and r.get('code') == BUILDER]
    for task in ('digits10', 'planted'):
        B = {}
        for r in main:
            if r['task'] == task:
                B.setdefault(r['arm'], {})[r['seed']] = r
        X = {}
        for r in mine:
            if r['task'] == task:
                X.setdefault(r['arm'], {})[r['seed']] = r
        if not X:
            continue
        print(f'\n## {task}')
        for arm in sorted(X):
            rs = [X[arm][s] for s in sorted(X[arm])]
            line = f'{arm}_exactU: n {len(rs)} lr {rs[0]["lr"]} test {100 * np.mean([r["test_acc"] for r in rs]):.2f} ' \
                   f'(builder trapezoid {arm}: {100 * np.mean([B[arm][s]["test_acc"] for s in X[arm]]):.2f})'
            if arm == 'freeze':
                sv = np.mean([r['saving'] for r in rs])
                fa = np.array([[(f if f is not None else -1) for f in r['frozen_at']] for r in rs])
                line += f' saving {sv:.3f} frozen_at median {np.median(fa, 0).astype(int).tolist()}'
            else:
                line += f' widths {np.round(np.mean([r["widths"] for r in rs], 0), 1).tolist()} params {np.mean([r["params"] for r in rs]):.0f}'
            print(line)
            refs = [('plain_tmg', B), ('plain_full', B), (arm, B)] + ([('realloc_rand', B)] if arm.startswith('realloc') else [])
            for ref, src in refs:
                seeds = sorted(set(X[arm]) & set(src[ref]))
                d = [100 * (X[arm][s]['test_acc'] - src[ref][s]['test_acc']) for s in seeds]
                c = C.paired_ci(d)
                v = V.verdict_gain(c)
                if arm == 'freeze' and ref == 'plain_tmg':
                    v += '; compute mark ' + V.verdict_compute(np.mean([r['saving'] for r in rs]), c)
                print(f'   vs {ref}{" (builder trapezoid)" if ref == arm else ""}: {c["mean"]:+.2f} [{c["lo"]:+.2f}, '
                      f'{c["hi"]:+.2f}] {c["wins"]}/{c["losses"]} {v}')
        if 'realloc' in X and 'realloc_inv' in X:
            d = [100 * (X['realloc'][s]['test_acc'] - X['realloc_inv'][s]['test_acc']) for s in range(10)]
            c = C.paired_ci(d)
            print(f'realloc_exactU - realloc_inv_exactU: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
                  f'{c["wins"]}/{c["losses"]} {V.verdict_gain(c)}')
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc >= 4 and argv[1] == 'run':
        return run(argv[2], argv[3].split(','))
    if argc >= 2 and argv[1] == 'report':
        return report()
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
