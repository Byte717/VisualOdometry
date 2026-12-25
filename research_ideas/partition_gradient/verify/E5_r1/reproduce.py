"""Reviewer reproduction of E5 (round 1).

Runs the copied script e5_training_verify.py (identical to code/e5_training.py except NAME =
'verify_E5_r1' and FINAL_SEEDS = [0, 7]) with the builder's recorded choices (LR, steps, p_off,
schedule) taken from results/e5_training.jsonl rows with code a21eaa02d927729d. The copy's own
final() cannot be used unchanged because it looks for choices in its own (empty) JSONL.

Then compares every recorded quantity with the builder's final rows for the same (task, arm, seed).

Usage: reproduce.py run | compare
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code')
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import common as C  # noqa: E402
import e5_training_verify as V  # noqa: E402

BUILDER_CODE = 'a21eaa02d927729d'
TASKS = ('digits10', 'planted')
KEYS = ('val_acc', 'test_acc', 'train_acc', 'guide_acc', 'val_loss', 'test_loss', 'widths', 'params',
        'saving', 'frozen_at', 'gated_frac', 'n_moves', 'guide_cost_rel', 'train_cost_rel')


def run():
    rec = C.Recorder(V.NAME, V.CODE_PATHS + [os.path.abspath(__file__)])
    rows = C.read_jsonl('e5_training')
    for task in TASKS:
        ch = V._choices(rows, BUILDER_CODE, task)
        assert all(a in ch for a in V.ARMS), task
        for s in V.FINAL_SEEDS:
            for arm in V.ARMS:
                c = ch[arm]
                r = V.train(task, arm, s, c['lr'], c['steps'], c.get('extra'), read_test=True)
                rec.write(kind='final', task=task, arm=arm, seed=s, lr=c['lr'], steps=c['steps'],
                          extra=c.get('extra'), builder_code=BUILDER_CODE, **r)
                print(f'{task} {arm:13s} seed {s} val {r["val_acc"]:.4f} test {r["test_acc"]:.4f}', flush=True)
    return 0


def compare():
    mine = [r for r in C.read_jsonl(V.NAME) if r.get('kind') == 'final']
    theirs = {(r['task'], r['arm'], r['seed']): r for r in C.read_jsonl('e5_training')
              if r.get('kind') == 'final' and r.get('code') == BUILDER_CODE}
    n_ok = n_bad = 0
    for r in mine:
        b = theirs[(r['task'], r['arm'], r['seed'])]
        diffs = []
        for k in KEYS:
            if k not in r and k not in b:
                continue
            if r.get(k) != b.get(k):
                diffs.append((k, r.get(k), b.get(k)))
        if diffs:
            n_bad += 1
            print('MISMATCH', r['task'], r['arm'], r['seed'], diffs)
        else:
            n_ok += 1
    print(f'identical rows: {n_ok}; mismatching rows: {n_bad}; compared keys: {KEYS}')
    return 0 if n_bad == 0 else 3


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc >= 2 and argv[1] == 'run':
        return run()
    if argc >= 2 and argv[1] == 'compare':
        return compare()
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
