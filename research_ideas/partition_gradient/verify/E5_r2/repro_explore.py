"""Reviewer round 2 (E5): reproduce a few exploratory runs of code/e5_explore.py (code d1ca2001f2abea78) with its
own unchanged variant() and e5_training.train, at the builder's recorded explore choices, and compare every
recorded field with results/e5_explore.jsonl. Records go to results/verify_E5_r2_explore.jsonl.

Usage: repro_explore.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
import common as C  # noqa: E402
import e5_explore as X  # noqa: E402
import e5_training as E  # noqa: E402

BUILDER = 'd1ca2001f2abea78'
RUNS = [('planted', 'stop_equal', 2), ('planted', 'freeze0', 6), ('planted', 'prune_low', 2), ('planted', 'prune_high', 6),
        ('planted', 'small_fixed', 2), ('digits10', 'prune_rand', 6), ('planted', 'gate', 17)]
SKIP = {'code', 't', 'sec'}


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    assert C.code_identity(*X.CODE_PATHS) == BUILDER, 'explore files changed since the builder ran'
    rows = [r for r in C.read_jsonl(X.NAME) if r.get('code') == BUILDER]
    rec = C.Recorder('verify_E5_r2_explore', X.CODE_PATHS + [os.path.abspath(__file__)])
    bad = 0
    for task, arm, seed in RUNS:
        b = [r for r in rows if r['kind'] == 'final' and r['task'] == task and r['arm'] == arm and r['seed'] == seed]
        assert len(b) == 1
        b = b[0]
        with X.variant(arm):
            r = E.train(task, X.BASE_ARM.get(arm, arm), seed, b['lr'], b['steps'], b.get('extra'), read_test=True)
        row = dict(kind='final', task=task, arm=arm, seed=seed, lr=b['lr'], steps=b['steps'], extra=b.get('extra'), **r)
        rec.write(**row)
        diffs = [f for f in set(row) | set(b) if f not in SKIP and
                 json.dumps(row.get(f), sort_keys=True) != json.dumps(b.get(f), sort_keys=True)]
        bad += bool(diffs)
        print(f'{task} {arm} seed {seed} lr {b["lr"]} steps {b["steps"]}: test {r["test_acc"]:.4f} vs builder '
              f'{b["test_acc"]:.4f}; differing fields {diffs}', flush=True)
    print('RESULT', 'IDENTICAL' if bad == 0 else f'{bad} MISMATCHES')
    return 0 if bad == 0 else 3


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
