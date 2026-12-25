"""Reviewer round 2 (E5): compare the copied script's rows (results/verify_E5_r2.jsonl) with the builder's
(results/e5_training.jsonl, code f68c8411cf2bff3e): every choice row (LR, steps, p_off, schedule, LR tables),
every tune row (val accuracy, per (task, arm, seed, lr)) and every final row (all recorded fields) for the
re-run seeds. No training.

Usage: compare_repro.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code'))
import common as C  # noqa: E402

BUILDER = 'f68c8411cf2bff3e'
SKIP = {'code', 't', 'sec'}


def main(argc: int, *argv: str) -> int:
    mine = C.read_jsonl('verify_E5_r2')
    ids = {r['code'] for r in mine}
    theirs = [r for r in C.read_jsonl('e5_training') if r.get('code') == BUILDER]
    print(f'my identities {ids}; my rows {len(mine)}; builder rows {len(theirs)}')
    bad = 0
    # choices
    bc = {(r['task'], r['arm']): r for r in theirs if r['kind'] == 'choice'}
    mc = {(r['task'], r['arm']): r for r in mine if r['kind'] == 'choice'}
    for k in sorted(bc):
        a, b = mc.get(k), bc[k]
        if a is None:
            print('MISSING choice', k)
            bad += 1
            continue
        same = all(json.dumps(a.get(f), sort_keys=True) == json.dumps(b.get(f), sort_keys=True)
                   for f in ('lr', 'steps', 'extra', 'table'))
        if not same:
            bad += 1
            print('CHOICE MISMATCH', k, {f: (a.get(f), b.get(f)) for f in ('lr', 'steps', 'extra')})
    print(f'choices compared {len(bc)}')
    # tune rows
    bt = {(r['task'], r['arm'], r['seed'], r['lr']): r for r in theirs if r['kind'] == 'tune'}
    mt = {(r['task'], r['arm'], r['seed'], r['lr']): r for r in mine if r['kind'] == 'tune'}
    nt = 0
    for k, b in bt.items():
        a = mt.get(k)
        if a is None:
            print('MISSING tune', k)
            bad += 1
            continue
        nt += 1
        diffs = [f for f in set(a) | set(b) if f not in SKIP and
                 json.dumps(a.get(f), sort_keys=True) != json.dumps(b.get(f), sort_keys=True)]
        if diffs:
            bad += 1
            print('TUNE MISMATCH', k, diffs[:5])
    print(f'tune rows compared {nt}')
    # final rows
    bf = {(r['task'], r['arm'], r['seed']): r for r in theirs if r['kind'] == 'final'}
    nf = 0
    for a in (r for r in mine if r['kind'] == 'final'):
        k = (a['task'], a['arm'], a['seed'])
        b = bf[k]
        nf += 1
        diffs = [f for f in set(a) | set(b) if f not in SKIP and
                 json.dumps(a.get(f), sort_keys=True) != json.dumps(b.get(f), sort_keys=True)]
        if diffs:
            bad += 1
            print('FINAL MISMATCH', k, [(f, a.get(f), b.get(f)) for f in diffs][:4])
    print(f'final rows compared {nf} (every field except code, timestamp and wall seconds)')
    print('RESULT', 'IDENTICAL' if bad == 0 else f'{bad} MISMATCHES')
    return 0 if bad == 0 else 3


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
