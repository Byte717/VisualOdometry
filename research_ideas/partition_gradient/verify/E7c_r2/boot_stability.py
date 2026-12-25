"""Review E7c round 2: stability of borderline marks over 200 bootstrap seeds (common.paired_ci, seed 0..199)."""
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else 'FAILS' if c['hi'] < 0.5 else 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    T = defaultdict(dict)
    for f in ['e7c_final_primary_s0', 'e7c_final_primary_s1', 'e7c_fill_final_s0', 'e7c_fill_final_s1']:
        for r in C.read_jsonl(f):
            T[(r['task'], r['beta'], r['arm'], 'final')][r['seed']] = r['test']
    for f in ['e7c_fill_fresh_s0', 'e7c_fill_fresh_s1']:
        for r in C.read_jsonl(f):
            T[(r['task'], r['beta'], r['arm'], 'fresh')][r['seed']] = r['test']
    cells = [('planted', 0.1, 'lora-gboth', 'lora-u', 'final', 'HC1 planted'),
             ('planted', 0.1, 'warm-proj', 'lora-u', 'final', 'HC3 planted'),
             ('global', 0.1, 'warm-proj', 'small-dense', 'final', 'HC2 global'),
             ('digits10', 0.1, 'lora-galloc', 'small-dense', 'final', 'HC2 digits10'),
             ('planted', 0.1, 'lora-ufill', 'lora-u', 'final', 'ufill - u planted'),
             ('planted', 0.1, 'lora-gboth', 'lora-ufill', 'final', 'gboth - ufill planted'),
             ('planted', 0.1, 'lora-gboth', 'lora-ufill', 'fresh', 'gboth - ufill planted, fresh'),
             ('global', 0.1, 'lora-gboth', 'lora-ufill', 'final', 'gboth - ufill global'),
             ('global', 0.1, 'lora-gboth', 'lora-ufill', 'fresh', 'gboth - ufill global, fresh'),
             ('digits10', 0.05, 'lora-galloc', 'lora-ufill', 'final', 'galloc - ufill digits10 b0.05'),
             ('digits10', 0.1, 'lora-galloc', 'lora-ufill', 'fresh', 'galloc - ufill digits10, fresh')]
    for t, b, a1, a2, k, name in cells:
        A, B = T[(t, b, a1, k)], T[(t, b, a2, k)]
        s = sorted(set(A) & set(B))
        d = [100 * (A[x] - B[x]) for x in s]
        m0 = mark(C.paired_ci(d))
        ms = [mark(C.paired_ci(d, seed=q)) for q in range(200)]
        print(f'- {name}: mark at bootstrap seed 0 {m0}; same mark in {sum(m == m0 for m in ms)}/200 bootstrap seeds '
              f'({", ".join(f"{w} {ms.count(w)}" for w in ("WORKS", "UNCLEAR", "FAILS") if ms.count(w))})')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
