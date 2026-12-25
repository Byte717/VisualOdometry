"""Review E7c round 2 (exploratory): pooled seeds 0-19 for the HC1 decomposition at beta 0.1, pre-registered grid
picks (seeds 0-9 from the final rows, seeds 10-19 from e7c_fill_fresh). Paired over 20 seeds, common.paired_ci."""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import common as C  # noqa: E402

PAIRS = [('lora-gboth', 'lora-u'), ('lora-ufill', 'lora-u'), ('lora-galloc', 'lora-ufill'), ('lora-gboth', 'lora-ginit-fill'),
         ('lora-ginit-fill', 'lora-ufill'), ('lora-gboth', 'lora-galloc'), ('lora-gboth', 'lora-ufill'), ('lora-ginit', 'lora-u')]


def mark(c):
    return 'WORKS' if c['mean'] >= 0.5 and c['lo'] > 0 else 'FAILS' if c['hi'] < 0.5 else 'UNCLEAR'


def main(argc: int, *argv: str) -> int:
    T = defaultdict(dict)
    for f in ['e7c_final_primary_s0', 'e7c_final_primary_s1', 'e7c_fill_final_s0', 'e7c_fill_final_s1',
              'e7c_fill_fresh_s0', 'e7c_fill_fresh_s1']:
        for r in C.read_jsonl(f):
            if r['beta'] == 0.1:
                T[(r['task'], r['arm'])][r['seed']] = r['test']
    for a1, a2 in PAIRS:
        cells = []
        for t in ['digits10', 'planted', 'global']:
            s = sorted(set(T[(t, a1)]) & set(T[(t, a2)]))
            assert s == list(range(20)), (t, a1, a2, s)
            c = C.paired_ci([100 * (T[(t, a1)][x] - T[(t, a2)][x]) for x in s])
            cells.append(f"{t} {c['mean']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['wins']}/{c['n']} {mark(c)}")
        print(f'{a1} - {a2}: ' + '; '.join(cells))
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
