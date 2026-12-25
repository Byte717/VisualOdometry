"""C06_lines_claim2 candidate 1: Table 4, DDAD row, c_place, camera unknown.
Paper prints .49 (from code/paper_numbers.py part 1). The provenance comment under Table 4 says the point values agree with
CLAIM2_RULING.md part 2 table 4, which prints +.50. This script computes the exact value with the original functions of
code/paper_numbers.py (table, two_lines, t), and shows where CLAIM2's +.50 comes from (its three-decimal printout +0.495
rounded a second time). Read-only; no file outside the audit folder is written.
usage: python C06_lines_claim2_1.py <folder of the published per-photo results>"""
import json
import os
import re
import sys

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, os.path.join(RA, 'code'))
import numpy as np  # noqa: E402
import paper_numbers as pn  # noqa: E402


def main(argc: int, *argv: str) -> int:
    pub = argv[1] if argc > 1 else '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
    # (a) original logic of paper_numbers.py part 1, point value only (the point value uses no random draw)
    T = pn.table(pub, 'U', sum(pn.LINES, ()))
    G = T['DDAD']; X = np.array([[p[:, :2].mean(), p[:, 2:].mean()] for p in G]); v = pn.two_lines(X)
    print(f'DDAD places {len(X)}; MoGe line {pn.sign(X[:, 0].mean())}, Uni line {pn.sign(X[:, 1].mean())}')
    print(f'original logic (paper_numbers.py two_lines): c = {v[0]:.6f} -> printed {pn.t(v[0], 2)}; c_place = {v[1]:.6f} -> printed {pn.t(v[1], 2)}')
    stored = [l for l in open(os.path.join(RA, 'code', 'paper_numbers.out.txt')) if l.startswith('DDAD (50)')][0]
    print('stored PN part 1 row, unknown camera:', stored.strip())
    paper = [l for l in open(os.path.join(RA, 'reports', 'PAPER_DRAFT.md')) if l.startswith('| DDAD (50)')][0]
    print('paper Table 4 row:', paper.strip())
    # (b) CLAIM2_RULING: its table and the three-decimal printout it was read from
    J = json.load(open(os.path.join(RA, 'experiments', 'X6_claim1', 'evidence', 'recount_x7', 'recount_seed0.json')))
    ex = J['lines']['DDAD']['U']['c_place'][0]
    out0 = [l for l in open(os.path.join(RA, 'experiments', 'X6_claim1', 'evidence', 'recount_x7', 'out0.txt')) if re.match(r'DDAD\s+U avg_MoGe', l)][0]
    p3 = re.search(r'c_place \[([+-][0-9.]+)', out0)[1]
    claim = [l for l in open(os.path.join(RA, 'experiments', 'X6_claim1', 'CLAIM2_RULING.md')) if l.startswith('| DDAD (50)')][0]
    print(f'recount_seed0.json c_place (CLAIM2 recount): {ex:.6f}; out0.txt three-decimal printout: {p3}; CLAIM2 table 4 row (first = no camera): {claim.strip()}')
    print(f'exact rounded once to two decimals: {pn.t(ex, 2)}; printout {p3} rounded half up again: .50 (double rounding)')
    print(f'same value both ways: {abs(ex - v[1]) < 1e-12}. Paper .49 is right; CLAIM2 +.50 is a double rounding; the comment "point values agree" is false for this one cell.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
