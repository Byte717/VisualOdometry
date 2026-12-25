"""Blind recount of Table S4 (paper draft 10, S7) from raw per-answer records.

Inputs (read only):
  experiments/X14_old_truth/answers/{a,b}{1..5}.csv  readers' answers, one line per drawing
  experiments/X14_old_truth/result/key.json          per drawing: set, place, role (real/plant), fault, r1, r2
Reader 1 = files a1..a5 (drawing numbers r1), reader 2 = files b1..b5 (drawing numbers r2).
Output: counts.json in this folder.
"""
import csv
import glob
import json
import os
from collections import Counter, defaultdict

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
X14 = os.path.join(ROOT, 'experiments/X14_old_truth')
OUT = os.path.dirname(os.path.abspath(__file__))

# image coordinates: x right, y down; key.json direction 90 = down, 270 = up
SIDE_DEG = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135,
            'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315}
SETS = ['NYUv2', 'iBims-1', 'DIODE', 'KITTI', 'DDAD', 'RELLIS-3D', 'ETH3D', 'HAMMER', 'ZEDD', 'FIORD']


def load(prefix):
    out = {}
    for f in sorted(glob.glob(os.path.join(X14, 'answers', prefix + '*.csv'))):
        with open(f, newline='') as fh:
            for r in csv.DictReader(fh):
                n = r['number'].strip()
                assert n not in out, (f, n)
                out[n] = {k: (v or '').strip() for k, v in r.items()}
    return out


def angdiff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def found(ans, fault):
    if ans['verdict'] != 'wrong':
        return False
    side = ans['side'].lower()
    if side not in SIDE_DEG:
        return False  # outward / inward / mixed / empty: not the planted up/down side
    return angdiff(SIDE_DEG[side], fault['direction']) <= 45


def main(argc: int, *argv: str) -> int:
    key = json.load(open(os.path.join(X14, 'result/key.json')))
    A, B = load('a'), load('b')
    assert len(A) == 130 and len(B) == 130 and len(key) == 130
    assert sorted(e['r1'] for e in key) == sorted(A) and sorted(e['r2'] for e in key) == sorted(B)
    res = {}
    checks = {}
    for s in SETS:
        real = [e for e in key if e['set'] == s and e['role'] == 'real']
        plant = [e for e in key if e['set'] == s and e['role'] == 'plant']
        pairs = Counter()
        for e in real:
            va, vb = A[e['r1']]['verdict'], B[e['r2']]['verdict']
            pairs[tuple(sorted([va, vb]))] += 1
        f1 = f2 = 0
        n1 = n2 = 0
        for e in plant:
            fa = found(A[e['r1']], e['fault'])
            fb = found(B[e['r2']], e['fault'])
            if e['fault']['times'] == 1:
                f1 += fa + fb; n1 += 2
            else:
                f2 += fa + fb; n2 += 2
        res[s] = {
            'photos': len(real),
            'distinct_places_real': len({e['place'] for e in real}),
            'right_both': pairs[('right', 'right')],
            'cannot_both': pairs[('cannot say', 'cannot say')],
            'wrong_both': pairs[('wrong', 'wrong')],
            'wrong_cannot': pairs[('cannot say', 'wrong')],
            'right_cannot': pairs[('cannot say', 'right')],
            'right_wrong': pairs[('right', 'wrong')],
            'found_size1': f1, 'readings_size1': n1,
            'found_double': f2, 'readings_double': n2,
            'planted_photos_size1': sum(e['fault']['times'] == 1 for e in plant),
            'planted_photos_double': sum(e['fault']['times'] == 2 for e in plant),
            'planted_places_in_real': sum(e['place'] in {r['place'] for r in real} for e in plant),
        }
    # made-up pictures (not a row of this group, check only)
    mk = [e for e in key if e['set'] == 'made-up']
    checks['made_up'] = [(e['id'], e['role'], A[e['r1']]['verdict'], A[e['r1']]['side'],
                          B[e['r2']]['verdict'], B[e['r2']]['side']) for e in mk]
    # agreement on all 130 drawings (check only)
    checks['same_verdict_130'] = sum(A[e['r1']]['verdict'] == B[e['r2']]['verdict'] for e in key)
    json.dump({'per_set': res, 'checks': checks}, open(os.path.join(OUT, 'counts.json'), 'w'), indent=1)
    for s in SETS:
        print(s, res[s])
    print(checks)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
