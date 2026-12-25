"""C09 candidate 5: experiments/X14_old_truth/count.py:42-44 averages the share of each reader's note. SPEC.md section 5 says "size of a photo
= mean of the two notes". S7 prints the second count for RELLIS-3D as "a share of .31 of the place part, where .25 is the border" (N500).
(a) Original logic: count.judge as it is, on the stored answers, the key and shift.json. The main count is checked against
    result/words.json, and the second count (D134: reader a 069 and 044 as "cannot say") against result/words_second_count.json.
(b) The photo where the readers name different sides (225 and 180 degrees, 6% and 5%), at the mean size of 5.5%, under every way of
    choosing the side that SPEC leaves open: each reader's side, then the mean; the mean direction; side 225 for both; side 180 for both.
Reads only files of experiments/X14_old_truth. usage: py.sh C09_x12_x14_x15_5.py"""
import json
import sys

import numpy as np

X = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth'
sys.path.insert(0, X)
import count as C  # noqa: E402


def main(argc: int, *argv: str) -> int:
    js = lambda f: json.load(open(f'{X}/{f}')); K = js('result/key.json'); U = {r['set']: r for r in js('units.json')}; T = {r['set']: r for r in js('shift_test.json')}; prog = js('result/shift.json')
    R = [C.table(','.join(f'{X}/answers/{q}{p}.csv' for p in range(1, 6))) for q in 'ab']; R2 = [dict(R[0]), R[1]]; R2[0]['069'] = R2[0]['044'] = ('cannot say', None, None)
    for name, RR, f in (('main count', R, 'words.json'), ('second count', R2, 'words_second_count.json')):
        o = C.judge(K, RR, prog, U, T); W = js(f'result/{f}'); same = all(o[s][k] == W[s][k] for s in o for k in o[s])
        print(f'(a) {name}: equals result/{f}: {same}; RELLIS-3D word "{o["RELLIS-3D"]["word"]}", share {o["RELLIS-3D"]["share"]:.4f} -> printed {o["RELLIS-3D"]["share"]:.2f}')
    read, push = C.weigher('RELLIS-3D'); ans = lambda k: tuple(R2[i][k[f'r{i+1}']] for i in (0, 1))
    S = [ans(k) for k in K if k['set'] == 'RELLIS-3D' and k['role'] == 'real' and ans(k)[0][0] == ans(k)[1][0] == 'wrong' and C.near(ans(k)[0][1], ans(k)[1][1])]
    print(f'(b) RELLIS-3D photos called wrong by both to the same side in the second count: {S}')
    other = [np.mean([read(*a[1:])[1] for a in p]) for p in S if p[0][1] == p[1][1]]; diff = [p for p in S if p[0][1] != p[1][1]]; assert len(diff) == 1 and len(other) == 1
    p = diff[0]; size = np.mean([a[2] for a in p]); sides = [a[1] for a in p]
    ways = {'as coded: mean of the two notes\' shares': np.mean([read(*a[1:])[1] for a in p]), 'mean size, each reader\'s side, mean of the two': np.mean([read(s, size)[1] for s in sides]),
            'mean size, mean direction': read(float(np.mean(sides)), size)[1], f'mean size, side {sides[0]} for both': read(sides[0], size)[1], f'mean size, side {sides[1]} for both': read(sides[1], size)[1]}
    print(f'    the photo with different sides {p}: mean size {size}%; the photo with one side {other[0]:.4f} (the same under every way)')
    for w, y in ways.items(): print(f'    {w}: photo {y:.4f}; second-count share {(y+other[0])/2:.4f} -> printed {(y+other[0])/2:.2f}; {">= .25, holds only just" if (y+other[0])/2 >= C.ENOUGH else "< .25"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
