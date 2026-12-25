"""S4 'Words written after the halt': which benchmark numbers of draft 10 were absent from the drafts around the halt (D131, 24 Dec 13:31)? Read-only git show."""
import os, subprocess
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
show = lambda c: subprocess.check_output(['git', '-C', R, 'show', f'{c}:./reports/PAPER_DRAFT.md'], text=True)
P = {'whole-photo constant 6.7% [4.0, 9.7]': '6.7% [4.0', 'whole photos': 'whole photos', 'cut leaves 59% on KITTI': 'cut leaves 59', 'audit of 43 tests': '43 tests', 'listed exceptions sentence': 'were there before, except'}
for c, n in (('65c4892', 'last before halt, 23 Dec'), ('e36201a', 'draft 4, 14:30'), ('74a08ce', 'draft 7'), ('8089f15', 'draft 10')):
    t = show(c); print(c, n, {k: t.count(v) for k, v in P.items()})
t = open(f'{R}/reports/PAPER_DRAFT.md').read()
for k in ('**Words written after the halt.**', '**How photos are cut**'):
    l = next(x for x in t.splitlines() if k in x); print('\n' + l)
