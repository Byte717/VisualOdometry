"""Skeptic check of R4_hand_1: does S4 disclose the post-halt whole-photo, S8 cut and 43-test audit text? Read-only git show."""
import os, re, subprocess
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../..'))
show = lambda c: subprocess.check_output(['git', '-C', R, 'show', f'{c}:./reports/PAPER_DRAFT.md'], text=True)
def s4(t):
    a = t.index('### S4.'); b = t.index('### S5.', a); return t[a:b]
KEYS = {'cut bullet': '**How photos are cut**', 'whole photos in S4': 'whole photos', 'KITTI 40 photos in S4': '40 old photos of KITTI',
        'after results known in S4': 'after its results were known', 'audit/43 tests in S4': '43 tests', 'killed/failed in S4': 'killed',
        'rejected in S4': 'ejected', 'section 5.6 in S4': '5.6'}
for c, n in (('74a08ce', 'draft 7'), ('458039d', 'draft 8'), ('4884f93', 'draft 9'), ('6bd6ef9', 'draft 10 pre-read'), ('8089f15', 'draft 10')):
    t = show(c); s = s4(t)
    print(c, n, {k: s.count(v) for k, v in KEYS.items()}, '| 43 tests anywhere:', t.count('43 tests'))
t = open(f'{R}/reports/PAPER_DRAFT.md').read(); s = s4(t)
b = next(x for x in s.splitlines() if '**How photos are cut**' in x)
print('\nCUT BULLET (current):', re.sub(r'<!--.*?-->', '', b).strip())
a = next(x for x in t.splitlines() if '43 tests' in x)
i = a.index('Another agent'); print('\nAUDIT SENTENCE (5.6):', a[i:i+420])
l = next(x for x in t.splitlines() if 'full list in S4' in x); j = l.index('Title and abstract'); print('\nSECTION 6:', l[j:j+260])
