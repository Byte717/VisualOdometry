# Does the 1.1% width of DIODE (shares 0..1, as in code/x12/diode_width.py and last_checks.py part A) change
# leave-one-out verdicts that S5 prints with the true camera? Read-only use of code/x12/e28_without_diode.py.
import sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
E, ds, pl, own, bad = D.read_public(); A = np.abs; FULL = float(np.log(1336.3/1321.38)); d = (ds == 'DIODE')*FULL
K = lambda m: E[m+'_withK']; base = K(D.M2); verdict = lambda q: 'above 0' if q[1] > 0 else 'below 0' if q[2] < 0 else 'holds 0'
LOO = [('all seven', D.SEVEN)]+[('without '+o, [s for s in D.SEVEN if s != o]) for o in D.SEVEN]
# 1. average of five over MoGe-2, true camera, counting F, corners of the (a, b) grid of last_checks part A
five = np.mean([K(m) for m in D.FIVE], 0); S = [0., 1.]; cells = [(a, b) for a in S for b in S]
X = np.stack([A(base+a*d) for a in S]+[A(five+(a+4*b)/5*d) for a, b in cells], 1)
for seed in (D.SEED,):
    D.SEED = seed; M = D.means(X, ds, own, True)
    for n, L in LOO:
        if 'DIODE' not in L: continue
        g = [D.gain(M, 2+q, q//2, L) for q in range(4)]
        print(f'five over MoGe-2 K (F) {n}: corners ' + '; '.join(f'{c} {D.t(x, 2)}' for c, x in zip(cells, g)), '| verdicts', sorted({verdict(x) for x in g}))
D.SEED = 20261223
# 2. the 18 runs and the constant over MoGe-2, true camera, counting P, leave one out, corners
runs = ['c']+D.OTHER; val = lambda m: base+D.CONST if m == 'c' else K(m)
M = D.means(np.stack([A(base+a*d) for a in (0, 1)]+[A(val(m)+b*d) for m in runs for b in (0, 1)], 1), ds, pl)
C = [(0, 0), (0, 1), (1, 0), (1, 1)]; ch = 0
for n, L in LOO:
    if 'DIODE' not in L: continue
    for r, m in enumerate(runs):
        q = {c: D.gain(M, 2+2*r+c[1], c[0], L) for c in C if m != 'c' or c[0] == c[1]}; w = {verdict(x) for x in q.values()}
        if len(w) > 1 or (m in ('moge2_vitl_normal', D.DPH) and n in ('without HAMMER', 'without KITTI')):
            ch += len(w) > 1; print(f'   {n}, {m}: ' + '; '.join(f'{c} {D.t(x, 2)}' for c, x in q.items()), '| verdicts', sorted(w))
print('leave-one-out verdict changes (true camera, P):', ch)
# 3. the constant on DIODE alone, true camera (N397 counts per set)
q = {a: D.gain(M, 2+0*2+(a > 0), (a > 0)*1, ['DIODE']) for a in (0, 1)}
print('constant over MoGe-2 on DIODE alone, true camera, share 0 and 1:', {a: D.t(x, 2) for a, x in q.items()})
