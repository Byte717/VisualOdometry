# How stable are the single-seed verdicts of code/x12/last_checks.py parts B and C that the paper prints in S5?
# Same data, same counting, same code (read-only import); only D.SEED changes: 20261223 (as stored) and nine more.
import sys, time
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D
import e28_without_diode_2 as D2
t0 = time.time(); E, ds, pl, own, bad = D.read_public(); A = np.abs; K = lambda m: E[m+'_withK']; U = lambda m: E[m]; five = lambda f: np.mean([f(m) for m in D.FIVE], 0)
LOO = [('all seven', D.SEVEN)]+[('without '+o, [s for s in D.SEVEN if s != o]) for o in D.SEVEN]; runs = ['c']+D.OTHER; val = lambda f, m: f(D.M2)+D.CONST if m == 'c' else f(m)
XF = np.stack([A(U(D.M2)), A(five(U)), A(K(D.M2)), A(five(K)), A(U(D.MA)), A(U(D.DPH))], 1)
XP = np.stack([A(U(D.M2))]+[A(val(U, m)) for m in runs], 1); XT = np.stack([A(K(D.M2))]+[A(val(K, m)) for m in runs], 1)
sc = np.array([[w for w in p.split('/') if w.startswith('scene')][0] if s == 'DIODE' else p for s, p in zip(ds, pl)])
XCU = np.stack([A(U(D.M2)), A(U(D.M2)+D.CONST)]+[A(U(m)) for m in D.OTHER], 1); XCK = np.stack([A(K(D.M2)), A(K(D.M2)+D.CONST)]+[A(K(m)) for m in D.OTHER], 1)
SEEDS = list(range(20261223, 20261233)); rows = {}
def put(k, q): rows.setdefault(k, []).append(q)
for seed in SEEDS:
    D.SEED = seed; F = D.means(XF, ds, own, True); P = D.means(XP, ds, pl); T = D.means(XT, ds, pl)
    for n, S in LOO:
        for title, M, new, old in (('five over MoGe-2, K (F)', F, 3, 2), ('five over MoGe-2, U (F)', F, 1, 0), ('five over MA, U (F)', F, 1, 4), ('five over DPH, U (F)', F, 1, 5), ('const over MoGe-2, U (P)', P, 1, 0)):
            put((title, n), D.gain(M, new, old, S))
        for i, m in enumerate(runs):
            if m == 'c': continue
            put((m+' over MoGe-2, U (P)', n), D.gain(P, 1+i, 0, S)); put((m+' over MoGe-2+c, U (P)', n), D.gain(P, 1+i, 1, S)); put((m+' over MoGe-2, K (P)', n), D.gain(T, 1+i, 0, S))
    a, b = D.means(XCU, ds, sc), D.means(XCK, ds, sc)
    for i, m in enumerate(runs):
        put((m+' over MoGe-2, U, DIODE scenes', 'all seven'), D.gain(a, 1+i, 0, D.SEVEN)); put((m+' over MoGe-2, K, DIODE scenes', 'all seven'), D.gain(b, 1+i, 0, D.SEVEN))
        if m != 'c': put((m+' over MoGe-2+c, U, DIODE scenes', 'all seven'), D.gain(a, 1+i, 1, D.SEVEN))
print('done in %.0f s' % (time.time()-t0))
vd = lambda q: 'above' if q[1] > 0 else 'below' if q[2] < 0 else 'holds'
for k, L in rows.items():
    v = [vd(q) for q in L]
    if len(set(v)) > 1:
        print(f'{k[0]} | {k[1]} | stored {L[0][0]:.2f} [{L[0][1]:.2f}, {L[0][2]:.2f}] {v[0]} | other seeds: lower {min(q[1] for q in L):.2f} to {max(q[1] for q in L):.2f}, upper {min(q[2] for q in L):.2f} to {max(q[2] for q in L):.2f}; verdicts ' + ''.join(x[0] for x in v))
