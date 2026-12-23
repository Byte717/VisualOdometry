"""Made-up data with a known shared part, before any real number."""
import itertools, sys, time
import numpy as np
from lines_lib import *

def make(rng, L, bias, sp, sq, si, places=(60, 40, 300), per=(1, 9), single=True):
    """e = set average + shared place part + shared photo part + own part; returns E, set, place"""
    E, S, P = [], [], []
    for s, G in enumerate(places):
        for g in range(G):
            n = rng.integers(per[0], per[1] + 1) if s < 2 else 1
            a = rng.normal(0, sp)
            E.append(bias[s] + a + rng.normal(0, sq, (n, 1)) + rng.normal(0, si, (n, L)))
            S += [f's{s}'] * n; P += [f's{s}/{g}'] * n
    return np.vstack(E), np.array(S), np.array(P)

rng = np.random.default_rng(5); t = time.time(); ok = []
def check(name, got, want, tol):
    good = bool(np.all(np.abs(np.asarray(got) - np.asarray(want)) <= tol)); ok.append(good)
    print('PASS' if good else 'FAIL', name, 'got', np.round(got, 4), 'want', np.round(want, 4), 'tol', tol)

# 1 known shared part, large sample
L = 5; bias = rng.normal(0, .15, (3, L)); sp, sq, si = .06, .05, .1
E, S, P = make(rng, L, bias, sp, sq, si, places=(6000, 5000, 20000))
des = Design(['s0', 's1', 's2'], S, P, draws=50)
r = shared_share(des, E)
c0 = np.mean([np.mean([b[i]*b[j] for i in range(L) for j in range(L) if i != j]) for b in bias])
v = (bias**2).mean() + sp**2 + sq**2 + si**2; c = c0 + sp**2 + sq**2
check('c', r['all_sets']['c'], c, 4e-4); check('v', r['all_sets']['v'], v, 5e-4); check('c0', r['all_sets']['c0'], c0, 4e-4)
check('share', r['all_sets']['share'], c/v, .012)
check('share within set', r['all_sets']['share_within_set'], (sp**2+sq**2)/(sp**2+sq**2+si**2), .012)
W, k = subsets(L)
check('measured-c curve equals measured RMS (identity)', r['expected_curves']['measured_c']['rms'], curve_rms(des, E, W, k)['rms'], 1e-12)
# mean |e| with set averages zero: half-normal formula
E0, S0, P0 = make(rng, L, np.zeros((3, L)), sp, sq, si, places=(6000, 5000, 20000))
d0 = Design(['s0', 's1', 's2'], S0, P0, draws=50)
want = [np.sqrt(2/np.pi)*np.sqrt(sp**2+sq**2+si**2/q) for q in range(1, L+1)]
check('mean |e| curve, no set averages', curve_abs(d0, E0, W, k)['point'], want, .0012)
check('expected curve with c0 only, own errors', shared_share(d0, E0)['expected_curves']['set_averages_only']['relative_to_one_line'], 1/np.sqrt(np.arange(1, L+1)), .01)
# 2 the set-average step: data with offsets must give the same curve as data whose offsets are the mean over lines
A = E0.copy(); B_ = E0.copy()
off = rng.normal(0, .2, (3, L))
for s in range(3):
    m = S0 == f's{s}'
    w = np.zeros(m.sum()); u, cd, n = np.unique(P0[m], return_inverse=True, return_counts=True); w = 1/n[cd]/len(u)
    cen = E0[m] - w @ E0[m]
    A[m] = cen + off[s]; B_[m] = cen + off[s].mean()
q2 = curve_abs_common_offset(d0, A, W, k); q1 = curve_abs(d0, B_, W, k)
check('set-average step', q2['point'], q1['point'], 1e-12)
# 3 limits
X = np.repeat(E0[:, :1], L, 1)
check('identical lines: no gain, share 1', [g['point'] for g in curve_abs(d0, X, W, k)['gain_pct']] + [shared_share(d0, X)['all_sets']['share']], [0]*4+[1], 1e-9)
Z = rng.normal(0, .1, E0.shape); cz = curve_abs(d0, Z, W, k)
check('unrelated lines: 1/sqrt(k), share 0', list(np.array(cz['point'])/cz['point'][0]) + [shared_share(d0, Z)['all_sets']['share']], list(1/np.sqrt(np.arange(1, L+1)))+[0], .01)
# 4 slow loops against the matrix code, small uneven data, including every draw
E, S, P = make(rng, 4, bias[:, :4], sp, sq, si, places=(7, 5, 20)); perm = rng.permutation(len(E)); E, S, P = E[perm], S[perm], P[perm]
des = Design(['s0', 's1', 's2'], S, P, draws=30, seed=3); W, k = subsets(4)
def slow(E, reps, adjust):
    res = np.zeros((3, 4))
    for si_, s in enumerate(['s0', 's1', 's2']):
        F = E.copy()
        if adjust:
            m = np.mean([E[P == p].mean(0) for p in reps[si_]], 0); F = E - m + m.mean()
        for K in range(1, 5):
            res[si_, K-1] = np.mean([np.mean([np.abs(F[P == p][:, list(c)].mean(1)).mean() for p in reps[si_]]) for c in itertools.combinations(range(4), K)])
    return res.mean(0)
full = [sorted(set(P[S == s])) for s in ['s0', 's1', 's2']]
check('slow loop, point', curve_abs(des, E, W, k)['point'], slow(E, full, False), 1e-12)
check('slow loop, set-average step', curve_abs_common_offset(des, E, W, k)['point'], slow(E, full, True), 1e-12)
Sm = size_mean(k); _, D = des.summarise(lambda b: np.abs(E[b['idx']] @ W.T) @ Sm)
draws, draws2 = [], []
for b in range(30):
    reps = [[p for p, w in zip(full[i], des.blocks[i]['w'][b]) for _ in range(int(round(w*des.blocks[i]['G'])))] for i in range(3)]
    draws.append(slow(E, reps, False)); draws2.append(slow(E, reps, True))
check('slow loop, all 30 draws', np.abs(D.mean(0) - np.array(draws)).max(), 0, 1e-12)
q = curve_abs_common_offset(des, E, W, k)
check('slow loop, draws with set-average step (interval)', q['ci'], [ci(np.array(draws2)[:, j]) for j in range(4)], 1e-12)
# 5 interval coverage of the gain of the 2nd line and of c/v, truth from the formulas
hit = np.zeros(3); T = 150; W, k = subsets(3); b3 = np.zeros((3, 3)); tv = sp**2+sq**2+si**2; ts = (sp**2+sq**2)/tv
g2 = 100*(1-np.sqrt((sp**2+sq**2+si**2/2)/tv)); m1 = np.sqrt(2/np.pi*tv)
for i in range(T):
    E, S, P = make(rng, 3, b3, sp, sq, si, places=(60, 40, 300)); d = Design(['s0', 's1', 's2'], S, P, draws=300, seed=i)
    c1 = curve_abs(d, E, W, k); lo, hi = c1['gain_pct'][0]['ci']; hit[0] += lo <= g2 <= hi; lo, hi = c1['ci'][0]; hit[1] += lo <= m1 <= hi
    lo, hi = shared_share(d, E)['all_sets']['ci']; hit[2] += lo <= ts <= hi
check('coverage of 95% intervals (gain, mean |e|, share)', hit/T, .95, .06)
# 6 grouping rule
check('grouping', [int(z) for z in [place('KITTI', 'a_drive_1/image_02/3') == 'a_drive_1', place('DIODE', 'val/indoors/scene_1/scan_2/x') == 'indoors/scene_1/scan_2', place('HAMMER', 'scene10_traj1_1/0') == 'scene10', place('DDAD', 'val/0/C') == 'val/0/C']], [1]*4, 0)
print('ALL PASS' if all(ok) else 'SOME FAILED', len(ok), 'checks, %.1f s' % (time.time()-t))
sys.exit(0 if all(ok) else 1)
