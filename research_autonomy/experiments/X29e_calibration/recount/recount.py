"""X29e blind recount (R§2, R§3, five cells). Own code; X29 / X29c helpers imported read-only."""
import os, sys, time
import numpy as np
from scipy.stats import t as tdist, norm
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path += [f'{X}/X29_verdict_ledger/code', f'{X}/X29c_joint_band/code']
import x29_ledger as L
from x29c_joint import swap_mask
SEVEN, OTHER, M2, SEED, DRAWS = L.SEVEN, list(L.OTHER), L.M2, L.SEED, L.DRAWS
T0 = time.process_time()
e, ds, blk, fn = L.read_cut()
ctx = L.Ctx(ds, blk)
W = ctx.w(SEED)
P = np.array([ctx.P[s] for s in SEVEN])
f = np.sqrt(P / (P - 1)) * tdist.ppf(.975, P - 1) / norm.ppf(.975)
GRID = [round(.70 + .05 * i, 2) for i in range(47)]
USUAL = np.ones(7)
mult = lambda k: np.maximum(1, k * f)


def score(M, m):
    """M: list of 7 arrays (DRAWS+1) x C; m: 7 factors. Seven-set score of the widened draws."""
    return sum(A[0] + m[i] * (A - A[0]) for i, A in enumerate(M)) / 7


def gain(S, ia, ib):
    return 100 * (1 - S[:, ia] / S[:, ib])


def q3(g):
    lo, hi = np.percentile(g[1:], [2.5, 97.5], axis=0)
    return g[0], lo, hi


def cls(lo, hi):
    return 'ahead' if lo > 0 else 'behind' if hi < 0 else 'not shown'


print('OTHER', OTHER)
print('places', dict(zip(SEVEN, P.tolist())))
print('f_s', dict(zip(SEVEN, np.round(f, 6).tolist())))

# Task 1
n = len(OTHER); ia, ib = np.arange(n), np.arange(n, 2 * n)
keys = ['usual'] + GRID
dec = {k: 0 for k in keys}
for i in range(400):
    flip = swap_mask(i, blk, ds)
    A, B = [], []
    for m in OTHER:
        a, b = np.abs(e['cut', m, 'U']), np.abs(e['cut', M2, 'U'])
        A.append(np.where(flip, b, a)); B.append(np.where(flip, a, b))
    d = ctx.setmeans(np.stack(A + B, 1), SEED, False)
    M = [d[s] for s in SEVEN]
    D = [x - x[0] for x in M]
    base = sum(x[0] for x in M) / 7
    for k in keys:
        m = USUAL if k == 'usual' else mult(k)
        S = base + sum(m[j] * D[j] for j in range(7)) / 7
        _, lo, hi = q3(gain(S, ia, ib))
        dec[k] += int(((lo > 0) | (hi < 0)).sum())
    if i % 100 == 99:
        print('family', i + 1, 'cpu', round(time.process_time() - T0, 1), flush=True)
for k in keys:
    print('decided', k, dec[k], round(dec[k] / 7200, 5))
ok = [k for k in GRID if dec[k] / 7200 <= .05]
kappa = ok[0]
mk = mult(kappa)
print('kappa', kappa, 'factors', dict(zip(SEVEN, mk.tolist())))

# Task 2
MA = 'metricanything_pointmap'
assert MA in OTHER
pm = {}
for s in SEVEN:
    k = ds == s
    u, j = np.unique(blk[k], return_inverse=True)
    c = np.bincount(j)
    b0 = np.bincount(j, np.abs(e['cut', M2, 'U'])[k]) / c
    a0 = np.bincount(j, np.abs(e['cut', MA, 'U'])[k]) / c
    assert len(u) == ctx.P[s]
    tau_raw = np.std(np.log(a0 / b0), ddof=1)
    pm[s] = (b0.mean(), np.std(np.log(b0), ddof=1), min(tau_raw, .47))
    print('synth par', s, 'mu', pm[s][0], 'sig', pm[s][1], 'tau raw', tau_raw, 'used', pm[s][2])
cov = {'usual': 0, 'calibrated': 0}
for i in range(400):
    g = np.random.default_rng([20261227, i])
    M = []
    for s in SEVEN:
        mu, sig, tau = pm[s]; p = ctx.P[s]
        z = g.standard_normal(p)
        eps = g.laplace(0, 1 / np.sqrt(2), p)
        b = mu * np.exp(sig * z - sig ** 2 / 2)
        a = .9 * b * np.exp(tau * eps) * (1 - tau ** 2 / 2)
        M.append(W[s] @ np.column_stack([a, b]) / p)
    for name, m in (('usual', USUAL), ('calibrated', mk)):
        _, lo, hi = q3(gain(score(M, m), 0, 1))
        cov[name] += int(lo <= 10. <= hi)
print('synthetic covered of 400', cov)

# Task 3
for r in ['foundationgeo', 'unidepth_v2', 'depthpro2_b', 'unik3d', 'moge2_vitb']:
    if r not in OTHER:
        print('MISSING', r); continue
    d = ctx.setmeans(np.stack([np.abs(e['cut', r, 'U']), np.abs(e['cut', M2, 'U'])], 1), SEED, False)
    M = [d[s] for s in SEVEN]
    for name, m in (('usual', USUAL), ('calibrated', mk)):
        S = score(M, m)
        p, lo, hi = q3(gain(S, 0, 1))
        print('cell', r, name, f'{p:.4f} {lo:.4f} {hi:.4f}', cls(lo, hi), 'draws<=0', int((S[1:] <= 0).sum()))
print('cpu_minutes', round((time.process_time() - T0) / 60, 2))
