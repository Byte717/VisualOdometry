"""Verifier: Check 2 hand example of HYB Theorem 1 and the full-width PS toy number; random-instance test of the
Pythagoras split and of joint optimality (ridge->PS vs direct numerical minimisation) for fixed K."""
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=6)
Sa = np.array([[1, .8], [.8, 1]]); Sb = np.array([[1, .5], [.5, 1]])
Wa = np.array([[1., 2.]]); Wb = np.array([[1.5, 1.]])
K, P = [0], [1]
def target(W, S):
    return W[:, K] + W[:, P] @ S[np.ix_(P, K)] @ np.linalg.inv(S[np.ix_(K, K)])
def schur(W, S):
    Sc = S[np.ix_(P, P)] - S[np.ix_(P, K)] @ np.linalg.inv(S[np.ix_(K, K)]) @ S[np.ix_(K, P)]
    return float(np.trace(W[:, P] @ Sc @ W[:, P].T))
Ta, Tb = target(Wa, Sa), target(Wb, Sb)
print('targets', Ta, Tb, 'schur', schur(Wa, Sa), schur(Wb, Sb))
Ca, Cb = Sa[np.ix_(K, K)], Sb[np.ix_(K, K)]
Pm = Ca @ np.linalg.inv(Ca + Cb) @ Cb
D = Ta - Tb
Ws = ((Ta) @ Ca + (Tb) @ Cb) @ np.linalg.inv(Ca + Cb)
tie = float(D @ Pm @ D.T)
print('P', Pm, 'D', D, 'tie', tie, 'Ws', Ws)
def direct(W, S, We):
    R = W.copy(); R[:, K] -= We
    return float(np.trace(R @ S @ R.T))
print('direct a', direct(Wa, Sa, Ws), 'b', direct(Wb, Sb, Ws), 'sum', direct(Wa, Sa, Ws) + direct(Wb, Sb, Ws),
      'decomp', schur(Wa, Sa) + schur(Wb, Sb) + tie)
# full width PS tie r=0
Pf = Sa @ np.linalg.inv(Sa + Sb) @ Sb
Df = Wa - Wb
print('full-width PS r0 error', float(Df @ Pf @ Df.T))
# brute-force check: minimise over a shared 1x2 vector directly
f = lambda w: direct(Wa, Sa, np.zeros((1, 0))) if False else float(((Wa - w) @ Sa @ (Wa - w).T + (Wb - w) @ Sb @ (Wb - w).T)[0, 0])
r = minimize(lambda w: f(w.reshape(1, 2)), np.zeros(2))
print('full-width brute', r.fun)
# random instance: d_out 5, m 12, keep 7, rank r=1 split; compare closed form vs numerical optimum over (Ws, Da, Db)
rng = np.random.default_rng(0)
m, do, k, r = 12, 5, 7, 1
def rand_spd(n):
    A = rng.standard_normal((n, 3 * n)); return A @ A.T / (3 * n)
Sa, Sb = rand_spd(m), rand_spd(m)
Wa, Wb = rng.standard_normal((do, m)), rng.standard_normal((do, m))
K = list(range(k)); P = list(range(k, m))
Ta, Tb = target(Wa, Sa), target(Wb, Sb)
Ca, Cb = Sa[np.ix_(K, K)], Sb[np.ix_(K, K)]
Pm = Ca @ np.linalg.inv(Ca + Cb) @ Cb
D = Ta - Tb
w_, U = np.linalg.eigh(D @ Pm @ D.T); U = U[:, ::-1]; w_ = w_[::-1]
G = U[:, :2*r] @ U[:, :2*r].T @ D
Da = U[:, :r] @ U[:, :r].T @ D; Db = -(U[:, r:2*r] @ U[:, r:2*r].T @ D)
F = D - G
Ws = (Ta - Da + Tb - Db) / 2 + F @ (Ca - Cb) @ np.linalg.inv(Ca + Cb) / 2
cf = direct(Wa, Sa, Ws + Da) + direct(Wb, Sb, Ws + Db)
pred = schur(Wa, Sa) + schur(Wb, Sb) + w_[2*r:].sum()
# numerical: parametrise Ws (do x k), Da = u1 v1^T, Db = u2 v2^T
def obj(z):
    i = 0
    Wsz = z[i:i+do*k].reshape(do, k); i += do*k
    u1 = z[i:i+do]; i += do; v1 = z[i:i+k]; i += k; u2 = z[i:i+do]; i += do; v2 = z[i:i+k]
    return direct(Wa, Sa, Wsz + np.outer(u1, v1)) + direct(Wb, Sb, Wsz + np.outer(u2, v2))
best = np.inf
for s in range(30):
    z0 = rng.standard_normal(do*k + 2*(do+k))
    rr = minimize(obj, z0, method='L-BFGS-B', options=dict(maxiter=20000, maxfun=200000))
    best = min(best, rr.fun)
print('random instance: closed form', cf, 'predicted S+tail', pred, 'numerical best of 30', best)
# is ridge-then-PS better than PS-then-prune (naive)? naive: drop P columns of the full-width PS tie at same K
