"""N2: worked example of the head-sensitivity (Gauss-Newton) metric on the scale path, with real data:
teacher / W-bc CLS moments of VOD-E016 (48 fit + 48 selection TRAIN frames; no GT) and the MoGe-2 ViT-L scale head.
Compares (0) no fix, (1) TRA identity-metric CLS re-alignment (as E016), (2) GN-metric re-alignment (k directions),
(3) output affine recalibration.  Units: log-scale errors x100 (lp)."""
import json, math, sys
import numpy as np, torch
torch.set_num_threads(2)
H = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/harness/VOD-E016_tra_eval_z/'
T = np.load(H + 'tra_vitl+TRA_33302b445100.npz'); W = np.load(H + 'tra_vitl-W2401+TRA_20023ec841d7.npz')
sh = torch.load('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/scale_head.pt', weights_only=True)
W1, b1 = sh['scale_head.0.weight'].double().numpy(), sh['scale_head.0.bias'].double().numpy()
W2, b2 = sh['scale_head.2.weight'].double().numpy(), sh['scale_head.2.bias'].double().numpy()
w3, b3 = sh['scale_head.4.weight'].double().numpy()[0], float(sh['scale_head.4.bias'].double().numpy()[0])
def f(C):  # C (n, d) -> log scale (n,)
    h1 = np.maximum(C @ W1.T + b1, 0); h2 = np.maximum(h1 @ W2.T + b2, 0); return h2 @ w3 + b3
def grad(C):
    u1 = C @ W1.T + b1; h1 = np.maximum(u1, 0); u2 = h1 @ W2.T + b2
    g2 = (u2 > 0) * w3[None, :]; g1 = (g2 @ W2) * (u1 > 0); return g1 @ W1     # (n, d)
def mom(z, sp, key='cls'):
    p = f'{sp}__{key}__'; n = int(z[p + 'n'])
    return dict(n=n, s1=z[p + 's1'], t1=z[p + 't1'], ss=z[p + 'ss'], ts=z[p + 'ts'], tt=float(z[p + 'tt']))
out = {}
for sp in ['fit', 'sel']:
    mt, mw = mom(T, sp), mom(W, sp)
    out[f'{sp}_same_frames_t1_maxdiff'] = float(np.max(np.abs(mt['t1'] - mw['t1'])))
    out[f'{sp}_tt_check'] = [float(np.trace(mt['ss'])), mw['tt']]
def joint(sp):
    mt, mw = mom(T, sp), mom(W, sp); n = mw['n']
    mu_t, mu_s = mw['t1'] / n, mw['s1'] / n
    TT, SS, TS = mt['ss'], mw['ss'], mw['ts']           # sums
    return n, mu_t, mu_s, TT, SS, TS
rng = np.random.default_rng(20261225)
def gauss_pairs(sp, N=4000):
    n, mu_t, mu_s, TT, SS, TS = joint(sp)
    Ctt = TT / n - np.outer(mu_t, mu_t); Css = SS / n - np.outer(mu_s, mu_s); Cts = TS / n - np.outer(mu_t, mu_s)
    J = np.block([[Ctt, Cts], [Cts.T, Css]]); J = (J + J.T) / 2
    ev, V = np.linalg.eigh(J); ev = np.clip(ev, 0, None)
    Z = rng.standard_normal((N, len(ev))) * np.sqrt(ev)[None, :]
    X = Z @ V.T + np.concatenate([mu_t, mu_s])[None, :]
    return X[:, :1024], X[:, 1024:]
res = {}
# --- teacher-only: sensitivity metric M = E[g g^T] at teacher CLS (Gaussian surrogate on fit frames)
tf, sf = gauss_pairs('fit'); ts_, ss_ = gauss_pairs('sel')
G = grad(tf); M = G.T @ G / len(G)
evM = np.linalg.eigvalsh(M)[::-1]
n, mu_t, mu_s, TT, SS, TS = joint('fit')
Ctt = TT / n - np.outer(mu_t, mu_t)
g0 = grad(mu_t[None, :])[0]
res['teacher_f_sd_lp_gauss'] = 100 * float(np.std(f(tf)))
res['teacher_f_sd_lp_linear'] = 100 * float(math.sqrt(g0 @ Ctt @ g0))
res['g_norm'] = float(np.linalg.norm(g0)); res['cls_norm'] = float(np.linalg.norm(mu_t)); res['cls_rms_sd'] = float(math.sqrt(np.trace(Ctt)))
res['M_trace'] = float(evM.sum()); res['M_top_frac'] = [float(evM[:k].sum() / evM.sum()) for k in (1, 2, 4, 8, 16, 32)]
res['M_eff_rank'] = float(evM.sum() ** 2 / (evM ** 2).sum())
# --- W-bc CLS error on train frames in the GN metric (linear, exact moments) and exact nonlinear (Gaussian)
def err_moments(sp, A=None, c=None):
    """E over the sp frames of (t - (A s + c))(...)^T, exact from moments (A = I, c = 0 if None)."""
    n, mu_t, mu_s, TT, SS, TS = joint(sp)
    if A is None: A = np.eye(1024); c = np.zeros(1024)
    ET = TT / n; ES = SS / n; ETS = TS / n
    Q = ET - ETS @ A.T - A @ ETS.T + A @ ES @ A.T
    m = mu_t - A @ mu_s - c
    Q = Q - np.outer(mu_t - A @ mu_s, c) - np.outer(c, mu_t - A @ mu_s) + np.outer(c, c)
    return Q, m       # second moment, mean of the error
def report(name, A, c, sp='sel'):
    Q, m = err_moments(sp, A, c)
    r = dict(gn_rms_lp=100 * math.sqrt(max(np.trace(M @ Q), 0)), gn_bias_lp=100 * float(g0 @ m) * -1,
             id_rel=float(np.trace(Q) / (np.trace(joint(sp)[3]) / joint(sp)[0])))
    tt, ss = (tf, sf) if sp == 'fit' else (ts_, ss_)
    shat = ss if A is None else ss @ A.T + c[None, :]
    d = f(shat) - f(tt); r.update(mc_bias_lp=100 * float(d.mean()), mc_rms_lp=100 * float(np.sqrt((d ** 2).mean())))
    res[name] = r
for sp in ['fit', 'sel']:
    report(f'none_{sp}', None, None, sp)
def tra(sp, ratio, prior):
    n, mu_t, mu_s, TT, SS, TS = joint(sp)
    css = SS - n * np.outer(mu_s, mu_s); css = (css + css.T) / 2; cts = TS - n * np.outer(mu_t, mu_s)
    lam = ratio * np.trace(css) / 1024
    if prior == 'identity': cts = cts + lam * np.eye(1024)
    A = np.linalg.solve(css + lam * np.eye(1024), cts.T).T
    return A, mu_t - A @ mu_s
for ratio in (0.01, 0.1, 1.0):
    for prior in ('zero', 'identity'):
        A, c = tra('fit', ratio, prior); report(f'tra_{prior}_{ratio}', A, c)
# GN metric re-alignment: only the top-k eigen-directions V_k of M are re-fit (prior = identity there)
evals, evecs = np.linalg.eigh(M); evecs = evecs[:, ::-1]
def gn_fit(k, ratio):
    n, mu_t, mu_s, TT, SS, TS = joint('fit')
    V = evecs[:, :k]
    css = SS - n * np.outer(mu_s, mu_s); css = (css + css.T) / 2; cts = TS - n * np.outer(mu_t, mu_s)
    lam = ratio * np.trace(css) / 1024
    B = np.linalg.solve(css + lam * np.eye(1024), (V.T @ cts + lam * V.T).T).T      # (k, d)
    ck = V.T @ mu_t - B @ mu_s
    A = np.eye(1024) + V @ (B - V.T); c = V @ ck
    return A, c
for k in (1, 4, 16, 64):
    for ratio in (0.01, 0.1, 1.0):
        A, c = gn_fit(k, ratio); report(f'gn_k{k}_{ratio}', A, c)
# output affine recalibration of f (fit on fit-split Gaussian pairs)
a_, b_ = np.polyfit(f(sf), f(tf), 1)
d = a_ * f(ss_) + b_ - f(ts_); res['affine_out_sel'] = dict(a=float(a_), b=float(b_), mc_bias_lp=100 * float(d.mean()), mc_rms_lp=100 * float(np.sqrt((d ** 2).mean())))
d = f(ss_) - f(sf).mean() + f(tf).mean() - f(ts_); res['const_out_sel'] = dict(mc_bias_lp=100 * float(d.mean()), mc_rms_lp=100 * float(np.sqrt((d ** 2).mean())))
# teacher-self TRA (vitl+TRA): identity map damaged by the n<d ridge; GN-metric version
json.dump(dict(checks=out, res=res), open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a3_cls_gn.json', 'w'), indent=1)
print(json.dumps(out)); 
for k, v in res.items(): print(k, v if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()})
# --- low-variance two-sided GN estimator: correct only V_k^T (output side, what the head reads) from an m-dim input
#     projection z = U_m^T (s - mu_s) of the student CLS (U_m = top-m eigenvectors of the fit-split student scatter):
#     V_k^T t ~ V_k^T s + B z + c   (prior: no correction), ridge on B.
n, mu_t, mu_s, TT, SS, TS = joint('fit')
css = SS / n - np.outer(mu_s, mu_s); css = (css + css.T) / 2
evs, Us = np.linalg.eigh(css); Us = Us[:, ::-1]
def two_sided(k, m, ratio=0.1):
    V = evecs[:, :k]; U = Us[:, :m]
    # moments of r = V^T (t - s) and z = U^T (s - mu_s) on the fit split
    Ett = TT / n; Ess = SS / n; Ets = TS / n
    Cts = Ets - np.outer(mu_t, mu_s); Css = css
    Crz = V.T @ (Cts - Css) @ U            # cov(V^T(t - s), U^T s)
    Czz = U.T @ Css @ U
    lam = ratio * np.trace(Czz) / m
    B = np.linalg.solve(Czz + lam * np.eye(m), Crz.T).T     # (k, m)
    c_r = V.T @ (mu_t - mu_s)                             # mean correction
    # as an affine map of s: s_hat = s + V (B U^T (s - mu_s) + c_r)
    A = np.eye(1024) + V @ B @ U.T; c = V @ (c_r - B @ U.T @ mu_s)
    return A, c
for k in (1, 4, 16):
    for m in (2, 4, 8, 16, 32):
        A, c = two_sided(k, m); report(f'gn2_k{k}_m{m}', A, c)
A, c = two_sided(16, 0) if False else (np.eye(1024), V := None) if False else (None, None)
# bias-only correction along V_16 (m = 0)
V = evecs[:, :16]; c = V @ (V.T @ (mu_t - mu_s)); report('gn_bias_only_k16', np.eye(1024), c)
for k, v in res.items():
    if k.startswith('gn2') or k.startswith('gn_bias'): print(k, {a: round(b, 3) for a, b in v.items()})
json.dump(dict(checks=out, res=res), open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a3_cls_gn.json', 'w'), indent=1)
