"""Independent numerical checks of the SEQ algebra: O2 reduction lemma, ridge-to-prior closed form, PS reduction
(parallel-sum metric, Eckart-Young optimum), common-drift absorption by W_s, PSc bias refit, worked examples (a), (b),
parameter counts and the calibration arithmetic. CPU, float64, small sizes."""
import math
import numpy as np


def sqrtm(C):
    w, V = np.linalg.eigh(C)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def main(argc, *argv):
    rng = np.random.default_rng(0)
    q, p, n = 12, 7, 200000
    # joint (x_t, x_c) with x_c = A x_t + noise
    L = rng.normal(size=(q, q)); Ct_true = L @ L.T / q + 0.1 * np.eye(q)
    A = np.eye(q) * 0.85 + 0.05 * rng.normal(size=(q, q))
    xt = rng.multivariate_normal(np.zeros(q), Ct_true, size=n)
    xc = xt @ A.T + 0.2 * rng.normal(size=(n, q))
    Ctt, Ccc, Ctc = xt.T @ xt / n, xc.T @ xc / n, xt.T @ xc / n
    W = rng.normal(size=(p, q))
    Wt = W @ Ctc @ np.linalg.inv(Ccc)
    Jirr = np.trace(W @ (Ctt - Ctc @ np.linalg.inv(Ccc) @ Ctc.T) @ W.T)
    worst = 0
    for _ in range(5):
        Wh = rng.normal(size=(p, q))
        J = np.mean(np.sum((xt @ W.T - xc @ Wh.T) ** 2, 1))
        Jl = np.linalg.norm((Wh - Wt) @ sqrtm(Ccc)) ** 2 + Jirr
        worst = max(worst, abs(J - Jl) / J)
    print(f'[lemma O2] max rel diff J vs ||(W^-W~)C^1/2||^2+J_irr over 5 random W^: {worst:.2e}; J_irr >= 0: {Jirr:.4f}')
    # ridge toward prior: minimiser of J + lam ||W^ - W0||^2
    W0 = rng.normal(size=(p, q)); lam = 0.3
    Wr = W0 + (W @ Ctc - W0 @ Ccc) @ np.linalg.inv(Ccc + lam * np.eye(q))
    g = -2 * W @ Ctc + 2 * Wr @ Ccc + 2 * lam * (Wr - W0)
    print(f'[ridge prior] gradient norm at closed form: {np.linalg.norm(g):.2e}; W0=W & C_tc=C_cc gives W: '
          f'{np.abs(W + W @ (Ccc - Ccc) @ np.linalg.inv(Ccc + lam * np.eye(q)) - W).max():.1e}')
    # PS reduction
    def rnd_spd(k):
        M = rng.normal(size=(k, k)); return M @ M.T / k + 0.05 * np.eye(k)
    Ca, Cb = rnd_spd(q), rnd_spd(q)
    Wa, Wb = rng.normal(size=(p, q)), rng.normal(size=(p, q))
    S = Ca + Cb
    P = Ca @ np.linalg.inv(S) @ Cb
    print(f'[PS] P symmetric: {np.abs(P - P.T).max():.1e}; P == C_b S^-1 C_a: {np.abs(P - Cb @ np.linalg.inv(S) @ Ca).max():.1e}')
    def J_ps(Wa, Wb, Ca, Cb, Da, Db):
        Ws = ((Wa - Da) @ Ca + (Wb - Db) @ Cb) @ np.linalg.inv(Ca + Cb)
        Ea, Eb = Wa - Ws - Da, Wb - Ws - Db
        return np.trace(Ea @ Ca @ Ea.T) + np.trace(Eb @ Cb @ Eb.T), Ws
    r = 2
    Da0, Db0 = rng.normal(size=(p, r)) @ rng.normal(size=(r, q)), rng.normal(size=(p, r)) @ rng.normal(size=(r, q))
    J1, _ = J_ps(Wa, Wb, Ca, Cb, Da0, Db0)
    G = Da0 - Db0
    J2 = np.linalg.norm((Wa - Wb - G) @ sqrtm(P)) ** 2
    print(f'[PS] J(W_s*) == ||(D-G)P^1/2||^2: rel diff {abs(J1 - J2) / J1:.2e}')
    U, s, Vt = np.linalg.svd((Wa - Wb) @ sqrtm(P))
    Gopt = (U[:, :2 * r] * s[:2 * r]) @ Vt[:2 * r] @ np.linalg.inv(sqrtm(P))
    Jopt = np.linalg.norm((Wa - Wb - Gopt) @ sqrtm(P)) ** 2
    print(f'[PS] Eckart-Young: J at trunc_2r = {Jopt:.6f}, sum_{{i>2r}} s_i^2 = {np.sum(s[2 * r:] ** 2):.6f}; '
          f'random rank-2r G never better: {all(np.linalg.norm((Wa - Wb - rng.normal(size=(p, 2 * r)) @ rng.normal(size=(2 * r, q))) @ sqrtm(P)) ** 2 >= Jopt for _ in range(200))}')
    # split G into two rank-r deltas: J independent of split
    Da1 = (U[:, :r] * s[:r]) @ Vt[:r] @ np.linalg.inv(sqrtm(P)); Db1 = -((U[:, r:2 * r] * s[r:2 * r]) @ Vt[r:2 * r] @ np.linalg.inv(sqrtm(P)))
    Ja, _ = J_ps(Wa, Wb, Ca, Cb, Da1, Db1)
    print(f'[PS] split of G into rank-r deltas attains the optimum: {Ja:.6f} vs {Jopt:.6f}')
    # common drift correction absorbed by W_s at zero cost
    R = rng.normal(size=(p, q))
    Jc, _ = J_ps(Wa + R, Wb + R, Ca, Cb, Da1, Db1)
    print(f'[PS] common R added to both targets leaves J unchanged: {abs(Jc - Ja):.2e}')
    # PSc: private bias refit makes the C-path mean equal the teacher mean; residual is the centred lemma
    mut, muc = rng.normal(size=q), rng.normal(size=q)
    b = rng.normal(size=p); Wh = rng.normal(size=(p, q))
    bprime = W @ mut + b - Wh @ muc
    print(f'[PSc] mean match: {np.abs((W @ mut + b) - (Wh @ muc + bprime)).max():.1e}')
    # worked example (a)
    Wst = 1.0; e_static = 0.2 ** 2 * 1 + 0.25 + 0.01
    vc = 0.64 + 0.01; cov = 0.8
    w2 = cov / vc; e2 = 1.25 - cov ** 2 / vc; jirr = e2; lem = (1 - w2) ** 2 * vc + jirr
    print(f'[ex a] static {e_static:.4f}; O1 coef {0.65 / 0.65:.4f}; O2 coef {w2:.4f} err {e2:.4f} ({100 * (e2 / e_static - 1):+.1f}%); lemma {lem:.4f}')
    # Monte Carlo (a)
    m = 2_000_000
    x = rng.normal(size=(m, 2)) * np.array([1.0, 0.5]); xc_ = 0.8 * x + 0.1 * rng.normal(size=(m, 2))
    y = x.sum(1)
    print(f'[ex a MC] static err {np.mean((y - xc_[:, 0]) ** 2):.4f}, O2 err {np.mean((y - w2 * xc_[:, 0]) ** 2):.4f}')
    # worked example (b)
    Ws0 = 0.75; Jst = (0.5 - Ws0) ** 2 + (1 - 2 * Ws0 * 0.8 + Ws0 ** 2 * 0.65)
    Wtb = 0.8 / 0.65; Ws2 = (0.5 * 1 + Wtb * 0.65) / 1.65; Pcc = 1 * 0.65 / 1.65
    J2b = Pcc * (0.5 - Wtb) ** 2 + (1 - 0.64 / 0.65)
    # direct
    J2d = (0.5 - Ws2) ** 2 + (1 - 2 * Ws2 * 0.8 + Ws2 ** 2 * 0.65)
    print(f'[ex b] r=0 static {Jst:.4f}; O2 W_s {Ws2:.4f} P^cc {Pcc:.4f} J {J2b:.4f} (direct {J2d:.4f}, {100 * (J2b / Jst - 1):+.1f}%); '
          f'r>=1 static {1 - 1.6 + 0.65:.4f} O2 {1 - 0.64 / 0.65:.4f} ({100 * ((1 - 0.64 / 0.65) / 0.05 - 1):+.0f}%)')
    # parameter counts
    blk = 1024 * 3072 + 3072 + 1024 * 1024 + 1024 + 1024 * 4096 + 4096 + 4096 * 1024 + 1024 + 2 * 2048 + 2 * 1024
    full = 2008064 + 24 * blk + 2048
    W = full - 24 * (4096 - 2401) * (1024 + 1 + 1024)
    T_fix = 2008064 + 2048 + 6 * blk
    T_tied = 9 * (1024 * 3072 + 1024 * 1024 + 1024 * 4096 + 4096 * 1024) + 29786112 + 18 * (3072 + 1024 + 4096 + 1024 + 2 * 2048 + 2 * 1024)
    print(f'[params] block {blk:,} full {full:,} W {W:,} headroom {221021839 - W:,} T fixed {T_fix:,} T tied {T_tied:,} '
          f'T total {T_fix + T_tied:,}')
    print(f'[mem] stream caches {2 * 58048 * 1024 * 2 / 1e6:.0f} MB, moments {2 * 3403 ** 2 * 8 / 1e6:.0f} MB, '
          f'pair cc+tc {2 * (3 * 1024 ** 2 + 4096 ** 2) * 4 * 2 / 1e6:.0f} MB, static 18 blocks {18 * (3 * 1024 ** 2 + 4096 ** 2) * 4 / 1e9:.2f} GB; '
          f'naive passes {sum(k + 1 for k in range(24))} block evals = {sum(k + 1 for k in range(24)) / 24} passes')
    # calibration arithmetic
    bc, rd = 0.11986348219595837, 0.028567800961636025
    print(f'[calib] slopes {70.19 / bc:.1f} {13.79 / rd:.1f} secant {(70.19 - 13.79) / (bc - rd):.1f}; '
          f'absorb_sp drel {0.025075657598194006 - rd:+.5f} -> {483 * (0.025075657598194006 - rd):+.2f}..{618 * (0.025075657598194006 - rd):+.2f}; '
          f'rel4 rule {13.79 * (0.020421397914972737 / 0.022402112254723484 - 1):+.2f}')
    tb, ta = [0.014027508433511198, 0.053291582786887386, 0.08486717231278607, 0.19112519034600695], \
             [0.0034550129647061235, 0.03033258869164804, 0.06411934408559292, 0.09884082699995173]
    rr = np.mean(ta) / np.mean(tb)
    print(f'[TRA transfer, E016 log, post-final-norm tap MSE] tap-mean ratio {rr:.4f} (100 ln {100 * math.log(rr):+.1f}); '
          f'proportional rule predicts {70.19 * (rr - 1):+.2f} lp, measured {55.62 - 70.19:+.2f} lp -> transfer {(55.62 - 70.19) / (70.19 * (rr - 1)):.2f}; '
          f'last-tap ratio {ta[3] / tb[3]:.3f} -> rule {70.19 * (ta[3] / tb[3] - 1):+.2f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
