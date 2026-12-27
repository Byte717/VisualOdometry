"""S5b: cross-pair shared LoRA bases ('basis bank' for the pair differences), one matrix type per run, in48, chain frame.
Pair p (F9) whitened difference X_p = D_p P_p^1/2 (PS metric). Two families:
  left  (output side shared): G_p = U C_p, U (o x k) orthonormal shared, C_p (k x i) per pair. Exact closed form:
        U = top-k eigvecs of sum_p X_p X_p^T / Nbar_p; C_p = U^T D_p; error_p = ||(I - U U^T) X_p||^2.
  right (input side shared): G_p = C_p V^T, V (i x k) shared in D coordinates, C_p = D_p P_p V (V^T P_p V)^-1 (exact per
        pair given V); V = top-k generalised eigvecs of (sum_p P_p D_p^T D_p P_p / Nbar_p, sum_p P_p / Nbar_p) (heuristic
        for the shared problem; exact for one pair).
For every prefix k' of the shared basis, the private remainder's eigenvalues are saved (private LoRA of any rank on top).
Usage: s5b_sharedbasis.py <matrix>"""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403

KP = [0, 16, 32, 64, 96, 128, 192, 256, 384, 512]
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]


def load_chain():
    obj = torch.load(f'{OUT}/chain_align.pt', weights_only=False)
    als = {}
    for k, d in obj['als'].items():
        als[int(k)] = T.Alignment(np.asarray(d['head_perm']), d['q_rot'], d['v_rot'], np.asarray(d['mlp_perm']))
    return als


def main(argc, *argv):
    m = argv[1]
    o, i = SHAPES[m]
    t0 = time.time()
    als = load_chain()
    sd = load_sd()
    W = {}
    for k in range(1, 19):
        p = bparams(sd, k)
        if k in als:
            p = T.aligned_params(p, als[k], H)
        W[k] = p[m + '.weight'].to(torch.float32)
        del p
    del sd
    sp = json.load(open(SPECTRA))
    Nbar = {r['pair']: r['N'] for r in sp['items'] if r['matrix'] == m}
    X, Ph_keep, sig_check = {}, {}, {}
    Aacc = torch.zeros(i, i, dtype=torch.float64)
    Bacc = torch.zeros(i, i, dtype=torch.float64)
    Lacc = torch.zeros(o, o, dtype=torch.float64)
    for a, b in PAIRS:
        key = f'{a}-{b}'
        st = load_stats('in')
        Ca, _ = block_C(st, a, als.get(a), (m,))
        Cb, _ = block_C(st, b, als.get(b), (m,))
        del st
        P, Ph = ps_metric_lean(Ca[m], Cb[m])
        del Ca, Cb
        Xp = (W[a].to(torch.float64) - W[b].to(torch.float64)) @ Ph
        X[key] = Xp
        nb = Nbar[key]
        sig = torch.linalg.svdvals(Xp) ** 2
        ref = np.asarray([r for r in sp['items'] if r['pair'] == key and r['matrix'] == m][0]['sigma2'])
        sig_check[key] = float(abs(sig.numpy()[:20] - ref[:20]).max() / ref[0])
        Lacc += (Xp @ Xp.T) / nb
        XtX = Xp.T @ Xp
        Aacc += (Ph @ XtX @ Ph) / nb
        Bacc += P / nb
        del XtX
        if i <= 1024:
            Ph_keep[key] = Ph
        del P
        print(f'{m} {key}: pass1 {time.time() - t0:.1f}s rss {rss_gb():.2f} chk {sig_check[key]:.1e}', flush=True)
    del W
    # left basis (exact for the shared-left problem)
    evL, UL = torch.linalg.eigh(Lacc)
    UL = UL.flip(1)[:, :max(KP)]
    del Lacc
    # right basis (generalised eigenproblem A v = lam B v)
    eB, QB = torch.linalg.eigh(Bacc)
    Bm = (QB / eB.clamp_min(1e-300 * float(eB.max())).sqrt()) @ QB.T
    evR, VR = torch.linalg.eigh(Bm @ Aacc @ Bm)
    V = Bm @ VR.flip(1)[:, :max(KP)]
    del Aacc, Bacc, Bm, QB
    res = dict(matrix=m, out=o, inp=i, kp=KP, sig_check=sig_check, pairs={}, Nbar=Nbar)
    for a, b in PAIRS:
        key = f'{a}-{b}'
        Xp = X[key]
        rec = dict(left={}, right={}, total=float((Xp ** 2).sum()))
        for kp in KP:
            U = UL[:, :kp]
            if i <= o:
                Y = U.T @ Xp
                G = Xp.T @ Xp - Y.T @ Y
            else:
                Xr = Xp - U @ (U.T @ Xp)
                G = Xr @ Xr.T
            rec['left'][kp] = torch.linalg.eigvalsh((G + G.T) / 2).flip(0).clamp_min(0).numpy().tolist()
        if key in Ph_keep:
            Ph = Ph_keep[key]
        else:
            st = load_stats('in')
            Ca, _ = block_C(st, a, als.get(a), (m,))
            Cb, _ = block_C(st, b, als.get(b), (m,))
            del st
            P, Ph = ps_metric_lean(Ca[m], Cb[m])
            del Ca, Cb, P
        for kp in KP:
            if kp == 0:
                Z = None
                G = Xp.T @ Xp if i <= o else Xp @ Xp.T
            else:
                Z = Ph @ V[:, :kp]
                Qz, _ = torch.linalg.qr(Z)
                if i <= o:
                    Xr = Xp - (Xp @ Qz) @ Qz.T
                    G = Xr.T @ Xr
                else:
                    XQ = Xp @ Qz
                    G = Xp @ Xp.T - XQ @ XQ.T
            rec['right'][kp] = torch.linalg.eigvalsh((G + G.T) / 2).flip(0).clamp_min(0).numpy().tolist()
        res['pairs'][key] = rec
        del Ph
        print(f'{m} {key}: pass2 {time.time() - t0:.1f}s rss {rss_gb():.2f}', flush=True)
    res['seconds'] = time.time() - t0
    res['max_rss_gb'] = rss_gb()
    dump(f'{OUT}/s5b_{m}.json', res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
