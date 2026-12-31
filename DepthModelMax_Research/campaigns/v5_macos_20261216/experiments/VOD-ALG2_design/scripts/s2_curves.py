"""S2: per (pair, matrix) error curves of coordinate-sparse + low-rank pair differences in the PS metric (in48).
J(q, k) = min ||(X - L - Z)||_F^2, X = D P^1/2, L rank k (k = LoRA components, split over the two applications),
Z = q exact rows of X (row family) or q columns of D with Schur compensation (column family). Usage: s2_curves.py a b"""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403

KGRID = [0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 818]
QGRID = [8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072]
KREF = [0, 16, 64, 192, 512]


def tail_from_eig(ev_desc, ks):
    tot = float(ev_desc.sum())
    cs = np.concatenate([[0.0], np.cumsum(ev_desc)])
    return np.array([max(tot - cs[min(k, len(ev_desc))], 0.0) for k in ks])


def main(argc, *argv):
    a, b = int(argv[1]), int(argv[2])
    t0 = time.time()
    sd = load_sd()
    Pa, Pb = bparams(sd, a), bparams(sd, b)
    al = T.compute_alignment(Pa, Pb, H)
    Pb = T.aligned_params(Pb, al, H)
    del sd
    res = dict(pair=f'{a}-{b}', items={}, kgrid=KGRID, qgrid=QGRID)
    for m in MATS:
        t1 = time.time()
        o, i = SHAPES[m]
        st = load_stats('in')
        Ca, _ = block_C(st, a, None, (m,))
        Cb, _ = block_C(st, b, al, (m,))
        del st
        Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
        D = Wa - Wb
        N = 0.5 * (jerr(Wa, Ca[m]) + jerr(Wb, Cb[m]))
        P, Ph = ps_metric_lean(Ca[m], Cb[m])
        del Ca, Cb
        X = D @ Ph
        U, s, Vt = torch.linalg.svd(X, full_matrices=False)
        s2 = (s ** 2).numpy()
        kmax = min(o, i)
        ks = [k for k in KGRID if k <= kmax]
        item = dict(out=o, inp=i, N=N, sigma2=s2.tolist(), total=float(s2.sum()))
        # ---- row family: Z = exact rows of X (rows independent in the P metric); cost q (i + 1) ----
        rown = (X ** 2).sum(1).numpy()
        Us2 = ((U * s) ** 2).numpy()                     # o x kmax: energy of row i in component j
        cum = np.cumsum(Us2, 1)
        rows_err = {}
        G = (X.T @ X) if o >= i else (X @ X.T)
        for q in [q for q in QGRID if q < o and (m != 'fc2' or q <= 256)]:
            best = np.full(len(ks), np.inf)
            for kr in KREF:
                resid = rown - (cum[:, kr - 1] if kr > 0 else 0.0)
                Q = np.argsort(-resid)[:q]
                keep = np.setdiff1d(np.arange(o), Q)
                if o >= i:
                    XQ = X[torch.as_tensor(Q)]
                    Gm = G - XQ.T @ XQ
                else:
                    kk = torch.as_tensor(keep)
                    Gm = G[kk][:, kk]
                ev = torch.linalg.eigvalsh(Gm).numpy()[::-1].clip(min=0)
                best = np.minimum(best, tail_from_eig(ev, ks))
            rows_err[q] = best.tolist()
        item['rows'] = rows_err
        # ---- column family (proj, fc2): Z supported on q input columns of D, Schur-compensated; cost q (o + 1) ----
        if m in ('proj', 'fc2'):
            XXt = X @ X.T
            DP = D @ P
            dP = torch.diagonal(P).clone()
            cols_err = {}
            RkPs = {}
            for kr in KREF:
                Lk = (U[:, :kr] * s[:kr]) @ Vt[:kr] if kr > 0 else torch.zeros_like(X)
                RkPs[kr] = (((X - Lk) @ Ph) ** 2).sum(0) / dP
            for q in [q for q in QGRID if q < i]:
                best = np.full(len(ks), np.inf)
                for kr in KREF:
                    Q = torch.argsort(-RkPs[kr])[:q]
                    PQQ = P[Q][:, Q]
                    Lc = torch.linalg.cholesky(PQQ)
                    Mq = DP[:, Q]
                    Y = torch.linalg.solve_triangular(Lc, Mq.T, upper=False)      # q x o
                    E = XXt - Y.T @ Y
                    ev = torch.linalg.eigvalsh((E + E.T) / 2).numpy()[::-1].clip(min=0)
                    best = np.minimum(best, tail_from_eig(ev, ks))
                cols_err[q] = best.tolist()
            item['cols'] = cols_err
        item['ks'] = ks
        item['lowrank'] = tail_from_eig(s2, ks).tolist()
        item['seconds'] = time.time() - t1
        res['items'][m] = item
        print(f'{a}-{b} {m}: {item["seconds"]:.1f}s rss {rss_gb():.2f} GB', flush=True)
        del X, U, s, Vt, P, Ph, G
    res['seconds'] = time.time() - t0
    res['max_rss_gb'] = rss_gb()
    dump(f'{OUT}/s2_curves_{a}-{b}.json', res)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
