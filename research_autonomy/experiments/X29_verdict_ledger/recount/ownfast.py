"""Own-constant score (R§5): exact replica of the weighted-median refit, with a blocked search for the median and an exact fallback near ties."""
import numpy as np


def own_score(e, sets, Wn, PJ, idx, photos=False, chunk=500, B=64, tol=1e-9, draws=None):
    """e: signed errors (all rows); sets: the count; Wn[s]: (draws+1) x places weights (places equal: counts/n; photos equal: raw counts);
    returns (draws+1,) seven-set score with each set's constant fitted on the other sets of the count, in every draw."""
    v = np.concatenate([-e[idx[s]] for s in sets]); lab = np.concatenate([np.full(len(idx[s]), q) for q, s in enumerate(sets)])
    o = np.argsort(v, kind='stable'); v, lab = v[o], lab[o]; N = len(v); nb = -(-N//B); P = nb*B
    R = (Wn[sets[0]].shape[0] if draws is None else draws+1); out = np.zeros(R); nflag = 0
    maskf = [np.concatenate([(lab != q).astype(float), np.zeros(P-N)]) for q in range(len(sets))]; mq = [lab == q for q in range(len(sets))]
    for a in range(0, R, chunk):
        b = min(R, a+chunk); r = np.arange(b-a); parts = []
        for s in sets:
            j, c = PJ[s]; Wp = Wn[s][a:b]
            parts.append(Wp[:, j]*(1/c[j]) if not photos else Wp[:, j]/(Wp@c)[:, None])
        W = np.hstack(parts)[:, o]; Wp_ = np.zeros((b-a, P)); Wp_[:, :N] = W
        for q in range(len(sets)):
            Xm = Wp_*maskf[q]; X3 = Xm.reshape(b-a, nb, B); bc = np.cumsum(X3.sum(2), 1); half = bc[:, -1]/2
            bi = (bc >= half[:, None]).argmax(1); prev = np.where(bi > 0, bc[r, np.maximum(bi-1, 0)], 0.)
            lc = prev[:, None]+np.cumsum(X3[r, bi], 1); li = (lc >= half[:, None]).argmax(1); ix = bi*B+li
            p1 = lc[r, li]; p0 = np.where(li > 0, lc[r, np.maximum(li-1, 0)], prev)
            fl = (p1-half < tol) | (half-p0 < tol) | (ix >= N)
            if fl.any():
                nflag += int(fl.sum()); cc = np.cumsum(W[fl]*(lab != q), 1); ix[fl] = (cc >= cc[:, -1:]/2).argmax(1)
            k = v[ix]; m = mq[q]; out[a:b] += (W[:, m]*np.abs(k[:, None]-v[m])).sum(1)/len(sets)
    return out, nflag
