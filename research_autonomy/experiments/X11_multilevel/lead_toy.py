"""Lead's own toy for R1 to R3 of REVIEW_repair.md: made-up numbers, no network is trained, no data set is read.
R1: which weight makes the drawn coupling equal to the exact one. R2: halves with shared or separate images. R3: noise of single pairs against groups found from them."""
import sys
import numpy as np
def main(argc, *argv):
    np.seterr(invalid='ignore', divide='ignore'); g = np.random.default_rng(11); n, C, F, U = 4096, 10, 24, 60; off = ~np.eye(U, dtype=bool)
    def world(n, sharp):
        a = np.maximum(g.normal(size=(n, F)), 0)+.2; z = g.normal(size=(n, C))*2; hard = g.random(n) < sharp; z[~hard, 0] += 14; p = np.exp(z-z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return a, p
    M = g.normal(size=(U, C)); B = g.normal(size=(U, F))
    def exact(a, p):
        gate = (a@B.T > 0).astype(float); S = np.einsum('nc,nci,ncj->nij', p, *(2*[np.eye(C)[None]-p[:, None]])); G = np.einsum('ic,ncd,jd->nij', M, S, M, optimize=True)*gate[:, :, None]*gate[:, None]; T = np.einsum('nij,nf,ng->ijfg', G, a, a, optimize=True); N = (T**2).sum((2, 3)); return N/np.sqrt(np.outer(np.diag(N), np.diag(N)))
    def drawn(a, p, idx, draws, pairs, rule):
        e2 = 1-2*p[idx]+(p[idx]**2).sum(1, keepdims=True); r = (p[idx]*e2).ravel(); k = g.choice(len(r), draws, p=r/r.sum()); x, c = idx[k//C], k % C; e = p[x]-np.eye(C)[c]; w = {'right': 1/(e**2).sum(1), 'as written': 1/(p[x, c]*(e**2).sum(1))}[rule]
        d = (e@M.T)*(a[x]@B.T > 0); s, t = g.integers(0, draws, (2, pairs)); ok = x[s] != x[t]; s, t = s[ok], t[ok]; K = d[s]*d[t]*(a[x[s]]*a[x[t]]).sum(1)[:, None]*np.sqrt(w[s]*w[t])[:, None]; N = K.T@K; return N/np.sqrt(np.outer(np.diag(N), np.diag(N)))
    cor = lambda q, t: (lambda k: np.corrcoef(q[k], t[k])[0, 1])(off & np.isfinite(q) & np.isfinite(t))       # units that never fire are left out
    for sharp in (.9, .07):
        a, p = world(n, sharp); q = exact(a, p); al = np.arange(n); print('images that count: about', int(n*sharp), '| R1 correlation with the exact coupling: right weight %.2f, as written %.2f' % (cor(drawn(a, p, al, 1024, 8192, 'right'), q), cor(drawn(a, p, al, 1024, 8192, 'as written'), q)))
        h = g.permutation(n); s = [drawn(a, p, al, 2048, 16384, 'right') for _ in 'ab']; t = [drawn(a, p, i, 2048, 16384, 'right') for i in (h[:n//2], h[n//2:])]; print('   R2 halves agree: shared images %.2f, separate images %.2f' % (cor(*s), cor(*t)))
    m, inn, out = 4096, .10, .07; sd = 1/np.sqrt(m); v = (inn-out)*np.sqrt(.25*.75); print('R3 on paper: correlation of halves %.2f, gap %.0f%% of the mean' % (v*v/(v*v+sd*sd), 100*sd*np.sqrt(2)/(inn*.25+out*.75)))
    lab = np.repeat(np.arange(4), 150); same = lab[:, None] == lab
    for name, base in (('real groups', np.where(same, inn, out)), ('even', np.full(same.shape, .0775))):
        H = []
        for _ in 'ab': z = np.triu(g.normal(size=same.shape)*sd, 1); H.append(base+z+z.T)
        w, V = np.linalg.eigh(H[0]-H[0].mean()); X = V[:, -3:]; c = X[[0, 150, 300, 450]] if name == 'real groups' else X[g.integers(0, 600, 4)]
        for _ in range(30): l = ((X[:, None]-c)**2).sum(2).argmin(1); c = np.array([X[l == j].mean(0) if (l == j).any() else X[g.integers(600)] for j in range(4)])
        I = l[:, None] == l; np.fill_diagonal(I, False); o = ~np.eye(600, dtype=bool); x = [q[I].sum()/q[o].sum()/(I.sum()/o.sum())-1 for q in H]; print('R3', name, '| extra share on the own half %.2f, on the other half %.2f' % tuple(x), '| pairs of units put together rightly %.0f%%' % (100*(I[o] == same[o]).mean()) if name == 'real groups' else '')
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
