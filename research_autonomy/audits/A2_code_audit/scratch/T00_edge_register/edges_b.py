"""T00 edge register: per-run and average gains of last_checks part B (all seven and each set left out), seed 20261223 as stored, then
pooled over many seeds for cells whose stored interval end lies within TOL points of 0. Read-only on repo data."""
import os, sys, time
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.insert(0, RA+'/code/x12')
import e28_without_diode as D

A = np.abs
def means(X, ds, pl, seed, draws, photos=False, sets=D.SEVEN):
    out = {}
    for i, s in enumerate(sets):
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); n = j.max()+1; S = np.zeros((n, X.shape[1])); np.add.at(S, j, X[k]); c = np.bincount(j).astype(float)
        W = np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1/n), draws)]); out[s] = (W@S)/(W@c)[:, None] if photos else W@(S/c[:, None])/n
    return out

def main(argc, *argv):
    nseeds = int(argv[1]) if argc > 1 else 40; TOL = float(argv[2]) if argc > 2 else 1.0
    E, ds, pl, own, bad = D.read_public(); K = lambda m: E[m+'_withK']; U = lambda m: E[m]; runs = ['c']+D.OTHER
    val = lambda f, m: f(D.M2)+D.CONST if m == 'c' else f(m)
    XP = np.stack([A(U(D.M2))]+[A(val(U, m)) for m in runs], 1); XT = np.stack([A(K(D.M2))]+[A(val(K, m)) for m in runs], 1)
    five = lambda f: np.mean([f(m) for m in D.FIVE], 0)
    XF = np.stack([A(U(D.M2)), A(five(U)), A(K(D.M2)), A(five(K)), A(U(D.MA)), A(U(D.DPH))], 1)
    sets = [D.SEVEN]+[[s for s in D.SEVEN if s != o] for o in D.SEVEN]; names = ['all']+['-'+s for s in D.SEVEN]
    cells = []  # (label, which, new, old, setidx)
    for si in range(8):
        for i, m in enumerate(runs):
            cells.append((f'U {m} /M2 {names[si]}', 'P', 1+i, 0, si))
            if m != 'c': cells.append((f'U {m} /M2+c {names[si]}', 'P', 1+i, 1, si))
            cells.append((f'K {m} /M2 {names[si]}', 'T', 1+i, 0, si))
        for lab, new, old in (('F avg5 K /M2', 3, 2), ('F avg5 U /M2', 1, 0), ('F avg5 U /MA', 1, 4), ('F avg5 U /DPH', 1, 5)):
            cells.append((f'{lab} {names[si]}', 'F', new, old, si))
    def gains(seed, draws):
        M = {'P': means(XP, ds, pl, seed, draws), 'T': means(XT, ds, pl, seed, draws), 'F': means(XF, ds, own, seed, draws, True)}
        G = {}
        for c in cells:
            m = np.mean([M[c[1]][s] for s in sets[c[4]]], 0); G[c[0]] = 100*(1-m[:, c[2]]/m[:, c[3]])
        return G
    t0 = time.time(); G0 = gains(D.SEED, D.DRAWS)
    st = {k: (g[0], *np.percentile(g[1:], [2.5, 97.5])) for k, g in G0.items()}
    near = [k for k, q in st.items() if min(abs(q[1]), abs(q[2])) <= TOL]
    print(f'stored seed done {time.time()-t0:.1f}s; cells {len(cells)}; near (|end|<={TOL}): {len(near)}')
    pool = {k: [G0[k][1:]] for k in near}; low = {k: [] for k in near}
    for j in range(nseeds):
        G = gains(1000+j, D.DRAWS)
        for k in near: pool[k].append(G[k][1:]); low[k].append(np.percentile(G[k][1:], [2.5, 97.5]))
    print(f'pooled {nseeds} seeds + stored, {time.time()-t0:.1f}s')
    for k in near:
        q = st[k]; x = np.concatenate(pool[k]); p = np.percentile(x, [2.5, 97.5]); L = np.array(low[k])
        stored_v = 'above' if q[1] > 0 else 'below' if q[2] < 0 else 'holds0'; pooled_v = 'above' if p[0] > 0 else 'below' if p[1] < 0 else 'holds0'
        same = np.mean([('above' if a > 0 else 'below' if b < 0 else 'holds0') == stored_v for a, b in L])
        print(f'{k:40s} stored {q[0]:.2f} [{q[1]:.2f}, {q[2]:.2f}] {stored_v:6s} | pooled [{p[0]:.2f}, {p[1]:.2f}] {pooled_v:6s} share<=0 {np.mean(x<=0)*100:.3f}% | seeds same verdict {same*100:.0f}%' + ('   <== FLIP' if pooled_v != stored_v else ''))
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
