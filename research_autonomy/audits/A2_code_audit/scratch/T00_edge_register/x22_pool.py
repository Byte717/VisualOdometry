"""T00: X22 after.py part 1 cells near 0, pooled over many seeds (D.SEED varied, 10,000 draws each). Same X as after.py. Writes nothing."""
import os, sys, time
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')); sys.path.insert(0, RA+'/code/x22')
import judge as J
D, FOUR, FIVE, SEVEN = J.D, J.FOUR, J.FIVE, J.D.SEVEN
def main(argc, *argv):
    ns = int(argv[1]); TOL = float(argv[2])
    P, ds, pl, *_ = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(RA+'/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in FIVE for c in 'UK'}; new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    names = [(w, *q) for w in 'cw' for q in was]+[(w, 'const', c) for w in 'cw' for c in 'UK']; X = np.stack([np.abs((was if w == 'c' else new)[m, c]) for w, m, c in names[:20]]+[np.abs(z['moge2', c]+J.CONST) for z in (was, new) for c in 'UK'], 1); at = {q: i for i, q in enumerate(names)}
    drop = [('all seven', ())]+[('without '+s, (s,)) for s in SEVEN]+[('without '+' and '.join(x), x) for x in (('HAMMER', 'DIODE'), ('HAMMER', 'KITTI'), ('DDAD', 'iBims-1'), ('DDAD', 'KITTI'))]
    rows = [('const', 'K', 'moge2'), ('const', 'U', 'moge2')]+[(m, 'U', 'moge2') for m in FOUR]+[(m, 'U', 'const') for m in FOUR]+[(m, 'K', 'moge2') for m in FOUR]
    def cells(M):
        out = {}
        for m, c, o in rows:
            for name, x in drop:
                s = [q for q in SEVEN if q not in x]; mm = D.mean(M, s); a = 100*(1-mm[:, at['c', m, c]]/mm[:, at['c', o, c]]); b = 100*(1-mm[:, at['w', m, c]]/mm[:, at['w', o, c]])
                for lab, v in (('cut', a), ('whole', b), ('change', b-a)): out[f'{m} {c} /{o} {name} {lab}'] = v
        return out
    t0 = time.time(); seed0 = D.SEED; o0 = cells(D.means(X, ds, pl)); st = {k: (v[0], *np.percentile(v[1:], [2.5, 97.5])) for k, v in o0.items()}
    near = [k for k, q in st.items() if min(abs(q[1]), abs(q[2])) <= TOL]; pool = {k: [o0[k][1:]] for k in near}; L = {k: [] for k in near}
    for j in range(ns):
        D.SEED = 5000+j; o = cells(D.means(X, ds, pl))
        for k in near: pool[k].append(o[k][1:]); L[k].append(np.percentile(o[k][1:], [2.5, 97.5]))
    D.SEED = seed0; vv = lambda a, b: 'above' if a > 0 else 'below' if b < 0 else 'holds0'
    print(f'{len(near)} near cells, stored seed + {ns} seeds x 10,000; {time.time()-t0:.0f}s')
    for k in near:
        q = st[k]; x = np.concatenate(pool[k]); p = np.percentile(x, [2.5, 97.5]); sv, pv = vv(q[1], q[2]), vv(*p); same = np.mean([vv(a, b) == sv for a, b in L[k]])
        print(f'{k:58s} stored {q[0]:+.1f} [{q[1]:+.2f}, {q[2]:+.2f}] {sv:6s} | pooled [{p[0]:+.2f}, {p[1]:+.2f}] {pv:6s} | <=0 {np.mean(x<=0)*100:.2f}% | seeds same {same*100:.0f}%'+('  <== FLIP' if sv != pv else ''))
    return 0
if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
