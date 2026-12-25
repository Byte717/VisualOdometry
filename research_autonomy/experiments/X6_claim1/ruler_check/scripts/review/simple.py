"""Simpler set rule against the proposal, same made-up sets. S1 common: add the score curves of all ruler photos (places equal; trucks: each camera apart), moves along the three axes up to 15 cm; stop if the best common place is more than 5 cm away (root of the three squares; `tight`: more than 2.5 cm side or down, or 5 cm ahead). S2 places: stop if more than one place has no yes (proposal's own limit). python simple.py trucks|foot <draws>"""
import sys; sys.dont_write_bytecode = True
import numpy as np, glob, os, setsim as s
LINE = np.arange(-15, 15.1, 2.5); LI = s.LI; CV = {}
def curves():
    for f in sorted(glob.glob('out/*_0.npz')):
        k, sd, l, _ = os.path.basename(f)[:-4].split('_'); c = f'cache/c_{k}_{sd}_{l}.npy'
        if os.path.exists(c): CV[k, int(sd), l] = np.load(c, allow_pickle=True).item(); continue
        Z = np.load(f); q = {}
        for n in Z.files: a, i = n.split('|'); q.setdefault(a, []).append(np.nan_to_num(Z[n][3+7813:][:39].reshape(3, 13)))
        q = {a: np.stack(v) for a, v in q.items()}; np.save(c, q); CV[k, int(sd), l] = q
def bank(st, cond):
    o = {}
    for (k, sd, l, w), v in s.O.items():
        if k in s.KIN[st] and cond in v and (k, sd, l) in CV: o.setdefault((k, l), []).append((np.array([p[0]['prop'] for p in v[cond]]), CV[k, sd, l][cond]))
    return o
def far(c):
    m = LINE[c.argmax(1)]; return np.sqrt((m**2).sum()) > 5.01, abs(m[0]) > 2.6 or abs(m[1]) > 2.6 or abs(m[2]) > 5.1
def go(st, good, bad=None, n=0, draws=300, camera=False, half=False, seed=2):
    g = np.random.default_rng(seed); A, B = bank(st, good), bank(st, bad or good); plan = s.RUL[st]; N = len(plan); R = []
    for _ in range(draws):
        wrong = set(g.permutation(N)[:n]); S, E, F_, CC = [], 0, 0, []
        for p, m in enumerate(plan):
            k = s.KIN[st][g.integers(len(s.KIN[st]))]; X, Y = [], []
            for _ in range(m):
                q = (k, LI[g.choice(3, p=(.7, .15, .15))]); Z = B if p in wrong or (half and g.random() < .5) else A; i = g.integers(len(Z[q])); x, y = (a.copy() for a in Z[q][i])
                if camera: x[0], y[0] = B[q][i][0][0], B[q][i][1][0]
                X.append(x); Y.append(y)
            ask = [x[x > 0] for x in X if (x > 0).any()]; al = np.concatenate(X); S.append(np.mean([(x != 3).mean() for x in ask]) if ask else 1.); E += not (al == 3).any(); F_ += bool((al > 0).any() and not (al > 1).any()); CC.append(np.mean(Y, 0))
        C = np.mean(CC, 0); J = [far(c) for c in C] if st == 'trucks' else [far(C.mean(0))]; sh = np.mean(S) > .1+1e-9; R.append((sh or E > 1 or F_ > 0, E > 1, any(a for a, _ in J), any(b for _, b in J), any(a for a, _ in J) or E > 1, any(b for _, b in J) or E > 1, any(b for _, b in J) or E > 1 or F_ > 0))
    return np.mean(R, 0)
if __name__ == '__main__':
    curves(); st = sys.argv[1]; D = int(sys.argv[2]); print(st, 'scenes', sum(k[0] in s.KIN[st] for k in CV)); print(f"{'':44s} proposal | places alone | common 5 cm | common tight | simple 5 cm | simple tight | simple tight + nowhere")
    K = [('4.4 cm low everywhere', 'low', None, {}), ('late 28 cm in half', 'right', 'late28', dict(half=True)), ('low, and late 28 cm in half', 'low', 'low+late28', dict(half=True))] if st == 'trucks' else [('6.6 cm slanted everywhere (the known one)', 'filed', None, {})]
    for name, a, b, k in [('right', 'right', None, {}), ('2 cm, .1 deg random', '2cm', None, {}), ('4 cm, .2 deg random', '4cm', None, {})]+K+[('10 cm down everywhere', 'down10', None, {}), ('10 cm ahead everywhere', 'ahead10', None, {}), ('15 cm ahead everywhere', 'ahead15', None, {}), ('25 cm ahead everywhere', 'ahead25', None, {}), ('photo 1 of each scene 25 cm down', 'right', 'down25', dict(camera=True)), ('photo 1 of each scene 10 cm down', 'right', 'down10', dict(camera=True)), ('1 place 25 cm down', 'right', 'down25', dict(n=1)), ('2 places 25 cm down', 'right', 'down25', dict(n=2)), ('1 place another laser', 'right', 'other', dict(n=1)), ('2 places another laser', 'right', 'other', dict(n=2))]:
        x = go(st, a, b, draws=D, **k); print(f'{name:44s} '+' | '.join(f'{v:.2f}' for v in x), flush=True)
