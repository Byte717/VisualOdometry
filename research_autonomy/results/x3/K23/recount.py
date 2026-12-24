"""K23 counted again by the lead from preds.jsonl, tokens and ens/. Own code; nothing imported from x3_autopsy.py. usage: python recount.py <results/x3/K23>"""
import collections
import json
import sys

import numpy as np

R = sys.argv[1]; P = [json.loads(l) for l in open(f'{R}/preds.jsonl')]; J = json.load(open(f'{R}/k23_photos.json')); print({k: (type(v).__name__, len(v), str(v[0] if isinstance(v, list) else list(v)[0])[:80]) for k, v in J.items() if hasattr(v, '__len__') and len(v)}, flush=True)
ident = lambda x: x if isinstance(x, str) else x['id'] if isinstance(x, dict) else x[-1] if isinstance(x, (list, tuple)) else x
by = {(p['family'], p['id'], p['k']): n for n, p in enumerate(P)}; bid = collections.defaultdict(list); [bid[p['id']].append(n) for n, p in enumerate(P)]
rows = lambda L: [bid[ident(x)][0] if len(bid[ident(x)]) == 1 else None for x in L] if not isinstance(L[0], int) else L
E0 = np.array([p['e'] for p in P]); S0 = np.array([p['s0'] for p in P]); S = np.array([p['s'] for p in P]); C1 = E0[:, None]+S-S0[:, None]; fam = np.array([p['family'].replace('-photo', '').replace('-video', '') for p in P]); g = np.array([f"{p['g']}/{p['scene']}" for p in P]); role = np.array([p['role'] for p in P])
def table(v, I):            # family -> site means
    o = collections.defaultdict(dict)
    for n in I: o[fam[n]].setdefault(g[n], []).append(v[n])
    return {f: np.array([np.mean(x) for x in d.values()]) for f, d in o.items()}
mac = lambda t: float(np.mean([x.mean() for x in t.values()]))
tr, st, cs = (rows(J[k]) for k in ('A_train_seen', 'stop_clean', 'C_stop')); print('photos', len(tr), len(st), len(cs), 'unmatched', sum(x is None for x in tr+st+cs), 'roles', set(role[tr]), set(role[st]), 'sites', len(set(g[tr])), len(set(g[st])), len(set(g[cs])), 'places in both', len(set(g[tr]) & set(g[st])))
a1 = np.abs(C1).mean(1); a0 = np.abs(E0); t = {(w, m): table(v, I) for w, I in (('train', tr), ('stop', st)) for m, v in (('c1', a1), ('moge', a0))}
q = {f: (t['train', 'c1'][f].mean()/t['train', 'moge'][f].mean())/(t['stop', 'c1'][f].mean()/t['stop', 'moge'][f].mean()) for f in t['stop', 'c1']}; print('A  R %.4f' % np.exp(np.mean(np.log(list(q.values())))), {f: round(x, 3) for f, x in q.items()}, {f'{a} {b}': round(mac(x), 4) for (a, b), x in t.items()}); print('   ratio C1/MoGe-2 on stop', {f: round(float(t['stop', 'c1'][f].mean()/t['stop', 'moge'][f].mean()), 3) for f in q})
av = np.abs(C1.mean(1)); print('B  gain %.2f%%' % (100*(1-mac(table(av, st))/mac(table(a1, st)))))
M = [{(r['family'], r['id']): r['e_med'] for r in map(json.loads, open(f'{R}/ens/{m}.jsonl')) if r.get('reg', 'U') == 'U'} for m in ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')]
key = lambda n: next(k for k in ((P[n]['family'], P[n]['id']), (fam[n], P[n]['id'])) if k in M[0])
try:
    ens = {n: np.mean([m[key(n)] for m in M]) for n in cs}; miss = 0
    def centred(v):      # each photo loses its family's constant, taken from the other sites, sites equal
        o = {}
        for f in set(fam[cs]):
            I = [n for n in cs if fam[n] == f]; d = collections.defaultdict(list); [d[g[n]].append(v[n]) for n in I]; m = {k: np.mean(x) for k, x in d.items()}; T = sum(m.values())
            o |= {n: v[n]-(T-m[g[n]])/(len(m)-1) for n in I}
        return o
    def err(vs):
        z = np.zeros(len(P)); [z.__setitem__(n, np.mean([abs(c[n]) for c in vs])) for n in cs]; return mac(table(z, cs))
    base = [centred({n: C1[n, b] for n in cs}) for b in range(3)]; mix = [centred({n: .5*C1[n].mean()+.5*ens[n] for n in cs})]; three = centred({n: C1[n].mean() for n in cs}); G = 1-err(mix)/err([three]); B = 1-err([three])/err(base)
    print('C  gain %.1f%%, B here %.1f%%, statistic %.1f%%, errors C1 (runs averaged) %.4f mix %.4f ensemble alone %.4f' % (100*G, 100*B, 100*(G-B/2), err([three]), err(mix), err([centred(ens)])))
except StopIteration:
    print('C  ids do not match', list(M[0])[:2], P[cs[0]]['id'], P[cs[0]]['k'])
sys.stdout.flush()
I = np.flatnonzero(role == 'train'); T = S0-E0; grid = [10**x for x in np.arange(-3, 3.01, .5)]; e_ref, e_rid = np.zeros(len(P)), np.zeros(len(P)); names = np.array(sorted(set(g[I]))); fold = dict(zip(names, np.random.default_rng(7).permutation(len(names)) % 5)); F = np.array([fold[x] for x in g[I]])
def solve(X, y, lams, Z):
    w, V = np.linalg.eigh(X.T@X/len(X)); b = V.T@(X.T@y/len(X)); return [Z@(V@(b/(w+l))) for l in lams]
for b in range(3):
    X = np.load(f'{R}/tokens_b{b}.npy').astype(np.float64); m, s = X[I].mean(0), X[I].std(0)+1e-9; X = (X-m)/s; k, c = np.polyfit(S[I, b], T[I], 1); r = T-(k*S[:, b]+c); cv = np.zeros(len(grid)+1)
    for j in range(5):
        a, h = I[F != j], I[F == j]; mu = r[a].mean(); pr = solve(X[a], r[a]-mu, grid, X[h]); cv[:-1] += [np.abs(r[h]-mu-p).sum() for p in pr]; cv[-1] += np.abs(r[h]).sum()
    best = int(cv.argmin()); add = np.zeros(len(P)) if best == len(grid) else solve(X[I], r[I]-r[I].mean(), [grid[best]], X)[0]; e_ref += np.abs(r)/3; e_rid += np.abs(r-add)/3; print('D  run', b, 'slope %.4f' % k, 'penalty', 'none' if best == len(grid) else round(grid[best], 3), flush=True)
x, y = mac(table(e_ref, st)), mac(table(e_rid, st)); print('D  gain %.2f%%, refit %.4f ridge %.4f raw %.4f' % (100*(1-y/x), x, y, mac(table(a1, st)))); print('DONE')
