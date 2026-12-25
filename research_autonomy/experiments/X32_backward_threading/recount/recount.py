"""Blind recount of X32 verdict (RULES.md sections 4-5), from records.jsonl only."""
import json, os, collections
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
rec = [json.loads(l) for l in open(os.path.join(D, '..', 'results', 'run1', 'records.jsonl'))]
arms = collections.defaultdict(dict)
for r in rec:
    assert r['id'] not in arms[r['arm']], 'duplicate'
    arms[r['arm']][r['id']] = r
ids = sorted(arms['full'])
place = [arms['full'][i]['place'] for i in ids]
places = sorted(set(place))
print('records', len(rec), 'arms', len(arms), 'photos', len(ids), 'places', len(places))
for a, d in arms.items():
    assert sorted(d) == ids and [d[i]['place'] for i in ids] == place, a
val = {a: np.array([d[i]['K_absrel'] for i in ids]) for a, d in arms.items()}
assert all(np.isfinite(v).all() for v in val.values())
mean = {a: v.mean() for a, v in val.items()}
for a in arms: print(f'mean {a} {mean[a]:.4f}')
# paired cluster bootstrap over places (photo-weighted mean of the drawn places)
pi = np.array([places.index(p) for p in place])
cnt = np.bincount(pi, minlength=len(places))
rng = np.random.default_rng(7771)
draw = rng.integers(0, len(places), size=(10000, len(places)))
boot = {a: np.bincount(pi, weights=v, minlength=len(places))[draw].sum(1) / cnt[draw].sum(1) for a, v in val.items()}
ci = lambda x: np.percentile(x, [2.5, 97.5])
f = lambda c: f'[{c[0]:.4f},{c[1]:.4f}]'
full = mean['full']
inf = {}; within = {}; meets = {}
for X, C, Di, E in [('A','C','D_A',['E_A0','E_A1','E_A2']), ('B','C_B','D_B',['E_B0','E_B1','E_B2'])]:
    bad = sum(r['K_bad'] for r in arms[C].values()) / sum(r['K_n'] for r in arms[C].values())
    uni = mean[C] / full
    mn = min(mean[a] for a in [X] + E) / full
    informative = not (uni >= 3 or bad > 0.01) and not all(mean[a] >= 3 * full for a in [X] + E)
    r = 1 - mean[X] / mean[C]; rc = ci(1 - boot[X] / boot[C])
    dc = mean[Di] - mean[C]; dcc = ci(boot[Di] - boot[C])
    xe = mean[X] - np.mean([mean[a] for a in E]); xec = ci(boot[X] - np.mean([boot[a] for a in E], axis=0))
    c1 = bool(r >= 0.10 and rc[0] > 0); c2 = bool(dcc[0] > 0); below = bool(all(mean[X] < mean[a] for a in E)); c3 = bool(below and xec[1] < 0)
    inf[X] = informative; meets[X] = informative and c1 and c2 and c3; within[X] = bool(xec[1] >= 0)
    print(f'family {X}: uni/full {uni:.3f} min/full {mn:.3f} bad {bad:.6f} informative {informative}')
    print(f'  c1 {c1}: 1-X/C {r:.4f} {f(rc)} | c2 {c2}: D-C {dc:.4f} {f(dcc)} | c3 {c3}: below all E {below}, X-meanE {xe:.4f} {f(xec)}')
if any(meets.values()): out = 'PASS'
elif all(inf.values()) and all(within.values()): out = 'KILL'
elif not any(inf.values()): out = 'UNINFORMATIVE'
else: out = 'NEITHER'
print('OUTCOME', out)
