"""Checks of core.py on made-up data with a known shared part."""
import itertools, json, sys, time
import numpy as np
from core import Weights, analyse, all_subsets, prefixes

rng = np.random.default_rng(1)
out = {}


def slow(L, places, sets, order, k, eq, picks=None):
    """Loop version. picks[s] = list of place names (repeats allowed)."""
    m = L.shape[1]; per_set = []
    for s in order:
        names = picks[s] if picks else sorted(set(places[sets == s]))
        groups = [L[places == p] for p in names]
        mu = np.mean([g.mean(0) for g in groups], 0)
        vals = []
        for g in groups:
            h = g-mu+mu.mean() if eq else g
            vals.append(np.mean([np.mean([abs(np.mean(row[list(c)])) for row in h]) for c in itertools.combinations(range(m), k)]))
        per_set.append(np.mean(vals))
    return np.mean(per_set)


# 1. fast version equals loop version, on the data and on drawn places (uneven places)
sets = np.repeat(['a', 'b'], [30, 25]); places = np.array([f'{s}|{int(x)}' for s, x in zip(sets, rng.integers(0, 6, 55)**2//6)])
L = rng.normal(size=(55, 4))+rng.normal(size=(55, 1))+np.where(sets == 'a', .5, -1.)[:, None]*np.array([1, .2, -.3, .8])
W = Weights(sets, places, 20, 3, ['a', 'b']); r = analyse(L, W, all_subsets(4)); d = 0
for k in range(1, 5):
    d = max(d, abs(r['1_with_set_averages']['all_sets']['curve'][k-1]['value']-slow(L, places, sets, 'ab', k, False)),
            abs(r['2_place_part_only']['all_sets']['curve'][k-1]['value']-slow(L, places, sets, 'ab', k, True)))
# interval ends from explicit repeated places
picks = []
for r_ in range(1, 21):
    picks.append({s: [p for p, c in zip(sorted(set(places[sets == s])), np.rint(W.C[s][r_]*W.C[s].shape[1]).astype(int)) for _ in range(c)] for s in 'ab'})
for eq, key in ((False, '1_with_set_averages'), (True, '2_place_part_only')):
    a = np.array([[slow(L, places, sets, 'ab', k, eq, p) for k in (2, 3)] for p in picks])
    d = max(d, abs(np.percentile(a[:, 0], 2.5)-r[key]['all_sets']['curve'][1]['lo']), abs(np.percentile(a[:, 1], 97.5)-r[key]['all_sets']['curve'][2]['hi']))
    d = max(d, abs(np.percentile(100*(1-a[:, 1]/a[:, 0]), 97.5)-r[key]['all_sets']['gain_pct']['3']['hi']))
# shared share by loops
m = 4; cs, vs = [], []
for s in 'ab':
    g = [L[places == p] for p in sorted(set(places[sets == s]))]
    cs.append(np.mean([np.mean([np.mean(x[:, i]*x[:, j]) for x in g]) for i in range(m) for j in range(m) if i != j]))
    vs.append(np.mean([np.mean(x**2) for x in g]))
d = max(d, abs(np.mean(cs)/np.mean(vs)-r['3_shared_share']['all_sets']['share_c_over_v']['value']))
out['1_largest_gap_fast_vs_loops'] = float(d); assert d < 1e-12

# 2. known shared share, no set averages: c/v, root law, mean |e| = sqrt(2/pi) rms, gain
G, n, m = 4000, 3, 5
sets = np.repeat(['a', 'b'], G*n); places = np.array([f'{s}|{i//n}' for i, s in enumerate(sets)])
def make(share, own_set=0., common_set=0.):
    """share = shared share of the part inside sets; half of every part sits in the place, half in the photo."""
    N = len(sets); pid = np.arange(N)//n
    f = lambda c: (rng.normal(size=(N//n, c))[pid]+rng.normal(size=(N, c)))/np.sqrt(2)
    X = np.sqrt(share)*f(1)+np.sqrt(1-share)*f(m)
    for j, s in enumerate('ab'):
        X[sets == s] += common_set*(1 if j else -1)+own_set*OFF[j]
    return X
OFF = np.array([[1., -1, .5, -.5, 0], [-.2, .9, -1.2, .1, .4]])
W = Weights(sets, places, 100, 0, ['a', 'b']); k = np.arange(1, m+1)
out['2_known_share'] = {}
for share in (0., .3, .7, 1.):
    r = analyse(make(share), W, all_subsets(m)); M = [x['value'] for x in r['1_with_set_averages']['all_sets']['curve']]
    want = np.sqrt(2/np.pi)*np.sqrt(share+(1-share)/k); g = r['1_with_set_averages']['all_sets']['gain_pct']
    got = r['3_shared_share']['all_sets']['share_c_over_v']['value']
    out['2_known_share'][str(share)] = {'found_share': round(got, 4), 'largest_relative_gap_of_curve': float(np.abs(np.array(M)/want-1).max()),
        'gain5_found': round(g['5']['value'], 2), 'gain5_true': round(100*(1-want[4]/want[3]), 2), 'flat': {q: x['flat'] for q, x in g.items()}}
    assert abs(got-share) < .02 and np.abs(np.array(M)/want-1).max() < .02
    a = np.array([x['value'] for x in r['4_expected']['rms_measured']['curve']]); b = np.array([x['value'] for x in r['4_expected']['rms_with_measured_c']['curve']])
    assert np.abs(a-b).max() < 1e-12     # root law with the measured c is exact for the root mean square
# 3. nothing shared but set averages: the unrelated curve must equal the measured root mean square; own set averages vanish in the place part
r = analyse(make(0., own_set=1., common_set=.8), W, all_subsets(m)); e = r['4_expected']
a = np.array([x['value'] for x in e['rms_measured']['curve']]); b = np.array([x['value'] for x in e['rms_if_unrelated_beyond_set_averages']['curve']])
out['3_only_set_averages_shared'] = {'largest_relative_gap': float(np.abs(a/b-1).max()), 'share': r['3_shared_share']['all_sets']['share_c_over_v']['value'], 'share_from_set_averages': r['3_shared_share']['all_sets']['share_from_set_averages_c0_over_v']['value'],
                                     'share_inside_sets': r['3_shared_share']['all_sets']['extra_share_inside_sets']['value']}
assert np.abs(a/b-1).max() < .01
X = make(.3); Y = X.copy()
for j, s in enumerate('ab'):
    o = OFF[j]-OFF[j].mean()      # own set averages that cancel over lines
    Y[sets == s] += 2*o
p0, p1 = (analyse(q, W, all_subsets(m))['2_place_part_only']['all_sets']['curve'] for q in (X, Y))
d = max(abs(u['value']-w['value']) for u, w in zip(p0, p1)); out['3b_place_part_ignores_own_set_averages_gap'] = float(d); assert d < 1e-12
# 4. all lines the same: no gain, flat at once; models in order = one subset per size
r = analyse(np.repeat(make(1.)[:, :1], m, 1), W, prefixes(m)); g = r['1_with_set_averages']['all_sets']['gain_pct']
out['4_same_answers'] = {q: x for q, x in g.items()}; assert all(abs(x['value']) < 1e-9 and x['flat'] for x in g.values())
# 5. how often do the 95% intervals hold the truth: few places, as in the real sets
G, n, m = 12, 10, 4; hit = {'curve_k4': 0, 'gain4': 0}; T = 300
sets = np.repeat(['a', 'b'], G*n); places = np.array([f'{s}|{i//n}' for i, s in enumerate(sets)]); k = np.arange(1, 5)
want = np.sqrt(2/np.pi)*np.sqrt(.4+.6/k)
for t in range(T):
    r = analyse(make(.4) if False else (lambda: (np.sqrt(.4)*((rng.normal(size=(2*G, 1))[np.arange(2*G*n)//n]+rng.normal(size=(2*G*n, 1)))/np.sqrt(2))+np.sqrt(.6)*((rng.normal(size=(2*G, m))[np.arange(2*G*n)//n]+rng.normal(size=(2*G*n, m)))/np.sqrt(2))))(), Weights(sets, places, 200, t, ['a', 'b']), all_subsets(m))['1_with_set_averages']['all_sets']
    x, g = r['curve'][3], r['gain_pct']['4']; hit['curve_k4'] += x['lo'] <= want[3] <= x['hi']; hit['gain4'] += g['lo'] <= 100*(1-want[3]/want[2]) <= g['hi']
out['5_share_of_intervals_holding_the_truth_12_places_per_set'] = {q: x/T for q, x in hit.items()}
json.dump(out, open('test_core.json', 'w'), indent=1); print(json.dumps(out, indent=1))
