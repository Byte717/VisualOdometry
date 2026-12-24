"""K42, a description without a mark: the published models against MoGe-2, and against MoGe-2 plus one constant. Rules: experiments/X4/K42/AMENDMENT_1.md, open choices: NOTES.md there.
usage: python x4_constant.py selftest                          made-up data with known answers
       python x4_constant.py score <DIMED dir> <out json>      ONE look, refuses to overwrite
e = ln(predicted depth / truth), median per photo. Photos equal in a site, sites equal in a set, sets equal. Gain = 100 (1 - error of the model / error of the reference), with a 95% site interval."""
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, HERE+'/../experiments/R1']
import c1_score as c1
import r10_dimed as r10

REF, STOP, DRAWS, PHOTOS = 'moge2', .0407, 2000, 4325                      # STOP: C1's stop-site constant, never refitted here
FAMILY = {'Depth Pro': ['depth_pro'], 'Depth Pro 2': ['depthpro2_s', 'depthpro2_b', 'depthpro2', 'depthpro2_h'], 'FoundationGeo': ['foundationgeo'], 'MetricAnything': ['metricanything_pointmap'],
          'other MoGe-2': ['moge2_vits', 'moge2_vitb', 'moge2_vitl_normal'], 'MoGe-3': ['moge3', 'moge3_vitg'], 'UniDepthV2': ['unidepth_v2_vits', 'unidepth_v2_vitb', 'unidepth_v2'], 'UniK3D': ['unik3d_vits', 'unik3d_vitb', 'unik3d']}
RUNS = [REF]+[m for v in FAMILY.values() for m in v]
HAD_CAMERA = {'metric3d_v2', 'metricanything_depthmap'}                    # got the true camera although the name does not say so
GATE1 = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}


def weights(sets, sites, seed, draws=DRAWS):
    """Photo weights, one row per draw of the sites within each set. Row 0 is the data as it is. Each set sums to 1."""
    g = np.random.default_rng(seed); W = np.zeros((draws+1, len(sets)))
    for s in dict.fromkeys(sets):
        i = np.flatnonzero(sets == s); _, k, c = np.unique(sites[i], return_inverse=True, return_counts=True); n = len(c)
        W[:, i] = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1/n), draws)])[:, k]/c[k]/n
    return W


def fit(e, W):
    """Per row of W: the constant k with the lowest weighted mean |e + k|, a weighted median of -e."""
    o = np.argsort(-e); c = W[:, o]; np.cumsum(c, 1, out=c); return -e[o][(c >= c[:, -1:]/2).argmax(1)]


def total(e, W, k):
    """Per row of W: weighted sum of |e + k|, 200 rows at a time to save memory."""
    k = np.broadcast_to(k, (len(W), len(e))); return np.concatenate([(W[i:i+200]*np.abs(e+k[i:i+200])).sum(1) for i in range(0, len(W), 200)])


def gain(ref, new):
    g = 100*(1-new/ref); return [float(v) for v in (g[0], *np.percentile(g[1:], [2.5, 97.5]))]


def seven(E, sets, sites):
    """E: run -> e per photo. Returns the table and each run's constant from all seven sets, one per draw."""
    W = weights(sets, sites, 0); names = list(dict.fromkeys(sets)); idx = np.array([names.index(s) for s in sets]); err = lambda e, k=0: total(e, W, k)/len(names); X, K, T = {}, {}, {}
    for m, e in E.items():
        other = np.stack([fit(e[idx != j], W[:, idx != j]) for j in range(len(names))], 1); K[m] = fit(e, W)
        X[m] = dict(raw=err(e), other=err(e, other[:, idx]), hindsight=err(e, K[m][:, None])); T[m] = dict(error={n: float(x[0]) for n, x in X[m].items()}, constant_other_six=dict(zip(names, other[0].tolist())), constant_hindsight=float(K[m][0]))
    r = X[REF]; r['stop'] = err(E[REF], STOP); T[REF]['error']['stop'] = float(r['stop'][0]); T[REF]['plus_constant_vs_raw'] = {n: gain(r['raw'], r[n]) for n in ('stop', 'other', 'hindsight')}
    for m in E:
        if m != REF:
            x = X[m]; T[m].update(A=gain(r['raw'], x['raw']), B=gain(r['stop'], x['raw']), C=gain(r['other'], x['other']), D_hindsight=gain(r['hindsight'], x['hindsight']))
    return T, K


def gate1(E, sites, K):
    """One Gate 1 set. The constants come from the seven sets and change with their draws; the sites here are drawn separately."""
    W = weights(np.full(len(sites), 0), sites, 1); X = {m: [total(e, W, k) for k in (0, K[m][:, None])] for m, e in E.items()}; r = X[REF]
    return {m: dict(error=[float(x[0]) for x in X[m]], constant_vs_own_raw=gain(*X[m]), **({} if m == REF else dict(raw_vs_moge2=gain(r[0], X[m][0]), both_constants_vs_moge2=gain(r[1], X[m][1])))) for m in X}


def load(root):
    d = {r for r in os.listdir(f'{root}/results/main') if not r.endswith('_withK')}; assert d == set(RUNS) | HAD_CAMERA and len(RUNS) == 19, d ^ (set(RUNS) | HAD_CAMERA)
    L = {m: r10.load(root, m) for m in RUNS}; keys = list(L[REF]); assert len(keys) == PHOTOS and all(L[m].keys() == L[REF].keys() for m in RUNS)
    assert not any(s == 'ETH3D' and f.startswith(c1.LOCKED) for s, f in keys)
    return {m: np.array([L[m][k][0] for k in keys]) for m in RUNS}, np.array([s for s, _ in keys]), np.array([c1.site(s, dict(id=f, scene=f.split('/')[0])) for s, f in keys])


def load_gate1(name):
    R = [r for r in map(json.loads, gzip.open(f'{HERE}/../experiments/R2/gate1_records/{GATE1[name]}.jsonl.gz', 'rt')) if r['arm'] in [m+'/U' for m in [REF]+c1.ENS]]
    L = {m: {r['id']: r for r in R if r['arm'] == m+'/U'} for m in [REF]+c1.ENS}; ids = list(L[REF]); assert all(L[m].keys() == L[REF].keys() for m in L)
    return {m: np.array([L[m][i]['e_med'] for i in ids]) for m in L}, np.array([L[REF][i]['scene'] for i in ids])


def show(o):
    f = lambda v: '%+6.1f [%+6.1f, %+6.1f]' % tuple(v); T = o['seven_sets']; r = T[REF]
    print('Seven exposed sets, no camera given. A description of size error only: no mark, nothing is chosen from it.\nMoGe-2 plus one constant against MoGe-2, gain in %:')
    span = lambda c: '%+.4f to %+.4f' % (min(c.values()), max(c.values()))
    for n, c in (('stop', '%+.4f' % STOP), ('other', span(r['constant_other_six'])), ('hindsight', '%+.4f' % r['constant_hindsight'])):
        print(f'  {n:10s} constant {c:20s} error {r["error"][n]:.3f} (raw {r["error"]["raw"]:.3f})', f(r['plus_constant_vs_raw'][n]))
    print('Model against MoGe-2, gain in %. A raw. B MoGe-2 plus .0407. C both with the constant from the other six sets. D both with the constant from the scored photos (hindsight).\nSizes of one family are not separate methods.')
    for n, M in FAMILY.items():
        print(n); [print(f'  {m:24s} error {T[m]["error"]["raw"]:.3f}', *(f'| {q.replace("_", " ")} {f(T[m][q])}' for q in ('A', 'B', 'C', 'D_hindsight'))) for m in M]
    print('Gate 1 sets, 5 of 19 models, constant from all seven sets. Gain in %.')
    for s, G in o['gate1_5_of_19_models'].items():
        [print(f'  {s:10s} {m:24s} constant {T[m]["constant_hindsight"]:+.4f} error {v["error"][0]:.3f} -> {v["error"][1]:.3f}', *(f'| {q} {f(v[q])}' for q in ('constant_vs_own_raw', 'raw_vs_moge2', 'both_constants_vs_moge2') if q in v)) for m, v in G.items()]


def selftest():
    A = lambda *x: np.array(x)
    # weights: site a has two photos (|e| .1, .3), site b one (.2), site c one (.6): (.2 + .2 + .6) / 3
    e, W = A(-.1, .3, -.2, .6), weights(A(*'xxxx'), A(*'aabc'), 0, 50); assert np.isclose(W[0] @ np.abs(e), 1/3) and np.allclose(W.sum(1), 1) and np.allclose(W[:, 0], W[:, 1])
    # constant: -e is .3, .1, -.2 for three photos: the middle value is .1
    assert np.isclose(fit(A(-.3, -.1, .2), np.ones((1, 3)))[0], .1)
    # six sets need +.1, the seventh +.3. Left out, each set gets +.1: only the seventh keeps an error, .2. Gain 1 - .2/.9 = 77.8%
    sets = np.repeat(c1.SETS, 4); sites = np.tile(A(*'aabc'), 7); e = np.where(sets == 'HAMMER', -.3, -.1); T, K = seven({REF: e}, sets, sites); g = T[REF]['plus_constant_vs_raw']; assert np.allclose(g['other'], 100*(1-.2/.9)) and np.allclose(K[REF], .1)
    # the scored set never enters its own constant
    f = np.where(sets == 'HAMMER', 5., -.1); assert np.isclose(seven({REF: f}, sets, sites)[0][REF]['constant_other_six']['HAMMER'], .1)
    # Gate 1 step: seven sets say +.1. A set that needs +.1 gains 100%, one that needs -.1 loses 100%
    for v, want in ((-.1, 100), (.1, -100)):
        assert np.allclose(gate1({REF: np.full(4, v)}, A(*'aabc'), K)[REF]['constant_vs_own_raw'], want)
    # realistic size: noise with a site part and an offset per set, uneven sites
    g = np.random.default_rng(1); sets = np.repeat(c1.SETS, [654, 652, 373, 100, 1000, 771, 775]); n = dict(zip(c1.SETS, (157, 28, 10, 100, 50, 20, 7))); num = np.array([g.integers(n[s]) for s in sets]); sites = num.astype(str); part = {s: g.normal(-.08, .08)+g.normal(0, .12, n[s]) for s in c1.SETS}
    e = np.array([part[s][i] for s, i in zip(sets, num)])+g.normal(0, .08, len(sets)); u = .6*e+g.normal(0, .06, len(e))
    T, K = seven({REF: e, 'offset': e+STOP, 'half': e/2, 'double': 2*e, 'other': u}, sets, sites); alone = T[REF]['plus_constant_vs_raw']
    assert np.allclose(T['offset']['A'], alone['stop']) and np.allclose([T['offset'][q] for q in ('B', 'C', 'D_hindsight')], 0)                   # MoGe-2 plus .0407 has no lead left in B, C, D
    assert all(np.allclose(T['half'][q], 50) and np.allclose(T['double'][q], -100) for q in ('A', 'C', 'D_hindsight'))                          # a real gain stays, a worse model is shown as worse
    assert np.allclose(T['half']['B'][0], 100*(1-T['half']['error']['raw']/T[REF]['error']['stop']))
    # against C1's own scoring code, which was written separately
    D = {s: [dict(id=0, site=x, old=a, new=np.array([b])) for x, a, b in zip(sites[sets == s], e[sets == s], u[sets == s])] for s in c1.SETS}; old, new = (lambda r: r['old']), (lambda r: r['new']); q = c1.shift(D)
    assert np.isclose(K[REF][0], q) and all(np.isclose(T[REF]['constant_other_six'][s], c1.shift({x: R for x, R in D.items() if x != s})) for s in D)
    for name, mine, his in (('A', T['other']['A'], c1.compare(D, old, new)), ('B', T['other']['B'], c1.compare(D, lambda r: r['old']+STOP, new)), ('stop', alone['stop'], c1.compare(D, old, lambda r: r['old']+STOP))):
        print(f'{name:5s} here', np.round(mine, 2), 'c1_score.py', np.round(his['gain'], 2)); assert np.isclose(mine[0], his['gain'][0]) and np.allclose(mine, his['gain'], atol=1.5)
    # refitted in every draw: no other constant does better on that draw
    W = weights(sets, sites, 0); assert np.allclose(W.sum(1), 7) and all(W[r] @ np.abs(e+K[REF][r]) <= min(W[r] @ np.abs(e+k) for k in -e[::7])+1e-12 for r in range(0, 2001, 400)) and K[REF].std() > 0
    print('ok')


def main(argc, *argv):
    if argv[1] == 'selftest':
        selftest(); return 0
    assert argv[1] == 'score' and not os.path.exists(argv[3]), 'one look only'
    E, sets, sites = load(argv[2]); T, K = seven(E, sets, sites); o = dict(seven_sets=T, gate1_5_of_19_models={s: gate1(*load_gate1(s), K) for s in GATE1})
    json.dump(o, open(argv[3], 'w'), indent=1); show(o); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
