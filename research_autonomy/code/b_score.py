"""Scores a Block B source against the frozen ensemble. usage: python b_score.py stage1 <truth.jsonl> <index.jsonl> <source jsonl> <out json> [min coverage]
       python b_score.py stage2 <truth> <index> <source jsonl> <out json> [extra control field ...]   (one look at the judge half)   |   python b_score.py selftest
Source error = e_ens + c. Stage 2: new = e_ens + w (c - m) on covered images, w and m fitted on dev by mean |e|, families equal, sites equal within a family."""
import collections
import json
import sys

import numpy as np

ALPHA = 1.7                        # 98.3% interval


def weights(R):
    n = collections.Counter((r['family'], r['scene']) for r in R); s = collections.Counter(f for f, _ in n); return np.array([1/(len(s)*s[r['family']]*n[r['family'], r['scene']]) for r in R])


def wmed(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]); return float(x[o][np.searchsorted(c, c[-1]/2)])


def fit(e, c, w):
    """min over (a, k) of sum w |e + a c + k| on covered images: grid over a, weighted median for k."""
    v = np.isfinite(c); b = (np.inf, 0, 0)
    for a in np.linspace(-.5, 1.5, 201):
        k = -wmed(e[v]+a*c[v], w[v]); L = float((w[v]*abs(e[v]+a*c[v]+k)).sum())
        if L < b[0]-1e-12:
            b = (L, float(a), k)
    return b[1:]


def use(e, c, p):
    return np.where(np.isfinite(c), e+p[0]*np.nan_to_num(c)+p[1], e)


def boot(R, a, b, n=10000, seed=0):
    """Share by which b cuts a, sites resampled within families."""
    S = collections.defaultdict(lambda: collections.defaultdict(list)); [S[r['family']][r['scene']].append((x, y)) for r, x, y in zip(R, abs(a), abs(b))]; g = np.random.default_rng(seed); A = np.zeros((n, 2)); P = np.zeros(2)
    for f in S:
        m = np.array([np.mean(v, 0) for v in S[f].values()]); A += m[g.integers(len(m), size=(n, len(m)))].mean(1)/len(S); P += m.mean(0)/len(S)
    q = 100*(1-A[:, 1]/A[:, 0]); return [round(float(100*(1-P[1]/P[0])), 2)]+[round(float(v), 2) for v in np.percentile(q, [ALPHA/2, 100-ALPHA/2])]


def shuffled(R, c, g):
    o = c.copy(); F = np.array([r['family'] for r in R])
    for f in set(F):
        i = np.where((F == f) & np.isfinite(c))[0]; o[i] = c[g.permutation(i)]
    return o


def judge(R, e, C, extra):
    """C: source correction; extra: name -> control correction. Returns the full Stage 2 result."""
    D = np.array([r['half'] == 'dev' for r in R]); J = ~D; w = weights([r for r, d in zip(R, D) if d]); RJ = [r for r, d in zip(R, D) if not d]; p = fit(e[D], C[D], w); new = use(e, C, p); k = -wmed(e[D], w); g = np.random.default_rng(1); T = dict(ensemble=e[J], constant_shift=e[J]+k)
    for a, c in extra.items():
        T[a] = use(e, c, fit(e[D], c[D], w))[J]
    sh = []
    for _ in range(100):
        c = shuffled(R, C, g); sh.append(boot(RJ, e[J], use(e, c, fit(e[D], c[D], w))[J], 10)[0])
    o = dict(weight=p[0], offset=p[1], n_judge=int(J.sum()), sites=len({(r['family'], r['scene']) for r in RJ}), coverage=float(np.isfinite(C[J]).mean()), dev_gain=boot([r for r, d in zip(R, D) if d], e[D], new[D])[0], gain=boot(RJ, e[J], new[J]), over={a: boot(RJ, v, new[J]) for a, v in T.items()}, control_gain={a: boot(RJ, e[J], v)[0] for a, v in T.items()}, shuffled_gain=dict(mean=float(np.mean(sh)), p95=float(np.percentile(sh, 95))), family={f: boot([r for r in RJ if r['family'] == f], *(np.array([v for r, v in zip(RJ, x) if r['family'] == f]) for x in (e[J], new[J])))[0] for f in sorted({r['family'] for r in R})})
    o['pass'] = bool(o['gain'][0] >= 5 and o['gain'][1] > 0 and all(v[0] > 0 for v in o['over'].values()) and o['gain'][0] > o['shuffled_gain']['mean'] and min(o['family'].values()) >= -5); return o


def main(argc, *argv):
    if argv[1] == 'selftest':
        g = np.random.default_rng(0); R = [dict(family=f'f{i%8}', scene=f's{i//2}', half=('dev', 'judge')[(i//2//8) % 2]) for i in range(1600)]; b = g.normal(0, .15, 1600); e = b+g.normal(0, .03, 1600); good = -e+g.normal(0, .18, 1600); null = g.normal(0, .18, 1600); good[::7] = np.nan
        a, z = judge(R, e, good, {}), judge(R, e, null, {}); print('informative', a['weight'], a['gain'], a['shuffled_gain'], a['pass'], '| empty', z['weight'], z['gain'], z['pass']); w = .15**2/(.15**2+.18**2); assert a['pass'] and not z['pass'] and abs(a['weight']-w) < .12 and abs(z['gain'][0]) < 2; print('ok'); return 0
    T = {r['id']: r for r in map(json.loads, open(argv[2]))}; I = {r['id']: r for r in map(json.loads, open(argv[3]))}; S = {r['id']: r for r in map(json.loads, open(argv[4]))}; val = lambda r, k: np.nan if r.get(k) is None or not r.get('covered', True) else float(r[k])
    if argv[1] == 'stage1':
        q = [i for i, r in I.items() if r['stage1'] and T[i]['e_ens'] is not None]; miss = [i for i in q if i not in S]; q = [i for i in q if i in S]; e = np.array([T[i]['e_ens'] for i in q]); c = np.array([val(S[i], 'c') for i in q]); v = np.isfinite(c); F = np.array([I[i]['family'] for i in q]); s = e+c; mad = lambda x: float(np.median(abs(x-np.median(x)))*1.4826); need = float(argv[6]) if argc > 6 else .5
        o = dict(n=len(q), missing=miss, coverage=float(v.mean()), sd_ens=float(e[v].std()), sd_src=float(s[v].std()), ratio=float(s[v].std()/e[v].std()), corr=float(np.corrcoef(e[v], s[v])[0, 1]), mean_src=float(s[v].mean()), robust_ratio=mad(s[v])/mad(e[v]), family={f: dict(cov=float(v[F == f].mean()), mean_ens=float(e[v & (F == f)].mean()), mean_src=float(s[v & (F == f)].mean()), sd_src=float(s[v & (F == f)].std())) for f in sorted(set(F)) if (v & (F == f)).any()})
        g = np.random.default_rng(0); B = [g.choice(np.where(v)[0], v.sum()) for _ in range(4000)]; o['ratio_ci'] = [float(x) for x in np.percentile([s[b].std()/e[b].std() for b in B], [2.5, 97.5])]; o['corr_ci'] = [float(x) for x in np.percentile([np.corrcoef(e[b], s[b])[0, 1] for b in B], [2.5, 97.5])]; o['stop'] = [k for k, x in (('spread', o['ratio'] > 1.5), ('correlation', o['corr'] > .3), ('coverage', o['coverage'] < need)) if x]
    else:
        q = [i for i in I if T[i]['e_ens'] is not None]; miss = [i for i in q if i not in S]; R = [I[i] for i in q]; e = np.array([T[i]['e_ens'] for i in q]); c = np.array([val(S[i], 'c') if i in S else np.nan for i in q]); o = dict(judge(R, e, c, {k: np.array([val(S[i], k) if i in S else np.nan for i in q]) for k in argv[6:]}), missing=len(miss))
    json.dump(o, open(argv[5], 'w'), indent=1); print(json.dumps({k: v for k, v in o.items() if k != 'missing'}, indent=1), 'missing', o['missing'] if isinstance(o['missing'], int) else len(o['missing']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
