"""K22, recount by the lead with own code from the stored head predictions and ensemble errors: spread, shares (both fits), drops, own draws. Report only.
usage: python recount.py <results/x2/K22 folder>"""
import collections, glob, json, os, sys
import numpy as np
def main(argc, *argv):
    O = argv[1]; P = {r['id']: r for r in map(json.loads, open(f'{O}/places.jsonl'))}; E = {r['id']: r['e_ens'] for r in map(json.loads, open(f'{O}/ens.jsonl')) if 'e_ens' in r}; r0 = next(iter(P.values())); print({k: str(v)[:60] for k, v in r0.items()}); H = collections.defaultdict(dict); T = {}
    for f in sorted(glob.glob(f'{O}/heads/*.npz')):
        h = os.path.basename(f)[:-4].rsplit('_f', 1)[0]; z = np.load(f)
        for i, x, t in zip(z['id'], z['p'].astype(float).mean(0), z['t']): H[h][str(i)] = x; T[str(i)] = float(t)
    I = [i for i in P if i in E]; fam = np.array(['MetricScenes' if i.startswith(('ms', 's4d')) or 'Metric' in str(P[i].get('family')) else 'PanoInfinigen' for i in I]); part = np.array([str(P[i].get('part')) for i in I]); print(len(I), collections.Counter(zip(fam, part)), {h: len(v) for h, v in H.items()})
    asis = np.median([abs(H['dinov2'][i]-T[i]) for i in I]); rel = asis > .5*np.median([abs(T[i]) for i in I]); print('stored p is', 'the error' if rel else 'the prediction'); g = np.random.default_rng(5)
    for F in ('MetricScenes', 'PanoInfinigen'):
        j = np.flatnonzero(fam == F); t = np.array([T[I[k]] for k in j]); e = np.array([E[I[k]] for k in j]); q = part[j]; X = {h: np.array([v[I[k]] for k in j])-(0 if rel else t) for h, v in H.items()}
        def st(s, x):
            tt, ee, y, u = t[s], e[s], (t+x)[s], t[s]-t[s].mean(); a = np.linalg.lstsq(np.c_[np.ones(len(s)), tt, ee], y, rcond=None)[0]; D = np.c_[u, u**2, u**3, ee, np.stack([(q[s] == v)*1. for v in sorted(set(q))], 1)]; b = np.linalg.lstsq(D, y, rcond=None)[0]; return x[s].std(), a[2]/a[1], b[3]/a[1]
        al = np.arange(len(j)); B = [g.integers(0, len(j), len(j)) for _ in range(600)]; M = {h: np.array([st(al, x)]+[st(s, x) for s in B]) for h, x in X.items()}; ci = lambda v: '%.3f [%.3f, %.3f]' % (v[0], *np.percentile(v[1:], [2.5, 97.5])); print(F, len(j), 'places; ensemble error sd %.3f, mean %.3f' % (e.std(), e.mean()))
        for h, m in M.items(): print('  %-11s spread %s share fit1 %s fit2 %s' % (h, ci(m[:, 0]), ci(m[:, 1]), ci(m[:, 2])), ' median |error| %.3f' % np.median(abs(X[h])), ' share of places within .20: %.2f' % (abs(X[h]) < .2).mean())
        for a, bs in (('siglip2', ('dinov2', 'dinov2_378')), ('vjepa2', ('dinov2', 'dinov2_224'))):
            for b in bs: print('  drop %s against %s: fit1 %s fit2 %s' % (a, b, ci(M[b][:, 1]-M[a][:, 1]), ci(M[b][:, 2]-M[a][:, 2])))
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
