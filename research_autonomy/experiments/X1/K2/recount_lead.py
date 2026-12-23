"""K2, recount by the lead with own code from the stored rows: beta_net, beta*, the count of low models with own site redraws, and the three extra slope lines of EXTRA_SLOPE.md. Report only.
usage: python recount_lead.py <results/x1/K2 folder>"""
import collections, json, math, sys
import numpy as np
N = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')
def main(argc, *argv):
    D = argv[1]; rd = lambda f: [json.loads(l) for l in open(f'{D}/{f}.jsonl')]; ob = [o for o in rd('objects') if not o['twin']]; H = collections.defaultdict(list); [H[o['word']].append(math.log(o['H'])) for o in ob]; sH = {w: np.std(v, ddof=1) for w, v in H.items()}; mu = {w: np.mean(v) for w, v in H.items()}; Y = {m: {r['key']: r for r in rd(m)} for m in N}; g = np.random.default_rng(11); low = {m: {} for m in N}
    def sites(R): 
        d = collections.OrderedDict(); [d.setdefault(r['family'], collections.OrderedDict()).setdefault(r['scene'], []).append(i) for i, r in enumerate(R)]; return [[np.array(v) for v in f.values()] for f in d.values()]
    def wt(S, n, pick=None):                              # weights: pairs equal in a site, sites equal in a family, families equal
        w = np.zeros(n)
        for f in S:
            for k in (range(len(f)) if pick is None else g.integers(0, len(f), len(f))): w[f[k]] += 1/len(f[k])/len(f)/len(S)
        return w
    for f, ks in (('main', (2**-.5, 1., 2**.5)), ('own', (1., 2**.25, 2**.5))):
        R = [r for r in rd(f) if r.get('arm', True)]; S = sites(R); lk = np.log(ks); lk = lk-lk.mean(); W = np.array([wt(S, len(R))]+[wt(S, len(R), 1) for _ in range(1000)]); s2 = np.array([sH[r['word']]**2 for r in R]); print(f, len(R), 'pairs', sum(map(len, S)), 'sites')
        for m in N:
            for ro in (0, 1):
                B = {}
                for a in ('obj', 'scr'):
                    y = np.array([[Y[m][r['key']]['shift'][a][i]-ro*Y[m][r['key']]['lf'][a][i] for i in (int(np.argmin(abs(np.array(r['doses'])-k))) for k in ks)] for r in R]); B[a] = -(y@lk)/(lk@lk)
                e = np.array([Y[m][r['key']]['e']-ro*Y[m][r['key']]['ef'] for r in R]); n = W@(B['obj']-B['scr']); mean = W@e; v = W@e**2-mean**2; star = np.array([w@(q/(q+s2)) for w, q in zip(W, v)]); low[m][f, ro] = n <= .5*star; print('  %-24s %-7s net %.4f [%.3f, %.3f] star %.4f ratio %.3f low %s raw/star %.2f' % (m, ('ln Z', 'ln Z/f')[ro], n[0], *np.percentile(n[1:], [2.5, 97.5]), star[0], n[0]/star[0], bool(low[m][f, ro][0]), (W[0]@B['obj'])/star[0]))
    A = np.array([np.all(list(low[m].values()), 0) for m in N]); print('low in all four places:', dict(zip(N, A[:, 0].tolist())), ' redraws with 3 or more low: %.2f' % (A[:, 1:].sum(0) >= 3).mean(), dict(zip(N, A[:, 1:].mean(1).round(2).tolist())))
    Q = [r for r in rd('own')]; cut = {'own line of K2 (all classes)': lambda r: True, '1 chairs and stools': lambda r: r['word'] in ('chair', 'stool'), '2 people outside MetricScenes': lambda r: r['word'] == 'person' and 'MetricScenes' not in r['family'], '3 without lamps and potted plants': lambda r: r['word'] not in ('lamp', 'potted plant')}; print('\nslope of the untouched photo\'s error on ln height minus class mean')
    for t, f in cut.items():
        R = [r for r in Q if f(r)]; S = sites(R); print(t, '|', len(R), 'objects,', sum(map(len, S)), 'sites,', len(S), 'families'); x = np.array([math.log(r['H'])-mu[r['word']] for r in R])
        for ro in (0, 1):
            out = []
            for m in N:
                e = np.array([Y[m][r['key']]['e']-ro*Y[m][r['key']]['ef'] for r in R])
                def b(rand):
                    p = q = 0.
                    for fam in S:
                        k = g.integers(0, len(fam), len(fam)) if rand else range(len(fam)); z = np.mean([[x[fam[i]].mean(), e[fam[i]].mean(), (x[fam[i]]**2).mean(), (x[fam[i]]*e[fam[i]]).mean()] for i in k], 0); p += z[3]-z[0]*z[1]; q += z[2]-z[0]**2
                    return p/q if q > 1e-12 else np.nan
                d = [b(True) for _ in range(500)]; out.append('%s %.3f [%.3f, %.3f]' % (m[:12], b(False), *np.nanpercentile(d, [2.5, 97.5])))
            print('   ', ('ln Z  ', 'ln Z/f')[ro], ' | '.join(out))
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
