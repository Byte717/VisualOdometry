"""K24 part 0, recount by the lead with own code: the states d and n again from the judge's replayed draws, then N, G, T, P with own redraws. Report only.
usage: python recount_part0.py <results/x3/K24/part0> <results/x3/K23/preds.jsonl>"""
import json, sys
import numpy as np
def main(argc, *argv):
    A, f = argv[1:3]; L = json.load(open(f'{A}/lists.json')); V = json.load(open(f'{A}/train_views.json')); P = {(r['scene'], r['id']): r for r in map(json.loads, open(f)) if r['family'] == 'MetricScenes-video'}
    got = [{(V[i][2], V[i][3]) for i in np.unique(np.load(f'{A}/batches_b{b}.npy')) if V[i][0] == 'MetricScenes-video' or V[i][1] == 'MetricScenes-video'} for b in range(3)]; vid = [{i.split('/')[0] for _, i in g} for g in got]
    bad = sum(s != ''.join('d' if (p, i) in got[b] else 'n' if i.split('/')[0] in vid[b] else 'x' for b in range(3)) for p, i, s in L['main']); print('main: photos whose letters differ from my own', bad, 'of', len(L['main'])); print('apart: letters d differ', sum(any((c == 'd') != ((p, i) in got[b]) for b, c in enumerate(s)) for p, i, s in L['apart']), 'of', len(L['apart']))
    err = lambda r: np.abs(r['e']+np.array(r['s'])-r['s0'])
    def rows(K):
        o = {}
        for p, i, s in K: e = err(P[p, i]); o.setdefault(p, []).append((np.mean([e[b] for b in range(3) if s[b] == 'n']), np.mean([e[b] for b in range(3) if s[b] == 'd']), abs(P[p, i]['e'])))
        return np.array([np.mean(v, 0) for v in o.values()])
    q = {}; [q.setdefault(p, []).append((err(P[p, i]).mean(), abs(P[p, i]['e']))) for p, i in L['stop']]; C = np.array([np.mean(v, 0) for v in q.values()]); g = np.random.default_rng(99)
    for t in ('main', 'apart'):
        T = rows(L[t]); a = np.array([T.mean(0)]+[T[g.integers(0, len(T), len(T))].mean(0) for _ in range(10000)]); c = np.array([C.mean(0)]+[C[g.integers(0, len(C), len(C))].mean(0) for _ in range(10000)]); N = np.log(a[:, 0]/a[:, 1]); G = np.log(c[:, 0]/c[:, 1])-np.log(a[:, 1]/a[:, 2]); ci = lambda v: '%.3f [%.3f, %.3f]' % (v[0], *np.percentile(v[1:], [2.5, 97.5]))
        k = [x for x in np.arange(-2, 4.001, .01) if np.percentile(N[1:]-x*G[1:], 2.5) <= 0 <= np.percentile(N[1:]-x*G[1:], 97.5)]; print(t, len(T), 'places | errors never drawn %.4f drawn %.4f MoGe-2 %.4f | new videos C1 %.4f MoGe-2 %.4f' % (*a[0], *c[0]), '| N', ci(N), '| G', ci(G), '| T', ci(N-.5*G), '| P %.2f [%.2f, %.2f]' % (N[0]/G[0], k[0], k[-1]))
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
