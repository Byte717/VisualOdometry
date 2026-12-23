"""K1b, recount by the lead from the rows of result.json, own code (weights, X, KILL number) and the signed means promised in LEAD_NOTE.md. Report only."""
import collections, json, sys
import numpy as np
def main(argc, *argv):
    R = [r for r in json.load(open(argv[1]))['rows'] if not r['pilot'] and r['family'] != 'MetricScenes-photo']; F = sorted({r['family'] for r in R})
    n = collections.Counter((r['family'], r['scene']) for r in R); s = collections.Counter(f for f, _ in n); w = np.array([1/n[r['family'], r['scene']]/s[r['family']]/len(F) for r in R]); print(len(R), 'pictures', dict(s), 'weights', w.sum().round(6))
    g = lambda a, b, m='moge2': np.array([r['m'][m][a]-r['m'][m][b] for r in R]); G = dict(Gd=g('ind', 'bandd'), G2=g('in2', 'band2'), G5=g('in5', 'band5'), G0=g('foot0', 'band0')); fam = np.array([r['family'] for r in R])
    X = abs(G['G5'])-np.maximum(abs(G['G2']), abs(G['G0'])); print('X all %.3f' % (w@X), {f: round(float(np.average(X[fam == f], weights=w[fam == f])), 3) for f in F})
    for k, v in G.items(): print(f'{k}: signed mean {w@v:+.3f}  mean size {w@abs(v):.3f}  median size {np.median(abs(v)):.3f}  share over .3 {w@(abs(v) > .3):.3f}', {f: round(float(np.average(v[fam == f], weights=w[fam == f])), 3) for f in F})
    q = np.argsort(X)[::-1]; keep = np.ones(len(X), bool); print('X without its largest 5%% / 10%% of pictures: %s' % [round(float(np.average(np.delete(X, q[:int(len(X)*c)]), weights=np.delete(w, q[:int(len(X)*c)]))), 3) for c in (.05, .1)], ' share of pictures with X > 0: %.2f' % (w@(X > 0)), ' median X %.3f' % np.median(X))
    st = np.array([r['step5'] for r in R]); a = np.array([r['m']['moge2']['in5'] for r in R]); o = np.array([r['m']['moge2']['out5']-r['m']['moge2']['out0'] for r in R]); b = np.array([r['m']['moge2']['band5'] for r in R])
    print('new object: signed mean of r in %+.3f, of r band %+.3f; shift of the rest of the photo by the object, median size %.4f' % (w@a, w@b, np.median(abs(o)))); print('slope of G5 on the true step (0 = right, 1 = object drawn at the depth of its background): %.2f' % (np.cov(st, G['G5'], aweights=w)[0, 1]*-1/np.cov(st, aweights=w)))
    near = st > 0; print('pictures whose band is nearer than the object:', near.sum()); return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
