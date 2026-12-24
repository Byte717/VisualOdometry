"""Truth-free checks of the solver and of the links (main dev-chosen graph)."""
import json, numpy as np, test
Z = dict(np.load('graph.npz')); n = len(test.rows()); a, b = test.links(Z, 'cross', 1.0); G = Z['G'].copy()
sd = lambda a, b: float(1.4826*np.median(np.abs((G[a]-G[b])-np.median(G[a]-G[b]))))
a2, b2 = test.random_links(Z, a, b, 0); out = dict(link_robust_sd=sd(a, b), random_link_robust_sd=sd(a2, b2))
x, _ = test.solve(Z, a, b, n); off = np.random.default_rng(1).normal(0, .1, n)
Z2 = dict(Z, G=Z['G']+off[Z['I']]); x2, _ = test.solve(Z2, a, b, n)
out.update(injected_offset_recovery_corr=float(np.corrcoef(x2-x, off)[0, 1]), injected_offset_recovery_slope=float(np.polyfit(off, x2-x, 1)[0]))
print(out); json.dump(out, open('diag.json', 'w'))
