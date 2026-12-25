"""Is the gap between A18's RELLIS-3D interval (-6.3) and the stored one (-6.8) Monte Carlo noise? Same data, many seeds, both estimators."""
import sys, json
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import c1_score as c1
v = json.load(open(f'{RA}/results/r4_C1/verdict.json')); R = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/panel/RELLIS-3D.jsonl' for i in range(3)], lambda r: True)['RELLIS-3D']
x = c1.sites(R, lambda r: r['old']).mean(1); y = c1.sites(R, lambda r: r['new']).mean(1); n = len(x)
print('sites', n, 'point', 100*(1-y.mean()/x.mean()))
lo = []; hi = []
for s in range(40):
    g = np.random.default_rng(s); W = g.multinomial(n, np.full(n, 1/n), size=10000)/n; d = 100*(1-(W@y)/(W@x)); a, b = np.percentile(d, [2.5, 97.5]); lo.append(a); hi.append(b)
print('multinomial 40 seeds: lower mean %.2f sd %.2f min %.2f max %.2f | upper mean %.2f sd %.2f' % (np.mean(lo), np.std(lo), min(lo), max(lo), np.mean(hi), np.std(hi)))
g = np.random.default_rng(0); W = g.multinomial(n, np.full(n, 1/n), size=400000)/n; d = 100*(1-(W@y)/(W@x)); print('400k draws', np.percentile(d, [2.5, 97.5]))
print('stored', v['fresh']['RELLIS-3D']['gain'])
