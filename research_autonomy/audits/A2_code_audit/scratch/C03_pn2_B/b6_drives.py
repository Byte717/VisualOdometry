import sys, gzip, json, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import paper_numbers_2 as Q, paper_numbers as P
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
T = Q.table(pub, 'U', [P.M2, P.MA, P.UD, P.UK], Q.TEN); D = Q.pair(T)
block = {r['id']: r['scene'] for r in map(json.loads, gzip.open(f'{Q.ROOT}/experiments/R2/gate1_records/rellis.jsonl.gz', 'rt')) if r['arm'] == 'moge2/U'}
order = list(dict.fromkeys(block[i] for i in sorted(block))); drv = np.array([o.split('_')[0] for o in order]); Dr = sorted(set(drv))
for mode in ('blocks', 'drives'):
    g = np.random.default_rng(Q.SEED); R = {}
    for s, X in D.items():
        if s == 'RELLIS-3D' and mode == 'drives':
            w5 = np.vstack([np.full(5, .2), Q.draw(5, g)]); W = np.array([[w[Dr.index(d)]/np.sum(drv == d) for d in drv] for w in w5])
        else:
            W = np.vstack([np.full(len(X), 1/len(X)), Q.draw(len(X), g)])
        R[s] = np.sqrt(np.c_[W@X**2, W@X.mean(1)**2])
    lead = lambda S, i: (lambda M: 100*(1-M[:, 2]/M[:, i]))(np.mean([R[s] for s in S], 0))
    f = lambda q: Q.ci((q[0], *Q.ends(q[1:])))
    print(mode, 'all', f(lead(R, 0)), '; '.join(f'-{s} {f(lead([q for q in R if q != s], 0))}' for s in R))
