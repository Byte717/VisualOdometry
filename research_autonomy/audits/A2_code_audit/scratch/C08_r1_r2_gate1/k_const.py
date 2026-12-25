"""MetricAnything's one constant fitted on the seven sets (weighted median of -e; photos equal in place, places in set, sets equal), U and K; then the Gate 1 control with the K constant."""
import sys, json, gzip, collections, numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code'); import paper_numbers as P
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
def const(run):
    E = P.published(pub, run); n = collections.Counter((s, P.place(s, f)) for s, f in E); ns = collections.Counter(s for s, _ in n)
    e = np.array(list(E.values())); w = np.array([1/(7*ns[s]*n[s, P.place(s, f)]) for s, f in E])
    x = -e; o = np.argsort(x); c = np.cumsum(w[o]); return float(x[o][np.searchsorted(c, c[-1]/2)])
kU, kK = const('metricanything_pointmap'), const('metricanything_pointmap_withK'); print('constant U %.4f K %.4f' % (kU, kK))
g = np.random.default_rng(20261223)
for arm, k in (('U', kU), ('K', 0.), ('K', kK), ('K', kU)):
    T = {s: v for s, v in P.table(pub, arm, [P.M2, P.MA, P.UD, P.UK, P.FG, 'ensemble'], False).items() if v}
    print(arm, 'shift %.4f' % k, P.ci(P.gain(T, 5, 1, g, shift=k)))
