"""Light check on the exposed public per-photo results of 2611.20518: size error of each run with and without the true camera, against MoGe-2 in the same condition.
usage: python withk.py <repo research_autonomy> <DIMED dir>"""
import sys, json
import numpy as np


def main(argc: int, *argv: str) -> int:
    repo, root = argv[1:3]; sys.path[:0] = [repo+'/code', repo+'/experiments/R1']
    import x4_constant as x4
    R = [m for m in x4.RUNS]; L = {}
    for m in R:
        for t in ('', '_withK'):
            d = x4.r10.load(root, m+t); L[m+t] = {k: v[0] for k, v in d.items()}
    keys = [k for k in L['moge2'] if all(k in d for d in L.values())]; print('photos', len(keys), 'runs', len(L))
    assert not any(s == 'ETH3D' and f.startswith(x4.c1.LOCKED) for s, f in keys)
    sets = np.array([s for s, _ in keys]); sites = np.array([x4.c1.site(s, dict(id=f, scene=f.split('/')[0])) for s, f in keys]); W = x4.weights(sets, sites, 0)
    names = list(dict.fromkeys(sets)); E = {m: np.array([d[k] for k in keys]) for m, d in L.items()}; T = {m: x4.total(e, W, 0)/7 for m, e in E.items()}
    f = lambda v: '%+6.1f [%+6.1f, %+6.1f]' % tuple(v)
    print('run | error no camera, true camera | gain over MoGe-2: no camera | true camera | difference in points of 100 ln ratio')
    for m in R[1:]:
        a, b = T[m]/T['moge2'], T[m+'_withK']/T['moge2_withK']; d = 100*np.log(b/a)
        print('%-24s %.3f %.3f | %s | %s | %+5.1f [%+5.1f, %+5.1f]' % (m, T[m][0], T[m+'_withK'][0], f(x4.gain(T['moge2'], T[m])), f(x4.gain(T['moge2_withK'], T[m+'_withK'])), d[0], *np.percentile(d[1:], [2.5, 97.5])))
    print('MoGe-2', T['moge2'][0].round(4), 'with camera', T['moge2_withK'][0].round(4), 'gain from the camera', f(x4.gain(T['moge2'], T['moge2_withK'])))
    for t in ('', '_withK'):
        e = E['moge2'+t]; c = x4.total(e, W, .0407)/7; print('constant .0407 on moge2'+t, f(x4.gain(T['moge2'+t], c)), 'per set', {n: round(float(100*(1-(W[0]*(sets == n)*abs(e+.0407)).sum()/(W[0]*(sets == n)*abs(e)).sum())), 1) for n in names}, 'mean signed error per set', {n: round(float((W[0]*(sets == n)*e).sum()), 3) for n in names})
    c = x4.total(E['moge2'], W, .0407)/7; print('true camera against constant, MoGe-2', f(x4.gain(c, T['moge2_withK'])))
    print('beats MoGe-2 with camera, set by set (gain %)')
    for m in ('metricanything_pointmap', 'foundationgeo', 'unik3d', 'depthpro2', 'depthpro2_h', 'moge3', 'moge3_vitg'):
        print('  %-24s' % m, {n: round(float(100*(1-(W[0]*(sets == n)*abs(E[m+'_withK'])).sum()/(W[0]*(sets == n)*abs(E['moge2_withK'])).sum())), 0) for n in names})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
