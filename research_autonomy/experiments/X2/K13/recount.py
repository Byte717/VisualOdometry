"""K13 part B, recount by the lead with own code from the per-sign rows: size mark, S mark, class from laser, with and without the shape check, and what drives the spread. Report only.
usage: python recount.py <results/x2/K13>"""
import json, sys
import numpy as np
def main(argc, *argv):
    A = [json.loads(l) for l in open(f'{argv[1]}/maps.jsonl')]; sd = lambda v: np.std(v, ddof=1); a, b = np.log(.762), np.log(.914); f = lambda R, k: np.array([r[k] for r in R]); ok = [r for r in A if r.get('why') is None]; print(len(A), 'rows;', len(ok), 'usable;', sum(r['kind'] == 'front' for r in ok), 'fronts;', sorted({str(r.get('why')) for r in A}))
    for t, R in (('main', ok), ('with the merged-plaque signs', [r for r in A if r.get('r') is not None])):
        s, r, F = f(R, 'ln_size'), f(R, 'r'), f(R, 'kind') == 'front'; near = np.minimum(abs(s-a), abs(s-b)); print(t, len(R), '| near a standard %.3f' % (near <= .06).mean(), end=' | ')
        for n, c, o in (('30 in', a, b), ('36 in', b, a)): p = s[(abs(s-c) <= .091) & (abs(s-c) <= abs(s-o))]; print(n, len(p), 'sd %.4f median %+.4f' % (sd(p)-0, np.median(p)-c) if len(p) > 1 else '', end=' | ')
        again = f(R, 'ln_S_sign')-f(R, 'ln_S_laser'); cl = r+np.where(abs(s-b) < abs(s-a), b-a, 0.); print('sd r %.4f fronts %.4f backs %.4f median %+.4f (r again from S: largest difference %.1e) | class from laser sd %.4f fronts %.4f median %+.4f' % (sd(r), sd(r[F]), sd(r[~F]), np.median(r), abs(again-r).max(), sd(cl), sd(cl[F]), np.median(cl)))
    R = ok; r, s, L = f(R, 'r'), f(R, 'ln_size')-a, f(R, 'ln_S_laser'); at = np.log(f(R, 'laser_z')/f(R, 'map_z')); loc = at-L; g = np.random.default_rng(3); d = [sd(r[g.integers(0, len(r), len(r))]) for _ in range(4000)]
    print('95%% interval of sd r [%.3f, %.3f], share of redraws above .12: %.2f' % (*np.percentile(d, [2.5, 97.5]), (np.array(d) > .12).mean())); print('MoGe-2 whole photo: sd of its size error %.3f, median of ln(laser/map) %+.3f' % (sd(L), np.median(L)))
    print('r = size part + depth part: sd of ln(size/.762) %.3f, sd of (scale at the sign - scale of the photo) %.3f, correlation %.2f; signs with |r| > .2: %d' % (sd(s), sd(loc), np.corrcoef(s, loc)[0, 1], (abs(r) > .2).sum())); print('check r + ln(size/.762) = depth part, largest gap %.3f' % abs(r+s-loc).max()); q = np.sort(abs(r))[::-1]; print('largest |r|', q[:8].round(2).tolist(), ' sd without the 5 largest %.3f' % sd(r[abs(r) < q[4]]))
    return 0
if __name__ == '__main__': sys.exit(main(len(sys.argv), *sys.argv))
