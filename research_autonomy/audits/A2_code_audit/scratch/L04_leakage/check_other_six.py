"""L04 check 1: is the 'constant fitted on the other six' really fitted without the scored set, and refitted per draw?
Independent brute force (all candidate k = data points) against e28_without_diode_2.own_constant row 0 and K42 constant_other_six; leakage test by corrupting the scored set."""
import json, os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.insert(0, RA+'/code/x12'); sys.path.insert(0, RA+'/code')
import e28_without_diode as D
import e28_without_diode_2 as D2


def brute(e, ds, pl, sets):
    """argmin_k mean over sets of (mean over places of (mean over photos of |e+k|)) by evaluating every candidate -e."""
    cand = np.unique(-np.concatenate([e[ds == s] for s in sets]))
    def obj(k):
        out = 0.
        for s in sets:
            m = ds == s; _, j, c = np.unique(pl[m], return_inverse=True, return_counts=True); out += (np.abs(e[m]+k)/c[j]).sum()/len(c)
        return out/len(sets)
    v = np.array([obj(k) for k in cand]); return cand[v.argmin()], v.min()


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, _ = D.read_public(); e = E[D.M2]
    out, first = D2.own_constant(e, ds, pl, D.SEVEN, 200)
    k42 = json.load(open(RA+'/experiments/X4/K42/result.json'))['seven_sets']['moge2']['constant_other_six']
    for s in D.SEVEN:
        b, _ = brute(e, ds, pl, [q for q in D.SEVEN if q != s]); print(f'{s}: own_constant {first[s]:+.4f} | brute force {b:+.4f} | K42 {k42[s]:+.4f}')
    # leakage test: corrupt each scored set, its own constant must not move
    for s in D.SEVEN:
        f = e.copy(); f[ds == s] += 5.0; _, g = D2.own_constant(f, ds, pl, D.SEVEN, 50); assert abs(g[s]-first[s]) < 1e-12, s
    print('corrupting the scored set leaves its constant unchanged: ok')
    # the constant varies across draws (refitted per draw)?
    raw = D.means(np.abs(e)[:, None], ds, pl); base = D.mean(raw, D.SEVEN)[:201, 0]; g = 100*(1-out/base); print(f'refit per draw (200 draws): {g[0]:.2f} [{np.percentile(g[1:], 2.5):.2f}, {np.percentile(g[1:], 97.5):.2f}]')
    # fixed constants (row-0) instead of refit, same 10000 draws, for comparison of the interval
    k = np.array([first[s] for s in ds]); M = D.means(np.stack([np.abs(e+k), np.abs(e)], 1), ds, pl); print('fixed constants, 10,000 draws:', D.t(D.gain(M, 0, 1, D.SEVEN)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
