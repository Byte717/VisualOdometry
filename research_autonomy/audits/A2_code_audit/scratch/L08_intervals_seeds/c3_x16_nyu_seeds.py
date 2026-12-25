"""L08 check 3: X16 beside_constant (b), true camera, NYUv2 uncut: -30.5 [-69.9, -0.3] is printed as "shown to do harm". How often is the upper end below 0 with other seeds of the same counting?
Also: ETH3D/DIODE and the 'without KITTI' uncut constant (-9.1 [-20.4, .9]) and NYUv2 cut."""
import json
import os
import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, RA+'/code/x16')
import same_photos as P


def main(argc: int, *argv: str) -> int:
    os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]
    e = {(c, w): (np.array([E['moge2_vitl_normal'+suf][at[k]] for k in keys]) if w == 1 else np.array([rec['moge2_vitl'][k]['full_'+c]['log_scale'] for k in keys])) for c, suf in (('U', ''), ('K', '_withK')) for w in (1, 2)}
    n = {q: len(set(p[s == q])) for q in P.S4}; print('places', n, 'photos', {q: int((s == q).sum()) for q in P.S4})
    out = {}
    for sd in range(20):
        W = {q: np.vstack([np.ones(n[q]), np.random.default_rng([20261224+sd, i]).multinomial(n[q], np.full(n[q], 1/n[q]), P.DRAWS)]) for i, q in enumerate(P.S4)}
        mean = lambda x, use: sum(W[q] @ np.array([np.abs(x[(s == q) & (p == v)]).mean() for v in np.unique(p[s == q])])/n[q] for q in use)/len(use)
        for lab, use, w in (('NYUv2 uncut K', ('NYUv2',), 2), ('NYUv2 cut K', ('NYUv2',), 1), ('without KITTI uncut K', ('NYUv2', 'ETH3D', 'DIODE'), 2)):
            g = 100*(1-mean(e['K', w]+P.D.CONST, use)/mean(e['K', w], use)); out.setdefault(lab, []).append((g[0], *np.percentile(g[1:], [2.5, 97.5])))
    for k, v in out.items():
        v = np.array(v); print(f'{k}: point {v[0, 0]:.2f}; upper ends {np.round(v[:, 2], 2).tolist()}; below 0 in {int((v[:, 2] < 0).sum())} of {len(v)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
