"""Asked for by the two readers of paper draft 8 (D144): on the same 191 photos in two ways (see same_photos.py; stored errors only, after the fact, no marks)
(a) the models beside MoGe-2 plus the constant, (b) the constant set by set, (c) DIODE, where the loader changes nothing, so only the other settings differ, (d) the share of points that MoGe-2's own mask leaves on KITTI, against UniDepthV2-L, which has no mask, (e) which published runs have the true camera.
Same counting and the same draws as same_photos.py.   usage: python code/x16/beside_constant.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import same_photos as P


def main(argc: int, *argv: str) -> int:
    os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; M = ['moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2']; e = {}
    for m in M:
        for c, suf in (('U', ''), ('K', '_withK')): e[m, c, 1] = np.array([E[P.PAIR[m]+suf][at[k]] for k in keys]); e[m, c, 2] = np.array([rec[m][k]['full_'+c]['log_scale'] for k in keys])
    n = {q: len(set(p[s == q])) for q in P.S4}; W = {q: np.vstack([np.ones(n[q]), np.random.default_rng([20261224, i]).multinomial(n[q], np.full(n[q], 1/n[q]), P.DRAWS)]) for i, q in enumerate(P.S4)}
    mean = lambda x, use: sum(W[q] @ np.array([np.abs(x[(s == q) & (p == v)]).mean() for v in np.unique(p[s == q])])/n[q] for q in use)/len(use)
    t = lambda g: f'{g[0]:.1f} [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]'; name = dict(U='camera unknown', K='true camera')
    print(f'{len(keys)} photos')
    for c in 'UK':
        for lab, use in (('four sets', P.S4), ('without KITTI', ('NYUv2', 'ETH3D', 'DIODE'))):
            print(f'(a) {name[c]}, {lab}: gain over MoGe-2 plus .0407 in %, cut | uncut')
            for m in M[1:]: print(f'   {m}: '+' | '.join(t(100*(1-mean(e[m, c, w], use)/mean(e['moge2_vitl', c, w]+P.D.CONST, use))) for w in (1, 2)))
    for c in 'UK':
        print(f'(b) {name[c]}: gain of the constant over MoGe-2 in %, cut | uncut')
        for q in P.S4: print(f'   {q}: '+' | '.join(t(100*(1-mean(e['moge2_vitl', c, w]+P.D.CONST, (q,))/mean(e['moge2_vitl', c, w], (q,)))) for w in (1, 2)))
    d = s == 'DIODE'; print(f'(c) DIODE, {d.sum()} photos, no turn and no cut: middle size of the change between the two ways, unknown | true camera; mean signed error unknown camera, published | ours')
    for m in M: print(f'   {m}: '+' | '.join(f'{np.median(np.abs(e[m, c, 2]-e[m, c, 1])[d]):.3f}' for c in 'UK')+f'; {e[m, "U", 1][d].mean():+.3f} | {e[m, "U", 2][d].mean():+.3f}')
    k = [x for x in keys if x[0] == 'KITTI']; r = np.array([rec['moge2_vitl'][x]['full_U']['n_scored']/rec['unidepthv2'][x]['full_U']['n_scored'] for x in k]); print(f'(d) KITTI, {len(k)} photos: points scored for MoGe-2 as a share of those for UniDepthV2-L, smallest {100*r.min():.2f}%, middle {100*np.median(r):.2f}%, largest {100*r.max():.2f}%')
    w = sorted(x for x in E if x.endswith('_withK')); print(f'(e) published runs with the true camera: {len(w)}; of these without a run for unknown camera: {[x for x in w if x[:-6] not in E]}; MoGe-2 itself among them: {"moge2_withK" in w}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
