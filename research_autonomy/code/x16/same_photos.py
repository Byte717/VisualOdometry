"""The same photos in two ways, stored per-photo errors only; no model is run. After the fact, no marks (D144).
(1) Published runs of [1] on the cut-outs of MoGe's benchmark loader (results/dimed_errors). (2) Our own older runs, ../research_reset E020: the whole photo, short side 384, 1,800 tokens, each model's own mask. They also score differently: (1) median of ln(prediction/truth), (2) ln of the ratio of the medians.
Counting: places equal in a set, sets equal; places redrawn 10,000 times inside sets, the same draws for both ways. e > 0 is too far. Our older run of the large MoGe-2 used the version that also predicts surface normals (found by the blind recount), so it is set beside the published run of that version, moge2_vitl_normal; for the smaller ViT-B we cannot tell the version, and the paper does not use it; the first output, against the plain versions, is same_photos_first.out.txt. DIODE's two halves are one set. Both ways use about 1,321 px for DIODE.
usage: python code/x16/same_photos.py        and, with a second argument, the folder of our own runs on the cut-outs: python code/x16/same_photos.py results/mb"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D

E020 = f'{ROOT}/../research_reset/experiments/E020_camera_consistency/records_'; MAN = f'{ROOT}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'
SET = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE'); S4 = ('NYUv2', 'KITTI', 'ETH3D', 'DIODE')
PAIR = dict(moge2_vitl='moge2_vitl_normal', metricanything='metricanything_pointmap', foundationgeo='foundationgeo', unidepthv2='unidepth_v2', moge2_vitb='moge2_vitb'); DRAWS = 10000


def main(argc: int, *argv: str) -> int:
    os.chdir(ROOT); E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}; assert (z['ds'].astype(str) == ds).all()
    man = json.load(open(MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}{m}.jsonl'))} for m in PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in PAIR)]; print(f'{len(keys)} photos in both, of {len(rec["moge2_vitl"])}')
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = {}
    for m, run in PAIR.items():
        for c, suf in (('U', ''), ('K', '_withK')): e[m, c, 1] = np.array([E[run+suf][at[k]] for k in keys]); e[m, c, 2] = np.array([rec[m][k]['full_'+c]['log_scale'] for k in keys])
    print('\nmean signed error, MoGe-2 ViT-L with normals: cut-out (1) | whole photo (2) | middle of the difference (2)-(1)')
    for c in 'UK': print({'U': 'camera unknown', 'K': 'true camera'}[c]+': '+'; '.join(f'{q} ({(s == q).sum()} photos, {len(set(p[s == q]))} places) {e["moge2_vitl", c, 1][s == q].mean():+.3f} | {e["moge2_vitl", c, 2][s == q].mean():+.3f} | {np.median((e["moge2_vitl", c, 2]-e["moge2_vitl", c, 1])[s == q]):+.3f}' for q in S4))
    W = {q: np.vstack([np.ones(len(set(p[s == q]))), np.random.default_rng([20261224, i]).multinomial(len(set(p[s == q])), np.full(len(set(p[s == q])), 1/len(set(p[s == q]))), DRAWS)]) for i, q in enumerate(S4)}
    def mean(x, use):
        out = 0
        for q in use: u = np.unique(p[s == q]); out = out+W[q] @ np.array([np.abs(x[(s == q) & (p == v)]).mean() for v in u])/len(u)
        return out/len(use)
    t = lambda g: f'{g[0]:.1f} [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]'
    for c in 'UK':
        for name, use in (('four sets', S4), ('without KITTI', ('NYUv2', 'ETH3D', 'DIODE')), ('without DIODE', S4[:3]), ('KITTI alone', ('KITTI',))):
            print(f'\n{dict(U="camera unknown", K="true camera")[c]}, {name}: error of MoGe-2 (1) {mean(e["moge2_vitl", c, 1], use)[0]:.3f}, (2) {mean(e["moge2_vitl", c, 2], use)[0]:.3f}; gain over MoGe-2 in %, (1) | (2) | (2) minus (1)')
            for m in ['constant .0407', *list(PAIR)[1:]]:
                g = [100*(1-mean(e['moge2_vitl', c, w]+D.CONST if m[0] == 'c' else e[m, c, w], use)/mean(e['moge2_vitl', c, w], use)) for w in (1, 2)]; print(f'   {m}: {t(g[0])} | {t(g[1])} | {t(g[1]-g[0])}')
    print('\naverage in ln of three of the four averaged models (MetricAnything, FoundationGeo, UniDepthV2-L; UniK3D-L has no older run) over MetricAnything, gain in %, (1) | (2) | (2) minus (1); added after the first output')
    for c in 'UK':
        for name, use in (('four sets', S4), ('without KITTI', ('NYUv2', 'ETH3D', 'DIODE')), ('without DIODE', S4[:3])):
            g = [100*(1-mean(np.mean([e[m, c, w] for m in ('metricanything', 'foundationgeo', 'unidepthv2')], 0), use)/mean(e['metricanything', c, w], use)) for w in (1, 2)]; print(f'   {dict(U="camera unknown", K="true camera")[c]}, {name}: {t(g[0])} | {t(g[1])} | {t(g[1]-g[0])}')
    h = {r: E[r][ds == 'HAMMER'] for r in E if r.endswith('_withK')}; h = {r: np.nanmean([np.nanmean(v[pl[ds == 'HAMMER'] == u]) for u in np.unique(pl[ds == 'HAMMER'])]) for r, v in h.items()}; print(f'\nHAMMER, published runs with the true camera: {len(h)}, too far on average {sum(v > 0 for v in h.values())}; mean signed error, places equal, smallest {min(h.values()):+.3f}, middle {np.median(list(h.values())):+.3f}')
    if argc > 1:
        print('\nour own runs of MoGe-2 on the same cut-outs, against the published run (same rule: median of ln)')
        for q in D.SEVEN:
            f = f'{argv[1]}/{q}/moge2.jsonl'
            for reg, run in (('U', 'moge2'), ('K', 'moge2_withK')):
                r = [x for x in map(json.loads, open(f)) if x['reg'] == reg]; a = np.array([(x['e_med'], E[run][at[q, x['id']]]) for x in r if (q, x['id']) in at])
                if len(a): print(f'   {q} {reg}: {len(a)} photos, mean {a[:, 0].mean():+.3f} own, {a[:, 1].mean():+.3f} published; middle size of the difference {np.median(np.abs(a[:, 0]-a[:, 1])):.4f}, largest {np.abs(a[:, 0]-a[:, 1]).max():.3f}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
