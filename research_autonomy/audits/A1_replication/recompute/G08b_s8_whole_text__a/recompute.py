"""Blind recomputation for A1 group G08b_s8_whole_text__a.

Reads only raw per-photo records:
  results/dimed_errors/errors_44runs.npz  (published per-photo e, cut photos)
  results/x22/records.jsonl.gz            (our runs: W whole, L cut, per photo)
Writes stage results to stage.json in this folder.
"""
import gzip
import itertools
import json
import math
import os

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = ROOT + '/audits/A1_replication/recompute/G08b_s8_whole_text__a'
C0 = 0.0407
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SETS6 = [s for s in SETS7 if s != 'DIODE']
MODELS = {  # short name -> (published unknown, published true, x22 name)
    'MoGe2': ('moge2', 'moge2_withK', 'moge2'),
    'MA': ('metricanything_pointmap', 'metricanything_pointmap_withK', 'metricanything_pointmap'),
    'FG': ('foundationgeo', 'foundationgeo_withK', 'foundationgeo'),
    'UniK3D': ('unik3d', 'unik3d_withK', 'unik3d'),
    'UniD2': ('unidepth_v2', 'unidepth_v2_withK', 'unidepth_v2'),
}


def main(argc: int, *argv: str) -> int:
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E = z['E']
    runs = [str(r) for r in z['runs']]
    ds = np.array([str(s) for s in z['ds']])
    pl = np.array([str(s) for s in z['pl']])
    fn = np.array([str(s) for s in z['fn']])
    n = len(fn)

    def place_of(s, f, p):
        if s == 'NYUv2':
            return str(int(f) // 8)          # blocks of 8 photo numbers
        if s == 'DDAD':
            return str(int(f.split('/')[1]) // 80)   # blocks of 80 frame numbers
        return p
    place = np.array([place_of(ds[i], fn[i], pl[i]) for i in range(n)])

    # X22 records
    rec = {}
    x22place = {}
    for line in gzip.open(ROOT + '/results/x22/records.jsonl.gz', 'rt'):
        r = json.loads(line)
        rec[(r['set'], r['id'], r['model'], r['frame'], r['cam'])] = r['e']
        x22place[(r['set'], r['id'])] = r['place']

    info = {}
    # place counts and agreement of place labels
    info['place_counts_dimed'] = {s: int(len(np.unique(place[ds == s]))) for s in SETS7}
    info['photo_counts_dimed'] = {s: int((ds == s).sum()) for s in SETS7}
    mism = 0
    for i in range(n):
        if ds[i] == 'DIODE':
            continue
        if x22place.get((ds[i], fn[i])) != place[i]:
            mism += 1
    info['place_label_mismatch_x22_vs_derived'] = mism
    info['place_counts_x22'] = {s: len({x22place[k] for k in x22place if k[0] == s}) for s in SETS6}

    # per-photo series
    cut = {}
    whole = {}
    missing = 0
    for m, (pu, pk, xn) in MODELS.items():
        for cam, pub in (('U', pu), ('K', pk)):
            cut[(m, cam)] = E[:, runs.index(pub)].copy()
            w = cut[(m, cam)].copy()
            for i in range(n):
                if ds[i] == 'DIODE':
                    continue
                v = rec.get((ds[i], fn[i], xn, 'W', cam))
                if v is None:
                    missing += 1
                    w[i] = np.nan
                else:
                    w[i] = v
            whole[(m, cam)] = w
    info['missing_whole'] = missing

    # set/place index
    setinfo = {}
    for s in SETS7:
        idx = np.where(ds == s)[0]
        ups, pidx = np.unique(place[idx], return_inverse=True)
        setinfo[s] = (idx, pidx, len(ups))

    def placemean(v, s):
        idx, pidx, P = setinfo[s]
        return np.bincount(pidx, weights=v[idx], minlength=P) / np.bincount(pidx, minlength=P)

    # place-level |e| for series used in gains
    series = {}
    for src, D in (('cut', cut), ('whole', whole)):
        for (m, cam), v in D.items():
            series[(src, m, cam)] = {s: placemean(np.abs(v), s) for s in SETS7}
        for cam in ('U', 'K'):
            v = D[('MoGe2', cam)] + C0
            series[(src, 'MoGe2c', cam)] = {s: placemean(np.abs(v), s) for s in SETS7}
    # all 44 published runs (cut) for the lead count
    for j, rn in enumerate(runs):
        series[('pub', rn, '')] = {s: placemean(np.abs(E[:, j]), s) for s in SETS7}

    # signed place means for c_place (unknown camera)
    lines = {}
    for src, D in (('cut', cut), ('whole', whole)):
        for s in SETS7:
            a = placemean((D[('MoGe2', 'U')] + D[('MA', 'U')]) / 2, s)
            b = placemean((D[('UniD2', 'U')] + D[('UniK3D', 'U')]) / 2, s)
            lines[(src, s)] = (a, b)

    # KITTI mean |e| of MoGe-2 (drives equal)
    info['kitti_moge2_abs'] = {
        f'{src}_{cam}': float(series[(src, 'MoGe2', cam)]['KITTI'].mean())
        for src in ('cut', 'whole') for cam in ('U', 'K')}
    info['moge2_M7'] = {f'{src}_{cam}': float(np.mean([series[(src, 'MoGe2', cam)][s].mean() for s in SETS7]))
                        for src in ('cut', 'whole') for cam in ('U', 'K')}
    info['MA_M7'] = {f'{src}_{cam}': float(np.mean([series[(src, 'MA', cam)][s].mean() for s in SETS7]))
                     for src in ('cut', 'whole') for cam in ('U', 'K')}

    # parity on the 179 cut photos (frame L) against published
    par = {}
    nL = {}
    for m, (pu, pk, xn) in MODELS.items():
        for cam, pub in (('U', pu), ('K', pk)):
            d = []
            ours = []
            pubv = []
            per_set = {}
            for i in range(n):
                v = rec.get((ds[i], fn[i], xn, 'L', cam))
                if v is None:
                    continue
                pv = E[i, runs.index(pub)]
                d.append(abs(v - pv))
                ours.append(v)
                pubv.append(pv)
                per_set.setdefault(ds[i], []).append(abs(v - pv))
            d = np.array(d)
            par[f'{m}_{cam}'] = {
                'n': int(len(d)),
                'median_absdiff': float(np.median(d)),
                'absdiff_of_medians': float(abs(np.median(ours) - np.median(pubv))),
                'max_set_median_absdiff': float(max(np.median(x) for x in per_set.values())),
                'per_set_median_absdiff': {k: float(np.median(x)) for k, x in per_set.items()},
            }
            nL[f'{m}_{cam}'] = len(d)
    info['parity_L'] = par
    # whole-photo miss of the published errors on the same 179 photos
    miss = {}
    for m, (pu, pk, xn) in MODELS.items():
        for cam, pub in (('U', pu), ('K', pk)):
            d = []
            for i in range(n):
                if rec.get((ds[i], fn[i], xn, 'L', cam)) is None:
                    continue
                d.append(abs(rec[(ds[i], fn[i], xn, 'W', cam)] - E[i, runs.index(pub)]))
            miss[f'{m}_{cam}'] = float(np.median(d))
    info['whole_vs_published_on_179_median_absdiff'] = miss
    # counts from records
    info['x22_sets_W'] = sorted({k[0] for k in rec if k[3] == 'W' and k[2] == 'moge2'})
    setmod = {(kk[0], kk[2]) for kk in rec if kk[3] == 'W'}
    info['x22_models_W_all_six'] = sorted({mm for (_, mm) in setmod if all((s, mm) in setmod for s in SETS6)})
    info['x22_moge2_normal_KITTI_W_photos'] = len({k[1] for k in rec if k[2] == 'moge2_normal' and k[3] == 'W' and k[0] == 'KITTI' and k[4] == 'U'})
    info['x22_moge2_normal_sets'] = sorted({k[0] for k in rec if k[2] == 'moge2_normal'})
    info['x22_L_photos_per_model_cam'] = nL
    info['x22_W_photos'] = {s: len({k[1] for k in rec if k[0] == s and k[3] == 'W' and k[2] == 'moge2' and k[4] == 'U'}) for s in SETS6}

    with open(OUT + '/_info.json', 'w') as f:
        json.dump(info, f, indent=1)

    # save place-level data for the bootstrap stage
    pk_ = {}
    for key, d in series.items():
        for s, v in d.items():
            pk_['S|' + '|'.join(key) + '|' + s] = v
    for (src, s), (a, b) in lines.items():
        pk_[f'A|{src}|{s}'] = a
        pk_[f'B|{src}|{s}'] = b
    np.savez(OUT + '/_placedata.npz', **pk_)
    print(json.dumps(info, indent=1)[:6000])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
