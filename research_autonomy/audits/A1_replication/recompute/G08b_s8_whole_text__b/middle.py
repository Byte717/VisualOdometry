"""Rows on single-photo differences: L621.3/.4/.5/.w1, L645.12/.13/.w1, L647.19/.20."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load import load, SETS6, MODELS  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
data, recs, runs, z = load()
out = {}

# ---- 179-photo subsample: our cut (L) vs published, our whole (W) vs published
cut_med, whole_med, whole_med_all, cut_med_set = {}, {}, {}, {}
whole_signed_med = {}
for m in MODELS:
    for c in ('U', 'K'):
        dl, dw, dwa = [], [], []
        per_set = {}
        for s in SETS6:
            d = data[s]
            L = d['L'][(m, c)]
            sel = np.isfinite(L)
            diffL = L[sel] - d['pub'][(m, c)][sel]
            diffW = d['W'][(m, c)][sel] - d['pub'][(m, c)][sel]
            dl.append(diffL); dw.append(diffW)
            dwa.append(d['W'][(m, c)] - d['pub'][(m, c)])
            per_set[s] = float(np.median(np.abs(diffL)))
        dl = np.concatenate(dl); dw = np.concatenate(dw); dwa = np.concatenate(dwa)
        k = '%s|%s' % (m, c)
        cut_med[k] = float(np.median(np.abs(dl)))
        whole_med[k] = float(np.median(np.abs(dw)))
        whole_signed_med[k] = float(np.median(dw))
        whole_med_all[k] = float(np.median(np.abs(dwa)))
        cut_med_set[k] = per_set
        assert len(dl) == 179
out['n_subsample'] = 179
out['cut_median_abs_diff_179'] = cut_med
out['cut_median_abs_diff_per_set'] = cut_med_set
out['whole_median_abs_diff_179'] = whole_med
out['whole_median_signed_diff_179'] = whole_signed_med
out['whole_median_abs_diff_all3554'] = whole_med_all
out['L621.3_max_cut'] = max(cut_med.values())
out['L621.3_max_cut_per_set'] = max(max(v.values()) for v in cut_med_set.values())
out['L621.w1_models_within_.0005_both_cams'] = sum(
    1 for m in MODELS if cut_med['%s|U' % m] <= .0005 and cut_med['%s|K' % m] <= .0005)
out['L621.4_min_whole'] = min(whole_med.values())
out['L621.5_max_whole'] = max(whole_med.values())
out['L621.4_5_unknown_only'] = [min(v for k, v in whole_med.items() if k.endswith('|U')),
                                max(v for k, v in whole_med.items() if k.endswith('|U'))]
out['L621.4_5_all3554'] = [min(whole_med_all.values()), max(whole_med_all.values())]
out['L621.4_5_signed_abs'] = [min(abs(v) for v in whole_signed_med.values()), max(abs(v) for v in whole_signed_med.values())]

# ---- NYUv2, unknown camera: stored (whole) photo vs loader's cut photo, per model
d = data['NYUv2']
idx_labels = d['place']
uniq = sorted(set(idx_labels)); idx = np.array([uniq.index(x) for x in idx_labels]); P = len(uniq)


def pmean_all(v):
    return float((np.bincount(idx, weights=v, minlength=P) / np.bincount(idx, minlength=P)).mean())


shift = {}
for m in MODELS:
    eW = d['W'][(m, 'U')]; eC = d['pub'][(m, 'U')]; eL = d['L'][(m, 'U')]
    sel = np.isfinite(eL)
    shift[m] = {
        'place_mean_diff': pmean_all(eW) - pmean_all(eC),           # primary
        'photo_mean_diff': float(eW.mean() - eC.mean()),
        'median_of_diffs': float(np.median(eW - eC)),
        'diff_of_medians': float(np.median(eW) - np.median(eC)),
        'own_cut_33_median_of_diffs': float(np.median(eW[sel] - eL[sel])),
        'own_cut_33_mean_diff': float(np.mean(eW[sel] - eL[sel])),
    }
out['NYUv2_shift_whole_minus_cut_U'] = shift
for k in ('place_mean_diff', 'photo_mean_diff', 'median_of_diffs', 'diff_of_medians',
          'own_cut_33_median_of_diffs', 'own_cut_33_mean_diff'):
    vals = [shift[m][k] for m in MODELS]
    out['L645.12_13_w1|' + k] = {'min_abs': min(abs(v) for v in vals), 'max_abs': max(abs(v) for v in vals),
                                 'n_negative': sum(1 for v in vals if v < 0)}

# ---- KITTI, frame R (whole photo made smaller to the cut photo's pixel count), unknown camera
d = data['KITTI']
kr = {}
for m, rid in (('unidepth_v2', 'L647.19'), ('unik3d', 'L647.20')):
    eR = d['R'][(m, 'U')]; eW = d['W'][(m, 'U')]
    assert np.isfinite(eR).sum() == 652
    kr[rid] = {
        'median_abs_change': float(np.median(np.abs(eR - eW))),   # primary
        'median_signed_change': float(np.median(eR - eW)),
        'change_of_median': float(np.median(eR) - np.median(eW)),
        'place_mean_signed_change': None,
        'n_photos': int(np.isfinite(eR).sum()),
    }
    # the true camera as an alternative
    eRk = d['R'][(m, 'K')]; eWk = d['W'][(m, 'K')]
    kr[rid]['K_median_abs_change'] = float(np.median(np.abs(eRk - eWk)))
out['KITTI_R'] = kr

json.dump(out, open(os.path.join(OUT, 'middle.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
