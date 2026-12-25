"""Recount the narrow-lens test (Table 6 row 'Do narrow lenses explain the errors with known
camera?') from per-image records.

Records: iLab iLab:vo/results/r4/lens/<model>.jsonl and
lens_repair/unidepth_v2_DIODE.jsonl (copied to raw/). One row per image, variant
(full, crop, mask) and camera setting (K = true focal, U = unknown); e = median ln(pred/true) on
the pixels of the central crop.
Method: experiments/R4_final/A_lens/PLAN.md (written before the run), read for the definition:
  crop effect = e(crop,K) - e(full,K); beyond = e(crop,K) - e(mask,K)
  averages: images within scene, scenes within set, sets equal; HAMMER grouped into its 7
  physical scenes; DDAD, NYUv2, iBims-1 one site per image; scene bootstrap.
  lens slope: regression of true-focal error on log2(1/true view angle) and ln(own focal/true
  focal) (own focal from the U run of the same view); rows = full and crop view of each image,
  weighted like the averages (my reading; the plan does not give the weighting).
  A model passes only if crop effect >= .10 with interval above 0, beyond > 0 with interval above
  0, and lens slope >= .10 with interval above 0. Count of passing models.
Primary: repaired UniDepthV2 DIODE rows replace the originals (full/crop); 'mask' stays original.
"""
import json
import os
import collections
import math
import numpy as np

MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def site(r):
    s = r['set']
    if s in ('DDAD', 'NYUv2', 'iBims-1'):
        return r['id']
    if s == 'HAMMER':
        return r['scene'].split('_')[0]
    return r['scene']


def load(raw, m, repaired=True):
    rows = [json.loads(l) for l in open(os.path.join(raw, f'lens_{m}.jsonl')) if l.strip()]
    rows = [r for r in rows if r['var'] != 'END']
    d = collections.defaultdict(dict)
    meta = {}
    for r in rows:
        d[r['id']][(r['var'], r['reg'])] = r
        meta[r['id']] = (r['set'], site(r))
    if repaired and m == 'unidepth_v2':
        rr = [json.loads(l) for l in open(os.path.join(raw, 'lens_repair_unidepth_v2_DIODE.jsonl')) if l.strip()]
        for r in rr:
            d[r['id']][(r['var'], r['reg'])] = r
    return d, meta


def lnf_ratio(fov_own, fov_true):
    return math.log(math.tan(math.radians(fov_true) / 2) / math.tan(math.radians(fov_own) / 2))


def main(argc: int, *argv: str) -> int:
    root, bundle, out_dir = argv[1:4]
    here = os.path.join(out_dir, 'work')
    raw = os.path.join(bundle, 'G14a_records', 'raw')
    seeds = list(range(20261225, 20261235))
    B = 1000
    out = {'seeds': seeds, 'B': B}
    for drop_diode in (False, True):
        key = 'without_DIODE' if drop_diode else 'all_sets'
        out[key] = {}
        for m in MODELS:
            d, meta = load(raw, m)
            ids = sorted(i for i in d if not (drop_diode and meta[i][0] == 'DIODE'))
            sets = sorted({meta[i][0] for i in ids})
            sites = {s: sorted({meta[i][1] for i in ids if meta[i][0] == s}) for s in sets}
            sidx = {s: {st: k for k, st in enumerate(sites[s])} for s in sets}
            # per-site accumulators
            acc = {s: {'ce': [[] for _ in sites[s]], 'be': [[] for _ in sites[s]],
                       'S': np.zeros((len(sites[s]), 3, 3)), 't': np.zeros((len(sites[s]), 3)),
                       'nimg': np.zeros(len(sites[s]))} for s in sets}
            rows_xy = collections.defaultdict(list)
            for i in ids:
                s, st = meta[i]; k = sidx[s][st]; v = d[i]
                acc[s]['nimg'][k] += 1
                if v.get(('crop', 'K'), {}).get('e') is not None and v.get(('full', 'K'), {}).get('e') is not None:
                    acc[s]['ce'][k].append(v[('crop', 'K')]['e'] - v[('full', 'K')]['e'])
                if v.get(('crop', 'K'), {}).get('e') is not None and v.get(('mask', 'K'), {}).get('e') is not None:
                    acc[s]['be'][k].append(v[('crop', 'K')]['e'] - v[('mask', 'K')]['e'])
                for var in ('full', 'crop'):
                    if v.get((var, 'K'), {}).get('e') is not None and v.get((var, 'U'), {}).get('fov') is not None:
                        fg = v[(var, 'K')]['fov_gt']
                        x = np.array([1.0, math.log2(1.0 / fg), lnf_ratio(v[(var, 'U')]['fov'], fg)])
                        rows_xy[i].append((x, v[(var, 'K')]['e']))
            for i in ids:
                s, st = meta[i]; k = sidx[s][st]
                w = 1.0 / acc[s]['nimg'][k]  # images equal within site
                for x, y in rows_xy[i]:
                    acc[s]['S'][k] += w * np.outer(x, x)
                    acc[s]['t'][k] += w * x * y
            site_ce = {s: np.array([np.mean(x) for x in acc[s]['ce']]) for s in sets}
            site_be = {s: np.array([np.mean(x) for x in acc[s]['be']]) for s in sets}

            def point():
                ce = np.mean([site_ce[s].mean() for s in sets])
                be = np.mean([site_be[s].mean() for s in sets])
                XtX = sum(acc[s]['S'].sum(0) / len(sites[s]) for s in sets)
                Xty = sum(acc[s]['t'].sum(0) / len(sites[s]) for s in sets)
                return ce, be, float(np.linalg.solve(XtX, Xty)[1])
            ce_pt, be_pt, sl_pt = point()
            ends = {'ce': [], 'be': [], 'sl': []}
            for sd in seeds:
                rng = np.random.default_rng(sd)
                ce_b = np.zeros(B); be_b = np.zeros(B)
                XtX = np.zeros((B, 3, 3)); Xty = np.zeros((B, 3))
                for s in sets:
                    n = len(sites[s])
                    idx = rng.integers(0, n, size=(B, n))
                    ce_b += site_ce[s][idx].mean(1)
                    be_b += site_be[s][idx].mean(1)
                    cnt = np.zeros((B, n))
                    np.add.at(cnt, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
                    XtX += np.einsum('bk,kij->bij', cnt, acc[s]['S']) / n
                    Xty += np.einsum('bk,ki->bi', cnt, acc[s]['t']) / n
                ce_b /= len(sets); be_b /= len(sets)
                sl_b = np.linalg.solve(XtX, Xty[:, :, None])[:, 1, 0]
                for k_, arr in (('ce', ce_b), ('be', be_b), ('sl', sl_b)):
                    ends[k_].append(np.percentile(arr, [2.5, 97.5]))
            res = {'images': len(ids), 'sets': sets, 'sites_per_set': {s: len(sites[s]) for s in sets}}
            for name, k_, pt in (('crop_effect', 'ce', ce_pt), ('beyond_control', 'be', be_pt), ('lens_slope', 'sl', sl_pt)):
                e = np.array(ends[k_])
                res[name] = {'point': float(pt), 'lo': float(e[:, 0].mean()), 'hi': float(e[:, 1].mean()),
                             'lo_sd': float(e[:, 0].std(ddof=1)), 'hi_sd': float(e[:, 1].std(ddof=1))}
            res['pass_crop'] = bool(res['crop_effect']['point'] >= .10 and res['crop_effect']['lo'] > 0)
            res['pass_beyond'] = bool(res['beyond_control']['lo'] > 0)
            res['pass_slope'] = bool(res['lens_slope']['point'] >= .10 and res['lens_slope']['lo'] > 0)
            res['passes'] = res['pass_crop'] and res['pass_beyond'] and res['pass_slope']
            out[key][m] = res
            print(key, m, json.dumps({k: (v if not isinstance(v, dict) or 'point' not in v else [round(v['point'], 4), round(v['lo'], 4), round(v['hi'], 4)]) for k, v in res.items()}))
        out[key]['n_models_pass'] = sum(out[key][m]['passes'] for m in MODELS)
        out[key]['n_models_pass_crop_condition'] = sum(out[key][m]['pass_crop'] for m in MODELS)
        out[key]['n_models_pass_slope_condition'] = sum(out[key][m]['pass_slope'] for m in MODELS)
        print(key, 'n pass', out[key]['n_models_pass'])
    with open(os.path.join(here, 'lens_out.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
