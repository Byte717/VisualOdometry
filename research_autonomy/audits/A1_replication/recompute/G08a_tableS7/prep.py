"""G08a_tableS7 blind replication, step 1: load raw per-photo errors and build place-level aggregates.

Inputs (raw, per photo):
  results/x22/records.jsonl.gz          our X22 runs (frame W = whole photo as stored, L = loader cut, R = resized)
  results/dimed_errors/errors_44runs.npz published per-photo errors of [1] (cut photos)
Output: place_means.npz in this folder (per set: place labels, per-config place means of |e|).
"""
import gzip
import json
import collections
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
OUT = ROOT + '/audits/A1_replication/recompute/G08a_tableS7'
C = 0.0407
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
RUN6 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']
MODELS = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']


def main(argc: int, *argv: str) -> int:
    recs = [json.loads(l) for l in gzip.open(ROOT + '/results/x22/records.jsonl.gz', 'rt')]
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
    ridx = {r: i for i, r in enumerate(runs)}

    # X22 whole-photo errors: (set, id) -> {(model, cam): e}
    whole = collections.defaultdict(dict)
    loader = collections.defaultdict(dict)
    place_x22 = {}
    for r in recs:
        key = (r['set'], r['id'])
        if r['frame'] == 'W' and r['cam'] in ('U', 'K'):
            whole[key][(r['model'], r['cam'])] = r['e']
            place_x22[key] = r['place']
        elif r['frame'] == 'L' and r['cam'] in ('U', 'K'):
            loader[key][(r['model'], r['cam'])] = r['e']

    # check of frame meaning: loader-cut runs vs published, whole vs published (median |diff| over the 179 photos)
    check = {}
    for m in MODELS:
        for cam in ('U', 'K'):
            run = m if cam == 'U' else m + '_withK'
            dl, dw = [], []
            for i in range(len(ds)):
                key = (str(ds[i]), str(fn[i]))
                if key in loader and (m, cam) in loader[key]:
                    dl.append(abs(loader[key][(m, cam)] - E[i, ridx[run]]))
                    dw.append(abs(whole[key][(m, cam)] - E[i, ridx[run]]))
            check[f'{m}/{cam}'] = (len(dl), float(np.median(dl)), float(np.median(dw)))
    print('median |e_L - e_pub|, |e_W - e_pub| on loader photos:')
    for k, v in check.items():
        print('  ', k, v)

    # place label check against the paper's definition (NYUv2 8-number blocks, DDAD 80-frame blocks)
    bad = 0
    for (s, i), p in place_x22.items():
        if s == 'NYUv2':
            bad += int(int(i) // 8 != int(p))
        elif s == 'DDAD':
            bad += int(int(i.split('/')[1]) // 80 != int(p))
        elif s == 'KITTI':
            bad += int(i.split('/')[0] != p)
        elif s == 'ETH3D':
            bad += int(i.split('/')[0] != p)
        elif s == 'iBims-1':
            bad += int(i != p)
        elif s == 'HAMMER':
            bad += int(i.split('_')[0] != p)
    print('place labels not matching the stated definition:', bad)

    # config list: (feed, cam, model) with model in MODELS + 'moge2c'
    cfgs = []
    for feed in ('cut', 'whole'):
        for cam in ('U', 'K'):
            for m in MODELS + ['moge2c']:
                cfgs.append((feed, cam, m))
    out = {'cfgs': np.array(['|'.join(c) for c in cfgs])}
    counts = {}
    for s in SETS7:
        idx = np.where(ds == s)[0]
        if s == 'DIODE':
            places = np.array([str(pl[i]) for i in idx])
        else:
            places = np.array([place_x22[(s, str(fn[i]))] for i in idx])
        up, inv = np.unique(places, return_inverse=True)
        cols = []
        for feed, cam, m in cfgs:
            base = 'moge2' if m == 'moge2c' else m
            add = C if m == 'moge2c' else 0.0
            if feed == 'cut' or s == 'DIODE':
                run = base if cam == 'U' else base + '_withK'
                e = E[idx, ridx[run]]
            else:
                e = np.array([whole[(s, str(fn[i]))][(base, cam)] for i in idx])
            a = np.abs(e + add)
            pm = np.bincount(inv, weights=a, minlength=len(up)) / np.bincount(inv, minlength=len(up))
            cols.append(pm)
        out['pm_' + s] = np.stack(cols, axis=1)  # places x configs
        out['pl_' + s] = up
        counts[s] = (len(idx), len(up))
    print('photos, places per set:', counts)
    np.savez(OUT + '/place_means.npz', **out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
