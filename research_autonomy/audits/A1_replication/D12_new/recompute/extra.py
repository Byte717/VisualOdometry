"""D12 blind recompute, step 4: place part over sets (P16.4, P16.6) and the new photos (P16.9, P16.10).

Place part (section 3.3): per set, member error at a place = mean signed e of its photos there; line error at a place =
mean of its members' (MoGe: moge2, metricanything_pointmap; Uni: unidepth_v2, unik3d; abstract's list); subtract each
line's set average (mean over places); c_place = 2 mean(a b) / (mean(a^2) + mean(b^2)). Over sets: mean of the seven
values and t interval (6 df). Cut = published unknown-camera runs; whole = x22 frame W, cam U (DIODE published).
New photos (section 5.1, Table 1): experiments/R2/gate1_records (raw per-photo records), arm 'ensemble/U' (fixed average of
four) against 'metricanything_pointmap/U'; e = e_med; places: ZEDD photos, RELLIS-3D and FIORD 'scene'; sets equal.
"""
import os
import gzip
import json
import numpy as np
from math import sqrt, atanh, tanh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
S7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
T6 = 2.4469118511449692
MOGE = ['moge2', 'metricanything_pointmap']
UNI = ['unidepth_v2', 'unik3d']


def cplace(d, feed, s):
    up, inv = np.unique(d['pl_' + s], return_inverse=True)
    cnt = np.bincount(inv)

    def pm(m):
        e = d[f'E_pub|{m}_{s}'] if feed == 'cut' else d[f'E_W|{m}|U_{s}']
        return np.bincount(inv, weights=e) / cnt
    a = np.mean([pm(m) for m in MOGE], axis=0)
    b = np.mean([pm(m) for m in UNI], axis=0)
    a, b = a - a.mean(), b - b.mean()
    return float(2 * np.mean(a * b) / (np.mean(a * a) + np.mean(b * b)))


def tint(v):
    v = np.asarray(v)
    m, se = v.mean(), v.std(ddof=1) / sqrt(len(v))
    return float(m), float(m - T6 * se), float(m + T6 * se)


def main(argc: int, *argv: str) -> int:
    d = np.load(HERE + '/data.npz', allow_pickle=False)
    out = {}
    for feed in ('cut', 'whole'):
        vals = {s: cplace(d, feed, s) for s in S7}
        p, lo, hi = tint(list(vals.values()))
        z = [atanh(v) for v in vals.values()]
        zm, zlo, zhi = tint(z)
        loo = {s: tint([vals[t] for t in S7 if t != s]) for s in S7}
        out['cplace_' + feed] = {'per_set': vals, 'mean_t': [p, lo, hi], 'fisher_z_alt': [tanh(zm), tanh(zlo), tanh(zhi)],
                                 'leave_one_out_lo': {s: round(v[1], 3) for s, v in loo.items()}}
        print(feed, {s: round(v, 3) for s, v in vals.items()}, 'mean/t', [round(x, 3) for x in (p, lo, hi)],
              'z alt', [round(x, 3) for x in out['cplace_' + feed]['fisher_z_alt']],
              'min LOO lo', round(min(v[1] for v in loo.values()), 3))

    # new photos
    for rel in ('rellis', 'rellis_nocomp'):
        files = {'ZEDD': 'zedd', 'RELLIS-3D': rel, 'FIORD': 'fiord'}
        PM = {}
        nph = 0
        for s, f in files.items():
            R = [json.loads(l) for l in gzip.open(ROOT + f'/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')]
            by = {}
            for r in R:
                by.setdefault(r['arm'], {})[r['id']] = (r['scene'] if s != 'ZEDD' else r['id'], r['e_med'])
            ids = sorted(by['ensemble/U'])
            assert ids == sorted(by['metricanything_pointmap/U'])
            nph += len(ids)
            places = np.array([by['ensemble/U'][i][0] for i in ids])
            up, inv = np.unique(places, return_inverse=True)
            cnt = np.bincount(inv)
            cols = []
            for arm in ('ensemble/U', 'metricanything_pointmap/U'):
                e = np.array([by[arm][i][1] for i in ids])
                cols.append(np.bincount(inv, weights=np.abs(e)) / cnt)
            PM[s] = np.stack(cols, axis=1)
        A = np.mean([PM[s].mean(axis=0) for s in PM], axis=0)
        point = 100 * (1 - A[0] / A[1])
        ends = []
        for sd in range(20):
            rng = np.random.default_rng(5100 + sd)
            Bm = []
            for s in PM:
                P = PM[s].shape[0]
                idx = rng.integers(0, P, size=(1000, P))
                Bm.append(PM[s][idx].mean(axis=1))
            BA = np.mean(Bm, axis=0)
            g = 100 * (1 - BA[:, 0] / BA[:, 1])
            ends.append(np.percentile(g, [2.5, 97.5]))
        ends = np.array(ends)
        out['newphotos_' + rel] = {'n_photos': nph, 'places': {s: PM[s].shape[0] for s in PM},
                                   'sizes': {s: PM[s].mean(axis=0).round(4).tolist() for s in PM},
                                   'point': float(point), 'lo': float(ends[:, 0].mean()), 'hi': float(ends[:, 1].mean()),
                                   'lo_sd': float(ends[:, 0].std(ddof=1)), 'hi_sd': float(ends[:, 1].std(ddof=1))}
        print(rel, json.dumps(out['newphotos_' + rel]))
    with open(HERE + '/extra_out.json', 'w') as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
