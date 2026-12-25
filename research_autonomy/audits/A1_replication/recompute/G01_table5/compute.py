"""A1 blind replication, group G01_table5 (Table 5 of paper draft 10 and its notes).

Reads only results/dimed_errors/errors_44runs.npz (per-photo e of 44 published runs).
Readings (fixed before any comparison with printed values) are in NOTES.md.
Writes raw_results.json next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))  # research_autonomy
NPZ = os.path.join(ROOT, 'results', 'dimed_errors', 'errors_44runs.npz')

SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
SETS6 = [s for s in SETS7 if s != 'DIODE']
C0407 = 0.0407
B = 1000
SEEDS = list(range(101, 111))  # 10 independent seeds

# Table 5 rows (run name in the npz; reading of the names in NOTES.md)
TABLE5 = {
    'Depth Pro 2, largest': 'depthpro2_h',
    'MetricAnything': 'metricanything_pointmap',
    'UniK3D-L': 'unik3d',
    'FoundationGeo-1.1': 'foundationgeo',
    'Depth Pro 2 L': 'depthpro2',
    'UniDepthV2-L': 'unidepth_v2',
}
REF = 'moge2'
SMALL_SUFFIX = ('_s', '_b', '_vits', '_vitb')


def place_ids(ds, pl, fn):
    """Places as the paper defines them (section 3.1)."""
    out = []
    for d, p, f in zip(ds, pl, fn):
        if d == 'NYUv2':
            out.append('nyu_blk%d' % (int(f) // 8))           # blocks of 8 photo numbers
        elif d == 'DDAD':
            out.append('ddad_blk%d' % (int(f.split('/')[1]) // 80))  # blocks of 80 frame numbers
        else:
            out.append(p)                                       # scans / scenes / drives / iBims photo
    return np.array(out)


class Data:
    def __init__(self):
        z = np.load(NPZ, allow_pickle=False)
        self.E = z['E']
        self.runs = [str(r) for r in z['runs']]
        self.ds = z['ds']
        self.pl_stored = z['pl']
        self.fn = z['fn']
        self.place = place_ids(self.ds, self.pl_stored, self.fn)
        self.idx = {}      # set -> photo indices
        self.pidx = {}     # set -> place index (0..P-1) per photo of the set
        self.P = {}        # set -> number of places
        self.npp = {}      # set -> photos per place
        for s in SETS7:
            ii = np.where(self.ds == s)[0]
            labs, inv = np.unique(self.place[ii], return_inverse=True)
            self.idx[s] = ii
            self.pidx[s] = inv
            self.P[s] = len(labs)
            self.npp[s] = np.bincount(inv, minlength=len(labs)).astype(float)

    def e(self, run):
        return self.E[:, self.runs.index(run)]

    def place_means(self, v):
        """v: per-photo values (all photos). -> dict set -> per-place mean."""
        return {s: np.bincount(self.pidx[s], weights=v[self.idx[s]], minlength=self.P[s]) / self.npp[s]
                for s in SETS7}


def E_point(pm, sets):
    return float(np.mean([pm[s].mean() for s in sets]))


def wmedian(x, w):
    """Minimiser of sum w|x - m| (weighted median); midpoint if the minimum is flat."""
    o = np.argsort(x, kind='mergesort')
    xs, ws = x[o], w[o]
    cw = np.cumsum(ws)
    half = cw[-1] / 2.0
    j = int(np.searchsorted(cw, half))
    if abs(cw[j] - half) <= 1e-12 * cw[-1] and j + 1 < len(xs):
        return 0.5 * (xs[j] + xs[j + 1])
    return float(xs[j])


def fit_weights(D, sets):
    """Weights per photo for the paper's averaging over `sets`: photos equal in place, places in set, sets equal."""
    w = np.zeros(len(D.ds))
    for s in sets:
        ii = D.idx[s]
        w[ii] = 1.0 / (len(sets) * D.P[s] * D.npp[s][D.pidx[s]])
    return w


def own_constants(D, run, sets, kind='median'):
    """For each held-out set s in `sets`: constant fitted on the other sets of `sets`."""
    e = D.e(run)
    out = {}
    for s in sets:
        fit = [t for t in sets if t != s]
        w = fit_weights(D, fit)
        m = w > 0
        if kind == 'median':
            out[s] = -wmedian(e[m], w[m])        # minimises weighted mean |e + k| on the fit sets
        else:
            out[s] = -float(np.sum(w[m] * e[m]) / np.sum(w[m]))  # cancels the weighted mean of e
    return out


def with_own(D, run, consts):
    e = D.e(run).copy()
    for s, k in consts.items():
        e[D.idx[s]] += k
    return e


def draws(D, seed):
    """Stratified redraw of whole places within each set: counts (B x P_s)."""
    rng = np.random.default_rng(seed)
    return {s: rng.multinomial(D.P[s], np.full(D.P[s], 1.0 / D.P[s]), size=B).astype(float) for s in SETS7}


def E_boot(pm, C, sets, D):
    return np.mean([C[s] @ pm[s] / D.P[s] for s in sets], axis=0)


def gain(Em, Er):
    return 100.0 * (1.0 - Em / Er)


def summarise(point, per_seed):
    a = np.array(per_seed)  # seeds x 2
    return {'point': point, 'lo': float(a[:, 0].mean()), 'hi': float(a[:, 1].mean()),
            'lo_sd': float(a[:, 0].std(ddof=1)), 'hi_sd': float(a[:, 1].std(ddof=1)),
            'n_seeds': len(a), 'B': B, 'per_seed': a.tolist()}


def main(argc: int, *argv: str) -> int:
    D = Data()
    res = {'place_counts': {s: D.P[s] for s in SETS7},
           'stored_label_counts': {s: int(len(np.unique(D.pl_stored[D.idx[s]]))) for s in SETS7},
           'photos': {s: int(len(D.idx[s])) for s in SETS7}}

    # ---- runs compared: unknown-camera runs with a true-camera twin, MoGe-2 left out
    unk = [r for r in D.runs if not r.endswith('_withK')]
    paired = [r for r in unk if r + '_withK' in D.runs]
    compared = [r for r in paired if r != REF]
    small = [r for r in compared if r.endswith(SMALL_SUFFIX)]
    t5 = list(TABLE5.values())
    large_left = [r for r in compared if r not in t5 and r not in small]
    res['runs'] = {'all': D.runs, 'unknown_only': [r for r in unk if r not in paired],
                   'withK_only': [r for r in D.runs if r.endswith('_withK') and r[:-6] not in unk],
                   'compared': compared, 'table5': t5, 'small': small, 'large_left': large_left}

    # ---- per-photo |e| variants and their place means
    pm = {}
    for r in compared + [REF]:
        pm[(r, 'u')] = D.place_means(np.abs(D.e(r)))
        pm[(r, 'k')] = D.place_means(np.abs(D.e(r + '_withK')))
    pm[(REF, 'u+c')] = D.place_means(np.abs(D.e(REF) + C0407))
    pm[(REF, 'k+c')] = D.place_means(np.abs(D.e(REF + '_withK') + C0407))

    own_runs = t5 + large_left + [REF]
    consts = {}
    for kind in ('median', 'mean'):
        for tag, sets in (('7', SETS7), ('6', SETS6)):
            for r in own_runs:
                k = own_constants(D, r, sets, kind)
                consts[(r, kind, tag)] = k
                pm[(r, 'own_%s_%s' % (kind, tag))] = D.place_means(np.abs(with_own(D, r, k)))
    res['own_constants'] = {'%s|%s|%s' % key: v for key, v in consts.items()}

    res['E'] = {'moge2_unknown_7': E_point(pm[(REF, 'u')], SETS7),
                'moge2_unknown_6': E_point(pm[(REF, 'u')], SETS6),
                'moge2_withK_7': E_point(pm[(REF, 'k')], SETS7),
                'moge2_unknown_7_photos_equal_in_set': float(np.mean([np.abs(D.e(REF))[D.idx[s]].mean() for s in SETS7]))}

    # ---- comparisons: name -> (model key, ref key, sets)
    comps = {}
    comps['const|c1|7'] = ((REF, 'u+c'), (REF, 'u'), SETS7)
    comps['const|c1|6'] = ((REF, 'u+c'), (REF, 'u'), SETS6)
    comps['const|c4|7'] = ((REF, 'k+c'), (REF, 'k'), SETS7)
    comps['const|c4|6'] = ((REF, 'k+c'), (REF, 'k'), SETS6)
    for kind in ('median', 'mean'):
        comps['constLOO_%s|7' % kind] = ((REF, 'own_%s_7' % kind), (REF, 'u'), SETS7)
        comps['constLOO_%s|6' % kind] = ((REF, 'own_%s_6' % kind), (REF, 'u'), SETS6)
    for r in compared:
        for tag, sets in (('7', SETS7), ('6', SETS6)):
            comps['%s|c1|%s' % (r, tag)] = ((r, 'u'), (REF, 'u'), sets)
            comps['%s|c2|%s' % (r, tag)] = ((r, 'u'), (REF, 'u+c'), sets)
            comps['%s|c4|%s' % (r, tag)] = ((r, 'k'), (REF, 'k'), sets)
            if r in own_runs:
                for kind in ('median', 'mean'):
                    comps['%s|c3_%s|%s' % (r, kind, tag)] = ((r, 'own_%s_%s' % (kind, tag)),
                                                            (REF, 'own_%s_%s' % (kind, tag)), sets)

    points = {n: gain(E_point(pm[m], s), E_point(pm[rf], s)) for n, (m, rf, s) in comps.items()}
    per_seed = {n: [] for n in comps}
    for seed in SEEDS:
        C = draws(D, seed)
        Eb = {}
        for n, (m, rf, s) in comps.items():
            for key in (m, rf):
                kk = (key, tuple(s))
                if kk not in Eb:
                    Eb[kk] = E_boot(pm[key], C, s, D)
            g = gain(Eb[(m, tuple(s))], Eb[(rf, tuple(s))])
            per_seed[n].append(np.percentile(g, [2.5, 97.5]).tolist())
        print('seed', seed, 'done', flush=True)
    res['comparisons'] = {n: summarise(points[n], per_seed[n]) for n in comps}

    # ---- alternative: own constants refitted inside every draw (weighted median, same weights)
    res['refit'] = refit_alternative(D, own_runs)

    with open(os.path.join(HERE, 'raw_results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return 0


def refit_alternative(D, own_runs):
    """Column 3 with each constant fitted again on the redrawn places of the fit sets in every draw."""
    out = {}
    abs_pm = {}
    for tag, sets in (('7', SETS7), ('6', SETS6)):
        per_seed = {r: [] for r in own_runs if r != REF}
        for seed in SEEDS:
            C = draws(D, seed)
            Ebs = {}
            for r in own_runs:
                e = D.e(r)
                Eset = []
                for s in sets:
                    fit = [t for t in sets if t != s]
                    ii = np.concatenate([D.idx[t] for t in fit])
                    base = fit_weights(D, fit)[ii]
                    # draw weight of each photo = number of times its place was drawn
                    cnt = np.concatenate([C[t][:, D.pidx[t]] for t in fit], axis=1)  # B x N_fit
                    o = np.argsort(e[ii], kind='mergesort')
                    xs = e[ii][o]
                    W = cnt[:, o] * base[o][None, :]
                    cw = np.cumsum(W, axis=1)
                    half = cw[:, -1:] / 2.0
                    j = (cw < half).sum(axis=1)
                    k = -xs[np.minimum(j, len(xs) - 1)]  # B constants
                    es = e[D.idx[s]]
                    A = np.abs(es[None, :] + k[:, None])  # B x N_s
                    M = np.zeros((len(es), D.P[s]))
                    M[np.arange(len(es)), D.pidx[s]] = 1.0 / D.npp[s][D.pidx[s]]
                    pmb = A @ M  # B x P_s place means
                    Eset.append((C[s] * pmb).sum(axis=1) / D.P[s])
                Ebs[r] = np.mean(Eset, axis=0)
            for r in per_seed:
                g = gain(Ebs[r], Ebs[REF])
                per_seed[r].append(np.percentile(g, [2.5, 97.5]).tolist())
            print('refit', tag, 'seed', seed, flush=True)
        for r, v in per_seed.items():
            a = np.array(v)
            out['%s|%s' % (r, tag)] = {'lo': float(a[:, 0].mean()), 'hi': float(a[:, 1].mean()),
                                       'lo_sd': float(a[:, 0].std(ddof=1)), 'hi_sd': float(a[:, 1].std(ddof=1))}
    return out


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
