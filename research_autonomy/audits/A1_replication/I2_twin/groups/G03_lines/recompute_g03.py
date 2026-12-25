"""A1 blind replication, group G03_lines.

Recomputes Table 3 (size error by number of lines), the pair sentences under it,
the first paragraph of S1 (lines, more), MetricAnything / largest Depth Pro 2 alone,
and the common-origin regression of S1 (second paragraph) from
results/dimed_errors/errors_44runs.npz only.

Readings are fixed in NOTES.md before any comparison with printed values.
Output: raw_values.json next to this file.
"""
import itertools
import json
import os
import re
import sys

import numpy as np

HERE = os.environ['A1_WORK']
ROOT = os.environ['A1_RA']
NPZ = os.path.join(ROOT, 'results', 'dimed_errors', 'errors_44runs.npz')

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
B = 1000
SEEDS = list(range(10))


def load():
    z = np.load(NPZ, allow_pickle=False)
    E = z['E']
    runs = [str(r) for r in z['runs']]
    ds = np.array([str(x) for x in z['ds']])
    pl = np.array([str(x) for x in z['pl']])
    fn = np.array([str(x) for x in z['fn']])
    return E, runs, ds, pl, fn


def place_index(ds, pl, fn, scheme):
    """Return {set: (photo_rows, place_id_per_photo, n_places)}.

    scheme 'stored': labels as stored (every photo of NYUv2, DDAD, iBims-1 its own place).
    scheme 'block' : section 3.1 places: NYUv2 blocks of 8 photo numbers, DDAD blocks
                     of 80 frame numbers; iBims-1 photo = place; others as stored.
    """
    out = {}
    for s in SETS:
        rows = np.where(ds == s)[0]
        if scheme == 'block' and s == 'NYUv2':
            lab = np.array([int(x) // 8 for x in fn[rows]])
        elif scheme == 'block' and s == 'DDAD':
            lab = np.array([int(re.match(r'val/(\d+)/', x).group(1)) // 80 for x in fn[rows]])
        else:
            lab = pl[rows]
        u, inv = np.unique(lab, return_inverse=True)
        out[s] = (rows, inv, len(u))
    return out


class Scorer:
    """Mean |e|: photos equal within place, places equal within set, sets equal."""

    def __init__(self, E, places):
        self.E = E
        self.places = places

    def place_means(self, V):
        """V: photos x ncombo signed errors -> {set: n_places x ncombo of mean |e|}."""
        A = np.abs(V)
        pm = {}
        for s, (rows, inv, n) in self.places.items():
            sums = np.zeros((n, A.shape[1]))
            np.add.at(sums, inv, A[rows])
            cnt = np.bincount(inv, minlength=n).astype(float)
            pm[s] = sums / cnt[:, None]
        return pm

    @staticmethod
    def point(pm, sets=SETS):
        return np.mean([pm[s].mean(0) for s in sets], axis=0)

    def draws(self, seed, B=B):
        """Per-set multinomial count matrices (B x n_places), stratified by set."""
        rng = np.random.default_rng(seed)
        C = {}
        for s in SETS:
            n = self.places[s][2]
            idx = rng.integers(0, n, size=(B, n))
            flat = idx + (np.arange(B) * n)[:, None]
            C[s] = np.bincount(flat.ravel(), minlength=B * n).reshape(B, n).astype(float)
        return C

    @staticmethod
    def boot(pm, C, sets=SETS):
        """B x ncombo size errors under the draws C."""
        return np.mean([C[s] @ pm[s] / pm[s].shape[0] for s in sets], axis=0)


def col(E, runs, name):
    return E[:, runs.index(name)]


def line_errors(E, runs, lines):
    """Per-photo signed e of each line = mean of its members' e."""
    return {k: np.mean([col(E, runs, m) for m in v], axis=0) for k, v in lines.items()}


def subsets_combos(line_e):
    names = list(line_e)
    subs = []
    for k in range(1, len(names) + 1):
        for S in itertools.combinations(names, k):
            subs.append(S)
    V = np.stack([np.mean([line_e[n] for n in S], axis=0) for S in subs], axis=1)
    return names, subs, V


def rows_and_gains(vals, subs, names):
    """vals: (..., n_subsets) size errors. Returns row means per k, gains (ratio of means),
    and alternative gains (mean over choices of per-step gain)."""
    K = len(names)
    idx = {S: i for i, S in enumerate(subs)}
    rows = {}
    for k in range(1, K + 1):
        ii = [i for i, S in enumerate(subs) if len(S) == k]
        rows[k] = vals[..., ii].mean(-1)
    gains = {k: 100 * (1 - rows[k] / rows[k - 1]) for k in range(2, K + 1)}
    alt = {}
    for k in range(2, K + 1):
        g = []
        for S in subs:
            if len(S) != k - 1:
                continue
            for l in names:
                if l in S:
                    continue
                T = tuple(n for n in names if n in S or n == l)
                g.append(100 * (1 - vals[..., idx[T]] / vals[..., idx[S]]))
        alt[k] = np.mean(g, axis=0)
    return rows, gains, alt


def pct(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


def boot_summary(fn_point, fn_boot, scorer, pm, sets=SETS):
    """fn_boot maps a (B x ncombo) matrix to a dict of named B-vectors."""
    per_seed = {}
    for seed in SEEDS:
        C = scorer.draws(1000 + seed)
        bv = Scorer.boot(pm, C, sets)
        res = fn_boot(bv)
        for name, v in res.items():
            lo, hi = pct(v)
            per_seed.setdefault(name, []).append((lo, hi))
    out = {}
    for name, lst in per_seed.items():
        a = np.array(lst)
        out[name] = dict(lo=float(a[:, 0].mean()), hi=float(a[:, 1].mean()),
                         lo_sd=float(a[:, 0].std(ddof=1)), hi_sd=float(a[:, 1].std(ddof=1)),
                         n_seeds=len(SEEDS), B=B)
    return out


def lines_analysis(E, runs, scorer, lines, sets=SETS, with_boot=True, want=None):
    line_e = line_errors(E, runs, lines)
    names, subs, V = subsets_combos(line_e)
    pm = scorer.place_means(V)
    pv = Scorer.point(pm, sets)
    rows, gains, alt = rows_and_gains(pv, subs, names)
    point = {f'row{k}': float(v) for k, v in rows.items()}
    point.update({f'gain{k}': float(v) for k, v in gains.items()})
    point.update({f'altgain{k}': float(v) for k, v in alt.items()})
    res = dict(point=point, n_subsets=len(subs), lines={k: v for k, v in lines.items()})
    if with_boot:
        def fb(bv):
            r, g, a = rows_and_gains(bv, subs, names)
            d = {f'row{k}': v for k, v in r.items()}
            d.update({f'gain{k}': v for k, v in g.items()})
            d.update({f'altgain{k}': v for k, v in a.items()})
            if want:
                d = {k: v for k, v in d.items() if k in want}
            return d
        res['interval'] = boot_summary(None, fb, scorer, pm, sets)
    return res


def pairs_analysis(E, runs, scorer, models, line_of, sets=SETS):
    """Gain of the equal-weight average of two models over the mean of their size errors."""
    pairs = list(itertools.combinations(models, 2))
    cols = [col(E, runs, m) for m in models]
    singles = np.stack(cols, axis=1)
    avgs = np.stack([(col(E, runs, a) + col(E, runs, b)) / 2 for a, b in pairs], axis=1)
    V = np.concatenate([singles, avgs], axis=1)
    pm = scorer.place_means(V)
    nm = len(models)
    same = np.array([line_of[a] == line_of[b] for a, b in pairs])
    ia = np.array([models.index(a) for a, _ in pairs])
    ib = np.array([models.index(b) for _, b in pairs])

    def stats(v):
        Ms = v[..., :nm]
        Mp = v[..., nm:]
        mean_members = (Ms[..., ia] + Ms[..., ib]) / 2
        out = {}
        for tag, mask in (('same', same), ('diff', ~same)):
            pooled = 100 * (1 - Mp[..., mask].mean(-1) / mean_members[..., mask].mean(-1))
            perpair = (100 * (1 - Mp[..., mask] / mean_members[..., mask])).mean(-1)
            out[f'{tag}_pooled'] = pooled
            out[f'{tag}_perpair'] = perpair
        return out

    pv = Scorer.point(pm, sets)
    point = {k: float(v) for k, v in stats(pv).items()}
    inter = boot_summary(None, lambda bv: stats(bv), scorer, pm, sets)
    return dict(point=point, interval=inter, n_same=int(same.sum()), n_diff=int((~same).sum()),
                same_pairs=[p for p, s in zip(pairs, same) if s])


# ---------------------------------------------------------------- common origin (S1, 2nd paragraph)

def pair_table(E, runs, models, scorer_by_set_places, sets=SETS):
    """Per pair: gain vs better member per set (averaged over sets, %), within-set Pearson
    correlation of photo e (averaged over sets), members' overall size errors."""
    pairs = list(itertools.combinations(models, 2))
    singles = np.stack([col(E, runs, m) for m in models], axis=1)
    avgs = np.stack([(col(E, runs, a) + col(E, runs, b)) / 2 for a, b in pairs], axis=1)
    V = np.concatenate([singles, avgs], axis=1)
    pm = scorer_by_set_places.place_means(V)
    nm = len(models)
    per_set_M = np.stack([pm[s].mean(0) for s in sets], axis=0)  # sets x combos
    Ms = per_set_M[:, :nm]
    Mp = per_set_M[:, nm:]
    ia = np.array([models.index(a) for a, _ in pairs])
    ib = np.array([models.index(b) for _, b in pairs])
    better = np.minimum(Ms[:, ia], Ms[:, ib])
    gain = (100 * (1 - Mp / better)).mean(0)
    overall = Ms.mean(0)
    ea, eb = overall[ia], overall[ib]
    e_lo, e_hi = np.minimum(ea, eb), np.maximum(ea, eb)
    ratio = e_hi / e_lo
    rows_by_set = {s: scorer_by_set_places.places[s][0] for s in sets}
    corr = np.zeros(len(pairs))
    for s in sets:
        r = rows_by_set[s]
        c = np.corrcoef(singles[r].T)
        corr += c[ia, ib]
    corr /= len(sets)
    return pairs, ia, ib, gain, corr, e_lo, e_hi, ratio


def wls_coef(X, y, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def origin_regression(models, fam, pairs, ia, ib, gain, corr, e_lo, e_hi, ratio, form='full'):
    lab = np.array([1.0 if fam[a] == fam[b] else 0.0 for a, b in pairs])
    one = np.ones(len(pairs))
    if form == 'full':
        X = np.stack([one, ratio, e_lo, e_hi, corr, lab], axis=1)
    else:
        X = np.stack([one, corr, lab], axis=1)

    def coef_sd(w):
        if w.sum() <= 0:
            return np.nan
        m = (w * lab).sum() / w.sum()
        sd = np.sqrt((w * (lab - m) ** 2).sum() / w.sum())
        if sd == 0:
            return np.nan
        # need enough distinct pairs to identify the model
        if (w > 0).sum() <= X.shape[1]:
            return np.nan
        beta = wls_coef(X, gain, w)
        return beta[-1] * sd

    point = coef_sd(np.ones(len(pairs)))
    nm = len(models)
    per_seed = []
    n_bad = 0
    for seed in SEEDS:
        rng = np.random.default_rng(5000 + seed)
        vals = []
        for _ in range(B):
            cnt = np.bincount(rng.integers(0, nm, nm), minlength=nm).astype(float)
            w = cnt[ia] * cnt[ib]
            v = coef_sd(w)
            if np.isnan(v):
                n_bad += 1
                continue
            vals.append(v)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        per_seed.append((lo, hi))
    a = np.array(per_seed)
    return dict(point=float(point), lo=float(a[:, 0].mean()), hi=float(a[:, 1].mean()),
                lo_sd=float(a[:, 0].std(ddof=1)), hi_sd=float(a[:, 1].std(ddof=1)),
                n_seeds=len(SEEDS), B=B, n_degenerate_draws=int(n_bad),
                n_pairs=len(pairs), n_same_label=int(lab.sum()))


def main(argc: int, *argv: str) -> int:
    E, runs, ds, pl, fn = load()
    out = {'npz': NPZ, 'runs': runs}

    P_stored = place_index(ds, pl, fn, 'stored')
    P_block = place_index(ds, pl, fn, 'block')
    out['place_counts'] = {'stored': {s: P_stored[s][2] for s in SETS},
                           'block': {s: P_block[s][2] for s in SETS},
                           'photos': {s: int(len(P_stored[s][0])) for s in SETS}}
    S_st = Scorer(E, P_stored)
    S_bl = Scorer(E, P_block)

    # ---------------- Table 3 (unknown camera), primary members
    T3 = {'MoGe': ['moge2', 'moge3', 'metricanything_pointmap'],
          'Uni': ['unidepth_v2', 'unik3d'],
          'FG': ['foundationgeo'],
          'DP': ['depth_pro', 'depthpro2']}
    out['T3'] = lines_analysis(E, runs, S_st, T3)
    out['T3_alt_blockplaces'] = lines_analysis(E, runs, S_bl, T3, with_boot=False)
    T3g = dict(T3)
    T3g['MoGe'] = ['moge2', 'moge3_vitg', 'metricanything_pointmap']
    out['T3_alt_moge3vitg'] = lines_analysis(E, runs, S_st, T3g, with_boot=False)

    # ---------------- singles counted as in Table 3
    singles = ['metricanything_pointmap', 'depthpro2_h', 'moge2']
    V = np.stack([col(E, runs, m) for m in singles], axis=1)
    pv = Scorer.point(S_st.place_means(V))
    pvb = Scorer.point(S_bl.place_means(V))
    out['singles'] = {m: {'stored': float(a), 'block': float(b)} for m, a, b in zip(singles, pv, pvb)}

    # ---------------- pairs under Table 3 (8 models, Table 3 lines)
    models8 = ['moge2', 'moge3', 'metricanything_pointmap', 'unidepth_v2', 'unik3d',
               'foundationgeo', 'depth_pro', 'depthpro2']
    line_of = {m: k for k, v in T3.items() for m in v}
    out['pairs'] = pairs_analysis(E, runs, S_st, models8, line_of)

    # ---------------- S1 first count: FoundationGeo in the MoGe line (unknown camera)
    FC = {'MoGe': ['moge2', 'moge3', 'metricanything_pointmap', 'foundationgeo'],
          'Uni': ['unidepth_v2', 'unik3d'],
          'DP': ['depth_pro', 'depthpro2']}
    out['S1_first'] = lines_analysis(E, runs, S_st, FC, want={'gain2', 'gain3', 'altgain2', 'altgain3'})
    out['S1_first_alt_blockplaces'] = lines_analysis(E, runs, S_bl, FC, with_boot=False)

    # ---------------- S1 true camera, seven lines
    K7 = {'MoGe': ['moge2_withK', 'moge3_withK', 'metricanything_pointmap_withK', 'metricanything_depthmap'],
          'Uni': ['unidepth_v2_withK', 'unik3d_withK'],
          'FG': ['foundationgeo_withK'],
          'DP': ['depth_pro_withK', 'depthpro2_withK'],
          'M3D': ['metric3d_v2_vitg_withK'],  # draft 11 (0c1aa34, D189) names this size; A1's first reading was metric3d_v2
          'DA3': ['da3_metric_withK'],
          'VLM': ['depthvlm_withK']}
    variants = {'all7': SETS,
                'noHAMMER': [s for s in SETS if s != 'HAMMER'],
                'noDIODE': [s for s in SETS if s != 'DIODE'],
                'noDIODE_noHAMMER': [s for s in SETS if s not in ('DIODE', 'HAMMER')]}
    out['S1_K7'] = {}
    for vn, sets in variants.items():
        out['S1_K7'][vn] = lines_analysis(E, runs, S_st, K7, sets=sets, want={'gain7', 'altgain7'})
        out['S1_K7'][vn + '_alt_blockplaces'] = lines_analysis(E, runs, S_bl, K7, sets=sets, with_boot=False)
    K7g = dict(K7)
    K7g['M3D'] = ['metric3d_v2']  # alternative: the base-size run, A1's first reading
    out['S1_K7_alt_m3dvitg'] = {vn: lines_analysis(E, runs, S_st, K7g, sets=sets, with_boot=False)
                                for vn, sets in variants.items()}

    # ---------------- common origin regression (S1, second paragraph)
    ckpts = [r for r in runs if not r.endswith('_withK')
             and r not in ('metric3d_v2', 'metricanything_depthmap')]
    out['origin_checkpoints'] = ckpts

    def fam_of(r, scen):
        if r.startswith('moge2') or r.startswith('moge3') or r == 'metricanything_pointmap':
            return 'MoGe'
        if r == 'foundationgeo':
            return 'FG' if scen == 1 else 'MoGe'
        if r.startswith('unidepth_v2'):
            return 'Uni' if scen == 3 else 'UniDepthV2'
        if r.startswith('unik3d'):
            return 'Uni' if scen == 3 else 'UniK3D'
        if r.startswith('depth_pro') or r.startswith('depthpro2'):
            return 'DP'
        raise KeyError(r)

    out['origin'] = {}
    for tag, scorer in (('blockplaces', S_bl), ('storedplaces', S_st)):
        tab = pair_table(E, runs, ckpts, scorer)
        for scen in (1, 2, 3):
            fam = {r: fam_of(r, scen) for r in ckpts}
            for form in ('full', 'corr_only'):
                key = f'{tag}_scen{scen}_{form}'
                out['origin'][key] = origin_regression(ckpts, fam, *tab, form=form)
                out['origin'][key]['families'] = fam
    # photos equal within set (R2 protocol header) as one more alternative
    P_photo = {s: (np.where(ds == s)[0], np.arange((ds == s).sum()), int((ds == s).sum())) for s in SETS}
    S_ph = Scorer(E, P_photo)
    tab = pair_table(E, runs, ckpts, S_ph)
    for scen in (1, 2, 3):
        fam = {r: fam_of(r, scen) for r in ckpts}
        out['origin'][f'photoequal_scen{scen}_full'] = origin_regression(ckpts, fam, *tab, form='full')

    with open(os.path.join(HERE, 'raw_values.json'), 'w') as f:
        json.dump(out, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('written', os.path.join(HERE, 'raw_values.json'))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
