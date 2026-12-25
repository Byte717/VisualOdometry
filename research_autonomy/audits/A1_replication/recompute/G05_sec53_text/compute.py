"""G05 blind recomputation: Table 4 setting and the text of section 5.3.
CPU only. Writes compute_out.json next to this file."""
import sys
import json
import numpy as np

sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G05_sec53_text')
import lib  # noqa: E402

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G05_sec53_text/compute_out.json'
SEEDS = list(range(10))
B = 1000
TAGS = {}


def tag(name):
    if name not in TAGS:
        TAGS[name] = len(TAGS) + 1
    return TAGS[name]


def interval(a, b, key_fn, name, exact_ok=True, nan_policy='drop'):
    """95% interval of key_fn(stats) by redrawing places.
    Exact (all n^n draws) if n <= 10, else 10 seeds x B random draws."""
    n = len(a)
    if exact_ok and n <= lib.EXACT_MAX:
        W, mult = lib.compositions(n)
        st = lib.stats(a, b, W)
        v = key_fn(st)
        res, N, n_nan = lib.exact_percentiles(v, mult)
        return dict(exact=True, lo=res[2.5]['linear'], hi=res[97.5]['linear'],
                    lo_alts=res[2.5], hi_alts=res[97.5], n_draws=N + n_nan, n_nan=n_nan)
    los, his, nans = [], [], []
    for s in SEEDS:
        rng = np.random.default_rng([s, tag(name)])
        W = lib.boot_weights(n, B, rng)
        st = lib.stats(a, b, W)
        v = key_fn(st)
        nans.append(int(np.isnan(v).sum()))
        los.append(np.nanpercentile(v, 2.5))
        his.append(np.nanpercentile(v, 97.5))
    return dict(exact=False, lo=float(np.mean(los)), hi=float(np.mean(his)),
                lo_sd=float(np.std(los, ddof=1)), hi_sd=float(np.std(his, ddof=1)),
                n_seeds=len(SEEDS), B=B, n_nan_per_seed=nans,
                lo_per_seed=[float(x) for x in los], hi_per_seed=[float(x) for x in his])


def share_dagger(a, b, name):
    """Share of place redraws with mean(a'b') <= min(mean(a'^2), mean(b'^2))."""
    n = len(a)

    def flags(st):
        f = st['cov'] <= st['smax2']
        fpos = (st['cov'] > 0) & f
        return f, fpos, st['degenerate']

    if n <= lib.EXACT_MAX:
        W, mult = lib.compositions(n)
        st = lib.stats(a, b, W)
        f, fpos, deg = flags(st)
        sh_drop, N1 = lib.exact_share(f, mult, deg)
        sh_incl, N2 = lib.exact_share(f | deg, mult, None)
        sh_pos, _ = lib.exact_share(fpos, mult, deg)
        return dict(exact=True, primary=sh_drop, incl_degenerate=sh_incl, positive_only=sh_pos,
                    n_draws=N2, n_degenerate=N2 - N1)
    p, pi, pp = [], [], []
    for s in SEEDS:
        rng = np.random.default_rng([s, tag('share_' + name)])
        W = lib.boot_weights(n, B, rng)
        st = lib.stats(a, b, W)
        f, fpos, deg = flags(st)
        p.append(f[~deg].mean())
        pi.append((f | deg).mean())
        pp.append(fpos[~deg].mean())
    return dict(exact=False, primary=float(np.mean(p)), primary_sd=float(np.std(p, ddof=1)),
                incl_degenerate=float(np.mean(pi)), positive_only=float(np.mean(pp)),
                n_seeds=len(SEEDS), B=B)


def per_set(tab, label, with_extras=True):
    out = {}
    for d, (places, P) in tab.items():
        a, b = lib.lines(P)
        st = lib.stats(a, b, lib.full_weights(len(a)))
        g = {k: float(v[0]) for k, v in st.items() if k != 'degenerate'}
        r = dict(n_places=len(a), c=g['c'], c_place=g['cp'],
                 mean_a=float(a.mean()), mean_b=float(b.mean()))
        r['c_int'] = interval(a, b, lambda s: s['c'], label + '_c_' + d)
        r['cp_int'] = interval(a, b, lambda s: s['cp'], label + '_cp_' + d)
        if with_extras:
            cov = g['cov']
            r['truth_scatter'] = float(np.sqrt(cov)) if cov > 0 else float('nan')
            r['s_max'] = float(np.sqrt(g['smax2']))
            r['part_smax'] = g['part']
            r['dagger'] = bool(cov > g['smax2'])
            r['rmse_a'] = float(np.sqrt(g['msa']))
            r['rmse_b'] = float(np.sqrt(g['msb']))
            r['rmse_avg'] = float(np.sqrt(g['msm']))
            R = np.sqrt((g['msa'] + g['msb']) / 2)
            r['cut_vs_pooled_pct'] = float(100 * (1 - np.sqrt(g['msm']) / R))
            r['cut_from_c_pct'] = float(100 * (1 - np.sqrt((1 + g['c']) / 2)))
            better = 'a' if g['msa'] <= g['msb'] else 'b'
            r['better_line'] = 'MoGe' if better == 'a' else 'Uni'
            msk = 'msa' if better == 'a' else 'msb'
            r['vs_better_pct'] = float(100 * (1 - np.sqrt(g['msm'] / g[msk])))
            r['vs_better_int'] = interval(a, b, lambda s, k=msk: 100 * (1 - np.sqrt(s['msm'] / s[k])),
                                          label + '_vb_' + d)
            r['vs_better_rechosen_int'] = interval(
                a, b, lambda s: 100 * (1 - np.sqrt(s['msm'] / np.minimum(s['msa'], s['msb']))),
                label + '_vbr_' + d)
            r['ts_int'] = interval(a, b, lambda s: np.where(s['cov'] > 0, np.sqrt(np.abs(s['cov'])), np.nan),
                                   label + '_ts_' + d)
            r['ts_int_zero'] = interval(a, b, lambda s: np.sqrt(np.maximum(s['cov'], 0)),
                                        label + '_tsz_' + d)
            if r['dagger']:
                r['share_dagger_holds_not'] = share_dagger(a, b, label + d)
        out[d] = r
    return out


def pooled(tab, label):
    """RMSE over places, sets equal, of avg, MoGe and Uni lines; lead of avg over MoGe."""
    sets = lib.TEN
    ms = {k: [] for k in ('msa', 'msb', 'msm')}
    ab = {}
    for d in sets:
        places, P = tab[d]
        a, b = lib.lines(P)
        ab[d] = (a, b)
        st = lib.stats(a, b, lib.full_weights(len(a)))
        for k in ms:
            ms[k].append(float(st[k][0]))
    ms = {k: np.array(v) for k, v in ms.items()}
    res = dict(
        rmse_root_of_mean=dict(avg=float(np.sqrt(ms['msm'].mean())), a=float(np.sqrt(ms['msa'].mean())),
                               b=float(np.sqrt(ms['msb'].mean()))),
        rmse_mean_of_roots=dict(avg=float(np.sqrt(ms['msm']).mean()), a=float(np.sqrt(ms['msa']).mean()),
                                b=float(np.sqrt(ms['msb']).mean())))
    res['lead_root_of_mean'] = 100 * (1 - res['rmse_root_of_mean']['avg'] / res['rmse_root_of_mean']['a'])
    res['lead_mean_of_roots'] = 100 * (1 - res['rmse_mean_of_roots']['avg'] / res['rmse_mean_of_roots']['a'])
    res['lead_mean_of_set_leads'] = float(np.mean(100 * (1 - np.sqrt(ms['msm'] / ms['msa']))))
    # stratified bootstrap: places redrawn within each set, sets fixed, random draws for all sets
    L1, L2, L3 = {'lo': [], 'hi': []}, {'lo': [], 'hi': []}, {'lo': [], 'hi': []}
    for s in lib.np.arange(len(SEEDS)):
        acc = {k: np.zeros((B, len(sets))) for k in ('msa', 'msb', 'msm')}
        for j, d in enumerate(sets):
            a, b = ab[d]
            rng = np.random.default_rng([int(s), tag(label + '_pool'), j])
            W = lib.boot_weights(len(a), B, rng)
            st = lib.stats(a, b, W)
            for k in acc:
                acc[k][:, j] = st[k]
        l1 = 100 * (1 - np.sqrt(acc['msm'].mean(1)) / np.sqrt(acc['msa'].mean(1)))
        l2 = 100 * (1 - np.sqrt(acc['msm']).mean(1) / np.sqrt(acc['msa']).mean(1))
        l3 = (100 * (1 - np.sqrt(acc['msm'] / acc['msa']))).mean(1)
        for L, v in ((L1, l1), (L2, l2), (L3, l3)):
            L['lo'].append(np.percentile(v, 2.5))
            L['hi'].append(np.percentile(v, 97.5))

    def summ(L):
        return dict(lo=float(np.mean(L['lo'])), hi=float(np.mean(L['hi'])),
                    lo_sd=float(np.std(L['lo'], ddof=1)), hi_sd=float(np.std(L['hi'], ddof=1)),
                    n_seeds=len(SEEDS), B=B)
    res['lead_root_of_mean_int'] = summ(L1)
    res['lead_mean_of_roots_int'] = summ(L2)
    res['lead_mean_of_set_leads_int'] = summ(L3)
    return res


def loo(tab, d, drop, label):
    places, P = tab[d]
    a, b = lib.lines(P, drop=drop)
    st = lib.stats(a, b, lib.full_weights(len(a)))
    return dict(drop=drop, n_places=len(a), c=float(st['c'][0]), c_place=float(st['cp'][0]),
                c_int=interval(a, b, lambda s: s['c'], label + '_loo_c_' + d + drop),
                cp_int=interval(a, b, lambda s: s['cp'], label + '_loo_cp_' + d + drop))


def main(argc, *argv):
    out = {}
    U = lib.load_published(False)
    U.update(lib.load_own('U', 'rellis'))
    out['place_counts_table4'] = {d: len(U[d][0]) for d in lib.TEN}
    out['table4_U'] = per_set(U, 'U')
    out['pooled_U'] = pooled(U, 'U')
    # leave one model out
    out['loo'] = {}
    for drop in lib.MODELS:
        out['loo']['RELLIS-3D_' + drop] = loo(U, 'RELLIS-3D', drop, 'U')
    out['loo']['DDAD_unidepth_v2'] = loo(U, 'DDAD', 'unidepth_v2', 'U')
    # true camera
    K = lib.load_published(True)
    K.update(lib.load_own('K', 'rellis'))
    out['table4_K'] = per_set(K, 'K', with_extras=False)
    # whole photos (X22, frame W, camera unknown); DIODE not rerun
    Wt = lib.load_whole('U', 'W')
    out['place_counts_whole'] = {d: len(Wt[d][0]) for d in Wt}
    out['whole_U'] = per_set(Wt, 'W', with_extras=False)
    # sensitivity: RELLIS-3D records without motion compensation
    Unc = lib.load_own('U', 'rellis_nocomp')
    out['rellis_nocomp_U'] = per_set({'RELLIS-3D': Unc['RELLIS-3D']}, 'Unc', with_extras=False)
    json.dump(out, open(OUT, 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
