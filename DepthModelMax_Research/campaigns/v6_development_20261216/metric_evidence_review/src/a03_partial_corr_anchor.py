"""A03: positive/negative controls for the proposed partial-correlation protocol, on EXISTING session-1 outputs (CPU only, read-only).

For target foundation A = ViT-L (unknown intrinsics, regime U), 581 dev originals (AV2 + SUN RGB-D), the session-1 in-domain V6 head prediction yhat (seedmean MLP(G+P), V604 predictions.npz),
and the oracle log scale y*_A, we form a 'cue' c_B = median_u [ logD_B(u) - logD_A(u) ] from another cached foundation B (same sampled pixels):
  B = FoundationGeo (known partial complement: raw ensemble -9.5 %, learned complement <= 1.5 %),
  B = ViT-B (same lineage as A), B = Depth Pro 2 L (independent lineage; large scale outliers).
We report: partial correlation of c_B with y*_A given yhat (pooled, within-domain, Spearman, cluster bootstrap by scene group), and the cross-validated AbsRel gain of
y = yhat + beta * c_B (beta fitted on group-held-out folds; cue centred on the training-fold mean; a variant with a free intercept is also reported). These numbers anchor the 'partial correlation -> AbsRel' conversion for the pilots; they are in-domain (the head was trained on these domains).
Nothing here uses confirm/final data. No repo code is imported.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[1]
REPO = CAMP.parents[2]
SCR = REPO / 'DepthModelMax_Research' / '.scratch' / 'v6_development_20261216'
OUT = HERE.parent / 'data'


def load_manifest(f):
    return [json.loads(l) for l in (CAMP / 'manifests' / f'cache_{f}.jsonl').read_text().splitlines()]


def load_view(f, vid):
    z = np.load(SCR / 'cache' / f / f'{vid}.npz')
    return z['gt'].astype(np.float64), z['logD_u'].astype(np.float64), z['yx']


def absrel(logD, gt, y):
    ok = np.isfinite(logD) & np.isfinite(gt) & (gt > 0)
    return float(np.mean(np.abs(np.exp(logD[ok] + y) - gt[ok]) / gt[ok]))


def partial_corr(x, y, z):
    Z = np.column_stack([np.ones(len(z)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    A = 'A.vitl'
    man = {m['view_id']: m for m in load_manifest(A) if not m.get('failed') and m['view'] == 'orig' and m['bucket'] == 'dev'}
    pred = np.load(CAMP / 'experiments' / 'V604_scale_A.vitl_U' / 'predictions.npz', allow_pickle=True)
    vid_p = list(pred['view_id'])
    pos = {v: i for i, v in enumerate(vid_p)}
    Bs = ['foundationgeo', 'A.vitb', 'depthpro2-l']
    manB = {b: {m['view_id'] for m in load_manifest(b) if not m.get('failed')} for b in Bs}
    rows = []
    for vid, m in sorted(man.items()):
        if vid not in pos:
            continue
        gtA, lA, yxA = load_view(A, vid)
        row = dict(view_id=vid, domain=('av2' if m['dataset'] == 'av2' else 'sun_' + m['camera_id'].split('/')[1]), dataset=m['dataset'], group=f"{m['dataset']}:{m['group']}",
                   ystar=float(pred['ystar'][pos[vid]]), yhat=float(pred['S_mlp_GP_seedmean'][pos[vid]]), absrel_base=absrel(lA, gtA, 0.0))
        row['_gtA'], row['_lA'] = gtA, lA
        for b in Bs:
            if vid not in manB[b]:
                row['c_' + b] = np.nan
                continue
            gtB, lB, yxB = load_view(b, vid)
            same = np.array_equal(np.nan_to_num(yxA), np.nan_to_num(yxB)) if yxA.shape == yxB.shape else False
            ok = np.isfinite(lA) & np.isfinite(lB)
            row['c_' + b] = float(np.median(lB[ok] - lA[ok])) if (same and ok.sum() > 50) else np.nan
            row['samegrid_' + b] = bool(same)
        rows.append(row)
    D = pd.DataFrame(rows)
    keep = [c for c in D.columns if not c.startswith('_')]
    D[keep].to_csv(OUT / 'a03_cues_per_view.csv', index=False)
    print('n dev views', len(D), {b: int(D['c_' + b].notna().sum()) for b in Bs})

    rng = np.random.default_rng(0)
    res = []
    groups = D.group.values
    ug = np.unique(groups)
    gidx = {g: np.nonzero(groups == g)[0] for g in ug}
    for b in Bs:
        c = D['c_' + b].values
        ok = np.isfinite(c) & np.isfinite(D.ystar.values)
        if b == 'depthpro2-l':
            ok &= np.abs(c) < 3.0     # exclude non-finite-scale failures of DP2 (reported)
        n_excl = int((np.isfinite(D['c_' + b].values) & ~ok).sum())
        y, h = D.ystar.values, D.yhat.values
        for scope, mask in [('pooled', ok)] + [(d, ok & (D.domain.values == d)) for d in sorted(D.domain.unique())]:
            if mask.sum() < 15:
                continue
            xs, ys_, hs = c[mask], y[mask], h[mask]
            pc = partial_corr(xs, ys_, hs)
            # within-domain version for pooled: demean cue, ystar, yhat per domain
            if scope == 'pooled':
                dm = D.domain.values[mask]
                xs2 = xs - pd.Series(xs).groupby(dm).transform('mean').values
                ys2 = ys_ - pd.Series(ys_).groupby(dm).transform('mean').values
                hs2 = hs - pd.Series(hs).groupby(dm).transform('mean').values
                pcw = partial_corr(xs2, ys2, hs2)
            else:
                pcw = np.nan
            rx = xs - np.polyval(np.polyfit(hs, xs, 1), hs)
            ry = ys_ - np.polyval(np.polyfit(hs, ys_, 1), hs)
            sp = float(spearmanr(rx, ry)[0])
            gm = D.group.values[mask]
            ug_m = np.unique(gm)
            gi = {g: np.nonzero(gm == g)[0] for g in ug_m}
            boots = []
            for _ in range(500):
                ii = np.concatenate([gi[g] for g in rng.choice(ug_m, len(ug_m))])
                boots.append(partial_corr(xs[ii], ys_[ii], hs[ii]))
            res.append(dict(cue_from=b, scope=scope, n=int(mask.sum()), n_groups=len(ug_m), n_excluded_nonfinite=n_excl if scope == 'pooled' else np.nan,
                            sd_cue=float(xs.std()), corr_cue_ystar=float(np.corrcoef(xs, ys_)[0, 1]), partial_corr_given_yhat=pc, partial_corr_within_domain=pcw,
                            spearman_partial=sp, pc_ci_lo=float(np.percentile(boots, 2.5)), pc_ci_hi=float(np.percentile(boots, 97.5))))
    R = pd.DataFrame(res)
    R.to_csv(OUT / 'a03_partial_corr_anchor.csv', index=False)

    # cross-validated AbsRel gain from y = yhat + beta*c (beta from group-held-out folds, no intercept), pooled over dev
    cv = []
    folds = np.array_split(rng.permutation(ug), 5)
    for b in Bs:
        c = D['c_' + b].values.copy()
        ok = np.isfinite(c)
        if b == 'depthpro2-l':
            ok &= np.abs(c) < 3.0
        yhat = D.yhat.values.copy()
        ycor = yhat.copy()
        ycor_i = yhat.copy()
        for f in folds:
            te = np.isin(groups, f) & ok
            tr = ~np.isin(groups, f) & ok
            r = D.ystar.values[tr] - yhat[tr]
            cm = c[tr].mean()
            beta = float((r * (c[tr] - cm)).sum() / ((c[tr] - cm) ** 2).sum())
            ycor[te] = yhat[te] + beta * (c[te] - cm)           # cue only: centred on the training mean, no intercept
            b2, a2 = np.polyfit(c[tr], r, 1)
            ycor_i[te] = yhat[te] + a2 + b2 * c[te]              # cue + free intercept (absorbs pooled-domain offset)
        idx = np.nonzero(ok)[0]
        ab_h, ab_c, ab_0 = [], [], []
        for i in idx:
            ab_0.append(D.absrel_base.iloc[i])
            ab_h.append(absrel(rows[i]['_lA'], rows[i]['_gtA'], yhat[i]))
            ab_c.append(absrel(rows[i]['_lA'], rows[i]['_gtA'], ycor[i]))
        ab_i = np.array([absrel(rows[i]['_lA'], rows[i]['_gtA'], ycor_i[i]) for i in idx])
        ab_0, ab_h, ab_c = map(np.array, (ab_0, ab_h, ab_c))
        # scene-group cluster bootstrap of the paired relative change (cue-corrected vs head)
        g_ok = groups[idx]
        ug2 = np.unique(g_ok)
        gi = {g: np.nonzero(g_ok == g)[0] for g in ug2}
        bs = []
        for _ in range(500):
            ii = np.concatenate([gi[g] for g in rng.choice(ug2, len(ug2))])
            bs.append(ab_c[ii].mean() / ab_h[ii].mean() - 1)
        cv.append(dict(cue_from=b, n=len(idx), absrel_foundation=ab_0.mean(), absrel_head=ab_h.mean(), absrel_head_plus_cue=ab_c.mean(),
                       rel_change_vs_head=ab_c.mean() / ab_h.mean() - 1, ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)),
                       rel_change_vs_head_with_intercept=ab_i.mean() / ab_h.mean() - 1))
    C = pd.DataFrame(cv)
    C.to_csv(OUT / 'a03_cv_absrel_gain.csv', index=False)

    # leave-one-domain-out transfer of the cue coefficient: beta (and centring mean) fitted on the other domains' views, applied to the held-out domain.
    # The head's yhat is the in-domain session-1 head here, so this isolates whether the CUE relationship transfers (it does not test the head).
    lod = []
    dom = D.domain.values
    for b in Bs + ['foundationgeo+depthpro2-l']:
        cols = b.split('+')
        Cm = np.column_stack([D['c_' + k].values for k in cols])
        ok = np.all(np.isfinite(Cm), 1) & (np.abs(Cm) < 3.0).all(1)
        for d in sorted(np.unique(dom)):
            te, tr = ok & (dom == d), ok & (dom != d)
            if te.sum() < 15:
                continue
            r = D.ystar.values[tr] - D.yhat.values[tr]
            cm = Cm[tr].mean(0)
            beta = np.linalg.lstsq(Cm[tr] - cm, r, rcond=None)[0]
            yc = D.yhat.values[te] + (Cm[te] - cm) @ beta
            idx = np.nonzero(te)[0]
            ah = np.array([absrel(rows[i]['_lA'], rows[i]['_gtA'], D.yhat.values[i]) for i in idx])
            ac = np.array([absrel(rows[i]['_lA'], rows[i]['_gtA'], yc[j]) for j, i in enumerate(idx)])
            g_te = groups[idx]
            ugt = np.unique(g_te)
            gi = {g: np.nonzero(g_te == g)[0] for g in ugt}
            bs = [ac[ii].mean() / ah[ii].mean() - 1 for ii in (np.concatenate([gi[g] for g in rng.choice(ugt, len(ugt))]) for _ in range(300))]
            lod.append(dict(cue_from=b, held_out_domain=d, n=len(idx), n_groups=len(ugt), beta=';'.join(f'{x:.3f}' for x in beta), absrel_head=ah.mean(), absrel_head_plus_cue=ac.mean(),
                            rel_change_vs_head=ac.mean() / ah.mean() - 1, ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    L = pd.DataFrame(lod)
    L.to_csv(OUT / 'a03_lodo_cue_coefficient.csv', index=False)
    print(L.round(4).to_string(index=False))
    pd.set_option('display.width', 250)
    print(R.round(3).to_string(index=False))
    print(C.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
