"""V6S2-04 root-cause diagnostics for one foundation/regime (no head training): identity decodability of each feature representation, within- vs between-family
relations to the oracle log-scale y*, in-family vs leave-family-out predictability of y* (linear probe), per-family label/geometry statistics (Kinect v2 investigation).
Usage: s2_04_diagnostics.py FOUNDATION regime=U"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def ridge_multi(Xtr, Ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-8] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    K = A @ A.T
    c = np.linalg.solve(K + alpha * np.eye(len(K)), Ytr - ym)
    return B @ (A.T @ c) + ym


def gkfold(groups, k, seed=0):
    ug = np.unique(groups); rng = np.random.default_rng(seed); perm = rng.permutation(len(ug))
    fold = {g: i % k for i, g in zip(range(len(ug)), ug[perm])}
    f = np.array([fold[g] for g in groups])
    return [(np.nonzero(f != i)[0], np.nonzero(f == i)[0]) for i in range(k)]


def main(argc, *argv):
    f = argv[1]
    regime = dict(a.split('=', 1) for a in argv[2:argc]).get('regime', 'U')
    W = World(f, regime)
    co = W.co
    m = W.ok
    idx = np.nonzero(m)[0]
    specs = ['A', 'B', 'C', 'D', 'E', 'F']
    res = {'foundation': f, 'regime': regime, 'n_views': int(m.sum())}
    # ---- 1. identity decodability (group k-fold; ridge one-vs-rest on standardised features)
    def blocks(spec):
        Gx, Px = R.feature_sets(W.G, W.P, spec)
        return np.concatenate([x for x in (Gx, Px) if x is not None], 1)[idx]
    fam, dset = W.fam[idx], W.dset[idx]
    res['identity'] = {}
    for tgt_name, lab in (('family', fam), ('dataset', dset)):
        cls = np.unique(lab); Y = (lab[:, None] == cls[None]).astype(float)
        maj = max((lab == c).mean() for c in cls)
        for spec in specs:
            X = blocks(spec); pred = np.zeros(len(idx), int)
            for tr, te in gkfold(W.gkey[idx], 5):
                pred[te] = np.argmax(ridge_multi(X[tr], Y[tr], X[te], alpha=100.0 if X.shape[1] > 50 else 1.0), 1)
            acc = float(np.mean(cls[pred] == lab)); bal = float(np.mean([np.mean(cls[pred][lab == c] == c) for c in cls]))
            res['identity'][f'{tgt_name}|{spec}'] = {'accuracy': acc, 'balanced_accuracy': bal, 'majority_baseline': float(maj), 'chance_balanced': 1 / len(cls)}
            print(tgt_name, spec, round(acc, 3), round(bal, 3), flush=True)
    # ---- 2. within vs between family relation of each geometry feature with y*
    y = W.ystar[idx]
    G = W.G[idx]
    fam_means_y = {c: y[fam == c].mean() for c in np.unique(fam)}
    res['feature_relations'] = {}
    for j, n in enumerate(R.GEO):
        x = G[:, j]
        if x.std() < 1e-9:
            continue
        xc = x - np.array([x[fam == c].mean() for c in fam]); yc = y - np.array([fam_means_y[c] for c in fam])
        within = float(np.corrcoef(xc, yc)[0, 1]) if xc.std() > 1e-9 else None
        cs = np.unique(fam)
        between = float(np.corrcoef([x[fam == c].mean() for c in cs], [fam_means_y[c] for c in cs])[0, 1]) if len(cs) > 3 else None
        res['feature_relations'][n] = {'pooled_corr': float(np.corrcoef(x, y)[0, 1]), 'within_family_corr': within, 'between_family_corr(n_fam=%d)' % len(cs): between}
    # ---- 3. linear-probe predictability of y*: random-group CV (in-family allowed) vs leave-family-out
    res['probe_r2'] = {}
    for spec in specs:
        X = blocks(spec); alpha = 100.0 if X.shape[1] > 50 else 1.0
        def r2(pred):
            return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        p_in = np.zeros(len(idx))
        for tr, te in gkfold(W.gkey[idx], 5):
            p_in[te] = ridge_multi(X[tr], y[tr, None], X[te], alpha)[:, 0]
        p_lo = np.zeros(len(idx))
        for c in np.unique(fam):
            te = fam == c; tr = ~te
            if tr.sum() > 50:
                p_lo[te] = ridge_multi(X[tr], y[tr, None], X[te], alpha)[:, 0]
        fam_mean_pred = np.array([fam_means_y[c] for c in fam])
        res['probe_r2'][spec] = {'random_group_cv': r2(p_in), 'leave_family_out': r2(p_lo), 'privileged_family_mean(in-sample, reference)': r2(fam_mean_pred),
                                 'lofo_sign_agreement': float(np.mean(np.sign(p_lo) == np.sign(y)))}
        print('probe', spec, res['probe_r2'][spec], flush=True)
    # ---- 4. per-family label / geometry statistics, depth-bin AbsRel (Kinect v2 investigation)
    gt = co.gt.astype(np.float64); p = np.exp(W.logD.astype(np.float64))
    res['family_stats'] = {}
    for c in np.unique(W.fam):
        s = (W.fam == c) & m
        if s.sum() == 0:
            continue
        g_all, p_all = gt[s], p[s]
        bins = {}
        for lo_, hi_ in ((0, 1.5), (1.5, 3), (3, 6), (6, 12), (12, 100)):
            sel = (g_all >= lo_) & (g_all < hi_) & np.isfinite(p_all)
            if sel.sum() > 500:
                r = (p_all[sel] / g_all[sel])
                bins[f'{lo_}-{hi_}m'] = {'n_px': int(sel.sum()), 'median_pred_over_gt': float(np.median(r)), 'absrel_base': float(np.mean(np.abs(r - 1)))}
        n_gt = np.array([sc['n_valid_gt'] for sc, mm in zip(co.scal, s) if mm]); hw = np.array([sc['hw_gt'] for sc, mm in zip(co.scal, s) if mm])
        res['family_stats'][c] = {'n_views': int(s.sum()), 'n_groups': int(len(np.unique(W.gkey[s]))), 'ystar_mean': float(W.ystar[s].mean()), 'ystar_sd': float(W.ystar[s].std()),
                                  'base_absrel': float(W.base[s].mean()), 'oracle_scale_absrel': float(W.oracle[s].mean()), 'gt_median_depth_m': float(np.nanmedian(gt[s])),
                                  'gt_valid_fraction_median': float(np.median(n_gt / (hw[:, 0] * hw[:, 1]))), 'depth_bins': bins,
                                  'geo_mean': {n: float(W.G[s][:, j].mean()) for j, n in enumerate(R.GEO)}}
    out = C.CAMPAIGN / 'session2' / 'experiments' / 'V6S2-04_diagnostics'
    C.save_json(out / f'diagnostics_{f}_{regime}.json', res)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
