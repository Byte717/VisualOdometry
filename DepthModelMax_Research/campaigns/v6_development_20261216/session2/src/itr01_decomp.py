"""ITR-01: decompose held-out LOFO failure into intercept (offset), amplitude and image-level terms, from saved LOFO per-view predictions.
Usage: itr01_decomp.py DIR FOUNDATION regime spec strategy [tag]. r = y_hat - y*, MSE_head = mean r^2 = (mean r)^2 + var r ; MSE_identity = mean y*^2 = (mean y*)^2 + var y*.
Excess = MSE_head - MSE_identity; offset part = (mean r)^2 - (mean y*)^2; image part = var r - var y*. ORACLE diagnostics (never deployable): AbsRel with the unit's own intercept removed,
and with intercept+slope from within-unit regression y* ~ a + b y_hat. Group-cluster bootstrap CIs (500)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def stats(y, ys):
    r = y - ys
    return {'mse_head': float(np.mean(r ** 2)), 'mse_id': float(np.mean(ys ** 2)), 'off_head': float(r.mean() ** 2), 'off_id': float(ys.mean() ** 2), 'var_head': float(r.var()), 'var_id': float(ys.var()),
            'rho': float(np.corrcoef(y, ys)[0, 1]) if y.std() > 1e-9 else float('nan')}


def main(argc, *argv):
    import pandas as pd
    d = Path(argv[1]); f, regime, spec, strat = argv[2:6]
    tag = argv[6] if argc > 6 else 'ITR-01'
    W = make_world(f, regime)
    z = np.load(d / 'per_view_predictions.npz')
    df = pd.read_csv(d / 'lofo_rows.csv'); df = df[(df.spec == spec) & (df.strategy == strat)]
    rows = []
    rng = np.random.default_rng(0)
    for sd in sorted(df.seed.unique()):
        for u in df[df.seed == sd].held_out_unit.unique():
            idx, y = z[f'{spec}|{strat}|{sd}|{u}']
            idx = idx.astype(int); ok = W.ok[idx]; idx, y = idx[ok], y[ok]
            ys, base = W.ystar[idx], W.base[idx]
            gk = W.gkey[idx]; groups = np.unique(gk)
            if len(groups) < 3:
                continue
            c = float(df[(df.seed == sd) & (df.held_out_unit == u)].const.iloc[0])
            s = stats(y, ys)
            b, a = np.polyfit(y, ys, 1) if y.std() > 1e-9 else (0.0, ys.mean())
            ar = lambda yy: float(cd.absrel_rows(W.logD[idx], W.co.gt[idx], yy).mean())
            ar_head, ar_id = ar(y), float(base.mean())
            row = {'foundation': f, 'regime': regime, 'seed': sd, 'unit': u, 'n_views': len(idx), 'n_groups': len(groups), **s, 'slope_b(y* on yhat)': float(b), 'intercept_a': float(a),
                   'absrel_identity': ar_id, 'absrel_head': ar_head, 'absrel_constant': ar(c), 'ORACLE_absrel_intercept_removed': ar(y - (y - ys).mean()), 'ORACLE_absrel_intercept_slope': ar(a + b * y),
                   'rel_head_vs_id': ar_head / ar_id - 1, 'mean_yhat': float(y.mean()), 'mean_ystar': float(ys.mean()), 'sd_yhat': float(y.std()), 'sd_ystar': float(ys.std())}
            ex = s['mse_head'] - s['mse_id']
            row['excess_mse'] = ex; row['excess_offset_part'] = s['off_head'] - s['off_id']; row['excess_image_part'] = s['var_head'] - s['var_id']
            row['offset_share_of_excess'] = row['excess_offset_part'] / ex if ex > 1e-9 else float('nan')
            rhos, shares = [], []
            for _ in range(300):
                gs = rng.choice(groups, len(groups)); ii = np.concatenate([np.nonzero(gk == g)[0] for g in gs])
                if y[ii].std() > 1e-9:
                    rhos.append(np.corrcoef(y[ii], ys[ii])[0, 1])
            row['rho_ci_lo'], row['rho_ci_hi'] = (float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))) if rhos else (np.nan, np.nan)
            rows.append(row)
    out = pd.DataFrame(rows)
    od = C.CAMPAIGN / 'session2' / 'experiments' / f'{tag}_decomposition'
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / f'decomp_{f}_{regime}_{spec}_{strat}.csv', index=False)
    m = out.groupby('unit').mean(numeric_only=True)
    ad = out.groupby('unit').n_groups.first() >= 20
    reg = m[(m.rel_head_vs_id > 0)]
    print(f, regime, 'units', len(m), 'regressing', len(reg), 'adequate regressing', int((ad[reg.index]).sum()))
    cols = ['n_groups', 'rho', 'rel_head_vs_id', 'offset_share_of_excess', 'mean_yhat', 'mean_ystar', 'sd_yhat', 'sd_ystar', 'slope_b(y* on yhat)']
    print(m[cols].round(3).to_string())
    print('ORACLE intercept-removed vs head vs identity absrel (unit mean):')
    print(m[['absrel_identity', 'absrel_head', 'absrel_constant', 'ORACLE_absrel_intercept_removed', 'ORACLE_absrel_intercept_slope']].round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
