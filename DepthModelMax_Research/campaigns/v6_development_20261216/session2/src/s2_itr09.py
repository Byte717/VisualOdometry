"""ITR-09 (and nested calibration for any base recipe): amplitude alpha and intercept c chosen ONLY from nested leave-one-training-unit-out (LOUO) predictions inside each outer fold.
Outer fold: hold out family F (never used for any fit/selection). Inner: for every training family u' (>=30 train views), fit the base recipe on the other training families, predict u'
(train-bucket views), then choose (alpha, c) in a grid minimising sum_u' mean_v A_v(alpha*yhat+c) / mean_v A_v(0) (each inner unit weighted equally). The final head (all training units) is
then evaluated on F with alpha*yhat + c. Writes lofo-format rows/predictions for strategies '<base>', '<base>|amp', '<base>|ampc'.
Usage: s2_itr09.py FOUNDATION regime=U spec=C base=R0 seeds=3 tag=V6S2-ITR09 [units=family|dataset] [datasets=...]"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def main(argc, *argv):
    import pandas as pd
    o = dict(a.split('=', 1) for a in argv[2:argc])
    f, regime, spec, base_s = argv[1], o.get('regime', 'U'), o.get('spec', 'C'), o.get('base', 'R0')
    seeds, tag, units = int(o.get('seeds', 3)), o.get('tag', 'V6S2-ITR09'), o.get('units', 'family')
    W = make_world(f, regime)
    names = np.unique(W.fam if units == 'family' else W.dset)
    lab = W.fam if units == 'family' else W.dset
    alphas = np.round(np.arange(0.0, 1.55, 0.05), 3); cs = np.round(np.arange(-0.10, 0.1001, 0.01), 3)
    rows_out, per_view, calib_log = [], {}, []
    t0 = time.time()
    for sd in range(seeds):
        fam_rows = {s: {} for s in ('', '|amp', '|ampc')}
        for u in names:
            tm, em = W.lofo_masks(u) if units == 'family' else W.lodo_masks(u)
            if em.sum() < 8 or (tm & W.ok).sum() < 100:
                continue
            y_out, info = W.fold(tm, spec=spec, strategy=base_s, seed=sd)
            inner = []
            for v in np.unique(lab[tm & W.ok]):
                iv = tm & (lab == v) & W.ok
                if iv.sum() < 30:
                    continue
                y_in, _ = W.fold(tm & (lab != v), spec=spec, strategy=base_s, seed=sd)
                inner.append((np.nonzero(iv)[0], y_in[iv]))
            # grid search (alpha, c) over inner units
            cost = np.zeros((len(alphas), len(cs)))
            for idx, yy in inner:
                b0 = cd.absrel_rows(W.logD[idx], W.co.gt[idx], 0.0).mean()
                for i, a in enumerate(alphas):
                    for j, c in enumerate(cs):
                        cost[i, j] += cd.absrel_rows(W.logD[idx], W.co.gt[idx], a * yy + c).mean() / b0
            ia = int(np.argmin(cost[:, np.argmin(np.abs(cs))])); a_only = alphas[ia]
            i2, j2 = np.unravel_index(np.argmin(cost), cost.shape); a_c, c_c = alphas[i2], cs[j2]
            calib_log.append({'seed': sd, 'unit': u, 'alpha_amp': float(a_only), 'alpha_ampc': float(a_c), 'c_ampc': float(c_c), 'n_inner_units': len(inner)})
            variants = {'': y_out, '|amp': a_only * y_out, '|ampc': a_c * y_out + c_c}
            for suf, yv in variants.items():
                rows, _ = W.evaluate(yv, em, n=400, seed=sd)
                crow, _ = W.evaluate(np.full(len(W.co), info['const']), em, n=400, seed=sd)
                for fam_name, r in rows.items():
                    r['unit'] = u; r['const_rel'] = crow[fam_name]['rel']; r['const'] = info['const']; r['n_fit'] = info['n_fit']; r['_const_samp'] = crow[fam_name]['_samp']
                    fam_rows[suf][fam_name] = r
                per_view[(spec, base_s + suf, sd, u)] = (np.nonzero(em)[0], yv[em])
            print(f'{f} {regime} seed{sd} {u}: alpha {a_only:.2f} | alpha,c {a_c:.2f},{c_c:+.2f} | {time.time()-t0:.0f}s', flush=True)
        for suf, fr in fam_rows.items():
            agg = R.aggregate_rows(fr)['adequate']
            print(f'## {f} {regime} {base_s}{suf} seed{sd}: agg {100*agg["rel"]:+.1f}% improved {agg["frac_families_improved"]:.2f} worst {agg["worst_family"]} {100*agg["worst_rel"]:+.1f}%', flush=True)
            for fam_name, r in fr.items():
                rows_out.append({'foundation': f, 'regime': regime, 'units': units, 'spec': spec, 'strategy': base_s + suf, 'seed': sd, 'held_out_family': fam_name, 'held_out_unit': r['unit'],
                                 **{k: v for k, v in r.items() if not k.startswith('_') and k != 'unit'}})
    od = C.CAMPAIGN / 'session2' / 'experiments' / f'{tag}_{units}_{f}_{regime}'
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(od / 'lofo_rows.csv', index=False)
    pd.DataFrame(calib_log).to_csv(od / 'calibration_choices.csv', index=False)
    np.savez_compressed(od / 'per_view_predictions.npz', view_id=W.co.view_id, **{f'{k[0]}|{k[1]}|{k[2]}|{k[3]}': np.stack([v[0], v[1]]) for k, v in per_view.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
