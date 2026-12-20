"""Leave-one-unit-out transfer (units = physical camera families or datasets) for any feature spec x strategy x seeds, one foundation, one regime.
Usage: s2_lofo.py FOUNDATION regime=U units=family|dataset specs=C strategies=R0 seeds=3 tag=V6S2-07 [epochs=40] [lam=1.0]
Per fold: train on TRAIN-bucket views of the other units only (early-stop groups from them), evaluate on train+dev views of the held-out unit, compared with the foundation and the
fold's own train-constant. Aggregation per PREREGISTRATION.md (geometric mean over adequately sampled units)."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def main(argc, *argv):
    import pandas as pd
    o = dict(a.split('=', 1) for a in argv[2:argc])
    f, regime, units = argv[1], o.get('regime', 'U'), o.get('units', 'family')
    specs, strategies = o.get('specs', 'C').split(','), o.get('strategies', 'R0').split(',')
    seeds, tag = int(o.get('seeds', 3)), o.get('tag', 'V6S2-07')
    ep, lam = int(o.get('epochs', 40)), float(o.get('lam', 1.0))
    datasets = tuple(o.get('datasets', ','.join(DATASETS)).split(','))
    out = C.CAMPAIGN / 'session2' / 'experiments' / f'{tag}_{units}_{f}_{regime}'
    out.mkdir(parents=True, exist_ok=True)
    W = make_world(f, regime, datasets)
    names = ['indist'] if units == 'indist' else np.unique(W.fam if units == 'family' else W.dset)
    rows_out, per_view = [], {}
    t0 = time.time()
    for spec in specs:
        for strat in strategies:
            agg_by_seed, fam_rows_by_seed = [], []
            for sd in range(seeds):
                fam_rows, const_rows = {}, {}
                for u in names:
                    tm, em = (W.co.bucket == 'train', W.co.bucket == 'dev') if units == 'indist' else (W.lofo_masks(u) if units == 'family' else W.lodo_masks(u))
                    if em.sum() < 8 or (tm & W.ok).sum() < 100:
                        continue
                    y, info = W.fold(tm, spec=spec, strategy=strat, seed=sd, epochs=ep, lam=lam)
                    rows, _ = W.evaluate(y, em, n=400, seed=sd)
                    crow, _ = W.evaluate(np.full(len(W.co), info['const']), em, n=400, seed=sd)
                    for fam_name, r in rows.items():
                        fam_rows[fam_name] = r
                        r['unit'] = u; r['const_rel'] = crow[fam_name]['rel']; r['const'] = info['const']; r['n_fit'] = info['n_fit']; r['_const_samp'] = crow[fam_name]['_samp']
                    per_view[(spec, strat, sd, u)] = (np.nonzero(em)[0], y[em])
                fam_rows_by_seed.append(fam_rows)
                agg = R.aggregate_rows(fam_rows)
                agg_c = R.aggregate_rows({k: {**v, 'rel': v['const_rel'], '_samp': v['_const_samp']} for k, v in fam_rows.items()})
                agg_by_seed.append(agg)
                for fam_name, r in fam_rows.items():
                    rows_out.append({'foundation': f, 'regime': regime, 'units': units, 'spec': spec, 'strategy': strat, 'seed': sd, 'held_out_family': fam_name, 'held_out_unit': r['unit'],
                                     **{k: v for k, v in r.items() if not k.startswith('_') and k != 'unit'}})
                a = agg.get('adequate', {})
                print(f'{f} {regime} {units} {spec} {strat} seed{sd}: adequate agg {100*a.get("rel", float("nan")):+.1f}% [{100*a.get("ci_lo", 0):+.1f},{100*a.get("ci_hi", 0):+.1f}] '
                      f'improved {a.get("frac_families_improved")} worst {a.get("worst_family")} {100*a.get("worst_rel", 0):+.1f}% | const {100*agg_c.get("adequate", {}).get("rel", float("nan")):+.1f}% '
                      f'| {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(out / 'lofo_rows.csv', index=False)
    np.savez_compressed(out / 'per_view_predictions.npz', view_id=W.co.view_id, **{f'{k[0]}|{k[1]}|{k[2]}|{k[3]}': np.stack([v[0], v[1]]) for k, v in per_view.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
