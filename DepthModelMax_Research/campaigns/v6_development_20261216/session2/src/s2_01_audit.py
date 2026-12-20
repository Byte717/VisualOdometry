"""V6S2-01 (part 1): reconcile the session-1 report. (a) what 'seedmean' means numerically, (b) training/fit/validation sizes per experiment,
(c) split-leakage checks of standardisation / clipping, from the saved session-1 predictions and the cache. Writes session2/experiments/V6S2-01_audit/.
Historical results are only read."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    from depthModelMax.v6 import campaign as C, cachedata as cd
    out = C.CAMPAIGN / 'session2' / 'experiments' / 'V6S2-01_audit'
    out.mkdir(parents=True, exist_ok=True)
    res = {'seed_aggregation': [], 'bucket_sizes': []}
    for fname in ('A.vitb', 'A.vitl', 'foundationgeo'):
        co = cd.Cohort(fname, views=('orig',), buckets=('train', 'dev'))
        vid2i = {v: i for i, v in enumerate(co.view_id)}
        for regime in ('U', 'K'):
            logD = co.logD_u if regime == 'U' else co.logD_k
            for exp in (f'V604noaug_scale_{fname}_{regime}', f'V604_scale_{fname}_{regime}'):
                d = C.CAMPAIGN / 'experiments' / exp
                if not (d / 'predictions.npz').exists():
                    continue
                cfg = json.load(open(d / 'config.json'))
                z = np.load(d / 'predictions.npz', allow_pickle=True)
                vids = z['view_id']
                # predictions were stored over (train+dev, orig+crop) views; map onto the orig-only cohort by view id
                idx = np.array([vid2i.get(v, -1) for v in vids])
                keep = idx >= 0
                def lift(a):
                    full = np.full(len(co), np.nan)
                    full[idx[keep]] = a[keep]
                    return full
                ystar = lift(z['ystar'])
                ok = np.isfinite(ystar)
                dev = (co.bucket == 'dev') & ok
                base = cd.absrel_rows(logD, co.gt)
                comp0, _ = cd.per_domain_composite(base[dev], co.domain[dev])
                seeds = [k for k in z.files if k.startswith('S_mlp_GP_seed') and k != 'S_mlp_GP_seedmean']
                ys = np.stack([lift(z[k]) for k in sorted(seeds)])          # (S, V)
                ars = np.stack([cd.absrel_rows(logD, co.gt, np.where(np.isfinite(y), y, 0.0)) for y in ys])
                comp = lambda ar: cd.per_domain_composite(ar[dev], co.domain[dev])[0]
                per_seed = [comp(a) / comp0 - 1 for a in ars]
                ens_log = ys.mean(0)                                          # reported 'seedmean': mean of log-scale corrections
                ens_arith = np.log(np.exp(ys).mean(0))                          # arithmetic mean of the scale factors
                row = {'experiment': exp, 'foundation': fname, 'regime': regime, 'aug': cfg['aug'], 'n_seeds': len(seeds),
                       'baseline_composite': comp0,
                       'per_seed_rel_change': per_seed,
                       'mean_of_per_seed_rel_change (metric averaging)': float(np.mean(per_seed)),
                       'rel_change_of_mean_of_per_image_absrel (image-level metric averaging)': comp(ars.mean(0)) / comp0 - 1,
                       'rel_change_of_mean_log_scale (REPORTED seedmean = geometric-mean depth ensemble)': comp(cd.absrel_rows(logD, co.gt, np.where(np.isfinite(ens_log), ens_log, 0))) / comp0 - 1,
                       'rel_change_of_arith_mean_scale (arithmetic depth-scale ensemble)': comp(cd.absrel_rows(logD, co.gt, np.where(np.isfinite(ens_arith), ens_arith, 0))) / comp0 - 1,
                       'reported_seedmean_row_in_scale_results': None}
                sr = d / 'scale_results.csv'
                if sr.exists():
                    import csv
                    for r in csv.DictReader(open(sr)):
                        if r['model'] == 'S_mlp_GP_seedmean':
                            row['reported_seedmean_row_in_scale_results'] = float(r['rel_change_vs_baseline'])
                res['seed_aggregation'].append(row)
                # bucket reconciliation for this experiment (re-derived exactly as the script did)
                co_all = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev')) if cfg['aug'] else co
                for tag, c2 in (('train bucket', co_all),):
                    pass
                tr_bucket_total = int(((co_all.bucket == 'train')).sum())
                lg = logD if not cfg['aug'] else (co_all.logD_u if regime == 'U' else co_all.logD_k)
                ys_all = cd.oracle_log_scale(lg, co_all.gt)
                ok_all = np.isfinite(ys_all)
                tr_all = (co_all.bucket == 'train') & ok_all
                tr = tr_all & ((co_all.view == 'orig') | bool(cfg['aug']))
                gtr = np.unique(co_all.group[tr])
                rng = np.random.default_rng(0)
                vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
                va = tr & np.isin(co_all.group, list(vg))
                res['bucket_sizes'].append({'experiment': exp, 'train_bucket_views_total(all view types)': tr_bucket_total,
                                            'train_bucket_with_finite_oracle': int(tr_all.sum()), 'selected_training_pool(tr)': int(tr.sum()),
                                            'early_stop_validation_views(va)': int(va.sum()), 'fitting_views(tr_fit)': int((tr & ~va).sum()),
                                            'train_groups': int(len(gtr)), 'validation_groups': len(vg), 'dev_views_scored': int(dev.sum()),
                                            'n_train_views_in_config_json': cfg['n_train_views']})
                print(exp, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if 'rel_change' in k or k == 'per_seed_rel_change'}, flush=True)
                print('   ', res['bucket_sizes'][-1], flush=True)
    C.save_json(out / 'audit_seed_and_buckets.json', res)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
