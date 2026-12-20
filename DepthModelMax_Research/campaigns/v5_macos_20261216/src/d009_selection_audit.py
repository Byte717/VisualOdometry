"""D009: audit of the archived 531-window follow-up selection (read-only on archived records)."""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp
import numpy as np, pandas as pd

def main(argc, *argv):
    root = camp.RESEARCH / 'benchmarks/raw/_v5_followup_vitl_fullwindow/sustained'
    rows = []
    for f in sorted(glob.glob(str(root / '*/result.json'))):
        d = json.load(open(f))
        dev, conf = d.get('development') or {}, d.get('confirmation') or {}
        rows.append({'name': d['name'], 'method': d['method'], 'seed': d['seed'], 'selected_step': d['selected_step'],
                     'dev_raw': dev.get('point'), 'dev_aligned': (dev.get('shape') or {}).get('point') if dev else None,
                     'dev_passed': dev.get('passed'), 'conf_raw': conf.get('point'), 'conf_passed': conf.get('passed'),
                     'conf_aligned': (conf.get('shape') or {}).get('point') if conf else None,
                     'dev_aligned_pt': (dev.get('shape') or {}).get('point') if dev else None})
    df = pd.DataFrame(rows)
    df.to_csv(camp.CAMPAIGN / 'experiments' / 'D009_selection_audit' / 'archived_windows.csv', index=False) if (camp.CAMPAIGN / 'experiments' / 'D009_selection_audit').mkdir(exist_ok=True) is None else None
    q = df.dropna(subset=['dev_raw', 'conf_raw'])
    out = {'n_windows': int(len(df)), 'n_with_both_scores': int(len(q)), 'by_method': df.groupby('method').size().to_dict(),
           'pearson_dev_conf_raw': float(np.corrcoef(q.dev_raw, q.conf_raw)[0, 1]),
           'spearman_dev_conf_raw': float(q.dev_raw.rank().corr(q.conf_raw.rank()))}
    both = q[(q.dev_passed == True) & (q.conf_passed == True)]
    out['n_pass_both'] = int(len(both))
    out['pearson_dev_conf_raw_qualified'] = float(np.corrcoef(both.dev_raw, both.conf_raw)[0, 1])
    out['selected_step_hist'] = df.selected_step.value_counts().to_dict()
    best_conf = both.loc[both.conf_raw.idxmin()]
    best_dev = both.loc[both.dev_raw.idxmin()]
    out['best_by_confirmation'] = {'name': best_conf['name'], 'dev': float(best_conf.dev_raw), 'conf': float(best_conf.conf_raw)}
    out['best_by_development'] = {'name': best_dev['name'], 'dev': float(best_dev.dev_raw), 'conf': float(best_dev.conf_raw)}
    out['qualified_conf_median'] = float(both.conf_raw.median()); out['qualified_conf_mean'] = float(both.conf_raw.mean())
    out['qualified_conf_std'] = float(both.conf_raw.std()); out['qualified_conf_min'] = float(both.conf_raw.min()); out['qualified_conf_max'] = float(both.conf_raw.max())
    out['winner_advantage_over_median_pct_points'] = float(100 * (both.conf_raw.median() - best_conf.conf_raw))
    out['winner_advantage_in_std_units'] = float((both.conf_raw.median() - best_conf.conf_raw) / both.conf_raw.std())
    # winner's curse by resampling: choose by confirmation vs by development; evaluate the pick against fresh noise proxied by the other score
    out['aligned_(shape)_point_median_dev'] = float(both.dev_aligned.median()); out['aligned_(shape)_point_max_dev'] = float(both.dev_aligned.max())
    rng = np.random.default_rng(0)
    # expected maximum gain from selecting the minimum of n correlated noisy scores: simulate with the observed std and r
    r = out['pearson_dev_conf_raw_qualified']; s = both.conf_raw.std()
    sims = []
    for _ in range(2000):
        latent = rng.standard_normal(len(both)); noise = rng.standard_normal(len(both))
        conf = s * (np.sqrt(max(r, 0)) * latent + np.sqrt(1 - max(r, 0)) * noise)
        sims.append(conf.min() - np.median(conf))
    out['simulated_selection_gain_from_pure_noise_at_observed_std_and_r(pp)'] = float(-100 * np.mean(sims))
    camp.save_json(camp.CAMPAIGN / 'experiments' / 'D009_selection_audit' / 'd009_results.json', out)
    print(json.dumps(out, indent=1, default=str)[:3000])
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
