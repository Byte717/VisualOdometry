"""D004: token-budget sensitivity (paired by image; 1800 tokens from D001_main restricted to the same first-10-per-domain images)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp, agg_main
import numpy as np, pandas as pd

def main(argc, *argv):
    E = camp.CAMPAIGN / 'experiments'
    frames = []
    for tok, d in ((1800, 'D001_main'), (2400, 'D004_tokens_2400'), (3600, 'D004_tokens_3600'), (1200, 'D004_tokens_1200')):
        p = E / d / 'records.jsonl'
        if not p.exists():
            continue
        df, _ = agg_main.tidy(p)
        df['tokens'] = tok
        frames.append(df)
    df = pd.concat(frames)
    ids = df[df.tokens == 3600][['domain', 'index']].drop_duplicates() if (df.tokens == 3600).any() else df[df.tokens == 2400][['domain', 'index']].drop_duplicates()
    df = df.merge(ids, on=['domain', 'index'])
    df.to_csv(E / 'D004_tokens_per_image.csv', index=False)
    key = ['domain', 'index', 'model', 'cam']
    ref = df[df.tokens == 1800].set_index(key)
    rows, out = [], {}
    for (m, cam, tok), g in df.groupby(['model', 'cam', 'tokens']):
        s = g.groupby('domain').agg(abs_rel=('abs_rel', 'mean'), aligned=('aligned_abs_rel', 'mean'), edge_al=('edge_abs_rel_aligned', 'mean'), lr=('log_ratio_median_of_medians', 'mean'))
        gt = g.set_index(key)
        r = ref.reindex(gt.index)
        rows.append({'model': m, 'cam': cam, 'tokens': tok, 'n': len(g), 'raw_geo': float(np.exp(np.log(s.abs_rel).mean())), 'aligned_geo': float(np.exp(np.log(s.aligned).mean())),
                     'mean_log_scale_ratio': float(g.log_ratio_median_of_medians.mean()), 'mean_metric_scale': float(g.metric_scale.mean()),
                     'mean_focal': float(g.focal.mean()), 'mean_shift': float(g['shift'].mean()), 'mean_delta_g': float(g.delta_global.mean()),
                     'edge_abs_rel_aligned': float(g.edge_abs_rel_aligned.mean()), 'edge_f1': float(g.edge_f1.mean()), 'normal_err_deg': float(g.normal_err_deg.mean()),
                     'forward_s': float(g.forward_s.mean()), 'solve_s': float(g.solve_s.mean()), 'rss_gb_max': float(g.rss_gb.max()), 'mps_driver_gb_max': float(g.mps_driver_gb.max()),
                     'paired_dlogscale_vs_1800_mean': float((gt.log_ratio_median_of_medians - r.log_ratio_median_of_medians).mean()),
                     'paired_dlogscale_vs_1800_sd': float((gt.log_ratio_median_of_medians - r.log_ratio_median_of_medians).std()),
                     'paired_dlog_metricscale_vs_1800_mean': float((np.log(gt.metric_scale) - np.log(r.metric_scale)).mean()),
                     'paired_dlog_focal_vs_1800_mean': float((np.log(gt.focal) - np.log(r.focal)).mean()),
                     'paired_rel_change_aligned_vs_1800': float((gt.aligned_abs_rel / r.aligned_abs_rel - 1).mean()),
                     'paired_rel_change_raw_vs_1800': float((gt.abs_rel / r.abs_rel - 1).mean())})
    t = pd.DataFrame(rows)
    t.to_csv(E / 'D004_tokens_summary.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(t[t.cam == 'unknown'].round(4).to_string())
    perdom = df.groupby(['model', 'cam', 'tokens', 'domain']).agg(abs_rel=('abs_rel', 'mean'), aligned=('aligned_abs_rel', 'mean'), lr=('log_ratio_median_of_medians', 'mean')).reset_index()
    perdom.to_csv(E / 'D004_tokens_per_domain.csv', index=False)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for m in ('A.vitl', 'vitl.decoder.w0411', 'A.vitb', 'V4-A1'):
        g = t[(t.model == m) & (t.cam == 'unknown')].sort_values('tokens')
        ax[0].plot(g.tokens, g.raw_geo, marker='o', label=m); ax[1].plot(g.tokens, g.aligned_geo, marker='o')
        ax[2].plot(g.tokens, g.mean_log_scale_ratio, marker='o'); ax[3].plot(g.tokens, g.forward_s, marker='o')
    for a, ttl in zip(ax, ('raw AbsRel (geo mean of 5 domains)', 'median-aligned AbsRel', 'mean log(pred/gt) scale', 'forward seconds (MPS fp32)')):
        a.set_title(ttl, fontsize=9); a.set_xlabel('tokens')
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(camp.CAMPAIGN / 'figures' / 'd004_token_sensitivity.png', dpi=110)
    t.to_csv(camp.CAMPAIGN / 'figures' / 'd004_token_sensitivity.csv', index=False)
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
