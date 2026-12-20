"""Append the compact master results rows (aggregate metrics) to results.csv. Idempotent: rewrites the file from the experiment summaries."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp
import pandas as pd

def main(argc, *argv):
    E = camp.CAMPAIGN / 'experiments'
    rows = []
    s = pd.read_csv(E / 'D001_main' / 'summary_model_domain_camera.csv')
    for _, r in s.iterrows():
        for m in ('abs_rel', 'sq_rel', 'rmse', 'mae', 'd1', 'd2', 'd3', 'aligned_abs_rel', 'oracle_absrel', 'scale_bias', 'edge_abs_rel', 'edge_abs_rel_aligned', 'edge_f1', 'failures', 'forward_s'):
            v = r[m]
            if pd.notna(v):
                rows.append({'id': 'D001', 'experiment': 'baseline_diagnostic_cohort', 'model': r['model'], 'domain': r['domain'], 'protocol': 'common/1800tok/fp32', 'camera': r['cam'],
                             'device': 'mps', 'metric': m, 'value': float(v), 'n_images': int(r['n']), 'status': 'ok', 'note': 'diagnostic subset of exposed benchmark (40 imgs/domain)'})
    p = E / 'D002_decomposition' / 'error_decomposition.csv'
    for _, r in pd.read_csv(p).iterrows():
        for m in ('best_scalar_absrel', 'best_scalar_log_l2', 'best_scalar_rmse', 'median_aligned'):
            rows.append({'id': 'D002', 'experiment': 'oracle_scalar_decomposition', 'model': r['model'], 'domain': r['domain'], 'protocol': 'common/1800tok/fp32', 'camera': r['cam'], 'device': 'mps',
                         'metric': 'absrel_at_' + m, 'value': float(r[m]), 'n_images': 40, 'status': 'ok', 'note': 'ORACLE diagnostic (uses GT)'})
    t = E / 'D004_tokens_summary.csv'
    if t.exists():
        for _, r in pd.read_csv(t).iterrows():
            for m in ('raw_geo', 'aligned_geo', 'mean_log_scale_ratio', 'forward_s'):
                rows.append({'id': 'D004', 'experiment': 'token_sensitivity', 'model': r['model'], 'domain': 'geo5' if m.endswith('geo') else 'mean5', 'protocol': f"common/{int(r['tokens'])}tok/fp32", 'camera': r['cam'],
                             'device': 'mps', 'metric': m, 'value': float(r[m]), 'n_images': int(r['n']), 'status': 'ok', 'note': 'first 10 images/domain'})
    for sid, status, note in (('D003', 'ok', 'synthetic solver suite + real camera variants + feasibility solver'), ('D006', 'ok', 'loss mathematics'), ('D007', 'ok', 'exploratory probes'),
                              ('D008', 'ok', 'distributional feasibility'), ('D009', 'ok', 'archived selection audit'), ('D000', 'ok', 'synthetic smoke CPU/MPS')):
        rows.append({'id': sid, 'experiment': note, 'model': 'various', 'domain': '', 'protocol': '', 'camera': '', 'device': 'cpu/mps', 'metric': 'status', 'value': '', 'n_images': '', 'status': status, 'note': note})
    out = camp.CAMPAIGN / 'results.csv'
    df = pd.DataFrame(rows); df.insert(1, 'timestamp', camp.now())
    df.to_csv(out, index=False)
    print(len(df))
    return 0

if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
