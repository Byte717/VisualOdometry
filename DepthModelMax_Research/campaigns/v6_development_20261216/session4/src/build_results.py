"""Master results table for session 4 -> ../results.csv (one row per run x family x regime), with protocol fields. Also events appended by the supervisor are separate."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import s4analysis as A

S4 = A.S4


def main(argc, *argv):
    st = json.loads((S4 / 'queue' / 'state.json').read_text())
    rows = []
    for rid in st['done']:
        cfgp = A.EXP / rid / 'config.json'
        if not (A.EXP / rid / 'predictions.npz').exists():
            continue
        cfg = json.loads(cfgp.read_text())
        if cfg['scheme'] == 'indist':
            t = A.run_table(rid, n_boot=300, with_controls=False)
        else:
            t = A.run_table(rid, n_boot=300)
        td = {reg: A.transfer_diag(rid, reg) for reg in ('U', 'K')}
        summ = json.loads((A.EXP / rid / 'summary.json').read_text())
        for reg in ('U', 'K'):
            rows_, agg = t[reg]
            for fam, r in rows_.items():
                d = td[reg].get(fam, {})
                rows.append({'run_id': rid, 'arm': cfg['arm'], 'arch': cfg['arch'], 'scheme': cfg['scheme'], 'unit': cfg['unit'], 'seed': cfg['seed'], 'steps': cfg['cfg']['steps'],
                             'family': fam, 'regime': reg, 'protocol': f'common/{"unknown" if reg == "U" else "known"} intrinsics/raw; sampled-pixel AbsRel; vs T0 cache; eval views {cfg["n_eval_views"]}/{cfg["n_eval_views_unit_total"]}',
                             'n_views': r['n_views'], 'n_groups': r['n_groups'], 'absrel_T0': r['base'], 'absrel_model': r['model'], 'rel': r['rel'], 'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi'],
                             'rel_const': t.get(f'const_{reg}', [{}])[0].get(fam, {}).get('rel'), 'rel_T1': t.get(f't1_{reg}', [{}])[0].get(fam, {}).get('rel'),
                             'rel_aligned_U': t['aligned_U'][0].get(fam, {}).get('rel') if reg == 'U' else None, 'rel_si_geom_U': t['si_U'].get(fam, {}).get('rel') if reg == 'U' else None,
                             'mean_applied_corr': d.get('mean_applied'), 'mean_oracle_ystar': d.get('mean_oracle_ystar'), 'corr_applied_oracle': d.get('corr'), 'rel_recentred': d.get('rel_recentred'),
                             'train_seconds': summ.get('train_seconds'), 'params_trainable': cfg['params']['trainable'], 'fit_partition_id': cfg['fit_partition_id'], 'code_identity': cfg['code_identity'],
                             'eval_fail_u': summ.get('eval_fail_u'), 'eval_fail_k': summ.get('eval_fail_k')})
    keys = list(rows[0])
    with open(S4 / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), 'rows')
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
