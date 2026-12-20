"""Pre-registered development gate (PREREGISTRATION.md) from saved per-view LOFO predictions.
Usage: s2_10_gate.py DIR FOUNDATION regime spec strategy [out.json]. For every seed: per-family relative change vs the foundation and vs the fold constant (paired scene-cluster bootstrap),
aggregate (geometric mean over adequately sampled families, >= 20 groups), criteria 1-4 of the gate; unresolved families listed."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def main(argc, *argv):
    d = Path(argv[1]); f, regime, spec, strat = argv[2:6]
    W = make_world(f, regime)
    z = np.load(d / 'per_view_predictions.npz')
    import pandas as pd
    df = pd.read_csv(d / 'lofo_rows.csv')
    df = df[(df.spec == spec) & (df.strategy == strat)]
    out = {'dir': str(d), 'foundation': f, 'regime': regime, 'spec': spec, 'strategy': strat, 'seeds': {}}
    for sd in sorted(df.seed.unique()):
        y = np.full(len(W.co), np.nan); yc = np.full(len(W.co), np.nan); evm = np.zeros(len(W.co), bool)
        for fam in df[df.seed == sd].held_out_unit.unique():
            key = f'{spec}|{strat}|{sd}|{fam}'
            idx, yy = z[key]
            idx = idx.astype(int)
            y[idx] = yy; evm[idx] = True
            yc[idx] = df[(df.seed == sd) & (df.held_out_unit == fam)].const.iloc[0]
        evm &= W.ok
        ar_m = W.ar(np.where(np.isfinite(y), y, 0.0)); ar_c = W.ar(np.where(np.isfinite(yc), yc, 0.0))
        rows, agg = R.cluster_boot(W.base, ar_m, W.fam, W.gkey, evm, n=1000, seed=sd)
        rows_c, agg_c = R.cluster_boot(ar_c, ar_m, W.fam, W.gkey, evm, n=1000, seed=sd)          # model vs constant
        a = agg['adequate']; ad = [k for k, r in rows.items() if r['adequate']]
        crit = {'1_frac_families_improved>=0.70': float(np.mean([rows[k]['rel'] < 0 for k in ad])),
                '2_max_point_regression<=5%': max(rows[k]['rel'] for k in ad),
                '2b_families_statistically_noninferior(ci_hi<5%)': [k for k in ad if rows[k]['ci_hi'] < 0.05],
                '3_aggregate_rel': a['rel'], '3_aggregate_ci': [a['ci_lo'], a['ci_hi']],
                '4_vs_constant_aggregate_rel': agg_c['adequate']['rel'], '4_vs_constant_ci': [agg_c['adequate']['ci_lo'], agg_c['adequate']['ci_hi']]}
        crit['pass_1'] = crit['1_frac_families_improved>=0.70'] >= 0.70
        crit['pass_2_point'] = crit['2_max_point_regression<=5%'] <= 0.05
        crit['pass_3'] = a['rel'] <= -0.10 and a['ci_hi'] < 0
        crit['pass_4'] = agg_c['adequate']['ci_hi'] < 0
        out['seeds'][int(sd)] = {'per_family': {k: {kk: vv for kk, vv in r.items() if not kk.startswith('_')} for k, r in rows.items()}, 'criteria': crit,
                                 'unresolved_families': [k for k, r in rows.items() if not r['adequate']]}
        print(f'seed {sd}: agg {100*a["rel"]:+.1f}% [{100*a["ci_lo"]:+.1f},{100*a["ci_hi"]:+.1f}] improved {crit["1_frac_families_improved>=0.70"]:.2f} worst {100*crit["2_max_point_regression<=5%"]:+.1f}% '
              f'vs const {100*agg_c["adequate"]["rel"]:+.1f}% [{100*agg_c["adequate"]["ci_lo"]:+.1f},{100*agg_c["adequate"]["ci_hi"]:+.1f}] passes {[crit[k] for k in ("pass_1","pass_2_point","pass_3","pass_4")]}')
    if argc > 6:
        C.save_json(Path(argv[6]), out)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
