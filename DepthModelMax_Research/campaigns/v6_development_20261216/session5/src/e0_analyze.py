"""E0 analysis: tables with paired scene-cluster bootstrap (2,000 resamples, seed 0) and the pre-registered decision. Usage: e0_analyze.py dataset=arkitscenes"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s5common as S

NB = 2000


def boot(vals_model, vals_base, scenes, n=NB, seed=0):
    """relative change of mean AbsRel (model/base - 1) with scene-cluster bootstrap CI."""
    rng = np.random.default_rng(seed)
    sc = np.unique(scenes)
    idx = {k: np.where(scenes == k)[0] for k in sc}
    pt = vals_model.mean() / vals_base.mean() - 1
    bs = []
    for _ in range(n):
        ids = np.concatenate([idx[k] for k in rng.choice(sc, len(sc))])
        bs.append(vals_model[ids].mean() / vals_base[ids].mean() - 1)
    return float(pt), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main(argc, *argv):
    o = dict(a.split('=', 1) for a in argv[1:argc])
    ds = o.get('dataset', 'arkitscenes')
    V = json.loads((S.S5 / 'e0' / f'views_scored_{ds}.json').read_text())
    res = {'dataset': ds, 'tables': {}}
    for source in ('committee', 'A.vitl', 'foundationgeo'):
        for regime in ('U', 'K'):
            vs = [v for v in V if v['source'] == source and v['regime'] == regime]
            if not vs:
                continue
            scenes = np.array([v['scene'] for v in vs])
            base = np.array([v['absrel']['S'] for v in vs])
            t = {'n_views': len(vs), 'n_scenes': int(len(np.unique(scenes))), 'base_absrel': float(base.mean()), 'oracle_scalar_absrel': float(np.mean([v['oracle_scalar'] for v in vs])), 'arms': {}}
            for name in vs[0]['absrel']:
                a = np.array([v['absrel'][name] for v in vs])
                if name == 'S':
                    continue
                pt, ci = boot(a, base, scenes)
                t['arms'][name] = {'absrel': float(a.mean()), 'rel': pt, 'ci': ci}
            # labelled-only subset and coverage for each n-variant
            for variant in ('n_all', 'n_cohort', 'n_cohort+2'):
                lab = np.array([v[f'labelled_{variant}'] for v in vs])
                t[f'coverage[{variant}]'] = {'views_labelled_frac': float(lab.mean()), 'scenes_with_label': int(len(np.unique(scenes[lab]))) if lab.any() else 0}
                if lab.sum() >= 20:
                    for arm in ('L_all', 'L_loo', 'M', 'X_all', 'X_loo'):
                        a = np.array([v['absrel'][f'{arm}[{variant}]'] for v in vs])
                        pt, ci = boot(a[lab], base[lab], scenes[lab])
                        t['arms'][f'{arm}[{variant}]']['labelled_only'] = {'rel': pt, 'ci': ci, 'n': int(lab.sum())}
            # label log-scale error vs oracle (RMS), and correlation with the oracle correction
            ystar = np.array([v['ystar'] for v in vs])
            t['label_rms_vs_ystar'] = {'S': float(np.sqrt(np.mean(ystar ** 2)))}
            for name in ('L_all[n_all]', 'L_loo[n_all]', 'M[n_all]', 'X_loo[n_all]', 'O_all', 'O_loo'):
                c = np.array([v['c'][name] for v in vs])
                t['label_rms_vs_ystar'][name] = float(np.sqrt(np.mean((c - ystar) ** 2)))
            # correlation of the LOO label with the oracle LOO correction on labelled views
            cl = np.array([v['c']['L_loo[n_all]'] for v in vs]); co = np.array([v['c']['O_loo'] for v in vs]); lab = np.array([v['labelled_n_all'] for v in vs])
            t['corr_Lloo_vs_Oloo_labelled'] = float(np.corrcoef(cl[lab], co[lab])[0, 1]) if lab.sum() > 10 else None
            t['pair_ratio_max_err'] = float(max(v['pair_ratio_max_err'] for v in vs))
            # dependence on partner geometry / committee disagreement (L_loo[n_all], labelled views)
            if lab.sum() > 30:
                br = np.array([v['lab_n_all']['median_brel'] for v in vs]); dis = np.abs(np.array([v['disagree'] for v in vs]))
                a = np.array([v['absrel']['L_loo[n_all]'] for v in vs])
                dep = {}
                for nm, x in (('baseline_over_depth', br), ('committee_disagreement', dis)):
                    qs = np.quantile(x[lab], [1 / 3, 2 / 3])
                    for k, (lo, hi) in enumerate(((-np.inf, qs[0]), (qs[0], qs[1]), (qs[1], np.inf))):
                        m = lab & (x > lo) & (x <= hi)
                        if m.sum() >= 10:
                            dep[f'{nm}_tertile{k + 1}'] = {'n': int(m.sum()), 'range': [float(x[m].min()), float(x[m].max())], 'rel_L_loo': float(a[m].mean() / base[m].mean() - 1)}
                t['dependence'] = dep
            res['tables'][f'{source}|{regime}'] = t
    # decision (committee source, both regimes)
    dec = {}
    for regime in ('U', 'K'):
        t = res['tables'].get(f'committee|{regime}')
        if not t:
            continue
        a, l, x = t['arms']['L_all[n_all]'], t['arms']['L_loo[n_all]'], t['arms']['X_loo[n_all]']
        xa = t['arms']['X_all[n_all]']
        cov = t['coverage[n_all]']
        succ = a['rel'] <= -0.12 and a['ci'][1] < 0 and l['rel'] <= -0.08 and l['ci'][1] < 0 and min(xa['rel'], x['rel']) >= -0.03
        fail = a['rel'] > -0.10 and l['rel'] > -0.05
        inconc = t['n_scenes'] < 20 or cov['scenes_with_label'] < 20 or cov['views_labelled_frac'] < 0.5
        dec[regime] = {'all_view_rel': a['rel'], 'all_view_ci': a['ci'], 'loo_rel': l['rel'], 'loo_ci': l['ci'], 'shuffled_all_rel': xa['rel'], 'shuffled_loo_rel': x['rel'], 'coverage': cov, 'success_thresholds_met': bool(succ), 'failure_thresholds_met': bool(fail), 'inconclusive_rule': bool(inconc)}
    res['decision_inputs'] = dec
    (S.S5 / 'e0' / f'e0_results_{ds}.json').write_text(json.dumps(res, indent=1))
    pc = lambda x: f'{100 * x:+.1f}%'
    for k, t in res['tables'].items():
        print(k, 'views', t['n_views'], 'scenes', t['n_scenes'], 'base', round(t['base_absrel'], 4), 'oracle scalar', round(t['oracle_scalar_absrel'], 4))
        for n in ('L_all[n_all]', 'L_loo[n_all]', 'M[n_all]', 'X_all[n_all]', 'X_loo[n_all]', 'O_all', 'O_loo'):
            a = t['arms'][n]
            print('   %-14s %s [%s, %s]' % (n, pc(a['rel']), pc(a['ci'][0]), pc(a['ci'][1])))
    print(json.dumps(dec, indent=1))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
