"""Pre-registered development gate G (session2/PREREGISTRATION.md, unchanged) for one arm over the five adequately sampled LOFO folds (full held-out families).
Usage: gate_eval.py TAG ARM [seed=0]  -> tables/gate_<TAG>_<ARM>.json"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s4analysis as A
from depthModelMax.v6 import cachedata as cd, robust as R

FAMS = A.ADEQUATE


def fold(tag, arm, fam, seed=0, n=1000):
    rid = f'{tag}_{arm}_lofo_{fam}_s{seed}'
    r = A.load_run(rid)
    b = A.baseline(r['view_id'])
    out = {'run': rid}
    for reg in ('U', 'K'):
        key = 'logD_u' if reg == 'U' else 'logD_k'
        base = cd.absrel_rows(b[key], b['gt']); mod = cd.absrel_rows(r[key], b['gt'])
        c = A.fold_constant('lofo', fam, reg); const = cd.absrel_rows(b[key], b['gt'], c)
        y1 = A.t1_logD(r['view_id'], reg); t1 = cd.absrel_rows(b[key], b['gt'], np.where(np.isfinite(y1), y1, 0))
        ok = np.isfinite(base) & np.isfinite(mod) & np.isfinite(const) & np.isfinite(y1)
        fm, gk = r['family'], r['gkey']
        out[reg] = {'vs_T0': R.cluster_boot(base, mod, fm, gk, ok, n=n)[0][fam], 'vs_const': R.cluster_boot(const, mod, fm, gk, ok, n=n)[0][fam],
                    'const_vs_T0': R.cluster_boot(base, const, fm, gk, ok, n=n)[0][fam], 'T1_vs_T0': R.cluster_boot(base, t1, fm, gk, ok, n=n)[0][fam],
                    'catastrophic_T0': float(np.mean(base[ok] > 1)), 'catastrophic_model': float(np.mean(mod[ok] > 1)), 'invalid_views': int(r['fail_u'].sum() if reg == 'U' else r['fail_k'].sum()), 'n': int(ok.sum())}
    fmj = A.EXP / rid / 'fullmap.json'
    if fmj.exists():
        d = json.loads(fmj.read_text())
        fmr = {}
        for reg in ('U', 'K'):
            def mean(name, k):
                v = [x[k] for x in d['rows'][name][reg] if k in x]
                return float(np.mean(v)) if v else None
            fmr[reg] = {k: {'T0': mean('T0', k), 'model': mean('model', k)} for k in ('absrel', 'absrel_scalar_aligned', 'absrel_affine_aligned', 'bias_logratio', 'd1')}
            fmr[reg]['catastrophic'] = {'T0': sum(bool(x.get('catastrophic')) for x in d['rows']['T0'][reg]), 'model': sum(bool(x.get('catastrophic')) for x in d['rows']['model'][reg]), 'n': len(d['rows']['T0'][reg])}
        out['fullmap'] = fmr
    return out


def agg(rows_by_fam, key):
    rows = {f: dict(r[key], n_groups=r[key]['n_groups']) for f, r in rows_by_fam.items()}
    return R.aggregate_rows({f: v for f, v in rows.items()})


def main(argc, *argv):
    tag, arm = argv[1], argv[2]
    folds = {f: fold(tag, arm, f) for f in FAMS}
    res = {'tag': tag, 'arm': arm, 'families': {f: {reg: {k: {kk: vv for kk, vv in folds[f][reg][k].items() if not kk.startswith('_')} if isinstance(folds[f][reg][k], dict) else folds[f][reg][k] for k in folds[f][reg]} for reg in ('U', 'K')} for f in FAMS}}
    for reg in ('U', 'K'):
        a0 = R.aggregate_rows({f: folds[f][reg]['vs_T0'] for f in FAMS})['adequate']
        ac = R.aggregate_rows({f: folds[f][reg]['vs_const'] for f in FAMS})['adequate']
        ak = R.aggregate_rows({f: folds[f][reg]['const_vs_T0'] for f in FAMS})['adequate']
        a1 = R.aggregate_rows({f: folds[f][reg]['T1_vs_T0'] for f in FAMS})['adequate']
        rel = np.array([folds[f][reg]['vs_T0']['rel'] for f in FAMS])
        crit = {'c1_frac_improved_ge_0.7': {'value': float(np.mean(rel < 0)), 'pass': bool(np.mean(rel < 0) >= 0.7)},
                'c2_no_family_gt_+5pct': {'worst': FAMS[int(np.argmax(rel))], 'worst_rel': float(rel.max()), 'pass': bool(rel.max() <= 0.05), 'n_ci_noninferior': int(sum(folds[f][reg]['vs_T0']['ci_hi'] < 0.05 for f in FAMS))},
                'c3_agg_le_-10pct_ci_excl_0': {'agg': a0['rel'], 'ci': [a0['ci_lo'], a0['ci_hi']], 'pass': bool(a0['rel'] <= -0.10 and a0['ci_hi'] < 0)},
                'c4_better_than_constant_ci': {'agg_vs_const': ac['rel'], 'ci': [ac['ci_lo'], ac['ci_hi']], 'pass': bool(ac['ci_hi'] < 0)},
                'c5_catastrophic_pp': {'T0': float(np.mean([folds[f][reg]['catastrophic_T0'] for f in FAMS])), 'model': float(np.mean([folds[f][reg]['catastrophic_model'] for f in FAMS])),
                                       'pass': bool(np.mean([folds[f][reg]['catastrophic_model'] for f in FAMS]) - np.mean([folds[f][reg]['catastrophic_T0'] for f in FAMS]) <= 0.01)},
                'c6_seeds': 'not run (single seed; only for candidates passing 1-5)', 'c7_vitl_fg': 'not run'}
        res[reg] = {'aggregate_vs_T0': a0, 'aggregate_const_vs_T0': ak, 'aggregate_T1_vs_T0': a1, 'aggregate_vs_const': ac, 'criteria': crit,
                    'gate_pass': bool(all(crit[k]['pass'] for k in crit if isinstance(crit[k], dict)))}
    out = A.S4 / 'tables' / f'gate_{tag}_{arm}.json'
    out.write_text(json.dumps(res, indent=1, default=float))
    for reg in ('U', 'K'):
        r = res[reg]
        print(arm, reg, 'agg vs T0 %+.3f [%+.3f,%+.3f]' % (r['aggregate_vs_T0']['rel'], r['aggregate_vs_T0']['ci_lo'], r['aggregate_vs_T0']['ci_hi']), '| const %+.3f | T1 %+.3f | vs const %+.3f' % (r['aggregate_const_vs_T0']['rel'], r['aggregate_T1_vs_T0']['rel'], r['aggregate_vs_const']['rel']), 'GATE', 'PASS' if r['gate_pass'] else 'FAIL')
        print('   per family', {f: round(res['families'][f][reg]['vs_T0']['rel'], 3) for f in FAMS})
        print('   criteria', {k: (v.get('pass') if isinstance(v, dict) else v) for k, v in r['criteria'].items()})
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
