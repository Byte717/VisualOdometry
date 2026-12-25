"""X34c mark (RULES.md section 4) from records.jsonl and done.json, with X34b's records for the rows beside it. CPU only.
The mark is X34b's exactly, through X34b's own frozen functions (analyze_b.py, verbatim copy): per set, AbsRel = mean over places of the
place means; primary r = the mean over the six sets of r_s = AbsRel_s(W-F+v4)/AbsRel_s(full), both from this run; interval from 10,000
paired redraws of places within every set (seed 20261226). LITTLE LOSS: r <= 1.05, upper end <= 1.10, every r_s <= 1.20. KILL: lower end
> 1.10. NOT SHOWN otherwise. NOT READ if the full-model control F or W-F+v4's own gate failed. NOT DECIDED if the job did not end normally,
an arm is missing, a set has less than half of its photos, or an AbsRel is not finite.
usage: python analyze_c.py <out dir> <sample_b.json> <X34b records.jsonl> [<verdict json>]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_b as A  # noqa: E402   X34b's frozen analysis (181ff89), verbatim

ARM = 'W-F+v4'
IN_POOL = ('NYUv2', 'DDAD')                       # test sets whose dataset (not places) is in the training pool
NOT_IN_POOL = ('ETH3D', 'iBims-1', 'HAMMER', 'DIODE')
PROTO = A.PROTO + '; W-F+v4 = X34\'s W-F trained 1300 steps with recipe v4 on 48 KITTI, NYUv2 and DDAD dev photos (not test places)'


def sub_ratio(pool, R, metric, arm, ref, sets):
    """The mean of r_s over the given sets, with its interval over the same paired place redraws (description)."""
    a, b = pool.values(R, arm, metric), pool.values(R, ref, metric)
    ss = [s for s in sets if s in a]
    return dict(sets=ss, ratio=float(np.mean([a[s][0]/b[s][0] for s in ss])), ratio_ci=A.ci(np.mean([a[s][1]/b[s][1] for s in ss], axis=0)))


def analyse(d, sample, rec34b):
    total = {s: len(v) for s, v in json.load(open(sample))['test'].items()}
    dj = os.path.join(d, 'done.json')
    if not os.path.exists(dj):
        return dict(verdict='NOT DECIDED', why='done.json missing (the job did not end normally)')
    D = json.load(open(dj))
    if D.get('smoke'):
        return dict(verdict='SMOKE RUN', why='not analysed (RULES section 6)')
    gates = dict(F=(D.get('F') or {}).get('gate'), arm=(D.get(ARM) or {}).get('gate'))
    probes = dict(F=(D.get('F') or {}).get('probe'), arm=(D.get(ARM) or {}).get('probe'))
    if gates['F'] is False:
        return dict(verdict='NOT READ: RECIPE HARMS', why='the full-model control F failed its gate (probe after 50 steps > 1e-3)', gates=gates, probes=probes)
    if gates['arm'] is False:
        return dict(verdict='NOT READ: RECIPE HARMS', why=f"{ARM}'s own gate failed (probe after 50 steps > step 0)", gates=gates, probes=probes)
    if not (D.get('completed') and D.get('evaluated')):
        return dict(verdict='NOT DECIDED', why='the job stopped before the evaluation', gates=gates, probes=probes, stopped=D.get('stopped'))
    R, skipped = A.load(os.path.join(d, 'records.jsonl'))
    if not {'full', ARM} <= set(R):
        return dict(verdict='NOT DECIDED', why=f'full or {ARM} missing', gates=gates, probes=probes)
    no_truth = sorted(k for k, r in R['full'].items() if r['K_n'] == 0)          # a photo without stored truth: excluded for every arm, listed
    R34, _ = A.load(rec34b)
    for RR in (R, R34):
        for a in RR:
            for k in no_truth:
                RR[a].pop(k, None)
    nonfinite = sorted({(a, k) for a in ('full', ARM) for k, r in R[a].items() if not (np.isfinite(r['K_absrel']) and np.isfinite(r['U_absrel']))})
    pool = A.Pool(R, ('full', ARM), total)
    low = {s: x['done'] for s, x in pool.sets.items() if x['done'] < A.MIN_DONE}
    out = dict(gates=gates, probes=probes, skipped_lines=skipped, no_truth=[list(k) for k in no_truth], nonfinite=[list(x) for x in nonfinite],
               done={s: x['done'] for s, x in pool.sets.items()}, photos={s: len(x['keys']) for s, x in pool.sets.items()},
               places={s: x['n_places'] for s, x in pool.sets.items()})
    if low or nonfinite:
        out['verdict'] = 'NOT DECIDED'; out['why'] = dict(low_coverage=low, nonfinite=out['nonfinite'][:5])
    # beside it (description): X34b's untrained W-F and ViT-B, and X34b's own full model, paired by photo across the two runs
    M = {'full': R['full'], ARM: R[ARM], 'W-F': R34['W-F'], 'ViT-B': R34['ViT-B'], 'full (X34b)': R34['full']}
    common = sorted(set(R['full']) & set(R34['full']))
    for metric in ('K_absrel', 'U_absrel'):
        mk = A.mark(R, pool, metric, arm=ARM, ref='full'); res = dict(primary=mk)
        res['in_pool_sets'] = sub_ratio(pool, R, metric, ARM, 'full', IN_POOL)
        res['not_in_pool_sets'] = sub_ratio(pool, R, metric, ARM, 'full', NOT_IN_POOL)
        p2 = A.Pool(M, ('full', ARM, 'W-F', 'ViT-B', 'full (X34b)'), total)
        desc = {'W-F (untrained, X34b) / full (X34b)': A.mark(M, p2, metric, 'W-F', 'full (X34b)'),
                'ViT-B (X34b) / full (X34b)': A.mark(M, p2, metric, 'ViT-B', 'full (X34b)'),
                f'{ARM} / ViT-B (X34b)': A.mark(M, p2, metric, ARM, 'ViT-B'),
                f'{ARM} / W-F (untrained, X34b)': A.mark(M, p2, metric, ARM, 'W-F')}
        res['description'] = {k: dict(ratio=v['ratio'], ratio_ci=v['ratio_ci'], per_set={s: dict(arm=p['arm'], ref=p['ref'], ratio=p['ratio'])
                                                                                        for s, p in v['per_set'].items()}) for k, v in desc.items()}
        res['reproduction'] = dict(photos=len(common), max_abs_diff_full_vs_x34b=max(abs(R['full'][k][metric]-R34['full'][k][metric]) for k in common) if common else None)
        out[metric] = res
    if 'verdict' not in out:
        out['verdict'] = out['K_absrel']['primary']['verdict']
    return out


def report(out):
    print(PROTO)
    if 'K_absrel' not in out:
        print(f"VERDICT: {out['verdict']} ({out.get('why')}); gates {out.get('gates')}; probes {out.get('probes')}"); return
    print('photos per set (full and W-F+v4 both present):', out['photos'], 'places:', out['places'], 'lines skipped:', out['skipped_lines'],
          'photos without truth (excluded):', out['no_truth'])
    print('gates:', out['gates'], 'probes:', out['probes'])
    for metric in ('K_absrel', 'U_absrel'):
        mk = out[metric]['primary']; tag = 'PRIMARY, verdict' if metric == 'K_absrel' else 'secondary, description'
        print(f"\n[{metric}] ({tag}; {'true camera given' if metric[0] == 'K' else 'camera not given'}) {ARM} / full, mean of set ratios {mk['ratio']:.3f} "
              f"{np.round(mk['ratio_ci'], 3).tolist()}; ratio of set-equal means {mk['ratio_of_means']:.3f} {np.round(mk['ratio_of_means_ci'], 3).tolist()}; "
              f"worst set {mk['worst_set_ratio']:.3f} -> {mk['verdict']}")
        dsc = out[metric]['description']; kw, kb = 'W-F (untrained, X34b) / full (X34b)', 'ViT-B (X34b) / full (X34b)'
        print(f"  {'set':8s} {'full':>7s} {ARM:>7s} {'ratio':>6s} {'interval':>16s} {'W-F(X34b)':>10s} {'ViT-B(X34b)':>11s}   (X34b columns: on the photos done in this run)")
        for s in A.SETS:
            if s in mk['per_set']:
                p = mk['per_set'][s]
                print(f"  {s:8s} {p['ref']:7.4f} {p['arm']:7.4f} {p['ratio']:6.3f} {str(np.round(p['ratio_ci'], 3).tolist()):>16s} "
                      f"{dsc[kw]['per_set'][s]['arm']:10.4f} {dsc[kb]['per_set'][s]['arm']:11.4f}")
        for k in ('in_pool_sets', 'not_in_pool_sets'):
            v = out[metric][k]; print(f"  description: mean of r_s over {v['sets']}: {v['ratio']:.3f} {np.round(v['ratio_ci'], 3).tolist()}")
        for k, v in dsc.items():
            print(f"  description (on the photos done in this run): {k}: mean of set ratios {v['ratio']:.3f} {np.round(v['ratio_ci'], 3).tolist()}")
        print(f"  reproduction: this run's full vs X34b's full on {out[metric]['reproduction']['photos']} photos, max |d| "
              f"{out[metric]['reproduction']['max_abs_diff_full_vs_x34b']}")
    print(f"\nVERDICT (primary: K AbsRel, {ARM} / full, mean of the six set ratios): {out['verdict']}")


def main(argc: int, *argv: str) -> int:
    out = analyse(argv[1], argv[2], argv[3])
    report(out)
    if argc > 4:
        json.dump(out, open(argv[4], 'w'), indent=1)
    return 0 if out['verdict'] not in ('SMOKE RUN',) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
