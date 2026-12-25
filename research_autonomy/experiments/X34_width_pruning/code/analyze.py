"""X34 verdict (RULES.md section 5) from records.jsonl and control.json alone. CPU only.
The verdict is read on the distilled arms (equal recipe, DISTILL_RECIPE.md); the same computation on the untrained arms is description.
Reuses X32's loader, completeness rule, drive-clustered bootstrap and bad-pixel fraction (x32_analyze_copy.py, verbatim).
usage: python analyze.py <out dir> [<verdict json>]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32_analyze_copy as AN  # noqa: E402

PROTO = ('protocol: KITTI held-out 200 photos / 21 drives of 2011-09-26 (X32 split); MoGe benchmark cut 750x375; 3600 tokens; fp32; '
         'raw metric depth, no alignment; K = true intrinsics given, U = intrinsics unknown; "+KD" = distilled on the 7 calibration drives '
         '(KITTI; flatters a KITTI test)')
KD = dict(name='distilled (PRIMARY)', X='W-F+KD', C='W-U+KD', D='W-D+KD', E=('W-R0+KD', 'W-R1+KD', 'W-R2+KD'))
NT = dict(name='no training (description, X32 floor)', X='W-F', C='W-U', D='W-D', E=('W-R0', 'W-R1', 'W-R2'))
NEED = ('full', 'W-F+KD', 'W-U+KD', 'W-R0+KD')
PRIMARY = 'K_absrel'
PAIRS = (('W-S', 'W-U', 'ranking at uniform allocation: Fisher saliency minus magnitude'),
         ('W-F', 'W-S', 'allocation with Fisher saliency: Fisher allocation minus uniform'),
         ('W-G', 'W-F', 'global saliency ranking minus W-F'),
         ('W-F0', 'W-F', 'W-F without minus with mean compensation'),
         ('W-U0', 'W-U', 'W-U without minus with mean compensation'),
         ('W-C', 'W-U', 'LS-repair (CORP-like) minus W-U'),
         ('W-F', 'W-C', 'W-F minus LS-repair (CORP-like), no training'),
         ('W-F+KD', 'W-C+KD', 'W-F minus LS-repair (CORP-like), distilled'),
         ('W-C+KD', 'W-U+KD', 'LS-repair (CORP-like) minus W-U, distilled'))


def family(R, ids, bt, fam, control_ok, metric):
    """X32's family logic: conditions 1-3, the informative floor, and the outcome. W-R seeds and W-D may be missing (time limit)."""
    x = {a: np.array([R[a][i][metric] for i in ids]) for a in R}
    mean = {a: float(v.mean()) for a, v in x.items()}
    Xa, C, D = fam['X'], fam['C'], fam['D']; E = [e for e in fam['E'] if e in R]; has_d = D in R
    Ebar = np.mean([x[e] for e in E], axis=0)
    wreck_c = mean[C] >= AN.WRECK_RATIO*mean['full'] or AN.bad_frac(R, C, ids, metric[0]) > AN.WRECK_BAD
    wreck_profile = min([mean[Xa]]+[mean[e] for e in E]) >= AN.WRECK_RATIO*mean['full']
    informative = not (wreck_c or wreck_profile)
    rel = 1-mean[Xa]/mean[C]; rel_ci = AN.ci(1-bt.means(x[Xa])/bt.means(x[C]))
    dc, dc_ci = (mean[D]-mean[C], AN.ci(bt.means(x[D])-bt.means(x[C]))) if has_d else (None, None)
    xe = mean[Xa]-float(Ebar.mean()); xe_ci = AN.ci(bt.means(x[Xa])-bt.means(Ebar))
    de, de_ci = (mean[D]-float(Ebar.mean()), AN.ci(bt.means(x[D])-bt.means(Ebar))) if has_d else (None, None)
    beats_c = rel >= 0.10 and rel_ci[0] > 0
    d_worse = bool(has_d and dc_ci[0] > 0)
    beyond = mean[Xa] < min(mean[e] for e in E) and xe_ci[1] < 0
    within_noise = xe_ci[1] >= 0
    passes = informative and beats_c and d_worse and beyond
    if not control_ok:
        v = 'CONTROL FAILED'
    elif wreck_profile and not wreck_c:
        v = 'NEITHER (profile wrecks, uniform does not)'     # W-F loses to W-U plainly; the allocation test compares wrecked models
    elif wreck_profile:
        v = 'UNINFORMATIVE'
    elif wreck_c:
        v = 'KILL' if within_noise else 'UNINFORMATIVE (W-U wrecked)'   # F vs R stays decidable; beating a wrecked W-U is no pass
    elif passes:
        v = 'PASS'
    elif within_noise:
        v = 'KILL'
    else:
        v = 'NEITHER'
    return dict(family=fam['name'], verdict=v, informative=informative, wrecked_uniform=wreck_c, wrecked_profile=wreck_profile,
                U_over_full=mean[C]/mean['full'], U_bad_frac=AN.bad_frac(R, C, ids, metric[0]), rel_vs_U=rel, rel_vs_U_ci=rel_ci, beats_U=beats_c,
                D_present=has_d, D_minus_U=dc, D_minus_U_ci=dc_ci, D_worse=d_worse, R_seeds={e: mean[e] for e in E}, F_minus_Rbar=xe,
                F_minus_Rbar_ci=xe_ci, beyond_R=beyond, within_noise_of_R=within_noise, D_minus_Rbar=de, D_minus_Rbar_ci=de_ci,
                brief_literal_pass=bool(beats_c and d_worse), control_ok=control_ok)


def describe(R, ids, bt, metric):
    x = {a: np.array([R[a][i][metric] for i in ids]) for a in R}
    mean = {a: float(v.mean()) for a, v in x.items()}
    desc = {}
    for a, b, what in PAIRS:
        if a in x and b in x:
            desc[f'{a} - {b}'] = dict(what=what, diff=mean[a]-mean[b], ci=AN.ci(bt.means(x[a])-bt.means(x[b])))
    for a in x:
        if a != 'full':
            desc[f'{a} / full'] = dict(ratio=mean[a]/mean['full'], ci=AN.ci(bt.means(x[a])/bt.means(x['full'])))
    for a in sorted(x):
        if a.startswith('W-') and a+'+KD' in x:
            num = bt.means(x[a])-bt.means(x[a+'+KD']); den = bt.means(x[a])-bt.means(x['full'])
            desc[f'recovery {a}'] = dict(value=(mean[a]-mean[a+'+KD'])/(mean[a]-mean['full']), ci=AN.ci(num/den))
    for tag, pick in (('best_no_training', lambda a: a.startswith('W-') and not a.endswith('+KD')), ('best_distilled', lambda a: a.endswith('+KD'))):
        cand = [a for a in x if pick(a)]
        if cand:
            best = min(cand, key=lambda a: mean[a]); r_ci = AN.ci(bt.means(x[best])/bt.means(x['full']))
            e = dict(arm=best, over_full=mean[best]/mean['full'], over_full_ci=r_ci, little_loss=bool(r_ci[1] <= AN.LITTLE_LOSS))
            if 'ViT-B' in x:
                e.update(minus_ViT_B=mean[best]-mean['ViT-B'], minus_ViT_B_ci=AN.ci(bt.means(x[best])-bt.means(x['ViT-B'])))
            desc[tag] = e
    return desc


def main(argc: int, *argv: str) -> int:
    d = argv[1]
    R0, skipped = AN.load(os.path.join(d, 'records.jsonl'))
    R, dropped, ids = AN.complete(R0)
    if skipped or dropped:
        print(f'lines skipped (did not parse): {skipped}; arms dropped (incomplete): {dropped}')
    missing = [a for a in NEED if a not in R]
    if missing:
        print('NOT DECIDED: verdict-bearing arms missing or incomplete:', missing); return 2
    ctrl = json.load(open(os.path.join(d, 'control.json')))
    bt = AN.Boot([R['full'][i]['place'] for i in ids]); ok = bool(ctrl['passed'])
    res = {m: dict(primary=family(R, ids, bt, KD, ok, m), no_training=family(R, ids, bt, NT, ok, m), description=describe(R, ids, bt, m))
           for m in (PRIMARY, 'U_absrel')}
    res.update(skipped_lines=skipped, dropped_arms=dropped, control=ctrl)
    for a in R:
        res.setdefault('dref_K', {})[a] = float(np.nanmean([R[a][i].get('K_dref', np.nan) for i in ids])) if any('K_dref' in R[a][i] for i in ids) else float('nan')
        for c in 'UK':
            res.setdefault('abs_e', {})[f'{a}_{c}'] = float(np.mean([abs(R[a][i][f'{c}_e']) for i in ids]))
            res.setdefault('bad_frac', {})[f'{a}_{c}'] = AN.bad_frac(R, a, ids, c)
            res.setdefault('mean', {})[f'{a}_{c}'] = float(np.mean([R[a][i][f'{c}_absrel'] for i in ids]))
    r3 = lambda v: np.round(v, 4).tolist() if v is not None else None
    print(PROTO)
    print(f"planted control: {'PASSED' if ok else 'FAILED'} (unit ranks {ctrl['unit_ranks']}, head ranks {ctrl['head_ranks']})")
    print(f"{'arm':8s} {'AbsRel K':>9s} {'AbsRel U':>9s} {'|e| K':>7s} {'|e| U':>7s} {'bad K':>7s} {'bad U':>7s} {'dref K':>7s}")
    for a in R:
        print(f"{a:8s} {res['mean'][a+'_K']:9.4f} {res['mean'][a+'_U']:9.4f} {res['abs_e'][a+'_K']:7.4f} {res['abs_e'][a+'_U']:7.4f} "
              f"{res['bad_frac'][a+'_K']:7.4f} {res['bad_frac'][a+'_U']:7.4f} {res['dref_K'][a]:7.4f}")
    for m in (PRIMARY, 'U_absrel'):
        print(f'\n[{m}] ({"PRIMARY metric" if m == PRIMARY else "secondary metric, description only"}; true camera '
              f'{"given (K)" if m[0] == "K" else "not given (U)"}; {PROTO})')
        for part in ('primary', 'no_training'):
            v = res[m][part]
            print(f"  {v['family']}: informative={v['informative']} (U/full {v['U_over_full']:.2f}, bad {v['U_bad_frac']:.4f}, profile wrecked "
                  f"{v['wrecked_profile']}); rel F vs U {v['rel_vs_U']:+.3f} {r3(v['rel_vs_U_ci'])} beats_U={v['beats_U']}; D present {v['D_present']}, "
                  f"D-U {r3(v['D_minus_U'])} {r3(v['D_minus_U_ci'])} D_worse={v['D_worse']}; F-mean(R) {v['F_minus_Rbar']:+.4f} {r3(v['F_minus_Rbar_ci'])} "
                  f"R seeds {r3(list(v['R_seeds'].values()))} beyond_R={v['beyond_R']} within_noise={v['within_noise_of_R']}; "
                  f"brief-literal pass={v['brief_literal_pass']}; D-mean(R) {r3(v['D_minus_Rbar'])} {r3(v['D_minus_Rbar_ci'])} -> {v['verdict']}")
        for k, e in res[m]['description'].items():
            print(f'  description: {k}: ' + ', '.join(f'{kk} {r3(vv) if isinstance(vv, (float, list)) else vv}' for kk, vv in e.items()))
    print(f"\nVERDICT (primary: distilled arms, {PRIMARY}): {res[PRIMARY]['primary']['verdict']}; "
          f"no-training read (description): {res[PRIMARY]['no_training']['verdict']}")
    if argc > 2:
        json.dump(res, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
