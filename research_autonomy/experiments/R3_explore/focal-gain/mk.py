"""Write RESULT.md and result.json from result_dev.json and result_judge.json."""
import json
D, J = (json.load(open(f'result_{h}.json')) for h in ('dev', 'judge'))
c, d, a = (J[k] for k in ('camera-3', 'driver-5', 'architecture-3'))
S = lambda X, k: X['scores'][k]


def row(X, k, label=None):
    r = S(X, k); m = r['macro']
    fam = '; '.join(f"{f.replace('ARKitScenes-video', 'ARKit').replace('Argoverse2', 'AV2')} {v['base']:.3f}>{v['new']:.3f}" for f, v in r['families'].items())
    return f"| {label or k} | {m['base']:.4f} | {m['new']:.4f} | {m['gain_pct']:.1f} [{m['ci'][0]:.1f}, {m['ci'][1]:.1f}] | {fam} |"


def table(X, keys):
    return '\n'.join(['| comparison (judge half) | base | new | gain % [95%] | per family, base>new |', '|---|---:|---:|---|---|']+[row(X, k) for k in keys])


def gtab():
    L = ['| model | dev ETH3D / ARKit / AV2 | judge ETH3D / ARKit / AV2 |', '|---|---|---|']
    for m in c['g_by_source']:
        f = lambda X: ' / '.join(f"{v['g']:.2f}" for v in X['camera-3']['g_by_source'][m].values())
        L.append(f'| {m} | {f(D)} | {f(J)} |')
    return '\n'.join(L)


def resp():
    fams = ['ETH3D-indoor', 'ETH3D-outdoor', 'ARKitScenes-video', 'Argoverse2']
    L = ['| model | ETH3D-in | ETH3D-out | ARKit | AV2 |', '|---|---|---|---|---|']
    for m in ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']:
        for g in 'KS':
            if f'{m} {g} {fams[0]}' in c['rerun_response']:
                L.append(f'| {m} {g} | '+' | '.join(f"{v['mean_did']:+.3f} of {v['mean_should']:+.3f} ({v['slope_through_origin']:.2f})" for v in (c['rerun_response'][f'{m} {g} {f}'] for f in fams))+' |')
    return '\n'.join(L)


md = f"""# focal-gain: camera-3, driver-5, architecture-3 (exposed data)

**Question.** When a better focal arrives, how far should depth move, and how far do the models move it?
Method and kill rules: `PLAN.md` (written after dev, before judge). Code: `test.py`. All dev and judge numbers: `result_dev.json`, `result_judge.json`.
|e| = raw metric log-scale error, mean per scene, then family, then over families. Gain > 0 means new is better.

Judge scenes: pack ETH3D indoor 2, outdoor 2, ARKit 10, Argoverse 10 ({J['pack_images']} images); DIMED NYUv2 327, KITTI 14, ETH3D 4, iBims 50, DDAD 500, DIODE 10, HAMMER 3.
Dev scenes: pack 3, 3, 10, 10 ({D['pack_images']} images); DIMED NYUv2 327, KITTI 14, ETH3D 6, iBims 50, DDAD 500, DIODE 10, HAMMER 4.

## How far the rerun moves depth, against what the supplied focal implies
Judge half. "did of should (slope)": mean change in e from the rerun, mean ln(f/f_model) (negated sign convention of a pure geometric shift), and slope through the origin; 1 = full response. K = true focal, S = SfM focal.

{resp()}

Outside Argoverse the reruns move depth by about 0.4 to 0.9 of the geometric amount (UniDepthV2 lowest). On Argoverse MetricAnything, FoundationGeo and MoGe-2 move only 0.06 to 0.3 of it, UniDepthV2 and UniK3D 0.57 to 0.67.

## camera-3: killed
g = slope of no-focal error on the model's own log focal error (how far depth *should* move, estimated across images):

{gtab()}

{table(c, ['true f: gain rule vs frozen', 'true f: rerun vs frozen', 'true f: g=1 vs frozen', 'true f: gain rule vs better of rerun, g=1', 'consensus f: gain rule vs frozen', 'SfM f: gain vs frozen', 'SfM f: g1 vs frozen', 'SfM f: rerun vs frozen'])}

All three kill conditions fire: (1) dev g differs by {D['camera-3']['g_range_over_sources']['foundationgeo']:.2f} (FoundationGeo) and {D['camera-3']['g_range_over_sources']['unidepth_v2']:.2f} (UniDepthV2) between sources; (2) {S(c, 'true f: gain rule vs better of rerun, g=1')['macro']['gain_pct']:.1f}% against a 3% bar; (3) {S(c, 'consensus f: gain rule vs frozen')['macro']['gain_pct']:.1f}% against 3%.
g is poorly identified (the same model changes sign or doubles between halves on ETH3D), so it is not a stable model property here. The leave-one-source-out gains are 0.8 to 1.4, and the plain g=1 shift ties the rerun on the ensemble.
SfM rows: scenes accepted within 10% of the ensemble focal, {c['sfm_images_accepted']} of {J['pack_images']} images; the others keep the baseline. With g=1 and the consensus focal the rule is exactly the baseline.

## driver-5: written kill rule not triggered, but the idea (a fraction beats the full change) is refuted
DIMED, four members, TRUE focal (oracle; not available at deployment). Fraction fitted leaving one set out: {', '.join(f'{k} {v:.2f}' for k, v in d['fraction_lofo'].items())}.
Best fraction within each judge set (diagnostic): {', '.join(f'{k} {v:.2f}' for k, v in d['fraction_best_within_set'].items())}.

{table(d, ['partial vs frozen', 'full vs frozen', 'partial vs full'])}

The {S(d, 'partial vs frozen')['macro']['gain_pct']:.1f}% over the frozen ensemble comes from the true focal; applying all of it is better. HAMMER gets much worse with a true focal under either rule, and the fraction fitted on other sets does not protect it.
Excluded: {d['excluded_no_U']}; images without a K run: {d['no_K_keep_base']}.

## architecture-3: killed
Pack rows are means over MoGe-2, MetricAnything, FoundationGeo of per-image values ("raw" = raw AbsRel, "aligned" = median-aligned AbsRel, "e" = mean |e| of the three, true focal throughout). Low-resolution maps at the truth samples; Argoverse masked ({100*a['masked_av2_point_fraction']:.1f}% of points).

{table(a, ['3 models raw: stretch vs shift', '3 models e: stretch vs shift', '3 models aligned: stretch vs shift', 'moge2 raw: stretch vs shift', 'metricanything_pointmap raw: stretch vs shift', 'foundationgeo raw: stretch vs shift', 'ensemble (approx) e: stretch vs shift', 'bench moge2 e: stretch vs shift', '3 models raw: lambda vs better of 0 and 1'])}

Raw AbsRel gains {S(a, '3 models raw: stretch vs shift')['macro']['gain_pct']:.1f}% against a 5% bar, with the lower interval end at zero (dev: {S(D['architecture-3'], '3 models raw: stretch vs shift')['macro']['gain_pct']:.1f}%). Benchmark |e| is {-S(a, 'bench moge2 e: stretch vs shift')['macro']['gain_pct']:.1f}% worse, inside the 2% allowance. lambda is dropped. The one large effect is |e| on Argoverse, a set these models trained on; DDAD gets worse.

## Caveats
- Both halves are exposed and were used before. Nothing here is evidence for new families.
- Before PLAN.md, a data check (record/map matching and response slopes) read records from both halves; no method was scored there and no setting came from it. The Argoverse mask was fixed from dev only.
- Judge looks (lines in ../judge_log.jsonl): camera-3 1 main + 8 control, driver-5 1 + 2, architecture-3 1 + 17. The dev-half results already showed the outcome of each verdict.
- architecture-3 was not tested as written: benchmark raw AbsRel needs per-pixel predictions (not stored), MetricAnything and FoundationGeo have no predicted focal on benchmarks, and lambda is a log-depth interpolation.
- DIMED ensemble e is the mean of members' median errors, not the median of the averaged map. The same approximation is used in "ensemble (approx)".
- UniDepthV2's stored fov is its own ray estimate even in K and S runs; the supplied SfM focal is read from MetricAnything's S run.
- Intervals are scene bootstraps; ETH3D has 2 judge scenes per family.
"""
open('RESULT.md', 'w').write(md)
json.dump(dict(verdicts={'camera-3': 'killed', 'driver-5': 'inconclusive: written rule not triggered; partial correction is worse than full', 'architecture-3': 'killed'},
               judge=J, dev=D), open('result.json', 'w'), indent=1)
