"""VOD-E034 verdicts (Amendment 34 sections 6-7, Addendum 34.1), derived as VOD-E033 was: pooled two-family points and
one-sided 95% bounds from the harness analysis (comparisons.csv); per-family points from the harness, per-family bounds
from robust.py (frame_mean_lb95 / ub95); H34d from robust.py's pooled median.  lp = 100 ln.  Exclusive inequalities.

Usage: verdicts_e034.py [--repo R] [--analysis DIR] [--robust JSON] [--out DIR] [--e033-analysis DIR]
Writes verdicts.json and verdicts.txt into --out (default: the analysis folder).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from pathlib import Path

import e034lib as L

MARGIN = 3.0         # lp, H34a / H34d / H34e
GUARD = 8.0          # lp, per-family point (H34b and Addendum 34.1 claim rule)


def noninferiority(lb: float, ub: float, margin: float = MARGIN) -> str:
    return 'supported' if ub < margin else 'refuted' if lb > margin else 'inconclusive'


def guardrail(point: float, limit: float = GUARD) -> str:
    return 'pass' if point < limit else 'fail'


def advantage(lb: float, ub: float) -> str:
    return 'supported' if ub < 0 else 'refuted' if lb > 0 else 'inconclusive'


def claim(h34a: str, points: dict) -> bool:
    """Addendum 34.1: H34a supported AND every family's point < +8 lp."""
    return h34a == 'supported' and bool(points) and all(p < GUARD for p in points.values())


def read_comparisons(path: Path) -> list:
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def comparison(rows: list, subject: str, ref: str, mode: str, metric: str = 'raw_absrel') -> dict:
    hit = [r for r in rows if r['read'] == 'main' and r['subject'] == subject and r['ref'] == ref
           and r['mode'] == mode and r['metric'] == metric]
    if len(hit) != 1 or hit[0]['status'] != 'ok':
        raise L.CheckFailed(f'comparison {subject} vs {ref} {mode} {metric}: not exactly one estimable row')
    r = hit[0]
    scale = 100.0 if r['kind'] == 'log_ratio' else 1.0
    families = json.loads(r['families']) if r['families'].startswith('["') else ast.literal_eval(r['families'])
    if sorted(families) != sorted(L.FAMILIES):
        raise L.CheckFailed(f'comparison {subject} vs {ref} {mode} {metric}: families {families}, not the two '
                            'registered ones')
    per = ast.literal_eval(r['per_family'])
    return dict(point=scale * float(r['point']), lb95=scale * float(r['lb95']), ub95=scale * float(r['ub95']),
                se=scale * float(r['se']), unit='lp' if r['kind'] == 'log_ratio' else 'metric units',
                per_family={f: scale * float(v) for f, v in per.items()})


def paired(rows: list, mode: str, subject: str, reference: str) -> dict:
    """family -> group -> [(id, S raw, R raw)] on the common mask, status ok, both rows present."""
    a = {}
    for r in rows:
        if r['mode'] == mode and r['mask'] == 'common' and r['status'] == 'ok' and r['model'] in (subject, reference):
            a.setdefault((r['family'], r['group'], r['id']), {})[r['model']] = float(r['raw_absrel'])
    out = {}
    for (f, g, i), d in sorted(a.items()):
        if subject in d and reference in d:
            out.setdefault(f, {}).setdefault(g, []).append((i, d[subject], d[reference]))
    return out


def family_point(frames: list) -> float:
    """100 ln(mean S / mean R) over frames (the frame-mean statistic)."""
    return 100 * math.log(sum(s for _, s, _ in frames) / sum(r for _, _, r in frames))


def sensitivity(per_image: list, frozen: dict, subject: str = L.LABEL, reference: str = 'vitl') -> dict:
    """Addendum 34.1, descriptive: per-family points restricted to groups of the a1 exposure list."""
    a1 = {f: {e['group'] for e in frozen['families'][f]['order'] if e.get('in_a1_list')} for f in L.FAMILIES}
    out = {}
    for mode in ('U', 'K'):
        data = paired(per_image, mode, subject, reference)
        for f, groups in data.items():
            every = [x for g in groups.values() for x in g]
            only = [x for g, v in groups.items() if g in a1[f] for x in v]
            out.setdefault(mode, {})[f] = dict(
                all_point_lp=family_point(every), all_groups=len(groups), all_frames=len(every),
                a1_point_lp=family_point(only) if only else None,
                a1_groups=sum(g in a1[f] for g in groups), a1_frames=len(only))
    return out


def teacher_tail(per_image: list, factor: float = 3.0) -> dict:
    """Post hoc: frames where R's U raw AbsRel exceeds 3 x its family frame-mean."""
    out = {}
    for f, groups in paired(per_image, 'U', L.LABEL, 'vitl').items():
        frames = [x for g in groups.values() for x in g]
        mean_r = sum(r for _, _, r in frames) / len(frames)
        tail = [x for x in frames if x[2] > factor * mean_r]
        rest = [x for x in frames if not x[2] > factor * mean_r]
        out[f] = dict(n=len(tail), of=len(frames), ids=[i for i, _, _ in tail],
                      mean_s=sum(s for _, s, _ in tail) / len(tail) if tail else None,
                      mean_r=sum(r for _, _, r in tail) / len(tail) if tail else None,
                      point_without_tail_lp=family_point(rest) if rest else None)
    return out


def focal_errors(per_image: list) -> dict:
    a = {}
    for r in per_image:
        if r['mode'] == 'U' and r['mask'] == 'common' and r['status'] == 'ok':
            a.setdefault((r['model'], r['family']), []).append(float(r['focal_log_err']))
    return {f'{m}/{f}': dict(mean=sum(v) / len(v), mean_abs=sum(map(abs, v)) / len(v), frames=len(v))
            for (m, f), v in sorted(a.items())}


def inverse_variance(p1: float, se1: float, p2: float, se2: float) -> dict:
    w1, w2 = 1 / se1 ** 2, 1 / se2 ** 2
    return dict(point=(w1 * p1 + w2 * p2) / (w1 + w2), se=math.sqrt(1 / (w1 + w2)))


def reversed_comparison(c: dict) -> dict:
    """The same read with subject and reference exchanged (log ratio and difference both change sign)."""
    return dict(c, point=-c['point'], lb95=-c['ub95'], ub95=-c['lb95'],
                per_family={f: -v for f, v in c['per_family'].items()})


def derive(comparisons: list, robust: dict, subject: str = L.LABEL, reference: str = 'vitl') -> dict:
    u = comparison(comparisons, subject, reference, 'U')
    k = comparison(comparisons, subject, reference, 'K')
    if (robust['subject'], robust['reference'], robust['mode']) != (subject, reference, 'U') \
            or sorted(robust['families']) != sorted(L.FAMILIES):
        raise L.CheckFailed('robust.py output is not the two-family U read of S vs R')
    per = robust['per_family']
    for f in L.FAMILIES:
        if abs(per[f]['frame_mean'] - u['per_family'][f]) > 1e-6:
            raise L.CheckFailed(f'{f}: robust.py frame-mean {per[f]["frame_mean"]} != harness {u["per_family"][f]}')
    fam = {f: dict(point=u['per_family'][f], lb95=per[f]['frame_mean_lb95'], ub95=per[f]['frame_mean_ub95'],
                   groups=per[f]['groups'], frames=per[f]['frames']) for f in L.FAMILIES}
    ark, av2 = fam['ARKitScenes'], fam['Argoverse2']
    a = noninferiority(u['lb95'], u['ub95'])
    med = robust['pooled']['median']
    d = noninferiority(med['lb95'], med['ub95'])
    points = {f: fam[f]['point'] for f in L.FAMILIES}
    return dict(
        H34a=dict(verdict=a, point=u['point'], lb95=u['lb95'], ub95=u['ub95'], se=u['se'], margin=MARGIN,
                  statement='two-family U raw, S vs R, non-inferiority +3 lp (primary)'),
        H34b=dict(verdict=guardrail(ark['point']), **ark, limit=GUARD,
                  statement='ARKitScenes guardrail: point < +8 lp'),
        H34b_argoverse2_check=dict(verdict=guardrail(av2['point']), point=av2['point'], limit=GUARD),
        H34c=dict(verdict=advantage(av2['lb95'], av2['ub95']), **av2, statement='Argoverse2 advantage: UB < 0'),
        H34d=dict(verdict=d, point=med['point'], lb95=med['lb95'], ub95=med['ub95'], disagrees_with_H34a=d != a,
                  statement='robust companion (two-family median), H34a rule; H34a decides'),
        H34e=dict(verdict=noninferiority(k['lb95'], k['ub95']), point=k['point'], lb95=k['lb95'], ub95=k['ub95'],
                  margin=MARGIN, per_family=k['per_family'], statement='two-family K raw, S vs R, +3 lp'),
        parity_claim=dict(made=claim(a, points), rule='H34a supported AND both family points < +8 lp (Addendum 34.1)',
                          family_points=points))


def text(doc: dict) -> str:
    v = doc['verdicts']
    lines = ['VOD-E034 verdicts (common <= 0.4 MP, 1200 tokens, common mask, raw AbsRel, lp = 100 ln, one-sided 95%)',
             'Exposed groups (cohort-tool flag); MoGe-2 training includes both families; no generalization claim.']
    for key in ('H34a', 'H34b', 'H34c', 'H34d', 'H34e'):
        x = v[key]
        lines.append(f'{key}: {x["verdict"]}  point {x["point"]:+.2f} [LB {x["lb95"]:+.2f}, UB {x["ub95"]:+.2f}]  '
                     f'({x["statement"]})')
    if v['H34d']['disagrees_with_H34a']:
        lines.append('H34d disagrees with H34a (reported; H34a decides).')
    lines.append(f'Argoverse2 point < +8 check: {v["H34b_argoverse2_check"]["verdict"]} '
                 f'({v["H34b_argoverse2_check"]["point"]:+.2f})')
    lines.append(f'Parity claim: {"MADE" if v["parity_claim"]["made"] else "NOT made"} ({v["parity_claim"]["rule"]})')
    for name, label in (('B_vs_R', 'B vs R (sign-reversed R vs B)'), ('S_vs_B', 'S vs B')):
        for mode in ('U', 'K'):
            x = doc['descriptive']['comparisons'].get(f'{name}/{mode}/raw_absrel')
            if x:
                lines.append(f'Descriptive: {label} {mode} raw {x["point"]:+.2f} [LB {x["lb95"]:+.2f}, UB '
                             f'{x["ub95"]:+.2f}]')
    lines.append('Descriptive: a1-list-only sensitivity (Addendum 34.1)')
    for mode, fams in doc['descriptive']['a1_list_only'].items():
        for f, x in fams.items():
            a1 = 'n/a' if x['a1_point_lp'] is None else f'{x["a1_point_lp"]:+.2f}'
            lines.append(f'  {mode} {f}: a1-only {a1} ({x["a1_groups"]} groups) vs all {x["all_point_lp"]:+.2f} '
                         f'({x["all_groups"]} groups)')
    ivw = doc['descriptive'].get('pooled_e033_e034_U')
    if ivw:
        lines.append(f'Descriptive: inverse-variance E033 + E034 two-family U point {ivw["point"]:+.2f} '
                     f'(SE {ivw["se"]:.2f})')
    for f, x in doc['descriptive']['teacher_tail_post_hoc'].items():
        lines.append(f'Post hoc: {f} teacher-failure tail {x["n"]} of {x["of"]} frames')
    for w in doc['warnings']:
        lines.append(f'WARNING: {w}')
    return '\n'.join(lines) + '\n'


def build(analysis: Path, robust_path: Path, frozen: dict, e033_analysis: Path = None) -> dict:
    comps = read_comparisons(Path(analysis) / 'comparisons.csv')
    robust = json.loads(Path(robust_path).read_text())
    with open(Path(analysis) / 'per_image.csv', newline='') as fh:
        per_image = list(csv.DictReader(fh))
    warnings = []
    summary = Path(analysis) / 'summary.json'
    registered = None
    if summary.is_file():
        registered = ((json.loads(summary.read_text()).get('result') or {}).get('settings') or {}).get('registered')
    if registered is not True:
        raise L.Hold(f'harness analysis settings.registered is {registered} ({summary}); no verdict is issued.  A person '
                     'reads its row_deviations and run protocols')
    verdicts = derive(comps, robust)
    other = {}
    for name, (s, r) in {'S_vs_R': (L.LABEL, 'vitl'), 'S_vs_B': (L.LABEL, 'vitb'),
                         'R_vs_B': ('vitl', 'vitb')}.items():
        for mode in ('U', 'K', 'Kc'):
            for metric in ('raw_absrel', 'oracle_absrel'):
                if any(x['subject'] == s and x['ref'] == r for x in comps):
                    other[f'{name}/{mode}/{metric}'] = comparison(comps, s, r, mode, metric)
    for key in [k for k in other if k.startswith('R_vs_B/')]:     # the harness emits only R vs B
        other['B_vs_R/' + key.split('/', 1)[1]] = reversed_comparison(other[key])
    desc = dict(comparisons=other, a1_list_only=sensitivity(per_image, frozen),
                teacher_tail_post_hoc=teacher_tail(per_image), focal_log_errors=focal_errors(per_image))
    if e033_analysis and (Path(e033_analysis) / 'comparisons.csv').is_file():
        old = comparison(read_comparisons(Path(e033_analysis) / 'comparisons.csv'), L.LABEL, 'vitl', 'U')
        new = verdicts['H34a']
        desc['pooled_e033_e034_U'] = inverse_variance(old['point'], old['se'], new['point'], new['se'])
    else:
        warnings.append('E033 comparisons.csv not found: the descriptive pooled point is not computed')
    inputs = {str(p): L.sha256_file(p) for p in (Path(analysis) / 'comparisons.csv', Path(analysis) / 'per_image.csv',
                                                 Path(robust_path))}
    return dict(t=L.now(), experiment=L.EXPERIMENT, verdicts=verdicts, descriptive=desc, warnings=warnings,
                inputs=inputs, units='lp = 100 ln for log ratios')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='verdicts_e034.py')
    ap.add_argument('--repo', default=None)
    ap.add_argument('--analysis', default=None)
    ap.add_argument('--robust', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--e033-analysis', default=None)
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = L.Paths(L.repo_root(a.repo))
        analysis = Path(a.analysis or P.analysis_dir)
        out = Path(a.out or analysis)
        doc = build(analysis, Path(a.robust or P.logs / 'h34d_robust.json'), L.load_frozen(P.frozen),
                    Path(a.e033_analysis or P.e033_analysis))
    except L.Hold as e:
        L.log(f'HOLD: {e}')
        return L.EXIT_HOLD
    except L.CheckFailed as e:
        L.log(f'FAIL: {e}')
        return L.EXIT_FAIL
    L.write_json(out / 'verdicts.json', doc)
    (out / 'verdicts.txt').write_text(text(doc))
    print(text(doc), flush=True)
    return L.EXIT_OK


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
