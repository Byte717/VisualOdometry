"""VOD-E036 (Amendment 36): paired reads from saved rows only (no model is loaded).

Usage (repo root, globalEnv): python -B <this file> OUT.json STEP [STEP ...]     (steps of E036 rows, e.g. 0 250)
Common mask over the E036 rows and both teacher controls. The E022 b2 rows have no per-pixel dumps left, so the
E036-vs-b2 difference uses each row's own per_image.csv and is refused unless every frame has coverage 1.0.
"""
import json
import sys
from pathlib import Path

X = Path('DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
N = 'VOD-E036_wridge_heal_long'
B2 = 'VOD-E022_b2_heal_width_heads'
DRAWS, SEED, TOK = 10000, 20261224, 1200


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, '.')
    from research_reset.vodepth import harness as HA, teacher_eval as TE
    out, steps = Path(argv[1]), [int(s) for s in argv[2:]]
    reads = X / N / 'harness_reads'
    labels = [f'{N}@u{s:04d}' for s in steps]
    paths = [reads / 'L1200_dev' / 'per_image.csv', reads / 'B1200_dev' / 'per_image.csv']
    paths += [reads / f'{lab}_dev' / 'per_image.csv' for lab in labels]
    A = TE.Analysis(TE.read_rows(paths), None, TE.run_meta(paths), 'common', 'frame', min_pixels=TE.MIN_PIXELS,
                    need_curve=lambda key, mode: False)
    km = lambda lab, mode: ((lab, TOK, 'dev_select'), mode)  # noqa: E731
    pairs = [(lab, ref) for lab in labels for ref in ('vitl', 'vitb')] + [('vitl', 'vitb')]
    pairs += [(b, a) for i, a in enumerate(labels) for b in labels[i + 1:]]
    res = {'steps': steps, 'mask': 'common', 'frames_excluded': len(A.common_excluded), 'comparisons': {},
           'levels': {}}
    for a, b in pairs:
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'oracle_absrel'):
                c = HA.compare_table(A, km(a, mode), km(b, mode), metric, DRAWS, SEED)
                p = c['pooled']
                res['comparisons'][f'{a} vs {b}|{mode}|{metric}'] = {
                    'status': p.get('status'), 'point_lp': None if p.get('point') is None else 100 * p['point'],
                    'lb95_lp': None if p.get('lb95') is None else 100 * p['lb95'],
                    'ub95_lp': None if p.get('ub95') is None else 100 * p['ub95'],
                    'per_family_lp': {f: (100 * r['log_ratio']['point'] if r['status'] == 'ok' else None)
                                      for f, r in c['families'].items()}}
    # levels: equal mean of the three family means, frame weighted, from the common-mask frame data
    for lab in ['vitl', 'vitb'] + labels:
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'oracle_absrel'):
                rows = A.ok(*km(lab, mode))
                fams = sorted({r['family'] for r in rows.values()})
                per = {f: sum(r[metric] for r in rows.values() if r['family'] == f)
                       / sum(1 for r in rows.values() if r['family'] == f) for f in fams}
                res['levels'][f'{lab}|{mode}|{metric}'] = {'mean': sum(per.values()) / len(per), 'per_family': per,
                                                           'n': len(rows)}
    # E036 vs E022 b2 at the shared steps, own-mask per_image values
    for s in [s for s in steps if s in (0, 250)]:
        a_lab, b_lab = f'{N}@u{s:04d}', f'{B2}@u{s:04d}'
        p2 = [reads / f'{a_lab}_dev' / 'per_image.csv', X / B2 / 'harness_reads' / f'{b_lab}_dev' / 'per_image.csv']
        rows = TE.read_rows(p2)
        if any(r['status'] != 'ok' or float(r['coverage']) != 1.0 for r in rows):
            res['comparisons'][f'{a_lab} vs {b_lab}'] = {'status': 'refused: coverage below 1.0 or failed frames'}
            continue
        A2 = TE.Analysis(rows, {}, TE.run_meta(p2), 'own', 'frame', min_pixels=TE.MIN_PIXELS,
                         need_curve=lambda key, mode: False)
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'oracle_absrel'):
                c = HA.compare_table(A2, km(a_lab, mode), km(b_lab, mode), metric, DRAWS, SEED)
                p = c['pooled']
                res['comparisons'][f'{a_lab} vs {b_lab}|{mode}|{metric}'] = {
                    'status': p.get('status'), 'point_lp': None if p.get('point') is None else 100 * p['point'],
                    'lb95_lp': None if p.get('lb95') is None else 100 * p['lb95'],
                    'ub95_lp': None if p.get('ub95') is None else 100 * p['ub95']}
    if out.exists():
        raise SystemExit(f'{out} exists; results are never overwritten')
    out.write_text(json.dumps(res, indent=1))
    for k, v in res['comparisons'].items():
        if v.get('point_lp') is not None and ('raw_absrel' in k or 'oracle' in k and '|U|' in k):
            print(f"{k.replace('VOD-', ''):95s} {v['point_lp']:+7.2f} [{v['lb95_lp']:+7.2f}, {v['ub95_lp']:+7.2f}]")
        elif v.get('status') != 'ok':
            print(k, v['status'])
    for k, v in res['levels'].items():
        if 'raw_absrel' in k or '|U|' in k:
            print(f"level {k.replace('VOD-', ''):70s} {v['mean']:.4f} n={v['n']}")
    print('frames excluded from common mask:', res['frames_excluded'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
