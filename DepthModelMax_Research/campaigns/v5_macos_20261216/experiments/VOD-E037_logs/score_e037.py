"""VOD-E037 (Amendment 37): paired reads from saved rows only (no model is loaded).

Usage (repository root, globalEnv): python -B score_e037.py OUT.json [--gate g37a.json]     (OUT.json must not exist)

Registered: H37a (U raw, u500 - HYB221), the secondaries (K raw, U oracle), H37b (U raw, E037 u250 - E032 u250).
Differences are 100 x log(AbsRel_a / AbsRel_b), averaged with equal family weights; negative means a is better.
Common mask: pixels where every row of the table has a finite positive depth. Two tables: main (E037 rows, HYB221, ViT-L,
ViT-B) and h37b (E037 u250, E032 u250, HYB221). E032 ran under an older code identity, so every h37b comparison is also
made from each row's own per_image.csv, only if all coverages are 1.0; if E032's dumps are gone that route decides.
A comparison with fewer than 104 scored frames gives no verdict.
"""
import argparse
import json
import sys
from pathlib import Path

X = Path('DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
N, E32 = 'VOD-E037_hyb221_heal_gt', 'VOD-E032_hyb221_heal_heads_tielr'
HYB = 'hyb221pkg'
DRAWS, SEED, TOK, FRAMES = 10000, 20261224, 1200, 104
PARAM_CAP = 248_176_158
HEADS = 26_532_904                          # frozen MoGe-2 ViT-L neck and heads (headfit.VITL_HEADS)
NO_AV2 = ('ARKitScenes', 'Taskonomy')
READS = ('U|raw_absrel', 'K|raw_absrel', 'U|oracle_absrel', 'K|oracle_absrel')


def row_paths(x: Path) -> dict:
    r = x / N / 'harness_reads'
    out = {f'{N}@u{s:04d}': r / f'{N}@u{s:04d}_dev' for s in (0, 250, 500)}
    out.update({HYB: x / 'VOD-E034_g34b_device' / 'hyb221pkg_dev', 'vitl': r / 'L1200_dev', 'vitb': r / 'B1200_dev',
                f'{E32}@u0250': x / E32 / 'harness_reads' / f'{E32}@u0250_dev'})
    return {k: p / 'per_image.csv' for k, p in out.items()}


def verdict(c: dict) -> str:
    """supported iff UB < 0, refuted iff LB > 0, else inconclusive."""
    if c.get('status') != 'ok' or c.get('n_frames') != FRAMES or c.get('ub95_lp') is None:
        return 'not estimable'
    return 'supported' if c['ub95_lp'] < 0 else 'refuted' if c['lb95_lp'] > 0 else 'inconclusive'


def lp(v):
    return None if v is None else 100 * v


def compare(HA, A, a: str, b: str, read: str) -> dict:
    mode, metric = read.split('|')
    c = HA.compare_table(A, ((a, TOK, 'dev_select'), mode), ((b, TOK, 'dev_select'), mode), metric, DRAWS, SEED)
    p = c['pooled']
    return dict(status=p.get('status'), point_lp=lp(p.get('point')), lb95_lp=lp(p.get('lb95')),
                ub95_lp=lp(p.get('ub95')), se_lp=lp(p.get('se')),
                n_frames=sum(r.get('n_frames', 0) for r in c['families'].values() if r['status'] == 'ok'),
                per_family={f: {k: lp(r['log_ratio'].get(k)) for k in ('point', 'lb95', 'ub95')}
                            for f, r in c['families'].items() if r['status'] == 'ok'})


def use_rule(h37a: str, k_raw: dict, u_oracle: dict, params) -> dict:
    """Amendment 37 section 8."""
    checks = dict(h37a_supported=h37a == 'supported',
                  k_raw_ub=k_raw['ub95_lp'] is not None and k_raw['ub95_lp'] <= 3,
                  u_oracle_ub=u_oracle['ub95_lp'] is not None and u_oracle['ub95_lp'] <= 2,
                  params=params is not None and params <= PARAM_CAP)
    drop = h37a == 'refuted' or (u_oracle['lb95_lp'] is not None and u_oracle['lb95_lp'] > 0)
    use = 'development lead' if all(checks.values()) else (
        'do not carry this target form into the GPU recipe unchanged; HYB221 stays the lead' if drop else
        'HYB221 stays the lead; Mac healing on these 132 frames stops')
    return dict(checks=checks, total_params=params, use=use)


def total_params(row: Path):
    p = row.parent / 'identity.json'
    d = json.loads(p.read_text()) if p.is_file() else {}
    n = ((d.get('row_identity') or {}).get('identity') or {}).get('backbone_params')
    return None if n is None else int(n) + HEADS


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path)
    ap.add_argument('--gate', type=Path, default=X / 'VOD-E037_logs' / 'g37a.json')
    a = ap.parse_args(argv[1:])
    if a.out.exists():
        raise SystemExit(f'{a.out} exists; results are never overwritten')
    sys.path.insert(0, '.')
    from research_reset.vodepth import harness as HA, teacher_eval as TE
    paths = row_paths(X)
    u0, u250, u500 = (f'{N}@u{s:04d}' for s in (0, 250, 500))
    e32 = f'{E32}@u0250'
    gate = json.loads(a.gate.read_text())['verdict']
    if gate not in ('pass', 'pass_e032_not_matched'):
        raise SystemExit(f'{a.gate}: G37a {gate}')

    def table(labels, mask, families=None):
        ps = [paths[k] for k in labels]
        rows = TE.read_rows(ps)
        if {r['model'] for r in rows} != set(labels):
            raise SystemExit(f'row labels {sorted({r["model"] for r in rows})} != {sorted(labels)}')
        if mask == 'own' and any(r['status'] != 'ok' or float(r['coverage']) != 1.0 for r in rows):
            return None
        return TE.Analysis(rows, {}, TE.run_meta(ps), mask, 'frame', families=families, min_pixels=TE.MIN_PIXELS,
                           need_curve=lambda key, mode: False)

    A = table([u0, u250, u500, HYB, 'vitl', 'vitb'], 'common')
    res = dict(registration='VOD-PREREG Amendment 37', gate_g37a=gate, draws=DRAWS, seed=SEED,
               frames_excluded_main=A.common_excluded, comparisons={}, h37b={}, focal={}, levels={})
    pairs = [(u500, HYB), (u250, HYB), (u500, u250), (u500, u0), (u500, 'vitl'), (u500, 'vitb'), (HYB, 'vitl'),
             (HYB, 'vitb')]
    for p, q in pairs:
        for read in READS:
            res['comparisons'][f'{p} - {q}|{read}'] = compare(HA, A, p, q, read)
    primary = res['comparisons'][f'{u500} - {HYB}|U|raw_absrel']
    k_raw = res['comparisons'][f'{u500} - {HYB}|K|raw_absrel']
    u_or = res['comparisons'][f'{u500} - {HYB}|U|oracle_absrel']
    res['H37a'] = verdict(primary)
    res['secondary'] = {'K raw': verdict(k_raw), 'U oracle': verdict(u_or)}
    res['use'] = use_rule(res['H37a'], k_raw, u_or, total_params(paths[u500]))

    trio = [u250, e32, HYB]
    for mask in ('common', 'own'):
        for fams, name in ((None, 'all'), (NO_AV2, 'without Argoverse2')):
            try:
                B = table(trio, mask, fams)
            except FileNotFoundError as e:
                B, why = None, str(e)
            else:
                why = 'a frame has coverage below 1.0 or failed'
            if B is None or (mask == 'common' and B.common_excluded):
                res['h37b'][f'{mask}|{name}'] = dict(status=why if B is None else f'excluded: {B.common_excluded}')
                continue
            res['h37b'][f'{mask}|{name}'] = {f'{p} - {q}|U|raw_absrel': compare(HA, B, p, q, 'U|raw_absrel')
                                            for p, q in ((u250, e32), (u250, HYB), (e32, HYB))}
    key = f'{u250} - {e32}|U|raw_absrel'
    route = next((m for m in ('common', 'own') if key in res['h37b'][f'{m}|all']), None)
    res['H37b'] = dict(route=route, verdict=verdict(res['h37b'][f'{route}|all'][key]) if route else 'not estimable',
                       status='registered' if gate == 'pass' else 'descriptive: E032 is not a matched control (G37a)')

    for label in (u0, u250, u500, HYB, 'vitl', 'vitb', e32):       # each row's own per_image.csv
        rows = [r for r in TE.read_rows([paths[label]]) if r['mode'] == 'U' and r['status'] == 'ok']
        fam = {f: [r['focal_log_err'] for r in rows if r['family'] == f] for f in sorted({r['family'] for r in rows})}
        res['focal'][label] = {f: dict(mean=sum(v) / len(v), mean_abs=sum(map(abs, v)) / len(v), n=len(v))
                               for f, v in fam.items()}
    for label in (u0, u250, u500, HYB, 'vitl', 'vitb'):
        for read in READS:
            mode, metric = read.split('|')
            rows = A.ok((label, TOK, 'dev_select'), mode).values()
            per = {}
            for f in sorted({r['family'] for r in rows}):
                v = [r[metric] for r in rows if r['family'] == f]
                per[f] = sum(v) / len(v)
            res['levels'][f'{label}|{read}'] = dict(mean=sum(per.values()) / len(per), per_family=per, n=len(rows))

    with open(a.out, 'x') as fh:
        json.dump(res, fh, indent=1)
    show = dict(res['comparisons'])
    for t, d in res['h37b'].items():
        show.update({f'[{t}] {k}': v for k, v in d.items()} if 'status' not in d else {f'[{t}]': d})
    for k, v in show.items():
        k = k.replace('VOD-', '').replace('_hyb221_heal_gt', '').replace('_hyb221_heal_heads_tielr', '')
        if v.get('point_lp') is None:
            print(f'{k}: {v["status"]}')
            continue
        fams = ' '.join(f'{f[:4]} {d["point"]:+.2f}' for f, d in v['per_family'].items())
        ci = '[no bounds]' if v['ub95_lp'] is None else f'[{v["lb95_lp"]:+.2f}, {v["ub95_lp"]:+.2f}]'
        print(f'{k:75s} {v["point_lp"]:+6.2f} {ci}  {fams}  n={v["n_frames"]}')
    for k, d in res['focal'].items():
        print(f'mean log focal error {k:40s} ' + ' '.join(f'{f} {v["mean"]:+.4f}' for f, v in d.items()))
    print('H37a', res['H37a'], '| secondary', res['secondary'], '| H37b', res['H37b'])
    print('use:', res['use'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
