"""Gate S3 analysis (EXPERIMENTAL_PROTOCOL.md section 6 / configs/experiment_E1.json `gate_S3`): paired comparison of the E arms against BOTH B1 and B1x on identical dev frames,
scene-clustered bootstrap, per-seed sign agreement, no-harm and mechanism checks.  Reads the final evaluation of every finished arm; unfinished arms are reported as missing, never imputed."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def load_final(out: Path, arm: str, seed: int, steps: int) -> Optional[Dict]:
    d = Path(out) / 'arms' / f'{arm}_s{seed}'
    if not (d / 'done.json').exists() or json.loads((d / 'done.json').read_text())['state'] != 'completed':
        return None
    p = d / 'evals' / f'step_{steps:06d}.json'
    return json.loads(p.read_text()) if p.exists() else None


def cell_table(rows: List[Dict], regime: str = 'U'):
    """{(dataset, scene, zoom): [abs_rel...]} aggregated to sums/counts per (dataset, scene, zoom)."""
    t = {}
    for r in rows:
        if 'error' in r or not r.get(regime):
            continue
        k = (r['dataset'], r['scene'], r['zoom'])
        a = t.setdefault(k, [0.0, 0])
        a[0] += r[regime]['abs_rel']; a[1] += 1
    return t


def composite(table: Dict, scenes_by_ds: Dict[str, List[str]], zooms: List[float], draw: Optional[Dict[str, List[str]]] = None, only_zoom: Optional[float] = None):
    """GM over datasets of the dataset mean (mean over frames), then mean over zooms.  `draw`: resampled scene list per dataset (with repetitions)."""
    per_zoom = {}
    for z in (zooms if only_zoom is None else [only_zoom]):
        means = {}
        for ds, scenes in (draw or scenes_by_ds).items():
            s, n = 0.0, 0
            for sc in scenes:
                v = table.get((ds, sc, z))
                if v:
                    s += v[0]; n += v[1]
            if n:
                means[ds] = s / n
        per_zoom[z] = float(np.exp(np.mean(np.log(list(means.values()))))) if means else float('nan')
    return float(np.mean(list(per_zoom.values()))), per_zoom


def compare(ta: Dict, tc: Dict, zooms, scenes_by_ds, n_boot=4000, seed=0) -> Dict:
    rng = np.random.default_rng(seed)
    base_a, pz_a = composite(ta, scenes_by_ds, zooms)
    base_c, pz_c = composite(tc, scenes_by_ds, zooms)
    boots = []
    for _ in range(n_boot):
        draw = {ds: list(rng.choice(sc, len(sc), replace=True)) for ds, sc in scenes_by_ds.items()}
        a, _ = composite(ta, scenes_by_ds, zooms, draw); c, _ = composite(tc, scenes_by_ds, zooms, draw)
        boots.append(1 - a / c)
    return {'improvement': 1 - base_a / base_c, 'composite_arm': base_a, 'composite_control': base_c, 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            'per_zoom_improvement': {str(z): 1 - pz_a[z] / pz_c[z] for z in pz_a}, 'boot_samples': boots}


def dataset_worst(ta, tc, zooms, scenes_by_ds):
    out = {}
    for ds in scenes_by_ds:
        sub = {ds: scenes_by_ds[ds]}
        a, _ = composite(ta, sub, zooms); c, _ = composite(tc, sub, zooms)
        out[ds] = a / c - 1
    return out


def zoom_inconsistency(rows):
    v = [abs(r['zoom_delta_log']) for r in rows if r.get('zoom_delta_log') is not None]
    return float(np.mean(v)) if v else None


def write_report(out: Path, exp: Dict, plan: Dict, n_boot: int = 4000) -> Dict:
    out = Path(out)
    steps = exp['tiers'][plan['tier']]['steps']
    arms = [a for a in exp['tiers'][plan['tier']]['arms']]
    seeds = exp['seeds']
    zooms = exp['eval']['zooms']
    data = {(a, s): load_final(out, a, s, steps) for a in arms for s in seeds}
    rep = {'experiment': exp['id'], 'tier': plan['tier'], 'steps': steps, 'completed': {f'{a}_s{s}': bool(v) for (a, s), v in data.items()}, 'arms': {}}
    b0p = out / 'arms' / 'B0' / 'eval_B0.json'
    tables = {k: cell_table(v['rows']) for k, v in data.items() if v}
    any_rows = next((v['rows'] for v in data.values() if v), None)
    if any_rows is None:
        rep['note'] = 'no completed arm'; (out / 'gate_report.json').write_text(json.dumps(rep, indent=1)); return rep
    scenes_by_ds: Dict[str, List[str]] = {}
    for r in any_rows:
        if 'error' not in r:
            scenes_by_ds.setdefault(r['dataset'], [])
            if r['scene'] not in scenes_by_ds[r['dataset']]:
                scenes_by_ds[r['dataset']].append(r['scene'])
    if b0p.exists():
        rows0 = json.loads(b0p.read_text())['rows']
        rep['B0_composite_U'] = composite(cell_table(rows0), scenes_by_ds, zooms)[0]
    rep['failures_in_final_evals'] = {f'{a}_s{s}': v['summary']['n_errors'] for (a, s), v in data.items() if v}
    gate = exp['gate_S3']
    for arm in [a for a in arms if a.startswith('E')]:
        res = {'vs': {}, 'pass': None}
        ok = True
        for ctrl in ('B1', 'B1x'):
            per_seed = {}
            for s in seeds:
                if (arm, s) in tables and (ctrl, s) in tables:
                    c = compare(tables[(arm, s)], tables[(ctrl, s)], zooms, scenes_by_ds, n_boot, seed=s)
                    per_seed[s] = c
                else:
                    per_seed[s] = None
            have = [s for s in seeds if per_seed[s]]
            if len(have) < len(seeds):
                ok = None
            mean_imp = float(np.mean([per_seed[s]['improvement'] for s in have])) if have else None
            # seed-pooled interval: same scene draws for every seed (paired), mean over seeds
            ci = None
            if have:
                bs = np.mean([per_seed[s]['boot_samples'] for s in have], axis=0)
                ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            signs = {s: (per_seed[s]['improvement'] > 0) for s in have}
            crit = {'improvement_ge_2pct': mean_imp is not None and mean_imp >= 0.02, 'ci_excludes_0': ci is not None and ci[0] > 0, 'same_sign_in_all_seeds': len(set(signs.values())) == 1 and len(have) == len(seeds)}
            z1 = [per_seed[s]['per_zoom_improvement']['1.0'] for s in have]
            crit['no_harm_zoom1_gt_minus1pct'] = bool(z1) and float(np.mean(z1)) >= -0.01
            worst = [dataset_worst(tables[(arm, s)], tables[(ctrl, s)], zooms, scenes_by_ds) for s in have]
            crit['no_dataset_worse_than_3pct'] = bool(worst) and all(max(w.values()) <= gate['no_family_worse_than'] for w in worst)
            if ctrl == 'B1':
                inc = []
                for s in have:
                    a_, c_ = zoom_inconsistency(data[(arm, s)]['rows']), zoom_inconsistency(data[('B1', s)]['rows'])
                    if a_ is not None and c_:
                        inc.append(1 - a_ / c_)
                res['mechanism_H2_zoom_inconsistency_reduction_vs_B1'] = float(np.mean(inc)) if inc else None
                crit['H2_reduction_ge_25pct'] = bool(inc) and float(np.mean(inc)) >= 0.25
            res['vs'][ctrl] = {'improvement_seed_mean': mean_imp, 'ci95_seed_pooled': ci, 'per_seed': {str(s): ({k: v for k, v in per_seed[s].items() if k != 'boot_samples'} if per_seed[s] else None) for s in seeds},
                               'criteria': crit}
            if not all(crit.values()):
                ok = False if ok is not None else None
        res['pass'] = ok
        rep['arms'][arm] = res
    ctrl_effect = {}
    for s in seeds:
        if ('B1', s) in tables and 'B0_composite_U' in rep:
            ctrl_effect[str(s)] = 1 - composite(tables[('B1', s)], scenes_by_ds, zooms)[0] / rep['B0_composite_U']
    rep['B1_vs_B0_improvement_by_seed'] = ctrl_effect
    rep['caveat'] = gate['caveat']
    (out / 'gate_report.json').write_text(json.dumps(rep, indent=1, default=float))
    lines = [f'# Gate S3 report - {exp["id"]} (tier {plan["tier"]}, {steps} steps)', '', f'**Caveat:** {gate["caveat"]}', '']
    lines.append(f'B0 (pretrained) composite raw AbsRel (U): {rep.get("B0_composite_U")}  | B1 vs B0 improvement by seed: {ctrl_effect}')
    for arm, r in rep['arms'].items():
        lines.append(f'\n## {arm}: gate {"PASS" if r["pass"] else "FAIL" if r["pass"] is False else "INCOMPLETE"}')
        for ctrl, v in r['vs'].items():
            lines.append(f'- vs {ctrl}: seed-mean improvement {v["improvement_seed_mean"]}, 95 % CI {v["ci95_seed_pooled"]}, criteria {v["criteria"]}')
        lines.append(f'- zoom-inconsistency reduction vs B1: {r.get("mechanism_H2_zoom_inconsistency_reduction_vs_B1")}')
    (out / 'gate_report.md').write_text('\n'.join(lines) + '\n')
    return rep


def main(argc: int, *argv: str) -> int:
    out = Path(argv[1])
    exp = json.loads(Path(argv[2]).read_text())
    plan = json.loads((out / 'plan.json').read_text())
    r = write_report(out, exp, plan)
    print(json.dumps({k: v for k, v in r.items() if k != 'arms'}, indent=1, default=float))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
