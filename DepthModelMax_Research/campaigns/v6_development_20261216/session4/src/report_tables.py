"""Collects every number used in V6_REPRESENTATION_LEARNING_REPORT.md into tables/report_tables.md (+ json). Reads only finished runs (DONE) and cached controls."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s4analysis as A

S4 = A.S4
st = json.loads((S4 / 'queue' / 'state.json').read_text())
done = set(st['done'])
out = []
P = out.append


def cfgof(rid):
    return json.loads((A.EXP / rid / 'config.json').read_text())


def mon(rid):
    return [json.loads(l) for l in (A.EXP / rid / 'metrics.jsonl').read_text().splitlines()]


def pct(x, d=1):
    return 'n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{100 * x:+.{d}f}%'


def one(h, key, u):
    return list(h[key].values())[0] if u is None else h[key][u]


# ------------------------------------------------------------------ 1 screening table
P('## T1. Screening on two held-out folds (150 steps; 200-view fixed subset of the held-out family; change vs T0, raw, sampled-pixel AbsRel; seed 0)\n')
P('| run | arm | fold | U | 95% CI (U) | K | aligned AbsRel (U) | SI-geometry (U) | const (U) | T1 (U) | mean applied corr (U) | oracle y* | corr(applied,y*) | U with family-mean correction removed |')
P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
screen = ['S1', 'S1o', 'S2', 'S2b', 'S2c']
for rid in sorted(done):
    c = cfgof(rid)
    if c['scheme'] != 'lofo' or c['cfg']['steps'] != 150 or rid.split('_')[0] not in screen or c['n_eval_views'] != 200:
        continue
    u = c['unit']
    h = A.headline(rid, 300)
    d = A.transfer_diag(rid)[u]
    P(f"| {rid} | {c['arm']} | {u} | {pct(one(h, 'rel_U', u))} | [{pct(h['ci_U'][u][0], 0)}, {pct(h['ci_U'][u][1], 0)}] | {pct(one(h, 'rel_K', u))} | {pct(h['rel_aligned_U'][u])} | {pct(h['rel_si_geom_U'][u])} | "
      f"{pct(h['const_rel_U'][u])} | {pct(h['t1_rel_U'][u])} | {d['mean_applied']:+.3f} | {d['mean_oracle_ystar']:+.3f} | {d['corr']:.2f} | {pct(d['rel_recentred'])} |")
# ------------------------------------------------------------------ seeds
P('\n## T2. T3o seeds (150 steps, same 200-view subsets)\n')
P('| fold | seed 0 | seed 1 | seed 2 | mean | SD |\n|---|---|---|---|---|---|')
for u in ('arkit_ipad', 'av2_ring'):
    vals = []
    for s in (0, 1, 2):
        rid = f'S1o_T3o_lofo_{u}_s0' if s == 0 else f'S1s_T3o_lofo_{u}_s{s}'
        if rid in done:
            h = A.headline(rid, 300); vals.append((h['rel_U'][u], h['rel_K'][u]))
    if len(vals) == 3:
        v = np.array(vals)
        P(f"| {u} U | " + ' | '.join(pct(x) for x in v[:, 0]) + f" | {pct(v[:, 0].mean())} | {100 * v[:, 0].std(ddof=1):.1f} pp |")
        P(f"| {u} K | " + ' | '.join(pct(x) for x in v[:, 1]) + f" | {pct(v[:, 1].mean())} | {100 * v[:, 1].std(ddof=1):.1f} pp |")
# ------------------------------------------------------------------ gates
for tag, arm in (('S3i', 'T3'), ('S3i', 'T3o')):
    p = S4 / 'tables' / f'gate_{tag}_{arm}.json'
    if not p.exists():
        continue
    g = json.loads(p.read_text())
    P(f'\n## T3-{arm}. LOFO-5 (full held-out families, 150 steps, seed 0; "S3i" informational) — gate G, unchanged\n')
    P('| family | groups | T0 AbsRel (U) | model vs T0 (U) [95% CI] | const vs T0 | T1 vs T0 | model vs T0 (K) |\n|---|---|---|---|---|---|---|')
    for f_ in A.ADEQUATE:
        r = g['families'][f_]
        P(f"| {f_} | {r['U']['vs_T0']['n_groups']} | {r['U']['vs_T0']['base']:.4f} | {pct(r['U']['vs_T0']['rel'])} [{pct(r['U']['vs_T0']['ci_lo'], 0)}, {pct(r['U']['vs_T0']['ci_hi'], 0)}] | {pct(r['U']['const_vs_T0']['rel'])} | {pct(r['U']['T1_vs_T0']['rel'])} | {pct(r['K']['vs_T0']['rel'])} |")
    for reg in ('U', 'K'):
        a = g[reg]
        P(f"\n**{reg}**: aggregate vs T0 {pct(a['aggregate_vs_T0']['rel'])} [{pct(a['aggregate_vs_T0']['ci_lo'])}, {pct(a['aggregate_vs_T0']['ci_hi'])}]; constant {pct(a['aggregate_const_vs_T0']['rel'])}; T1 {pct(a['aggregate_T1_vs_T0']['rel'])}; "
          f"model vs constant {pct(a['aggregate_vs_const']['rel'])} [{pct(a['aggregate_vs_const']['ci_lo'])}, {pct(a['aggregate_vs_const']['ci_hi'])}]; criteria " + ', '.join(f"{k.split('_')[0]}={'pass' if v['pass'] else 'FAIL'}" for k, v in a['criteria'].items() if isinstance(v, dict)) + f"; **gate {'PASS' if a['gate_pass'] else 'FAIL'}**")
# ------------------------------------------------------------------ in-dist, within-SUN, LODO
P('\n## T4. In-distribution reference (train bucket of all families -> dev bucket), 150 steps\n')
P('| arm | regime | per-family change vs T0 (dev) | aggregate over dev families with >=20 groups |\n|---|---|---|---|')
for rid in ('S1i_T3_indist_all_s0', 'S1i_T2_indist_all_s0'):
    if rid in done:
        t = A.run_table(rid, n_boot=300, with_controls=False)
        for reg in ('U', 'K'):
            rows, agg = t[reg]
            P(f"| {cfgof(rid)['arm']} | {reg} | " + ', '.join(f"{f_.replace('sun_', '').replace('arkit_ipad', 'ark').replace('av2_ring', 'av2')} {pct(r['rel'], 0)}" for f_, r in rows.items()) + f" | {pct(agg['adequate']['rel'])} [{pct(agg['adequate']['ci_lo'])}, {pct(agg['adequate']['ci_hi'])}] |")
P('\n## T5. Within-SUN sensor holdouts (fit = other SUN RGB-D sensors only) and dataset holdout\n')
P('| run | held out | fit views | U [CI] | K |\n|---|---|---|---|---|')
for rid in sorted(done):
    c = cfgof(rid)
    if c['scheme'] == 'lofosun':
        h = A.headline(rid, 300); u = c['unit']
        P(f"| {rid} | {u} | {c['n_fit_views']} | {pct(h['rel_U'][u])} [{pct(h['ci_U'][u][0], 0)}, {pct(h['ci_U'][u][1], 0)}] | {pct(h['rel_K'][u])} |")
for rid in sorted(done):
    c = cfgof(rid)
    if c['scheme'] == 'lodo':
        t = A.run_table(rid, n_boot=500)
        for reg in ('U', 'K'):
            rows, agg = t[reg]; crow = t[f'const_{reg}'][0]
            P(f"| {rid} ({reg}) | dataset {c['unit']} | {c['n_fit_views']} | " + ', '.join(f"{f_} {pct(r['rel'], 0)} (const {pct(crow[f_]['rel'], 0)}, {r['n_groups']} grp)" for f_, r in rows.items()) + f" ; adequate agg {pct(agg['adequate']['rel'])} [{pct(agg['adequate']['ci_lo'])}, {pct(agg['adequate']['ci_hi'])}] | |")
# ------------------------------------------------------------------ full-map geometry
P('\n## T6. Full-map metrics (all valid GT pixels; <=12 dev views per held-out family; T0 recomputed through the same path)\n')
P('| run | regime | AbsRel T0 -> model | scalar-aligned AbsRel | affine-aligned AbsRel | mean log depth ratio T0 -> model | maps with AbsRel>1 (T0 / model / n) |\n|---|---|---|---|---|---|---|')
for rid in sorted(done):
    p = A.EXP / rid / 'fullmap.json'
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    for reg in ('U', 'K'):
        def mean(name, k):
            v = [x[k] for x in d['rows'][name][reg] if k in x]
            return float(np.mean(v)) if v else float('nan')
        cat = [sum(bool(x.get('catastrophic')) for x in d['rows'][n][reg]) for n in ('T0', 'model')]
        P(f"| {rid} | {reg} | {mean('T0', 'absrel'):.4f} -> {mean('model', 'absrel'):.4f} ({pct(mean('model', 'absrel') / mean('T0', 'absrel') - 1)}) | {mean('T0', 'absrel_scalar_aligned'):.4f} -> {mean('model', 'absrel_scalar_aligned'):.4f} ({pct(mean('model', 'absrel_scalar_aligned') / mean('T0', 'absrel_scalar_aligned') - 1)}) | "
          f"{mean('T0', 'absrel_affine_aligned'):.4f} -> {mean('model', 'absrel_affine_aligned'):.4f} ({pct(mean('model', 'absrel_affine_aligned') / mean('T0', 'absrel_affine_aligned') - 1)}) | {mean('T0', 'bias_logratio'):+.3f} -> {mean('model', 'bias_logratio'):+.3f} | {cat[0]} / {cat[1]} / {len(d['rows']['T0'][reg])} |")
# ------------------------------------------------------------------ resources
P('\n## T7. Parameters, throughput, memory, gradients (per run; step statistics over all optimizer steps)\n')
P('| run | trainable params | steps | updates | images processed | eff. batch (views) | s/step median | img/s | MPS driver GB (max) | peak RSS GB | swap MB (max) | grad norm median (total / decoder / lora_B / enc blocks) | update ratio median | non-finite | train wall min |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for rid in sorted(done):
    c = cfgof(rid)
    if c['cfg']['steps'] == 0 or not (A.EXP / rid / 'summary.json').exists():
        continue
    sm = json.loads((A.EXP / rid / 'summary.json').read_text())
    tr = [r for r in mon(rid) if r['kind'] == 'train']
    if not tr:
        continue
    g = lambda k: np.median([r['grad'].get(k, np.nan) for r in tr])
    ur = [r['update_ratio'] for r in tr if r.get('update_ratio')]
    urm = {k: np.median([u.get(k, np.nan) for u in ur]) for k in sorted({k for u in ur for k in u})}
    P(f"| {rid} | {c['params']['trainable']:,} | {c['cfg']['steps']} | {tr[-1]['optimizer_updates']} | {tr[-1]['images_total']} | {sm['effective_batch_views']} | {np.median([r['sec'] for r in tr]):.1f} | {tr[-1]['images_total'] / sm['train_seconds']:.2f} | "
      f"{max(r.get('mps_driver_gb', 0) for r in tr):.1f} | {max(r['rss_mb'] for r in tr) / 1e3:.1f} | {max(r['swap_mb'] for r in tr):.0f} | {g('total'):.2f} / {g('decoder'):.2f} / {g('lora_B'):.2f} / {g('encoder_blocks'):.2f} | "
      + ', '.join(f'{k} {v:.1e}' for k, v in urm.items()) + f" | {sm['nonfinite_steps']} | {sm['train_seconds'] / 60:.1f} |")
Path(S4 / 'tables' / 'report_tables.md').write_text('\n'.join(out))
print('\n'.join(out)[:6000])
