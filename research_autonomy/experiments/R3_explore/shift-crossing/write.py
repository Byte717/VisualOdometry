"""Writes result.json and prints the per-family table from the dev rows."""
import json, math, os, numpy as np, test
HERE = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(HERE+'/step0_dev_rows.json'))
S0 = json.load(open(HERE+'/step0_dev.json')); C = json.load(open(HERE+'/checks_dev.json')); V = ['york0_0', 'york0_1', 'york1_0', 'york1_1', 'log_0', 'log_1']
fam = {}
for m in test.A_MODELS:
    for f in sorted({r['family'] for r in R}):
        F = [r for r in R if r['A'] == m and r['family'] == f]; k = math.ceil(.4*len(F)); best = None
        for v in V:
            o = [r for r in sorted(F, key=lambda r: r['psd']) if np.isfinite(r[f'e_{v}'])][:k]
            c = (test.rms([r[f'e_{v}'] for r in o]), v, test.rms([r['e_direct'] for r in o]))
            if best is None or c[0] < best[0]: best = c
        fam[f'{m}/{f}'] = dict(images=len(F), best_oracle_rms_on_40pct=best[0], variant=best[1], direct_rms_same_images=best[2]); print(m, f, fam[f'{m}/{f}'])
best = {m: min((g['best_rms_with_share_ge_40'], v, n) for v, o in S0[m]['variants'].items() for n, g in o['gates'].items()) for m in test.A_MODELS}
print(best)
json.dump(dict(idea='test-time-1', verdict='killed', stopped_at='step 0 (oracle shape), dev half', judge_looks=0,
               kill_rule='Step 0: gated images under 40% of the pack, or RMS focal error above .04 on them.',
               dev=dict(scenes=S0['dev_scenes'], images=S0['dev_images'], scenes_by_family=S0['dev_scenes_by_family'],
                        best_rms_ln_focal_with_share_ge_40={m: dict(rms=b[0], variant=b[1], gate=b[2]) for m, b in best.items()},
                        per_family=fam, checks=C),
               judge=None), open(HERE+'/result.json', 'w'), indent=1)
