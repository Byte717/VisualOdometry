"""Width focal shortfall from the per-pair rows of the DIODE camera check (X15)."""
import json
import numpy as np
X = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X15_benchmark_check/'
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G02_sec55_cut/x15_width.json'
p1 = json.load(open(X + 'lens_result.json'))['rows']
p2 = json.load(open(X + 'recount_lens.json'))['rows']
FX1321 = 1321.38   # stored lens L1321 (RULES.md table)
side1 = [r for r in p1 if r['kind'] == 'side' and 'cand' in r]
tilt1 = [r for r in p1 if r['kind'] == 'tilt' and 'cand' in r]
side2 = [r for r in p2 if r['kind'] == 'side' and r['reason'] == '']
tilt2 = [r for r in p2 if r['kind'] == 'tilt' and r['reason'] == '']
f1 = float(np.median([r['free'][0] for r in side1])); s1 = float(np.median([r['cand']['L1321'][0] for r in side1]))
f2 = float(np.median([r['f'] for r in side2])); s2 = float(np.median([r['L1321']['s'] for r in side2]))
fy1 = float(np.median([r['free'][0] for r in tilt1]))
sf = lambda fx: 100 * (1 - 1321.0 / fx)
a = sf(f1); b = sf(s1 * FX1321)
res = {
    'usable_side_tilt_prog1': [len(side1), len(tilt1)], 'usable_side_tilt_prog2': [len(side2), len(tilt2)],
    'fx_free_prog1': f1, 'fx_scale_prog1': s1 * FX1321, 's_prog1': s1, 'fy_free_prog1': fy1,
    'fx_free_prog2': f2, 'fx_scale_prog2': s2 * FX1321, 's_prog2': s2,
    'primary_lo': min(a, b), 'primary_hi': max(a, b),
    'method': ('Usable sideways pairs (20 degrees apart, same tilt; usable = rows with a fit) of experiments/X15_benchmark_check/lens_result.json: '
               'width focal by way 1 = median free-fit f = %.2f px, way 2 = median best scale s of the stored lens x 1321.38 = %.2f px (s = %.5f). '
               'Shortfall of the 1,321 px used = 100*(1 - 1321/fx): way 1 %.3f%%, way 2 %.3f%%. Usable pairs %d sideways + %d tilt = %d. Second program (recount_lens.json): f %.2f, s*1321.38 %.2f. '
               'Arithmetic on the printed values: 1-1321/1336 = %.3f%%, 1336/1321-1 = %.3f%%.')
              % (f1, s1 * FX1321, s1, a, b, len(side1), len(tilt1), len(side1) + len(tilt1), f2, s2 * FX1321, 100 * (1 - 1321 / 1336), 100 * (1336 / 1321 - 1)),
    'ambiguity': ('The two ways of measuring are not named in the paper; read from RULES.md A4 (written before the check) as the free fit and the scale of the stored lens. '
                  'Also the base of the percentage (1 - used/measured vs measured/used - 1, 1,321 vs the stored 1,321.38) is not stated.'),
    'alts_lo': [{'label': 'arithmetic 1-1321/1336 (printed values)', 'point': 100 * (1 - 1321 / 1336)},
                {'label': 'way 1 as f/1321-1', 'point': 100 * (f1 / 1321 - 1)},
                {'label': 'way 1 against stored 1321.38: 1-1321.38/f', 'point': 100 * (1 - FX1321 / f1)}],
    'alts_hi': [{'label': 'way 2 as s-1 (stored lens too short)', 'point': 100 * (s1 - 1)},
                {'label': 'way 2 as 1-1/s', 'point': 100 * (1 - 1 / s1)},
                {'label': 'arithmetic 1336/1321-1 (printed values)', 'point': 100 * (1336 / 1321 - 1)}],
}
json.dump(res, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('method', 'ambiguity')}, indent=1))
