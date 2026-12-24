"""Checks on the step 0 failure (dev rows only): solver on synthetic data, fitted shift vs true-focal shift, and a generous blend with the direct focal."""
import json, math, os, numpy as np, test
HERE = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(HERE+'/step0_dev_rows.json')); out = {}
rng = np.random.default_rng(0)
for noise in [0, .01, .05]:
    err = []
    for _ in range(200):
        y = np.exp(rng.uniform(0, math.log(8), 48)); c_true = rng.uniform(-.2, .3)*np.median(y); x = 1.1*y-c_true     # x + c_true = 1.1*y exactly
        if x.min() <= 0: continue
        xn = x*np.exp(noise*rng.standard_normal(48)); t = test.solve(xn, y, 'york0', 1); err.append((t*np.median(xn)-c_true)/np.median(x))
    out[f'synthetic_noise_{noise}_median_abs_c_error'] = float(np.nanmedian(np.abs(err)))
for m in test.A_MODELS:
    S = [r for r in R if r['A'] == m]; o = out[m] = {}
    for f in sorted({r['family'] for r in S}):
        F = [r for r in S if r['family'] == f]
        o[f] = dict(images=len(F), rms_direct=test.rms([r['e_direct'] for r in F]), rms_formula_trueK_shift=test.rms([r['e_trueK_c'] for r in F]),
                    median_t_trueK=float(np.median([r['t_trueK'] for r in F])), median_t_oracle_york0=float(np.nanmedian([r['t_york0_1'] for r in F])),
                    median_abs_t_gap=float(np.nanmedian([abs(r['t_york0_1']-r['t_trueK']) for r in F])), median_predicted_sd=float(np.median([r['psd'] for r in F])))
    # most generous use of the crossing: best in-sample blend weight and best variant, on the 40% the gate prefers
    best = None
    for v in ['york0_0', 'york0_1', 'york1_0', 'york1_1', 'log_0', 'log_1']:
        order = [i for i in np.argsort([r['psd'] for r in S]) if np.isfinite(S[i][f'e_{v}'])]
        idx = order[:math.ceil(.4*len(S))]; d = np.array([S[i]['e_direct'] for i in idx]); s = np.array([S[i][f'e_{v}'] for i in idx])
        for w in np.linspace(0, 1, 101):
            c = test.rms((1-w)*d+w*s)
            if best is None or c < best[0]: best = (c, v, float(w), test.rms(d))
    o['best_blend_on_gated_40'] = dict(rms=best[0], variant=best[1], weight_on_shape=best[2], rms_direct_alone=best[3])
json.dump(out, open(HERE+'/checks_dev.json', 'w'), indent=1); print(json.dumps(out, indent=1))
