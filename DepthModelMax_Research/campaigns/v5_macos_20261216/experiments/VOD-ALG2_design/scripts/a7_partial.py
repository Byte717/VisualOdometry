"""Partial scale-path repair counterfactual on the registered E018 rows (diagnostic): the compressed model's metric
scale is moved a fraction alpha of the way to the teacher's (per frame); also 'bias-only' alpha on the mean."""
import json, math, numpy as np, pandas as pd
E = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
dirs = {'vitl': E+'VOD-E018_ladder_eval/L1200_dev', 'wridge': E+'VOD-E018_ladder_eval/vitl-W2401+ridge_dev',
        'pswf': E+'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev'}
def bin_counts(n, q): return np.diff(np.round(np.linspace(0, n, q + 1)).astype(np.int64))
def curve(means, n, g): w = bin_counts(n, len(means)) / n; return float(np.abs(np.exp(g) * np.asarray(means) - 1.0) @ w)
pi, sk = {}, {}
for k, d in dirs.items():
    df = pd.read_csv(d + '/per_image.csv'); pi[k] = df[df.split == 'dev_select'].set_index(['id', 'mode'])
    sk[k] = {(j['id'], j['mode']): (np.array(j['r']), j['n']) for j in map(json.loads, open(d + '/sketch.jsonl')) if j['split'] == 'dev_select'}
res = {}
for mode in ['U', 'K']:
    L = pi['vitl']; ids = [i for (i, m) in L.index if m == mode]
    fam = np.array([L.loc[(i, mode), 'family'] for i in ids]); F = sorted(set(fam)); rawL = np.array([L.loc[(i, mode), 'raw_absrel'] for i in ids])
    for k in ['wridge', 'pswf']:
        d = np.array([pi[k].loc[(i, mode), 'log_metric_scale'] - L.loc[(i, mode), 'log_metric_scale'] for i in ids])
        row = {}
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            v = np.array([curve(*sk[k][(i, mode)], -a * d[j]) for j, i in enumerate(ids)])
            row[a] = round(float(np.mean([100 * math.log(v[fam == f].mean() / rawL[fam == f].mean()) for f in F])), 2)
        res[f'{mode}|{k}'] = row
        print(mode, k, row)
json.dump(res, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a7_partial.json', 'w'))
