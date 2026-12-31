"""Verifier V6: descriptive re-analysis of REGISTERED E018 per-image rows (dev_select, U readout; no new dev reads, no
selection): teacher raw vs oracle AbsRel baselines, and the per-image oracle log-scale shift of each variant relative
to L (ds_i = s_i(v) - s_i(L)): its RMS (scale-shift energy), its alignment with the teacher's own scale error
(mean sign(s_L) ds), and the change in |s_i|. Family-pooled as equal-weight means over families."""
import csv, json, math
from pathlib import Path
import numpy as np
E = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments')
src = {'L': E/'VOD-E018_ladder_eval/L1200_dev', 'W-ridge': E/'VOD-E018_ladder_eval/vitl-W2401+ridge_dev',
       'T-meanC': E/'VOD-E018_ladder_eval/vitl-F9r101w_dev', 'T-ps': E/'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev',
       'T-psc': E/'VOD-E018_ladder_eval/vitl-F9r101w+psc_dev', 'W-bc': E/'VOD-E018_wbc_eval/vitl-W2401_dev',
       'T-ps+wf': E/'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev'}
rows = {}
for k, p in src.items():
    rows[k] = {r['id']: r for r in csv.DictReader(open(p/'per_image.csv')) if r['mode'] == 'U' and r['status'] == 'ok'}
ids = sorted(set.intersection(*[set(v) for v in rows.values()]))
fam = {i: rows['L'][i]['family'] for i in ids}
fams = sorted(set(fam.values()))
out = dict(n_common=len(ids), per_family_n={f: sum(1 for i in ids if fam[i] == f) for f in fams})
g = lambda k, i, c: float(rows[k][i][c])
def pooled(fn):
    return float(np.mean([np.mean([fn(i) for i in ids if fam[i] == f]) for f in fams]))
out['L_raw_absrel_pooled'] = pooled(lambda i: g('L', i, 'raw_absrel'))
out['L_oracle_absrel_pooled'] = pooled(lambda i: g('L', i, 'oracle_absrel'))
out['L_mean_abs_s'] = pooled(lambda i: abs(g('L', i, 's_i')))
out['L_rms_s'] = math.sqrt(pooled(lambda i: g('L', i, 's_i') ** 2))
for k in src:
    if k == 'L':
        continue
    ds = lambda i: g(k, i, 's_i') - g('L', i, 's_i')
    raw_lr = 100 * math.log(pooled(lambda i: g(k, i, 'raw_absrel')) / out['L_raw_absrel_pooled'])
    orc_lr = 100 * math.log(pooled(lambda i: g(k, i, 'oracle_absrel')) / out['L_oracle_absrel_pooled'])
    # simple equal-weight-per-family ratio of means (not the registered per-family log-ratio pooling; descriptive)
    out[k] = dict(rms_ds_x100=100 * math.sqrt(pooled(lambda i: ds(i) ** 2)),
                  mean_ds_x100=100 * pooled(ds),
                  toward_teacher_error_x100=100 * pooled(lambda i: math.copysign(1, g('L', i, 's_i')) * ds(i)),
                  d_abs_s_x100=100 * pooled(lambda i: abs(g(k, i, 's_i')) - abs(g('L', i, 's_i'))),
                  corr_ds_sL=float(np.corrcoef([ds(i) for i in ids], [g('L', i, 's_i') for i in ids])[0, 1]),
                  approx_raw_lp=raw_lr, approx_oracle_lp=orc_lr)
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).parent/'v6_scale.json', 'w'), indent=1)
