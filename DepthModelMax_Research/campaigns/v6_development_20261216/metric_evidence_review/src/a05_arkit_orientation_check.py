"""A05: does ARKit capture orientation (portrait/landscape; ARKit sky_direction) explain the oracle log scale y*?  (negative-control for gravity/roll cues; CPU, read-only)
eta^2 = between-orientation sum of squares / total sum of squares of y*, per foundation and regime, on the 669 ARKit train+dev views (V6S2-03 per_view.csv)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[1]
OUT = HERE.parent / 'data'


def main():
    pv = pd.read_csv(CAMP / 'session2/experiments/V6S2-03_zeroshot_arkitscenes+tum/per_view.csv')
    man = [json.loads(l) for l in open(CAMP / 'manifests/arkitscenes_samples.jsonl')]
    mm = pd.DataFrame([{'view_id': m['id'], 'sky': m['sky_direction']} for m in man])
    c2 = [json.loads(l) for l in open(CAMP / 'manifests/cache2_A.vitl.jsonl')]
    hv = pd.DataFrame([{'view_id': m['view_id'], 'hw_view': tuple(m['hw_view'])} for m in c2 if m['dataset'] == 'arkitscenes'])
    d = pv[pv.family == 'arkit_ipad'].merge(mm, on='view_id').merge(hv, on='view_id')
    d['orient'] = d.hw_view.map(lambda t: 'portrait' if t[0] > t[1] else 'landscape')
    rows = []
    for (f, r), g in d.groupby(['foundation', 'regime']):
        for col in ('orient', 'sky'):
            gm = g.groupby(col).ystar.agg(['mean', 'size'])
            eta = float((gm['size'] * (gm['mean'] - g.ystar.mean()) ** 2).sum() / (g.ystar.var() * (len(g) - 1)))
            rows.append(dict(foundation=f, regime=r, factor=col, n=len(g), eta2=eta, level_means=json.dumps(gm['mean'].round(4).to_dict()), level_counts=json.dumps(gm['size'].to_dict())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'a05_arkit_orientation_eta2.csv', index=False)
    print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
