"""Signed size error of each saved model on the development photos (camera unknown), on the Mac copy.

For each photo: s = median log(predicted / true).  Reports the mean of s (lean), the mean of |s|, the score, and, as a
diagnostic only (it uses the development truth), the score after dividing every prediction by the one constant exp(mean s).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'DepthModelMax_Research/.scratch/size_20261229')
import size_env as E  # noqa: E402

runs = ['detail12_moge5_blur_all__long', 'detail12_moge5_blur_all_s1__long', 'detail12_moge5_blur_all_s2__long',
        'moge_s_blur_all__long', 'moge_s_blur_all_s1__long']
out = {}
for run in runs:
    f = E.predict(E.model(run), 'mps')
    for split in ('arkit_dev', 'hypersim_dev'):
        rows = []
        for x in E.items(split):
            depth, pred = x['depth'], f(x['image'], None)
            m = (depth >= .1) & (depth <= 20)
            if m.sum() < 100:
                continue
            p, d = pred[m].astype(np.float64), depth[m].astype(np.float64)
            s = float(np.median(np.log(p / d)))
            rows.append((x['group'], s, float(np.mean(np.abs(p - d) / d)), p, d))
        lean = float(np.mean([r[1] for r in rows]))
        fixed = float(np.mean([np.mean(np.abs(r[3] * np.exp(-lean) - r[4]) / r[4]) for r in rows]))
        out['%s/%s' % (run, split)] = {'lean': lean, 'abs': float(np.mean([abs(r[1]) for r in rows])), 'raw': float(np.mean([r[2] for r in rows])),
                                      'raw_without_lean_oracle': fixed, 'photos': len(rows)}
        v = out['%s/%s' % (run, split)]
        print('%-34s %-12s lean %+.3f |s| %.3f raw %.3f  raw with the lean removed %.3f' % (run.replace('__long', ''), split, v['lean'], v['abs'], v['raw'], v['raw_without_lean_oracle']), flush=True)
Path('DepthModelMax_Research/campaigns/why_20261228/analysis_mac/size_lean.json').write_text(json.dumps(out, indent=1))
