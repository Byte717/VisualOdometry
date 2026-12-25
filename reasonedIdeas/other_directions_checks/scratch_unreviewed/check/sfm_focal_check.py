"""Scratch check (exposed data, unreviewed): how close SfM self-calibrated focal (f_sfm) is to the listed focal (f_gt), per scene, in stored Gate 2 labels."""
import json, math, collections
import numpy as np
R = '/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records'
for d in ['arkv', 'av2', 'eth3d']:
    rows = [json.loads(x) for x in open(f'{R}/{d}/labels.jsonl')]
    sc = {}
    for r in rows:
        if r.get('f_sfm') and r.get('f_gt'):
            sc[(r['family'], r['scene'])] = math.log(r['f_sfm']/r['f_gt'])
    by = collections.defaultdict(list)
    for (fa, s), v in sc.items(): by[fa].append(v)
    for fa, v in by.items():
        v = np.array(v)
        print(d, fa, 'scenes', len(v), 'median |ln f_sfm/f_gt| %.3f' % np.median(abs(v)), 'max %.3f' % abs(v).max(), 'share>0.05 %.2f' % (abs(v) > 0.05).mean())
