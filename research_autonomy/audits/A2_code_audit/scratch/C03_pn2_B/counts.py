import sys, numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code')
import paper_numbers as P
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
SMALL = ['moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits', 'depthpro2_b', 'depthpro2_s']
RUNS = ['moge2', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', P.MA, P.FG, P.UD, P.UK, 'depth_pro', 'depthpro2', 'depthpro2_h']+SMALL
D = {r: P.published(pub, r) for r in RUNS}
for r in RUNS:
    print(r, {s: sum(1 for k in D[r] if k[0]==s) for s in P.SEVEN})
I = set.intersection(*map(set, D.values()))
print('inter19', {s: sum(1 for k in I if k[0]==s) for s in P.SEVEN})
I2 = set(D['moge2']) & set(D['unik3d'])
print('M2&UK', {s: sum(1 for k in I2 if k[0]==s) for s in P.SEVEN})
for arm in ['_withK']:
    DK = {r: P.published(pub, r+arm) for r in ['moge2', P.MA, P.UK, P.FG, 'depthpro2', 'depthpro2_h', P.UD]}
    for r in DK: print(r+arm, {s: sum(1 for k in DK[r] if k[0]==s) for s in P.SEVEN})
