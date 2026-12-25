"""S1: gain of the seventh line, true camera, counting T. LINES (lines/D/final.py) used metric3d_v2_vitg_withK; e28_without_diode.py used metric3d_v2. Same printed values with and without DIODE?"""
import os, sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12'); os.chdir(RA)
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public(); PT = np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl); M2, MA, FG, UD, UK, DP1, DP = D.M2, D.MA, D.FG, D.UD, D.UK, D.DP1, D.DP
for m3 in ('metric3d_v2', 'metric3d_v2_vitg_withK'):
    LK = dict(M=[M2+'_withK', 'moge3_withK', MA+'_withK', 'metricanything_depthmap'], U=[UD+'_withK', UK+'_withK'], F=[FG+'_withK'], D=[DP1+'_withK', DP+'_withK'], X=[m3], A=['da3_metric_withK'], V=['depthvlm_withK'])
    B = D.by_lines(E, ds, PT, LK); f = lambda S: (lambda g: D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])), 3))(D.line_table(B, S)[7][1]); noh = lambda S: [s for s in S if s != 'HAMMER']
    print(m3, '| seven', f(D.SEVEN), '| without HAMMER', f(noh(D.SEVEN)), '| without DIODE', f(D.SIX), '| without DIODE and HAMMER', f(noh(D.SIX)))
