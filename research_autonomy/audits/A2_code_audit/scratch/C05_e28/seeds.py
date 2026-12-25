"""Seed robustness of borderline without-DIODE verdicts printed in the paper (same code paths as e28, other seeds)."""
import numpy as np, sys
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{R}/code/x12')
import e28_without_diode as D
E, ds, pl, own, _ = D.read_public(); A=np.abs; K=lambda m:E[m+'_withK']; C=D.CONST; S6=D.SIX
a5=lambda f: np.mean([f(m) for m in D.FIVE],0)
res={k:[] for k in ['UK','DP','UD','UDc','DPH_noK_true','avg5_DPH','avg5_true']}
base=D.SEED
for i in range(12):
    D.SEED=base+i
    MU=D.means(np.stack([A(E['moge2']),A(E['moge2']+C),A(E['unik3d']),A(E['depthpro2']),A(E['unidepth_v2'])],1),ds,pl)
    res['UK'].append(D.gain(MU,2,0,S6)); res['DP'].append(D.gain(MU,3,0,S6)); res['UD'].append(D.gain(MU,4,0,S6)); res['UDc'].append(D.gain(MU,4,1,S6))
    MK=D.means(np.stack([A(K('moge2')),A(K('depthpro2_h'))],1),ds,pl); res['DPH_noK_true'].append(D.gain(MK,1,0,[s for s in S6 if s!='KITTI']))
    Q=D.means(np.stack([A(a5(lambda m:E[m])),A(E['depthpro2_h']),A(K('moge2')),A(a5(K))],1),ds,own,True); res['avg5_DPH'].append(D.gain(Q,0,1,S6)); res['avg5_true'].append(D.gain(Q,3,2,S6))
for k,v in res.items():
    v=np.array(v); print(k,'point %.2f'%v[0,0],'low ends',np.round(v[:,1],2),'high ends',np.round(v[:,2],2))
