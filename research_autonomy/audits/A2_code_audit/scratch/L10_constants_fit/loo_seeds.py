"""MC noise of the lower ends of 'constant fitted on the other benchmarks' with one set left out (N516, last_checks_B); same code, other seeds. Read-only."""
import sys, time, numpy as np
sys.path.insert(0,'/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x12')
import e28_without_diode as D, e28_without_diode_2 as D2
E, ds, pl, own, _ = D.read_public(); A=np.abs; base=D.SEED
for out in ('KITTI','DDAD','ETH3D'):
    S=[s for s in D.SEVEN if s!=out]; lows=[]
    for sd in range(base, base+6):
        D.SEED=sd; t=time.time(); x=D2.own_constant(E[D.M2], ds, pl, S, D.DRAWS)[0]; P=D.means(np.stack([A(E[D.M2])],1), ds, pl); b=D.mean(P,S)[:,0]; g=100*(1-x/b); lows.append(round(np.percentile(g[1:],2.5),2))
    print('without', out, 'point %.2f'%g[0], 'lower ends over 6 seeds', lows, '%.0fs'%(time.time()-t))
D.SEED=base
