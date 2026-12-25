"""Independent point values: N404, N406, N405, N395, N396, N412, N403, N397, N398 (no e28 code used)."""
import numpy as np, re, itertools
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
z=np.load(f'{R}/results/dimed_errors/errors_44runs.npz'); ds=z['ds'].astype(str); fn=z['fn'].astype(str); E={str(r):z['E'][:,j] for j,r in enumerate(z['runs'])}
SEVEN=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; SIX=[s for s in SEVEN if s!='DIODE']
def place(s,f,T=False):
    p=f.split('/')
    if T and s in ('NYUv2','DDAD'): return f
    return p[0] if s in('KITTI','ETH3D') else '/'.join(p[1:4]) if s=='DIODE' else re.match(r'scene\d+',p[0])[0] if s=='HAMMER' else str(int(re.findall(r'\d+',f)[-1])//8) if s=='NYUv2' else str(int(p[1])//80) if s=='DDAD' else f
pl=np.array([place(s,f) for s,f in zip(ds,fn)]); pT=np.array([place(s,f,True) for s,f in zip(ds,fn)])
def P(x,sets,p=pl): return np.mean([np.mean([x[(ds==s)&(p==q)].mean() for q in np.unique(p[ds==s])]) for s in sets])
def F(x,sets): return np.mean([x[ds==s].mean() for s in sets])
A=np.abs; K=lambda m:E[m+'_withK']; FIVE=['moge2','foundationgeo','depthpro2','unidepth_v2','unik3d']
a5=np.mean([E[m] for m in FIVE],0); a5k=np.mean([K(m) for m in FIVE],0)
g=lambda a,b:100*(1-a/b)
print('N404 avg5 true over M2 true, F: seven %.1f six %.1f'%(g(F(A(a5k),SEVEN),F(A(K('moge2')),SEVEN)),g(F(A(a5k),SIX),F(A(K('moge2')),SIX))))
print('N406 avg5 over M2 U, F six %.1f; N405 over MA %.1f; N395 over DPH %.1f'%(g(F(A(a5),SIX),F(A(E['moge2']),SIX)),g(F(A(a5),SIX),F(A(E['metricanything_pointmap']),SIX)),g(F(A(a5),SIX),F(A(E['depthpro2_h']),SIX))))
F8=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d']
T=np.array([[A(E[m])[ds==s].mean() for s in SIX] for m in F8]); ch=[int(np.argmin(np.delete(T,i,1).mean(1))) for i in range(6)]
print('N396 chosen once six %.1f'%g(F(A(a5),SIX),np.mean([T[c,i] for i,c in enumerate(ch)])), [F8[c] for c in ch])
print('N412 %.3f %.3f'%(P(A(E['moge2']),SIX),P(A(K('moge2')),SIX)))
LK=dict(M=['moge2_withK','moge3_withK','metricanything_pointmap_withK','metricanything_depthmap'],U=['unidepth_v2_withK','unik3d_withK'],F=['foundationgeo_withK'],D=['depth_pro_withK','depthpro2_withK'],X=['metric3d_v2'],A=['da3_metric_withK'],V=['depthvlm_withK'])
X={a:np.mean([E[m] for m in v],0) for a,v in LK.items()}
for S,nm in ((SEVEN,'seven'),(SIX,'six'),([s for s in SIX if s!='HAMMER'],'six noH')):
    e7=P(A(np.mean(list(X.values()),0)),S,pT); e6=np.mean([P(A(np.mean([X[a] for a in c],0)),S,pT) for c in itertools.combinations(X,6)])
    print('N403',nm,'%.2f'%g(e7,e6))
