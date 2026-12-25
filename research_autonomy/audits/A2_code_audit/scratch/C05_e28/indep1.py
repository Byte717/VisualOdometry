"""Independent recount of point values in e28 six-set column, and brute-force check of own_constant rows."""
import numpy as np, re, sys, collections
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{R}/code/x12')
z=np.load(f'{R}/results/dimed_errors/errors_44runs.npz'); ds=z['ds'].astype(str); fn=z['fn'].astype(str); E={str(r):z['E'][:,j] for j,r in enumerate(z['runs'])}
SEVEN=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; SIX=[s for s in SEVEN if s!='DIODE']
def place(s,f):
    p=f.split('/'); return p[0] if s in('KITTI','ETH3D') else '/'.join(p[1:4]) if s=='DIODE' else re.match(r'scene\d+',p[0])[0] if s=='HAMMER' else str(int(re.findall(r'\d+',f)[-1])//8) if s=='NYUv2' else str(int(p[1])//80) if s=='DDAD' else f
pl=np.array([place(s,f) for s,f in zip(ds,fn)])
def P(x,sets):  # places equal, sets equal
    return np.mean([np.mean([x[(ds==s)&(pl==q)].mean() for q in np.unique(pl[ds==s])]) for s in sets])
C=0.04074357422844507
K=lambda m:E[m+'_withK']
for name,new,old in [('M+c',np.abs(K('moge2')+C),np.abs(K('moge2'))),('DPH',np.abs(K('depthpro2_h')),np.abs(K('moge2'))),('MA',np.abs(K('metricanything_pointmap')),np.abs(K('moge2'))),('UK',np.abs(K('unik3d')),np.abs(K('moge2'))),('FG',np.abs(K('foundationgeo')),np.abs(K('moge2'))),('DP',np.abs(K('depthpro2')),np.abs(K('moge2'))),('UD',np.abs(K('unidepth_v2')),np.abs(K('moge2')))]:
    print(name, 'seven %.1f six %.1f'%(100*(1-P(new,SEVEN)/P(old,SEVEN)),100*(1-P(new,SIX)/P(old,SIX))))
# unknown-camera col 1, 2
for m in ['unik3d','depthpro2','unidepth_v2','foundationgeo','depthpro2_h','metricanything_pointmap']:
    print(m,'U over M2 six %.1f, over M2+c six %.1f'%(100*(1-P(np.abs(E[m]),SIX)/P(np.abs(E['moge2']),SIX)),100*(1-P(np.abs(E[m]),SIX)/P(np.abs(E['moge2']+C),SIX))))
# own constant row 0 brute force: minimize mean|e+k| over grid of candidate k (all -e values) on other sets with places equal sets equal
def wts(sets):
    w=np.zeros(len(ds))
    for s in sets:
        k=ds==s; u,j,c=np.unique(pl[k],return_inverse=True,return_counts=True); w[k]=1/c[j]/len(c)
    return w
def own_row0(e,sets):
    tot=[]; ks={}
    for s in sets:
        oth=[q for q in sets if q!=s]; w=wts(oth); m=np.isin(ds,oth); x=-e[m]; ww=w[m]
        cand=np.unique(x); obj=[(ww*np.abs(x-k)).sum() for k in cand[::1]] if len(cand)<5000 else None
        k=cand[int(np.argmin(obj))]; ks[s]=k
        ws=wts([s]); mm=ds==s; tot.append((ws[mm]*np.abs(e[mm]+k)).sum())
    return np.mean(tot), ks
for S,nm in ((SEVEN,'seven'),(SIX,'six')):
    o,ks=own_row0(E['moge2'],S); print(nm,'own const M2 gain %.2f'%(100*(1-o/P(np.abs(E['moge2']),S))), {s:round(float(v),4) for s,v in ks.items()})
    for m in ['depthpro2_h','metricanything_pointmap','unik3d','foundationgeo','depthpro2','unidepth_v2']:
        om,_=own_row0(E[m],S); print('   ',m,'own-const gain over M2 own %.1f'%(100*(1-om/o)))
