from lib import *
import itertools
rng=np.random.default_rng(7)
c=codes('r10'); c1=codes('c1'); print('c1 places',{s:int(c1[s].max()+1) for s in S})
L4=[['moge2','moge3','metricanything_pointmap'],['foundationgeo'],['unidepth_v2','unik3d'],['depth_pro','depthpro2']]
fl={m:i for i,l in enumerate(L4) for m in l}; ms=list(fl); X={m:E(m) for m in ms}; pr=list(itertools.combinations(ms,2))
V={s:np.stack([np.abs((X[a][s]+X[b][s])/2) for a,b in pr]+[(np.abs(X[a][s])+np.abs(X[b][s]))/2 for a,b in pr],1) for s in S}
p,d,_=macro(agg(c,V),'place',rng,2000); n=len(pr); G=g(p[:n],p[n:]); D=g(d[:,:n],d[:,n:]); sm=np.array([fl[a]==fl[b] for a,b in pr])
print('mean pair gain same %.1f'%G[sm].mean(),ci(D[:,sm].mean(1)).round(1),sm.sum(),'other %.1f'%G[~sm].mean(),ci(D[:,~sm].mean(1)).round(1),(~sm).sum())
# table 4
def lp(sfx):
    a=mean(['moge2'+sfx,'metricanything_pointmap'+sfx]); b=mean(['unidepth_v2'+sfx,'unik3d'+sfx]); o={}
    A=agg(c1,{s:np.stack([a[s],b[s]],1) for s in S})
    for s in S:
        o[s]=A[s][0]/A[s][1][:,None]
    return o,a,b
def cc(x,y): return 2*(x*y).mean(-1)/((x*x).mean(-1)+(y*y).mean(-1))
def cp(x,y): return cc(x-x.mean(-1,keepdims=True),y-y.mean(-1,keepdims=True))
def rk(x): return x.argsort().argsort()
for sfx in('','_withK'):
    o,a,b=lp(sfx); print('camera' if sfx else 'no camera')
    for s in S:
        x,y=o[s].T; i=rng.integers(0,len(x),(4000,len(x))); 
        print('  %-8s n %3d avg %+.3f %+.3f  c %+.2f %s  c_place %+.2f %s'%(s,len(x),x.mean(),y.mean(),cc(x,y),ci(cc(x[i],y[i])).round(2),cp(x,y),ci(cp(x[i],y[i])).round(2)))
    s='NYUv2'; x,y=a[s],b[s]; q=lambda x,y:np.sqrt((x*y).mean()); print('  NYU photo raw %.3f centred %.3f place raw %.3f centred %.3f'%(q(x,y),q(x-x.mean(),y-y.mean()),q(*o[s].T),q(*(o[s]-o[s].mean(0)).T)))
    x,y=(a[s]-a[s].mean(),b[s]-b[s].mean()); i=c1[s]
# table 7
runs=sorted(m for m in O if not m.endswith('_withK') and m+'_withK' in O); print(len(runs),runs)
print([m for m in O if not m.endswith('_withK') and m+'_withK' not in O])
R=['moge2']+[m for m in runs if m!='moge2']
def tab(sfx,sets=S):
    V={}
    for s in S:
        e=[E(m+sfx)[s] for m in R]; V[s]=np.abs(np.stack(e+[e[0]+.0407],1))
    p,d,per=macro(agg(c1,V),'place',np.random.default_rng(3),4000,sets); return p,d,per
for sets,t in((S,'seven'),([s for s in S if s!='KITTI'],'no KITTI')):
  for sfx in('','_withK'):
    p,d,per=tab(sfx,sets); lab=R+['const']; print(t,sfx or 'no camera','moge2 %.4f'%p[0])
    for ref,rn in((0,'over MoGe-2'),(len(R),'over const')):
        G=g(p,p[ref]); C=ci(g(d,d[:,[ref]])); clear=[lab[j] for j in range(1,len(R)) if C[0][j]>0]; print('  ',rn,'clear:',clear)
        print('    ',' | '.join('%s %.1f [%.1f, %.1f]'%(lab[j],G[j],C[0][j],C[1][j]) for j in range(len(lab)) if j!=ref and (lab[j] in('const','depthpro2_h','metricanything_pointmap','unik3d','foundationgeo','depthpro2','unidepth_v2','moge3'))))
    print('   const per set',{s:round(100*(1-q[-1]/q[0]),1) for s,q in zip(sets,per)})
