from lib import *
import itertools
rng=np.random.default_rng(42)
print({s:len(ids[s]) for s in S},sum(len(ids[s]) for s in S))
c=codes('r10'); print('places r10',{s:int(c[s].max()+1) for s in S})
A8=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d']
F5=['moge2','foundationgeo','depthpro2','unidepth_v2','unik3d']; P5=['moge2','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; E4=P5[1:]
names=A8+['depthpro2_h']
ab=lambda e:{s:np.abs(e[s]) for s in S}
cols=[E(m) for m in names]+[mean(F5),mean(P5),mean(E4),mean(A8)]
V={s:np.stack([np.abs(x[s]) for x in cols],1) for s in S}; lab=names+['F5','P5','E4','A8']
Ag=agg(c,V); p,d,per=macro(Ag,'photo',rng,5000)
print('U macro',dict(zip(lab,p.round(4))))
per=np.array(per) # sets x k
ch=[int(np.argmin(np.delete(per[:,:8],i,0).mean(0))) for i in range(7)]; print('chosen',[A8[i] for i in ch])
best=np.mean([per[i,ch[i]] for i in range(7)]); print('best single',best)
# bootstrap by set to handle best single
def drawset(n):
    out=[]
    for s in S:
        sm,ct=Ag[s]; w=rng.multinomial(len(ct),np.ones(len(ct))/len(ct),size=n).astype(float); out.append((w@sm)/(w@ct)[:,None])
    return np.array(out) # 7 x n x k
B=drawset(5000)
bf=np.mean([B[i,:,ch[i]] for i in range(7)],0); i5=lab.index('F5')
x=g(B[:,:,i5].mean(0),bf); print('F5 over best single fixed %.1f'%g(p[i5],best),ci(x).round(1))
# rechosen
r=[]
for n in range(5000):
    q=B[:,n,:8]; tot=q.sum(0); r.append(np.mean([q[i,np.argmin(tot-q[i])] for i in range(7)]))
print(' rechosen',ci(g(B[:,:,i5].mean(0),np.array(r))).round(1))
for nm in('moge2','metricanything_pointmap','depthpro2_h'):
    j=lab.index(nm); print('F5 over',nm,'%.1f'%g(p[i5],p[j]),ci(g(d[:,i5],d[:,j])).round(1)); 
    j5=lab.index('P5'); print('   paper-five over',nm,'%.1f'%g(p[j5],p[j]),ci(g(d[:,j5],d[:,j])).round(1))
print('paper five over best single %.1f'%g(p[lab.index('P5')],best))
# known camera
Kc=[E(m+'_withK') for m in F5]; V={s:np.stack([np.abs(Kc[0][s]),np.abs(np.mean([x[s] for x in Kc],0))],1) for s in S}
p2,d2,_=macro(agg(c,V),'photo',rng,5000); print('K: moge2, F5',p2.round(4),'gain %.1f'%g(p2[1],p2[0]),ci(g(d2[:,1],d2[:,0])).round(1))
# Lines table 3
L4=[['moge2','moge3','metricanything_pointmap'],['foundationgeo'],['unidepth_v2','unik3d'],['depth_pro','depthpro2']]
def lines(L,sfx=''):
    M=[mean([m if m in('metric3d_v2','metricanything_depthmap') else m+sfx for m in l]) for l in L]; n=len(L)
    out={s:[] for s in S}
    for k in range(1,n+1):
        for s in S:
            X=np.stack([m[s] for m in M]); out[s].append(np.mean([np.abs(X[list(q)].mean(0)) for q in itertools.combinations(range(n),k)],0))
    return {s:np.stack(out[s],1) for s in S}
def rep(V,sets=S,n=20000):
    p,d,_=macro(agg(c,V),'place',rng,n,sets); print(' curve',[(round(a,3),b.round(3).tolist()) for a,b in zip(p,ci(d).T)])
    print(' gains',[('%.1f'%g(p[i],p[i-1]),ci(g(d[:,i],d[:,i-1])).round(1).tolist()) for i in range(1,len(p))])
print('U corrected'); rep(lines(L4))
L7=[['moge2','moge3','metricanything_pointmap','metricanything_depthmap'],['foundationgeo'],['unidepth_v2','unik3d'],['depth_pro','depthpro2'],['metric3d_v2'],['da3_metric'],['depthvlm']]
print('K maker'); V=lines(L7,'_withK'); rep(V); print(' no HAMMER'); rep(V,[s for s in S if s!='HAMMER'])
# pairs same vs diff line, U corrected
fl={m:i for i,l in enumerate(L4) for m in l}; ms=list(fl); X={m:E(m) for m in ms}
V={}
for s in S:
    sm=[];sp=[];dm=[];dp=[]
    for a,b in itertools.combinations(ms,2):
        pr=np.abs((X[a][s]+X[b][s])/2); mn=(np.abs(X[a][s])+np.abs(X[b][s]))/2
        (sp if fl[a]==fl[b] else dp).append(pr);(sm if fl[a]==fl[b] else dm).append(mn)
    V[s]=np.stack([np.mean(z,0) for z in(sp,sm,dp,dm)],1)
p,d,_=macro(agg(c,V),'place',rng,5000); print('pairs same %.1f'%g(p[0],p[1]),ci(g(d[:,0],d[:,1])).round(1),'diff %.1f'%g(p[2],p[3]),ci(g(d[:,2],d[:,3])).round(1))
