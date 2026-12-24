from lib import *
rng=np.random.default_rng(21); c1=codes('c1')
F5=['moge2','foundationgeo','depthpro2','unidepth_v2','unik3d']; P5=['moge2','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; A8=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d']
for sfx in('','_withK'):
    cols=[E('moge2'+sfx),mean([m+sfx for m in F5]),mean([m+sfx for m in P5])]; V={s:np.stack([np.abs(x[s]) for x in cols],1) for s in S}
    for mode in('photo','place'):
        p,d,_=macro(agg(c1,V),mode,rng,4000); print(sfx or 'U',mode,p.round(4),'R1 five %.1f'%g(p[1],p[0]),ci(g(d[:,1],d[:,0])).round(1),'paper five %.1f'%g(p[2],p[0]),ci(g(d[:,2],d[:,0])).round(1))
# paper five vs best single with rechoice
V={s:np.stack([np.abs(E(m)[s]) for m in A8]+[np.abs(mean(P5)[s])],1) for s in S}; A=agg(c1,V); B=[]
for s in S:
    sm,ct=A[s]; w=rng.multinomial(len(ct),np.ones(len(ct))/len(ct),size=3000).astype(float); B.append((w@sm)/(w@ct)[:,None])
B=np.array(B); r=[]
for n in range(3000): q=B[:,n,:8]; t=q.sum(0); r.append(np.mean([q[i,np.argmin(t-q[i])] for i in range(7)]))
print('paper five over best single, rechosen',ci(g(B[:,:,8].mean(0),np.array(r))).round(1))
