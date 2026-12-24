from lib import *
import json,re,hashlib,collections,itertools
rng=np.random.default_rng(8); c1=codes('c1')
F5=['moge2','foundationgeo','depthpro2','unidepth_v2','unik3d']; A8=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d']
cols=[E(m) for m in A8]+[E('depthpro2_h'),mean(F5)]
V={s:np.stack([np.abs(x[s]) for x in cols],1) for s in S}; A=agg(c1,V); p,_,per=macro(A,'photo'); per=np.array(per)
B=[]
for s in S:
    sm,ct=A[s]; w=rng.multinomial(len(ct),np.ones(len(ct))/len(ct),size=4000).astype(float); B.append((w@sm)/(w@ct)[:,None])
B=np.array(B); ch=[int(np.argmin(np.delete(per[:,:8],i,0).mean(0))) for i in range(7)]
bf=np.mean([B[i,:,ch[i]] for i in range(7)],0); m=B.mean(0)
print('pooled NYU/DDAD places: over best single fixed',ci(g(m[:,9],bf)).round(1)); 
r=[]
for n in range(4000): q=B[:,n,:8]; t=q.sum(0); r.append(np.mean([q[i,np.argmin(t-q[i])] for i in range(7)]))
print(' rechosen',ci(g(m[:,9],np.array(r))).round(1))
for n,j in(('moge2',0),('MA',3),('DP2H',8)): print(n,'%.1f'%g(p[9],p[j]),ci(g(m[:,9],m[:,j])).round(1))
K=[E(x+'_withK') for x in F5]; V={s:np.stack([np.abs(K[0][s]),np.abs(np.mean([x[s] for x in K],0))],1) for s in S}; p,d,_=macro(agg(c1,V),'photo',rng,4000); print('K','%.1f'%g(p[1],p[0]),ci(g(d[:,1],d[:,0])).round(1))
L4=[['moge2','moge3','metricanything_pointmap'],['foundationgeo'],['unidepth_v2','unik3d'],['depth_pro','depthpro2']]
M=[mean(l) for l in L4]; V={s:np.stack([np.mean([np.abs(np.mean([M[i][s] for i in q],0)) for q in itertools.combinations(range(4),k)],0) for k in range(1,5)],1) for s in S}
p,d,_=macro(agg(c1,V),'place',rng,8000); print('Table 3 pooled',p.round(3),[ci(d)[:,i].round(3).tolist() for i in range(4)],[('%.1f'%g(p[i],p[i-1]),ci(g(d[:,i],d[:,i-1])).round(1).tolist()) for i in(1,2,3)])
# block D
D='/private/tmp/claude-501/s/926784174036/scratchpad/results/blockD/'
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
P={}
for sd in('s0','s1','s2'):
    for s in S:
        for l in open(D+sd+'/'+s+'.jsonl'):
            i=re.search(r'"id": ?"([^"]+)"',l).group(1)
            if s=='ETH3D' and lk(i.split('/')[0]): continue
            r=json.loads(l); P.setdefault((s,i),[abs(r['e_old']),[],r['scene']])[1].append(abs(r['e_new']))
for mode in('r10','c1'):
    T={}
    for s in S:
        H=collections.defaultdict(list)
        for (f,i),(o,n,sc) in P.items():
            if f==s: H[pl(s,i,mode)].append([o,np.mean(n)])
        T[s]=np.array([np.mean(v,0) for v in H.values()])
    p=np.mean([t.mean(0) for t in T.values()],0); q=np.mean([(rng.multinomial(len(t),np.ones(len(t))/len(t),size=4000)/len(t))@t for t in T.values()],0)
    print('small net',mode,{s:len(t) for s,t in T.items()},p.round(3),'%.1f'%g(p[1],p[0]),ci(g(q[:,1],q[:,0])).round(1))
