import json,re,hashlib,numpy as np,collections
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/r4_C1/runs/'
S=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
def pl(s,i,sc):
    p=i.split('/')
    return int(i)//8 if s=='NYUv2' else int(p[1])//80 if s=='DDAD' else '/'.join(p[1:4]) if s=='DIODE' else re.match(r'scene\d+',i).group(0) if s=='HAMMER' else p[0]
def rd(files,eth):
    o={}
    for sd in('b0','b1','b2'):
        for f in files:
            for l in open(R+sd+'/'+f):
                if eth and 'ETH3D' in f:
                    n=re.search(r'"id": ?"([^"/]+)',l).group(1)
                    if lk(n): continue
                r=json.loads(l); k=(r['family'],r['id'],r.get('v',0)); o.setdefault(k,[r['scene'],r['e_old'],[],r.get('role')])[2].append(r['e_new'])
    assert all(len(v[2])==3 for v in o.values()); return o
P=rd([f'panel/{s}.jsonl' for s in S],True); print('photos',len(P))
rng=np.random.default_rng(12)
K,K2=.0407436,.0469
def places(k1=K,extra=()):
    T={}
    for s in S:
        G=collections.defaultdict(list)
        for (f,i,v),(sc,o,n,_) in P.items():
            if f==s: G[pl(s,i,sc)].append([abs(o),np.mean(np.abs(n)),abs(o+K),abs(o+K2)]+[abs(o+x) for x in extra])
        T[s]=np.array([np.mean(v,0) for v in G.values()])
    return T
T=places(); g=lambda a,b:100*(1-a/b)
def boot(sets,n=5000):
    return np.mean([ (rng.multinomial(len(T[s]),np.ones(len(T[s]))/len(T[s]),size=n)/len(T[s]))@T[s] for s in sets],0)
for s in S: m=T[s].mean(0); print(s,len(T[s]),m.round(3),'net %.1f const %.1f'%(g(m[1],m[0]),g(m[2],m[0])))
for sets,t in((S,'all'),([s for s in S if s!='KITTI'],'no KITTI')):
    m=np.mean([T[s].mean(0) for s in sets],0); b=boot(sets); c=lambda x:np.percentile(x,[2.5,97.5]).round(1)
    print(t,m.round(4),'net %.1f'%g(m[1],m[0]),c(g(b[:,1],b[:,0])),'const %.1f'%g(m[2],m[0]),c(g(b[:,2],b[:,0])),'net/const %.1f'%g(m[1],m[2]),c(g(b[:,1],b[:,2])),'net/const2 %.1f'%g(m[1],m[3]),c(g(b[:,1],b[:,3])))
# best constant hindsight
grid=np.arange(0,.15,.0005); G=[]
allp=[]
for x in grid:
    pass
Tb={s:None for s in S}
for s in S:
    H=collections.defaultdict(list)
    for (f,i,v),(sc,o,n,_) in P.items():
        if f==s: H[pl(s,i,sc)].append(np.abs(o+grid))
    Tb[s]=np.array([np.mean(v,0) for v in H.values()])
m=np.mean([Tb[s].mean(0) for s in S],0); j=m.argmin(); print('best const %.4f gain %.1f'%(grid[j],g(m[j],m[0])))
# slopes
def slope(T0,keyf):
    F=collections.defaultdict(lambda:collections.defaultdict(list))
    for (f,i,v),(sc,o,n,ro) in T0.items(): F[f][keyf(f,i,sc)].append((-o,np.mean(n)-o))
    a=b=0; sl={}
    for f,H in F.items():
        X=np.concatenate([np.array(v) for v in H.values()]); w=np.concatenate([np.full(len(v),1/len(v)/len(H)) for v in H.values()]); D=X-w@X; sa=(w*D[:,0]*D[:,1]).sum(); sb=(w*D[:,0]**2).sum(); a+=sa;b+=sb; sl[f]=(round(sa/sb,2),round(float(w@X[:,1]),3))
    return a/b,sl
print('bench slope',slope(P,pl))
Q=rd(['gate.jsonl'],False); print('roles',collections.Counter((v[3],k[0]) for k,v in Q.items()))
gt={k:v for k,v in Q.items() if v[3]=='gate'}; print('gate slope',slope(gt,lambda f,i,s:s))
gt2={k:v for k,v in gt.items() if k[2]==0}; print('gate full views slope',len(gt2),slope(gt2,lambda f,i,s:s))
F=collections.defaultdict(lambda:collections.defaultdict(list))
for (f,i,v),(sc,o,n,ro) in gt2.items(): F[f][sc].append([abs(o),np.mean(np.abs(n))])
for f,H in F.items(): m=np.mean([np.mean(v,0) for v in H.values()],0); print(f,len(H),m.round(3),round(g(m[1],m[0]),1))
st={k:v for k,v in Q.items() if v[3]=='stop'}; print('stop places',len({(k[0],v[0]) for k,v in st.items()}))
