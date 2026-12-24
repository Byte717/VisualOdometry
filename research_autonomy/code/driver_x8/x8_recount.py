"""Own recount of draft numbers on the seven exposed sets. Locked ETH3D scenes are skipped by name before a line is parsed.
Part 1: averages from the published per-photo results. Part 2: trained network and constant from the stored per-photo errors."""
import hashlib, json, re, sys
import numpy as np
D='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'; B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
locked=lambda s:int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(),16)%100>=80
def place(f,n):
    p=n.split('/')
    return p[0] if f in('KITTI','ETH3D') else p[0][:re.match(r'scene\d+',p[0]).end()] if f=='HAMMER' else '/'.join(p[1:4]) if f=='DIODE' else n
def read(m):
    o={}
    for f in SETS:
        for l in open(D+m+'/'+f+'.jsonl'):
            n=re.search(r'"filename": ?"([^"]+)"',l[:400]).group(1)
            if f=='ETH3D' and locked(n.split('/')[0]): continue
            s=json.loads(l)['metric_scale']
            if s and s>0: o[f,n]=-np.log(s)
    return o
def boot(groups,fun,rng,n=2000):
    """groups: set -> list of index arrays (one per place)"""
    out=[]
    for _ in range(n):
        out.append(fun({f:np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]) for f,g in groups.items()}))
    return np.percentile(out,[2.5,97.5],axis=0)
def blk(f,i,g):
    return int(i)//8 if f=='NYUv2' else int(i.split('/')[1])//80 if f=='DDAD' else re.match(r'scene\d+',i).group(0) if f=='HAMMER' else '/'.join(i.split('/')[1:4]) if f=='DIODE' else g
def main(argc,*argv):
    rng=np.random.default_rng(5)
    A=['moge2','moge3','foundationgeo','metricanything_pointmap','depth_pro','depthpro2','unidepth_v2','unik3d']; F=['moge2','foundationgeo','depthpro2','unidepth_v2','unik3d']; E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
    R={m:read(m) for m in A+['depthpro2_h']}; KK={m:read(m+'_withK') for m in F}
    k=sorted(set.intersection(*[set(R[m]) for m in A])); k2=[x for x in k if all(x in KK[m] for m in F) ]
    print('photos',len(k),'with camera',len(k2),'in h',sum(x in R['depthpro2_h'] for x in k))
    E={m:np.array([R[m].get(x,np.nan) for x in k]) for m in R}; ds=np.array([x[0] for x in k]); G={f:{} for f in SETS}
    for i,x in enumerate(k): G[x[0]].setdefault(place(*x),[]).append(i)
    G={f:[np.array(v) for v in g.values()] for f,g in G.items()}; allp={f:np.concatenate(g) for f,g in G.items()}
    e5=np.mean([E[m] for m in F],0); e4=np.mean([E[m] for m in E4],0)
    per=lambda v,p:np.array([np.nanmean(np.abs(v[p[f]])) for f in SETS])
    def best(p):
        T=np.array([per(E[m],p) for m in A]); return np.mean([T[np.argmin(np.delete(T,i,1).mean(1)),i] for i in range(7)])
    g=lambda a,b:100*(1-a/b); mac=lambda v,p:per(v,p).mean()
    print('MoGe-2 %.3f best-of-others %.3f avg5 %.3f avg4 %.3f MA %.3f DP2H %.3f'%(mac(E['moge2'],allp),best(allp),mac(e5,allp),mac(e4,allp),mac(E['metricanything_pointmap'],allp),mac(E['depthpro2_h'],allp)))
    fun=lambda p:(g(mac(e5,p),best(p)),g(mac(e5,p),mac(E['moge2'],p)),g(mac(e5,p),mac(E['metricanything_pointmap'],p)),g(mac(e5,p),mac(E['depthpro2_h'],p)))
    lo,hi=boot(G,fun,rng,1000); print('avg5 gain over [best single, MoGe-2, MA, DP2H]',[('%.1f [%.1f, %.1f]'%z) for z in zip(fun(allp),lo,hi)])
    q=[i for i,x in enumerate(k) if x in set(k2)]; K={m:np.array([KK[m].get(x,np.nan) for x in k]) for m in F}; s5=np.mean([K[m] for m in F],0); fk=lambda p:(g(mac(s5,p),mac(K['moge2'],p)),); lo,hi=boot(G,fk,rng,1000); print('known camera, over MoGe-2 %.1f [%.1f, %.1f]'%(fk(allp)[0],lo[0],hi[0]))
    T0=np.array([per(E[m],allp) for m in A]); ch=[int(np.argmin(np.delete(T0,i,1).mean(1))) for i in range(7)]; fx=lambda p:(g(mac(e5,p),np.mean([np.abs(E[A[c]][p[f]]).mean() for c,f in zip(ch,SETS)])),)
    lo,hi=boot(G,fx,rng,1000); print('choice fixed',[A[c] for c in ch],'%.1f [%.1f, %.1f]'%(fx(allp)[0],lo[0],hi[0]))
    # part 2
    P={}
    for s in('b0','b1','b2'):
        for f in SETS:
            for l in open(B+f'results/r4_C1/runs/{s}/panel/{f}.jsonl'):
                n=re.search(r'"id": ?"([^"]+)"',l).group(1)
                if f=='ETH3D' and locked(n.split('/')[0]): continue
                r=json.loads(l); P.setdefault((f,r['id']),{'g':r['scene'],'o':r['e_old']})[s]=r['e_new']
    print('panel photos',len(P)); T={}
    for f in SETS:
        S={}
        for (a,_),r in P.items():
            if a==f: S.setdefault(blk(a,_,r['g']),[]).append([abs(r['o']),np.mean([abs(r[s]) for s in('b0','b1','b2')]),abs(r['o']+.0407436)])
        T[f]=np.array([np.mean(v,0) for v in S.values()])
    M=lambda T,ex=():np.mean([t.mean(0) for f,t in T.items() if f not in ex],0)
    for f in SETS: m=T[f].mean(0); print('%-8s places %4d network %+.1f constant %+.1f'%(f,len(T[f]),g(m[1],m[0]),g(m[2],m[0])))
    bs=[]
    for _ in range(4000):
        U={f:t[rng.integers(0,len(t),len(t))] for f,t in T.items()}; a,b=M(U),M(U,('KITTI',)); bs.append((g(a[1],a[0]),g(a[2],a[0]),g(a[1],a[2]),g(b[1],b[0]),g(b[2],b[0])))
    a,b=M(T),M(T,('KITTI',)); v=(g(a[1],a[0]),g(a[2],a[0]),g(a[1],a[2]),g(b[1],b[0]),g(b[2],b[0])); lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
    for n,x,l,h in zip(('network','constant','network over constant','network no KITTI','constant no KITTI'),v,lo,hi): print('%-24s %.1f [%.1f, %.1f]'%(n,x,l,h))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
