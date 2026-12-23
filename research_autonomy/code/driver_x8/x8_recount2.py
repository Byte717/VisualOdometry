"""Own recount, part 2: true focal length in the four-model average (rebuilt from the members), sharing one size over views, pairs of published runs, the small size network. Locked ETH3D scenes skipped by name first."""
import glob, hashlib, itertools, json, os, re, sys
import numpy as np
import x8_recount as Q
R=Q.D.split('dimed')[0]+'pack/devpack/records/'; g=lambda a,b:100*(1-a/b)
def rows(p,eth=False):
    for l in open(p):
        n=re.search(r'"id": ?"([^"]+)"',l).group(1)
        if eth and Q.locked(n.split('/')[0]): continue
        yield json.loads(l)
def show(name,T,rng):
    """T: family -> places x [new, old]"""
    f=lambda U:g(np.mean([t[:,0].mean() for t in U]),np.mean([t[:,1].mean() for t in U])); v=list(T.values())
    b=[f([t[rng.integers(0,len(t),len(t))] for t in v]) for _ in range(4000)]
    print('%-34s places %s gain %.1f [%.1f, %.1f]'%(name,[len(t) for t in v],f(v),*np.percentile(b,[2.5,97.5])),[np.round(t.mean(0),3).tolist() for t in v])
def places(P,a,b):
    T={}
    for i,r in P.items():
        if a in r and b in r: T.setdefault(r['f'],{}).setdefault(r['s'],[]).append([abs(r[a]),abs(r[b])])
    return {f:np.array([np.mean(v,0) for v in s.values()]) for f,s in T.items()}
def main(argc,*argv):
    rng=np.random.default_rng(11); E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
    for d in('eth3d','arkv','av2'):
        P={}
        for m in E4:
            for r in rows(R+f'{d}/{m}.jsonl',d=='eth3d'): P.setdefault(r['id'],{'f':r['family'],'s':r['scene'],'L':{}})['L'].setdefault(r['reg'],[]).append(r['e_med'])
        for r in P.values():
            for x,v in r['L'].items():
                if len(v)==4: r[x]=np.mean(v)
        arms=set()
        for r in rows(R+f'{d}/labels.jsonl',d=='eth3d'): arms.add(r['arm']); P[r['id']][r['arm']]=r['e_med']
        print(d,'photos',len(P),'arms',sorted(arms))
        show(d+' mean of members, K against U',places(P,'K','U'),rng)
        for a in('K ensemble','L2'):
            for b in('L0','U ensemble','ensemble','MoGe','L1'):
                if a in arms and b in arms: show(f'{d} {a} against {b}',places(P,a,b),rng)
    N=['moge2','moge2_vitb','moge2_vits','moge2_vitl_normal','moge3','moge3_vitg','metricanything_pointmap','foundationgeo','unidepth_v2','unidepth_v2_vitb','unidepth_v2_vits','unik3d','unik3d_vitb','unik3d_vits','depth_pro','depthpro2','depthpro2_b','depthpro2_h','depthpro2_s']
    E={m:Q.read(m) for m in N}; k=sorted(set.intersection(*[set(e) for e in E.values()])); ds=np.array([x[0] for x in k]); X={m:np.array([E[m][x] for x in k]) for m in N}; per=lambda v:np.array([np.abs(v[ds==f]).mean() for f in Q.SETS])
    G=[100*np.mean(1-per((X[a]+X[b])/2)/np.minimum(per(X[a]),per(X[b]))) for a,b in itertools.combinations(N,2)]; print('photos',len(k),'pairs',len(G),'mean gain over the better member %.1f'%np.mean(G))
    P={}
    for s in('s0','s1','s2'):
        for f in Q.SETS:
            for r in rows(Q.D.split('dimed')[0]+f'results/blockD/{s}/{f}.jsonl',f=='ETH3D'): P.setdefault((f,r['id']),[r['scene'],abs(r['e_old']),[]])[2].append(abs(r['e_new']))
    T={f:{} for f in Q.SETS}
    for (f,i),(sc,o,n) in P.items(): T[f].setdefault(Q.blk(f,i,sc),[]).append([np.mean(n),o])
    show('small size network',{f:np.array([np.mean(v,0) for v in t.values()]) for f,t in T.items()},rng); print('photos',len(P))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
