import collections, numpy as np, x8_recount as Q, x8_recount2 as W, x8_r7 as Z
B=Q.B+'results/r4_C1/runs/'; R=list(W.rows(B+'b0/gate.jsonl')); print(sorted(R[0]),collections.Counter((r.get('role'),r['family']) for r in R)); print(collections.Counter(r.get('v') for r in R))
def slope(keep):
    P={}
    for s in('b0','b1','b2'):
        for r in W.rows(B+s+'/gate.jsonl'):
            if keep(r): P.setdefault((r['family'],r['id'],r.get('v')),[r['scene'],r['e_old'],[]])[2].append(r['e_new'])
    T={}
    for (f,i,v),(sc,o,e) in P.items(): T.setdefault(f,{}).setdefault(sc,[]).append((-o,np.mean(e)-o))
    a=b=0
    for g in T.values(): X=np.concatenate([np.array(v) for v in g.values()]); w=np.concatenate([np.full(len(v),1/len(v)/len(g)) for v in g.values()]); D=X-(w[:,None]*X).sum(0); a+=(w*D[:,0]*D[:,1]).sum(); b+=(w*D[:,0]**2).sum()
    return len(P),a/b
for n,k in(('gate role',lambda r:r.get('role')=='gate'),('gate role, no CARLA',lambda r:r.get('role')=='gate' and r['family']!='CARLA'),('stop role',lambda r:r.get('role')=='stop')): print(n,slope(k))
E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; U={m:Q.read(m) for m in E4}; K={m:Q.read(m+'_withK') for m in E4}
for f in Q.SETS:
    k=[x for x in U[E4[0]] if x[0]==f]; G={}
    for x in k: G.setdefault(Q.blk(f,x[1],Q.place(*x)),[]).append([abs(np.mean([T[m][x] for m in E4])) for T in(U,K)])
    p=np.mean([np.mean(v,0) for v in G.values()],0); print(f,'true camera cuts the four-model average by %.0f%%'%(100*(1-p[1]/p[0])),end='; ')
