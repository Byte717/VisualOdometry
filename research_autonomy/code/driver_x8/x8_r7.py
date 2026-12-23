"""Slope of the applied on the needed correction inside data sets, three seeds averaged; photos, and places."""
import json, numpy as np, x8_recount as Q, x8_recount2 as W
B=Q.B+'results/r4_C1/runs/'
def get(paths):
    P={}
    for s in('b0','b1','b2'):
        for p in paths:
            for r in W.rows(B+s+'/'+p,'ETH3D' in p): P.setdefault((r['family'],r['id'],r.get('v',0)),[r['scene'],r['e_old'],[]])[2].append(r['e_new'])
    return P
for n,P in(('benchmarks',get(['panel/%s.jsonl'%f for f in Q.SETS])),('gate',get(['gate.jsonl']))):
    T={}
    for (f,i,v),(sc,o,e) in P.items(): T.setdefault(f,{}).setdefault(Q.blk(f,i,sc) if n=='benchmarks' else sc,[]).append((-o,np.mean(e)-o))
    for lab,wt in(('photos equal in a place, places in a set, sets equal',1),('photos equal in a set, sets equal',0)):
        a=b=0
        for f,g in T.items():
            X=np.concatenate([np.array(v) for v in g.values()]); w=np.concatenate([np.full(len(v),1/len(v)/len(g)) for v in g.values()]) if wt else np.full(len(X),1/len(X)); D=X-(w[:,None]*X).sum(0); a+=(w*D[:,0]*D[:,1]).sum(); b+=(w*D[:,0]**2).sum()
        print(n,len(P),sorted(T),lab,'slope %.2f'%(a/b))
