import sys, numpy as np, x8_recount as Q, x8_recount2 as W
P={}
for s in('s0','s1','s2'):
    for f in Q.SETS:
        for r in W.rows(Q.D.split('dimed')[0]+f'results/blockD/{s}/{f}.jsonl',f=='ETH3D'): P.setdefault((f,r['id']),[r['scene'],abs(r['e_old']),[]])[2].append(r['e_new'])
def go(name,grp,av):
    T={f:{} for f in Q.SETS}
    for (f,i),(sc,o,n) in P.items(): T[f].setdefault(grp(f,i,sc),[]).append([av(n),o])
    W.show(name,{f:np.array([np.mean(v,0) for v in t.values()]) for f,t in T.items()},np.random.default_rng(1))
mean_abs=lambda n:np.mean(np.abs(n)); abs_mean=lambda n:abs(np.mean(n))
for a,g in(('blocks',Q.blk),('scene field',lambda f,i,s:s),('photos',lambda f,i,s:i)):
    for b,v in(('mean of |e|',mean_abs),('|mean e|',abs_mean)): go(a+', '+b,g,v)
