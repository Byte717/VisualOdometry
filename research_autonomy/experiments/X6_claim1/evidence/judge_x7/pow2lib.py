import numpy as np
Z=np.load('e.npz')
def fresh(g,s,n,q,h):
    e,p=Z[s+'/e'],Z[s+'/p']; e=e[1]+h*(e[0]-e[1]); k=p.max()+1; return np.array([e[:,g.choice(i,min(q,len(i)),replace=False)].mean(1) for i in(np.flatnonzero(p==j) for j in g.integers(k,size=n))])
