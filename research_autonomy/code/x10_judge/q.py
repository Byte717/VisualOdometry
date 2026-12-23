import numpy as np
from p import G,two
rng=np.random.default_rng(3)
def draw(shrink,places,n):
    m=[]
    for j in rng.integers(12,size=n):
        z=G[j][rng.integers(len(G[j]),size=min(places,len(G[j])))].mean(0) if j<10 else two[j-10][0]*np.exp(rng.normal(0,.05,2))
        m.append([z[0],z[0]-(z[0]-z[1])*shrink])
    return np.array(m)
for n in (8,12,16,24):
    for sh in (1,.6,0):
        c=0
        for _ in range(500):
            m=draw(sh,10,n); i=rng.integers(n,size=(400,n)); b=1-m[i,1].mean(1)/m[i,0].mean(1)
            c+= (1-m[:,1].mean()/m[:,0].mean()>=.05) and np.percentile(b,2.5)>0
        print('mark gain>=5%% and lower end>0: %d groups, effect x%.1f: PASS %.2f'%(n,sh,c/500))
