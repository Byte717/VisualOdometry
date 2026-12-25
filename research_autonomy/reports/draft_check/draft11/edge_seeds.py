"""20 seeds x 10,000 draws for the S5 statements with an end near 0 (places as in 3.1; photo = place on NYUv2, DDAD, iBims-1 for the averages)."""
import os
import numpy as np
R=os.path.dirname(os.path.abspath(__file__))+'/../../../results/dimed_errors/errors_44runs.npz'
z=np.load(R,allow_pickle=True); runs=[str(r) for r in z['runs']]; E={r:z['E'][:,i] for i,r in enumerate(runs)}; ds=z['ds'].astype(str); fn=z['fn'].astype(str); pl0=z['pl'].astype(str)
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; C=.0407
def place(s,f,p):
    if s=='NYUv2': return str(int(f.split('.')[0])//8)
    if s=='DDAD': return str(int(f.split('/')[1])//80)
    return p
pl=np.array([place(s,f,p) for s,f,p in zip(ds,fn,pl0)])
def prep(cols,photo=False):
    o={}
    for s in SETS:
        m=ds==s
        if photo: u,k=np.unique(pl0[m] if s in('KITTI','ETH3D','DIODE','HAMMER') else fn[m],return_inverse=True)
        else: u,k=np.unique(pl[m] if s!='iBims-1' else fn[m],return_inverse=True)
        n=np.bincount(k); o[s]=(n,[np.bincount(k,c[m]) for c in cols])
    return o
def test(name,a,b,sets,photo=False,N=10000,S=20):
    d=prep([a,b],photo); res=[]
    pt=[np.mean([ (d[s][1][j].sum()/d[s][0].sum()) if photo else np.mean(d[s][1][j]/d[s][0]) for s in sets]) for j in (0,1)]
    for seed in range(S):
        g=np.random.default_rng(seed); A=np.zeros((2,N))
        for s in sets:
            n,c=d[s]; k=len(n); w=g.multinomial(k,np.full(k,1/k),N)
            for j in (0,1): A[j]+= (w@c[j])/(w@n) if photo else w@(c[j]/n)/k
        res.append(np.percentile(100*(1-A[0]/A[1]),[2.5,97.5]))
    res=np.array(res); print(f'{name:60s} {100*(1-pt[0]/pt[1]):6.2f} mean ends [{res[:,0].mean():.3f}, {res[:,1].mean():.3f}]  above 0: {(res[:,0]>0).sum()} of {S}, below 0: {(res[:,1]<0).sum()} of {S}')
wo=lambda x:[s for s in SETS if s!=x]
m=E['moge2']; ab=np.abs
for q in ('depthpro2_h','metricanything_pointmap'): 
    test(f'{q} over MoGe-2+c, U, all',ab(E[q]),ab(m+C),SETS); test(f'{q} over MoGe-2+c, U, without KITTI',ab(E[q]),ab(m+C),wo('KITTI'))
test('foundationgeo over MoGe-2+c, U, without ETH3D',ab(E['foundationgeo']),ab(m+C),wo('ETH3D'))
for N in (2000,4000,20000):
    for q in ('depthpro2_h','metricanything_pointmap'): test(f'{N} draws, {q} over MoGe-2+c, U, without KITTI',ab(E[q]),ab(m+C),wo('KITTI'),N=N,S=20)
