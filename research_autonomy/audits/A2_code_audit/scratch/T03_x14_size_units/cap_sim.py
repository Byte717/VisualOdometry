import sys, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
sys.path.insert(0, X)
import geo, size
rows=[]
for seed in range(100,108):
    _, d, K = geo.picture('street', seed)
    v,u=np.nonzero(d>0); D=d[v,u].astype(float); zm=float(np.median(D)); zn=float(np.quantile(D,.25)); R=size.reader(d.astype(float), True)
    i=np.random.default_rng(0).permutation(len(D))[:size.N]
    z0=size.push(np.log(D[i]/R(np.stack([u[i]+.01,v[i]],1).astype(float))))[0]
    unit=8.9  # near-quarter px
    for deg in (90,270):
        a=np.deg2rad(deg); dirv=np.array([np.cos(a),np.sin(a)])
        X0=np.stack([u[i],v[i]],1).astype(float)
        unc=X0+(unit*zn/D[i])[:,None]*dirv              # size.py: px_med*zm/z with px_med = unit*zn/zm
        cap=X0+(unit*np.minimum(zn/D[i],1.5))[:,None]*dirv   # geo.moved planted
        pu=size.push(np.log(D[i]/R(unc)))[0]-z0; pc=size.push(np.log(D[i]/R(cap)))[0]-z0
        rows.append((seed,deg,pu,pc,float(np.mean(zn/D[i]>1.5))))
r=np.array(rows)
for x in rows: print(x[0],x[1],round(x[2],4),round(x[3],4),'frac capped',round(x[4],3))
print('rms uncapped',np.sqrt(np.mean(r[:,2]**2)),'rms capped',np.sqrt(np.mean(r[:,3]**2)),'ratio',np.sqrt(np.mean(r[:,3]**2))/np.sqrt(np.mean(r[:,2]**2)))
