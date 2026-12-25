import numpy as np
z=np.load('results/dimed_errors/errors_44runs.npz'); R=z['runs'].tolist(); E=z['E'].astype(float); ds,pl=z['ds'],z['pl']
S=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; key=np.char.add(np.char.add(ds,'|'),pl); u,g=np.unique(key,return_inverse=True); n=np.bincount(g); us=np.array([S.index(k.split('|')[0]) for k in u]); d=us[g]
print('locked scenes in it:',any(k.split('|')[1] in('delivery_area','pipes','terrace') for k in u),'places',np.bincount(us))
def sets(e): p=np.bincount(g,abs(e))/n; return np.array([p[us==s].mean() for s in range(7)])
def const(e):
    G=np.linspace(-.4,.4,401); C=np.array([sets(e-c) for c in G]); o=np.zeros(len(e))
    for s in range(7): o[d==s]=G[np.delete(C,s,1).mean(1).argmin()]
    return e-o
e={m:E[:,R.index(m)] for m in ('moge2','moge2_vitb','moge2_vits','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d')}
for m in e: print(f'{m:26s} {sets(e[m]).mean():.4f}  plus one constant {sets(const(e[m])).mean():.4f}')
ens=np.mean([e[m] for m in list(e)[3:]],0); pair=(e['metricanything_pointmap']+e['unik3d'])/2; free=(e['metricanything_pointmap']+e['foundationgeo'])/2
print('ensemble %.4f | plus constant %.4f | pair %.4f | two freely licensed %.4f'%(sets(ens).mean(),sets(const(ens)).mean(),sets(pair).mean(),sets(free).mean()))
print('distance to the ensemble: vitb %.3f, plus constant %.3f'%(sets(e['moge2_vitb']-ens).mean(),sets(const(e['moge2_vitb']-ens)).mean()))
