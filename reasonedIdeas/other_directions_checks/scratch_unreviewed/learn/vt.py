import numpy as np, sys
d=np.load(sys.argv[1],allow_pickle=True)
E=d['E']; runs=[str(r) for r in d['runs']]; ds=d['ds']; pl=d['pl']
ix={r:i for i,r in enumerate(runs)}
def decomp(x,ds,pl):
    out={}
    for s in sorted(set(ds)):
        m=(ds==s)&np.isfinite(x)
        xs=x[m]; ps=pl[m]
        tot=np.var(xs)
        # within-place deviations
        w=np.zeros_like(xs); 
        for p in set(ps):
            mm=ps==p; w[mm]=xs[mm]-xs[mm].mean()
        out[s]=(len(set(ps)), m.sum(), tot, np.mean(w**2)/tot if tot>0 else np.nan)
    return out
for name in ['moge2','unidepth_v2','metricanything_pointmap','unik3d','foundationgeo']:
    U=E[:,ix[name]]; K=E[:,ix[name+'_withK']]
    L=U-K
    print('==',name)
    dU=decomp(U,ds,pl); dK=decomp(K,ds,pl); dL=decomp(L,ds,pl)
    for s in dU:
        print(f"{s:8s} places {dU[s][0]:4d} n {dU[s][1]:4d} | U var {dU[s][2]:.4f} within {dU[s][3]:.2f} | K var {dK[s][2]:.4f} within {dK[s][3]:.2f} | lens var {dL[s][2]:.4f} within {dL[s][3]:.2f}")
# cross-model correlation of within-place residuals, U and K
def wres(x):
    w=np.full_like(x,np.nan)
    for s in set(ds):
        for p in set(pl[ds==s]):
            mm=(ds==s)&(pl==p)
            w[mm]=x[mm]-np.nanmean(x[mm])
    return w
print('== within-place residual correlation between lines (U / K)')
pairs=[('moge2','unidepth_v2'),('moge2','unik3d'),('metricanything_pointmap','unik3d'),('moge2','foundationgeo'),('moge2','depthpro2')]
for a,b in pairs:
    for suf in ['','_withK']:
        if a+suf not in ix or b+suf not in ix: continue
        wa=wres(E[:,ix[a+suf]]); wb=wres(E[:,ix[b+suf]])
        res=[]
        for s in sorted(set(ds)):
            m=(ds==s)&np.isfinite(wa)&np.isfinite(wb)
            res.append(f"{s}:{np.corrcoef(wa[m],wb[m])[0,1]:.2f}")
        print(a,b,suf or '_U',' '.join(res))
