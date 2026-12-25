import numpy as np, sys
d=np.load(sys.argv[1],allow_pickle=True)
E=d['E']; runs=[str(r) for r in d['runs']]; ds=d['ds']; pl=d['pl']
ix={r:i for i,r in enumerate(runs)}
sets=sorted(set(ds))
def score(x):
    # mean |e|: photos equal within place, places equal within set, sets equal
    vals=[]
    for s in sets:
        m=(ds==s)&np.isfinite(x)
        ps=pl[m]; xs=np.abs(x[m])
        vals.append(np.mean([xs[ps==p].mean() for p in set(ps)]))
    return np.mean(vals), dict(zip(sets,vals))
def lensscore(u,k):
    return score(u-k)[0]
fams=[('moge2_vits','moge2_vitb','moge2'),('unidepth_v2_vits','unidepth_v2_vitb','unidepth_v2'),('unik3d_vits','unik3d_vitb','unik3d'),('depthpro2_s','depthpro2_b','depthpro2','depthpro2_h'),('moge2','metricanything_pointmap'),('moge2','moge3','moge3_vitg'),('depth_pro','depthpro2'),('metric3d_v2_vits','metric3d_v2_vitg')]
print('run | U |e| | K |e| | mean|U-K| (lens part)')
for f in fams:
    for r in f:
        u=r if r in ix else None; k=r+'_withK' if r+'_withK' in ix else None
        su=score(E[:,ix[u]])[0] if u else float('nan')
        sk=score(E[:,ix[k]])[0] if k else float('nan')
        sl=lensscore(E[:,ix[u]],E[:,ix[k]]) if (u and k) else float('nan')
        print(f"{r:28s} {su:.3f}  {sk:.3f}  {sl:.3f}")
    print()
