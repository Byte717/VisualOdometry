"""L512.w1: true-camera gain of the plain average of five published runs over MoGe-2,
photos equal within a set, sets equal; leave one benchmark out; intervals by redrawing
places within each set (NYUv2, DDAD, iBims-1 photos as own places), percentile 95%."""
import numpy as np, json, sys
Z='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'
z=np.load(Z, allow_pickle=False)
E=z['E']; runs=list(z['runs']); ds=z['ds']; pl=z['pl']
five=['moge2_withK','foundationgeo_withK','depthpro2_withK','unidepth_v2_withK','unik3d_withK']
idx=[runs.index(r) for r in five]
e_avg=E[:,idx].mean(1)          # plain average of the five per-photo log errors (equal weights on log depth)
e_m=E[:,runs.index('moge2_withK')]
sets=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
own=set(['NYUv2','DDAD','iBims-1'])
data={}
for s in sets:
    m=ds==s
    labs=np.arange(m.sum()) if s in own else np.unique(pl[m],return_inverse=True)[1]
    P=labs.max()+1
    n=np.bincount(labs,minlength=P).astype(float)
    Sa=np.bincount(labs,weights=np.abs(e_avg[m]),minlength=P)
    Sm=np.bincount(labs,weights=np.abs(e_m[m]),minlength=P)
    data[s]=(n,Sa,Sm)
    print(s,'photos',int(n.sum()),'places',P)
def point(keep):
    Ma=np.mean([data[s][1].sum()/data[s][0].sum() for s in keep])
    Mm=np.mean([data[s][2].sum()/data[s][0].sum() for s in keep])
    return 100*(1-Ma/Mm), Ma, Mm
B=1000; seeds=list(range(10))
outs={}
configs=[('all',sets)]+[('without '+s,[x for x in sets if x!=s]) for s in sets]
res={c:{'lo':[],'hi':[]} for c,_ in configs}
for sd in seeds:
    rng=np.random.default_rng(1000+sd)
    bs={}
    for s in sets:
        n,Sa,Sm=data[s]; P=len(n)
        W=rng.multinomial(P,np.full(P,1.0/P),size=B).astype(float)
        bs[s]=((W@Sa)/(W@n),(W@Sm)/(W@n))
    for c,keep in configs:
        Ma=np.mean([bs[s][0] for s in keep],axis=0); Mm=np.mean([bs[s][1] for s in keep],axis=0)
        g=100*(1-Ma/Mm)
        lo,hi=np.percentile(g,[2.5,97.5])
        res[c]['lo'].append(lo); res[c]['hi'].append(hi)
out={}
for c,keep in configs:
    p,Ma,Mm=point(keep)
    lo=np.array(res[c]['lo']); hi=np.array(res[c]['hi'])
    out[c]=dict(point=p,M_avg5=Ma,M_moge2=Mm,lo=lo.mean(),lo_sd=lo.std(ddof=1),hi=hi.mean(),hi_sd=hi.std(ddof=1),n_seeds=len(seeds),B=B)
    print(f"{c:18s} gain {p:6.2f}  [{lo.mean():6.2f} (sd {lo.std(ddof=1):.2f}), {hi.mean():6.2f} (sd {hi.std(ddof=1):.2f})]  M_avg {Ma:.4f} M_moge {Mm:.4f}")
others=[s for s in sets if s!='DIODE']
lost=[s for s in others if out['without '+s]['lo']<=0]
print('benchmarks other than DIODE whose omission puts lower end <= 0:', lost, len(lost))
per_seed_counts=[int(sum(res["without "+s]["lo"][i]<=0 for s in others)) for i in range(len(seeds))]
print("per-seed counts:",per_seed_counts)
for c in res: out[c]["lo_per_seed"]=list(map(float,res[c]["lo"]))
json.dump(dict(results=out,lost_other_than_DIODE=lost,count=len(lost),per_seed_counts=per_seed_counts),open('loo_avg5_truecam.json','w'),indent=1)
