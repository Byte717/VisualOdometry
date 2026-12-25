import numpy as np, sys
d=np.load(sys.argv[1],allow_pickle=True)
E=d['E']; runs=[str(r) for r in d['runs']]; ds=d['ds']; pl=d['pl']
ix={r:i for i,r in enumerate(runs)}
sets=sorted(set(ds)); multi=['DIODE','ETH3D','HAMMER','KITTI']
def score(x, only=None):
    vals={}
    for s in sets:
        if only and s not in only: continue
        m=(ds==s)&np.isfinite(x); ps=pl[m]; xs=np.abs(x[m])
        vals[s]=np.mean([xs[ps==p].mean() for p in set(ps)])
    return np.mean(list(vals.values())), vals
def swap_within(student, teacher):
    # keep student's place means, replace within-place deviations by teacher's
    out=student.copy()
    for s in multi:
        for p in set(pl[ds==s]):
            m=(ds==s)&(pl==p)
            out[m]=student[m].mean()+(teacher[m]-teacher[m].mean())
    return out
for suf in ['','_withK']:
    st=E[:,ix['moge2'+suf]]
    ens=np.mean([E[:,ix[r+suf]] for r in ['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']],axis=0)
    teachers={'ensemble4':ens,'depthpro2_h':E[:,ix['depthpro2_h'+suf]],'unik3d':E[:,ix['unik3d'+suf]]}
    b,bv=score(st,multi)
    print('mode',suf or 'U','| MoGe-2 on 4 multi-view sets',round(b,4),{k:round(v,3) for k,v in bv.items()})
    for n,t in teachers.items():
        a,av=score(swap_within(st,t),multi); tt,_=score(t,multi)
        print(f"  student keeps own place means, takes {n} view term: {a:.4f} ({100*(1-a/b):.1f}% lower)  | teacher itself {tt:.4f}", {k:round(v,3) for k,v in av.items()})
