import numpy as np, sys
d=np.load(sys.argv[1],allow_pickle=True)
E=d['E']; runs=[str(r) for r in d['runs']]; ds=d['ds']; pl=d['pl']
ix={r:i for i,r in enumerate(runs)}
sets=['DIODE','ETH3D','HAMMER','KITTI']
def parts(x):
    # returns per set: rms within-place residual, rms of place means (centred on set mean), |set mean|
    o={}
    for s in sets:
        m=(ds==s)&np.isfinite(x); xs=x[m]; ps=pl[m]
        pm={p:xs[ps==p].mean() for p in set(ps)}
        w=xs-np.array([pm[p] for p in ps])
        b=np.array(list(pm.values()))
        o[s]=(np.sqrt(np.mean(w**2)), np.sqrt(np.mean((b-b.mean())**2)), abs(xs.mean()))
    return o
fams=[('moge2_vits','moge2_vitb','moge2'),('unidepth_v2_vits','unidepth_v2_vitb','unidepth_v2'),('unik3d_vits','unik3d_vitb','unik3d'),('depthpro2_s','depthpro2_b','depthpro2','depthpro2_h'),('moge2','metricanything_pointmap')]
for mode in ['_withK','']:
    print('#### mode', mode or 'U (no camera)', ' columns per set: within-place rms / between-place rms / |set mean|')
    for f in fams:
        for r in f:
            k=r+mode
            if k not in ix: 
                if mode=='' and r in ix: k=r
                else: continue
            p=parts(E[:,ix[k]])
            print(f"{k:28s} "+'  '.join(f"{s}:{p[s][0]:.3f}/{p[s][1]:.3f}/{p[s][2]:.3f}" for s in sets))
        print()
