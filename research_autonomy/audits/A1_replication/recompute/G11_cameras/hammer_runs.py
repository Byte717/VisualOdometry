# SUPERSEDED for L651: selects true-camera runs by the _withK suffix, which misses metric3d_v2 and
# metricanything_depthmap (true-camera runs without the suffix). Use fix_selector/hammer_runs_fixed.py.
import json
import numpy as np
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
z=np.load(R+'results/dimed_errors/errors_44runs.npz', allow_pickle=False)
E=z['E']; runs=[str(r) for r in z['runs']]; ds=z['ds']; pl=z['pl']
wk=[r for r in runs if r.endswith('_withK')]
base=set(r for r in runs if not r.endswith('_withK'))
only=[r for r in wk if r[:-6] not in base]
both=[r for r in wk if r[:-6] in base]
print('withK', len(wk)); print('only withK', only); print('both (incl moge2)', len(both))
h=ds=='HAMMER'
places=sorted(set(pl[h]))
print('HAMMER photos', h.sum(), 'places', len(places), {p:int((pl[h]==p).sum()) for p in places})
out={'n_withK':len(wk),'only_withK':only,'n_both':len(both)}
res={}
for r in wk:
    j=runs.index(r); e=E[h,j]; p=pl[h]
    assert np.isfinite(e).all()
    placeq=np.mean([e[p==q].mean() for q in places])
    photoq=e.mean()
    res[r]=dict(place_equal=float(placeq), photo_equal=float(photoq))
for key in ['place_equal','photo_equal']:
    v=np.array([res[r][key] for r in wk]); vs=np.sort(v)
    out[key]=dict(min=float(vs[0]), median=float(np.median(v)), twelfth=float(vs[11]), n_positive=int((v>0).sum()), argmin=wk[int(np.argmin(v))])
    print(key, out[key])
out['per_run']=res
json.dump(out, open('hammer_runs_out.json','w'), indent=1)
